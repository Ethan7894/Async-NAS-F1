"""Version-2 member trace validation and Perfetto export for explicit families.

Archived projection-only exporters remain unchanged. This reader takes labels
from the concrete family manifest; it never decodes kind/layer from op_id.
"""
from collections import Counter, defaultdict, deque
import csv
import json
from pathlib import Path

FIELDS = ('timestamp_ns', 'kind', 'epoch', 'task_or_slot', 'data', 'worker',
          'extra', 'sm', 'block', 'thread', 'reserved', 'published')
MEMBER_EVENTS = (80, 81, 87, 82, 83)


def decode_member(extra):
    return dict(member=extra & 31, remaining=(extra >> 5) & 63,
                op_id=(extra >> 11) & 2047, expert=(extra >> 22) & 255)


def validate_records(records, graph, mapping, manifest):
    by_data = {row['data']: row for row in mapping}
    operators = {row['op_id']: row for row in manifest['families'] if row['op_id'] is not None}
    enabled_data = {d for row in manifest['families'] if row['enabled'] for d in row['data_ids']}
    members, logical, ordinary = {}, {}, {}
    latest_selection, descriptor_for_member = {}, {}
    decisions, retired = {}, {}
    physical, open_physical = [], defaultdict(deque)
    physical_by_sequence = defaultdict(list)
    for record in records:
        timestamp, kind, epoch, task, data, worker, extra = record[:7]
        assert record[11] == 1, 'Unpublished trace payload'
        if kind == 71:
            assert epoch not in decisions, 'Repeated physical descriptor sequence'
            decisions[epoch] = dict(sequence=epoch, op_id=task,
                count=extra & 65535, reason=extra >> 16, selected_ns=timestamp)
        elif kind == 72:
            latest_selection[epoch, data] = extra
        elif kind in MEMBER_EVENTS or kind == 84:
            decoded = decode_member(extra)
            key = (epoch, data, decoded['member'])
            assert data in enabled_data, 'Member event belongs to an ordinary family'
            assert operators[decoded['op_id']]['family_id'] == by_data[data]['resident']
            if kind == 84:
                assert (epoch, data) not in logical, 'Duplicate logical join'
                assert decoded['remaining'] == 0
                logical[epoch, data] = timestamp
                continue
            state = members.setdefault(key, dict(decoded, epoch=epoch, data=data, worker=worker))
            assert kind not in state, ('Duplicate member event', kind, key)
            assert state['op_id'] == decoded['op_id'] and state['expert'] == decoded['expert']
            state[kind] = timestamp
            if kind == 81:
                descriptor_for_member[key] = latest_selection[epoch, data]
            if kind == 87:
                state['worker'] = worker
            if kind == 83:
                state['remaining_after'] = decoded['remaining']
        elif kind in (4, 5) and data in by_data and data not in enabled_data:
            item = ordinary.setdefault((epoch, data), {'worker': worker})
            assert kind not in item, 'Repeated ordinary task execution'
            item[kind] = timestamp
        elif kind == 73:
            open_physical[epoch, worker].append((timestamp, task))
        elif kind == 74:
            begin, op_id = open_physical[epoch, worker].popleft()
            assert op_id == task and begin <= timestamp
            item = dict(sequence=epoch, op_id=op_id, worker=worker,
                        begin_ns=begin, end_ns=timestamp)
            physical.append(item)
            physical_by_sequence[epoch].append(item)
        elif kind == 75:
            assert epoch not in retired, 'Descriptor retired twice'
            retired[epoch] = timestamp
    assert all(not pending for pending in open_physical.values()), 'Unfinished physical execution'
    per_logical, per_descriptor = defaultdict(list), defaultdict(list)
    for key, member in members.items():
        assert all(kind in member for kind in MEMBER_EVENTS), ('Missing member lifecycle record', key)
        times = [member[kind] for kind in MEMBER_EVENTS]
        assert times == sorted(times), ('Member lifecycle ordering', key, times)
        assert member[83] <= logical[key[:2]], 'Logical join preceded member retirement'
        per_logical[key[:2]].append(member)
        per_descriptor[descriptor_for_member[key]].append(member)
    starts, ends = {}, {}
    for key, group in per_logical.items():
        assert sorted(m['remaining_after'] for m in group) == list(range(len(group))), 'Join counter missed or repeated members'
        assert all(m['remaining'] == len(group) for m in group), 'Admission count differs from logical member count'
        starts[key] = min(m[80] for m in group)
        ends[key] = logical[key]
    for key, task in ordinary.items():
        assert 4 in task and 5 in task and task[4] <= task[5], 'Incomplete ordinary task'
        starts[key], ends[key] = task[4], task[5]
    predecessors = defaultdict(list)
    for edge in graph['data_edges']:
        predecessors[edge['dst_data_id']].append(edge['src_data_id'])
    for (epoch, data), start in starts.items():
        for producer in predecessors[data]:
            assert ends[epoch, producer] <= start, 'Consumer preceded logical dependency join'
    for sequence, decision in decisions.items():
        group = per_descriptor[sequence]
        assert len(group) == decision['count'], 'Descriptor membership mismatch'
        assert sequence in retired and max(m[83] for m in group) <= retired[sequence]
        actual_items = physical_by_sequence[sequence]
        expected_items = decision['count'] if operators[decision['op_id']]['kind'] == 'attention' else 1
        assert len(actual_items) == expected_items, 'Unexpected physical work items in descriptor'
        decision['physical_work_items'] = len(actual_items)
        decision['retired_ns'] = retired[sequence]
    assert len(per_logical) == len(logical)
    return dict(members=members, logical=logical, ordinary=ordinary, starts=starts,
                ends=ends, descriptors=decisions, physical=physical,
                descriptor_for_member=descriptor_for_member, operators=operators, by_data=by_data)


def export_trace(buffer, graph, mapping, manifest, directory, *, member_branches=4):
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    host = buffer.cpu()
    count, overflow = int(host[0, 0]), int(host[0, 1])
    assert 0 < count < host.shape[0] and overflow == 0, 'Empty or overflowing trace'
    records = host[1:count + 1].tolist()
    with (out / 'trace.csv').open('w') as stream:
        writer = csv.writer(stream)
        writer.writerow(FIELDS)
        writer.writerows(records)
    details = validate_records(records, graph, mapping, manifest)
    origin = min(row[0] for row in records)
    events = [dict(ph='M', pid=1, name='process_name', args=dict(name='NAS explicit-family bins'))]
    tracks = {}
    def lane(key, name):
        if key not in tracks:
            tracks[key] = len(tracks) + 1
            events.append(dict(ph='M', pid=1, tid=tracks[key], name='thread_name', args=dict(name=name)))
        return tracks[key]
    def span(track, name, begin, end, **args):
        assert begin <= end
        events.append(dict(ph='X', pid=1, tid=track, name=name,
                           ts=(begin - origin) / 1000, dur=(end - begin) / 1000, args=args))
    # Physical lanes contain execution, never logical pending/queue time. Every
    # attention token/head CTA is shown separately even when it shares a bin.
    for item in details['physical']:
        op = details['operators'][item['op_id']]
        label = op['name'] + (' / token-head CTA' if op['kind'] == 'attention' else ' / physical bin')
        span(lane(('worker', item['worker']), f"Worker {item['worker']}: actual execution"),
             label, item['begin_ns'], item['end_ns'], **item)
    for (epoch, data), item in details['ordinary'].items():
        label = details['by_data'][data]['name']
        span(lane(('worker', item['worker']), f"Worker {item['worker']}: actual execution"),
             label + ' / ordinary', item[4], item[5], epoch=epoch, data_id=data)
    for key, member in details['members'].items():
        epoch, data, flat = key
        row = details['by_data'][data]
        token, branch = divmod(flat, member_branches)
        kind = details['operators'][member['op_id']]['kind']
        branch_label = f' / KV head {branch}' if kind == 'attention' else f' / branch {branch}'
        track = lane(('member', data, flat), f"Slot {row['slot']}: {row['name']} / token {token}{branch_label}")
        span(track, f'epoch {epoch}: pending → retired', member[80], member[83], op_id=member['op_id'])
        span(track, 'pending', member[80], member[81])
        span(track, 'selected / worker queue', member[81], member[87])
        execution_label = ('token/head CTA execution' if kind == 'attention' else
                           'containing physical task; member instruction timing unresolved')
        span(track, execution_label, member[87], member[82], worker=member['worker'])
        span(track, 'completed / controller retirement', member[82], member[83])
    for (epoch, data), done in details['ends'].items():
        row = details['by_data'][data]
        span(lane(('logical', data), f"Slot {row['slot']}: {row['name']} / logical join"),
             f'epoch {epoch}', details['starts'][epoch, data], done, data_id=data)
    for sequence, descriptor in details['descriptors'].items():
        op = details['operators'][descriptor['op_id']]
        # One lane per descriptor lifetime avoids ambiguous overlapping X events.
        span(lane(('descriptor', sequence), f'Descriptor sequence {sequence}'),
             op['name'], descriptor['selected_ns'], descriptor['retired_ns'], **descriptor)
    summary = {}
    bins_by_op, work_by_op = defaultdict(list), defaultdict(list)
    for descriptor in details['descriptors'].values():
        bins_by_op[descriptor['op_id']].append(descriptor)
    for item in details['physical']:
        work_by_op[item['op_id']].append(item)
    for op_id, op in details['operators'].items():
        bins, work = bins_by_op[op_id], work_by_op[op_id]
        if not bins:
            continue
        summary[op['name']] = dict(kind=op['kind'], op_id=op_id,
            physical_bins=len(bins), selected_members=sum(b['count'] for b in bins),
            mean_members_per_bin=sum(b['count'] for b in bins) / len(bins),
            physical_worker_items=len(work),
            worker_seconds=sum(w['end_ns'] - w['begin_ns'] for w in work) / 1e9,
            threshold_dispatches=sum(b['reason'] == 1 for b in bins),
            timeout_dispatches=sum(b['reason'] == 2 for b in bins))
    # Confirm which chunks actually crossed physical descriptors, and which
    # descriptors combined decode rows with prefill rows in this measured run.
    logical_descriptors, logical_tokens = defaultdict(set), defaultdict(set)
    descriptor_logicals = defaultdict(set)
    logical_kind = {}
    for key, sequence in details['descriptor_for_member'].items():
        logical_key = key[:2]
        logical_descriptors[logical_key].add(sequence)
        logical_tokens[logical_key].add(key[2] // member_branches)
        descriptor_logicals[sequence].add(logical_key)
        logical_kind[logical_key] = details['operators'][details['members'][key]['op_id']]['kind']
    split_by_kind = Counter()
    for key, sequences in logical_descriptors.items():
        if len(sequences) > 1:
            split_by_kind[logical_kind[key]] += 1
    mixed = sum(len({len(logical_tokens[key]) for key in logical_keys}) > 1
                for logical_keys in descriptor_logicals.values())
    report = dict(passed=True, trace_format='all-ops-member-v2', records=count,
        member_branch_stride=member_branches,
        logical_tasks_split_across_descriptors=dict(split_by_kind),
        descriptors_mixing_prefill_decode=mixed,
        ordinary_task_executions=len(details['ordinary']),
        logical_binned_completions=len(details['logical']), members=len(details['members']),
        physical_bins=len(details['descriptors']), physical_worker_items=len(details['physical']),
        by_family=summary,
        attention_execution='One native CTA per selected token/head; descriptor membership/join is shared, arithmetic is not fused',
        member_timing='87->82 envelopes the containing physical call; sequential RMSNorm rows do not have individual instruction timestamps')
    (out / 'trace.perfetto.json').write_text(json.dumps(dict(traceEvents=events)))
    (out / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    return report
