"""Validate and export one-CTA descriptors using names from the native family manifest."""
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

FIELDS = ('timestamp_ns', 'kind', 'epoch', 'task_or_slot', 'data', 'worker',
          'extra', 'sm', 'block', 'thread', 'reserved', 'published')
MEMBER_EVENTS = (80, 81, 87, 82, 83)
DESCRIPTOR_EVENTS = (76, 73, 74, 92, 75)  # enqueue, start, finish, publish, retire
ARGMAX_REDUCTION = 93  # The worker took this member's vocabulary reduction branch.


def decode_member(extra):
    return dict(member=extra & 31, remaining=(extra >> 5) & 63,
                op_id=(extra >> 11) & 2047, expert=(extra >> 22) & 255)


def validate_argmax_pass(members, branch_stride):
    """Every token retires. Exactly the last one enters the native reduction."""
    rows = members[0]['active_rows']
    expected = [token * branch_stride for token in range(rows)]
    assert sorted(m['member'] for m in members) == expected, 'Missing argmax token member'
    for m in members:
        assert (ARGMAX_REDUCTION in m) == (m['member'] == expected[-1]), 'Wrong argmax reduction'
        if ARGMAX_REDUCTION in m:
            assert m[87] <= m[ARGMAX_REDUCTION] <= m[82], 'Argmax outside worker execution'


def validate_descriptor(decision, events, group, kind):
    """One scheduler enqueue, one worker item, one completion, one retirement."""
    sequence = decision['sequence']
    assert len(group) == decision['count'] > 0, ('Descriptor membership mismatch', sequence)
    assert events.keys() == set(DESCRIPTOR_EVENTS), ('Incomplete descriptor lifecycle', sequence)
    assert all(events[k][1] == decision['op_id'] for k in DESCRIPTOR_EVENTS)
    assert decision['reason'] in (1, 2), ('Expected a threshold or deadline', sequence)
    worker, expert = events[76][2:]
    assert all(m['expert'] == expert for m in group), ('Descriptor expert mismatch', sequence)
    assert all(events[k][2] == worker for k in (73, 74, 92)), ('Worker changed', sequence)
    enqueue, start, finish, publication, retire = (events[k][0] for k in DESCRIPTOR_EVENTS)
    assert decision['selected_ns'] <= enqueue <= start <= finish <= publication <= retire
    assert all(m['worker'] == worker and m['op_id'] == decision['op_id'] for m in group)
    for m in group:
        assert m[81] <= enqueue and start <= m[87] <= m[82] <= finish
        assert publication <= m[83] <= retire, ('Head/row released before completion', sequence)
    if kind == 'attention':
        # Selection records give the immutable descriptor order. Worker records
        # for each head bracket its actual native whole-chunk call.
        for previous, following in zip(group, group[1:]):
            assert previous[82] <= following[87], ('Overlapping attention calls', sequence)
        decision['token_head_pairs'] = sum(m['active_rows'] for m in group)
    elif kind == 'argmax':
        decision['reductions'] = sum(ARGMAX_REDUCTION in m for m in group)
    decision.update(pool_index=events[92][3], worker=worker, enqueued_ns=enqueue,
                    begin_ns=start, end_ns=finish, publication_probe_ns=publication,
                    retired_ns=retire, mixed_prefill_decode=len({m['active_rows'] > 1 for m in group}) > 1)


def validate_records(records, graph, mapping, manifest, member_branches=4):
    by_data = {row['data']: row for row in mapping}
    operators = {row['op_id']: row for row in manifest['families'] if row['op_id'] is not None}
    enabled_data = {d for row in manifest['families'] if row['enabled'] for d in row['data_ids']}
    argmax_by_slot = {by_data[d]['slot']: d for op in operators.values()
                      if op['enabled'] and op['kind'] == 'argmax' for d in op['data_ids']}
    members, logical, ordinary = {}, {}, {}
    latest_selection, descriptor_for_member = {}, {}
    decisions, descriptor_events, per_descriptor = {}, defaultdict(dict), defaultdict(list)
    for record in records:
        timestamp, kind, epoch, task, data, worker, extra = record[:7]
        assert record[11] == 1, 'Unpublished trace payload'
        if kind == 71:
            assert epoch not in decisions, 'Repeated physical descriptor sequence'
            decisions[epoch] = dict(sequence=epoch, op_id=task,
                count=extra & 65535, reason=extra >> 16, selected_ns=timestamp)
        elif kind in DESCRIPTOR_EVENTS:
            events = descriptor_events[epoch]
            assert kind not in events, ('Repeated descriptor event', epoch, kind)
            events[kind] = (timestamp, task, worker, extra)
        elif kind == 72:
            latest_selection[epoch, data] = extra
        elif kind in MEMBER_EVENTS or kind in (84, ARGMAX_REDUCTION):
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
            if kind == 80:
                # Attention uses token=0 for every head. Admission captures the
                # actual slot rows before a later epoch can reuse that storage.
                state['active_rows'] = extra >> 32
                assert state['active_rows'] >= 1, ('Missing chunk size at admission', key)
            elif kind == 81:
                descriptor_for_member[key] = latest_selection[epoch, data]
                per_descriptor[descriptor_for_member[key]].append(state)
            elif kind == 87:
                state['worker'] = worker
            elif kind == 82:
                assert state['worker'] == worker, ('Member finished on another worker', key)
            elif kind == ARGMAX_REDUCTION:
                assert operators[decoded['op_id']]['kind'] == 'argmax' and state['worker'] == worker
            elif kind == 83:
                state['remaining_after'] = decoded['remaining']
        elif kind in (4, 5) and data in by_data and data not in enabled_data:
            item = ordinary.setdefault((epoch, data), {'worker': worker})
            assert kind not in item, 'Repeated ordinary task execution'
            item[kind] = timestamp
        elif kind in (38, 39) and task in argmax_by_slot:
            # ContextIO saves a prediction (39) or prepares the next pass (38)
            # only after the previous argmax has retired every member of this slot.
            finished_epoch = epoch if kind == 39 else epoch - 1
            if finished_epoch:
                joined = logical.get((finished_epoch, argmax_by_slot[task]))
                assert joined is not None and joined <= timestamp, ('Slot advanced before argmax join', task, finished_epoch)
    per_logical = defaultdict(list)
    for key, member in members.items():
        assert all(kind in member for kind in MEMBER_EVENTS), ('Missing member lifecycle record', key)
        times = [member[kind] for kind in MEMBER_EVENTS]
        assert times == sorted(times), ('Member lifecycle ordering', key, times)
        assert member[83] <= logical[key[:2]], 'Logical join preceded member retirement'
        per_logical[key[:2]].append(member)
    starts, ends = {}, {}
    for key, group in per_logical.items():
        assert sorted(m['remaining_after'] for m in group) == list(range(len(group))), 'Join counter missed or repeated members'
        assert all(m['remaining'] == len(group) for m in group), 'Admission count differs from logical member count'
        assert len({m['active_rows'] for m in group}) == 1, ('Chunk length changed during a logical op', key)
        kind = operators[group[0]['op_id']]['kind']
        if kind == 'attention':
            # The native joined cache view is [1, page_size, KV heads, head_dim].
            num_heads = graph['all_data'][key[1]]['inputs'][1]['dims'][2]
            assert sorted(m['member'] for m in group) == list(range(num_heads)), ('Expected one member per KV head', key)
        elif kind == 'argmax':
            validate_argmax_pass(group, member_branches)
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
    assert decisions.keys() == descriptor_events.keys() == per_descriptor.keys()
    # Selection is recorded by one scheduler in increasing descriptor sequence.
    # Different sequences can reuse the same storage after its previous retirement.
    last_retirement = {}
    for sequence, decision in decisions.items():
        kind = operators[decision['op_id']]['kind']
        validate_descriptor(decision, descriptor_events[sequence], per_descriptor[sequence], kind)
        pool_index = decision['pool_index']
        assert last_retirement.get(pool_index, 0) <= decision['selected_ns'], ('Live descriptor reused', sequence)
        last_retirement[pool_index] = decision['retired_ns']
    assert len(per_logical) == len(logical)
    return dict(members=members, logical=logical, ordinary=ordinary, starts=starts,
                ends=ends, descriptors=decisions, descriptor_pool_reuses=len(decisions) - len(last_retirement),
                descriptor_for_member=descriptor_for_member, per_descriptor=per_descriptor,
                operators=operators, by_data=by_data)


def export_trace(buffer, graph, mapping, manifest, directory, *, member_branches=4, virtual_time=False):
    host = buffer.cpu()
    count, overflow = int(host[0, 0]), int(host[0, 1])
    assert 0 < count < host.shape[0] and overflow == 0, 'Empty or overflowing trace'
    return export_records(host[1:count + 1].tolist(), graph, mapping, manifest,
                          directory, member_branches, virtual_time=virtual_time)


def export_records(records, graph, mapping, manifest, directory, member_branches, *, virtual_time=False):
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'trace.csv').open('w') as stream:
        writer = csv.writer(stream)
        writer.writerow(FIELDS)
        writer.writerows(records)
    details = validate_records(records, graph, mapping, manifest, member_branches)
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
    for descriptor in details['descriptors'].values():
        op = details['operators'][descriptor['op_id']]
        worker = descriptor['worker']
        span(lane(('worker', worker), f'Worker {worker} actual execution'),
             op['name'] + ' / descriptor', descriptor['begin_ns'], descriptor['end_ns'], **descriptor)
    for (epoch, data), item in details['ordinary'].items():
        label = details['by_data'][data]['name']
        span(lane(('worker', item['worker']), f"Worker {item['worker']} actual execution"),
             label + ' / ordinary', item[4], item[5], epoch=epoch, data_id=data)
    for key, member in details['members'].items():
        epoch, data, flat = key
        row = details['by_data'][data]
        token, branch = divmod(flat, member_branches)
        kind = details['operators'][member['op_id']]['kind']
        ownership = (f'whole chunk / KV head {branch}' if kind == 'attention' else
                     f'token {token} / branch {branch}')
        track = lane(('member', data, flat), f"Slot {row['slot']} / {row['name']} / {ownership}")
        descriptor = details['descriptors'][details['descriptor_for_member'][key]]
        span(track, f'epoch {epoch} pending to retired', member[80], member[83],
             op_id=member['op_id'], active_rows=member['active_rows'], descriptor=descriptor['sequence'])
        span(track, 'pending', member[80], member[81])
        span(track, 'descriptor preparation', member[81], descriptor['enqueued_ns'])
        span(track, 'worker queue', descriptor['enqueued_ns'], descriptor['begin_ns'])
        span(track, 'CTA setup or earlier members', descriptor['begin_ns'], member[87])
        execution_label = 'containing native kernel call'
        if kind == 'attention':
            execution_label = 'native whole-chunk head call'
        elif kind == 'argmax':
            execution_label = ('descriptor execution / argmax row reduced' if ARGMAX_REDUCTION in member
                               else 'descriptor execution / argmax row skipped')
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
    bins_by_op = defaultdict(list)
    # Report the actual trace-marker counts. validate_descriptor checked each
    # sequence so an extra event cannot cancel a missing one in these totals.
    event_counts = Counter((row[3], row[1]) for row in records if row[1] in DESCRIPTOR_EVENTS)
    for descriptor in details['descriptors'].values():
        bins_by_op[descriptor['op_id']].append(descriptor)
    for op_id, op in details['operators'].items():
        bins = bins_by_op[op_id]
        if not bins:
            continue
        summary[op['name']] = dict(kind=op['kind'], op_id=op_id,
            physical_bins=len(bins), selected_members=sum(b['count'] for b in bins),
            mean_members_per_bin=sum(b['count'] for b in bins) / len(bins),
            physical_worker_items=event_counts[op_id, 73], queue_enqueues=event_counts[op_id, 76],
            completion_publications=event_counts[op_id, 92], descriptor_retirements=event_counts[op_id, 75],
            mixed_prefill_decode_descriptors=sum(b['mixed_prefill_decode'] for b in bins),
            worker_seconds=sum(b['end_ns'] - b['begin_ns'] for b in bins) / 1e9,
            threshold_dispatches=sum(b['reason'] == 1 for b in bins),
            timeout_dispatches=sum(b['reason'] == 2 for b in bins))
        if op['kind'] == 'attention':
            summary[op['name']]['token_head_pairs'] = sum(b['token_head_pairs'] for b in bins)
        elif op['kind'] == 'argmax':
            reductions = sum(b['reductions'] for b in bins)
            summary[op['name']].update(reductions=reductions,
                skipped_members=summary[op['name']]['selected_members'] - reductions)
    # One controller records retirements in handling order, including when
    # two timestamps tie. Compare that order with dispatch sequence per slot.
    retire_order = {row[2]: index for index, row in enumerate(records) if row[1] == 75}
    logical_descriptors = defaultdict(set)
    logical_kind = {}
    for key, sequence in details['descriptor_for_member'].items():
        logical_key = key[:2]
        logical_descriptors[logical_key].add(sequence)
        logical_kind[logical_key] = details['operators'][details['members'][key]['op_id']]['kind']
    split_by_kind = Counter()
    reversed_attention_joins = 0
    for key, sequences in logical_descriptors.items():
        if len(sequences) > 1:
            split_by_kind[logical_kind[key]] += 1
            if logical_kind[key] == 'attention' and sorted(sequences, key=retire_order.__getitem__) != sorted(sequences):
                reversed_attention_joins += 1
    attention = [family for family in summary.values() if family['kind'] == 'attention']
    num_descriptors = len(details['descriptors'])
    report = dict(passed=True, trace_format='all-ops-chunk-head-v3', records=len(records),
        member_branch_stride=member_branches,
        logical_tasks_split_across_descriptors=dict(split_by_kind),
        out_of_order_split_attention_joins=reversed_attention_joins,
        descriptors_mixing_prefill_decode=sum(s['mixed_prefill_decode_descriptors'] for s in summary.values()),
        attention_mixed_prefill_decode_descriptors=sum(s['mixed_prefill_decode_descriptors'] for s in attention),
        attention_token_head_pairs=sum(s['token_head_pairs'] for s in attention),
        descriptor_pool_reuses=details['descriptor_pool_reuses'],
        ordinary_task_executions=len(details['ordinary']),
        logical_binned_completions=len(details['logical']), members=len(details['members']),
        physical_bins=num_descriptors, physical_worker_items=sum(s['physical_worker_items'] for s in summary.values()),
        queue_enqueues=sum(s['queue_enqueues'] for s in summary.values()),
        completion_publications=sum(s['completion_publications'] for s in summary.values()),
        descriptor_retirements=sum(s['descriptor_retirements'] for s in summary.values()),
        by_family=summary,
        attention_execution='One worker CTA executes one native call per selected chunk/KV head in descriptor order',
        member_timing='87 to 82 brackets each attention head call and the containing worker execution for other members. Event 93 marks an actual argmax reduction.',
        queue_timing='76 and 92 are emitted immediately before the queue release operations')
    if virtual_time:
        from virtual_time import virtual_timeline
        timeline = virtual_timeline(records, details, member_branches)
        (out / 'virtual_time.json').write_text(json.dumps(timeline, indent=2) + '\n')
        report['virtual_time'] = timeline['summary']
        report['queue_timing'] = ('76 precedes worker-queue release. 74 marks worker work before the virtual '
                                  'wait. 92 records the completion-ring release wall sample after publication. '
                                  '97 carries its virtual sample to the controller.')
    (out / 'trace.perfetto.json').write_text(json.dumps(dict(traceEvents=events)))
    (out / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    return report
