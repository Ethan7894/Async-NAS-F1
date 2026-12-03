"""Decode the offline clock and compare traced live runs against zero delay."""
import argparse
from itertools import zip_longest
import json
from pathlib import Path
from statistics import median


def virtual_timeline(records, details, member_branches):
    """Scheduler records are in controller order. All record timestamps are wall ns."""
    decisions, batches, passes, admissions = [], {}, {}, []
    turn = None
    for row in records:
        wall, kind, seq, task, data, worker, extra = row[:7]
        if kind == 94:  # Entry after bootstrap/pause.
            assert turn is None and seq == len(decisions) + 1, ('missing decision', seq)
            deadline = None if data == -1 else data
            if decisions:
                previous = decisions[-1]
                gap = wall - previous['resume_wall_ns']
                assert gap >= 0 and task == previous['cutoff_virtual_ns'] + gap
                assert deadline == previous['next_deadline_virtual_ns']
            else:
                assert task == 0, 'bootstrap must freeze at virtual time zero'
            turn = dict(decision=seq, wake={1: 'completion', 2: 'control', 3: 'deadline'}[worker],
                        cutoff_wall_ns=wall, cutoff_virtual_ns=task,
                        armed_deadline_virtual_ns=deadline, issued=[], retired=[])
            if turn['wake'] == 'deadline':
                assert deadline is not None and deadline <= task
                turn['deadline_wake_lag_ns'] = task - deadline
            decisions.append(turn)
        elif kind == 95:  # Exact point of resume, including shutdown.
            assert turn and seq == turn['decision'] and task == turn['cutoff_virtual_ns']
            assert wall >= turn['cutoff_wall_ns']
            turn.update(resume_wall_ns=wall, frozen_ns=wall - turn['cutoff_wall_ns'],
                        next_deadline_virtual_ns=None if data == -1 else data)
            turn = None
        elif kind == 38:  # ContextIO pass address is request * 64 + first token position.
            assert (task, seq) not in passes
            request, position = divmod(extra, 64)
            passes[task, seq] = request, position
            if position == 0:
                assert turn and request == len(admissions), ('offline admission order', request)
                admissions.append(dict(request=request, slot=task, epoch=seq, decision=turn['decision']))
        elif kind == 70:  # Wall timestamp at which the readiness clock was sampled.
            assert turn and wall == turn['cutoff_wall_ns']
        elif kind == 77:  # Reserved by the controller in FIFO selection order.
            assert turn and wall == turn['cutoff_wall_ns'] and seq == len(batches) + 1
            descriptor = details['descriptors'][seq]
            assert descriptor['op_id'] == task and descriptor['worker'] == worker
            ordered = []
            for m in details['per_descriptor'][seq]:
                assert m['expert'] == extra, ('mixed experts', seq)
                slot = details['by_data'][m['data']]['slot']
                request, position = passes[slot, m['epoch']]
                token, branch = divmod(m['member'], member_branches)
                ordered.append(dict(slot=slot, epoch=m['epoch'], data_id=m['data'],
                                    request=request, pass_position=position, token=token, branch=branch))
            batches[seq] = dict(sequence=seq, issue_decision=turn['decision'], op_id=task,
                                operation=details['operators'][task]['name'], expert=extra,
                                worker=worker, pool_index=descriptor['pool_index'],
                                members=ordered, issue_virtual_ns=turn['cutoff_virtual_ns'])
            turn['issued'].append(seq)
        elif kind == 96:  # Worker values acquired via the matching ring publication.
            batch = batches[seq]
            assert turn and batch['worker'] == worker and batch['issue_virtual_ns'] == task
            assert 'start_virtual_ns' not in batch and 0 <= task <= data < extra
            batch.update(start_virtual_ns=data, finish_target_ns=extra)
        elif kind == 97:
            batch = batches[seq]
            assert turn and turn['cutoff_virtual_ns'] == extra and batch['worker'] == worker
            assert 'wall_service_ns' not in batch and task == batch['finish_target_ns'] - batch['start_virtual_ns']
            assert batch['finish_target_ns'] <= data <= extra, ('publication outside eligible interval', seq)
            batch.update(wall_service_ns=task, publication_virtual_ns=data, retire_cutoff_virtual_ns=extra,
                         target_to_decision_ns=extra - batch['finish_target_ns'], retire_decision=turn['decision'])
        elif kind == 75:
            assert turn and batches[seq]['retire_decision'] == turn['decision']
            turn['retired'].append(seq)

    assert decisions and turn is None and batches.keys() == details['descriptors'].keys()
    retired = [seq for d in decisions for seq in d['retired']]
    assert sorted(retired) == list(batches), 'missing or duplicate generation at shutdown'
    for i, d in enumerate(decisions):
        order = [(batches[seq]['finish_target_ns'], seq) for seq in d['retired']]
        assert order == sorted(order), ('retirement order', d['decision'])
        if order:
            assert i > 0 and decisions[i - 1]['cutoff_virtual_ns'] < order[0][0], 'due generation missed a cutoff'
        if d['wake'] == 'completion':
            assert order, 'published completion woke a turn without a due descriptor'

    elapsed = decisions[-1]['cutoff_virtual_ns']
    frozen = sum(d['frozen_ns'] for d in decisions)
    wall_span = decisions[-1]['resume_wall_ns'] - decisions[0]['cutoff_wall_ns']
    assert elapsed + frozen == wall_span, 'scheduler clock accounting'
    completion_lags = [batches[seq]['target_to_decision_ns'] for d in decisions
                       if d['wake'] == 'completion' for seq in d['retired']]
    summary = dict(decisions=len(decisions), batches=len(batches), admitted_requests=len(admissions),
                   virtual_elapsed_ns=elapsed,
                   frozen_ns=frozen, scheduler_wall_ns=wall_span,
                   median_wall_service_ns=median(b['wall_service_ns'] for b in batches.values()),
                   median_completion_wake_target_lag_ns=median(completion_lags) if completion_lags else None,
                   max_completion_wake_target_lag_ns=max(completion_lags, default=None))
    return dict(summary=summary, decisions=decisions, admissions=admissions, batches=list(batches.values()))


IDENTITY = ('sequence', 'op_id', 'expert', 'worker', 'members')
TIMES = ('issue_virtual_ns', 'start_virtual_ns', 'finish_target_ns')


def first_difference(zero, delayed, fields):
    for a, b in zip_longest(zero, delayed):
        if a is None or b is None:
            return dict(sequence=(a or b)['sequence'], fields=['dispatch_present'], zero=a, delayed=b)
        changed = [key for key in fields if a[key] != b[key]]
        if changed:
            return dict(sequence=a['sequence'], fields=changed, zero=a, delayed=b)
    return None


def read(path):
    return json.loads(path.read_text())


def compare(zero, delayed):
    dirs = [zero, *delayed]
    inputs = {name: read(zero / name) for name in ('prompts.json', 'families.json', 'native_graph.json')}
    environment = read(zero / 'environment.json')
    assert environment['virtual_time'] and environment['decision_delay_us'] == 0
    geometry = ('mode', 'seed', 'layers', 'kv_heads', 'q_per_kv', 'P', 'H', 'I', 'top_k',
                'slots', 'workers', 'descriptors', 'requests', 'projection_threshold',
                'projection_timeout_us', 'row_threshold', 'row_timeout_us', 'trace', 'wake_stats')
    reports = {}
    zero_trials = read(zero / 'report.json')['trials']
    for path in dirs:
        env = read(path / 'environment.json')
        delay = env['decision_delay_us']
        assert env['virtual_time'] and delay not in reports
        assert all(env[k] == environment[k] for k in geometry), 'graph settings changed'
        assert all(read(path / name) == value for name, value in inputs.items()), 'graph or input changed'
        trials = read(path / 'report.json')['trials']
        assert len(trials) == len(zero_trials) > 0, 'trial count mismatch'
        reports[delay] = []
        first_trial = None
        for index, trial in enumerate(trials):
            assert trial['trial'] == index and trial['passed'] and trial['reference_passed']
            native = trial['native_comparison']
            assert native and all(native[k] for k in ('lengths_equal', 'tokens_equal', 'finite_mask_equal',
                                                       'hidden_within_tolerance')), 'preserved baseline mismatch'
            filename = Path(f'trace_trial{index}') / 'virtual_time.json'
            result = read(path / filename)
            assert result['summary']['admitted_requests'] == env['requests']
            assert all(b['worker'] == (b['sequence'] - 1) % env['workers'] for b in result['batches'])
            item = dict(trial=index, wall_invocation_ms=trial['invocation_ms'], **result['summary'],
                        generated_tokens=trial['generated_tokens'], native_comparison=native,
                        repeat_comparison=trial['repeat_comparison'],
                        reference_passed=trial['reference_passed'], reference_max_hidden_abs_error=trial['max_hidden_abs_error'])
            if first_trial is None:
                first_trial = result['batches']
            else:
                item['first_repeat_dispatch_difference'] = first_difference(first_trial, result['batches'], IDENTITY)
                item['first_repeat_virtual_timestamp_difference'] = first_difference(first_trial, result['batches'], TIMES)
            if path != zero:
                base = read(zero / filename)['batches']
                item['first_dispatch_difference'] = first_difference(base, result['batches'], IDENTITY)
                item['first_virtual_timestamp_difference'] = first_difference(base, result['batches'], TIMES)
            reports[delay].append(item)
    return reports


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('zero', type=Path, help='Traced zero-delay graph output')
    parser.add_argument('delayed', nargs='+', type=Path, help='Matched delayed graph outputs')
    args = parser.parse_args()
    print(json.dumps(compare(args.zero, args.delayed), indent=2))
