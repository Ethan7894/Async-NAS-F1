#!/usr/bin/env python3
"""Check the three scheduler phases in an all_ops_bins --trace result directory.

trace.csv preserves the raw GPU buffer's atomic record indices. The wall clock
on eligibility and readiness records is deliberately backdated to the start of
the decision, so sorting records by timestamp would conceal an early enqueue.
"""
import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
import csv
from itertools import groupby
import json
from pathlib import Path
from typing import NamedTuple


READY, RESERVE, MEMBER, RETIRE, ENQUEUE, POLICY, WORKER_DONE = 70, 71, 72, 75, 76, 77, 92


class Marker(NamedTuple):
    index: int
    time: int
    worker: int
    op: int
    extra: int


def verify(path, workers, capacity, min_batches):
    markers = defaultdict(dict)
    member_indices = defaultdict(list)
    last_admission = {}
    phase_one_indices = []
    pool_events = []
    reservations, publications = [], []
    virtual_time = False
    with path.open(newline='') as stream:
        for index, row in enumerate(csv.DictReader(stream)):
            assert row['published'] == '1', ('incomplete trace record', index)
            kind = int(row['kind'])
            if kind == 94:
                virtual_time = True
            if kind in (READY, RETIRE):
                phase_one_indices.append(index)
            if kind == READY:
                last_admission[int(row['timestamp_ns'])] = index
            elif kind == MEMBER:
                member_indices[int(row['extra'])].append(index)
            elif kind in (POLICY, RESERVE, ENQUEUE, WORKER_DONE, RETIRE):
                seq = int(row['epoch'])
                assert kind not in markers[seq], ('duplicate event', seq, kind)
                markers[seq][kind] = Marker(index, int(row['timestamp_ns']), int(row['worker']),
                                           int(row['task_or_slot']), int(row['extra']))
                if kind == RESERVE:
                    reservations.append(seq)
                if kind == ENQUEUE:
                    publications.append(seq)
                if kind in (RESERVE, RETIRE):
                    pool_events.append((kind, seq))
    assert reservations == publications == list(range(1, len(markers) + 1)), 'sequence or publication order'
    assert reservations, 'empty dispatch trace'
    for seq, events in markers.items():
        assert events.keys() == {POLICY, RESERVE, ENQUEUE, WORKER_DONE, RETIRE}, ('missing lifecycle', seq)
        policy, reserve, enqueue, done, retire = [events[k] for k in (POLICY, RESERVE, ENQUEUE, WORKER_DONE, RETIRE)]
        assert policy.index < reserve.index < enqueue.index < retire.index, ('controller lifecycle order', seq)
        if virtual_time:
            # The worker emits 92 from a local copy after release. The controller
            # can already be retiring the descriptor when 92 claims its trace row.
            assert enqueue.time <= done.time <= retire.time, ('completion release wall time', seq)
        else:
            assert enqueue.index < done.index < retire.index, ('completion publication order', seq)
        assert len({m.op for m in events.values()}) == 1, ('operation changed', seq)
        assert 0 <= policy.worker < workers and policy.worker == reserve.worker == enqueue.worker == done.worker
        indices = member_indices[seq]
        assert len(indices) == (reserve.extra & 0xffff) and indices[0] > reserve.index, ('membership', seq)

    # Event 92 carries the descriptor index that the worker actually acquired.
    live, uses, free_at_reservation, peak = {}, Counter(), {}, 0
    for kind, seq in pool_events:
        descriptor = markers[seq][WORKER_DONE].extra
        assert 0 <= descriptor < capacity, ('descriptor index', seq, descriptor)
        if kind == RESERVE:
            assert descriptor not in live, ('live descriptor reuse', seq, descriptor)
            free_at_reservation[seq] = capacity - len(live)
            live[descriptor] = seq
            uses[descriptor] += 1
            peak = max(peak, len(live))
        else:
            assert live.pop(descriptor) == seq, ('retired generation', seq, descriptor)
    assert not live, 'live descriptors at shutdown'

    sizes = Counter()
    previous_publication = previous_cutoff = -1
    for cutoff, group in groupby(reservations, key=lambda seq: markers[seq][POLICY].time):
        batch = list(group)
        first, last = markers[batch[0]], markers[batch[-1]]
        assert cutoff > previous_cutoff, ('policy clock reversed', batch)
        first_reservation = first[POLICY].index
        assert max(previous_publication, last_admission.get(cutoff, -1)) < first_reservation, (
            'selection before previous publication or phase-1 admissions finished', batch)
        after = bisect_left(phase_one_indices, first_reservation)
        assert after == len(phase_one_indices) or phase_one_indices[after] > last[ENQUEUE].index, (
            'admission or retirement during selection/publication', batch)
        assert len(batch) <= free_at_reservation[batch[0]], ('turn exceeded its free descriptors', batch)
        assert max(member_indices[seq][-1] for seq in batch) < first[ENQUEUE].index, (
            'worker enqueue before all reservations and member captures', batch)
        assignments = [markers[seq][ENQUEUE].worker for seq in batch]
        assert assignments == [(assignments[0] + i) % workers for i in range(len(batch))], (
            'worker rotation', batch, assignments)
        sizes[len(batch)] += 1
        previous_publication, previous_cutoff = last[ENQUEUE].index, cutoff
    assert max(sizes) >= min_batches, ('requested multi-batch decision never occurred', min_batches)
    return dict(decisions=sum(sizes.values()), batches=len(reservations),
                decisions_by_batch_count={n: sizes[n] for n in range(1, max(sizes) + 1)},
                peak_live=peak, descriptor_reuses=sum(count - 1 for count in uses.values()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path, help='output directory from all_ops_bins/demo.py --trace')
    parser.add_argument('--min-batches', type=int, default=1, help='require a decision of at least this size per trial')
    args = parser.parse_args()
    env = json.loads((args.directory / 'environment.json').read_text())
    traces = sorted(args.directory.glob('trace_trial*/trace.csv'))
    if not traces:
        parser.error('no trace_trial*/trace.csv files in the supplied run directory')
    print(json.dumps({p.parent.name: verify(p, env['workers'], env['descriptors'], args.min_batches)
                      for p in traces}, indent=2))
