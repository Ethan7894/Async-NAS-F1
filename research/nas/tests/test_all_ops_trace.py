"""CPU trace tests for mixed chunks, queue publication, and out-of-order head joins."""
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

SOURCE = Path(__file__).resolve().parents[1] / 'experiments/all_ops_bins/trace.py'
spec = importlib.util.spec_from_file_location('all_ops_trace', SOURCE)
trace = importlib.util.module_from_spec(spec)
spec.loader.exec_module(trace)
spec = importlib.util.spec_from_file_location('all_ops_virtual_time', SOURCE.with_name('virtual_time.py'))
virtual = importlib.util.module_from_spec(spec)
spec.loader.exec_module(virtual)


def extra(member, remaining, op=600, expert=0):
    return member | (remaining << 5) | (op << 11) | (expert << 22)


def fixture():
    """A four-token slot and a decode slot share one descriptor; the latter splits."""
    records = []
    def record(ts, kind, epoch=1, task=2, data=0, worker=0, aux=0):
        records.append([ts, kind, epoch, task, data, worker, aux, 0, 0, 0, 0, 1])
    for data, rows in enumerate((4, 1)):
        for head in (0, 1):
            record(1, 80, data=data, aux=(rows << 32) | extra(head, 2))

    def descriptor(seq, worker, selected, start, members):
        record(selected, 71, seq, 600, -1, worker, (1 << 16) | len(members))
        for data, head in members:
            record(selected + 1, 72, data=data, aux=seq)
            record(selected + 1, 81, data=data, aux=extra(head, 2))
        record(selected + 2, 76, seq, 600, -1, worker)
        record(start, 73, seq, 600, -1, worker)
        for index, (data, head) in enumerate(members):
            record(start + 2 * index + 1, 87, data=data, worker=worker, aux=extra(head, 2))
            record(start + 2 * index + 2, 82, data=data, worker=worker, aux=extra(head, 2))
        finish = start + 2 * len(members) + 1
        record(finish, 74, seq, 600, -1, worker)
        record(finish + 1, 92, seq, 600, -1, worker, worker)

    descriptor(7, 0, 2, 30, [(0, 0), (0, 1), (1, 0)])
    descriptor(8, 1, 10, 15, [(1, 1)])
    record(20, 83, data=1, aux=extra(1, 1))
    record(21, 75, 8, 600, -1, -1, 1)
    record(40, 83, data=0, aux=extra(0, 1))
    record(41, 83, data=0, aux=extra(1, 0))
    record(41, 84, data=0, aux=extra(1, 0))
    record(42, 83, data=1, aux=extra(0, 0))
    record(42, 84, data=1, aux=extra(0, 0))
    record(43, 75, 7, 600, -1, -1, 3)
    for data in (2, 3):
        record(44, 4, data=data)
        record(45, 5, data=data)
    records.sort(key=lambda r: r[0])
    graph = dict(all_data=[{'inputs': [{}, {'dims': [1, 64, 2, 128]}]} for _ in range(2)],
                 data_edges=[{'src_data_id': slot, 'dst_data_id': slot + 2} for slot in (0, 1)])
    mapping = [dict(data=d, slot=d % 2, resident=d // 2, name='attention' if d < 2 else 'W_O') for d in range(4)]
    manifest = {'families': [dict(op_id=600, family_id=0, data_ids=[0, 1], enabled=True,
                                  name='layer47_attention', kind='attention'),
                              dict(op_id=None, family_id=1, data_ids=[2, 3], enabled=False,
                                   name='W_O', kind='ordinary')]}
    return records, graph, mapping, manifest


class TraceTests(unittest.TestCase):
    def test_descriptor_expert_matches_every_member(self):
        records, graph, mapping, manifest = fixture()
        enqueue = next(row for row in records if row[1] == 76)
        enqueue[6] = 7  # All members of this attention bin belong to expert zero.
        with self.assertRaisesRegex(AssertionError, 'Descriptor expert mismatch'):
            trace.validate_records(records, graph, mapping, manifest)

    def test_virtual_export_keeps_exact_cutoffs_and_member_order(self):
        # Wall time advances 105 ns during pauses and 20 ns between them.
        rows = [(1000, 94, 1, 0, -1, 2, 0),
                (1002, 38, 1, 0, -1, -1, 0), (1003, 38, 1, 1, -1, -1, 64),
                (1000, 77, 1, 99, 1, 0, 5), (1100, 95, 1, 0, 20, -1, 0),
                (1120, 94, 2, 20, 20, 1, 0), (1121, 96, 1, 0, 3, 0, 18),
                (1122, 97, 1, 15, 19, 0, 20), (1123, 75, 1, 99, -1, -1, 2),
                (1125, 95, 2, 20, -1, -1, 0)]
        details = dict(descriptors={1: dict(op_id=99, worker=0, pool_index=0)},
                       operators={99: dict(name='gate_up')}, by_data={0: dict(slot=0), 1: dict(slot=1)},
                       per_descriptor={1: [dict(expert=5, data=d, epoch=1, member=4) for d in (1, 0)]})
        timeline = virtual.virtual_timeline(rows, details, 4)
        summary = timeline['summary']
        self.assertEqual([summary[k] for k in ('scheduler_wall_ns', 'frozen_ns', 'virtual_elapsed_ns')],
                         [125, 105, 20])
        self.assertEqual(timeline['decisions'][1]['armed_deadline_virtual_ns'], 20)
        batch, = timeline['batches']
        self.assertEqual([m['request'] for m in batch['members']], [1, 0])
        self.assertEqual(batch['target_to_decision_ns'], 2)
        changed = dict(batch, start_virtual_ns=4, finish_target_ns=19)
        self.assertIsNone(virtual.first_difference([batch], [changed], virtual.IDENTITY))
        self.assertEqual(virtual.first_difference([batch], [changed], virtual.TIMES)['sequence'], 1)
        # Reversing an immutable member ordering is a different dispatch even
        # when all the worker's measured times agree.
        changed = dict(batch, members=list(reversed(batch['members'])))
        self.assertEqual(virtual.first_difference([batch], [changed], virtual.IDENTITY)['fields'], ['members'])

    def test_argmax_reduces_only_the_last_active_member(self):
        for rows in (1, 4):
            with self.subTest(active_rows=rows):
                members = [{'member': token * 4, 'active_rows': rows, 87: 10, 82: 20}
                           for token in range(rows)]
                members[-1][trace.ARGMAX_REDUCTION] = 15
                trace.validate_argmax_pass(members, branch_stride=4)
                if rows > 1:
                    members[0][trace.ARGMAX_REDUCTION] = 12
                    with self.assertRaisesRegex(AssertionError, 'Wrong argmax reduction'):
                        trace.validate_argmax_pass(members, branch_stride=4)
                    del members[0][trace.ARGMAX_REDUCTION]
                del members[-1][trace.ARGMAX_REDUCTION]
                with self.assertRaisesRegex(AssertionError, 'Wrong argmax reduction'):
                    trace.validate_argmax_pass(members, branch_stride=4)

    def test_extended_identity(self):
        decoded = trace.decode_member(extra(31, 32, 1023, 127))
        self.assertEqual(decoded, dict(member=31, remaining=32, op_id=1023, expert=127))

    def test_one_physical_item_per_descriptor(self):
        with TemporaryDirectory() as directory:
            report = trace.export_records(*fixture(), directory, member_branches=2)
        family = report['by_family']['layer47_attention']
        self.assertEqual(family['selected_members'], 4)
        for key in ('physical_bins', 'physical_worker_items', 'queue_enqueues',
                    'completion_publications', 'descriptor_retirements'):
            self.assertEqual(family[key], 2)
        self.assertEqual(report['attention_token_head_pairs'], 10)
        self.assertEqual(report['attention_mixed_prefill_decode_descriptors'], 1)
        self.assertEqual(report['out_of_order_split_attention_joins'], 1)

    def test_missing_or_duplicate_physical_event_rejected(self):
        for kind in trace.DESCRIPTOR_EVENTS:
            with self.subTest(kind=kind):
                records, graph, mapping, manifest = fixture()
                event = next(row for row in records if row[1] == kind)
                records.remove(event)
                with self.assertRaises(AssertionError):
                    trace.validate_records(records, graph, mapping, manifest)
                records.extend([event, event])
                with self.assertRaises(AssertionError):
                    trace.validate_records(records, graph, mapping, manifest)

    def test_early_wo_rejected_after_first_descriptor_retires(self):
        records, graph, mapping, manifest = fixture()
        next(r for r in records if r[1] == 4 and r[4] == 3)[0] = 22
        with self.assertRaisesRegex(AssertionError, 'dependency join'):
            trace.validate_records(records, graph, mapping, manifest)

    def test_live_pool_index_cannot_be_reused(self):
        records, graph, mapping, manifest = fixture()
        next(r for r in records if r[1] == 92 and r[2] == 8)[6] = 0
        with self.assertRaisesRegex(AssertionError, 'Live descriptor reused'):
            trace.validate_records(records, graph, mapping, manifest)

    def test_early_join_rejected(self):
        records, graph, mapping, manifest = fixture()
        next(row for row in records if row[1] == 84)[0] = 9
        with self.assertRaises(AssertionError):
            trace.validate_records(records, graph, mapping, manifest)


if __name__ == '__main__':
    unittest.main()
