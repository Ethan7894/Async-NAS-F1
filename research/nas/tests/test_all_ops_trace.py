"""CPU trace-format tests, including op IDs above the former eight-bit limit."""
import importlib.util
from pathlib import Path
import unittest

SOURCE = Path(__file__).resolve().parents[1] / 'experiments/all_ops_bins/trace.py'
spec = importlib.util.spec_from_file_location('all_ops_trace', SOURCE)
trace = importlib.util.module_from_spec(spec)
spec.loader.exec_module(trace)


def extra(member, remaining, op=600, expert=0):
    return member | (remaining << 5) | (op << 11) | (expert << 22)


def fixture():
    records = []
    def record(ts, kind, epoch=1, task=2, data=0, worker=0, aux=0):
        records.append([ts, kind, epoch, task, data, worker, aux, 0, 0, 0, 0, 1])
    for member in (0, 1):
        record(1, 80, aux=extra(member, 2))
    record(2, 71, epoch=7, task=600, data=-1, aux=(1 << 16) | 2)
    for member in (0, 1):
        record(3, 72, aux=7)
        record(4, 81, aux=extra(member, 2))
    for member in (0, 1):
        record(5, 73, epoch=7, task=600, data=-1, worker=member)
        record(6, 87, worker=member, aux=extra(member, 2))
        record(8, 82, worker=member, aux=extra(member, 2))
        record(9, 74, epoch=7, task=600, data=-1, worker=member)
    record(10, 83, aux=extra(0, 1))
    record(11, 83, aux=extra(1, 0))
    record(12, 84, aux=extra(1, 0))
    record(13, 75, epoch=7, task=600, data=-1, aux=2)
    record(14, 4, task=3, data=1)
    record(15, 5, task=3, data=1)
    graph = {'data_edges': [{'src_data_id': 0, 'dst_data_id': 1}]}
    mapping = [dict(data=d, slot=0, resident=d, name='attention' if d == 0 else 'readout') for d in (0, 1)]
    manifest = {'families': [dict(op_id=600, family_id=0, data_ids=[0], enabled=True,
                                  name='layer47_attention', kind='attention'),
                              dict(op_id=None, family_id=1, data_ids=[1], enabled=False,
                                   name='readout', kind='ordinary')]}
    return records, graph, mapping, manifest


class TraceTests(unittest.TestCase):
    def test_extended_identity(self):
        decoded = trace.decode_member(extra(31, 32, 1023, 127))
        self.assertEqual(decoded, dict(member=31, remaining=32, op_id=1023, expert=127))

    def test_attention_descriptor_has_separate_member_executions(self):
        details = trace.validate_records(*fixture())
        self.assertEqual(len(details['physical']), 2)
        self.assertEqual(details['descriptors'][7]['count'], 2)
        self.assertEqual(details['descriptors'][7]['physical_work_items'], 2)

    def test_early_join_rejected(self):
        records, graph, mapping, manifest = fixture()
        next(row for row in records if row[1] == 84)[0] = 9
        with self.assertRaises(AssertionError):
            trace.validate_records(records, graph, mapping, manifest)


if __name__ == '__main__':
    unittest.main()
