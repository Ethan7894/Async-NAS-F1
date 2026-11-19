"""Known timings test the metric definitions without requiring a GPU."""
from pathlib import Path
import tempfile
import unittest
import numpy as np
from analyze import analyze_diagnostic, analyze_lifecycle, analyze_work, concurrency, operator_timings, save


class DenseWorkAccounting(unittest.TestCase):
    def fixture(self, mode):
        lifecycle = dict(consumed_rows=15, requests=[
            dict(slot=0, graph_passes=2, consumed_rows=5, prompt_length=4),
            dict(slot=1, graph_passes=4, consumed_rows=10, prompt_length=8)])
        enabled = {'gate_up', 'down'}
        if mode in ('qkv', 'both'):
            enabled.add('qkv')
        if mode in ('wo', 'both'):
            enabled.add('projected')
        mapping, records = [], []

        def record(batch, identity, rows, prefill, slot=-1):
            value = np.zeros(16, dtype=np.int64)
            value[:5] = [10_000_000, 11_000_000, 9_000_000, 12_000_000, 13_000_000]
            value[5:10] = [batch, identity, 1, rows, prefill]
            value[11] = slot
            records.append(value)

        for layer in range(2):
            for kind, operator, branches in ((0, 'gate_up', 8), (1, 'down', 8),
                                              (2, 'qkv', 1), (3, 'projected', 1)):
                for slot, passes in ((0, (4, 1)), (1, (4, 4, 1, 1))):
                    identity = len(mapping)
                    mapping.append(dict(data=identity, slot=slot, layer=layer, operator=operator))
                    if operator not in enabled:
                        for active in passes:
                            record(0, identity, active, active if active > 1 else 0, slot)
                if operator in enabled:
                    remaining, prefill = 15*branches, 12*branches
                    while remaining:
                        rows = min(16, remaining)
                        captured_prefill = min(rows, prefill)
                        record(1, 4*layer+kind, rows, captured_prefill)
                        remaining -= rows
                        prefill -= captured_prefill
        for slot, passes in ((0, (4, 1)), (1, (4, 4, 1, 1))):
            identity = len(mapping)
            mapping.append(dict(data=identity, slot=slot, layer=None, operator='last_hidden'))
            for active in passes:
                record(0, identity, active, active if active > 1 else 0, slot)
        return np.asarray(records), mapping, lifecycle

    def test_all_four_modes_keep_the_same_logical_rows(self):
        for mode in ('none', 'qkv', 'wo', 'both'):
            with self.subTest(mode=mode):
                records, mapping, lifecycle = self.fixture(mode)
                result = analyze_work(records, mapping, lifecycle, mode)
                self.assertTrue(result['passed'], result['checks'])
                self.assertEqual((result['consumed_rows'], result['prefill_rows'], result['decode_rows']), (15, 12, 3))
                for row in result['rows']:
                    branches = 8 if row['operation'] in ('W13', 'W2') else 1
                    self.assertEqual(row['useful_rows'], 30*branches)
                    self.assertEqual(row['prefill_rows'], 24*branches)
                    self.assertEqual(row['decode_rows'], 6*branches)
                    self.assertEqual(row['useful_rows'], row['expected_useful_rows'])
                    if branches == 1:
                        enabled = mode == 'both' or mode == ('qkv' if row['operation'] == 'QKV' else 'wo')
                        self.assertEqual(row['ordinary_tasks'], 0 if enabled else 12)
                        self.assertEqual(row['batched_tasks'], 2 if enabled else 0)
                        self.assertEqual(row['mixed_phase_descriptors'], 2 if enabled else 0)

    def test_counts_cannot_move_between_layers(self):
        records, mapping, lifecycle = self.fixture('both')
        first = np.flatnonzero((records[:, 5] == 1) & (records[:, 6] == 0))[0]
        records[first, 6] = 4
        result = analyze_work(records, mapping, lifecycle, 'both')
        self.assertFalse(result['checks']['W13_branch_rows_exact'])
        self.assertFalse(result['passed'])

    def test_mode_mismatch_and_missing_dense_work_fail(self):
        records, mapping, lifecycle = self.fixture('both')
        result = analyze_work(records, mapping, lifecycle, 'none')
        self.assertFalse(result['checks']['ordinary_execution_counts_exact'])
        self.assertFalse(result['checks']['QKV_branch_rows_exact'])
        first = np.flatnonzero((records[:, 5] == 1) & (records[:, 6] == 2))[0]
        records[first, 8] -= 1
        self.assertFalse(analyze_work(records, mapping, lifecycle, 'both')['checks']['QKV_branch_rows_exact'])

    def test_active_rows_phase_and_ownership_are_checked(self):
        records, mapping, lifecycle = self.fixture('none')
        ordinary = np.flatnonzero(records[:, 5] == 0)[0]
        changed = records.copy()
        changed[ordinary, 8] -= 1
        self.assertFalse(analyze_work(changed, mapping, lifecycle, 'none')['checks']['ordinary_active_rows_exact'])
        changed = records.copy()
        changed[ordinary, 11] = 15
        self.assertFalse(analyze_work(changed, mapping, lifecycle, 'none')['checks']['ordinary_slot_ownership'])
        changed = records.copy()
        changed[0, 9] -= 1
        self.assertFalse(analyze_work(changed, mapping, lifecycle, 'none')['checks']['W13_prefill_rows_exact'])

    def test_mixed_time_and_rows_are_reported_without_phase_apportionment(self):
        records, mapping, _ = self.fixture('both')
        rows = {row['operator']: row for row in operator_timings(records, mapping)}
        for name in ('qkv', 'projected'):
            row = rows[name]
            self.assertEqual((row['useful_rows'], row['prefill_rows'], row['decode_rows']), (30, 24, 6))
            self.assertEqual(row['mixed_phase_descriptors'], 2)
            self.assertAlmostEqual(row['mixed_worker_seconds'], .002)
            self.assertEqual(row['prefill_worker_seconds'], 0)
            self.assertEqual(row['decode_worker_seconds'], 0)
        self.assertEqual(rows['last_hidden']['useful_rows'], 6)
        self.assertEqual(rows['last_hidden']['prefill_rows'], 3)
        self.assertEqual(rows['last_hidden']['decode_rows'], 3)

    def test_chunk_readout_counts_active_tokens_and_one_argmax_per_pass(self):
        records, mapping, _ = self.fixture('both')
        for name, expected_rows in [('readout_norm', 15), ('readout_logits', 15),
                                    ('predicted_tokens', 6)]:
            with self.subTest(operator=name):
                # Reuse the same six passes, including three four-token chunks.
                current = [dict(node, operator=name) if node['operator'] == 'last_hidden'
                           else node for node in mapping]
                timings = operator_timings(records, current)
                row = next(row for row in timings if row['operator'] == name)
                self.assertEqual(row['useful_rows'], expected_rows)

    def test_diagnostics_preserve_overflow_and_worker_count_checks(self):
        records, mapping, lifecycle = self.fixture('both')
        for index, record in enumerate(records):
            begin = 1_000_000_000 + index*10_000
            record[:5] = [begin, begin+1000, begin-100, begin+1100, begin+1200]
        raw = dict(header=np.array([999_999_000, 1_001_000_000, 999_999_000, 1_001_000_000]),
            worker_counts=np.zeros((16, 2), dtype=np.int64),
            scheduler=np.zeros((8, 2, 3), dtype=np.int64),
            dispatch=np.zeros((3, 4, 3), dtype=np.int64))
        for worker in range(16):
            raw[f'worker_{worker}'] = records[worker::16]
            raw['worker_counts'][worker, 0] = len(records[worker::16])
        batches = int((records[:, 5] == 1).sum())
        raw['scheduler'][6, 1] = [batches, 10*batches, 10]
        raw['dispatch'][2] = [batches, batches, 1]
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            save(directory/'latency.json', lifecycle)
            np.savez(directory/'measurements.npz', **raw)
            result = analyze_diagnostic(directory, mapping, .001001, dense_mode='both')
            self.assertTrue(result['passed'], result['checks'])
            raw['worker_counts'][0, 1] = 1
            np.savez(directory/'measurements.npz', **raw)
            self.assertFalse(analyze_diagnostic(directory, mapping, .001001,
                dense_mode='both')['checks']['no_overflow'])
            raw['worker_counts'][0, 1] = 0
            raw['worker_counts'][0, 0] += 1
            np.savez(directory/'measurements.npz', **raw)
            result = analyze_diagnostic(directory, mapping, .001001, dense_mode='both')
            self.assertFalse(result['checks']['count_matches'])
            self.assertFalse(result['checks']['worker_counts_match'])


def main():
    with tempfile.TemporaryDirectory() as temporary:
        p=Path(temporary)
        passes=np.zeros((64,64,16),dtype=np.int64)
        tokens=np.zeros((64,64,4),dtype=np.int64)
        admissions=np.zeros((64,4),dtype=np.int64)
        history=np.full((64,64),-1,dtype=np.int64)
        history[:,:3]=[10,11,99]
        prompts=[]
        for request in range(64):
            slot=request%16
            admitted=((request//16)*1000+slot+1)*1_000_000_000
            admissions[request]=[admitted,slot,1,0]
            prompts.append(dict(request=request,length=4,token_ids=[1,2,3,4]))
            for j,position in enumerate((0,4,5)):
                r=passes[request,position]
                r[0]=admitted+(1_000_000_000,2_200_000_000,4_200_000_000)[j]
                r[1]=admitted+(2_000_000_000,4_000_000_000,7_000_000_000)[j]
                r[2:6]=[slot,j+1,4 if j==0 else 1,(10,11,99)[j]]
                r[6:10]=[1,2,3,4] if j==0 else [(10,11)[j-1],-1,-1,-1]
                r[10:12]=1
                tokens[request,j]=[admitted+(2_100_000_000,4_100_000_000,7_100_000_000)[j],
                                   (10,11,99)[j],slot,j+1]
        header=np.array([1_000_000_000,3_100_000_000_000,0,0,0,0,0,0],dtype=np.int64)
        np.savez(p/'measurements.npz',header=header,admissions=admissions,passes=passes,tokens=tokens)
        result=analyze_lifecycle(p,dict(prompts=prompts,eos_token_id=99),history,np.full(64,3))
        assert result['passed'],result['requests'][0]
        stats=result['statistics']
        assert abs(stats['ttft_from_admission_s']['mean']-2.1)<1e-10
        assert stats['all_intertoken_intervals_s']['mean']==2.5
        assert stats['per_request_mean_tpot_s']['mean']==2.5
        assert stats['intertoken_intervals_excluding_eos_s']['mean']==2.0
        busy=concurrency(np.array([[10_000_000_000,12_000_000_000],
                                   [11_000_000_000,13_000_000_000]],dtype=np.int64),0,20_000_000_000)
        assert busy['at_least_one_task_s']==3 and busy['mean_busy_workers']==.2
        save(Path(__file__).resolve().parents[1]/'review/analysis_tests.json',dict(passed=True,
            admission_ttft_s=2.1,tpot_s=2.5,excluding_eos_interval_s=2.,union_compute_s=3.,mean_workers=.2))
        print('PASS: TTFT, queue exclusion, TPOT, EOS, feedback, and worker interval union')

if __name__=='__main__':main()
