import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from selector_analysis import analyze_selector, analyze_membership
from report import dense_summary, matched_run, write_report


class SelectorAccounting(unittest.TestCase):
    def fixture(self):
        phases=np.zeros((2,4,3),dtype=np.int64)
        phases[0]=[[3,3000,1000],[3,300,100],[3,0,0],[3,300,100]]
        phases[1]=[[2,2000,1000],[2,200,100],[2,800,400],[2,200,100]]
        stats=np.array([[3,12,5,0,0,0,0,0], [2,20,11,22,18,20,1,1]],dtype=np.int64)
        dispatch=dict(outcomes=dict(no_descriptor=4,no_eligible=3,published=2),
            rows=[dict(phase='selection',seconds=4000/1e9),dict(phase='selection',seconds=4000/1e9)])
        return phases,stats,dispatch

    def test_units_outcomes_and_overflow(self):
        p,s,d=self.fixture();r=analyze_selector(p,s,d,'histogram')
        self.assertTrue(r['passed'],r['checks'])
        self.assertEqual(r['rows'][0]['mean_us'],1)
        self.assertEqual(r['outcomes'][1]['oversized_fraction'],.5)
        self.assertEqual(r['outcomes'][1]['mean_selected_rows'],10)
        self.assertEqual(r['outcomes'][1]['threshold_winners'],1)
        self.assertEqual(r['outcomes'][1]['timeout_winners'],1)

    def test_missing_call_fails(self):
        p,s,d=self.fixture();p[1,3,0]-=1
        self.assertFalse(analyze_selector(p,s,d,'histogram')['passed'])

    def test_bad_overflow_and_nested_time_fail(self):
        p,s,d=self.fixture();s[1,6]=3
        self.assertFalse(analyze_selector(p,s,d,'histogram')['passed'])
        p,s,d=self.fixture();p[1,0,1]=10**9
        self.assertFalse(analyze_selector(p,s,d,'histogram')['passed'])

    def test_empty_work_is_valid(self):
        d=dict(outcomes=dict(no_descriptor=12,no_eligible=0,published=0),rows=[])
        self.assertTrue(analyze_selector(np.zeros((2,4,3),dtype=np.int64),
            np.zeros((2,8),dtype=np.int64),d,'histogram')['passed'])

    def test_fifo_phases_and_maintenance(self):
        p,s,d=self.fixture()
        result=analyze_selector(p,s,d,'fifo')
        self.assertTrue(result['passed'])
        self.assertEqual(result['rows'][2]['phase'],'collect_fifo_prefix')
        raw=np.array([[4,8000,3000,20],[2,1000,600,20]],dtype=np.int64)
        self.assertTrue(analyze_membership(raw,20,2)['passed'])
        raw[0,3]-=1
        self.assertFalse(analyze_membership(raw,20,2)['passed'])
        raw[0,3]+=1; raw[1,0]+=1
        self.assertFalse(analyze_membership(raw,20,2)['passed'])

    def test_fifo_winner_variants_use_the_same_phase_boundaries(self):
        p,s,d=self.fixture()
        baseline=analyze_selector(p,s,d,'fifo')
        for name in ('fifo_cached','fifo_cached_unchecked','fifo_hot'):
            result=analyze_selector(p,s,d,name)
            self.assertTrue(result['passed'])
            self.assertEqual(result['rows'],baseline['rows'])

    def test_report_uses_existing_latency_field_names(self):
        p,s,d=self.fixture();selector=analyze_selector(p,s,d,'histogram')
        report=dict(variant='diagnostic_histogram',selector='histogram',instrumentation='diagnostic',
            completion_budget=1,invocation_seconds=1,generated_tokens=663,passed=True,
            lifecycle=dict(statistics={name:dict(mean=1,p50=1,p95=1) for name in
                ('ttft_from_admission_s','ttft_from_invocation_s','per_request_mean_tpot_s')}),
            diagnostic=dict(selector=selector,dispatch=dict(**d,attempts=9,successes=2,
                failures=7,outer_seconds=.1),operators=[],concurrency=dict(mean_busy_workers=1),
                compute_done_to_handler_ms=dict(mean=.1),scheduler=[]))
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp);(output/'diagnostic_histogram').mkdir()
            (output/'diagnostic_histogram/report.json').write_text(json.dumps(report))
            write_report(output)
            text=(output/'REPORT.md').read_text()
            self.assertIn('1/2',text);self.assertIn('accumulate_bins',text)


class DenseReportMatching(unittest.TestCase):
    def fixture(self):
        reports = []
        for index, mode in enumerate(('none', 'qkv', 'wo', 'both')):
            for instrumentation in ('off', 'diagnostic'):
                reports.append(dict(selector='fifo_hot', completion_budget=16,
                    dense_mode=mode, dense_markers=True, dense_threshold=8,
                    dense_timeout_us=100, moe_threshold=8, moe_timeout_us=100,
                    instrumentation=instrumentation, passed=True,
                    same_tokens_as_preserved_control=True, same_graph_geometry_as_first=True,
                    consumed_rows=15, generated_tokens=7,
                    invocation_seconds=(2+index)*(1 if instrumentation == 'off' else 1.2),
                    diagnostic=dict(work=dict(passed=True, consumed_rows=15, rows=[]))))
        return reports

    def test_pairs_match_mode_selector_and_both_thresholds(self):
        reports = self.fixture()
        diagnostic = reports[7]
        control = matched_run(reports, diagnostic, mode='both', instrumentation='off')
        self.assertIs(control, reports[6])
        reports[6]['dense_threshold'] = 4
        self.assertIsNone(matched_run(reports, diagnostic, mode='both', instrumentation='off'))
        reports[6]['dense_threshold'] = 8
        reports[6]['selector'] = 'fifo'
        self.assertIsNone(matched_run(reports, diagnostic, mode='both', instrumentation='off'))

    def test_speedups_require_the_complete_validated_dataset(self):
        reports = self.fixture()
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            text = '\n'.join(dense_summary(output, reports))
            self.assertIn('0.400x', text)
            self.assertTrue(json.loads((output/'comparison.json').read_text())['passed'])
            reports[-1]['same_tokens_as_preserved_control'] = False
            text = '\n'.join(dense_summary(output, reports))
            self.assertNotIn('0.400x', text)
            self.assertIn('pending validation', text)
            self.assertFalse(json.loads((output/'comparison.json').read_text())['passed'])
            reports[-1]['same_tokens_as_preserved_control'] = True
            reports[-1]['diagnostic']['work']['consumed_rows'] = 14
            self.assertIn('pending validation', '\n'.join(dense_summary(output, reports)))

    def test_incomplete_comparison_keeps_available_timings(self):
        reports = self.fixture()[:2]
        with tempfile.TemporaryDirectory() as tmp:
            text = '\n'.join(dense_summary(Path(tmp), reports))
        self.assertIn('2.000000', text)
        self.assertIn('2.400000', text)
        self.assertIn('pending validation', text)

    def test_full_report_includes_matched_times_and_phase_rows(self):
        reports = self.fixture()
        phases, stats, dispatch = SelectorAccounting().fixture()
        selector = analyze_selector(phases, stats, dispatch, 'fifo_hot')
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            for report in reports:
                prefix = 'control' if report['instrumentation'] == 'off' else 'diagnostic'
                report['variant'] = f"{prefix}_fifo_hot_dense_{report['dense_mode']}"
                if prefix == 'control':
                    del report['diagnostic']
                else:
                    report['lifecycle'] = dict(statistics={name: dict(mean=1, p50=1, p95=1) for name in
                        ('ttft_from_admission_s', 'ttft_from_invocation_s', 'per_request_mean_tpot_s')})
                    report['diagnostic'].update(selector=selector, dispatch=dict(**dispatch,
                        attempts=9, successes=2, failures=7, outer_seconds=.1),
                        scheduler=[], concurrency=dict(mean_busy_workers=1),
                        compute_done_to_handler_ms=dict(mean=.1), operators=[dict(operator='qkv',
                            tasks=2, ordinary_tasks=0, batched_tasks=2, useful_rows=30,
                            prefill_rows=24, decode_rows=6, mean_useful_output_rows=15,
                            mixed_phase_descriptors=2, worker_seconds=.002,
                            prefill_worker_seconds=0, decode_worker_seconds=0, mixed_worker_seconds=.002)])
                    report['diagnostic']['work'].update(prefill_rows=12, decode_rows=3, graph_passes=6)
                directory = output/report['variant']
                directory.mkdir()
                (directory/'report.json').write_text(json.dumps(report))
            write_report(output)
            text = (output/'REPORT.md').read_text()
        self.assertIn('Matched uninstrumented invocation', text)
        self.assertIn('Prefill rows | Decode rows', text)
        self.assertIn('Mixed descriptors', text)
        self.assertIn('0.400x', text)


class DenseMeasurementConfiguration(unittest.TestCase):
    def test_legacy_names_and_four_control_then_diagnostic_order(self):
        from measure import run_cases
        variants = ['control_fifo_hot', 'diagnostic_fifo_hot']
        self.assertEqual(run_cases(variants, ['none']),
            [(variant, 'none', variant) for variant in variants])
        cases = run_cases(variants, ['none', 'qkv', 'wo', 'both'])
        self.assertEqual([case[0] for case in cases], [variants[0]]*4 + [variants[1]]*4)
        self.assertEqual(cases[0][2], 'control_fifo_hot_dense_none')
        self.assertEqual(cases[-1][2], 'diagnostic_fifo_hot_dense_both')
        self.assertEqual(run_cases(variants[:1], ['none'], True)[0][2], 'control_fifo_hot_dense_none')

    def test_diagnostic_flags_leave_the_policy_and_test_hooks_unchanged(self):
        from measure import compile_options
        args = SimpleNamespace(completion_budget=None, work_queue_capacity=1024,
                               control_queue_capacity=512, task_capacity=64)
        module = SimpleNamespace(get_compile_command=lambda: ['nvcc', 'source.cu'])
        probe_DIAGNOSTIC_ONLY = SimpleNamespace(data_ptr=lambda: 123)
        with tempfile.TemporaryDirectory() as tmp, patch(
                'measure.importlib.import_module', return_value=module):
            with compile_options(args, Path(tmp), None, 'control_fifo_hot'):
                control = module.get_compile_command()
            with compile_options(args, Path(tmp), probe_DIAGNOSTIC_ONLY, 'diagnostic_fifo_hot'):
                diagnostic = module.get_compile_command()
        extra = set(diagnostic) - set(control)
        self.assertIn('-DNAS_LATENCY_ADDRESS_DIAGNOSTIC_ONLY=123ULL', extra)
        self.assertIn('-DNAS_SELECTOR_BREAKDOWN_DIAGNOSTIC_ONLY=1', extra)
        self.assertTrue(all(flag.split('=')[0].endswith('_DIAGNOSTIC_ONLY') for flag in extra))
        self.assertEqual(control, [flag for flag in diagnostic if flag not in extra])
        self.assertFalse(any('_TEST_ONLY' in flag for flag in diagnostic))

    def test_dense_output_label_does_not_change_selector_compile_flags(self):
        from measure import compile_options
        args = SimpleNamespace(completion_budget=16, work_queue_capacity=1024, control_queue_capacity=512)
        module = SimpleNamespace(get_compile_command=lambda: ['nvcc', '-arch=sm_90a', 'source.cu'])
        original = module.get_compile_command
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)/'control_fifo_hot_dense_both'
            output.mkdir()
            with patch('measure.importlib.import_module', return_value=module):
                with compile_options(args, output, None, 'control_fifo_hot'):
                    command = module.get_compile_command()
                args.completion_budget = None
                with compile_options(args, output, None, 'control_fifo_hot'):
                    full_prefix = module.get_compile_command()
            self.assertIs(module.get_compile_command, original)
        self.assertIn('-DNAS_SELECTOR_FIFO=1', command)
        self.assertIn('-DNAS_FIFO_HOT_RECORDS=1', command)
        cap = '-DNAS_INVESTIGATE_COMPLETION_BUDGET_TEST_ONLY=16'
        self.assertIn(cap, command)
        self.assertEqual(full_prefix, [flag for flag in command if flag != cap])
        self.assertNotIn('-DNAS_LATENCY_PROBE_DIAGNOSTIC_ONLY=1', command)


if __name__=='__main__': unittest.main()
