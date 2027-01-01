#!/usr/bin/env python3
"""Small seeded transformer: native prefill, autoregressive decode, and replacement.

This is a correctness harness, not a checkpoint or throughput benchmark. Every
mode uses the same two-layer native graph and weights. Only concrete-family
bin enablement differs. No CPU iteration loop launches individual passes.
"""
import argparse
from contextlib import contextmanager
import importlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import traceback

HERE = Path(__file__).resolve().parent
NAS = HERE.parents[1]
ROOT = NAS.parents[1]
P, H, I, E, R, LAYERS = 4, 512, 128, 128, 2, 2
KV_HEADS, G, D, VOCAB, EOS = 4, 4, 128, 512, 7
SEED = 22018


def save(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def graph_module():
    path = HERE.parent / 'qwen_decoder_layer/demo.py'
    spec = importlib.util.spec_from_file_location('all_ops_qwen_graph', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # Reuse the model builder; only dimensions/weights are synthetic and small.
    module.H, module.I, module.E, module.TOP_K = H, I, E, R
    module.KV_HEADS, module.Q_PER_KV, module.HEAD_DIM = KV_HEADS, G, D
    return module


def weights(torch):
    generator = torch.Generator(device='cuda').manual_seed(SEED)
    def rand(shape, scale=0.1):
        return (torch.randn(shape, generator=generator, device='cuda') *
                (scale / math.sqrt(shape[-1]))).bfloat16()
    embedding = torch.full((VOCAB, H), 1 / 256, device='cuda', dtype=torch.bfloat16)
    embedding[torch.arange(VOCAB), torch.arange(VOCAB)] = 1
    packed = dict(embedding=embedding, layers=[])
    for _ in range(LAYERS):
        router = rand((E, H), 0.01)
        # Deliberate route margin makes row/kernel comparisons independent of
        # near-tie routing instability. Both active experts still perform math.
        router[0].fill_(0.125)
        router[1].fill_(0.0625)
        packed['layers'].append(dict(
            input_norm=torch.ones(H, device='cuda', dtype=torch.bfloat16),
            post_norm=torch.ones(H, device='cuda', dtype=torch.bfloat16),
            qkv=rand((KV_HEADS * (G + 2) * D, H)),
            wo=rand((H, KV_HEADS * G * D)),
            q_norm=torch.ones(D, device='cuda', dtype=torch.bfloat16),
            k_norm=torch.ones(D, device='cuda', dtype=torch.bfloat16),
            cos=torch.ones((64, D), device='cuda', dtype=torch.bfloat16),
            sin=torch.zeros((64, D), device='cuda', dtype=torch.bfloat16),
            router_weight=router, w13=rand((E, 2 * I, H)), w2=rand((E, H, I))))
    target = torch.arange(VOCAB, device='cuda')
    target[:EOS] += 1
    lm = torch.zeros((VOCAB, H), dtype=torch.bfloat16, device='cuda')
    lm[target, torch.arange(VOCAB, device='cuda')] = 1
    packed['readout'] = dict(norm=torch.ones(H, dtype=torch.bfloat16, device='cuda'), lm_head=lm)
    return packed


def workload(requests):
    # Full chunks only for offline prefill. Ends 1..6 produce 6..1 predictions
    # until EOS, exercising independent replacement and monotonic slot epochs.
    return [[2] * (P * (1 + request % 3) - 1) + [1 + request % 6]
            for request in range(requests)]


def make_kernel(torch, mi, slots, workers):
    def zero(shape, dtype=torch.int32):
        return torch.zeros(shape, dtype=dtype, device='cuda')
    meta = dict(step=zero(slots), tokens=zero((slots, 64), torch.int64),
        input_tokens=zero((slots, 1), torch.int64), output_tokens=zero((slots, 1), torch.int64),
        num_new_tokens=torch.ones(slots, device='cuda', dtype=torch.int32),
        prompt_lengths=torch.ones(slots, device='cuda', dtype=torch.int32),
        qo_indptr_buffer=zero(slots + 1), paged_kv_indptr_buffer_0=zero(slots + 1),
        paged_kv_indices_buffer_0=zero(slots), paged_kv_last_page_len_buffer_0=zero(slots),
        paged_kv_indices_snapshot_0=zero(slots))
    return mi.PersistentKernel(mode='offline', world_size=1, mpi_rank=0,
        num_workers=workers, num_local_schedulers=1, num_remote_schedulers=0,
        max_seq_length=64, max_num_batched_requests=slots, max_num_batched_tokens=slots * P,
        max_num_pages=slots, page_size=64, meta_tensors=meta, profiler_tensor=None,
        trace_name='', spec_decode_config=None, use_cutlass_kernel=True,
        task_graph_mode='resident_data', eos_token_id=EOS)


@contextmanager
def compilation(args, output, trace, queue_size, wake_stats_DIAGNOSTIC_ONLY=None):
    module = importlib.import_module('mirage.mpk.persistent_kernel')
    original = module.get_compile_command
    commands = []
    def command(*positional, **keywords):
        cmd = [arg for arg in original(*positional, **keywords) if arg != '-arch=sm_90a']
        flags = ['-DMIRAGE_EXPERIMENTAL_MOE_BATCHING=1', '-DNAS_BATCH_ALL_OPS=1',
            f'-DNAS_MOE_STATE_SLOTS={args.slots}', f'-DNAS_MOE_LAYERS={LAYERS}',
            f'-DNAS_MOE_TOP_K={R}', f'-DNAS_MOE_H={H}', f'-DNAS_MOE_I={I}',
            f'-DNAS_ATTENTION_KV_HEADS={KV_HEADS}', f'-DNAS_MOE_POOL={args.descriptors}',
            '-DNAS_SELECTOR_HISTOGRAM=0', '-DNAS_SELECTOR_FIFO=1',
            '-DNAS_FIFO_CACHE_OLDEST=1', '-DNAS_FIFO_SKIP_STATIC_CHECKS=1',
            '-DNAS_FIFO_HOT_RECORDS=1',
            f'-DNAS_MOE_WORKER_QUEUE_LEN={queue_size}',
            f'-DNAS_MOE_COMPLETION_QUEUE_LEN={queue_size}',
            f'-DNAS_MOE_SCHED_QUEUE_LEN={1 << (2 * args.requests * 64 + 3).bit_length()}']
        if wake_stats_DIAGNOSTIC_ONLY is not None:
            flags.append(f'-DNAS_MOE_WAKE_STATS_ADDRESS_DIAGNOSTIC_ONLY={wake_stats_DIAGNOSTIC_ONLY.data_ptr()}ULL')
        if args.virtual_time:
            flags += ['-DNAS_SCHED_VIRTUAL_TIME=1',
                      f'-DNAS_SCHED_DECISION_DELAY_NS_TEST_ONLY={args.decision_delay_us * 1000}ULL']
        if trace is not None:
            flags += [f'-I{ROOT / "demo/context_io"}', '-DMIRAGE_END_TRACE',
                f'-DEND_TRACE_BUFFER_ADDRESS={trace.data_ptr()}ULL',
                f'-DEND_TRACE_CAPACITY={trace.shape[0] - 1}ULL',
                '-DEND_TRACE_DELAY_NS=0ULL', '-DEND_TRACE_DELAY_TASKS=0',
                '-DNAS_MOE_BRANCH_TRACE_DIAGNOSTIC_ONLY=1']
        cmd[1:1] = flags
        save(output / 'compile_command_initial.json', cmd)
        commands.append(cmd)  # compile() appends geometry flags to this same list.
        return cmd
    module.get_compile_command = command
    try:
        yield
    finally:
        module.get_compile_command = original
        if commands:
            save(output / 'compile_command.json', commands[-1])


def norm(value, weight):
    fp = value.float()
    scale = (fp.square().mean(-1, keepdim=True) + 1e-6).rsqrt()
    return ((fp * scale).bfloat16() * weight).bfloat16()


def linear(value, weight):
    return (value.float() @ weight.float().T).bfloat16()


def compare_outputs(torch, actual, expected):
    mask = torch.isfinite(actual['saved'])
    same_mask = torch.equal(mask, torch.isfinite(expected['saved']))
    a, b = actual['saved'][mask], expected['saved'][mask]
    return dict(lengths_equal=torch.equal(actual['lengths'], expected['lengths']),
                tokens_equal=torch.equal(actual['generated'], expected['generated']),
                finite_mask_equal=same_mask, hidden_exact=same_mask and torch.equal(a, b),
                hidden_within_tolerance=same_mask and torch.allclose(a, b, rtol=5e-3, atol=1e-3),
                max_hidden_abs_error=float((a.float() - b.float()).abs().max()))


def reference(torch, packed, prompts):
    """Independent causal full-sequence evaluation after NAS has stopped.

    The tiny model's dominant embedding/LM-head coordinate supplies a known
    token transition. Attention and both MoE experts still use seeded nonzero
    projections; this reference checks their numerical contribution as well.
    """
    sequences = [prompt + list(range(prompt[-1] + 1, EOS + 1)) for prompt in prompts]
    length = max(map(len, sequences))
    ids = torch.zeros((len(sequences), length), dtype=torch.int64, device='cuda')
    for request, sequence in enumerate(sequences):
        ids[request, :len(sequence)] = torch.tensor(sequence, device='cuda')
    x = packed['embedding'][ids]
    causal = torch.ones((length, length), dtype=torch.bool, device='cuda').triu(1)
    for w in packed['layers']:
        pre = norm(x, w['input_norm'])
        qkv = linear(pre, w['qkv']).reshape(len(sequences), length, KV_HEADS, G + 2, D)
        q = norm(qkv[..., :G, :], w['q_norm'])
        k = norm(qkv[..., G, :], w['k_norm'])
        v = qkv[..., G + 1, :]
        scores = torch.einsum('bthgd,bshd->bhgts', q.float(), k.float()) / math.sqrt(D)
        probabilities = scores.masked_fill(causal, -torch.inf).softmax(-1)
        attention = torch.einsum('bhgts,bshd->bthgd', probabilities, v.float()).bfloat16()
        attention = attention.reshape(len(sequences), length, KV_HEADS * G * D)
        residual = (x + linear(attention, w['wo'])).bfloat16()
        post = norm(residual, w['post_norm'])
        logits = linear(post, w['router_weight']).float()
        selected = logits.topk(R, dim=-1)
        assert torch.equal(selected.indices, torch.tensor([0, 1], device='cuda').expand_as(selected.indices))
        # Renormalizing the selected softmax entries is equivalent to softmax
        # over selected logits; retain FP32 weighting as in the native top-k.
        mixing = selected.values.softmax(-1)
        branches = []
        for expert in range(R):
            up = linear(post, w['w13'][expert])
            gate, value = up.split(I, dim=-1)
            activated = (torch.nn.functional.silu(gate.float()).bfloat16() * value).bfloat16()
            branches.append(linear(activated, w['w2'][expert]))
        combined = sum(branch.float() * mixing[..., rank, None]
                       for rank, branch in enumerate(branches)).bfloat16()
        x = (residual + combined).bfloat16()
    predicted = linear(norm(x, packed['readout']['norm']), packed['readout']['lm_head']).argmax(-1)
    return sequences, x, predicted


def main():
    global LAYERS, KV_HEADS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('baseline', 'norm', 'topk', 'norm_topk', 'all'), default='all')
    parser.add_argument('--layers', type=int, choices=range(1, 49), default=2,
                        help='Small seeded layers; 48 exercises operation IDs above 255')
    parser.add_argument('--kv-heads', type=int, choices=(3, 4), default=4,
                        help='Three-head slots can straddle the shared 16-member descriptor capacity')
    parser.add_argument('--slots', type=int, default=16)
    parser.add_argument('--requests', type=int, default=32)
    parser.add_argument('--workers', type=int, choices=range(1, 17), default=4)
    parser.add_argument('--descriptors', type=int, default=16)
    parser.add_argument('--trials', type=int, default=2, help='Reset/reuse the compiled invocation')
    parser.add_argument('--trace', action='store_true')
    parser.add_argument('--virtual-time', action='store_true',
                        help='Freeze the offline all-ops FIFO clock during scheduler decisions')
    parser.add_argument('--decision-delay-us', type=int, default=0,
                        help='Extra wall microseconds inside each virtual-time decision')
    parser.add_argument('--wake-stats', action='store_true',
                        help='Count FIFO idle polls, wake reasons, decisions, scans and publications')
    parser.add_argument('--trace-capacity', type=int, default=2000000)
    parser.add_argument('--compile-only', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, help='Preserved baseline outputs.pt for a matched numerical check')
    parser.add_argument('--reference-mode', choices=('strict', 'report'), default='strict',
                        help='Report mode preserves evidence but still reports a failed PyTorch tolerance as failed')
    args = parser.parse_args()
    LAYERS = args.layers
    KV_HEADS = args.kv_heads
    if args.slots < 16 or args.slots % 16 or args.requests < args.slots:
        parser.error('Use a multiple of 16 slots and at least one request per slot')
    if args.virtual_time and args.mode != 'all':
        parser.error('--virtual-time requires --mode all')
    if args.decision_delay_us < 0 or (args.decision_delay_us and not args.virtual_time):
        parser.error('--decision-delay-us requires a nonnegative delay and --virtual-time')
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    status = dict(generated=False, compiled=False, executed=False, passed=False)
    save(out / 'status.json', status)
    os.environ.update(MIRAGE_HOME=str(ROOT), MIRAGE_ROOT=str(ROOT),
        MIRAGE_TASK_GRAPH_MODE='resident_data', MIRAGE_RESIDENT_EXECUTION_MODE='scheduler_dispatch',
        MIRAGE_DENSE_BATCHING='both', MIRAGE_MOE_BATCH_ROWS='2', MIRAGE_MOE_TIMEOUT_US='100',
        MIRAGE_DENSE_BATCH_ROWS='2', MIRAGE_DENSE_TIMEOUT_US='100',
        MIRAGE_ROW_BATCH_ROWS='1', MIRAGE_ROW_TIMEOUT_US='0',
        MIRAGE_COMPARE_SEQUENCE_REPEATS_TEST_ONLY='1', MPK_MAX_TOKENS_PER_REQUEST=str(args.slots * P))
    sys.path.insert(0, str(ROOT / 'python'))
    pk = None
    try:
        import torch
        import mirage as mi
        import mirage.core
        from families import configure_families
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
            raise RuntimeError('Real Hopper CUDA device required')
        torch.cuda.set_device(0)
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = False
        for module in (mi, mirage.core):
            if not Path(module.__file__).resolve().is_relative_to(ROOT):
                raise RuntimeError(f'Expected a Mirage import from {ROOT}, found {module.__file__}')
        save(out / 'environment.json', dict(python=sys.executable, mirage=mi.__file__,
            extension=mirage.core.__file__, torch=torch.__version__, gpu=str(torch.cuda.get_device_properties(0)),
            node=os.uname().nodename, job=os.getenv('SLURM_JOB_ID'), slots=args.slots,
            workers=args.workers, descriptors=args.descriptors, requests=args.requests,
            P=P, H=H, I=I, top_k=R, layers=LAYERS, kv_heads=KV_HEADS, q_per_kv=G,
            mode=args.mode, seed=SEED, virtual_time=args.virtual_time,
            decision_delay_us=args.decision_delay_us, trace=args.trace, wake_stats=args.wake_stats,
            projection_threshold=2, projection_timeout_us=100, row_threshold=1, row_timeout_us=0,
            baseline=str(args.baseline.resolve()) if args.baseline else None,
            timing='CUDA event elapsed time around the invocation'))
        graph_code = graph_module()
        packed = weights(torch)
        prompts = workload(args.requests)
        save(out / 'prompts.json', prompts)
        pk = make_kernel(torch, mi, args.slots, args.workers)
        buffers = graph_code.build_graph(pk, torch, packed, args.slots, LAYERS,
            readout=True, chunk_rows=P, dense_markers=True, joined_attention=True)
        graph = json.loads(pk.generate_task_graph()['json_file'])
        pk.set_request_slots(graph_code.assign_slots(graph, buffers, args.slots))
        graph = json.loads(pk.generate_task_graph()['json_file'])
        mapping, validation = graph_code.validate_graph(graph, args.slots, LAYERS,
            readout=True, chunk_rows=P, joined_attention=True)
        manifest = configure_families(graph, args.mode, LAYERS)
        binned_readout = [row['name'] for row in manifest['families']
                          if row['enabled'] and row['name'] in graph_code.READOUT_STAGES]
        if args.mode == 'all':
            assert set(binned_readout) == set(graph_code.READOUT_STAGES)
        for name, value in [('native_graph.json', graph), ('mapping.json', mapping),
                            ('graph_validation.json', validation), ('families.json', manifest)]:
            save(out / name, value)
        status['generated'] = True
        save(out / 'status.json', status)
        contexts = args.requests * 64
        inputs = torch.full((contexts, 1), -1, dtype=torch.int64, device='cuda')
        for request, prompt in enumerate(prompts):
            inputs[request * 64: request * 64 + len(prompt), 0] = torch.tensor(prompt, device='cuda')
        prompt_lengths = torch.tensor(list(map(len, prompts)), dtype=torch.int32, device='cuda')
        lengths = torch.empty(args.requests, dtype=torch.int32, device='cuda')
        generated = torch.empty((contexts, 1), dtype=torch.int64, device='cuda')
        saved = torch.empty((contexts, H), dtype=torch.bfloat16, device='cuda')
        trace = torch.zeros((args.trace_capacity + 1, 12), dtype=torch.int64, device='cuda') if args.trace else None
        wake_stats_DIAGNOSTIC_ONLY = (
            torch.empty(8, dtype=torch.int64, device='cuda') if args.wake_stats else None)
        # A decode pass could dispatch each KV head separately. Charging the
        # same worst case for every consumed prefill token bounds mixed batches.
        per_token = sum((R if row['operator'] in ('gate_up', 'down') else
                         KV_HEADS if row['operator'] == 'attention' else 1)
                        for row in mapping if row['slot'] == 0)
        bound = contexts * per_token
        queue_size = graph_code.next_power_of_two(bound + 2)
        save(out / 'queue_capacity_proof.json', dict(consumed_token_bound=contexts,
            worker_items_per_token_bound=per_token, total_work_bound=bound, queue_size=queue_size,
            attention='one item and one completion per descriptor, bounded above by one per KV head per consumed token'))
        with compilation(args, out, trace, queue_size, wake_stats_DIAGNOSTIC_ONLY):
            pk.compile(context_io=(inputs, saved, buffers['slot_ids'], buffers[f'layer{LAYERS-1}_final']),
                context_chunk_size=P, context_prefill=(prompt_lengths, lengths),
                context_autoregressive=(buffers['predicted_tokens'], generated), output_dir=str(out))
        status['compiled'] = True
        save(out / 'status.json', status)
        if args.compile_only:
            return
        expected_sequences, expected_hidden, expected_tokens = reference(torch, packed, prompts)
        # Prefill consumes the whole prompt and decode consumes each prediction before EOS.
        readout_token_rows = sum(len(seq) - 1 for seq in expected_sequences)
        # Only the last row of each full prompt chunk and the sole decode row predict.
        skipped_argmax_rows = sum((len(prompt) // P) * (P - 1) for prompt in prompts)
        expected_argmax_calls = readout_token_rows - skipped_argmax_rows
        torch.save(dict(sequences=expected_sequences, hidden=expected_hidden.cpu(),
                        predicted=expected_tokens.cpu()), out / 'reference.pt')
        reports, previous = [], None
        for trial in range(args.trials):
            for name, tensor in buffers.items():
                tensor.fill_(-7 if name.endswith('_cache') else
                             float('nan') if tensor.dtype.is_floating_point else -1)
            generated.fill_(-1)
            saved.fill_(float('nan'))
            lengths.fill_(-1)
            if trace is not None:
                trace.zero_()
            if wake_stats_DIAGNOSTIC_ONLY is not None:
                wake_stats_DIAGNOSTIC_ONLY.fill_(-1)
            torch.cuda.synchronize()
            begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            begin.record()
            pk()
            end.record()
            torch.cuda.synchronize()
            status['executed'] = True
            actual = dict(lengths=lengths.cpu(), generated=generated.cpu(), saved=saved.cpu())
            # Preserve device evidence before any numerical assertion. A long
            # stack can expose accumulated reference rounding differences; those
            # must not discard the trace needed to distinguish them from a join.
            torch.save(actual, out / f'outputs_trial{trial}.pt')
            if trial == 0:
                torch.save(actual, out / 'outputs.pt')
            trace_report = None
            if trace is not None:
                from trace import export_trace
                raw_trace = trace.cpu()
                records = min(max(int(raw_trace[0, 0]), 0) + 1, raw_trace.shape[0])
                torch.save(raw_trace[:records].clone(), out / f'raw_trace_trial{trial}.pt')
                trace_report = export_trace(raw_trace, graph, mapping, manifest,
                    out / f'trace_trial{trial}', member_branches=max(R, KV_HEADS),
                    virtual_time=args.virtual_time)
                for name in binned_readout:
                    family = trace_report['by_family'][name]
                    assert family['selected_members'] == readout_token_rows, name
                    if name == 'predicted_tokens':
                        assert family['reductions'] == expected_argmax_calls, name
                        assert family['skipped_members'] == skipped_argmax_rows, name
            if args.mode == 'all':
                # Each slot ran a full prompt chunk. On decode the binned stages update
                # only row zero, so the other rows still hold their last prefill result.
                # Check every vocabulary row, including rows argmax never reads.
                wanted_norm = norm(buffers[f'layer{LAYERS-1}_final'], packed['readout']['norm'])
                torch.testing.assert_close(buffers['readout_norm'], wanted_norm, rtol=5e-3, atol=1e-3)
                wanted_logits = linear(buffers['readout_norm'], packed['readout']['lm_head'])
                torch.testing.assert_close(buffers['readout_logits'], wanted_logits, rtol=5e-3, atol=1e-3)
            checks, errors, failures = [], [], []
            for request, prompt in enumerate(prompts):
                count = EOS - prompt[-1]
                expected = expected_sequences[request][len(prompt):]
                value = generated[request * 64:request * 64 + count, 0]
                assert int(lengths[request]) == count, (request, int(lengths[request]), count)
                assert value.tolist() == expected, (request, value.tolist(), expected)
                for prediction in range(count):
                    position = len(prompt) - 1 + prediction
                    assert int(expected_tokens[request, position]) == expected[prediction]
                    actual_hidden = saved[request * 64 + prediction].float()
                    wanted = expected_hidden[request, position].float()
                    difference = (actual_hidden - wanted).abs()
                    errors.append(float(difference.max()))
                    correct = bool(torch.allclose(actual_hidden, wanted, rtol=5e-3, atol=1e-3))
                    checks.append(correct)
                    if not correct:
                        failures.append(dict(request=request, prediction=prediction,
                            max_abs_error=float(difference.max()),
                            rms_error=float(difference.square().mean().sqrt())))
            repeat_comparison = None
            if previous is not None:
                repeat_comparison = compare_outputs(torch, actual, previous)
                assert repeat_comparison['lengths_equal'] and repeat_comparison['tokens_equal']
                if args.virtual_time:
                    assert repeat_comparison['hidden_within_tolerance'], 'Repeated virtual invocation differs'
            previous = actual
            native_comparison = None
            if args.baseline:
                baseline = torch.load(args.baseline, map_location='cpu', weights_only=True)
                native_comparison = compare_outputs(torch, actual, baseline)
            native_passed = native_comparison is None or all(native_comparison[name] for name in (
                'lengths_equal', 'tokens_equal', 'finite_mask_equal', 'hidden_within_tolerance'))
            result = dict(trial=trial, passed=all(checks) and native_passed,
                reference_passed=all(checks), reference_mode=args.reference_mode,
                native_comparison=native_comparison, repeat_comparison=repeat_comparison,
                execution_checks_passed=True,
                generated_tokens=int(lengths.sum()),
                invocation_ms=begin.elapsed_time(end), max_hidden_abs_error=max(errors),
                numerical_tolerance=dict(rtol=5e-3, atol=1e-3),
                exact_token_transition=True, binned_readout=binned_readout,
                readout_token_rows=readout_token_rows,
                expected_argmax_calls=expected_argmax_calls,
                expected_skipped_argmax_rows=skipped_argmax_rows,
                numerical_failures=failures, matched_baseline=bool(args.baseline))
            if wake_stats_DIAGNOSTIC_ONLY is not None:
                names = ('idle_misses', 'completion', 'control', 'deadline', 'host',
                         'decisions', 'fifo_scans', 'published')
                counts = dict(zip(names, wake_stats_DIAGNOSTIC_ONLY.tolist()))
                assert min(counts.values()) >= 0
                assert sum(counts[name] for name in ('completion', 'control', 'deadline', 'host')) == counts['decisions']
                assert counts['fifo_scans'] >= counts['published']
                if trace_report is not None:
                    assert counts['published'] == trace_report['physical_bins']
                result['scheduler_wakes'] = counts
            if trace_report is not None:
                result['trace'] = trace_report
            reports.append(result)
            save(out / 'report.json', dict(passed=all(t['passed'] for t in reports), trials=reports, mode=args.mode,
                purpose='Correctness; captures and tracing are not throughput measurements'))
            print(json.dumps(result), flush=True)
            if not native_passed:
                raise AssertionError('Matched native-baseline comparison failed; artifacts preserved')
            if not all(checks) and args.reference_mode == 'strict':
                raise AssertionError(f'Numerical mismatch; largest hidden abs error={max(errors)}; raw outputs and trace preserved')
        status['passed'] = all(trial['passed'] for trial in reports)
        status['diagnostics_completed'] = True
        status['reference_passed'] = all(trial['reference_passed'] for trial in reports)
    except BaseException as error:
        status['error'] = repr(error)
        (out / 'error.txt').write_text(traceback.format_exc())
        raise
    finally:
        save(out / 'status.json', status)
        if pk is not None and status['compiled']:
            pk.finalize()


if __name__ == '__main__':
    main()
