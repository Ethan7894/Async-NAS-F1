"""Report completed runs; keep controls and diagnostic timings separate."""
import json
from pathlib import Path


def matched_run(reports, report, *, mode, instrumentation):
    """A timing pair differs only in the requested mode or instrumentation."""
    keys = ('selector', 'completion_budget', 'dense_markers',
            'dense_threshold', 'dense_timeout_us', 'moe_threshold', 'moe_timeout_us')
    return next((row for row in reports if row.get('dense_mode', 'none') == mode and
        row['instrumentation'] == instrumentation and
        all(row.get(key) == report.get(key) for key in keys)), None)


def dense_summary(output, reports):
    modes = ('none', 'qkv', 'wo', 'both')
    rows = []
    for mode in modes:
        control = next((r for r in reports if r['instrumentation'] == 'off' and r['dense_mode'] == mode), None)
        diagnostic = None if control is None else matched_run(reports, control, mode=mode, instrumentation='diagnostic')
        work = {} if diagnostic is None else diagnostic.get('diagnostic', {}).get('work', {})
        valid = bool(control and diagnostic and control['passed'] and diagnostic['passed'] and
            control.get('same_tokens_as_preserved_control') and diagnostic.get('same_tokens_as_preserved_control') and
            control.get('same_graph_geometry_as_first') and diagnostic.get('same_graph_geometry_as_first') and
            work.get('passed') and control['consumed_rows'] == diagnostic['consumed_rows'] == work['consumed_rows'])
        rows.append(dict(dense_mode=mode, validated=valid,
            control_seconds=None if control is None else control['invocation_seconds'],
            diagnostic_seconds=None if diagnostic is None else diagnostic['invocation_seconds'],
            generated_tokens=None if control is None else control['generated_tokens'],
            consumed_rows=None if control is None else control['consumed_rows'],
            operators=work.get('rows', [])))
    same_work = all(row['consumed_rows'] is not None for row in rows) and len({
        (row['generated_tokens'], row['consumed_rows']) for row in rows}) == 1
    same_settings = len({(r['selector'], r['completion_budget'], r['dense_threshold'],
                          r['dense_timeout_us'], r.get('moe_threshold'), r.get('moe_timeout_us'))
                         for r in reports}) == 1
    valid = all(row['validated'] for row in rows) and same_work and same_settings
    (output/'comparison.json').write_text(json.dumps(dict(passed=valid,
        same_generated_tokens_and_consumed_rows=same_work,
        same_selector_and_batch_settings=same_settings, modes=rows), indent=2)+'\n')
    first = reports[0]
    text = ['# Dense batching comparison', '',
        'Real 48-layer Qwen3-30B-A3B, the same 64 offline prompts, P=4, 16 slots, '
        '16 worker CTAs, and one controller. All four modes use the same marked graph '
        'and compiled dense dimensions. Mode selection only enables QKV and/or W_O bins.', '',
        f"MoE B/T is 8 rows / 100 microseconds. Dense B/T is {first['dense_threshold']} rows / "
        f"{first['dense_timeout_us']} microseconds. Capacity and the shared descriptor pool are both 16. "
        f"Completion drain budget is {first['completion_budget'] or 'the full published prefix'}. FIFO keeps the oldest-eligible rule, "
        '(op_id, expert) tie rule, and readiness/ownership guards. Companion policies are off.', '',
        'Each mode has one uninstrumented control and a separate diagnostic invocation. '
        'Loading happens once; compilation, loading, and host analysis are outside invocation timing. '
        'Diagnostics can change batch formation. Exact tokens and lengths must match the preserved control.', '',
        f'All four control/diagnostic pairs and work-count checks passed: **{valid}**. '
        'Speedups are shown only after all pairs validate.', '',
        '## Uninstrumented controls', '',
        '| Dense mode | Invocation s | Generated tokens | Consumed token rows | Speedup vs none | Checks |',
        '|---|---:|---:|---:|---:|---|']
    for row in rows:
        if row['control_seconds'] is None:
            continue
        speed = f"{rows[0]['control_seconds']/row['control_seconds']:.3f}x" if valid else 'pending validation'
        text.append(f"| {row['dense_mode']} | {row['control_seconds']:.6f} | {row['generated_tokens']:,} | "
            f"{row['consumed_rows']:,} | {speed} | {row['validated']} |")
    text += ['', '## Diagnostics paired with controls', '',
        '| Dense mode | Uninstrumented s | Diagnostic s | Diagnostic/control | Checks |',
        '|---|---:|---:|---:|---|']
    for row in rows:
        if row['control_seconds'] is None or row['diagnostic_seconds'] is None:
            continue
        text.append(f"| {row['dense_mode']} | {row['control_seconds']:.6f} | {row['diagnostic_seconds']:.6f} | "
            f"{row['diagnostic_seconds']/row['control_seconds']:.3f}x | {row['validated']} |")
    text += ['', 'Useful rows below are active output rows; W13/W2 count eight expert branches per token, '
        'and QKV/W_O count one. Prefill and decode row totals include mixed descriptors. '
        'Worker time for a mixed descriptor is reported separately rather than divided between phases.', '',
        '[Machine-readable matched comparison](comparison.json).']
    return text


def write_report(output):
    reports = [json.loads(p.read_text()) for p in sorted(output.glob('*/report.json'))]
    dense_comparison = any(r.get('dense_markers', False) for r in reports)
    # Keep archived/baseline comparisons relative to fifo. The compact-record
    # experiment changes only the representation of fifo_cached_unchecked.
    reference_selector = ('fifo_cached_unchecked'
                          if any(r['selector'] == 'fifo_hot' for r in reports)
                          else 'fifo')
    text = ['# Compact FIFO records and packed-weight comparison', '',
        'Real 48-layer Qwen3-30B-A3B, identical 64 offline prompts; 16 slots, 16 worker CTAs, '
        'one controller; P=4, top-k=8, H=2048, I=768, 128 experts. MoE threshold 8, timeout '
        '100 microseconds, batch capacity 16, descriptor pool 16. Dense batching and both '
        'companion policies are off. ContextIO hidden-output saving remains on.', '',
        'All FIFO variants use the same counts, member queues, oldest-eligible rule, '
        'and (op_id, expert) equal-age tie rule. fifo is the preserved baseline. '
        'fifo_cached stores the head timestamp per bin. fifo_cached_unchecked also '
        'omits duplicate per-bin present/enabled checks, reusing the validation in ready(). '
        'fifo_hot keeps count, oldest, and policy parameters in compact active records. '
        'Its control is fifo_cached_unchecked. No heap, extra scheduler, kernel, or compiler change is included.', '',
        'Each variant is one full invocation. GPU timing excludes checkpoint loading, compilation, '
        'and host analysis. Compare within the same instrumentation and completion budget. '
        'Diagnostics can alter batch formation; uninstrumented controls are reported separately.',
        f'The speedup reference in this report is {reference_selector}.', '',
        '| Variant | Completion budget | Invocation s | Generated tokens | Tokens/s | Speedup vs matching FIFO baseline | Checks |',
        '|---|---:|---:|---:|---:|---:|---|']
    for r in reports:
        old = next((x for x in reports if x['selector']==reference_selector and
            x['instrumentation']==r['instrumentation'] and x['completion_budget']==r['completion_budget']),None)
        speed = f"{old['invocation_seconds']/r['invocation_seconds']:.3f}x" if old else 'not run'
        text.append(f"| {r['variant']} | {r['completion_budget'] or 'full prefix'} | {r['invocation_seconds']:.6f} | "
            f"{r['generated_tokens']} | {r['generated_tokens']/r['invocation_seconds']:.3f} | {speed} | {r['passed']} |")
    if dense_comparison:
        text = dense_summary(output, reports)
    for r in reports:
        if 'diagnostic' not in r: continue
        name=r['variant']; d=r['diagnostic']; split=d['dispatch']; selector=d['selector']
        text += ['', f'## {name}', '']
        if dense_comparison:
            control = matched_run(reports, r, mode=r['dense_mode'], instrumentation='off')
            if control:
                text += [f"Matched uninstrumented invocation: **{control['invocation_seconds']:.6f} s**; "
                    f"this diagnostic: **{r['invocation_seconds']:.6f} s**. "
                    f"[Control validation]({control['variant']}/report.json).", '']
            work = d['work']
            text += [f"Logical work: **{work['consumed_rows']:,} token rows**, comprising "
                f"{work['prefill_rows']:,} prefill and {work['decode_rows']:,} decode rows across "
                f"{work['graph_passes']:,} graph passes. Per-layer work checks: **{work['passed']}**. "
                f"[Row-count proof]({name}/work_counts.json), "
                f"[graph and compile geometry]({name}/comparison_geometry.json), "
                f"[final compile command]({name}/final_compile_command.json).", '']
        text += [
            f"Dispatch attempts: **{split['attempts']:,}**; published: **{split['successes']:,}**; "
            f"unsuccessful: **{split['failures']:,}**. No descriptor: "
            f"{split['outcomes']['no_descriptor']:,}; no eligible bin: {split['outcomes']['no_eligible']:,}.", '',
            '| Outcome | Selector phase | Calls | Summed s | Mean microseconds | Max microseconds |',
            '|---|---|---:|---:|---:|---:|']
        for phase in selector['rows']:
            if phase['calls']:
                text.append(f"| {phase['outcome']} | {phase['phase']} | {phase['calls']:,} | "
                    f"{phase['seconds']:.6f} | {phase['mean_us']:.3f} | {phase['max_us']:.3f} |")
        wins=selector['outcomes'][1]
        text += ['', f"Winning bins above 16 rows: **{wins['oversized_winners']:,}/{wins['calls']:,}** "
            f"({100*(wins['oversized_fraction'] or 0):.4f}%). "
            f"Maximum winning count: {wins['max_winning_rows']}; mean selected rows: {wins['mean_selected_rows']:.3f}.", '',
            f"Selector phases total **{selector['measured_seconds']:.6f} s**; enclosing selection "
            f"**{selector['outer_seconds']:.6f} s**; outer dispatch **{split['outer_seconds']:.6f} s**. "
            'These are nested scopes, not times to add together. FIFO reset is unused/zero.', '',
            '| Outcome | Mean distinct bins inspected | Maximum | Winner ns/inspected bin |', '|---|---:|---:|---:|']
        for outcome in selector['outcomes']:
            if outcome['calls']:
                winner = next((phase for phase in selector['rows']
                    if phase['outcome']==outcome['outcome'] and phase['phase']=='choose_winner'), None)
                normalized = (f"{winner['seconds']*1e9/outcome['groups_inspected']:.3f}"
                    if winner and outcome['groups_inspected'] else 'n/a')
                text.append(f"| {outcome['outcome']} | {outcome['mean_groups']:.3f} | {outcome['max_groups']} | {normalized} |")
        if d.get('membership'):
            text += ['', '| Membership maintenance | Calls | Members | Summed s | Mean us |',
                     '|---|---:|---:|---:|---:|']
            for phase in d['membership']['rows']:
                text.append(f"| {phase['phase']} | {phase['calls']:,} | {phase['members']:,} | "
                    f"{phase['seconds']:.6f} | {(phase['mean_us'] or 0):.3f} |")
            total = selector['outer_seconds'] + sum(p['seconds'] for p in d['membership']['rows'])
            text += ['', f'Selection plus these disjoint maintenance scopes: **{total:.6f} s**. '
                'This includes work moved out of selection; it excludes their probe aggregate writes. '
                'Maintenance is already included in the enclosing scheduler scopes below.']
        text += ['', '| Scheduler scope | Calls | Summed s | Mean us |', '|---|---:|---:|---:|']
        for scope in dict.fromkeys(row['scope'] for row in d['scheduler']):
            entries=[row for row in d['scheduler'] if row['scope']==scope]
            calls=sum(row['calls'] for row in entries); seconds=sum(row['seconds'] for row in entries)
            text.append(f'| {scope} | {calls:,} | {seconds:.6f} | {seconds*1e6/calls if calls else 0:.3f} |')
        text += ['', 'Nested logical completion is inside handle_completion; do not add it twice.', '',
            '| Operation | Ordinary tasks | Batched tasks | Useful rows | Prefill rows | Decode rows | Rows/task | Mixed descriptors | Worker s | Prefill-only s | Decode-only s | Mixed s |',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for op in d['operators']:
            if op['operator'] in ('gate_up','down','qkv','projected'):
                text.append(f"| {op['operator']} | {op.get('ordinary_tasks', 'n/a')} | {op.get('batched_tasks', 'n/a')} | "
                    f"{op.get('useful_rows', 'n/a')} | {op.get('prefill_rows', 'n/a')} | {op.get('decode_rows', 'n/a')} | "
                    f"{op['mean_useful_output_rows']:.3f} | {op.get('mixed_phase_descriptors', op.get('mixed_phase_tasks', 'n/a'))} | "
                    f"{op['worker_seconds']:.3f} | {op.get('prefill_worker_seconds', 0):.3f} | "
                    f"{op.get('decode_worker_seconds', 0):.3f} | {op.get('mixed_worker_seconds', 0):.3f} |")
        text += ['', f"Mean busy workers: {d['concurrency']['mean_busy_workers']:.3f}/16. "
            f"Mean GPU completion to handler entry: {d['compute_done_to_handler_ms']['mean']:.3f} ms.", '',
            '| Request latency | Mean s | Median s | P95 s |','|---|---:|---:|---:|']
        for key,label in [('ttft_from_admission_s','TTFT after slot admission'),
                          ('ttft_from_invocation_s','TTFT including waiting for a slot'),
                          ('per_request_mean_tpot_s','Per-request mean TPOT')]:
            stat=r['lifecycle']['statistics'][key]
            text.append(f"| {label} | {stat['mean']:.3f} | {stat['p50']:.3f} | {stat['p95']:.3f} |")
        text += ['', f"Selector accounting passed: **{selector['passed']}**. "
            f"[Selector CSV]({name}/selector_timings.csv), [counts]({name}/selector.json), "
            f"[dispatch CSV]({name}/dispatch_timings.csv), [raw measurements]({name}/measurements.npz), "
            f"[validation]({name}/report.json)."]
    if (output/'loading.json').exists():
        loading=json.loads((output/'loading.json').read_text())
        text += ['', '## Loading (separate from GPU invocation timing)', '',
            '| Loader | Wall seconds | Exact tensors verified |', '|---|---:|---:|']
        for key in ('original','packed'):
            if key+'_load_seconds' in loading:
                text.append(f"| {key} | {loading[key+'_load_seconds']:.3f} | {loading[key+'_tensors_verified']} |")
        text += ['', 'Loading order: '+', '.join(loading['order'])+'. Hash checks are timed separately. '
            'Filesystem cache state is uncontrolled, so this is not an isolated storage-bandwidth comparison. '
            'Both loaders are checked against exact per-tensor packed-cache hashes; selector variants share one packed load.',
            '', '[Detailed loading measurements](loading.json).']
    text += ['', 'Only completed variants appear above. Inspect status/failure JSON for incomplete runs. '
        'Single invocations do not establish variance. Uninstrumented controls determine end-to-end performance.']
    (output/'REPORT.md').write_text('\n'.join(text)+'\n')


if __name__=='__main__':
    import sys
    write_report(Path(sys.argv[1]))
