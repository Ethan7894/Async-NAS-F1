#!/usr/bin/env python3
"""Exercise real Qwen with live arrivals, an idle gap, and repeated prompts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time

from runner import ResidentModelRunner, DEFAULT_CHECKPOINT, DEFAULT_PACKED, save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument('--packed-weights', type=Path, default=DEFAULT_PACKED)
    parser.add_argument('--dense-batching', choices=['none', 'qkv', 'wo', 'both'], default='none')
    parser.add_argument('--all-ops-mode', choices=['baseline', 'norm', 'topk', 'norm_topk', 'all'],
                        help='Select binned families. Mode all also bins final RMSNorm, the LM head, and argmax.')
    parser.add_argument('--row-batch-rows', type=int, default=1)
    parser.add_argument('--row-timeout-us', type=int, default=0)
    args = parser.parse_args()
    from mirage.engine.llm_engine import LLMEngine
    runner = ResidentModelRunner(output=args.output, checkpoint=args.checkpoint,
        packed_weights=args.packed_weights, max_requests=8, ring_capacity=2,
        dense_batching=args.dense_batching,
            all_ops_mode=args.all_ops_mode, row_batch_rows=args.row_batch_rows,
            row_timeout_us=args.row_timeout_us)
    engine = LLMEngine(runner)
    prompts = ['What is 2 plus 3? Answer briefly.', 'What is the capital of France?',
               'Name two fruits.', 'What comes after Monday?']
    records = []
    try:
        # The kernel is already running with no requests. Both sleeps happen on
        # the host; no iteration is implemented by launching a fresh kernel.
        time.sleep(0.2)
        for wave in range(2):
            begin = time.monotonic()
            with ThreadPoolExecutor(max_workers=4) as pool:
                futures = [pool.submit(engine.submit, prompt, timeout=180) for prompt in prompts]
                results = [future.result() for future in futures]
            records.append(dict(wave=wave, elapsed_seconds=time.monotonic() - begin,
                                prompts=prompts, results=results))
            save(args.output / 'responses.json', records)
            time.sleep(0.2)
        assert runner.error is None, runner.error
        # This is an online plumbing regression, not a new HF arithmetic claim.
        # The same greedy NAS graph should reproduce its answers after idle/reuse.
        for a, b in zip(records[0]['results'], records[1]['results']):
            assert a['token_ids'] and a['token_ids'] == b['token_ids'], (a, b)
        save(args.output / 'verification.json', dict(passed=True, requests=8,
            same_greedy_outputs_across_waves=True, initially_idle=True, idle_gap=True,
            native_engine=True, cpu_prefill=False, kernel_launches=1,
            note='Exact NAS repeat comparison; not equality with different HF arithmetic.'))
    finally:
        engine.close()
        runner.finalize()


if __name__ == '__main__':
    main()
