#!/usr/bin/env python3
"""Replay FIFO behavior and test accounting; optionally compile GPU replays.

This does not allocate a GPU or launch the model. CXX and NVCC select compilers.
Generated binaries stay outside Git in research/nas/.build.
"""
import argparse
import os
from pathlib import Path
import re
import subprocess
import sys

SESSION = Path(__file__).resolve().parents[1]
ROOT = SESSION.parents[1]
OPTIONS = {'baseline': (0, 0), 'cached': (1, 0),
           'checks_only': (0, 1), 'fast': (1, 1), 'hot': (1, 1)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--compile-gpu', action='store_true')
    group.add_argument('--virtual-time-only', action='store_true',
                       help='build and run just the two-worker CPU timing testbench')
    group.add_argument('--build-virtual-time-gpu', action='store_true',
                       help='write the CPU oracle and build the CUDA boundary replay')
    group.add_argument('--build-wall-time-gpu', action='store_true',
                       help='build the real scheduler wall-time boundary test for Hopper')
    group.add_argument('--build-wall-time-gpu-capped', action='store_true',
                       help='build the same Hopper test with a two-completion test limit')
    group.add_argument('--build-virtual-time-scheduler-gpu', action='store_true',
                       help='build the integrated offline GPU scheduler replay and CPU oracle')
    args = parser.parse_args()
    output = SESSION / '.build'
    output.mkdir(exist_ok=True)
    if args.build_wall_time_gpu or args.build_wall_time_gpu_capped or args.build_virtual_time_scheduler_gpu:
        includes = [ROOT / 'include', ROOT / 'include/mirage/persistent_kernel',
                    ROOT / 'deps/cutlass/include', ROOT / 'deps/cutlass/tools/util/include',
                    ROOT / 'deps/json/include', ROOT / 'demo/context_io']
        limit = ['-DNAS_INVESTIGATE_COMPLETION_BUDGET_TEST_ONLY=2'] if args.build_wall_time_gpu_capped else []
        binary = 'wall_time_gpu_capped' if args.build_wall_time_gpu_capped else 'wall_time_gpu'
        source = 'test_wall_time_gpu.cu'
        if args.build_virtual_time_scheduler_gpu:
            binary = 'virtual_time_scheduler_gpu'
            source = 'test_virtual_time_scheduler_gpu.cu'
        subprocess.run([os.environ.get('NVCC', 'nvcc'), '-std=c++20', '-O2',
                        '-arch=sm_90a', '--expt-relaxed-constexpr', *limit,
                        *(f'-I{path}' for path in includes),
                        str(SESSION / 'tests' / source), '-lcuda',
                        '-o', str(output / binary)], check=True)
        return
    common = ['-I' + str(ROOT / 'include/mirage/persistent_kernel'),
              '-DNAS_SELECTOR_FIFO=1', '-DNAS_SELECTOR_HISTOGRAM=0',
              '-DNAS_MOE_LAYERS=48', '-DNAS_MOE_STATE_SLOTS=16']
    compiler = [os.environ.get('CXX', 'g++'), '-std=c++17', '-O2',
                '-Wall', '-Wextra', '-pedantic', *common]
    virtual_time = output / 'virtual_time'
    subprocess.run([*compiler, '-DNAS_FIFO_CACHE_OLDEST=1', '-DNAS_FIFO_SKIP_STATIC_CHECKS=1',
                    '-DNAS_FIFO_HOT_RECORDS=1', str(SESSION / 'tests/test_virtual_time.cc'),
                    '-o', str(virtual_time)], check=True)
    trace = subprocess.run([str(virtual_time)], check=True, stdout=subprocess.PIPE,
                           universal_newlines=True).stdout
    (output / 'virtual_time_trace.txt').write_text(trace)
    print(trace, end='', flush=True)
    if args.virtual_time_only:
        return
    if args.build_virtual_time_gpu or args.compile_gpu:
        subprocess.run([os.environ.get('NVCC', 'nvcc'), '-std=c++17', '-O2',
                        '-arch=sm_90a', *common, '-DNAS_FIFO_CACHE_OLDEST=1',
                        '-DNAS_FIFO_SKIP_STATIC_CHECKS=1', '-DNAS_FIFO_HOT_RECORDS=1',
                        str(SESSION / 'tests/test_virtual_time_gpu.cu'), '-o',
                        str(output / 'virtual_time_gpu')], check=True)
        if args.build_virtual_time_gpu:
            return
    source = str(SESSION / 'tests/test_fifo.cc')
    for p, r in ((1, 1), (4, 8)):
        shape = [f'-DNAS_PREFILL_CHUNK_ROWS={p}', f'-DNAS_MOE_TOP_K={r}']
        selector = output / f'selector_p{p}_r{r}'
        subprocess.run([*compiler, *shape, str(SESSION / 'tests/test_selector.cc'),
                        '-o', str(selector)], check=True)
        subprocess.run([str(selector)], check=True)
        expected_digest = None
        for name, (cache, skip) in OPTIONS.items():
            flags = [*shape,
                     f'-DNAS_FIFO_CACHE_OLDEST={cache}',
                     f'-DNAS_FIFO_SKIP_STATIC_CHECKS={skip}',
                     f'-DNAS_FIFO_HOT_RECORDS={int(name == "hot")}']
            binary = output / f'fifo_p{p}_r{r}_{name}'
            subprocess.run([*compiler, *flags, source, '-o', str(binary)], check=True)
            replay = subprocess.run([str(binary)], check=True, text=True,
                                    capture_output=True)
            print(name, replay.stdout.strip(), flush=True)
            digest = re.search(r'selection_digest=(\d+)', replay.stdout).group(1)
            if expected_digest is not None:
                assert digest == expected_digest, 'Optimization changed selection'
            expected_digest = digest
            if args.compile_gpu and (p, r) == (4, 8) and name != 'checks_only':
                subprocess.run([os.environ.get('NVCC', 'nvcc'), '-std=c++17',
                                '-O2', '-arch=sm_90a', '-x', 'cu', *common,
                                *flags, source, '-o',
                                str(output / f'fifo_gpu_{name}')], check=True)
    subprocess.run([sys.executable, '-B', '-m', 'unittest', 'test_analysis',
                    'test_dispatch_analysis', 'test_selector_analysis'],
                   cwd=SESSION / 'measurement', check=True)
    subprocess.run([sys.executable, '-B', '-m', 'unittest', 'test_packed_loading',
                    'test_all_ops_trace'],
                   cwd=SESSION / 'tests', check=True)


if __name__ == '__main__':
    main()
