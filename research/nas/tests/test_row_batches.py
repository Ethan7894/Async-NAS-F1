"""Check actual indexed row arithmetic against native kernels and PyTorch.

The maps combine separated prefill/decode token rows, including a scatter map.
Inactive rows and unused UINT32_MAX map entries are guarded. Native defaults
are exercised independently, including native multirow top-k's expert-major
ranks. No checkpoint or Mirage installation is required.

  python test_row_batches.py --compile-only --build-dir BUILD
  python test_row_batches.py --library BUILD/row_batches.so

Compile-only records build evidence; it does not claim GPU correctness.
"""
import argparse
import ctypes
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile

NAMES = ('rmsnorm', 'topk', 'embedding', 'add', 'silu', 'weighted_sum')
ROWS = 48
CAPACITY = 16
SOURCE = [11, 2, 27, 5, 21, 8, 17, 4, 30, 14, 1, 25, 9, 19, 6, 23]
SENTINEL = -123.0
SEED = 1781


def build(args, directory):
    root = Path(__file__).resolve().parents[3]
    nvcc = args.nvcc or shutil.which('nvcc')
    if not nvcc:
        raise SystemExit('Set NVCC or --nvcc; no compiler found.')
    directory.mkdir(parents=True, exist_ok=True)
    library = directory / 'row_batches.so'
    command = [nvcc, str(Path(__file__).with_suffix('.cu')), '-o', str(library),
               '-shared', '-Xcompiler', '-fPIC', '-std=c++20', '-O3',
               '-gencode', 'arch=compute_90a,code=sm_90a',
               '-DMIRAGE_BACKEND_USE_CUDA', '-DMIRAGE_GRACE_HOPPER', '-DMPK_TARGET_CC=90',
               f'-I{root / "include"}', f'-I{root / "include/mirage/persistent_kernel"}',
               f'-I{root / "deps/cutlass/include"}', '--expt-relaxed-constexpr']
    if args.ccbin:
        command += ['-ccbin', args.ccbin]
    print('BUILD ' + shlex.join(command), flush=True)
    subprocess.run(command, check=True)
    return library


def load(path):
    library = ctypes.CDLL(str(path.resolve()))
    library.row_launch.argtypes = [ctypes.c_int] + [ctypes.c_void_p] * 6 + [ctypes.c_int] * 4
    library.row_launch.restype = ctypes.c_int
    library.row_error_string.argtypes = [ctypes.c_int]
    library.row_error_string.restype = ctypes.c_char_p
    return library


def check_case(torch, library, name, width, routes, count):
    generator = torch.Generator(device='cuda').manual_seed(SEED)
    def random(shape, dtype=torch.bfloat16):
        return torch.randn(shape, device='cuda', generator=generator).to(dtype)
    source = torch.tensor(SOURCE[:count], device='cuda', dtype=torch.long)
    destination = 47 - source
    input_rows = torch.full((CAPACITY,), -1, dtype=torch.int32, device='cuda')
    output_rows = input_rows.clone()
    input_rows[:count] = source.to(torch.int32)
    output_rows[:count] = destination.to(torch.int32)
    aux = None
    if name == 'embedding':
        x = torch.arange(ROWS, device='cuda', dtype=torch.int64) % 37
        x[source[0]] = -1  # Preserve native zero output for an invalid/padded ID.
        aux = random((37, width))
        output_shape = (ROWS, width)
    elif name == 'topk':
        x = random((ROWS, 128))
        x[source[0], :8] = 10  # Exact tie: native chooses smaller expert IDs.
        output_shape = (ROWS, routes)
    elif name == 'silu':
        x = random((ROWS, routes, 2 * width))
        output_shape = (ROWS, routes, width)
    elif name == 'weighted_sum':
        x = random((ROWS, routes, width))
        aux = torch.softmax(random((ROWS, routes), torch.float32), -1)
        output_shape = (ROWS, width)
    else:
        x = random((ROWS, width))
        aux = random((width,)) if name == 'rmsnorm' else random(x.shape)
        output_shape = tuple(x.shape)
    original = x.clone()
    original_aux = None if aux is None else aux.clone()
    output_dtype = torch.float32 if name == 'topk' else torch.bfloat16
    output = torch.full(output_shape, SENTINEL, device='cuda', dtype=output_dtype)
    ranks = torch.full((ROWS, 128), -456, dtype=torch.int32, device='cuda') if name == 'topk' else None
    inactive = torch.ones(ROWS, device='cuda', dtype=torch.bool)
    inactive[destination] = False
    packed = original.index_select(0, source).contiguous()
    packed_aux = aux
    if name in ('add', 'weighted_sum'):
        packed_aux = aux.index_select(0, source).contiguous()
    native = torch.empty((count, *output_shape[1:]), device='cuda', dtype=output_dtype)
    native_ranks = torch.empty((128, count), device='cuda', dtype=torch.int32) if name == 'topk' else None
    def pointer(value):
        return None if value is None else value.data_ptr()
    def launch(indexed, value, extra, target, route_target):
        torch.cuda.synchronize()  # The C launcher uses CUDA's default stream.
        result = library.row_launch(NAMES.index(name), pointer(value), pointer(extra),
            pointer(target), pointer(route_target), pointer(input_rows), pointer(output_rows),
            count, width, routes, int(indexed))
        if result:
            raise AssertionError(library.row_error_string(result).decode())
    launch(False, packed, packed_aux, native, native_ranks)
    # Independent formula checks catch accidental shared errors in the adapter
    # and native oracle. Native agreement itself must be bit-for-bit exact.
    chosen = original.index_select(0, source)
    if name == 'rmsnorm':
        inv = torch.rsqrt(chosen.float().square().mean(-1, keepdim=True) + 1e-6)
        reference = (chosen.float() * (inv * aux.float())).bfloat16()
    elif name == 'embedding':
        reference = aux.index_select(0, chosen.clamp_min(0))
        reference[chosen < 0] = 0
    elif name == 'add':
        reference = (chosen.float() + aux.index_select(0, source).float()).bfloat16()
    elif name == 'silu':
        gate, up = chosen[..., :width], chosen[..., width:]
        rounded_gate = (gate.float() / (1 + torch.exp(-gate.float()))).bfloat16()
        reference = (rounded_gate.float() * up.float()).bfloat16()
    elif name == 'weighted_sum':
        reference = (chosen.float() * aux.index_select(0, source).unsqueeze(-1)).sum(1).bfloat16()
    else:
        probabilities = torch.softmax(chosen.float(), dim=-1)
        experts = torch.argsort(chosen.float(), dim=-1, descending=True, stable=True)[:, :routes]
        reference = probabilities.gather(1, experts)
        reference = reference / reference.sum(-1, keepdim=True)
        expected_ranks = torch.zeros((count, 128), device='cuda', dtype=torch.int32)
        expected_ranks.scatter_(1, experts, torch.arange(1, routes + 1, device='cuda', dtype=torch.int32).expand(count, -1))
        assert torch.equal(native_ranks.T, expected_ranks), 'native rank/tie mismatch'
    # Reduction ordering can move a BF16 value by one ULP; top-k stays FP32.
    torch.testing.assert_close(native.float(), reference.float(),
                               rtol=2e-6 if name == 'topk' else 8e-3,
                               atol=2e-7 if name == 'topk' else 2e-4)
    for replay in range(2):
        x.copy_(original)
        output.fill_(SENTINEL)
        if ranks is not None:
            ranks.fill_(-456)
        launch(True, x, aux, output, ranks)
        actual = output.index_select(0, destination)
        assert torch.equal(actual, native), f'{name}: indexed/native arithmetic differed'
        assert (output[inactive] == SENTINEL).all().item(), f'{name}: inactive output changed'
        if ranks is not None:
            assert torch.equal(ranks.index_select(0, destination), native_ranks.T)
            assert (ranks[inactive] == -456).all().item(), 'inactive ranks changed'
            expected_input = original.clone()
            expected_input[source] = 0
            assert torch.equal(x, expected_input), 'top-k scratch clearing escaped selected rows'
        else:
            assert torch.equal(x, original), 'input changed'
        if aux is not None:
            assert torch.equal(aux, original_aux), 'auxiliary input/weights changed'
        assert torch.equal(input_rows[:count], source.to(torch.int32))
        assert torch.equal(output_rows[:count], destination.to(torch.int32))
        assert (input_rows[count:] == -1).all().item() and (output_rows[count:] == -1).all().item()
    print(json.dumps(dict(operation=name, width=width, top_k=routes, count=count,
                          exact_native_match=True, inactive_rows_unchanged=True,
                          replays=2, status='PASS')), flush=True)


def run(path):
    import torch
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        raise SystemExit('GPU correctness requires Hopper; no GPU pass recorded.')
    library = load(path)
    print(json.dumps(dict(device=torch.cuda.get_device_name(), seed=SEED, threads=256)), flush=True)
    cases = []
    for name in NAMES:
        routes = (1, 3, 8) if name in ('topk', 'silu', 'weighted_sum') else (1,)
        for r in routes:
            for count in (1, 7, 16):
                cases.append((name, 512, r, count))
    # An uneven RMSNorm width checks its partial tile; 2048 exercises real H.
    cases.extend([('rmsnorm', 384, 1, 7), ('rmsnorm', 2048, 1, 16),
                  ('embedding', 2048, 1, 7), ('add', 2048, 1, 7)])
    for case in cases:
        check_case(torch, library, *case)
    print(f'PASS: {len(cases)} GPU cases, each replayed twice.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compile-only', action='store_true')
    parser.add_argument('--build-dir', type=Path)
    parser.add_argument('--library', type=Path)
    parser.add_argument('--nvcc', default=os.environ.get('NVCC'))
    parser.add_argument('--ccbin', default=os.environ.get('NVCC_CCBIN'))
    args = parser.parse_args()
    if args.library:
        if args.compile_only or args.build_dir:
            parser.error('--library cannot combine with --compile-only/--build-dir')
        run(args.library)
    elif args.build_dir:
        library = build(args, args.build_dir.resolve())
        if not args.compile_only:
            run(library)
    else:
        with tempfile.TemporaryDirectory(prefix='row-batches-') as directory:
            library = build(args, Path(directory))
            if not args.compile_only:
                run(library)
    if args.compile_only:
        print('COMPILE PASS; GPU correctness not run.', flush=True)


if __name__ == '__main__':
    main()
