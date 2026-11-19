"""Compare one worker CTA per attention descriptor against native chunk attention.

Exercise mixed prefill/decode, GQA4/GQA8, Q/K normalization, RoPE, and private
output and cache writes after each descriptor. Plain attention also has an
independent PyTorch causal reference.
"""
import argparse
import ctypes
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess

SLOTS, CAPACITY, HEADS, DIM = 3, 4, 4, 128
SENTINEL = -123.0


def build(args):
    root = Path(__file__).resolve().parents[3]
    args.build_dir.mkdir(parents=True, exist_ok=True)
    library = args.build_dir / 'attention_members.so'
    command = [args.nvcc or shutil.which('nvcc'), str(Path(__file__).with_suffix('.cu')),
               '-o', str(library), '-shared', '-Xcompiler', '-fPIC', '-std=c++20',
               '-O3', '-gencode', 'arch=compute_90a,code=sm_90a',
               '-DMIRAGE_BACKEND_USE_CUDA', '-DMIRAGE_GRACE_HOPPER', '-DMPK_TARGET_CC=90',
               f'-I{root / "include"}', f'-I{root / "include/mirage/persistent_kernel"}',
               f'-I{root / "deps/cutlass/include"}', '--expt-relaxed-constexpr', '-lcuda']
    if args.ccbin:
        command += ['-ccbin', args.ccbin]
    print('BUILD ' + shlex.join(command), flush=True)
    subprocess.run(command, check=True)
    return library


def run_case(torch, library, ratio, normalize, rope):
    torch.manual_seed(8817)
    def random(shape):
        return (torch.randn(shape, device='cuda') * 0.2).bfloat16()
    positions = torch.tensor([0, 17, 60], dtype=torch.int32, device='cuda')
    rows = torch.tensor([4, 1, 4], dtype=torch.int32, device='cuda')
    qkv = random((SLOTS, CAPACITY, HEADS, ratio + 2, DIM))
    initial_k, initial_v = random((SLOTS, 64, HEADS, DIM)), random((SLOTS, 64, HEADS, DIM))
    # Only the prefix is valid in the cache. Current-chunk K/V come from QKV.
    for slot, position in enumerate(positions.tolist()):
        initial_k[slot, position:] = float('nan')
        initial_v[slot, position:] = float('nan')
    qnorm, knorm = random((DIM,)) + 1, random((DIM,)) + 1
    angles = torch.arange(64, device='cuda')[:, None] * torch.linspace(0.01, 0.2, DIM // 2, device='cuda')[None, :]
    angles = torch.cat((angles, angles), -1)
    cos, sin = angles.cos().bfloat16(), angles.sin().bfloat16()
    # One CTA alternates between prefill and decode for eight consecutive
    # calls. Slot 2 has its heads split across the first and last descriptor.
    descriptors = [
        [(2, 3)],
        [(slot, head) for head in reversed(range(HEADS)) for slot in (0, 1)],
        [(2, head) for head in (2, 1, 0)],
    ]
    native_k, native_v = initial_k.clone(), initial_v.clone()
    selected_k, selected_v = initial_k.clone(), initial_v.clone()
    shape = (SLOTS, CAPACITY, HEADS, ratio, DIM)
    native_out = torch.full(shape, SENTINEL, dtype=torch.bfloat16, device='cuda')
    selected_out = native_out.clone()

    def launch(binned, subset, k, v, out):
        table = torch.tensor(subset, device='cuda', dtype=torch.int32).reshape(-1, 2)
        tensors = [qkv, k, v, out, qnorm, knorm, cos, sin, positions, rows, table]
        torch.cuda.synchronize()
        result = library.attention_launch(*[x.data_ptr() for x in tensors],
                                         len(subset), ratio, int(binned), int(normalize), int(rope))
        assert result == 0, library.attention_error(result).decode()

    launch(False, [], native_k, native_v, native_out)
    lengths = rows.tolist()
    starts = positions.tolist()
    for slot, count in enumerate(lengths):
        assert torch.isfinite(native_out[slot, :count]).all()
        assert (native_out[slot, :count] != SENTINEL).all()
        assert (native_out[slot, count:] == 0).all()
        for cache in (native_k, native_v):
            assert torch.isfinite(cache[slot, starts[slot]:starts[slot] + count]).all()

    owned_output = torch.zeros(shape[:3], dtype=torch.bool, device='cuda')
    owned_cache = torch.zeros((SLOTS, 64, HEADS), dtype=torch.bool, device='cuda')
    for subset in descriptors:
        launch(True, subset, selected_k, selected_v, selected_out)
        for slot, head in subset:
            # Selecting a head owns every active query and its output padding.
            owned_output[slot, :, head] = True
            start = starts[slot]
            owned_cache[slot, start:start + lengths[slot], head] = True
        assert torch.equal(selected_out[owned_output].view(torch.int16),
                           native_out[owned_output].view(torch.int16))
        assert (selected_out[~owned_output] == SENTINEL).all()
        # Check every cache bit, including prefix, unselected heads and NaNs
        # beyond the active positions. The full model exercises the runtime join.
        for actual, initial, native in ((selected_k, initial_k, native_k), (selected_v, initial_v, native_v)):
            expected = torch.where(owned_cache[..., None], native.view(torch.int16), initial.view(torch.int16))
            assert torch.equal(actual.view(torch.int16), expected)
    assert owned_output.all()

    reference_error = None
    if not normalize and not rope:
        errors = []
        for slot, (position, count) in enumerate(zip(positions.tolist(), rows.tolist())):
            queries = qkv[slot, :count, :, :ratio].float()
            keys = torch.cat((initial_k[slot, :position], qkv[slot, :count, :, ratio]), 0).float()
            values = torch.cat((initial_v[slot, :position], qkv[slot, :count, :, ratio + 1]), 0).float()
            scores = torch.einsum('thrd,khd->thrk', queries, keys) / DIM**0.5
            causal = torch.arange(position + count, device='cuda')[None, :] <= position + torch.arange(count, device='cuda')[:, None]
            probabilities = scores.masked_fill(~causal[:, None, None, :], -float('inf')).softmax(-1)
            reference = torch.einsum('thrk,khd->thrd', probabilities, values)
            torch.testing.assert_close(selected_out[slot, :count].float(), reference, rtol=0.02, atol=0.003)
            errors.append((selected_out[slot, :count].float() - reference).abs().max().item())
        reference_error = max(errors)
    return dict(ratio=ratio, qk_norm=normalize, rope=rope,
                members=sum(map(len, descriptors)), descriptor_sizes=list(map(len, descriptors)),
                token_head_pairs=[sum(lengths[slot] for slot, _ in d) for d in descriptors],
                native_exact=True, private_writes=True,
                torch_max_abs_error=reference_error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build-dir', type=Path, default=Path('/tmp/nas-attention-members'))
    parser.add_argument('--library', type=Path)
    parser.add_argument('--nvcc', default=os.environ.get('NVCC'))
    parser.add_argument('--ccbin', default=os.environ.get('CXX'))
    parser.add_argument('--compile-only', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    path = args.library or build(args)
    if args.compile_only:
        print(f'COMPILED {path}', flush=True)
        return
    import torch
    if torch.cuda.get_device_capability() != (9, 0):
        raise SystemExit('This test requires Hopper sm90.')
    library = ctypes.CDLL(str(path.resolve()))
    library.attention_launch.argtypes = [ctypes.c_void_p] * 11 + [ctypes.c_int] * 5
    library.attention_launch.restype = ctypes.c_int
    library.attention_error.argtypes = [ctypes.c_int]
    library.attention_error.restype = ctypes.c_char_p
    results = [run_case(torch, library, ratio, norm, rope)
               for ratio in (4, 8) for norm, rope in ((False, False), (True, False), (False, True), (True, True))]
    report = dict(gpu=torch.cuda.get_device_name(), checks=results, passed=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
