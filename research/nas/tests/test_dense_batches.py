"""Exercise the real Hopper compact dense adapter with Qwen rectangular weights.

Run on a Hopper GPU; no checkpoint or installation is needed. The standalone
nvcc/ctypes pattern follows tests/runtime_python/hopper/test_attention_tail_hopper.py.
--compile-only builds sm90a code without importing PyTorch or initializing CUDA;
that mode is build evidence only, never a GPU correctness pass.

Examples from the checkout root (set NVCC/NVCC_CCBIN when they are not on PATH):
  python research/nas/tests/test_dense_batches.py --compile-only --build-dir BUILD
  python research/nas/tests/test_dense_batches.py --library BUILD/dense_batches.so
  python research/nas/tests/test_dense_batches.py  # build and run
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


P = 4
SLOTS = 32
PHYSICAL_ROWS = 16
SHAPES = (("qkv", 2048, 5120), ("wo", 4096, 2048), ("lm_head", 2048, 151936))
SEED = 740
# Inputs and weights are BF16; WGMMA accumulates in FP32 and stores BF16.
# A BF16 rounding step is at most ~0.39% relative. The small absolute allowance
# also covers FP32 summation differences near zero. TF32 is disabled below.
RTOL = 5e-3
ATOL = 5e-4
SENTINEL = -123.0  # Exactly representable in BF16, far outside expected results.


def token_row(slot, token):
    assert 0 <= slot < SLOTS and 0 <= token < P
    return slot * P + token


def chunk(slot):
    return [token_row(slot, token) for token in range(P)]


def cases():
    # Production decode consumes token 0; prefill chunks cover tokens 0..3.
    mixed = chunk(17) + chunk(3) + [token_row(26, 0)]
    # Each entry is (name, descriptor input rows, optional output row override).
    # Unsorted, separated slots expose accidental contiguous-row addressing.
    return [
        ("decode_1", [[token_row(11, 0)]], None),
        ("prefill_decode_9", [mixed], None),
        ("prefill_16", [chunk(21) + chunk(2) + chunk(13) + chunk(8)], None),
        # Two CTAs write disjoint tokens of slot 4. Its four-token prefill is
        # complete only when BOTH descriptors have finished.
        ("split_slot_two_descriptors", [
            chunk(4)[:2] + chunk(18) + [token_row(27, 0)],
            chunk(7) + chunk(4)[2:] + [token_row(30, 0)],
        ], None),
        # Check the optional scatter destination separately from input indexing.
        ("output_remap_9", [mixed], [chunk(24) + chunk(28) + [token_row(31, 3)]]),
    ]


def build_library(args, build_dir):
    root = Path(__file__).resolve().parents[3]
    nvcc = args.nvcc or shutil.which("nvcc")
    if not nvcc:
        raise SystemExit("Set NVCC or pass --nvcc to build the CUDA wrapper.")
    build_dir.mkdir(parents=True, exist_ok=True)
    library = build_dir / "dense_batches.so"
    cuda_root = Path(nvcc).resolve().parents[1]
    command = [
        nvcc, str(Path(__file__).with_suffix(".cu")), "-o", str(library),
        "-shared", "-Xcompiler", "-fPIC", "-std=c++20", "-O3",
        "-gencode", "arch=compute_90a,code=sm_90a",
        "-DMIRAGE_BACKEND_USE_CUDA", "-DMIRAGE_GRACE_HOPPER", "-DMPK_TARGET_CC=90",
        f"-I{root / 'include'}", f"-I{root / 'include/mirage/persistent_kernel'}",
        f"-I{root / 'deps/cutlass/include'}", "--expt-relaxed-constexpr",
    ]
    if args.ccbin:
        command += ["-ccbin", args.ccbin]
    # The driver stub permits linking on a login node without a GPU/driver.
    # Do not embed its path as an rpath: the GPU run must load the real driver.
    stubs = cuda_root / "lib64/stubs"
    if stubs.is_dir():
        command += [f"-L{stubs}"]
    command += ["-lcuda"]
    print("BUILD " + shlex.join(command), flush=True)
    subprocess.run(command, check=True)
    return library


def load_library(path):
    lib = ctypes.CDLL(str(path.resolve()))
    lib.dense_launch.argtypes = [ctypes.c_void_p] * 8 + [ctypes.c_int] * 3
    lib.dense_launch.restype = ctypes.c_int
    lib.dense_shared_bytes.argtypes = []
    lib.dense_shared_bytes.restype = ctypes.c_int
    lib.dense_error_string.argtypes = [ctypes.c_int]
    lib.dense_error_string.restype = ctypes.c_char_p
    return lib


def check_case(torch, lib, name, descriptors, output_descriptors, x, weights, reference):
    destinations = descriptors if output_descriptors is None else output_descriptors
    source_rows = [row for rows in descriptors for row in rows]
    target_rows = [row for rows in destinations for row in rows]
    assert len(source_rows) == len(set(source_rows))
    assert len(target_rows) == len(set(target_rows))
    assert len(descriptors) == len(destinations)
    assert all(0 < len(rows) <= PHYSICAL_ROWS for rows in descriptors)
    assert [len(rows) for rows in descriptors] == [len(rows) for rows in destinations]
    k, n = x.shape[1], weights.shape[0]
    count = len(descriptors)

    # Poison unused IDs. They must never be read by inactive physical rows.
    # int32(-1) has the uint32_t poison bit pattern expected by the adapter.
    rows = torch.full((count, PHYSICAL_ROWS), -1, device="cuda", dtype=torch.int32)
    out_rows = rows.clone()
    routing = torch.zeros_like(rows)
    for descriptor, (src, dst) in enumerate(zip(descriptors, destinations)):
        rows[descriptor, :len(src)] = torch.tensor(src, device="cuda", dtype=torch.int32)
        out_rows[descriptor, :len(dst)] = torch.tensor(dst, device="cuda", dtype=torch.int32)
        routing[descriptor, :len(src)] = 1
    counts = torch.tensor([len(rows) for rows in descriptors], device="cuda", dtype=torch.int32)
    mask = torch.tensor([0, 1], device="cuda", dtype=torch.int32)  # E=1.
    source_index = torch.tensor(source_rows, device="cuda", dtype=torch.long)
    target_index = torch.tensor(target_rows, device="cuda", dtype=torch.long)
    expected = reference.index_select(0, source_index)

    # Guard complete rows on both sides of the allocation as well as every
    # inactive slot/token row. No holes are allowed to become implicit row zero.
    backing = torch.full((SLOTS * P + 2, n), SENTINEL, device="cuda", dtype=torch.bfloat16)
    output = backing[1:-1]
    untouched = torch.ones(SLOTS * P + 2, device="cuda", dtype=torch.bool)
    untouched[target_index + 1] = False
    before = backing.clone()
    input_before = x.clone()
    weight_before = weights.clone()
    metadata = (rows, out_rows, routing, counts, mask)
    metadata_before = tuple(value.clone() for value in metadata)
    max_error = 0.0
    # Reuse the same immutable descriptors and allocations. The second pass also
    # checks that the adapter does not consume/change the descriptor metadata.
    for replay in range(2):
        backing.copy_(before)
        torch.cuda.synchronize()  # ctypes launches on the CUDA default stream.
        result = lib.dense_launch(
            x.data_ptr(), weights.data_ptr(), routing.data_ptr(), mask.data_ptr(),
            output.data_ptr(), rows.data_ptr(), counts.data_ptr(),
            None if output_descriptors is None else out_rows.data_ptr(), count, k, n,
        )
        if result:
            error = lib.dense_error_string(result).decode()
            raise AssertionError(f"{name}: CUDA error {result}: {error}")
        actual = output.index_select(0, target_index).float()
        assert torch.isfinite(actual).all().item(), f"{name}: non-finite selected output"
        torch.testing.assert_close(actual, expected, rtol=RTOL, atol=ATOL)
        assert torch.equal(backing[untouched], before[untouched]), f"{name}: inactive/guard row changed"
        assert torch.equal(x, input_before), f"{name}: input changed"
        assert torch.equal(weights, weight_before), f"{name}: weight changed"
        assert all(torch.equal(a, b) for a, b in zip(metadata, metadata_before)), f"{name}: metadata changed"
        max_error = max(max_error, (actual - expected).abs().max().item())
    print(json.dumps(dict(
        case=name, K=k, N=n, descriptor_rows=[len(rows) for rows in descriptors],
        input_rows=source_rows, output_rows=target_rows, replays=2,
        max_abs_error=max_error, rtol=RTOL, atol=ATOL,
        inactive_and_guard_rows_unchanged=True, status="PASS",
    )), flush=True)


def run_gpu(library):
    import torch  # --compile-only intentionally needs no PyTorch or GPU.

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        raise SystemExit("GPU correctness requires a Hopper (sm90) CUDA device; no GPU pass recorded.")
    torch.backends.cuda.matmul.allow_tf32 = False
    lib = load_library(library)
    shared_bytes = lib.dense_shared_bytes()
    assert shared_bytes == 205824
    print(json.dumps(dict(
        device=torch.cuda.get_device_name(), seed=SEED, physical_rows=PHYSICAL_ROWS,
        threads=256, dynamic_shared_bytes=shared_bytes, slot_tokens=P,
        reference="BF16 inputs converted to FP32 matmul; TF32 disabled",
    )), flush=True)
    generator = torch.Generator(device="cuda").manual_seed(SEED)
    for projection, k, n in SHAPES:
        x = (torch.randn(SLOTS * P, k, device="cuda", generator=generator) * 0.25).bfloat16()
        weights = (torch.randn(n, k, device="cuda", generator=generator) / k**0.5).bfloat16()
        # Keep every stored operand nonzero, including any exact random zero.
        x.masked_fill_(x == 0, 1 / 128)
        weights.masked_fill_(weights == 0, 1 / 128)
        reference = x.float() @ weights.float().T
        assert torch.isfinite(reference).all().item()
        for name, descriptors, outputs in cases():
            check_case(torch, lib, f"{projection}/{name}", descriptors, outputs, x, weights, reference)
    print(f"PASS: {len(SHAPES) * len(cases())} GPU cases across QKV, W_O, and the LM head, "
          "each replayed twice.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compile-only", action="store_true", help="build only; no GPU correctness claim")
    parser.add_argument("--build-dir", type=Path, help="keep the compiled wrapper in this directory")
    parser.add_argument("--library", type=Path, help="run a wrapper already built from this checkout")
    parser.add_argument("--nvcc", default=os.environ.get("NVCC"))
    parser.add_argument("--ccbin", default=os.environ.get("NVCC_CCBIN"))
    args = parser.parse_args()
    if args.library:
        if args.compile_only or args.build_dir:
            parser.error("--library cannot be combined with --compile-only or --build-dir")
        run_gpu(args.library)
        return
    # Temporary builds live alongside this test and are removed on completion.
    with tempfile.TemporaryDirectory(prefix=".dense-batches-", dir=Path(__file__).parent) as temporary:
        library = build_library(args, (args.build_dir or Path(temporary)).resolve())
        if args.compile_only:
            print(f"COMPILE PASS: {library}; GPU correctness was not run.", flush=True)
        else:
            run_gpu(library)


if __name__ == "__main__":
    main()
