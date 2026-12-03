#!/usr/bin/env python3
"""Real GPU online-serving protocol test, without checkpoint loading.

Native graph: embedding -> RMSNorm -> binned dense -> last-row gather -> argmax.
This is a protocol test, not a language-model or attention correctness test.
The persistent invocation stays alive during host idle periods and live submits.

Run on Hopper from the checkout root:
  timeout 240 /u/elu1/venvs/reoalece/bin/python -u \
    research/nas/tests/test_online_serving_gpu.py --output /work/.../online_test

Even --compile-only needs real CUDA tensors/properties; no mocked GPU setup.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import importlib
import hashlib
import shutil
import json
import os
from pathlib import Path
import sys
import threading
import time
import traceback

ROOT = Path(__file__).resolve().parents[3]
SLOTS, P, H, VOCAB, EOS, MAX_REQUESTS = 16, 4, 512, 512, 7, 48


def save(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def environment():
    os.environ.update(MIRAGE_HOME=str(ROOT), MIRAGE_ROOT=str(ROOT),
        MIRAGE_TASK_GRAPH_MODE="resident_data",
        MIRAGE_RESIDENT_EXECUTION_MODE="scheduler_dispatch",
        MIRAGE_DENSE_BATCHING="qkv", MIRAGE_DENSE_BATCH_ROWS="2",
        MIRAGE_DENSE_TIMEOUT_US="100", MIRAGE_MOE_BATCH_ROWS="2",
        MIRAGE_MOE_TIMEOUT_US="100", MIRAGE_MOE_EARLY_COALESCE="0",
        MIRAGE_MOE_DEADLINE_COALESCE="0", MIRAGE_COMPARE_SEQUENCE_REPEATS="1",
        MPK_MAX_TOKENS_PER_REQUEST=str(SLOTS * P))
    if os.environ.get("MIRAGE_RESIDENT_SLOT_ITERATIONS"):
        raise ValueError("Unset MIRAGE_RESIDENT_SLOT_ITERATIONS")
    sys.path.insert(0, str(ROOT / "python"))


@contextmanager
def compile_options(out, all_ops_mode=None):
    module = importlib.import_module("mirage.mpk.persistent_kernel")
    original = module.get_compile_command
    def command(*args, **kwargs):
        cmd = [x for x in original(*args, **kwargs) if x != "-arch=sm_90a"]
        # Five tasks/pass and <=64 passes/request. Each ring can hold the entire
        # bounded invocation; this does not assume consumers keep up.
        cmd[1:1] = ["-DMIRAGE_EXPERIMENTAL_MOE_BATCHING=1",
            f"-DNAS_MOE_STATE_SLOTS={SLOTS}", "-DNAS_MOE_LAYERS=1",
            "-DNAS_MOE_TOP_K=1", f"-DNAS_MOE_H={H}", "-DNAS_MOE_I=128",
            "-DNAS_MOE_WORKER_QUEUE_LEN=32768", "-DNAS_MOE_COMPLETION_QUEUE_LEN=32768",
            "-DNAS_MOE_SCHED_QUEUE_LEN=8192", "-DNAS_SELECTOR_FIFO=1",
            "-DNAS_FIFO_CACHE_OLDEST=1", "-DNAS_FIFO_SKIP_STATIC_CHECKS=1",
            "-DNAS_FIFO_HOT_RECORDS=1"]
        if all_ops_mode is not None:
            cmd[1:1] = ["-DNAS_BATCH_ALL_OPS=1"]
        save(out / "compile_command_initial.json", cmd)
        return cmd
    module.get_compile_command = command
    try:
        yield
    finally:
        module.get_compile_command = original


def build(torch, mi, out, all_ops_mode=None):
    from mirage.engine.model_runner import ModelRunner, RunnerConfig
    settings = RunnerConfig(model="synthetic-online-protocol",
        max_num_batched_requests=SLOTS, max_num_batched_tokens=SLOTS * P,
        max_seq_length=64, max_num_pages=SLOTS, page_size=64, pinned_ring_capacity=2)
    # Reuse native pinned transport allocations, adding its new KV-group suffix.
    meta = ModelRunner._allocate_meta_tensors(settings)
    for name in ("paged_kv_indptr_buffer", "paged_kv_indices_buffer",
                 "paged_kv_last_page_len_buffer", "paged_kv_indices_snapshot"):
        meta[name + "_0"] = meta.pop(name)
    pk = mi.PersistentKernel(mode="online_pinned", world_size=1, mpi_rank=0,
        num_workers=4, num_local_schedulers=1, num_remote_schedulers=0,
        max_seq_length=64, max_num_batched_requests=SLOTS,
        max_num_batched_tokens=SLOTS * P, max_num_pages=SLOTS, page_size=64,
        pinned_ring_capacity=2, meta_tensors=meta, profiler_tensor=None, trace_name="",
        spec_decode_config=None, use_cutlass_kernel=True, task_graph_mode="resident_data",
        eos_token_id=EOS)
    # IDs 0..6 predict ID+1; other IDs predict themselves. ID200 tests the cap.
    # Each activation is nonzero; one coordinate clearly wins after RMSNorm.
    target = torch.arange(VOCAB, dtype=torch.int64)
    target[:EOS] += 1
    embedding = torch.full((VOCAB, H), 1 / 256, dtype=torch.bfloat16)
    embedding[torch.arange(VOCAB), target] = 1
    weight = torch.eye(H, dtype=torch.bfloat16)
    reference = (embedding.float() * torch.rsqrt(
        embedding.float().square().mean(dim=1, keepdim=True) + 1e-6)).bfloat16()
    transition = (reference.float() @ weight.float().T).bfloat16().argmax(1).tolist()
    assert transition == target.tolist()
    buffers = {}
    def attach(name, value):
        buffers[name] = value
        return pk.attach_input(value, name=name)
    def empty(name, shape, dtype=torch.bfloat16):
        return attach(name, torch.empty(shape, dtype=dtype, device="cuda"))
    ids = torch.full((SLOTS, P), -1, dtype=torch.int64, device="cuda")
    embedded = empty("embedded", (SLOTS * P, H))
    pk.embed_layer(attach("slot_ids", ids.view(1, SLOTS * P)),
        attach("embedding_weight", embedding.cuda()), embedded,
        grid_dim=(1, SLOTS, 1), block_dim=(256, 1, 1), input_source=1)
    norm = empty("normalized", (SLOTS * P, H))
    pk.rmsnorm_layer(embedded, attach("norm_weight", torch.ones(H, dtype=torch.bfloat16,
        device="cuda")), norm, grid_dim=(SLOTS, 1, 1), block_dim=(256, 1, 1))
    projected = empty("projected", (SLOTS * P, H))
    # The marker activates the actual dense-bin controller. No attention math is
    # needed to test admission, chunk/decode switching, feedback, or output leases.
    pk.linear_layer(norm, attach("projection_weight", weight.cuda()), projected,
        grid_dim=(SLOTS, 1, 1), block_dim=(256, 1, 1), chunk_rows_per_task=P,
        batch_kind="qkv")
    last = empty("last_hidden", (SLOTS, H))
    pk.gather_last_slot_row_layer(projected, last, grid_dim=(SLOTS, 1, 1),
                                  block_dim=(256, 1, 1), chunk_rows_per_task=P)
    predicted = empty("predicted_tokens", (SLOTS, 1), torch.int64)
    pk.argmax_row_layer(last, predicted, grid_dim=(SLOTS, 1, 1), block_dim=(256, 1, 1))
    graph = json.loads(pk.generate_task_graph()["json_file"])
    owners = []
    for node in graph["all_data"]:
        view = node["outputs"][0]
        tensor = buffers[view["base_ptr"]]
        owners.append(view["offset"] // (tensor.numel() * tensor.element_size() // SLOTS))
    pk.set_request_slots(owners)
    graph = json.loads(pk.generate_task_graph()["json_file"])
    assert len(graph["all_data"]) == 5 * SLOTS and len(graph["resident_tasks"]) == 5
    assert all(owners[e["src_data_id"]] == owners[e["dst_data_id"]]
               for e in graph["data_edges"])
    save(out / "native_graph.json", graph)
    if all_ops_mode is not None:
        # Concrete native IDs keep the ordinary gather/argmax outside bins.
        # Both families are listed even when disabled, preserving stable IDs.
        names = {node["outputs"][0]["base_ptr"]: node["resident_task_id"]
                 for node in graph["all_data"]}
        enabled = {"baseline": set(), "norm": {"norm"},
                   "all": {"embedding", "norm"}}[all_ops_mode]
        additions = [(names["embedded"], "embedding"),
                     (names["normalized"], "norm")]
        setting = ",".join(f"{family}:{kind}:-1:{int(kind in enabled)}"
                           for family, kind in sorted(additions))
        os.environ.update(MIRAGE_BATCH_FAMILIES=setting,
                          MIRAGE_ROW_BATCH_ROWS="1", MIRAGE_ROW_TIMEOUT_US="0")
        save(out / "families.json", dict(mode=all_ops_mode, setting=setting,
             ordinary=["last_hidden", "predicted_tokens"],
             expected_root="embedding; input IDs prepared before FIFO admission"))
    # Staging buffers are initially empty. Online admission populates them from
    # the pinned inbox after launch; this is not an offline preloaded request run.
    rows = MAX_REQUESTS * 64
    inputs = torch.full((rows, 1), -1, dtype=torch.int64, device="cuda")
    saved = torch.empty((rows, H), dtype=torch.bfloat16, device="cuda")
    lengths = torch.zeros(MAX_REQUESTS, dtype=torch.int32, device="cuda")
    prompts = torch.zeros_like(lengths)
    history = torch.full((rows, 1), -1, dtype=torch.int64, device="cuda")
    with compile_options(out, all_ops_mode):
        pk.compile(context_io=(inputs, saved, ids, buffers["last_hidden"]),
            context_prefill=(prompts, lengths), context_chunk_size=P,
            context_autoregressive=(buffers["predicted_tokens"], history),
            resident_online_max_requests=MAX_REQUESTS, output_dir=str(out / "compiled"))
    save(out / "compile_command.json", pk._compile_command)
    return pk, buffers, transition


class Session:
    """One GPU invocation; copies use an independent, preallocated stream."""
    def __init__(self, torch, pk, runtime, timeout):
        self.torch, self.pk, self.runtime, self.timeout = torch, pk, runtime, timeout
        self.transfer = torch.cuda.Stream()
        self.launch = torch.cuda.Stream()
        self.launch.wait_stream(torch.cuda.current_stream())
        self.host_row = torch.empty(64, dtype=torch.int64, pin_memory=True)
        self.done, self.error, self.outputs = threading.Event(), None, []

    def start(self, *, background_drain=True):
        self.runtime.reset()
        if background_drain:
            self.runtime.start()
        # The native launcher appends a wait for worker/scheduler completion to
        # this stream. Keep the ordinary default stream free for host utilities.
        self.pk(default_stream=self.launch)
        def wait():
            try:
                self.pk.wait()
            except BaseException as error:
                self.error = error
            finally:
                self.done.set()
        threading.Thread(target=wait, daemon=True).start()

    def idle(self):
        time.sleep(0.03)
        assert not self.done.is_set(), "Persistent GPU invocation exited while idle"
        assert not self.runtime.drain_completions()

    def result(self, rid, prompt, transition, release=True):
        row, final = self.runtime.wait_for_request(rid, timeout=self.timeout)
        assert 0 <= row < SLOTS and 0 <= final < 64
        # Acquired completion + withheld acknowledgement protects the row.
        # No global device synchronize or GPU allocation while the kernel runs.
        with self.torch.cuda.stream(self.transfer):
            self.host_row[:final + 1].copy_(
                self.pk.meta_tensors["tokens"][row, :final + 1], non_blocking=True)
        self.transfer.synchronize()
        actual, expected = self.host_row[:final + 1].tolist(), list(prompt)
        while len(expected) < 64:
            expected.append(transition[expected[-1]])
            if expected[-1] == EOS:
                break
        assert actual == expected, (rid, actual, expected)
        assert self.runtime.find_row_for_rid(rid) == row
        record = dict(rid=rid, row=row, prompt_length=len(prompt), final_step=final,
            generated_tokens=len(actual) - len(prompt), tokens=actual)
        self.outputs.append(record)
        if release:
            assert self.runtime.release_request(rid)
        return record

    def finish(self):
        self.runtime.request_shutdown(timeout=self.timeout)
        if not self.done.wait(self.timeout):
            raise TimeoutError("GPU did not exit after shutdown; outer timeout is required")
        self.runtime.stop()
        if self.error:
            raise self.error


def cases(torch, pk, transition, args, report):
    from mirage.mpk.resident_online_runtime import ResidentOnlineRuntime
    runtime = ResidentOnlineRuntime(pk, vocab_size=VOCAB)
    def passed(name, **details):
        row = dict(case=name, passed=True, **details)
        report["cases"].append(row)
        save(args.output / "report.json", report)
        print(json.dumps(row), flush=True)
    def tensor(prompt):
        return torch.tensor(prompt, dtype=torch.int64)  # CPU submission.
    def consume_ready(session, requests):
        # Submission threads can publish in any order. Waiting for one chosen
        # RID could deadlock while other completed RIDs retain every slot.
        pending = dict(requests)
        deadline = time.monotonic() + args.case_timeout
        while pending:
            runtime.drain_completions()
            ready = [rid for rid in pending if runtime.get_completion(rid) is not None]
            for rid in ready:
                session.result(rid, pending.pop(rid), transition)
            if pending and time.monotonic() >= deadline:
                raise TimeoutError(f"Waiting for online results {list(pending)}")
            if not ready:
                time.sleep(0.001)
    empty = Session(torch, pk, runtime, args.case_timeout)
    empty.start()
    empty.idle()
    empty.finish()
    passed("empty_idle_shutdown")
    session = Session(torch, pk, runtime, args.case_timeout)
    session.start()
    session.idle()
    passed("reset_and_second_idle_invocation")
    lengths, held = (1, 3, P, 5), {}
    for i in range(SLOTS):
        # Length5 deliberately predicts EOS at its intermediate full chunk.
        # That prediction must be ignored until the final prompt row is consumed.
        prompt = [6] * 5 if lengths[i % 4] == 5 else [2] * (lengths[i % 4] - 1) + [6]
        rid = 1000 + 17 * i
        runtime.submit(rid, tensor(prompt))
        held[rid] = prompt
    completed = {rid: session.result(rid, prompt, transition, release=False)
                 for rid, prompt in held.items()}
    assert len({row["row"] for row in completed.values()}) == SLOTS
    passed("live_arrivals_prompt_tails_eos", prompt_lengths=list(lengths), count=SLOTS)
    extra_rid, extra_prompt = 9001, [1, 2, 3, 4, 5]
    runtime.submit(extra_rid, tensor(extra_prompt))
    time.sleep(0.03)
    assert runtime.get_completion(extra_rid) is None
    assert runtime.find_row_for_rid(extra_rid) == -1
    for rid, row in completed.items():
        assert runtime.find_row_for_rid(rid) == row["row"]
        assert runtime.get_current_step_at_row(row["row"]) == row["final_step"]
    first = next(iter(held))
    # Re-read a held output after another request has attempted admission.
    stable = session.result(first, held[first], transition, release=False)
    assert stable["tokens"] == completed[first]["tokens"]
    session.outputs.pop()  # Keep one report record per logical request.
    assert runtime.release_request(first)
    reused = session.result(extra_rid, extra_prompt, transition)
    assert reused["row"] == completed[first]["row"]
    for rid in held:
        if rid != first:
            assert runtime.release_request(rid)
    passed("output_ack_holds_row_and_enables_reuse", reused_row=reused["row"])
    time.sleep(0.03)
    assert not session.done.is_set()
    runtime.submit(9101, tensor([200]))
    cap = session.result(9101, [200], transition)
    assert cap["final_step"] == 63 and cap["generated_tokens"] == 63
    passed("late_submit_after_idle_and_64_token_cap", **cap)
    # >S requests through a two-entry ring exercises waiting and wraparound.
    requests = [(10000 + i, [1] * (i % 5) + [6]) for i in range(MAX_REQUESTS - 18)]
    requests[0] = (requests[0][0], [200] * 62 + [6])  # Longest admitted prompt: 63.
    with ThreadPoolExecutor(max_workers=4) as pool:
        immediate = list(pool.map(lambda x: runtime.submit(x[0], tensor(x[1])), requests))
    assert runtime.accepted_count == MAX_REQUESTS
    assert not all(immediate), "Expected CPU waiting when requests exceed slots plus ring capacity"
    try:
        runtime.submit(99999, tensor([6]))
    except RuntimeError as error:
        assert "budget" in str(error).lower()
    else:
        raise AssertionError("Online session accepted over-budget request")
    consume_ready(session, requests)
    session.finish()
    passed("concurrent_ring_wrap_and_budget_rejection", count=len(requests),
           immediate=sum(immediate), cpu_queued=len(immediate) - sum(immediate))
    report["outputs"] = session.outputs
    # Busy shutdown does not implicitly acknowledge somebody else's output.
    # Keep reading/releasing while the close thread flushes accepted submissions.
    busy = Session(torch, pk, runtime, args.case_timeout)
    busy.start(background_drain=False)
    requests = [(20000 + i, [6]) for i in range(SLOTS + 6)]
    for rid, prompt in requests[:SLOTS]:
        runtime.submit(rid, tensor(prompt))
    # All SLOTS one-token prompts finish at step 1. Hold the two completion
    # cells full until even the last row has reached EOS, with no work left
    # for a GPU worker. Flush only the input queue during this interval.
    comp_ready = pk.meta_tensors["pinned_comp_ready"]
    deadline = time.monotonic() + args.case_timeout
    while not (all(runtime.get_current_step_at_row(slot) == 1 for slot in range(SLOTS))
               and all(pk.load_i32_acquire(comp_ready.data_ptr(), cell) == 1
                       for cell in range(pk.pinned_ring_capacity))):
        runtime.flush_waiting()
        if time.monotonic() >= deadline:
            raise TimeoutError("Waiting for every slot to finish behind a full completion ring")
        time.sleep(0.001)
    time.sleep(0.03)
    # Draining ring cells must wake publication for the remaining SLOTS-2
    # results. Keep every output row host-owned throughout.
    for rid, prompt in requests[:SLOTS]:
        busy.result(rid, prompt, transition, release=False)
    assert len({result["row"] for result in busy.outputs}) == SLOTS
    passed("completion_ring_space_wakes_publication_before_row_ack",
           held_rows=SLOTS, ring_capacity=pk.pinned_ring_capacity)
    runtime.start()
    for rid, prompt in requests[SLOTS:]:
        runtime.submit(rid, tensor(prompt))
    assert runtime.waiting_count > 0
    try:
        runtime.request_shutdown(timeout=0)
    except TimeoutError:
        pass
    else:
        raise AssertionError("Shutdown unexpectedly dropped CPU-queued requests")
    flag = pk.meta_tensors["pinned_shutdown"]
    assert pk.load_i32_acquire(flag.data_ptr(), 0) == 0
    try:
        runtime.submit(99999, tensor([6]))
    except RuntimeError as error:
        assert "closing" in str(error).lower()
    else:
        raise AssertionError("Closing session accepted a new request")
    passed("held_outputs_block_shutdown_without_dropping_waiting_requests")
    errors = []
    def close():
        try:
            runtime.request_shutdown(timeout=args.case_timeout)
        except BaseException as error:
            errors.append(error)
    closer = threading.Thread(target=close, daemon=True)
    closer.start()
    # Reuse a single row so the last accepted request is still at the ring
    # head when shutdown becomes visible. Every other row remains host-owned.
    held_rid = requests[0][0]
    for rid, prompt in requests[SLOTS:-1]:
        assert runtime.release_request(held_rid)
        busy.result(rid, prompt, transition, release=False)
        held_rid = rid
    closer.join(args.case_timeout)
    assert not closer.is_alive() and not errors, errors
    last_rid, prompt = requests[-1]
    assert pk.load_i32_acquire(flag.data_ptr(), 0) == 1
    assert not busy.done.wait(0.03) and runtime.find_row_for_rid(last_rid) == -1
    assert runtime.release_request(held_rid)
    busy.result(last_rid, prompt, transition, release=False)
    busy.finish()
    held_outputs = busy.outputs[1:SLOTS] + [busy.outputs[-1]]
    assert len({result["row"] for result in held_outputs}) == SLOTS
    for result in held_outputs:
        assert runtime.find_row_for_rid(result["rid"]) == result["row"]
        assert runtime.release_request(result["rid"])
    passed("busy_shutdown_drains_accepted_requests", count=len(requests),
           final_rows_still_host_owned=len(held_outputs))
    report["busy_outputs"] = busy.outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case-timeout", type=float, default=20)
    parser.add_argument("--watchdog-seconds", type=float, default=220)
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--all-ops-mode", choices=("baseline", "norm", "all"),
                        help="Opt in to concrete embedding/norm bins for the existing protocol tests")
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    source = Path(__file__).resolve()
    shutil.copyfile(source, args.output / "test_online_serving_gpu.py")
    report = dict(passed=False, generated=False, compiled=False, executed=False, cases=[],
                  source_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    save(args.output / "report.json", report)
    finished = threading.Event()
    def watchdog():
        if not finished.wait(args.watchdog_seconds):
            report.update(error="GPU harness watchdog timeout", passed=False)
            save(args.output / "report.json", report)
            os._exit(124)
    threading.Thread(target=watchdog, daemon=True).start()
    try:
        environment()
        import torch
        import mirage as mi
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
            raise RuntimeError("Real Hopper CUDA device required; no execution recorded")
        torch.cuda.set_device(0)
        torch.set_num_threads(2)
        torch.backends.cuda.matmul.allow_tf32 = False
        save(args.output / "environment.json", dict(python=sys.executable,
            torch=torch.__version__, mirage=mi.__file__, gpu=torch.cuda.get_device_name(),
            node=os.uname().nodename, job=os.getenv("SLURM_JOB_ID"), slots=SLOTS,
            workers=4, schedulers=1, chunk_capacity=P, width=H, vocabulary=VOCAB,
            request_budget=MAX_REQUESTS, ring_capacity=2,
            mode="resident_data/scheduler_dispatch/online_pinned",
            reference="CPU PyTorch BF16 embedding/RMSNorm/GEMM/argmax; exact token outputs"))
        pk, buffers, transition = build(torch, mi, args.output, args.all_ops_mode)
        report.update(generated=True, compiled=True)
        save(args.output / "report.json", report)
        if not args.compile_only:
            cases(torch, pk, transition, args, report)
            report.update(executed=True, passed=True)
        save(args.output / "report.json", report)
        print(json.dumps(dict(passed=report["passed"], compiled=True,
            executed=report["executed"], output=str(args.output))), flush=True)
        pk.finalize()
        finished.set()
    except BaseException as error:
        report.update(error=repr(error), traceback=traceback.format_exc(),
                      generated=(args.output / "native_graph.json").exists(),
                      compiled=bool(list((args.output / "compiled").glob("*.so"))))
        save(args.output / "report.json", report)
        traceback.print_exc()
        # Never let destructor/finalize hide an assertion behind a hung kernel.
        # Process exit releases its CUDA context; successful tests finalize normally.
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)


if __name__ == "__main__":
    main()
