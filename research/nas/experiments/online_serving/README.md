# Bounded live online serving

This is the existing 48-layer Qwen3-30B-A3B NAS graph behind native MPK's online
host interface. Requests arrive while **one persistent invocation is running**.
A slot can finish, return its text, become idle, and accept another request while
other slots continue. An empty session does not terminate the kernel.

## What is reused

- `OnlinePinnedRuntime`: native pinned request/completion rings, CPU waiting
  queue, background completion polling, token reads and output acknowledgement.
- `LLMEngine`, `TokenizerManager`, and the existing `/v1/completions` and
  `/v1/chat/completions` endpoint functions.
- Native `ModelRunner._allocate_meta_tensors()` for GPU and pinned allocations.
- The existing NAS Qwen graph, packed loader, compiler, slot-private KV pages,
  prefill/decode tasks, FIFO selection, batch descriptors and retirement path.

The new host adapter validates submissions and enforces the finite admission
budget. The GPU changes are in admission, completion publication, and shutdown;
there is no replacement global batch preparation between requests.

## Deliberate limits

- One Hopper GPU, 16 state slots, 16 workers, one scheduler; P=4 chunk capacity.
- **At most `--max-requests` accepted requests per session**, including requests
  waiting on the CPU. This preserves the existing whole-invocation internal
  queue-capacity proof. It is live arrival, not unlimited serving. Restart the
  server/session when its budget is exhausted; additional HTTP requests get 503.
- Prompts contain 1–63 token IDs **after templating**, with at most 64 total
  prompt-plus-generated tokens. No truncation. Generation stops on EOS or the
  64-position cap. The saved final prediction is not run through attention.
- Full four-row prompt chunks use existing kernels; a remaining 1–3 token tail
  uses successive one-row passes. No new partial-chunk kernel or cache manager.
- Greedy decode, local checkpoint and packed cache. Native MPK's endpoint shape
  is reused; this does not implement every OpenAI sampling/max-tokens option.
- `--dense-batching none|qkv|wo|both`; default `none` preserves the faster measured
  full-model baseline. MoE bins remain enabled, B=8 and T=100 microseconds. Dense
  modes use the same settings. Compact K64/8 kernels remain unchanged.
- Consume/release accepted results before normal close. Direct runtime clients
  must call `release_request(rid)` after copying output. A close blocked by held
  output rows reports a timeout and leaves the GPU shutdown flag unset, allowing
  the caller to release rows and retry. Do not free model/buffer storage while
  the kernel still runs. The native engine releases successful results itself.

## Start the server

From the isolated checkout:

```bash
cd /work/hdd/bgpd/elu1/nas_online_serving_20261108T184514Z/checkout
srun --account=bgpd-dtai-gh --partition=ghx4-interactive --gres=gpu:1 \
  --ntasks=1 --cpus-per-task=4 --time=00:20:00 \
  timeout --signal=INT --kill-after=30s 1100 \
  /u/elu1/venvs/reoalece/bin/python -B -u \
  research/nas/experiments/online_serving/serve.py \
  --output /work/hdd/bgpd/elu1/nas_online_serving_20261108T184514Z/results/server_01 \
  --max-requests 64 --ring-capacity 8 --host 127.0.0.1 --port 8000
```

The output directory must be new. The default checkpoint manifest and packed
cache reuse the existing verified files; nothing is downloaded. Override
`--checkpoint` and `--packed-weights` if those locations move.

On the allocated GPU node, or through a localhost tunnel to it:

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"What is 2 plus 3? Answer briefly."}],"stream":false}'
```

The native engine also supplies streaming when `stream=true`. This uses the
same per-slot token history; token streaming required no new NAS scheduler.
Host startup/weight loading is outside generation time. `Ctrl-C` after accepted
requests finish closes the engine and waits for the persistent kernel to exit.

## Validation commands

Host submission policy (no GPU):

```bash
/u/elu1/venvs/reoalece/bin/python -m pytest -q tests/test_resident_online.py
```

Small real GPU graph, with no model download/loading:

```bash
sbatch /work/hdd/bgpd/elu1/nas_online_serving_20261108T184514Z/gpu_protocol.sbatch
```

Its graph is `embedding -> RMSNorm -> dense bin -> last-row gather -> argmax`.
Nonzero deterministic inputs and a PyTorch reference check exact generated token
sequences, EOS and cap. Tests include empty startup, delayed arrival, prompt
lengths 1/3/4/5, all output rows held, acknowledgement/reuse, request/completion
ring wraparound, CPU queue pressure, concurrent callers, reset, and shutdown
with accepted work still queued. This test does not validate attention math.

Full 48-layer Qwen through the unchanged native engine:

```bash
srun --account=bgpd-dtai-gh --partition=ghx4-interactive --gres=gpu:1 \
  --ntasks=1 --cpus-per-task=4 --time=00:15:00 \
  timeout --signal=TERM --kill-after=10s 840 \
  /u/elu1/venvs/reoalece/bin/python -B -u \
  research/nas/experiments/online_serving/smoke.py \
  --output /work/hdd/bgpd/elu1/nas_online_serving_20261108T184514Z/results/qwen_01
```

This submits four concurrent prompts twice with idle gaps between waves. The
same GPU invocation performs NAS prefill and autoregressive decoding. Exact
repeated NAS outputs check replacement/idle reuse; they are not a claim of
bitwise equality to HF's different arithmetic. `responses.json`, graph mappings,
compile flags, environment and `verification.json` stay in the chosen output.
Actual completed checks and job IDs are recorded in the experiment's
`review/VERIFICATION.md`, separate from the runnable test descriptions here.

## Ownership and lifecycle

```text
host submit -> native pinned request ring -> idle slot admission
  -> chunked prefill -> autoregressive passes -> EOS/cap
  -> native pinned completion ring -> host copies result -> host ACK
  -> slot is available for another request
```

The host-visible request ID and the reusable slot ID are different. The slot's
execution epoch increases across replacement requests, preventing old task
completions from matching new work. No shared KV metadata is compacted.

`resident_online.cuh` reads request entries only after native system acquire,
then clears their ready flag after the prompt is copied. Prediction/completion
publication uses the existing system release helpers. If the completion ring is
full, the controller retries later while still retiring other worker work.
`online_output_state[slot]` distinguishes pending and published completions.
Clearing a completion-ring entry is not the output acknowledgement: only the
native `pinned_step[slot] = -1` acknowledgement permits slot reuse.

The model runner launches on a **dedicated CUDA stream**. Otherwise waiting for
persistent completion on the default stream could block host token readback.
All output reads occur before acknowledgement; the model and metadata remain
alive until `engine.close()` joins the kernel thread.

## Source map

- `include/mirage/persistent_kernel/resident_online.cuh`: pinned admission,
  output history and nonblocking host completion publication.
- `resident_slot_restart.cuh`: fresh idle-slot activation, prompt tail handling,
  online polling and bounded binding validation.
- `resident_persistent_kernel.cuh`: pinned metadata ABI, allocations and reset.
- `experimental_moe_runtime.cuh`: one online poll in the existing controller loop.
- `python/mirage/mpk/resident_online_runtime.py`: small native-transport adapter.
- `runner.py`: the existing Qwen graph/loader presented as a native engine runner.
- `serve.py`: native endpoint reuse; `smoke.py`: real-model live-arrival check.
