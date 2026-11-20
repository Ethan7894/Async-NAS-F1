# Explicit-family bins: small correctness harness

This isolated implementation extends the existing FIFO controller to named
embedding, transformer RMSNorm, router, top-k, SiLU, weighted sum, residual-add,
and joined-attention families. The graph uses one DataId per family and slot.
In `--mode all`, final RMSNorm, the LM head, and argmax each have their own
bin. With 16 slots and chunk capacity 4, the norm and logits buffers hold 64
rows, and the prediction buffer holds 16 token IDs. A full prefill chunk
contributes four members to each bin. At argmax, members 0, 1, and 2 skip
the vocabulary reduction. Member 3 reduces its own logits and writes the
slot's token ID. During decode, member 0 is the only active row and writes
the ID. The slot can advance after all its argmax members retire, including
members that skipped the reduction. ContextIO saves the corresponding
pre-normalization hidden row directly from the final decoder layer.

`baseline` means the preserved W13/W2/QKV/W_O binning with the newly named row
families disabled. It is not native MPK. Every comparison mode uses the same
native generated graph, seeded nonzero weights, inputs, and readout. Their
ordinary attention baseline also uses the joined-head registration. Omitting
all-ops opt-in in the full online runner preserves the earlier per-head graph;
these small diagnostic modes are not an unmodified-baseline throughput study.

## Small full-pipeline test

From this checkout, on a Hopper GPU with the existing Mirage environment:

```bash
export PYTHONPATH="$PWD/python"
timeout 240 /u/elu1/venvs/reoalece/bin/python -B -u \
  research/nas/experiments/all_ops_bins/demo.py \
  --mode baseline --trials 2 --trace --output /work/hdd/bgpd/elu1/RESULTS/baseline

timeout 240 /u/elu1/venvs/reoalece/bin/python -B -u \
  research/nas/experiments/all_ops_bins/demo.py \
  --mode all --trials 2 --trace \
  --baseline /work/hdd/bgpd/elu1/RESULTS/baseline/outputs.pt \
  --output /work/hdd/bgpd/elu1/RESULTS/all
```

Additional modes are `norm`, `topk`, and `norm_topk`. Defaults are 16 state slots,
32 requests, 4 workers, 16 descriptors, P=4, top-k=2, and two layers (`--layers` accepts 1..48). Hidden width
is 512 and intermediate width 128. Attention uses four KV heads, four query heads
per KV head, D=128, and the existing private 64-position cache. Thus QKV is
512→3072 and W_O is 2048→512. The rectangular projections exercise separate
input/output addressing. Use `--kv-heads 3` in both compared runs to exercise
slot heads that can straddle the shared 16-member descriptor capacity.

Prompts contain full chunks of 4, 8, or 12 tokens. NAS owns subsequent decode
passes and replacement admission within one persistent invocation. A dominant
embedding/LM-head coordinate creates an independently predictable token sequence;
all attention and expert projections still use seeded nonzero weights. The host
checks exact token feedback/EOS and compares saved hidden vectors with a PyTorch
causal transformer reference after execution (`rtol=5e-3`, `atol=1e-3`). The
reference keeps BF16 activation boundaries and FP32 branch weighting. A second
trial exercises invocation reset and storage reuse. The model is synthetic, not
a language-model checkpoint, and these diagnostic timings are not a performance
claim.

The trace writes raw CSV plus `trace_trial0/trace.perfetto.json`. Each descriptor
appears once on a worker lane. The exporter checks one enqueue, one CTA start
and finish, one completion-publication marker, and one retirement for its
sequence. Events 76 and 92 immediately precede the respective queue releases.
The `predicted_tokens` family reports `selected_members`, `reductions`, and
`skipped_members`. The demo checks these counts against the prompt lengths
and reference continuations. Each prompt chunk has one reduction, including
intermediate chunks whose prediction the runtime discards.

An attention member owns one slot’s active chunk and one KV head. Its worker
walks the descriptor in order and all CTA threads run the native whole-chunk
attention call for each member. Member events 87 and 82 bracket each head
call. For the other operations, these events bracket the containing kernel
call shared by the selected rows. When the worker publishes its one completion,
the controller credits every member and releases W_O once its slot’s final
head has finished. The imported-prefix path uses ordinary per-head attention.

The report counts both selected members and token/KV-head pairs. For example,
four heads from a four-token chunk and four heads from a decoding slot give
eight members, twenty token/head pairs, and one worker item if selected together.
Event 80 stores the active row count at admission in the high 32 bits of
`extra`. This harness uses full multirow prefill chunks and single-row decode
passes, so those counts also identify descriptors mixing the two phases.

## Online root admission and reuse

The existing protocol test can opt into concrete embedding and norm bins:

```bash
timeout 240 /u/elu1/venvs/reoalece/bin/python -B -u \
  research/nas/tests/test_online_serving_gpu.py --all-ops-mode all \
  --output /work/hdd/bgpd/elu1/RESULTS/online
```

This reuses the established empty-idle/shutdown, reset, live arrivals, prompt-tail,
EOS, held-output acknowledgment, replacement, idle wake, ring wraparound, finite
request budget, and busy shutdown tests. It uses the smaller protocol graph;
the full two-layer attention/MoE numerics are checked separately above.

## Family settings

The harness builds `MIRAGE_BATCH_FAMILIES` from actual native family IDs before
runtime initialization. Entries are `family_id:kind:layer:enabled`, for example
`0:embedding:-1:1,1:norm:0:1`. `-1` denotes a family outside the decoder layers,
including the embedding, final norm, LM head, and argmax. All supported
families are listed even when disabled, keeping operation IDs stable across
modes. Final RMSNorm and argmax follow the row threshold and timeout. The LM
head follows the dense projection threshold and timeout. In `baseline`,
`norm`, `topk`, and `norm_topk`, ordinary argmax selects the same last active
row in one task per slot. Older graphs containing a last-row gather retain
their ordinary readout.

Original projection IDs stay `4*layer + {W13=0,W2=1,QKV=2,W_O=3}`. Additional
families are appended in native family order; two norms/adds in a layer get
different IDs. The checked capacity is 1024 under `NAS_BATCH_ALL_OPS=1`.
`MIRAGE_ROW_BATCH_ROWS=1` and `MIRAGE_ROW_TIMEOUT_US=0` make new row operations
immediately eligible while taking up to 16 already-ready members. MoE/dense
projection settings remain separate (2 rows and 100 µs in this small harness).

Host initialization prints every family as binned or ordinary and validates its
native task type, tensor views, shared allocations, and per-slot DataId count.
Only projections allocate TMA weight descriptors. The graph and queue-capacity
proof are saved alongside the result. The conservative queue bound charges up
to one worker item per KV head per consumed token, covering a single-token
pass even when every head falls in a separate descriptor.

CPU-only manifest and trace checks:

```bash
python3 -B research/nas/tests/test_all_ops_families.py
python3 -B research/nas/tests/test_all_ops_trace.py
```

The standalone indexed-row and selected-attention GPU tests are
`research/nas/tests/test_row_batches.py` and `test_attention_members.py`; these
exercise nonconsecutive addressing and poisoned inactive storage independently
of the end-to-end harness. Consult their `--help` for build/run arguments.

## Full online runner opt-in

The existing online runner exposes the same family modes. Its default retains
the original graph. To enable every supported transformer family and both dense
projections, use the two independent options together:

```bash
python3 -B research/nas/experiments/online_serving/serve.py \
  --all-ops-mode all --dense-batching both \
  --row-batch-rows 1 --row-timeout-us 0 \
  --max-requests 64 --output /work/hdd/bgpd/elu1/RESULTS/all_ops_online
```

This entry point requires the existing local checkpoint and packed weights.
The small tests above establish the kernel/runtime contracts; see the experiment
verification report for whether a complete 48-layer checkpoint run was actually
executed. Do not interpret this command as a full-model performance result.

## Long-stack reference diagnostics

`--layers 48 --mode all` keeps the small synthetic dimensions while exercising 628 binned
operation IDs (including IDs above 255). It does not load Qwen checkpoint weights.
The default reference mode is strict. GPU outputs, the expected hidden vectors,
and the raw device trace are saved before numerical validation, including when
that validation fails.

For a controlled baseline-versus-binned investigation only,
`--reference-mode report` finishes the trace/native comparison even if the
independent PyTorch tolerance fails. Such a result explicitly has
`reference_passed=false` and `passed=false`; report mode is not a correctness
pass and does not change the tolerance. Exact generated-token, trace/join, and
matched native-baseline failures still stop the test. `native_comparison` records
both exact hidden equality and maximum absolute difference, separately from the
PyTorch comparison. This separates accumulated native/reference arithmetic
behavior from a change introduced by enabling new bins.
