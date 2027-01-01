# Patch 3C implementation decisions and gotchas

This companion to the [reviewer guide](REVIEWER_GUIDE.md) covers the all-ops
FIFO path with `NAS_FIFO_HOT_RECORDS=1`. The examples use the
[Qwen3 graph](experiments/qwen_decoder_layer/demo.py#L22) with joined
attention, chunk capacity `P = 4`, top-k `R = 8` and four KV heads.

**The most important distinction during cleanup is who owns each piece of state.**
A slot owns the request and its writable buffers. A logical operation owns a
join in that slot. A bin holds ready members. A descriptor owns one dispatch,
which can include parts of several slots. The scheduler mutates all four.
Workers consume published descriptors, write results and report completion.

[Identities](#identities-and-bindings) · [Member counts](#what-fills-a-bin) ·
[Attention](#mixed-slot-attention) · [Joins](#three-different-ways-to-be-done) ·
[FIFO](#fifo-selection) · [Entry points](#which-graph-am-i-running) ·
[Queues](#queue-and-clock-boundaries) · [Traces](#reading-a-trace) ·
[Slot reuse](#slot-reuse-and-output) · [Cleanup](#cleanup-checklist)

## Identities and bindings

| Field | Meaning | What can go wrong |
|---|---|---|
| `resident_task_id` | One registered operator family across slots | Two RMSNorms in one layer have the same kind and separate families, weights and bins. |
| Static `TaskId` | Index into `config.all_tasks` for a native `TaskDesc` | Native IDs can interleave across families. Use `data_to_task_id[data]` when a native body needs its slot view. |
| `DataId` | One logical instance of a family in the graph, reused across epochs | In this graph one slot's W13 has one DataId shared by all tokens and ranks. The compiler does not create a DataId per expert. |
| `op_id` | Index into the host-built operator records | `data_to_op_id[data]` maps a logical node to its concrete binding. Kind alone cannot select weights. A missing or disabled binding takes the ordinary path where allowed. |
| `slot` and `epoch` | Reusable storage index and its graph pass number | The slot epoch increases even when the slot starts a new request. Keep the epoch captured in each member. |
| `batch.sequence` | Generation of a physical dispatch | A pool index can be reused many times. A batch can include several epochs. Check the sequence before acting on the members. |

**How IDs are assigned.** The [compiler](../../src/kernel/runtime_resident.cc#L269)
builds resident families from registered operators. The
[Python manifest](experiments/all_ops_bins/families.py#L29) recognizes families by
their first output's allocation name. Renaming a tensor can therefore affect
registration. The [host](../../include/mirage/persistent_kernel/experimental_moe_host.cuh#L198) counts occurrences
of each projection type in family order. It reserves `4 * layer + {0,1,2,3}`
for W13, W2, QKV and W_O respectively. It appends the other declared families
in resident-ID order, including disabled entries. In the 48-layer fixture,
embedding is op 192, layer 0's norms are 193 and 196, and argmax is 627.
Dividing `op_id` by four to recover the layer works only in the projection range.

**How ownership is established.** The [harness](experiments/qwen_decoder_layer/demo.py#L40)
uses output views to assign slots. The [compiler](../../src/kernel/runtime_resident.cc#L394)
starts with native event edges and tries to narrow producers by tensor overlap.
Unresolved addresses cannot prove overlap. With no matches it keeps the event's
producer set. A coarse event can therefore create a cross-slot dependency that
[slot validation rejects](../../src/kernel/runtime_resident.cc#L739). Inspect
`native_graph.json`, `mapping.json`, `graph_validation.json` and `families.json`
when investigating a missing or unexpected edge.

**Why the operator record contains pointers.** The [initializer](../../include/mirage/persistent_kernel/experimental_moe_host.cuh#L289)
works back from each slot's tensor view to a common allocation base and checks
it against the other slots. This lets one descriptor use a row map across
slots. A new layout with separately allocated tensors per slot would break
that assumption. Shared weights stay read-only. Only projections receive
[TMA weight maps](../../include/mirage/persistent_kernel/experimental_moe_host.cuh#L477).

## What fills a bin

Let `n = request_slot_active_rows(config, slot)`. A full chunk has four active
tokens and a decode pass has one. The scheduler computes
`experimental_moe_member_rows(kind, n) * op.num_branches` at
[readiness](../../include/mirage/persistent_kernel/experimental_moe_runtime.cuh#L243). The [worker switch](../../include/mirage/persistent_kernel/experimental_moe_runtime.cuh#L708)
determines how much work each member actually causes.

| Operation | Members per slot | What the worker does |
|---|---:|---|
| Embedding, RMSNorm (including final), residual add | `n` each | Index the selected token rows. The RMSNorm CTA reduces one row at a time. |
| QKV, W_O, router linear, LM head | `n` each | Use the indexed dense projection adapter with expert zero. |
| Attention | `Hkv` | Each member runs one KV head and its associated query heads over the whole active chunk. |
| Top-k | `n` | Select `R` experts per token. The [indexed adapter](../../include/mirage/persistent_kernel/fixed_row_adapter.cuh#L34) uses 16-thread groups and writes normalized FP32 weights by rank and a rank table by expert. |
| W13 and W2 | `n × R` each | Each member executes one token's branch for the selected expert. |
| SiLU × up and weighted sum | `n` each | SiLU processes all `R` branches for a token. The sum combines all `R` weighted outputs. |
| Argmax | `n` | Only the last active token of each slot reads logits and produces a prediction. All members retire. |

**A concrete count.** One layer has 13 logical operations per slot. Its FIFO
receives `10n + 2nR + Hkv` members, or 108 in prefill and 30 in decode.
The embedding and three readout operations add `4n` once per pass. Across 48
layers that gives **628 logical completions per slot per pass** and **5,200
prefill or 1,444 decode members**. The number of physical dispatches depends
on grouping. Summing `batch.count` across the complete pass counts members.
Counting worker queue entries counts dispatches.

**Storage stride stays fixed.** For token `t` and branch `b`, the
[descriptor builder](../../include/mirage/persistent_kernel/experimental_moe_runtime.cuh#L491) uses these indices.

| Index | Formula | Consumer |
|---|---|---|
| Token row | `u = slot * P + t` | Ordinary token activations and the W13 input |
| Expert branch row | `u * R + b` | W13 output and W2 input/output |
| FIFO link | `u * M + b`, where `M = max(R, Hkv)` | Membership links shared by all operation kinds |
| Prediction row | `slot` | One next-token ID per slot |

For slot 2, prefill uses token rows 8–11 and decode uses row 8. The last
argmax member reads logits row 11 or 8 respectively and writes `predicted_tokens[2]`.
Final RMSNorm and the LM head compute all active rows. This choice simplifies
their scheduling and costs extra prefill work and logits storage. Argmax can
receive an entire descriptor with no reductions to run. It must still complete.
See [readout allocation](experiments/qwen_decoder_layer/demo.py#L285) and
[generated argmax](../../src/kernel/task_register.cc#L1026).

**Three routing representations coexist.** [Top-k](../../include/mirage/persistent_kernel/tasks/blackwell/topk_softmax_sm100.cuh#L196)
clears the router logits after loading them. Preserve a copy before top-k if a
probe needs the original logits. The scheduler [scans](../../include/mirage/persistent_kernel/experimental_moe_runtime.cuh#L265)
`op.routing[token_row, expert]` for ranks 1 through `R` at both W13 and W2.
Zero means absent. Rank 1 maps to branch 0. The pending record stores the
inverse mapping from branch to expert. For the projection kernel,
`batch.routing[expert, local_row]` is binary. Only the selected expert's row
is refreshed. `mask[0]` contains its ID and `mask[num_experts]` is 1. Reading
the rest of a reused descriptor as a fresh routing table can expose stale data.

**Useful rows and physical work differ.** The [projection adapter](../../include/mirage/persistent_kernel/fixed_moe_adapter.cuh#L14)
passes row maps into the kernel. Activations stay in slot storage. The
[16-row tile](../../include/mirage/persistent_kernel/tasks/hopper/moe_linear_swapAB_hopper.cuh#L433) still executes
for a short batch. Unused rows are guarded. A one-member dispatch can incur
much of the arithmetic cost of a full tile.

## Mixed-slot attention

Suppose slot A is prefilling four tokens and slot B is decoding one. Both reach
the same layer's attention bin before selection. Each appends four KV heads.

```text
Descriptor members     A0 A1 A2 A3 | B0 B1 B2 B3
Active tokens per call  4  4  4  4 |  1  1  1  1
```

That is **one queue item, eight sequential head calls, one completion**.
`member.token == 0` identifies the chunk base. Each call sees that slot's
actual active token count. The shared bin allows A and B to use different
positions and lengths.

1. The [worker](../../include/mirage/persistent_kernel/experimental_moe_runtime.cuh#L785) resolves
   `config.data_to_task_id[member.data_id]` **inside the loop** and copies
   that slot's `TaskDesc`. Reusing A's descriptor for B would read and write
   A's buffers. This lookup remains necessary in a fully binned graph.
2. Thread 0 sets `kv_idx = 0x8000 | member.branch` in the copy. The
   [high bit](../../src/kernel/task_register.cc#L1822) selects single-head
   execution inside the joined attention task. The CTA
   synchronizes before the call and before reusing the descriptor and scratch.
3. The [generated call](../../src/kernel/task_register.cc#L1774) uses the
   slot's position, active rows and private K/V views. Page index zero is
   relative to those views. Attention writes current K/V and reads the causal
   prefix. The [graph](experiments/qwen_decoder_layer/demo.py#L96) declares K/V
   as both inputs and outputs so ownership checks see the writes. Once the
   controller has retired all heads for a slot, it can release that slot's W_O.

The **16-member cap** matters. Four consecutive heads per slot divide 16
evenly. With three heads per slot, six slots contribute 18 members. The first
dispatch can take five complete slots and head 0 of the sixth. Its other two
heads stay pending. Only that sixth slot must wait for the second descriptor
in this example. The [FIFO test](tests/test_all_ops_fifo.cc#L172) covers both
geometries. A threshold of two counts heads, so one slot can satisfy it alone.

## Three different ways to be done

| State | Changes when | What zero means |
|---|---|---|
| `pending[slot].pending_mask` | [Commit](../../include/mirage/persistent_kernel/experimental_moe_runtime.cuh#L541) removes selected FIFO members | Every member has been assigned to a descriptor. Some may still be waiting for publication. |
| `remaining_branches[slot]` | The controller [retires each member](../../include/mirage/persistent_kernel/experimental_moe_runtime.cuh#L1124) after acquiring completion | All members have finished. Release this logical DataId's outgoing edges once. |
| `data_pending_predecessor_counts[successor]` | [Logical completion](../../include/mirage/persistent_kernel/experimental_moe_runtime.cuh#L362) consumes an incoming graph edge | The successor is ready. The decrement that observes old value 1 triggers admission. |

For a top-2 W13, both descriptors may have left the FIFO with
`pending_mask = 0` and `remaining_branches = 2`. The first completion frees
its descriptor and leaves one outstanding member. The second releases SiLU.
No descriptor needs to wait for its siblings.

**One unfinished binned DataId per slot** makes this possible. The scheduler
clears `active_data[slot]` before releasing successors because readiness can
immediately reuse the same pending record. `active_data` checks ownership.
The counter enforces the join. Two independently ready binned branches in one
slot would compete for that record even if the compiler accepted their DAG.

## FIFO selection

- **Bin identity.** `key = op_id * 128 + expert`. Every non-expert operation
  still initializes expert zero. Otherwise a stale or sentinel expert could
  select the wrong FIFO. A batch can mix slots, epochs and prefill/decode
  phases within a key. It always uses one concrete operation and expert.
- **Two indices.** [Append](../../include/mirage/persistent_kernel/experimental_moe_fifo.h#L16) uses
  `active_position[key]` to find the bin record in the compact active list.
  It stores index + 1, with zero meaning absent. `head[key]` and `tail[key]`
  address the first and last members in the linked list. `next[member]`
  links members even when their storage locations are far apart.
- **Which bin wins.** [Selection](../../include/mirage/persistent_kernel/experimental_moe_fifo.h#L92) requires
  `count >= B` or `now - oldest >= T`. It chooses the oldest eligible head,
  breaking ties by smaller key. Several operations can have the same
  `decision_now`. Renumbering op IDs can therefore change batch order.
  The active array is unordered. Breaking at the first eligible entry would
  also change policy.
- **How many leave.** Take the oldest `min(count, 16)` members. With
  `B = 8` and 19 pending, 16 leave. The remaining three keep their original
  ages and may have to wait. A [partial commit](../../include/mirage/persistent_kernel/experimental_moe_fifo.h#L181)
  moves the head and refreshes the oldest timestamp. The tail stays put.
  Emptying a bin moves the last active record into its place and repairs
  that record's reverse index. Entries beyond `active_count` can be stale.
- **When to wake.** A scan with no winner provides the earliest deadline.
  A full pool [disarms the deadline](../../include/mirage/persistent_kernel/experimental_moe_runtime.cuh#L417)
  until a descriptor is freed. `experimental_moe_prepare_batch()` returns
  `-1` in both cases. An expired bin remains eligible even when dispatch is
  blocked. A timeout guarantees
  eligibility, with no bound on worker start time.

### Which threshold applies

The [host defaults](../../include/mirage/persistent_kernel/experimental_moe_host.cuh#L185) below can be overridden by
the harness. Check `BATCH_OPERATOR` and `BATCH_FAMILY` at startup. The
[all-ops demo](experiments/all_ops_bins/demo.py#L205) has its own settings.

| Environment prefix | Operations | Default threshold and timeout |
|---|---|---|
| `MIRAGE_MOE_` | W13, W2 | 4 members, 100 µs |
| `MIRAGE_DENSE_` | QKV, W_O, LM head | Inherit MoE settings |
| `MIRAGE_ROW_` | Other declared families, including attention and the router GEMM | 1 member, 0 µs |

Each prefix takes `BATCH_ROWS` and `TIMEOUT_US`. This initializer accepts
1–16 members and 0–1,000,000 integer µs, converted to ns. Zero timeout
makes a nonempty bin immediately eligible. If both triggers apply, the trace
credits the threshold. The base initializer has no infinity setting or idle
release. Check the experiment-specific code before reproducing older sweeps.

`NAS_BATCH_ALL_OPS` compiles support. The family manifest enables individual
families. `MIRAGE_DENSE_BATCHING` separately enables QKV and W_O and defaults
to `none`. The offline virtual path [requires every DataId to be binned](../../include/mirage/persistent_kernel/experimental_moe_host.cuh#L305).

### Which graph am I running?

| Entry point | Important difference |
|---|---|
| [All-ops demo](experiments/all_ops_bins/demo.py#L22) | Synthetic dimensions and routing even with 48 layers. In `baseline` mode the four original projections still have bins. Virtual time requires `all`. |
| [Native prefill checkpoint runner](experiments/native_prefill/run.py#L115) | Calls `build_graph` with its original per-head attention defaults. This graph has 628 families but `628 + 48 × 3 = 772` DataIds per slot. |
| [Online checkpoint runner](experiments/online_serving/runner.py#L167) | Omitting `all_ops_mode` keeps separate heads. Specifying `baseline` selects the joined graph with the additional families disabled. Check `dense_batching` separately. |

## Queue and clock boundaries

The binned path has [one controller and 1–16 workers](../../include/mirage/persistent_kernel/experimental_moe_host.cuh#L151).
There are three types of GPU queue. Worker queues carry runnable work. Workers
report completed items through a shared completion ring. The scheduler's
control queue carries bootstrap, slot completion, slot dispatch and shutdown.

| Path | Worker word, high 32 / low 32 | Completion word, high 32 / low 32 |
|---|---|---|
| Ordinary | slot epoch / static TaskId | slot epoch / DataId |
| Binned | batch sequence / `0x80000000 \| descriptor_index` | Same tagged word |

The [tag](../../include/mirage/persistent_kernel/experimental_moe_runtime.cuh#L55) determines how to decode the
[payload](../../include/mirage/persistent_kernel/resident_persistent_kernel.cuh#L170). Most binned operations
use operator pointers and indexed row maps directly. Attention and argmax
resolve native tasks from individual members. Treating the queue word as a
native task index would skip this distinction. For one ordinary task, the
task index changes to a DataId on completion. For one binned item, the
controller recovers every DataId and epoch from the descriptor.

**One decision has three phases.**

1. [Drain completions and process controls](../../include/mirage/persistent_kernel/experimental_moe_runtime.cuh#L1060).
   Every newly ready member gets the same `decision_now` for this decision.
   This is when the controller makes the member available to selection.
2. [Reserve and prepare](../../include/mirage/persistent_kernel/experimental_moe_runtime.cuh#L1289) all eligible
   batches that fit. Snapshot member identities and row maps, commit each
   FIFO prefix and remember the worker assignment. No activation vectors or
   weights travel through the queues.
3. [Publish](../../include/mirage/persistent_kernel/experimental_moe_runtime.cuh#L597) the tagged words in selection
   order. Release/acquire ordering lets the worker see a complete descriptor.
   Round robin can assign several batches to the same worker. `in_flight`
   includes prepared, queued, running, waiting and completed-but-unretired
   descriptors. It cannot tell you how many workers are busy.

### What changes with virtual time

Wall mode samples the published completion prefix at entry. Offline virtual
mode [freezes the clock](../../include/mirage/persistent_kernel/experimental_moe_virtual_time.cuh#L35) for the
decision. Workers keep executing on the GPU. After dequeue, the worker
[measures service](../../include/mirage/persistent_kernel/experimental_moe_runtime.cuh#L661) through the final
CTA barrier and records `target = start.virt + (end.wall - start.wall)`.
It waits for virtual time to reach that target before publishing. Neither
queue wait nor the subsequent wait for the clock enters that service duration.

**A completion due exactly at a deadline participates in selection.** At a
[cutoff of 100 µs](tests/test_virtual_time.cc#L86), B may already have a target of 100 µs while its ring write
is still in progress. Before selecting A's expiring bin, the controller
[closes the boundary once](../../include/mirage/persistent_kernel/experimental_moe_runtime.cuh#L904), reading
each live finish stamp under its lock after the raw timer passes the sample.
It waits for all due [ring publications](../../include/mirage/persistent_kernel/resident_completion_ring.cuh#L13),
then retires them in `(target, sequence)` order. The stamp establishes timing.
Acquiring the published ring entry establishes visibility of the worker's
writes. Replacing either step with a single tail snapshot can split this tie.

Resetting a [finish stamp](../../include/mirage/persistent_kernel/experimental_moe_virtual_time.cuh#L97) sets the
new generation's target to unknown. Its issue time and worker fields are for
diagnostics. The target remains necessary with tracing disabled. The
[traced and untraced paths](../../include/mirage/persistent_kernel/experimental_moe_runtime.cuh#L835) publish into
the same completion ring.

Real service times and polling vary across runs. The clock excludes decision
time but cannot reproduce identical memory contention or guarantee identical
batches.

### Reading a trace

| Question | Evidence |
|---|---|
| How full was the bin when selected? | Event 77 records the group size. Event 71 records the selected count and reason. These can differ above capacity. |
| Was the worker running? | 76 marks enqueue near publication. 73–74 bracket worker execution. 75 marks controller retirement. Sum one interval per descriptor when computing worker time. |
| Did every member execute a separate kernel? | Member windows can repeat the same batch interval. Attention traces each head call. Event 93 marks a real argmax reduction. Events 83 and 84 track countdown and logical release. |
| Which clock am I reading? | Trace timestamps are wall time. Use the virtual fields in events 94–97 for decisions and service. With virtual tracing, 92 records a sampled publication time and can be appended after retirement in buffer order. |

See the [trace parser](experiments/all_ops_bins/trace.py#L7) and
[virtual-time analysis](experiments/all_ops_bins/virtual_time.py#L9).
The older [occupancy recorder](../../include/mirage/persistent_kernel/experimental_moe_occupancy.cuh#L28)
counts pending and outstanding work by stage. Its calls compile away when
disabled. The [all-ops build rejects this recorder](../../include/mirage/persistent_kernel/experimental_moe_types.h#L46).
It measures queue populations, a different quantity from SM occupancy.

## Slot reuse and output

- **Bootstrap and restart.** The [control handler](../../include/mirage/persistent_kernel/resident_slot_restart.cuh#L602)
  treats the synthetic END event as bootstrap. Zero signals shutdown. A
  terminal completion advances just its slot. A subsequent slot-dispatch
  event [walks the slot's DataIds](../../include/mirage/persistent_kernel/resident_slot_restart.cuh#L544)
  and admits roots. A binned root takes the readiness path exactly once.
  The preliminary `data % num_workers` calculation does not choose the
  eventual batch worker.
- **Feedback.** [Preparation](../../include/mirage/persistent_kernel/resident_slot_restart.cuh#L141) writes the
  same slot ID buffer the embedding task reads. Intermediate prompt chunks
  compute predictions but discard them. The last prompt chunk produces
  generated token 1. A prediction enters K/V only when used as the next
  input. An EOS prediction can be saved without entering the cache.
- **Different indices.** `request_ids[slot]` encodes `request * 64 + position`
  for a pass. Generated output uses `request * 64 + generated_count`.
  `decode_slot_request_ids` tracks the internal request, `request_rids` the
  online client ID. The [compiler](../../src/kernel/runtime.cc#L337) also
  puts the slot into `task_metadata.request_id` for certain NAS tasks.
  Their [generated helpers](../../include/mirage/persistent_kernel/resident_slot_restart.cuh#L97) receive a
  `TaskDesc` and read the slot from it. The scheduler can look up the same
  slot through `data_slot_ids[data]` because it already has the DataId.
- **Two output buffers.** The predicted token ID drives autoregression.
  `save_output` separately preserves the hidden vector from the last active
  row. Removing that copy changes what consumers of saved hidden states see.
- **Two length limits.** With EOS disabled and prompt length `L`, offline
  [native prefill](experiments/native_prefill/hf_reference.py#L82) can save
  `65 - L` predictions, including the prediction
  made after consuming input position 63. [Online serving](../../include/mirage/persistent_kernel/resident_online.cuh#L129)
  stores prompt and predictions in one 64-ID row, so it can save `64 - L`.
  For `L = 32` these limits are 33 and 32. Offline expects full prompt
  chunks. Online processes a short tail one token per pass.
- **Inactive versus reusable.** [Online polling](../../include/mirage/persistent_kernel/resident_slot_restart.cuh#L490)
  may still owe the host a completion or be waiting for acknowledgment
  (`pinned_step[slot] == -1`). A new prompt must not overwrite an unread
  result. The [10 µs retry](../../include/mirage/persistent_kernel/resident_online.cuh#L35) applies to blocked
  output progress. A reusable slot can check for arrivals immediately.
  On wakeup, `fresh_request` prevents a slot with a nonzero epoch from
  consuming the previous request's final prediction twice.

## Cleanup checklist

These are review checks for proposed changes. The code still uses the current
structures and paths described above.

| Proposed change | Preserve or test |
|---|---|
| Simplify `PreparedDispatch` | Keep the assignment and publication order across the phase boundary. Check a pool larger than the worker count. |
| Move the join into the pending record | Keep it alive after the last pending bit clears. Test out-of-order descriptors and immediate successor admission. |
| Drop a TaskId or duplicated slot field | Trace ordinary roots, attention, argmax, generated [active-row lookup](../../include/mirage/persistent_kernel/resident_slot_restart.cuh#L97) and host validation. Test two slots at different positions in one descriptor. |
| Reuse resident family IDs as op IDs | Update the manifest and bindings together. Replay bins of equal age to detect tie changes. |
| Collapse the preparation paths | Audit [imported-prefix and default ContextIO callers](../../include/mirage/persistent_kernel/resident_slot_restart.cuh#L337). Preserve feedback, offline replacement and online output acknowledgment. |
| Strip validation or instrumentation | [FIFO append](../../include/mirage/persistent_kernel/experimental_moe_runtime.cuh#L324), [commit](../../include/mirage/persistent_kernel/experimental_moe_runtime.cuh#L554) and [restart handling](../../include/mirage/persistent_kernel/experimental_moe_runtime.cuh#L1265) execute inside invariant checks. Keep the calls. [Clock resume](../../include/mirage/persistent_kernel/experimental_moe_runtime.cuh#L965) must run even if its returned sample is unused. |
| Increase chunk size, branches, layers or slots | Check the [32-bit member mask](../../include/mirage/persistent_kernel/experimental_moe_types.h#L242), `P * M <= 32`, [operator and slot limits](../../include/mirage/persistent_kernel/experimental_moe_types.h#L141), and [finite queue bounds](../../include/mirage/persistent_kernel/resident_slot_restart.cuh#L1449). Qwen's `4 × 8` already uses all mask bits. |

### Limits to check before scaling

- The [compiled bounds](../../include/mirage/persistent_kernel/experimental_moe_types.h#L141)
  allow 16–4,096 slots in multiples of 16 and up to 48 layers. A harness
  can impose tighter limits. The default all-ops array holds 1,024 operators.
  `num_operators` counts the populated prefix, including disabled records.
- [FIFO storage](../../include/mirage/persistent_kernel/experimental_moe_types.h#L326) reserves head, tail and
  reverse-index entries for every operator-capacity × 128 key, including
  non-expert families. Links and active records scale with `S × P × M`
  because each slot owns only one unfinished binned operation. The bin count
  is 16-bit. A token can select a given expert only once.
- [Projection dimensions](../../include/mirage/persistent_kernel/experimental_moe_types.h#L202) for QKV, W_O and
  the LM head must be positive multiples of 64. A new vocabulary size can
  violate this constraint even if all transformer layers fit.
- Descriptor capacity, worker count, slot count and the 16-member cap are
  independent. The [host queue proof](../../include/mirage/persistent_kernel/resident_slot_restart.cuh#L1456)
  bounds a whole invocation even if one worker gets all the work. Ring
  wraparound alone provides no protection against overwriting unread items.

For regression cases, start with the [family manifest](tests/test_all_ops_families.py),
[FIFO membership](tests/test_all_ops_fifo.cc) and [trace](tests/test_all_ops_trace.py)
tests. They exercise bookkeeping on the CPU. Mixed-slot K/V isolation and
wall/virtual publication ordering still need GPU coverage when those paths change.
