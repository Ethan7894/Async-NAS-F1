# Reviewer guide: from resident NAS to asynchronous binned MPK

Audience: human reviewers familiar with the original NAS runtime.

This guide is for someone who knows the original NAS runtime and is returning
to the project. The central change is **independent request-slot progression
with ready work grouped into batches at runtime**. The compiler supplies the
dependencies. The scheduler can batch work across slots while preserving
each slot's dependencies.

For code review and cleanup, see [Patch 3C implementation decisions and gotchas](IMPLEMENTATION_DECISIONS.md).
It covers [mixed-slot attention](IMPLEMENTATION_DECISIONS.md#mixed-slot-attention),
[member counts](IMPLEMENTATION_DECISIONS.md#what-fills-a-bin) and
[which state must survive dispatch](IMPLEMENTATION_DECISIONS.md#three-different-ways-to-be-done).

For commands, see [How to run](HOW_TO_RUN.md). For import history and preserved
baselines, see [Provenance](PROVENANCE.md).


| Source | What to expect |
|---|---|
| Earlier `nas-async` path | Full 48-layer Qwen3-30B-A3B, top-8, successive prefill chunks, autoregressive decode, EOS/cap stopping, offline replacement, FIFO bins for W13/W2 |
| Patch 3C, all-ops FIFO | Bins from embedding through argmax, including attention. The optional virtual clock runs offline. |


## What changed relative to the shared-iteration resident path

The old behavior remains available in this source. The new path is opt-in.

| Concern | Shared-iteration resident path | Asynchronous binned path |
|---|---|---|
| Progress clock | Graph-wide iteration | `slot_iteration[slot]`; one active pass per slot |
| Completion boundary | All graph terminals allow shared END handling | A slot's terminals allow that slot to prepare its next pass |
| Preparation | Shared `prepare_next_batch()` | Slot-local `prepare_slot()` and `advance_slot()` |
| Ordinary ready work | Resident scheduling machinery | Same logical task, queued to a worker |
| Ready W13/W2 work | Statically assigned | Dynamic physical batches |

This is still a persistent GPU runtime. Python builds and initializes the graph
and launches it; Python does not relaunch a graph for every token. Independent
progress means **different slots can be in different layers, chunk/decode phases,
and epochs**. It does not guarantee concurrent execution: worker queues, batching
eligibility, and GPU resources can still delay ready work.

## Suggested reading order

Start with the runtime lifecycle, then follow the compiler and model bindings.
Function names are included because line numbers change during experiments.

| File | Read these parts | Question it answers |
|---|---|---|
| [experimental_moe_runtime.cuh](../../include/mirage/persistent_kernel/experimental_moe_runtime.cuh) | `execute_scheduler_experimental_moe`, `experimental_moe_ready`, `experimental_moe_prepare_batch`, `experimental_moe_publish_batch`, `experimental_moe_complete_logical` | How does ready work become execution and then successor readiness? |
| [experimental_moe_types.h](../../include/mirage/persistent_kernel/experimental_moe_types.h) | `ExperimentalMoePendingSlot`, `ExperimentalMoeMember`, `ExperimentalMoeBatch`, `ExperimentalMoeState` | Who owns each piece of state? |
| [experimental_moe_fifo.h](../../include/mirage/persistent_kernel/experimental_moe_fifo.h) | `experimental_moe_fifo_append`, `experimental_moe_select_fifo`, `experimental_moe_fifo_commit` | How are members grouped, chosen, and removed? |
| [resident_slot_restart.cuh](../../include/mirage/persistent_kernel/resident_slot_restart.cuh) | `prepare_prefill_request`, `advance_slot`, `dispatch_slot`, `handle_slot_restart_event` | How does one slot advance without resetting others? |
| [resident_persistent_kernel.cuh](../../include/mirage/persistent_kernel/resident_persistent_kernel.cuh) | `report_terminal_data_completion`, slot-state helpers, worker/scheduler dispatch | Where does this path attach to resident NAS? |
| [experimental_moe_host.cuh](../../include/mirage/persistent_kernel/experimental_moe_host.cuh) | `init_experimental_moe` | How are graph families bound to tensors, operators, and device state? |
| [runtime_resident.cc](../../src/kernel/runtime_resident.cc) | `Graph::generate_resident_task_graph`, `build_data_aware_task_graph` | How are native tasks/events converted to resident families and DataId edges? |
| [task_register.cc](../../src/kernel/task_register.cc), [persistent_kernel.py](../../python/mirage/mpk/persistent_kernel.py) | Row/chunk operators, slot attention, task-graph generation and `compile` | How are operator views and CUDA calls generated? |
| [demo.py](experiments/qwen_decoder_layer/demo.py) | `build_layer`, `build_graph`, `assign_slots`, `validate_graph` | What exact model graph does the harness register? |

## Identities that must stay distinct

| Identity | Meaning |
|---|---|
| Regular `TaskId` | Static native task index, including control tasks; an ordinary queue item also carries its epoch |
| `ResidentTaskId` | Operator/subtask family with a common task signature; not a dedicated worker or SM |
| `DataId` | One logical data instance of a family, with predecessor/successor edges; reused across slot epochs |
| Slot | Reusable storage and execution state for one request at a time |
| Request ID | Logical input request; can change when a completed slot is reused |
| Slot epoch | Completed/active graph-pass generation; increases across replacement requests too |
| `slot_token_position` | Position of this pass's first input token in the current sequence/KV cache; advances by the active row count and resets on replacement (example below) |
| `op_id` | Concrete batched operation identity, including its layer and kind; not just W13 versus W2 |
| Token / branch | Token within a chunk and its zero-based expert rank for W13/W2. Attention uses token zero and the KV head index. Ordinary rows use branch zero. |
| Descriptor index / `batch.sequence` | Reusable physical-batch storage / generation of a publication; neither is a slot epoch |


### Clarification: token position versus epoch

Suppose slot 0 processes request A, whose prompt has eight tokens, using
prefill chunks of four tokens. Positions are zero-based; the table shows each
pass's starting position.

| Request in slot 0 | Epoch | `slot_token_position` | Input consumed and prediction |
|---|---:|---:|---|
| A | 1 | 0 | Prompt tokens 0–3; this intermediate chunk's prediction is ignored |
| A | 2 | 4 | Prompt tokens 4–7; predicts the first generated token |
| A | 3 | 8 | First generated token; predicts the second |
| A | 4 | 9 | Second generated token; suppose it predicts EOS |
| B replaces A | 5 | **0** | New request's prompt tokens 0–3 |

**Epoch** counts graph passes executed by the slot and keeps increasing across
replacement requests. **`slot_token_position`** identifies where this pass's
input belongs in the current sequence/KV cache: it advances by four during
prefill, by one during decode, and resets to zero for a new request. The EOS
prediction is saved but is not fed back through attention before admitting B.

## One controller iteration

`execute_scheduler_experimental_moe()` uses lane 0 of one scheduler CTA.
The FIFO scheduler waits for a published completion or control, the earliest
bin deadline with a free descriptor, or actionable online work. During this
wait it reads the queue tails and backs off without scanning the bins. The
last unsuccessful FIFO scan supplies the deadline. A full descriptor pool
disarms it until a completion frees space.

1. In wall-clock mode, sample the published completion tail and GPU wall
   time. Drain that prefix. In offline virtual mode, freeze the clock and
   acquire all completions due at or before the cutoff, including any still
   being published. Handle logical joins and descriptor retirement, then
   drain the control queue through any restarts and root admissions.
   In online mode, poll the host once and handle controls from that poll.
2. Use the sampled time to choose the oldest eligible bin, reserve its descriptor
   and assign a round-robin worker. Repeat while an eligible bin and a descriptor
   are available. Each reservation appends a descriptor index and worker to
   `state.prepared_dispatches`.
3. Publish those tagged items to worker queues in selection order. A worker can
   receive several items in one decision. Resume the clock in virtual mode.

Online admission checks the host request flag while a slot is reusable.
If the host holds output rows or its completion ring is full, the idle probe
checks for release every 10 µs. Phase 1 still verifies ownership before reuse.
The flat and histogram comparison selectors retain their per-turn polling.

The binned host initializer requires one local scheduler, 1–16 workers, and one GPU. 
**More than 16 workers or more than one scheduler are currently rejected by
host initialization.** Supporting those configurations requires changes and
validation, not just a larger launch parameter.

## Readiness, FIFO selection, and ownership

1. `experimental_moe_ready()` queues ordinary tasks directly. For an enabled
   bin it fills `pending[slot]` and sets `remaining_branches[slot]` to
   `experimental_moe_member_rows(op.kind, active_rows) * op.num_branches`.
   Attention contributes one member per KV head for the entire chunk.
2. Each member enters the FIFO for `key = op_id * 128 + expert`. The
   concrete `op_id` distinguishes layers and repeated operations within a
   layer. One FIFO structure holds many linked lists. The field
   `state.fifo.head[key]` stores the first member of that bin.
3. Selection scans nonempty bins. A bin is eligible at `count >= B` **or** age
   `>= T`. The oldest eligible bin wins; equal timestamps use the smaller key.
   The selector takes its oldest `min(count, 16)` members. B is an eligibility
   threshold, not the physical batch capacity.
4. A reserved descriptor holds the selected members’ DataIds, epochs, row maps
   and routing. Once selection ends, each worker receives one queue word
   identifying its descriptor.
5. Handling the worker’s physical completion returns that descriptor to the
   pool. A slot may still be waiting for members in other descriptors.

## Slot restart, prefill, and autoregression

```text
slot terminal(s) finish -> COMPLETE + captured-epoch control message
  -> advance_slot()
      prepare_slot(): save accepted prediction, prepare next input/admit request
      reset this slot's predecessor/completion state
      activate slot_iteration + 1
      publish slot-dispatch control message
  -> dispatch_slot(): admit binned roots or enqueue ordinary roots
```

`make_slot_restart_plan()` runs during host initialization, not on the GPU. It
validates ownership and dependencies, builds per-slot topological DataId lists
and offsets, and checks finite queue bounds. `dispatch_slot()` and slot reset
consume those lists on the GPU. 

For native prefill, `prepare_slot()` selects `prepare_prefill_request()`; the
older HF-prefix `prepare_decode_request()` path is not used. P is the prefill
chunk capacity and the allocation stride. `slot_chunk_rows` is P during a full
prompt chunk and 1 during decode.
`slot_token_position` advances by the number of active rows. During prefill,
members of a chunk may finish in separate batches. Their slot advances to
the next logical operation once all members of the current one finish.

## Compiler integration to review

**Author's note:** Ethan understands this compiler section at a surface level;
the explanation is largely AI-generated. Review the claims against the linked
implementation carefully.

The resident entry now calls the newer shared `kn::register_mugraph()` in
[runtime.cc](../../src/kernel/runtime.cc), then converts its native tasks/events
in `build_data_aware_task_graph()`. This is a real compiler path, not a manually
authored JSON graph.

Resident family enumeration follows `graph.operators` and its task maps. Native
TaskIds can interleave between families, so explicit TaskId↔DataId mappings and
global TaskId-indexed serialization matter. Dependency conversion uses the
native events, refines producer matches using tensor overlap when possible,
and retains event producers as a fallback when no overlap matches. It does not
independently infer an arbitrary DAG from unresolved addresses.

The model harness generates the graph, assigns slot ownership from actual
tensor views, calls `set_request_slots()`, regenerates, and validates the mapping
before compilation. Inspect `native_graph.json`, `mapping.json`, and
`graph_validation.json` alongside the source; registration order alone does not
prove which row owns a DataId.

## Boundaries and useful review questions

### Offline virtual clock

In the all-ops FIFO path, `NAS_SCHED_VIRTUAL_TIME=1` starts the scheduler's
clock at zero on bootstrap. The controller freezes it while retiring every due
descriptor, handling slot controls, selecting eligible bins and publishing
their worker items. A worker charges the wall duration of its actual batch to
its virtual start time, then waits for that finish target before publishing
the completion. During a freeze, waiting workers can read the published cutoff
without contending for the clock lock. Once per decision, the controller waits
for the raw timer to pass its entry sample, then checks each live finish stamp.
It acquires every due worker’s ring publication before retiring those batches
in finish-time order. Tied finish targets retire in dispatch-sequence order.
[Runtime](../../include/mirage/persistent_kernel/experimental_moe_runtime.cuh) ·
[Clock and stamps](../../include/mirage/persistent_kernel/experimental_moe_virtual_time.cuh)

In the live graph trace, events 94 and 95 carry the virtual cutoff and armed
deadline at decision entry and resume. Events 96 and 97 carry the worker's
generation timing after the controller acquires the completion. Event 74
marks the end of worker work before repayment. Event 92 carries the sampled
wall time of completion-ring release. The worker appends it from local data
after release, so its trace row can follow retirement in buffer order. For each
batch, `virtual_time.json` preserves the selected member order, including
request, slot epoch, token and branch. `target_to_decision_ns` measures how
late the retiring cutoff observed each target. A worker may finish several
microseconds later on a subsequent invocation, or the controller may observe
a deadline later between polls. The live comparison reports the first dispatch
that changes under these measured timings. [Run instructions](HOW_TO_RUN.md#run-the-offline-virtual-time-graph-on-a-gh200)

### Slot and graph contracts

- **One unfinished batched logical operation per slot.** The compact pending
  representation relies on this. Arbitrary intra-slot parallel batched branches
  would need different ownership state.
- **Fixed small cache/chunk contract.** The checked-in full-model path uses one
  64-position page, P=4, top-8, and full prompt chunks. Online tail handling is
  in the separate experiment. This is not a general paged-cache allocator.
- **Readout in all-ops mode.** Final RMSNorm, the LM head, and argmax each
  receive one bin member per active token. For a four-token prompt chunk,
  only member 3 reduces its logits and writes the slot's prediction. For
  single-token decode, member 0 does so. All members count toward the slot's
  terminal join, including those that skip the reduction. This keeps the
  predicted ID available for autoregressive feedback when the slot advances.
  [Family settings](experiments/all_ops_bins/README.md)
- **KV ownership.** The paged attention kernel uses one private 64-position
  page per slot per layer. Page zero is relative to that slot's K/V views.
  Attention writes the current tokens' K/V into those views. Supporting
  longer sequences would require managing additional pages.


[FIFO replay tests](tests/test_fifo.cc) cover selection, partial drains, reset,
and reuse. The [full-model harness](experiments/native_prefill/run.py) adds native
graph, request lifecycle, cache, and repeated-output checks. Neither CPU selector
tests nor successful CUDA compilation alone establishes end-to-end GPU behavior.
