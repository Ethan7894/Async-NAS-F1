# Patch 3C cleanup

- [ ] Remove the `PreparedDispatch` struct. Pass the descriptor index and worker ID
  directly to `experimental_moe_publish_batch()`. Preserve round-robin worker
  assignment and publish batches in selection order after all selections finish.
- [ ] Move `remaining_branches[slot]` into `ExperimentalMoePendingSlot` as
  `remaining_members`. Decrement it only when the scheduler handles a member's
  completion. Keep the record until the count reaches zero, even if
  all members have already left the FIFO.
- [ ] Remove the original flat-scan selector (`experimental_moe_select`) and
  its `selection_seen` scratch space.
- [ ] Remove the histogram selector (`experimental_moe_select_histogram`) and
  its scratch space. Once FIFO is the only selector, retire the old build
  switches and selector-specific tests. Verify FIFO ordering, tie-breaking
  and deadline handling against the existing FIFO tests.
- [ ] Remove `pending_mask` from FIFO scheduling state once the flat-scan and
  histogram selectors are retired. Use the FIFO links for pending membership
  and the completion counter for unfinished work. Preserve the membership
  checks and the all-rows test that reads the mask. Test partial dispatch,
  slot reuse and out-of-order completions. Audit the 32-bit mask limit separately.
- [ ] Rename `prepare_prefill_request()` to `prepare_slot()`, replacing the
  existing wrapper, and delete `prepare_decode_request()`. Keep native prefill,
  autoregressive decode, and online slot reuse. Check older callers that use
  imported KV prefixes or the default ContextIO path before removing support.
- [ ] Stop emitting the NAS slot ID in `task_metadata.request_id`. Use
  `config.data_slot_ids[data_id]` as the source of truth for resident NAS.
  Pass the resolved slot to workers and helpers that lack a `DataId`, including
  attention and active-row lookup. Update host validation and preserve native
  MPK uses of `request_id` for batch and head indexing.
- [ ] Use `resident_task_id` as `op_id` for all binned families. Replace
  `family_to_op` and the separate `4 * layer + kind` numbering scheme. Use
  `config.all_data[data_id].resident_task_id` in place of `data_to_op_id`.
  Keep operator bindings and ordinary-task handling intact. Update the Python
  manifest and test equal-age bins, since the FIFO breaks ties by bin key.
- [ ] Require only `num_request_slots` and `data_slot_ids` for slot metadata in
  the compiler output. Derive each slot's members, roots, terminals and
  terminal count from the graph at host initialization. Preserve cross-slot
  ownership checks and support for multiple terminals. Make `request_slots`
  optional diagnostic output for visualization and validation. Update the
  JSON loader, Python validators and trace readers to work without it. Test
  that both output formats produce the same restart plan and terminal counts.
- [ ] Keep `experimental_moe_fifo_append()` and rename
  `experimental_moe_fifo_commit()` to `experimental_moe_fifo_remove()`.
  Update callers, tests and docs. Keep selection read-only. Remove selected
  members only after the batch descriptor has captured them.
- [ ] Replace the separate `slots`, `tokens` and `branches` arrays in
  `ExperimentalMoeSelection` with `member_ids[EXPERIMENTAL_MOE_BATCH_CAPACITY]`.
  Decode each ID once when building the descriptor. Use the IDs directly
  to validate and remove the selected FIFO members.
- [ ] Avoid computing the round-robin worker assignment twice. Compute it
  at publication and skip the earlier calculation during batch preparation
  when diagnostics are disabled. Preserve publication order and trace values.
- [ ] Consider merging `experimental_moe_selection.h` into
  `experimental_moe_fifo.h`. Check the remaining includes and test builds
  before removing the standalone header.

- [ ] Replace `ExperimentalMoeState::pending` and the separate per-slot arrays
  with `SlotState *slot_state` in `ResidentRuntimeConfig`. Keep one record per
  slot so the resident runtime can access it even when binning is disabled.
  - Move `slot_iteration`, `slot_state`, `slot_num_terminal_data` and
    `slot_completed_terminal_data_count` into the record as `iteration`,
    `status`, `num_terminal_data` and `completed_terminal_data_count`.
  - In `experimental_moe_ready()`, update only `data_id`, `op_id`, `ready_ns`
    and `remaining_members`. Count both queued and in-flight members.
  - Verify that `iteration` can replace `pending.epoch`. Keep the epoch
    captured in each dispatched batch member. Test online slot reuse,
    multiple terminals and out-of-order member completions.
- [ ] Rename `dispatch_slot()` to `dispatch_slot_roots()` in the binned path.
  Preserve hybrid prelaunch, which can also dispatch non-root tasks.
- [ ] Reduce extra graph passes for short final chunks in online prefill.
  **Work out the solution together in a pair-programming session before implementing it.**
  With a chunk capacity of four, [online preparation](../../../include/mirage/persistent_kernel/resident_slot_restart.cuh#L207)
  processes leftover tokens one at a time. A 7-token prompt takes four passes
  (`4 + 1 + 1 + 1`), while an 8-token prompt takes two (`4 + 4`). Each pass
  runs [all 48 layers and the readout](../experiments/online_serving/runner.py#L170).
  Only the last prefill pass supplies the first generated token.

## Deferred

- [ ] Generalize `ExperimentalBatchOperator` to support multiple tensor inputs
  and outputs through indexed bindings that follow the compiler's `inputs[]`
  and `outputs[]` order. New operators should be able to reuse these bindings
  without adding a named pointer for each tensor. Verify residual addition
  (two inputs) and top-k (two outputs with different data types).
