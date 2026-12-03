#pragma once

// Explicitly experimental fixed-shape adapter, compiled only on request. The
// ordinary resident paths below this include remain the default implementation.
#include "fixed_moe_adapter.cuh"
#if NAS_BATCH_ALL_OPS
#include "fixed_row_adapter.cuh"
#endif
#ifdef NAS_COMPARE_TASK_TIMING
#include "task_timing.cuh"
#endif
#include "experimental_moe_scheduler_trace.cuh"
#if defined(NAS_INVESTIGATE_ALL_ROWS) && !defined(NAS_INVESTIGATE_LOCKSTEP_RESTART)
#error "All-row gating requires slot-end lockstep"
#endif
#include "experimental_moe_fifo.h"
#include "experimental_moe_occupancy.cuh"
#include <cstdlib>
#include <limits>

__device__ __forceinline__ unsigned long long experimental_moe_now() {
  unsigned long long now;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now) :: "memory");
  return now;
}

// Trace timestamps share the GPU wall clock even when the policy uses virtual time.
__device__ __forceinline__ unsigned long long experimental_moe_decision_wall(
    ResidentRuntimeConfig const &config, unsigned long long decision_now) {
#if NAS_SCHED_VIRTUAL_TIME
  return config.experimental_moe->virtual_clock.pause_wall;
#else
  return decision_now;
#endif
}

// A published queue word makes mutable descriptors and outputs visible. Keep
// both the GPU acquire and a compiler memory barrier in this experimental path;
// the existing baseline queue helpers remain unchanged.
__device__ __forceinline__ unsigned long long experimental_moe_acquire(
    unsigned long long *address) {
  unsigned long long value;
  asm volatile("ld.acquire.gpu.u64 %0, [%1];"
               : "=l"(value) : "l"(address) : "memory");
  return value;
}

__host__ __device__ __forceinline__ int experimental_moe_kind(TaskType type) {
  switch (type) {
    case TASK_MOE_SLOT_W13: return EXPERIMENTAL_BATCH_W13;
    case TASK_MOE_SLOT_W2: return EXPERIMENTAL_BATCH_W2;
    case TASK_LINEAR_QKV_HOPPER: return EXPERIMENTAL_BATCH_QKV;
    case TASK_LINEAR_WO_HOPPER: return EXPERIMENTAL_BATCH_WO;
    default: return -1;
  }
}

__device__ __forceinline__ bool experimental_moe_item(TaskId item) {
  return (static_cast<uint32_t>(item) & EXPERIMENTAL_MOE_ITEM_TAG) != 0u;
}

// All binned work items name a descriptor. The high word carries its sequence.
__device__ __forceinline__ uint32_t experimental_moe_batch_index(TaskId item) {
  return static_cast<uint32_t>(item) & ~EXPERIMENTAL_MOE_ITEM_TAG;
}

__device__ __forceinline__ ExperimentalMoeBatch &experimental_moe_batch(
    ResidentRuntimeConfig const &config, TaskId item) {
  uint32_t index = experimental_moe_batch_index(item);
  require_request_slot_invariant(index < EXPERIMENTAL_MOE_POOL);
  ExperimentalMoeBatch &batch = config.experimental_moe->batches[index];
  require_request_slot_invariant(batch.live == 1u &&
      batch.sequence == static_cast<uint32_t>(item >> 32) && batch.count > 0u &&
      batch.count <= EXPERIMENTAL_MOE_BATCH_CAPACITY &&
      batch.op_id < EXPERIMENTAL_BATCH_OPERATORS);
  auto const &op = config.experimental_moe->operators[batch.op_id];
  require_request_slot_invariant(op.present && op.enabled && batch.expert < op.num_experts &&
      batch.expert_count >= 1u && batch.expert_count <= 2u &&
      batch.mask[0] == static_cast<int32_t>(batch.expert) &&
      batch.mask[op.num_experts] == static_cast<int32_t>(batch.expert_count));
  if (batch.expert_count == 2u)
    require_request_slot_invariant(experimental_moe_is_expert_projection(op.kind) &&
        batch.mask[1] >= 0 && static_cast<uint32_t>(batch.mask[1]) < op.num_experts &&
        batch.mask[0] != batch.mask[1]);
  return batch;
}

// Optional branch records use the existing trace wire format. The extra word
// uses the legacy byte fields without NAS_BATCH_ALL_OPS. The all-family mode
// uses version 2 below, with 11 bits for op_id. Member is token*storage_stride
// + branch: expert rank for MoE, KV head for attention, zero for row operations.
// Events are:
// 80 ready, 81 dispatch, 82 computed, 83 acquired/countdown, 84 logical join,
// 85 diagnostic hold begins, 86 diagnostic hold ends, 87 execution starts.
// In all-family traces, 80 also carries active chunk rows in its upper word.
// Event 92 marks a worker's one completion publication for the descriptor.
// Event 93 marks the last active token's call to the native argmax reduction.
// Only event 83 counts a
// member: event 82 precedes completion publication and cannot release consumers.
__device__ __forceinline__ uint32_t experimental_moe_branch_trace_extra(
    uint32_t member, uint32_t remaining, uint32_t op_id, uint32_t expert) {
#if NAS_BATCH_ALL_OPS
  // Version 2: member[0:4], remaining[5:10], op[11:21], expert[22:29].
  // 48 layers have more than 256 families; never truncate their operation IDs.
  return member | (remaining << 5) | (op_id << 11) | (expert << 22);
#else
  return member | (remaining << 8) | (op_id << 16) | (expert << 24);
#endif
}

__device__ __forceinline__ uint32_t experimental_moe_member_expert(
    ExperimentalMoeBatch const &batch, uint32_t member) {
  if (batch.routing[batch.expert * EXPERIMENTAL_MOE_BATCH_CAPACITY + member] == 1)
    return batch.expert;
  require_request_slot_invariant(batch.expert_count == 2u);
  return batch.mask[1];
}

#ifdef NAS_MOE_BRANCH_TRACE
__device__ __forceinline__ uint32_t experimental_moe_member_trace(
    ResidentRuntimeConfig const &config, ExperimentalMoeBatch const &batch, uint32_t m) {
  auto const &member = batch.members[m];
  auto const &op = config.experimental_moe->operators[batch.op_id];
  uint32_t rows = experimental_moe_member_rows(op.kind, request_slot_active_rows(config, member.slot));
  return experimental_moe_branch_trace_extra(
      member.token * EXPERIMENTAL_MOE_MEMBER_BRANCHES + member.branch,
      rows * op.num_branches, batch.op_id, experimental_moe_member_expert(batch, m));
}
#endif

// Native attention calls have distinct intervals within one worker item.
// Other row adapters execute their members in a common physical call.
__device__ __forceinline__ void experimental_moe_trace_execution(
    ResidentRuntimeConfig const &config, ExperimentalMoeBatch const &batch,
    uint32_t m, int worker, bool start) {
#ifdef MIRAGE_END_TRACE
  auto const &member = batch.members[m];
  TaskId task_id = config.data_to_task_id[member.data_id];
  ETRACE(start ? 4 : 5, member.epoch, task_id, member.data_id, worker, batch.sequence);
#ifdef NAS_MOE_BRANCH_TRACE
  ETRACE(start ? 87 : 82, member.epoch, task_id, member.data_id, worker,
         experimental_moe_member_trace(config, batch, m));
#endif
#endif
}

#ifndef NAS_MOE_DELAY_BRANCH_NS
#define NAS_MOE_DELAY_BRANCH_NS 0
#endif
static_assert(NAS_MOE_DELAY_BRANCH_NS >= 0 && NAS_MOE_DELAY_BRANCH_NS <= 1000000000ULL,
              "The diagnostic branch hold must be finite and at most one second");
#if NAS_MOE_DELAY_BRANCH_NS > 0
#ifndef NAS_MOE_DELAY_SLOT
#define NAS_MOE_DELAY_SLOT 0
#endif
#ifndef NAS_MOE_DELAY_TOKEN
#define NAS_MOE_DELAY_TOKEN 0
#endif
#ifndef NAS_MOE_DELAY_BRANCH
#define NAS_MOE_DELAY_BRANCH (NAS_MOE_TOP_K > 1 ? 1 : 0)
#endif
#ifndef NAS_MOE_DELAY_KIND
#define NAS_MOE_DELAY_KIND 0
#endif
#ifndef NAS_MOE_DELAY_EPOCH
#define NAS_MOE_DELAY_EPOCH 1
#endif
static_assert(NAS_MOE_DELAY_SLOT >= 0 &&
              NAS_MOE_DELAY_SLOT < EXPERIMENTAL_MOE_STATE_SLOTS &&
              NAS_MOE_DELAY_TOKEN >= 0 && NAS_MOE_DELAY_TOKEN < EXPERIMENTAL_MOE_CHUNK_ROWS &&
              NAS_MOE_DELAY_BRANCH >= 0 && NAS_MOE_DELAY_BRANCH < EXPERIMENTAL_MOE_MEMBER_BRANCHES &&
              NAS_MOE_DELAY_KIND >= 0 && NAS_MOE_DELAY_KIND < EXPERIMENTAL_BATCH_KINDS &&
              NAS_MOE_DELAY_EPOCH > 0 &&
              (NAS_MOE_DELAY_KIND < EXPERIMENTAL_BATCH_QKV || NAS_MOE_DELAY_KIND == EXPERIMENTAL_BATCH_ATTENTION || NAS_MOE_DELAY_BRANCH == 0),
              "The diagnostic member hold needs valid slot, token, branch, kind, and epoch");
#endif

// Called by worker thread zero after compute and its CTA barrier. Completion is
// descriptor-sized, so selecting one member holds its containing descriptor.
// Other workers and the scheduler continue; no unbounded test-only wait exists.
__device__ __forceinline__ void experimental_moe_delay_branch(
    ResidentRuntimeConfig const &config, ExperimentalMoeBatch const &batch,
    int worker) {
#if NAS_MOE_DELAY_BRANCH_NS > 0
  auto const &op = config.experimental_moe->operators[batch.op_id];
  if (op.kind != NAS_MOE_DELAY_KIND) return;
  for (uint32_t m = 0; m < batch.count; ++m) {
    auto const &member = batch.members[m];
    if (member.slot != NAS_MOE_DELAY_SLOT || member.token != NAS_MOE_DELAY_TOKEN ||
        member.branch != NAS_MOE_DELAY_BRANCH ||
        member.epoch != NAS_MOE_DELAY_EPOCH) continue;
#ifdef NAS_MOE_BRANCH_TRACE
    uint32_t extra = experimental_moe_member_trace(config, batch, m);
    ETRACE(85, member.epoch, config.data_to_task_id[member.data_id],
           member.data_id, worker, extra);
#endif
    unsigned long long start = experimental_moe_now();
    while (experimental_moe_now() - start < NAS_MOE_DELAY_BRANCH_NS)
      __nanosleep(1000);
#ifdef NAS_MOE_BRANCH_TRACE
    ETRACE(86, member.epoch, config.data_to_task_id[member.data_id],
           member.data_id, worker, extra);
#endif
    break;
  }
#endif
}

// All metadata writes in this helper belong to the single scheduler. A pending
// bit expresses undispatched work; an immutable descriptor tracks dispatched work.
__device__ __forceinline__ void experimental_moe_ready(
    ResidentRuntimeConfig const &config, DataId data, uint32_t epoch,
    unsigned long long decision_now, int &next_worker, size_t *worker_positions, NasMoeOccupancy &occupancy
#ifdef NAS_INVESTIGATE_ALL_ROWS_COUNTER
    , uint32_t (&ready_count)[EXPERIMENTAL_BATCH_OPERATORS], uint32_t cohort_epoch
#endif
    ) {
  validate_request_slot_iteration(config, data, epoch);
  TaskId task = config.data_to_task_id[data];
  ExperimentalMoeState &state = *config.experimental_moe;
  int32_t op_id = state.data_to_op_id[data];
  require_request_slot_invariant(op_id == -1 ||
      (op_id >= 0 && static_cast<uint32_t>(op_id) < EXPERIMENTAL_BATCH_OPERATORS));
  if (op_id < 0 || !state.operators[op_id].enabled) {
    // Marked QKV/W_O nodes retain ordinary dense CUDA bodies. Disabling a bin
    // changes physical dispatch only; the native dependencies remain identical.
    require_request_slot_invariant(worker_positions != nullptr);
    enqueue_worker_item(config, next_worker, &worker_positions[next_worker],
                        compute_task_id(epoch, task));
    next_worker = (next_worker + 1) % config.num_workers;
    return;
  }
  uint32_t slot = config.data_slot_ids[data];
  require_request_slot_invariant(slot < EXPERIMENTAL_MOE_STATE_SLOTS);
  uint32_t const active_rows = request_slot_active_rows(config, slot);
  auto const &op = state.operators[op_id];
  require_request_slot_invariant(op.present && op.kind < EXPERIMENTAL_BATCH_KINDS &&
      op.num_branches >= 1u && op.num_branches <= EXPERIMENTAL_MOE_MEMBER_BRANCHES);
  bool moe = experimental_moe_is_expert_projection(op.kind);
  bool attention = op.kind == EXPERIMENTAL_BATCH_ATTENTION;
  uint32_t const member_rows = experimental_moe_member_rows(op.kind, active_rows);
  require_request_slot_invariant(moe ? op.num_branches == EXPERIMENTAL_MOE_TOP_K
                                     : (attention || op.num_branches == 1u));
  // One unfinished batched logical operation owns this slot. active_data is an
  // optional guard; remaining_branches counts token/branch members and needs
  // no worker atomics. Dense contributes one member per token, MoE contributes
  // top-k per token, and attention contributes one per KV head for the chunk.
  auto &pending = state.pending[slot];
  require_request_slot_invariant(state.remaining_branches[slot] == 0u &&
      state.active_data[slot] == DATA_INVALID_ID && pending.pending_mask == 0u);
#ifdef NAS_INVESTIGATE_ALL_ROWS_COUNTER
  require_request_slot_invariant(epoch == cohort_epoch && cohort_epoch != 0u &&
      ready_count[op_id] < EXPERIMENTAL_MOE_STATE_SLOTS);
#endif
  uint32_t experts[EXPERIMENTAL_MOE_CHUNK_ROWS][EXPERIMENTAL_MOE_MEMBER_BRANCHES];
  for (uint32_t token = 0; token < member_rows; ++token) {
    for (uint32_t branch = 0; branch < op.num_branches; ++branch) {
      experts[token][branch] = UINT32_MAX;
    }
    if (moe) {
      require_request_slot_invariant(op.routing != nullptr &&
          op.num_experts == EXPERIMENTAL_MOE_EXPERTS);
      // Each token has its own one-based ranks. Require every branch exactly
      // once; all tokens still belong to this single logical DataId/epoch.
      // TODO: Expose selected_experts[S*P,R] from top-k to avoid scanning E
      // experts here. That changes routing transport, not this completion join.
      uint32_t token_row = slot * EXPERIMENTAL_MOE_CHUNK_ROWS + token;
      for (uint32_t expert = 0; expert < op.num_experts; ++expert) {
        int rank = op.routing[token_row * op.num_experts + expert];
        require_request_slot_invariant(rank >= 0 &&
                                       static_cast<uint32_t>(rank) <= op.num_branches);
        if (rank == 0) continue;
        uint32_t branch = static_cast<uint32_t>(rank - 1);
        require_request_slot_invariant(experts[token][branch] == UINT32_MAX);
        experts[token][branch] = expert;
      }
    } else {
      // A head uses token zero as its chunk base. All heads of this attention
      // operation enter the same expert-zero FIFO, including different slots.
      require_request_slot_invariant(op.num_experts == 1u);
      for (uint32_t branch = 0; branch < op.num_branches; ++branch)
        experts[token][branch] = 0u;
    }
    for (uint32_t branch = 0; branch < op.num_branches; ++branch)
      require_request_slot_invariant(experts[token][branch] != UINT32_MAX);
  }

  // Validate every route first, then establish the full logical join before
  // publishing any member. A descriptor may retire while other members run.
  uint32_t const members = member_rows * op.num_branches;
  state.active_data[slot] = data;
  state.remaining_branches[slot] = members;
  pending.data_id = data;
  pending.epoch = epoch;
  pending.op_id = static_cast<uint32_t>(op_id);
  pending.ready_ns = decision_now;
#ifdef NAS_SELECTOR_BREAKDOWN
  auto membership_begin = nas_probe::clock();
#endif
  for (uint32_t token = 0; token < member_rows; ++token) {
    for (uint32_t branch = 0; branch < op.num_branches; ++branch) {
      uint32_t expert = experts[token][branch];
      pending.experts[token][branch] = expert;
      pending.pending_mask |= 1u << (token * EXPERIMENTAL_MOE_MEMBER_BRANCHES + branch);
#if NAS_SELECTOR_FIFO
      // Rows admitted in one decision have the same age. FIFO order breaks
      // ties between members of the same bin.
      uint32_t key = uint32_t(op_id) * EXPERIMENTAL_MOE_EXPERTS + expert;
      uint32_t member = (slot * EXPERIMENTAL_MOE_CHUNK_ROWS + token) *
                            EXPERIMENTAL_MOE_MEMBER_BRANCHES + branch;
      require_request_slot_invariant(
          experimental_moe_fifo_append(state.fifo, key, member, decision_now,
                                       op.threshold, op.timeout_ns));
#endif
      occupancy.ready(op.kind);
      // All members share logical readiness. Physical completion order is free.
      ETRACE_AT(experimental_moe_decision_wall(config, decision_now), 70,
                epoch, task, data, -1, (op_id << 16) | expert);
#ifdef NAS_MOE_BRANCH_TRACE
      uint64_t trace_member = experimental_moe_branch_trace_extra(
          token * EXPERIMENTAL_MOE_MEMBER_BRANCHES + branch, members, op_id, expert);
#if NAS_BATCH_ALL_OPS
      trace_member |= uint64_t(active_rows) << 32;
#endif
      // The branch trace records the physical admission after its predecessor.
      ETRACE(80, epoch, task, data, -1, trace_member);
#endif
    }
  }
#ifdef NAS_SELECTOR_BREAKDOWN
  nas_probe::membership(0u, membership_begin, nas_probe::clock(), members);
#endif
#ifdef NAS_COMPARE_TASK_TIMING
  compare_async_row_time(op_id, slot, epoch, 0u, decision_now);
#endif
#ifdef NAS_INVESTIGATE_ALL_ROWS_COUNTER
  // This counts logical arrivals in the top-1 cohort, not undispatched rows.
  ++ready_count[op_id];
#endif
}

// Scalar version of the scheduler's logical completion path. Batch members and
// ordinary tasks use exactly this function; it contains no block-wide barrier.
__device__ __forceinline__ void experimental_moe_complete_logical(
    ResidentRuntimeConfig const &config, DataId data, uint32_t epoch,
    unsigned long long decision_now, int &next_worker, size_t *worker_positions, NasMoeOccupancy &occupancy
#ifdef NAS_INVESTIGATE_ALL_ROWS_COUNTER
    , uint32_t (&ready_count)[EXPERIMENTAL_BATCH_OPERATORS], uint32_t cohort_epoch
#endif
    ) {
  validate_data_completion(config, data, epoch);
  atomicAdd(config.completed_data_this_iteration_count, 1u);
  DataId begin = config.data_edge_offsets[data];
  DataId end = config.data_edge_offsets[data + 1];
  if (begin == end) {
    report_terminal_data_completion(config, data, epoch, -1);
    return;
  }
  for (DataId edge = begin; edge < end; edge++) {
    DataId successor = config.data_edge_targets[edge];
    unsigned int remaining = atomicSub(
        &config.data_pending_predecessor_counts[successor], 1u);
    require_request_slot_invariant(remaining > 0u);
    if (remaining == 1u) {
      ETRACE(3, epoch, config.data_to_task_id[successor], successor, -1, data);
      experimental_moe_ready(config, successor, epoch, decision_now, next_worker,
                             worker_positions, occupancy
#ifdef NAS_INVESTIGATE_ALL_ROWS_COUNTER
                             , ready_count, cohort_epoch
#endif
                             );
    }
  }
}

__device__ __forceinline__ int experimental_moe_prepare_batch(
    ResidentRuntimeConfig const &config, unsigned long long decision_now,
    int worker, NasMoeOccupancy &occupancy, unsigned long long &next_bin_deadline
#ifdef NAS_INVESTIGATE_ALL_ROWS
    , uint32_t &open_ops, uint32_t cohort_epoch
#endif
#ifdef NAS_INVESTIGATE_ALL_ROWS_COUNTER
    , uint32_t const (&ready_count)[EXPERIMENTAL_BATCH_OPERATORS]
#endif
    ) {
  ExperimentalMoeState &state = *config.experimental_moe;
#ifdef NAS_DISPATCH_BREAKDOWN
  auto dispatch_begin = nas_probe::clock();
#endif
  int free_batch = -1;
  for (uint32_t b = 0; b < EXPERIMENTAL_MOE_POOL; b++) {
    if (state.batches[b].live == 0u) { free_batch = b; break; }
  }
#ifdef NAS_DISPATCH_BREAKDOWN
  auto lookup_end = nas_probe::clock();
#endif
  if (free_batch < 0) {
    // Outstanding descriptors can only be freed by a later completion.
    next_bin_deadline = EXPERIMENTAL_MOE_NO_DEADLINE;
#ifdef NAS_SLOT_POOL_STATS_ADDRESS
    dense_prompt_probe::attempt(dense_prompt_probe::NO_DESCRIPTOR, state.in_flight);
#endif
#ifdef NAS_DISPATCH_BREAKDOWN
    nas_probe::dispatch_stage(nas_probe::NO_DESCRIPTOR, nas_probe::LOOKUP,
                              dispatch_begin, lookup_end);
#endif
    return -1;
  }

#ifdef NAS_INVESTIGATE_ALL_ROWS_COUNTER
  require_request_slot_invariant(experimental_moe_latch_all_rows(
      ready_count, state.operators, cohort_epoch, open_ops));
#elif defined(NAS_INVESTIGATE_ALL_ROWS)
  require_request_slot_invariant(experimental_moe_latch_all_rows(
      state.pending, state.operators, cohort_epoch, open_ops));
#endif
  uint32_t eligible_ops = ~0u;
#ifdef NAS_INVESTIGATE_ALL_ROWS
  eligible_ops = open_ops;
#endif
#ifdef NAS_SELECTOR_BREAKDOWN
  ExperimentalMoeSelectionTiming selection_timing;
  auto *timing = &selection_timing;
#else
  ExperimentalMoeSelectionTiming *timing = nullptr;
#endif
#if NAS_SELECTOR_FIFO
  auto selected = experimental_moe_select_fifo(
      state.pending, state.operators, state.fifo, decision_now, eligible_ops, timing,
      &next_bin_deadline);
#elif NAS_SELECTOR_HISTOGRAM
  auto selected = experimental_moe_select_histogram(
      state.pending, state.operators, state.selection, decision_now, eligible_ops, timing);
#else
  auto selected = experimental_moe_select(
      state.pending, state.operators, state.selection_seen, decision_now,
      eligible_ops, state.early_coalesce != 0u, state.in_flight,
      state.deadline_coalesce != 0u, timing);
#endif
#ifdef NAS_DISPATCH_BREAKDOWN
  auto selection_end = nas_probe::clock();
#endif
  if (selected.op_id < 0) {
#if !NAS_SELECTOR_FIFO
    next_bin_deadline = EXPERIMENTAL_MOE_NO_DEADLINE;
#endif
#ifdef NAS_SLOT_POOL_STATS_ADDRESS
    dense_prompt_probe::attempt(dense_prompt_probe::NO_ELIGIBLE, state.in_flight);
#endif
#ifdef NAS_SELECTOR_BREAKDOWN
    nas_probe::selector(selection_timing.boundary, selection_timing.groups,
                        selected.group_count, selected.count, selected.reason, false);
#endif
#ifdef NAS_DISPATCH_BREAKDOWN
    nas_probe::dispatch_stage(nas_probe::NO_ELIGIBLE, nas_probe::LOOKUP,
                              dispatch_begin, lookup_end);
    nas_probe::dispatch_stage(nas_probe::NO_ELIGIBLE, nas_probe::SELECTION,
                              lookup_end, selection_end);
#endif
    return -1;
  }
  auto const &op = state.operators[selected.op_id];

  auto &batch = state.batches[free_batch];
  require_request_slot_invariant(state.next_sequence != UINT32_MAX);
  batch.sequence = ++state.next_sequence;
#if NAS_SCHED_VIRTUAL_TIME
  // This generation starts with an unknown finish. The worker first sees it
  // after the phase-3 queue release.
  state.finish_stamps[free_batch].reset(decision_now, worker);
#endif
  batch.op_id = selected.op_id;
  batch.expert = selected.expert;
  batch.count = selected.count;
  require_request_slot_invariant(batch.count > 0u &&
      batch.count <= EXPERIMENTAL_MOE_BATCH_CAPACITY);
  batch.expert_count = selected.second_expert == UINT32_MAX ? 1u : 2u;
  batch.mask[0] = batch.expert;
  if (batch.expert_count == 2u) batch.mask[1] = selected.second_expert;
  batch.mask[op.num_experts] = batch.expert_count;
  // Initialize only the expert rows the kernel will read. Other rows may retain
  // old bytes: the immutable active-expert list makes them unreachable.
  for (uint32_t e = 0; e < batch.expert_count; ++e)
    for (uint32_t j = 0; j < EXPERIMENTAL_MOE_BATCH_CAPACITY; ++j)
      batch.routing[batch.mask[e] * EXPERIMENTAL_MOE_BATCH_CAPACITY + j] = 0;
  for (uint32_t j = 0; j < EXPERIMENTAL_MOE_BATCH_CAPACITY; ++j) {
    batch.input_rows[j] = UINT32_MAX;
    batch.output_rows[j] = UINT32_MAX;
  }
  if (selected.reason == 3u)
    require_request_slot_invariant(state.early_coalesce && state.in_flight < 2u);
  if (batch.expert_count == 2u)
    require_request_slot_invariant(experimental_moe_is_expert_projection(op.kind) &&
        selected.group_count == batch.count && // Both whole bins fit.
        ((selected.reason == 3u && state.early_coalesce) ||
         (selected.reason == 2u && state.deadline_coalesce)));

  // Capture each (slot,token,branch) until its descriptor retires. Branches of
  // one token share an input but have distinct outputs; different tokens also
  // have distinct inputs. Leftovers retain their original age.
  for (uint32_t j = 0; j < batch.count; j++) {
    uint32_t slot = selected.slots[j], token = selected.tokens[j];
    uint32_t branch = selected.branches[j];
    require_request_slot_invariant(slot < EXPERIMENTAL_MOE_STATE_SLOTS &&
        token < experimental_moe_member_rows(op.kind, request_slot_active_rows(config, slot)) &&
        branch < op.num_branches);
    auto const &row = state.pending[slot];
    uint32_t bit = 1u << (token * EXPERIMENTAL_MOE_MEMBER_BRANCHES + branch);
    uint32_t expert = row.experts[token][branch];
    require_request_slot_invariant((row.pending_mask & bit) != 0u &&
        row.op_id == batch.op_id &&
        (expert == batch.expert || expert == selected.second_expert) &&
        config.data_slot_ids[row.data_id] == slot &&
        state.active_data[slot] == row.data_id && state.remaining_branches[slot] > 0u);
    validate_request_slot_iteration(config, row.data_id, row.epoch);
    for (uint32_t earlier = 0; earlier < j; earlier++)
      require_request_slot_invariant(batch.members[earlier].slot != slot ||
                                     batch.members[earlier].token != token ||
                                     batch.members[earlier].branch != branch);
#ifdef NAS_COMPARE_TASK_TIMING
    compare_async_row_time(batch.op_id, slot, row.epoch, 1u, decision_now, selected.reason);
#endif
    batch.members[j] = {slot, token, branch, row.data_id, row.epoch};
    uint32_t token_row = slot * EXPERIMENTAL_MOE_CHUNK_ROWS + token;
    uint32_t branch_row = token_row * EXPERIMENTAL_MOE_TOP_K + branch;
    batch.input_rows[j] = op.kind == EXPERIMENTAL_BATCH_W2 ? branch_row : token_row;
    batch.output_rows[j] = experimental_moe_is_expert_projection(op.kind) ? branch_row : token_row;
    batch.routing[expert * EXPERIMENTAL_MOE_BATCH_CAPACITY + j] = 1;
  }
  batch.live = 1u;
  state.in_flight++;
  // Kind 77 is a decision snapshot, not a DataId event: data=group_count,
  // task=op_id, epoch=sequence. Its timestamp is the wall time of the decision.
  ETRACE_AT(experimental_moe_decision_wall(config, decision_now), 77,
            batch.sequence, batch.op_id, selected.group_count, worker, batch.expert);
  ETRACE(71, batch.sequence, batch.op_id, DATA_INVALID_ID, worker,
         (selected.reason << 16) | batch.count);
#ifdef NAS_SELECTOR_BREAKDOWN
  auto membership_begin = nas_probe::clock();
#endif
#if NAS_SELECTOR_FIFO
  // The reserved descriptor now owns this FIFO prefix. Keep queue publication
  // after both count/link updates and the pending-bit clears below.
  require_request_slot_invariant(
      experimental_moe_fifo_commit(state.fifo, state.pending, selected));
#endif
  for (uint32_t m = 0; m < batch.count; m++) {
    auto const &member = batch.members[m];
    ETRACE(72, member.epoch, config.data_to_task_id[member.data_id], member.data_id,
           worker, batch.sequence);
#ifdef NAS_MOE_BRANCH_TRACE
    ETRACE(81, member.epoch, config.data_to_task_id[member.data_id], member.data_id,
           worker, experimental_moe_member_trace(config, batch, m));
#endif
    uint32_t bit = 1u << (member.token * EXPERIMENTAL_MOE_MEMBER_BRANCHES + member.branch);
    state.pending[member.slot].pending_mask &= ~bit;
  }
#ifdef NAS_SELECTOR_BREAKDOWN
  auto membership_end = nas_probe::clock();
#endif
  occupancy.dispatch(op.kind, batch.count, selected.reason);

#if defined(NAS_DENSE_PROMPT_STATS_ADDRESS) || defined(NAS_SELECTOR_BREAKDOWN)
  state.prepared_reason[free_batch] = selected.reason;
#endif
#ifdef NAS_DISPATCH_BREAKDOWN
  auto &probe = state.prepared_timing[free_batch];
  probe.descriptor_end = nas_probe::clock();
  probe.begin = dispatch_begin;
  probe.lookup_end = lookup_end;
  probe.selection_end = selection_end;
#ifdef NAS_SELECTOR_BREAKDOWN
  probe.selector = selection_timing;
  probe.group_count = selected.group_count;
  probe.membership_begin = membership_begin;
  probe.membership_end = membership_end;
#endif
#endif
  return free_batch;
}

__device__ __forceinline__ void experimental_moe_publish_batch(
    ResidentRuntimeConfig const &config, PreparedDispatch const &prepared,
    size_t *worker_positions) {
#ifdef NAS_DISPATCH_BREAKDOWN
  auto publication_begin = nas_probe::clock();
#endif
  auto const &state = *config.experimental_moe;
  uint32_t index = prepared.descriptor_index;
  uint32_t worker = prepared.worker;
  auto const &batch = state.batches[index];
  // One controller owns these bounded queues. Release makes the descriptor,
  // including its sequence and captured members, visible to its worker.
  TaskId work = compute_task_id(batch.sequence, EXPERIMENTAL_MOE_ITEM_TAG | index);
  size_t position = worker_positions[worker]++;
  st_relaxed_gpu_u64(&config.worker_queues[worker][position % config.per_worker_queue_len], work);
  __threadfence();
  ETRACE(76, batch.sequence, batch.op_id, DATA_INVALID_ID, worker, batch.expert);
#ifdef NAS_LATENCY_DIAGNOSTIC
  nas_probe::buffer(nas_probe::BATCH_ENQUEUE)[index] = nas_probe::clock();
#endif
  atom_add_release_gpu_u64(&config.worker_queue_last_ready_task_id[worker], 1);
#ifdef NAS_DENSE_PROMPT_STATS_ADDRESS
  // Measurement stores follow normal worker-queue publication.
  dense_prompt_probe::published(config, batch, state.prepared_reason[index]);
#endif
#ifdef NAS_DISPATCH_BREAKDOWN
  auto publication_end = nas_probe::clock();
  auto const &probe = state.prepared_timing[index];
#ifdef NAS_SELECTOR_BREAKDOWN
  nas_probe::selector(probe.selector.boundary, probe.selector.groups,
                      probe.group_count, batch.count, state.prepared_reason[index], true);
  nas_probe::membership(1u, probe.membership_begin, probe.membership_end, batch.count);
#endif
  nas_probe::dispatch_stage(nas_probe::PUBLISHED, nas_probe::LOOKUP,
                            probe.begin, probe.lookup_end);
  nas_probe::dispatch_stage(nas_probe::PUBLISHED, nas_probe::SELECTION,
                            probe.lookup_end, probe.selection_end);
  nas_probe::dispatch_stage(nas_probe::PUBLISHED, nas_probe::DESCRIPTOR,
                            probe.selection_end, probe.descriptor_end);
  nas_probe::dispatch_stage(nas_probe::PUBLISHED, nas_probe::PUBLICATION,
                            publication_begin, publication_end);
#endif
}

__device__ __forceinline__ void execute_worker_experimental_moe(
    ResidentRuntimeConfig config) {
  // Loading one item at a time keeps tagged batch descriptors out of the old
  // TaskDesc prefetch path. This branch is only for the opt-in experiment.
  __shared__ TaskId item;
  __shared__ TaskDesc task;
  unsigned long long cursor = 0u;
  int worker = blockIdx.x;
  while (true) {
    if (threadIdx.x == 0) {
      while (experimental_moe_acquire(&config.worker_queue_last_ready_task_id[worker]) <= cursor)
        __nanosleep(10);
      item = ld_relaxed_gpu_u64(&config.worker_queues[worker]
          [cursor % config.per_worker_queue_len]);
      if (!experimental_moe_item(item)) {
        uint32_t index = get_task_position_index(item);
        task = config.all_tasks[index];
      }
    }
    __syncthreads();
    if (experimental_moe_item(item)) {
      auto &batch = experimental_moe_batch(config, item);
      auto const &op = config.experimental_moe->operators[batch.op_id];
      bool attention = op.kind == EXPERIMENTAL_BATCH_ATTENTION;
#if NAS_SCHED_VIRTUAL_TIME
      nas_virtual_time::Sample service_start;
#endif
      if (threadIdx.x == 0) {
        ETRACE(73, batch.sequence, batch.op_id, DATA_INVALID_ID, worker, batch.expert);
        for (uint32_t m = 0; m < batch.count; ++m) {
          auto const &member = batch.members[m];
          require_request_slot_invariant(member.slot < EXPERIMENTAL_MOE_STATE_SLOTS &&
              member.token < experimental_moe_member_rows(op.kind, request_slot_active_rows(config, member.slot)) &&
              member.branch < op.num_branches &&
              config.data_slot_ids[member.data_id] == member.slot);
          uint32_t token_row = member.slot * EXPERIMENTAL_MOE_CHUNK_ROWS + member.token;
          uint32_t branch_row = token_row * EXPERIMENTAL_MOE_TOP_K + member.branch;
          require_request_slot_invariant(
              batch.input_rows[m] == (op.kind == EXPERIMENTAL_BATCH_W2 ? branch_row : token_row) &&
              batch.output_rows[m] == (experimental_moe_is_expert_projection(op.kind) ? branch_row : token_row));
          validate_request_slot_iteration(config, member.data_id, member.epoch);
          if (!attention) experimental_moe_trace_execution(config, batch, m, worker, true);
        }
#if NAS_SCHED_VIRTUAL_TIME
        // The following barrier holds all lanes until the leader samples the
        // clock. The measured interval includes execution through the final CTA barrier.
        service_start = config.experimental_moe->virtual_clock.read();
#endif
      }
      __syncthreads();
#ifdef NAS_COMPARE_TASK_TIMING
      // The descriptor has been acquired, members validated, and the existing
      // CTA barrier passed. Time only this physical projection and its final
      // barrier; leave queue waiting and controller fanout outside the interval.
      unsigned long long task_timing_start = 0u;
      if (threadIdx.x == 0 && compare_task_enabled())
        task_timing_start = compare_task_now();
#endif
#ifdef NAS_LATENCY_DIAGNOSTIC
      unsigned long long probe_begin = 0;
      if (threadIdx.x == 0) probe_begin = nas_probe::clock();
#endif
      // Native bindings were checked against these compiled dimensions before
      // launch. The operation record selects tensors; kind selects CUDA code.
      switch (op.kind) {
        case EXPERIMENTAL_BATCH_W13:
          nas_moe_probe::moe_linear<true, EXPERIMENTAL_MOE_H, EXPERIMENTAL_MOE_I, true>(
              op.weight_map, op.input, batch.routing, batch.mask,
              op.output, batch.input_rows, batch.count, batch.output_rows);
          break;
        case EXPERIMENTAL_BATCH_W2:
          nas_moe_probe::moe_linear<false, EXPERIMENTAL_MOE_H, EXPERIMENTAL_MOE_I, true>(
              op.weight_map, op.input, batch.routing, batch.mask,
              op.output, batch.input_rows, batch.count, batch.output_rows);
          break;
        case EXPERIMENTAL_BATCH_QKV:
          nas_moe_probe::dense_linear<EXPERIMENTAL_DENSE_QKV_K, EXPERIMENTAL_DENSE_QKV_N>(
              op.weight_map, op.input, batch.routing, batch.mask,
              op.output, batch.input_rows, batch.count, batch.output_rows);
          break;
        case EXPERIMENTAL_BATCH_WO:
          nas_moe_probe::dense_linear<EXPERIMENTAL_DENSE_WO_K, EXPERIMENTAL_DENSE_WO_N>(
              op.weight_map, op.input, batch.routing, batch.mask,
              op.output, batch.input_rows, batch.count, batch.output_rows);
          break;
#if NAS_BATCH_ALL_OPS
        case EXPERIMENTAL_BATCH_NORM:
          nas_row::rmsnorm<EXPERIMENTAL_MOE_H>(op.input, op.norm_weight, op.output,
              batch.input_rows, batch.output_rows, batch.count, op.epsilon);
          break;
        case EXPERIMENTAL_BATCH_TOPK:
          nas_row::topk<EXPERIMENTAL_MOE_EXPERTS, EXPERIMENTAL_MOE_TOP_K>(
              op.input, op.topk_weights, op.expert_ranks,
              batch.input_rows, batch.output_rows, batch.count);
          break;
        case EXPERIMENTAL_BATCH_EMBEDDING:
          nas_row::embedding<EXPERIMENTAL_MOE_H>(op.token_ids, op.embedding_table,
              op.output, batch.input_rows, batch.output_rows, batch.count);
          break;
        case EXPERIMENTAL_BATCH_ADD:
          nas_row::add<EXPERIMENTAL_MOE_H>(op.input, op.second_input, op.output,
              batch.input_rows, batch.output_rows, batch.count);
          break;
        case EXPERIMENTAL_BATCH_SILU:
          nas_row::silu<EXPERIMENTAL_MOE_I, EXPERIMENTAL_MOE_TOP_K>(
              op.input, op.output, batch.input_rows, batch.output_rows, batch.count);
          break;
        case EXPERIMENTAL_BATCH_WEIGHTED_SUM:
          nas_row::weighted_sum<EXPERIMENTAL_MOE_H, EXPERIMENTAL_MOE_TOP_K>(
              op.input, op.routing_weights, op.output,
              batch.input_rows, batch.output_rows, batch.count);
          break;
        case EXPERIMENTAL_BATCH_ROUTER:
          nas_moe_probe::dense_linear<EXPERIMENTAL_MOE_H, EXPERIMENTAL_MOE_EXPERTS>(
              op.weight_map, op.input, batch.routing, batch.mask,
              op.output, batch.input_rows, batch.count, batch.output_rows);
          break;
        case EXPERIMENTAL_BATCH_LM_HEAD:
          nas_moe_probe::dense_linear<EXPERIMENTAL_DENSE_LM_K, EXPERIMENTAL_DENSE_LM_N>(
              op.weight_map, op.input, batch.routing, batch.mask,
              op.output, batch.input_rows, batch.count, batch.output_rows);
          break;
        case EXPERIMENTAL_BATCH_ARGMAX:
          for (uint32_t m = 0; m < batch.count; ++m) {
            auto const &member = batch.members[m];
            // Every token retires normally. Only the last active token needs
            // to write the next ID. Rows stay fixed until retirement, so all
            // CTA threads take the same branch before touching any logits.
            uint32_t rows = request_slot_active_rows(config, member.slot);
            if (member.token + 1 != rows) continue;
            TaskId task_id = config.data_to_task_id[member.data_id];
#ifdef NAS_MOE_BRANCH_TRACE
            if (threadIdx.x == 0)
              ETRACE(93, member.epoch, task_id, member.data_id, worker,
                     experimental_moe_member_trace(config, batch, m));
#endif
            _execute_task(&config.all_tasks[task_id], config);
            __syncthreads();  // Finish reading reduction scratch before the next slot reuses it.
          }
          break;
        case EXPERIMENTAL_BATCH_ATTENTION:
          // Each call uses one slot's private cache and all its active tokens
          // for this KV head. All threads run the same calls in FIFO order.
          for (uint32_t m = 0; m < batch.count; ++m) {
            if (threadIdx.x == 0) {
              auto const &member = batch.members[m];
              task = config.all_tasks[config.data_to_task_id[member.data_id]];
              task.task_metadata.kv_idx = 0x8000u | member.branch;
              experimental_moe_trace_execution(config, batch, m, worker, true);
            }
            __syncthreads();  // Publish this member's TaskDesc to the CTA.
            _execute_task(&task, config);
            __syncthreads();  // Finish the head before reusing task and scratch.
            if (threadIdx.x == 0)
              experimental_moe_trace_execution(config, batch, m, worker, false);
          }
          break;
#endif
        default:
          require_request_slot_invariant(false);
      }
      __syncthreads();
      if (threadIdx.x == 0) {
#if NAS_SCHED_VIRTUAL_TIME
        auto &stamp = config.experimental_moe->finish_stamps[experimental_moe_batch_index(item)];
        stamp.finish_measured(service_start);
#endif
#ifdef NAS_LATENCY_DIAGNOSTIC
        auto probe_end = nas_probe::clock();
        unsigned int prefill_rows = 0;
        for (uint32_t m = 0; m < batch.count; ++m)
          if (request_slot_active_rows(config, batch.members[m].slot) > 1) ++prefill_rows;
        nas_probe::task(worker, probe_begin, probe_end, true, batch.op_id,
            batch.sequence, batch.count, prefill_rows, batch.expert_count,
            UINT32_MAX, UINT32_MAX, UINT32_MAX, batch.expert,
            experimental_moe_batch_index(item));
#endif
#ifdef NAS_COMPARE_TASK_TIMING
        if (task_timing_start != 0u) {
          unsigned long long done = compare_task_now();
          compare_async_task_finish(worker, batch, task_timing_start, done);
        }
#endif
        if (!attention) {
          for (uint32_t m = 0; m < batch.count; ++m)
            experimental_moe_trace_execution(config, batch, m, worker, false);
        }
        experimental_moe_delay_branch(config, batch, worker);
        ETRACE(74, batch.sequence, batch.op_id, DATA_INVALID_ID, worker, batch.expert);
#if NAS_SCHED_VIRTUAL_TIME
        auto &clock = config.experimental_moe->virtual_clock;
        auto target = stamp.target;
        while (!clock.target_reached(target)) __nanosleep(64);
#endif
        // Completion publication releases the worker's last access to this
        // generation; its slot in the descriptor pool may then be reused.
#if NAS_SCHED_VIRTUAL_TIME && defined(MIRAGE_END_TRACE)
#ifdef NAS_MOE_BRANCH_TRACE
        uint32_t op_id = batch.op_id;
#endif
        auto ring = resident_completion_ring(config, 0);
        auto ticket = ring.reserve_and_write(item);
        auto publication = experimental_moe_publish_stamped_completion(ring, ticket, clock, stamp);
#ifdef NAS_MOE_BRANCH_TRACE
        ETRACE_AT(publication.wall, 92, get_task_iteration_num(item), op_id, DATA_INVALID_ID,
                  worker, experimental_moe_batch_index(item));
#endif
#else
#if NAS_BATCH_ALL_OPS && defined(NAS_MOE_BRANCH_TRACE)
        ETRACE(92, batch.sequence, batch.op_id, DATA_INVALID_ID, worker,
               experimental_moe_batch_index(item));
#endif
        publish_completion_item(config, 0, static_cast<uint32_t>(item),
                                static_cast<uint32_t>(item >> 32));
#endif
      }
    } else {
      if (task.task_type == TASK_TERMINATE) return;
      DataId data = config.task_to_data_id[get_task_position_index(item)];
      uint32_t epoch = get_task_iteration_num(item);
      if (threadIdx.x == 0) {
        validate_request_slot_iteration(config, data, epoch);
        ETRACE(4, epoch, get_task_position_index(item), data, worker, 0);
      }
      __syncthreads();
#ifdef NAS_LATENCY_DIAGNOSTIC
      unsigned long long probe_begin = 0;
      if (threadIdx.x == 0) probe_begin = nas_probe::clock();
#endif
      _execute_task(&task, config);
      if (threadIdx.x == 0) ETRACE_DELAY(epoch, get_task_position_index(item), data, worker);
      __syncthreads();
      if (threadIdx.x == 0) {
#ifdef NAS_LATENCY_DIAGNOSTIC
        auto probe_end = nas_probe::clock();
        uint32_t slot = config.data_slot_ids[data];
        int rows = request_slot_active_rows(config, slot);
        nas_probe::task(worker, probe_begin, probe_end, false, data, epoch,
            rows, rows > 1 ? rows : 0, 0, slot,
            config.decode_slot_request_ids[slot], config.slot_token_position[slot],
            UINT32_MAX, data);
#endif
        ETRACE(5, epoch, get_task_position_index(item), data, worker, 0);
        publish_completion_item(config, 0, data, epoch);
      }
    }
    __syncthreads();
    cursor++;
  }
}

#ifdef NAS_INVESTIGATE_LOCKSTEP_RESTART
#include "lockstep_restart.cuh"
#endif

#if NAS_SCHED_VIRTUAL_TIME
// The finish stamp says which batches are due. The acquired ring item hands
// off their outputs. Workers can publish while the clock is frozen here.
__device__ __forceinline__ uint32_t experimental_moe_collect_due(
    ResidentRuntimeConfig const &config, nas_virtual_time::Sample cutoff,
    unsigned long long &completion_cursor) {
  auto &state = *config.experimental_moe;
  nas_virtual_time::close_wall_boundary(cutoff);  // Once for the whole scan.
  uint32_t due_count = 0;
  for (uint32_t index = 0; index < EXPERIMENTAL_MOE_POOL; ++index) {
    if (!state.batches[index].live) continue;
    auto finish = state.finish_stamps[index].read();
    if (finish != nas_virtual_time::unknown && finish <= cutoff.virt) ++due_count;
  }

  for (uint32_t received = 0; received < due_count; ++received) {
    while (completion_cursor >= experimental_moe_acquire(
               config.completion_queue_last_ready_data_id)) {
#ifdef NAS_VIRTUAL_TIME_WAIT_FOR_PUBLICATION
      NAS_VIRTUAL_TIME_WAIT_FOR_PUBLICATION();  // Fixture can release a held writer.
#endif
      __nanosleep(64);
    }
    CompletionItem item = ld_relaxed_gpu_u64(&config.completion_queues[0]
        [completion_cursor++ % config.per_completion_queue_len]);
    uint32_t index = experimental_moe_batch_index(item);
    uint32_t sequence = get_completion_iteration_num(item);
    require_request_slot_invariant(experimental_moe_item(item) && index < EXPERIMENTAL_MOE_POOL);
    auto const &batch = state.batches[index];
    auto finish = state.finish_stamps[index].target;
    require_request_slot_invariant(batch.live && batch.sequence == sequence && finish <= cutoff.virt);

    // Read the ring in publication order, retire in (finish, sequence) order.
    // The list is bounded by the descriptor pool (16 in the offline run).
    uint32_t pos = received;
    while (pos > 0) {
      auto previous = state.due_items[pos - 1];
      require_request_slot_invariant(previous != item);
      auto previous_finish = state.finish_stamps[experimental_moe_batch_index(previous)].target;
      if (previous_finish < finish ||
          (previous_finish == finish && get_completion_iteration_num(previous) < sequence)) {
        break;
      }
      state.due_items[pos] = previous;
      --pos;
    }
    state.due_items[pos] = item;
  }
  return due_count;
}

__device__ __forceinline__ void experimental_moe_inject_decision_delay() {
#ifdef NAS_SCHED_DECISION_DELAY_NS
  auto delay = static_cast<unsigned long long>(NAS_SCHED_DECISION_DELAY_NS);
  if (delay > 0) {
    auto start = experimental_moe_now();
    while (experimental_moe_now() - start < delay) __nanosleep(64);
  }
#endif
}

__device__ __forceinline__ void experimental_moe_resume_decision(
    ExperimentalMoeState &state, unsigned long long decision, unsigned long long next_deadline) {
  auto end = state.virtual_clock.resume();
  ETRACE_AT(end.wall, 95, decision, end.virt, next_deadline, -1, 0);
}
#endif

#if NAS_SELECTOR_FIFO
enum class SchedulerWake { idle, completion, control, deadline, host };

// Observe readiness only. Phase 1 takes its own completion snapshot and owns
// every dequeue, retirement, slot transition and FIFO append.
__device__ __forceinline__ SchedulerWake experimental_moe_wake_reason(
    ResidentRuntimeConfig const &config, unsigned long long completion_cursor,
    unsigned long long event_cursor, unsigned long long next_bin_deadline
#if defined(MODE_ONLINE_PINNED)
    , OnlineIdleState *online
#endif
    ) {
  if (completion_cursor < experimental_moe_acquire(config.completion_queue_last_ready_data_id))
    return SchedulerWake::completion;
  if (event_cursor < experimental_moe_acquire(config.sched_queue_last_ready_event_id))
    return SchedulerWake::control;

  bool need_clock = next_bin_deadline != EXPERIMENTAL_MOE_NO_DEADLINE;
#if defined(MODE_ONLINE_PINNED)
  need_clock |= online && online->retry_armed();
#endif
#if NAS_SCHED_VIRTUAL_TIME
  auto now = need_clock ? config.experimental_moe->virtual_clock.read().virt : 0ULL;
#else
  auto now = need_clock ? experimental_moe_now() : 0ULL;
#endif
  if (next_bin_deadline != EXPERIMENTAL_MOE_NO_DEADLINE && now >= next_bin_deadline)
    return SchedulerWake::deadline;
#if defined(MODE_ONLINE_PINNED)
  if (online && online_progress_possible(config, *online, now))
    return SchedulerWake::host;
#endif
  return SchedulerWake::idle;
}
#endif

__device__ __forceinline__ void execute_scheduler_experimental_moe(
    ResidentRuntimeConfig config) {
  if (threadIdx.x != 0) return;
  require_request_slot_invariant(blockIdx.x == 0 && config.num_local_schedulers == 1);
  NAS_SCHED_TRACE_INIT();
  NasMoeOccupancy occupancy(config.num_request_slots, config.num_contexts);
  size_t worker_positions[MAX_WORKER_PER_SCHEDULER] = {};
  unsigned long long completion_cursor = 0u, event_cursor = 0u;
  unsigned long long next_bin_deadline = EXPERIMENTAL_MOE_NO_DEADLINE;
  int next_worker = 0;
#if NAS_SCHED_VIRTUAL_TIME
  unsigned long long decision = 0;
#endif
#ifdef NAS_MOE_WAKE_STATS_ADDRESS
  NasSchedulerWakeStats wake_stats;
#endif
#if defined(MODE_ONLINE_PINNED)
  bool online_stopping = false; // Publish shutdown once, then consume it normally.
  OnlineIdleState *watch_host = nullptr; // FIFO bootstrap enables the idle host probe.
#if NAS_SELECTOR_FIFO
  OnlineIdleState online_idle{};
#endif
#endif
#ifdef NAS_INVESTIGATE_LOCKSTEP_RESTART
  // A local held[] array raises the scheduler launch's local-memory demand.
  // Persistent workers are already running when that launch is submitted.
  // Keep this single-owner state in the scheduler CTA's shared memory instead.
  __shared__ NasInvestigationLockstepRestart lockstep;
  lockstep.initialize();
#endif
  while (true) {
#if NAS_SELECTOR_FIFO
    auto wake = experimental_moe_wake_reason(config, completion_cursor, event_cursor,
        next_bin_deadline
#if defined(MODE_ONLINE_PINNED)
        , online_stopping ? nullptr : watch_host
#endif
        );
#ifdef NAS_MOE_WAKE_STATS_ADDRESS
    ++wake_stats.probes[static_cast<unsigned>(wake)];
#endif
    if (wake == SchedulerWake::idle) {
#ifdef NAS_SCHED_IDLE_PROBE
      NAS_SCHED_IDLE_PROBE(); // Test fixture can release a held producer here.
#endif
      __nanosleep(10);
      continue;
    }
#ifdef NAS_MOE_WAKE_STATS_ADDRESS
    ++wake_stats.decisions;
#endif
#endif
    // Phase 1. Freeze once, then account for every completion due on or before
    // this cutoff, including a worker still publishing at a bin's deadline.
#if NAS_SCHED_VIRTUAL_TIME
    auto &clock = config.experimental_moe->virtual_clock;
    auto cutoff = (++decision == 1) ? clock.bootstrap() : clock.pause();
    auto const decision_now = cutoff.virt;
    ETRACE_AT(cutoff.wall, 94, decision, cutoff.virt, next_bin_deadline,
              static_cast<int>(wake), 0);
#endif
    NAS_SCHED_TRACE_LOOP();
    bool progress = false;
    NAS_SCHED_TRACE_BEGIN(poll_completion);
#if NAS_SCHED_VIRTUAL_TIME
    auto completion_count = experimental_moe_collect_due(config, cutoff, completion_cursor);
#else
    // Wall-time mode drains the ring prefix published at entry.
    auto completion_end = experimental_moe_acquire(&config.completion_queue_last_ready_data_id[0]);
    auto const decision_now = experimental_moe_now();
#ifdef NAS_INVESTIGATE_COMPLETION_BUDGET
    // Optional capped drain for measurement comparisons. Normal runs drain the full prefix.
    static_assert(NAS_INVESTIGATE_COMPLETION_BUDGET > 0 && NAS_INVESTIGATE_COMPLETION_BUDGET <= 64);
    if (completion_end - completion_cursor > NAS_INVESTIGATE_COMPLETION_BUDGET)
      completion_end = completion_cursor + NAS_INVESTIGATE_COMPLETION_BUDGET;
#endif
    auto completion_count = completion_end - completion_cursor;
#endif
    NAS_SCHED_TRACE_END(poll_completion, NAS_SCHED_POLL_COMPLETION,
                        completion_count != 0, DATA_INVALID_ID, 0, 0);
    for (unsigned long long i = 0; i < completion_count; ++i) {
      NAS_SCHED_TRACE_BEGIN(handle_completion);
#if NAS_SCHED_VIRTUAL_TIME
      CompletionItem item = config.experimental_moe->due_items[i];
#else
      CompletionItem item = ld_relaxed_gpu_u64(&config.completion_queues[0]
          [completion_cursor++ % config.per_completion_queue_len]);
#endif
      bool batch_completion = experimental_moe_item(item);
#ifdef NAS_LATENCY_DIAGNOSTIC
      auto *probe_record = nas_probe::completion(batch_completion,
          batch_completion ? experimental_moe_batch_index(item)
                           : get_completion_data_id(item));
#endif
      if (batch_completion) {
        auto &batch = experimental_moe_batch(config, item);
        auto &state = *config.experimental_moe;
        auto const &op = state.operators[batch.op_id];
#if NAS_SCHED_VIRTUAL_TIME && defined(MIRAGE_END_TRACE)
        // The ring acquire covers the worker's timing record as well as its output.
        auto const &stamp = state.finish_stamps[experimental_moe_batch_index(item)];
        ETRACE(96, batch.sequence, stamp.issue, stamp.start, stamp.worker, stamp.target);
        ETRACE(97, batch.sequence, stamp.service, stamp.publication, stamp.worker, decision_now);
#endif
        for (uint32_t m = 0; m < batch.count; ++m) {
          auto const &member = batch.members[m];
          require_request_slot_invariant(member.slot < EXPERIMENTAL_MOE_STATE_SLOTS);
          uint32_t member_rows = experimental_moe_member_rows(
              op.kind, request_slot_active_rows(config, member.slot));
          require_request_slot_invariant(member.token < member_rows && member.branch < op.num_branches &&
              config.data_slot_ids[member.data_id] == member.slot &&
              state.data_to_op_id[member.data_id] == static_cast<int32_t>(batch.op_id));
          validate_request_slot_iteration(config, member.data_id, member.epoch);
          auto const &row = state.pending[member.slot];
          uint32_t bit = 1u << (member.token * EXPERIMENTAL_MOE_MEMBER_BRANCHES + member.branch);
          require_request_slot_invariant((row.pending_mask & bit) == 0u &&
              row.data_id == member.data_id &&
              row.epoch == member.epoch && row.op_id == batch.op_id &&
              state.active_data[member.slot] == member.data_id &&
              state.remaining_branches[member.slot] > 0u &&
              state.remaining_branches[member.slot] <= member_rows * op.num_branches);
          // The completion queue was acquired above: this decrement follows
          // physical completion and visibility of this worker item's writes.
          // Only this scheduler owns the counter, so no atomic is needed.
          uint32_t remaining = --state.remaining_branches[member.slot];
#ifdef NAS_MOE_BRANCH_TRACE
          uint32_t extra = experimental_moe_branch_trace_extra(
              member.token * EXPERIMENTAL_MOE_MEMBER_BRANCHES + member.branch,
              remaining, batch.op_id, row.experts[member.token][member.branch]);
          ETRACE(83, member.epoch, config.data_to_task_id[member.data_id],
                 member.data_id, -1, extra);
#endif
          if (remaining != 0u) continue;
          // Release the optional owner guard BEFORE logical fanout. That fanout
          // can immediately activate the next batched operation in this slot.
          state.active_data[member.slot] = DATA_INVALID_ID;
#ifdef NAS_MOE_BRANCH_TRACE
          ETRACE(84, member.epoch, config.data_to_task_id[member.data_id],
                 member.data_id, -1, extra);
#endif
          NAS_SCHED_TRACE_BEGIN(complete_logical);
          experimental_moe_complete_logical(config, member.data_id, member.epoch, decision_now,
                                            next_worker, worker_positions, occupancy
#ifdef NAS_INVESTIGATE_ALL_ROWS_COUNTER
                                            , lockstep.ready_count, lockstep.epoch
#endif
                                            );
          NAS_SCHED_TRACE_END(complete_logical, NAS_SCHED_COMPLETE_LOGICAL, 0,
                             member.data_id, member.epoch, batch.sequence);
        }
        // The single worker completion covers every member in this descriptor.
        // A slot can still have heads in another descriptor; its own join above
        // guards W_O while this pool entry becomes available immediately.
        ETRACE(75, batch.sequence, batch.op_id, DATA_INVALID_ID, -1, batch.count);
#ifdef NAS_DENSE_PROMPT_STATS_ADDRESS
        dense_prompt_probe::retired(batch.op_id, experimental_moe_batch_index(item));
#endif
        batch.live = 0u;
        require_request_slot_invariant(state.in_flight > 0u);
        state.in_flight--;
        occupancy.retire(op.kind, batch.count);
      } else {
        NAS_SCHED_TRACE_BEGIN(complete_logical);
        experimental_moe_complete_logical(config, get_completion_data_id(item),
            get_completion_iteration_num(item), decision_now, next_worker, worker_positions, occupancy
#ifdef NAS_INVESTIGATE_ALL_ROWS_COUNTER
            , lockstep.ready_count, lockstep.epoch
#endif
            );
        NAS_SCHED_TRACE_END(complete_logical, NAS_SCHED_COMPLETE_LOGICAL, 0,
                           get_completion_data_id(item),
                           get_completion_iteration_num(item), 0);
      }
#ifdef NAS_LATENCY_DIAGNOSTIC
      nas_probe::retire(probe_record);
#endif
      NAS_SCHED_TRACE_END(handle_completion, NAS_SCHED_HANDLE_COMPLETION,
                         batch_completion,
                         batch_completion ? DATA_INVALID_ID : get_completion_data_id(item),
                         batch_completion ? 0 : get_completion_iteration_num(item),
                         batch_completion ? get_completion_iteration_num(item) : 0);
      progress = true;
    }
    // A completion can post a restart, which can post a root-dispatch event.
    // Consume those controls before selecting any bins.
#if defined(MODE_ONLINE_PINNED)
    bool online_polled = false;
#endif
    while (true) {
      NAS_SCHED_TRACE_BEGIN(poll_control);
      bool control_ready = event_cursor <
          experimental_moe_acquire(&config.sched_queue_last_ready_event_id[0]);
      NAS_SCHED_TRACE_END(poll_control, NAS_SCHED_POLL_CONTROL,
                          control_ready, DATA_INVALID_ID, 0, 0);
      if (!control_ready) {
#if defined(MODE_ONLINE_PINNED)
        // Poll once even if every slot is idle. Admission may post new controls.
        if (!online_polled) {
          online_polled = true;
          if (poll_online_requests(config, online_stopping, watch_host)) {
            progress = true;
            continue;
          }
        }
#endif
        break;
      }
      NAS_SCHED_TRACE_BEGIN(handle_control);
      EventId event = ld_relaxed_gpu_u64(&config.sched_queues[0]
          [event_cursor++ % config.per_sched_queue_len]);
      if (event == 0u) {
#ifdef NAS_INVESTIGATE_LOCKSTEP_RESTART
        lockstep.finish(config);
#endif
        require_request_slot_invariant(*config.active_request_slot_count == 0u &&
                                       config.experimental_moe->in_flight == 0u);
#if NAS_SELECTOR_FIFO
        require_request_slot_invariant(config.experimental_moe->fifo.active_count == 0u);
#endif
        for (uint32_t slot = 0; slot < EXPERIMENTAL_MOE_STATE_SLOTS; slot++) {
          require_request_slot_invariant(
              config.experimental_moe->remaining_branches[slot] == 0u &&
              config.experimental_moe->active_data[slot] == DATA_INVALID_ID);
          require_request_slot_invariant(
              config.experimental_moe->pending[slot].pending_mask == 0u);
        }
#if NAS_SCHED_VIRTUAL_TIME
        experimental_moe_inject_decision_delay();
#endif
        for (int worker = 0; worker < config.num_workers; worker++)
          enqueue_worker_item(config, worker, &worker_positions[worker], 0u);
        NAS_SCHED_TRACE_END(handle_control, NAS_SCHED_HANDLE_CONTROL, 1, event, 0, 0);
        occupancy.finish();
#ifdef NAS_MOE_WAKE_STATS_ADDRESS
        wake_stats.finish();
#endif
        NAS_SCHED_TRACE_FINISH();
#ifdef NAS_LATENCY_PROBE
        nas_probe::finish();
#endif
#if NAS_SCHED_VIRTUAL_TIME
        experimental_moe_resume_decision(*config.experimental_moe, decision, next_bin_deadline);
#endif
        return;
      }
#ifdef NAS_INVESTIGATE_LOCKSTEP_RESTART
      require_request_slot_invariant(lockstep.handle(config, event, worker_positions, occupancy));
#else
      require_request_slot_invariant(handle_slot_restart_event(
          config, event, 0, 0, config.num_workers, worker_positions
#if NAS_BATCH_ALL_OPS
          , &occupancy, decision_now
#endif
          ));
#endif
#if defined(MODE_ONLINE_PINNED) && NAS_SELECTOR_FIFO
      if (event == static_cast<EventId>(config.end_event_index)) watch_host = &online_idle;
#endif
#ifndef NAS_INVESTIGATE_LOCKSTEP_RESTART
      bool bootstrap = event == static_cast<EventId>(config.end_event_index);
      bool completed_slot = is_slot_control_item(event) &&
          (static_cast<uint32_t>(event) & SLOT_DISPATCH_TAG) == 0u;
      if (bootstrap || completed_slot) {
        occupancy.control(*config.active_request_slot_count,
                          *config.next_request_id, bootstrap);
      }
#endif
      NAS_SCHED_TRACE_END(handle_control, NAS_SCHED_HANDLE_CONTROL, 0,
                         event, event >> 32, 0);
      progress = true;
    }

    // Phase 2. Reserve each winner in the real pool. Only this controller can
    // retire descriptors, so even a fast worker cannot free one mid-decision.
    auto &state = *config.experimental_moe;
    uint32_t prepared_count = 0;
    while (true) {
      NAS_SCHED_TRACE_BEGIN(dispatch);
#ifdef NAS_MOE_WAKE_STATS_ADDRESS
      // A full pool returns from prepare_batch before it calls the selector.
      wake_stats.fifo_scans += state.in_flight < EXPERIMENTAL_MOE_POOL;
#endif
      int index = experimental_moe_prepare_batch(config, decision_now, next_worker, occupancy,
                                                next_bin_deadline
#ifdef NAS_INVESTIGATE_ALL_ROWS
                                                 , lockstep.open_ops, lockstep.epoch
#endif
#ifdef NAS_INVESTIGATE_ALL_ROWS_COUNTER
                                                 , lockstep.ready_count
#endif
                                                 );
      NAS_SCHED_PREPARE_END(dispatch, index, state);
      if (index < 0) break;
      state.prepared_dispatches[prepared_count++] = {
          static_cast<uint32_t>(index), static_cast<uint32_t>(next_worker)};
      next_worker = (next_worker + 1) % config.num_workers;
    }

    // Phase 3. Publish in selection order. A worker may receive several items.
#if NAS_SCHED_VIRTUAL_TIME
    experimental_moe_inject_decision_delay();
#endif
    for (uint32_t i = 0; i < prepared_count; ++i) {
      auto const &entry = state.prepared_dispatches[i];
      NAS_SCHED_TRACE_BEGIN(publication);
      experimental_moe_publish_batch(config, entry, worker_positions);
      NAS_SCHED_PUBLISH_END(publication, entry, state);
    }
#if NAS_SCHED_VIRTUAL_TIME
    experimental_moe_resume_decision(state, decision, next_bin_deadline);
#endif
#ifdef NAS_MOE_WAKE_STATS_ADDRESS
    wake_stats.published += prepared_count;
#endif
    progress = progress || prepared_count != 0;
    if (!progress) {
      NAS_SCHED_TRACE_BEGIN(backoff);
      __nanosleep(10);
      NAS_SCHED_TRACE_END(backoff, NAS_SCHED_BACKOFF, 0, DATA_INVALID_ID, 0, 0);
    }
  }
}
