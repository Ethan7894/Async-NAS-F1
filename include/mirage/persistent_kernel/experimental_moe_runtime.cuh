#pragma once

// Explicitly experimental fixed-shape adapter, compiled only on request. The
// ordinary resident paths below this include remain the default implementation.
#include "fixed_moe_adapter.cuh"
#if NAS_BATCH_ALL_OPS
#include "fixed_row_adapter.cuh"
#endif
#include "experimental_moe_scheduler_trace.cuh"
#if defined(NAS_INVESTIGATE_ALL_ROWS_TEST_ONLY) && !defined(NAS_INVESTIGATE_LOCKSTEP_RESTART_TEST_ONLY)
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

// Trace timestamps share the GPU wall clock even when the policy uses virtual time. //Trace only, not functionality.
__device__ __forceinline__ unsigned long long experimental_moe_decision_wall_DIAGNOSTIC_ONLY(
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

// ============================================================================
// Essentially just this
// return config.experimental_moe->batches[experimental_moe_batch_index(item)]; ==
// return config.experimental_moe->batches[static_cast<uint32_t>(item) & ~EXPERIMENTAL_MOE_ITEM_TAG];
// ============================================================================
//TODO 12/22: it seems like our system when using all binned operations moves away from using
// taskID, we simply do not use epoch|0|task index, we instead use batch sequence 1
// descriptor index. But that raises the concern that we lose compatibility and might first
// need to get more clarity on what I need to implement
__device__ __forceinline__ ExperimentalMoeBatch &experimental_moe_batch(
    ResidentRuntimeConfig const &config, TaskId item) {
  uint32_t index = experimental_moe_batch_index(item);
  require_request_slot_invariant_DIAGNOSTIC_ONLY(index < EXPERIMENTAL_MOE_POOL);
  ExperimentalMoeBatch &batch = config.experimental_moe->batches[index];
  require_request_slot_invariant_DIAGNOSTIC_ONLY(
      batch.live == 1u &&
      batch.sequence == static_cast<uint32_t>(item >> 32) && batch.count > 0u &&
      batch.count <= EXPERIMENTAL_MOE_BATCH_CAPACITY &&
      batch.op_id < EXPERIMENTAL_BATCH_OPERATORS);
  auto const &op = config.experimental_moe->operators[batch.op_id];
  require_request_slot_invariant_DIAGNOSTIC_ONLY(
      op.present && op.enabled && batch.expert < op.num_experts &&
      batch.mask[0] == static_cast<int32_t>(batch.expert) &&
      batch.mask[op.num_experts] == 1);
  return batch;
}

// Optional branch records use the existing trace wire format. The extra word
// uses the legacy byte fields without NAS_BATCH_ALL_OPS. The all-family mode
// uses version 2 below, with 11 bits for op_id. Member is token*storage_stride
// + branch: expert rank for MoE, KV head for attention, zero for row operations.
// Events are:
// 80 ready, 81 dispatch, 82 computed, 83 acquired/countdown, 84 logical join,
// 85 test hold begins, 86 test hold ends, 87 execution starts.
// In all-family traces, 80 also carries active chunk rows in its upper word.
// Event 92 marks a worker's one completion publication for the descriptor.
// Event 93 marks the last active token's call to the native argmax reduction.
// Only event 83 counts a
// member: event 82 precedes completion publication and cannot release consumers.
__device__ __forceinline__ uint32_t experimental_moe_branch_trace_extra_DIAGNOSTIC_ONLY(
    uint32_t member, uint32_t remaining, uint32_t op_id, uint32_t expert) {
#if NAS_BATCH_ALL_OPS
  // Version 2: member[0:4], remaining[5:10], op[11:21], expert[22:29].
  // 48 layers have more than 256 families; never truncate their operation IDs.
  return member | (remaining << 5) | (op_id << 11) | (expert << 22);
#else
  return member | (remaining << 8) | (op_id << 16) | (expert << 24);
#endif
}

#ifdef NAS_MOE_BRANCH_TRACE_DIAGNOSTIC_ONLY
__device__ __forceinline__ uint32_t experimental_moe_member_trace_DIAGNOSTIC_ONLY(
    ResidentRuntimeConfig const &config, ExperimentalMoeBatch const &batch, uint32_t m) {
  auto const &member_DIAGNOSTIC_ONLY = batch.members[m];
  auto const &op_DIAGNOSTIC_ONLY = config.experimental_moe->operators[batch.op_id];
  uint32_t rows_DIAGNOSTIC_ONLY = experimental_moe_member_rows(
      op_DIAGNOSTIC_ONLY.kind, request_slot_active_rows(config, member_DIAGNOSTIC_ONLY.slot));
  return experimental_moe_branch_trace_extra_DIAGNOSTIC_ONLY(
      member_DIAGNOSTIC_ONLY.token * EXPERIMENTAL_MOE_MEMBER_BRANCHES + member_DIAGNOSTIC_ONLY.branch,
      rows_DIAGNOSTIC_ONLY * op_DIAGNOSTIC_ONLY.num_branches, batch.op_id, batch.expert);
}
#endif

// Native attention calls have distinct intervals within one worker item.
// Other row adapters execute their members in a common physical call.
__device__ __forceinline__ void experimental_moe_trace_execution_DIAGNOSTIC_ONLY(
    ResidentRuntimeConfig const &config, ExperimentalMoeBatch const &batch,
    uint32_t m, int worker, bool start) {
#ifdef MIRAGE_END_TRACE
  auto const &member_DIAGNOSTIC_ONLY = batch.members[m];
  TaskId task_id_DIAGNOSTIC_ONLY = config.data_to_task_id[member_DIAGNOSTIC_ONLY.data_id];
  ETRACE(start ? 4 : 5, member_DIAGNOSTIC_ONLY.epoch, task_id_DIAGNOSTIC_ONLY,
      member_DIAGNOSTIC_ONLY.data_id, worker, batch.sequence);
#ifdef NAS_MOE_BRANCH_TRACE_DIAGNOSTIC_ONLY
  ETRACE(start ? 87 : 82, member_DIAGNOSTIC_ONLY.epoch, task_id_DIAGNOSTIC_ONLY,
      member_DIAGNOSTIC_ONLY.data_id, worker,
      experimental_moe_member_trace_DIAGNOSTIC_ONLY(config, batch, m));
#endif
#endif
}

#ifndef NAS_MOE_DELAY_BRANCH_NS_TEST_ONLY
#define NAS_MOE_DELAY_BRANCH_NS_TEST_ONLY 0
#endif
static_assert(
    NAS_MOE_DELAY_BRANCH_NS_TEST_ONLY >= 0 && NAS_MOE_DELAY_BRANCH_NS_TEST_ONLY <= 1000000000ULL,
    "The test-only branch hold must be finite and at most one second");
#if NAS_MOE_DELAY_BRANCH_NS_TEST_ONLY > 0
#ifndef NAS_MOE_DELAY_SLOT_TEST_ONLY
#define NAS_MOE_DELAY_SLOT_TEST_ONLY 0
#endif
#ifndef NAS_MOE_DELAY_TOKEN_TEST_ONLY
#define NAS_MOE_DELAY_TOKEN_TEST_ONLY 0
#endif
#ifndef NAS_MOE_DELAY_BRANCH_TEST_ONLY
#define NAS_MOE_DELAY_BRANCH_TEST_ONLY (NAS_MOE_TOP_K > 1 ? 1 : 0)
#endif
#ifndef NAS_MOE_DELAY_KIND_TEST_ONLY
#define NAS_MOE_DELAY_KIND_TEST_ONLY 0
#endif
#ifndef NAS_MOE_DELAY_EPOCH_TEST_ONLY
#define NAS_MOE_DELAY_EPOCH_TEST_ONLY 1
#endif
static_assert(
    NAS_MOE_DELAY_SLOT_TEST_ONLY >= 0 && NAS_MOE_DELAY_SLOT_TEST_ONLY < EXPERIMENTAL_MOE_STATE_SLOTS &&
        NAS_MOE_DELAY_TOKEN_TEST_ONLY >= 0 &&
        NAS_MOE_DELAY_TOKEN_TEST_ONLY < EXPERIMENTAL_MOE_CHUNK_ROWS &&
        NAS_MOE_DELAY_BRANCH_TEST_ONLY >= 0 &&
        NAS_MOE_DELAY_BRANCH_TEST_ONLY < EXPERIMENTAL_MOE_MEMBER_BRANCHES &&
        NAS_MOE_DELAY_KIND_TEST_ONLY >= 0 && NAS_MOE_DELAY_KIND_TEST_ONLY < EXPERIMENTAL_BATCH_KINDS &&
        NAS_MOE_DELAY_EPOCH_TEST_ONLY > 0 &&
        (NAS_MOE_DELAY_KIND_TEST_ONLY < EXPERIMENTAL_BATCH_QKV ||
            NAS_MOE_DELAY_KIND_TEST_ONLY == EXPERIMENTAL_BATCH_ATTENTION ||
            NAS_MOE_DELAY_BRANCH_TEST_ONLY == 0),
    "The test-only member hold needs valid slot, token, branch, kind, and epoch");
#endif

// Called by worker thread zero after compute and its CTA barrier. Completion is
// descriptor-sized, so selecting one member holds its containing descriptor.
// Other workers and the scheduler continue; no unbounded test-only wait exists.
__device__ __forceinline__ void experimental_moe_delay_branch_TEST_ONLY(
    ResidentRuntimeConfig const &config, ExperimentalMoeBatch const &batch,
    int worker) {
#if NAS_MOE_DELAY_BRANCH_NS_TEST_ONLY > 0
  auto const &op_TEST_ONLY = config.experimental_moe->operators[batch.op_id];
  if (op_TEST_ONLY.kind != NAS_MOE_DELAY_KIND_TEST_ONLY) return;
  for (uint32_t m_TEST_ONLY = 0; m_TEST_ONLY < batch.count; ++m_TEST_ONLY) {
    auto const &member_TEST_ONLY = batch.members[m_TEST_ONLY];
    if (member_TEST_ONLY.slot != NAS_MOE_DELAY_SLOT_TEST_ONLY ||
        member_TEST_ONLY.token != NAS_MOE_DELAY_TOKEN_TEST_ONLY ||
        member_TEST_ONLY.branch != NAS_MOE_DELAY_BRANCH_TEST_ONLY ||
        member_TEST_ONLY.epoch != NAS_MOE_DELAY_EPOCH_TEST_ONLY)
      continue;
#ifdef NAS_MOE_BRANCH_TRACE_DIAGNOSTIC_ONLY
    uint32_t extra_DIAGNOSTIC_ONLY =
        experimental_moe_member_trace_DIAGNOSTIC_ONLY(config, batch, m_TEST_ONLY);
    ETRACE(85, member_TEST_ONLY.epoch, config.data_to_task_id[member_TEST_ONLY.data_id],
           member_TEST_ONLY.data_id, worker, extra_DIAGNOSTIC_ONLY);
#endif
    unsigned long long start_TEST_ONLY = experimental_moe_now();
    while (experimental_moe_now() - start_TEST_ONLY < NAS_MOE_DELAY_BRANCH_NS_TEST_ONLY)
      __nanosleep(1000);
#ifdef NAS_MOE_BRANCH_TRACE_DIAGNOSTIC_ONLY
    ETRACE(86, member_TEST_ONLY.epoch, config.data_to_task_id[member_TEST_ONLY.data_id],
           member_TEST_ONLY.data_id, worker, extra_DIAGNOSTIC_ONLY);
#endif
    break;
  }
#endif
}

// All metadata writes in this helper belong to the single scheduler. A pending
// bit expresses undispatched work; an immutable descriptor tracks dispatched work.
// ============================================================================
// Updates/advances Slot Metadata and Appends Rows/Entries to Bins
// ============================================================================
__device__ __forceinline__ void experimental_moe_ready(
    ResidentRuntimeConfig const &config, DataId data, uint32_t epoch, unsigned long long decision_now,
    int &next_worker, size_t *worker_positions, NasMoeOccupancy_DIAGNOSTIC_ONLY &occupancy_DIAGNOSTIC_ONLY
#ifdef NAS_INVESTIGATE_ALL_ROWS_COUNTER_TEST_ONLY
    ,
    uint32_t (&ready_count_TEST_ONLY)[EXPERIMENTAL_BATCH_OPERATORS], uint32_t cohort_epoch_TEST_ONLY
#endif
) {
  validate_request_slot_iteration(config, data, epoch);
  TaskId task = config.data_to_task_id[data];
  ExperimentalMoeState &state = *config.experimental_moe;
  int32_t op_id = state.data_to_op_id[data];
  require_request_slot_invariant_DIAGNOSTIC_ONLY(
      op_id == -1 ||
      (op_id >= 0 && static_cast<uint32_t>(op_id) < EXPERIMENTAL_BATCH_OPERATORS));

  //the path for non binned tasks, we just enqueue to worker
  if (op_id < 0 || !state.operators[op_id].enabled) {
    // Marked QKV/W_O nodes retain ordinary dense CUDA bodies. Disabling a bin
    // changes physical dispatch only; the native dependencies remain identical.
    require_request_slot_invariant_DIAGNOSTIC_ONLY(worker_positions != nullptr);
    enqueue_worker_item(config, next_worker, &worker_positions[next_worker],
                        compute_task_id(epoch, task));
    next_worker = (next_worker + 1) % config.num_workers;
    return;
  }
  uint32_t slot = config.data_slot_ids[data];
  require_request_slot_invariant_DIAGNOSTIC_ONLY(slot < EXPERIMENTAL_MOE_STATE_SLOTS);
  uint32_t const active_rows = request_slot_active_rows(config, slot); //can be anything from 1 to EXPERIMENTAL_MOE_CHUNK_ROWS
  auto const &op = state.operators[op_id];
  require_request_slot_invariant_DIAGNOSTIC_ONLY(
      op.present && op.kind < EXPERIMENTAL_BATCH_KINDS &&
      op.num_branches >= 1u && op.num_branches <= EXPERIMENTAL_MOE_MEMBER_BRANCHES);
  bool moe = experimental_moe_is_expert_projection(op.kind);
  bool attention = op.kind == EXPERIMENTAL_BATCH_ATTENTION;
  uint32_t const member_rows = experimental_moe_member_rows(op.kind, active_rows); // can be
  require_request_slot_invariant_DIAGNOSTIC_ONLY(
      moe ? op.num_branches == EXPERIMENTAL_MOE_TOP_K
      : (attention || op.num_branches == 1u));
  // One unfinished batched logical operation owns this slot. active_data is an
  // optional guard; remaining_branches counts token/branch members and needs
  // no worker atomics. Dense contributes one member per token, MoE contributes
  // top-k per token, and attention contributes one per KV head for the chunk.
  auto &pending = state.pending[slot];
  require_request_slot_invariant_DIAGNOSTIC_ONLY(
      state.remaining_branches[slot] == 0u &&
      state.active_data[slot] == DATA_INVALID_ID && pending.pending_mask == 0u);
#ifdef NAS_INVESTIGATE_ALL_ROWS_COUNTER_TEST_ONLY
  require_request_slot_invariant_DIAGNOSTIC_ONLY(
      epoch == cohort_epoch_TEST_ONLY && cohort_epoch_TEST_ONLY != 0u &&
      ready_count_TEST_ONLY[op_id] < EXPERIMENTAL_MOE_STATE_SLOTS);
#endif
  uint32_t experts[EXPERIMENTAL_MOE_CHUNK_ROWS][EXPERIMENTAL_MOE_MEMBER_BRANCHES]; //TODO, our experts scale with EXPERIMENTAL_MOE_MEMBER_BRANCHES even though not all operations have branches and not we are not always doing prefill
  for (uint32_t token = 0; token < member_rows; ++token) {
    for (uint32_t branch = 0; branch < op.num_branches; ++branch) {
      experts[token][branch] = UINT32_MAX;
    }
    if (moe) {
      require_request_slot_invariant_DIAGNOSTIC_ONLY(
          op.routing != nullptr &&
          op.num_experts == EXPERIMENTAL_MOE_EXPERTS);
      // Each token has its own one-based ranks. Require every branch exactly
      // once; all tokens still belong to this single logical DataId/epoch.
      // TODO: Expose selected_experts[S*P,R] from top-k to avoid scanning E
      // experts here. That changes routing transport, not this completion join.
      uint32_t token_row = slot * EXPERIMENTAL_MOE_CHUNK_ROWS + token;
      for (uint32_t expert = 0; expert < op.num_experts; ++expert) {
        int rank = op.routing[token_row * op.num_experts + expert];
        require_request_slot_invariant_DIAGNOSTIC_ONLY(
            rank >= 0 &&
            static_cast<uint32_t>(rank) <= op.num_branches);
        if (rank == 0) continue;
        uint32_t branch = static_cast<uint32_t>(rank - 1);
        require_request_slot_invariant_DIAGNOSTIC_ONLY(experts[token][branch] == UINT32_MAX);
        experts[token][branch] = expert;
      }
    } else {
      // A head uses token zero as its chunk base. All heads of this attention
      // operation enter the same expert-zero FIFO, including different slots.
      require_request_slot_invariant_DIAGNOSTIC_ONLY(op.num_experts == 1u);
      for (uint32_t branch = 0; branch < op.num_branches; ++branch)
        experts[token][branch] = 0u; //TODO: cannot remove this part because we need it to generate FIFO keys, this might need to be revisted in the futre
    }
    for (uint32_t branch = 0; branch < op.num_branches; ++branch)
      require_request_slot_invariant_DIAGNOSTIC_ONLY(experts[token][branch] != UINT32_MAX);
  }

  // Validate every route first, then establish the full logical join before
  // publishing any member. A descriptor may retire while other members run.
  uint32_t const members = member_rows * op.num_branches;
// ----------------------------------------------------------------------------
// begin of:  copies data into pending slot state, and appends rows/entries inside the slot to bins
// ----------------------------------------------------------------------------
  state.active_data[slot] = data;
  state.remaining_branches[slot] = members;
  pending.data_id = data;
  pending.epoch = epoch;
  pending.op_id = static_cast<uint32_t>(op_id);
  pending.ready_ns = decision_now;
#ifdef NAS_SELECTOR_BREAKDOWN_DIAGNOSTIC_ONLY
  auto membership_begin_DIAGNOSTIC_ONLY = nas_probe::clock_DIAGNOSTIC_ONLY();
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
      occupancy_DIAGNOSTIC_ONLY.ready_DIAGNOSTIC_ONLY(op.kind); //TODO: verify what is is, it is not the first time I got confused by it
      // All members share logical readiness. Physical completion order is free.
      ETRACE_AT(experimental_moe_decision_wall_DIAGNOSTIC_ONLY(config, decision_now), 70,
                epoch, task, data, -1, (op_id << 16) | expert);
#ifdef NAS_MOE_BRANCH_TRACE_DIAGNOSTIC_ONLY
      uint64_t trace_member_DIAGNOSTIC_ONLY = experimental_moe_branch_trace_extra_DIAGNOSTIC_ONLY(
          token * EXPERIMENTAL_MOE_MEMBER_BRANCHES + branch, members, op_id, expert);
#if NAS_BATCH_ALL_OPS
      trace_member_DIAGNOSTIC_ONLY |= uint64_t(active_rows) << 32;
#endif
      // The branch trace records the physical admission after its predecessor.
      ETRACE(80, epoch, task, data, -1, trace_member_DIAGNOSTIC_ONLY);
#endif
    }
  }
// ----------------------------------------------------------------------------
// end of:  copies data into pending slot state, and appends rows/entries inside the slot to bins
// ----------------------------------------------------------------------------
#ifdef NAS_SELECTOR_BREAKDOWN_DIAGNOSTIC_ONLY
  nas_probe::membership_DIAGNOSTIC_ONLY(
      0u, membership_begin_DIAGNOSTIC_ONLY, nas_probe::clock_DIAGNOSTIC_ONLY(), members);
#endif
#ifdef NAS_INVESTIGATE_ALL_ROWS_COUNTER_TEST_ONLY
  // This counts logical arrivals in the top-1 cohort, not undispatched rows.
  ++ready_count_TEST_ONLY[op_id];
#endif
}

// Scalar version of the scheduler's logical completion path. Batch members and
// ordinary tasks use exactly this function; it contains no block-wide barrier.
// ============================================================================
// Checks all sucessors of dataID that got completion and see if all dpendencies arrived.
// Calls experimental_moe_ready to enqueue sucessor data IDs to bins if all dependies met
// ============================================================================
__device__ __forceinline__ void experimental_moe_complete_logical(
    ResidentRuntimeConfig const &config, DataId data, uint32_t epoch, unsigned long long decision_now,
    int &next_worker, size_t *worker_positions, NasMoeOccupancy_DIAGNOSTIC_ONLY &occupancy_DIAGNOSTIC_ONLY
#ifdef NAS_INVESTIGATE_ALL_ROWS_COUNTER_TEST_ONLY
    ,
    uint32_t (&ready_count_TEST_ONLY)[EXPERIMENTAL_BATCH_OPERATORS], uint32_t cohort_epoch_TEST_ONLY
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
    require_request_slot_invariant_DIAGNOSTIC_ONLY(remaining > 0u);
    if (remaining == 1u) {
      ETRACE(3, epoch, config.data_to_task_id[successor], successor, -1, data);
      experimental_moe_ready(config, successor, epoch, decision_now, next_worker,
                             worker_positions, occupancy_DIAGNOSTIC_ONLY
#ifdef NAS_INVESTIGATE_ALL_ROWS_COUNTER_TEST_ONLY
                             , ready_count_TEST_ONLY, cohort_epoch_TEST_ONLY
#endif
                             );
    }
  }
}

// ============================================================================
// 1. Gets avalible batch descriptor from pool, which lives inside state.batches[free_batch]
// 2. Selects eligible operators from the pending bins
// 3. copies data from rows in the bins to the batch descriptor, which lives inside state.batches[free_batch]
// 4. removes the selected rows from the bins an
// ============================================================================
__device__ __forceinline__ int experimental_moe_prepare_batch(
    ResidentRuntimeConfig const &config, unsigned long long decision_now, int worker,
    NasMoeOccupancy_DIAGNOSTIC_ONLY &occupancy_DIAGNOSTIC_ONLY, unsigned long long &next_bin_deadline
#ifdef NAS_INVESTIGATE_ALL_ROWS_TEST_ONLY
    ,
    uint32_t &open_ops_TEST_ONLY, uint32_t cohort_epoch_TEST_ONLY
#endif
#ifdef NAS_INVESTIGATE_ALL_ROWS_COUNTER_TEST_ONLY
    ,
    uint32_t const (&ready_count_TEST_ONLY)[EXPERIMENTAL_BATCH_OPERATORS]
#endif
) {
  ExperimentalMoeState &state = *config.experimental_moe;
#ifdef NAS_DISPATCH_BREAKDOWN_DIAGNOSTIC_ONLY
  auto dispatch_begin_DIAGNOSTIC_ONLY = nas_probe::clock_DIAGNOSTIC_ONLY();
#endif
  //looks for a free batch descriptor
  int free_batch = -1;
  for (uint32_t b = 0; b < EXPERIMENTAL_MOE_POOL; b++) {
    if (state.batches[b].live == 0u) { free_batch = b; break; }
  }
#ifdef NAS_DISPATCH_BREAKDOWN_DIAGNOSTIC_ONLY
  auto lookup_end_DIAGNOSTIC_ONLY = nas_probe::clock_DIAGNOSTIC_ONLY();
#endif
  if (free_batch < 0) {
    // Outstanding descriptors can only be freed by a later completion.
    next_bin_deadline = EXPERIMENTAL_MOE_NO_DEADLINE;
#ifdef NAS_SLOT_POOL_STATS_ADDRESS_DIAGNOSTIC_ONLY
    dense_prompt_probe::attempt(dense_prompt_probe::NO_DESCRIPTOR, state.in_flight);
#endif
#ifdef NAS_DISPATCH_BREAKDOWN_DIAGNOSTIC_ONLY
    nas_probe::dispatch_stage_DIAGNOSTIC_ONLY(nas_probe::NO_DESCRIPTOR, nas_probe::LOOKUP,
                              dispatch_begin_DIAGNOSTIC_ONLY, lookup_end_DIAGNOSTIC_ONLY);
#endif
    return -1;
  }

#ifdef NAS_INVESTIGATE_ALL_ROWS_COUNTER_TEST_ONLY
  require_request_slot_invariant(experimental_moe_latch_all_rows_TEST_ONLY(
      ready_count_TEST_ONLY, state.operators, cohort_epoch_TEST_ONLY, open_ops_TEST_ONLY));
#elif defined(NAS_INVESTIGATE_ALL_ROWS_TEST_ONLY)
  require_request_slot_invariant(experimental_moe_latch_all_rows_TEST_ONLY(
      state.pending, state.operators, cohort_epoch_TEST_ONLY, open_ops_TEST_ONLY));
#endif
  uint32_t eligible_ops_TEST_ONLY = ~0u;
#ifdef NAS_INVESTIGATE_ALL_ROWS_TEST_ONLY
  eligible_ops_TEST_ONLY = open_ops_TEST_ONLY;
#endif
#ifdef NAS_SELECTOR_BREAKDOWN_DIAGNOSTIC_ONLY
  ExperimentalMoeSelectionTiming selection_timing_DIAGNOSTIC_ONLY;
  auto *timing_DIAGNOSTIC_ONLY = &selection_timing_DIAGNOSTIC_ONLY;
#else
  ExperimentalMoeSelectionTiming *timing_DIAGNOSTIC_ONLY = nullptr;
#endif
#if NAS_SELECTOR_FIFO
  auto selected = experimental_moe_select_fifo(state.pending, state.operators, state.fifo, decision_now,
      eligible_ops_TEST_ONLY, timing_DIAGNOSTIC_ONLY, &next_bin_deadline);
#elif NAS_SELECTOR_HISTOGRAM
  auto selected = experimental_moe_select_histogram(state.pending, state.operators, state.selection,
      decision_now, eligible_ops_TEST_ONLY, timing_DIAGNOSTIC_ONLY);
#else
  auto selected = experimental_moe_select(
      state.pending, state.operators, state.selection_seen, decision_now,
      eligible_ops_TEST_ONLY, timing_DIAGNOSTIC_ONLY);
#endif
#ifdef NAS_DISPATCH_BREAKDOWN_DIAGNOSTIC_ONLY
  auto selection_end_DIAGNOSTIC_ONLY = nas_probe::clock_DIAGNOSTIC_ONLY();
#endif
  if (selected.op_id < 0) {
#if !NAS_SELECTOR_FIFO
    next_bin_deadline = EXPERIMENTAL_MOE_NO_DEADLINE;
#endif
#ifdef NAS_SLOT_POOL_STATS_ADDRESS_DIAGNOSTIC_ONLY
    dense_prompt_probe::attempt(dense_prompt_probe::NO_ELIGIBLE, state.in_flight);
#endif
#ifdef NAS_SELECTOR_BREAKDOWN_DIAGNOSTIC_ONLY
    nas_probe::selector_DIAGNOSTIC_ONLY(selection_timing_DIAGNOSTIC_ONLY.boundary_DIAGNOSTIC_ONLY,
        selection_timing_DIAGNOSTIC_ONLY.groups_DIAGNOSTIC_ONLY, selected.group_count, selected.count,
        selected.reason_DIAGNOSTIC_ONLY, false);
#endif
#ifdef NAS_DISPATCH_BREAKDOWN_DIAGNOSTIC_ONLY
    nas_probe::dispatch_stage_DIAGNOSTIC_ONLY(nas_probe::NO_ELIGIBLE, nas_probe::LOOKUP,
                              dispatch_begin_DIAGNOSTIC_ONLY, lookup_end_DIAGNOSTIC_ONLY);
    nas_probe::dispatch_stage_DIAGNOSTIC_ONLY(nas_probe::NO_ELIGIBLE, nas_probe::SELECTION,
                              lookup_end_DIAGNOSTIC_ONLY, selection_end_DIAGNOSTIC_ONLY);
#endif
    return -1; //either all bins emptry or no eligible bins found
  }
  auto const &op = state.operators[selected.op_id];

  auto &batch = state.batches[free_batch];
  require_request_slot_invariant_DIAGNOSTIC_ONLY(state.next_sequence != UINT32_MAX);
  batch.sequence = ++state.next_sequence; //TODO: figure out what this line does
#if NAS_SCHED_VIRTUAL_TIME
  // This generation starts with an unknown finish. The worker first sees it
  // after the phase-3 queue release.
  state.finish_stamps[free_batch].reset(decision_now, worker);
#endif
  batch.op_id = selected.op_id;
  batch.expert = selected.expert;
  batch.count = selected.count;
  require_request_slot_invariant_DIAGNOSTIC_ONLY(
      batch.count > 0u &&
      batch.count <= EXPERIMENTAL_MOE_BATCH_CAPACITY);
  // One descriptor draws from one bin. Keep the projection kernel's native
  // mask layout and initialize only the routing row it will read.
  batch.mask[0] = batch.expert;
  batch.mask[op.num_experts] = 1;
  for (uint32_t j = 0; j < EXPERIMENTAL_MOE_BATCH_CAPACITY; ++j) {
    batch.routing[batch.expert * EXPERIMENTAL_MOE_BATCH_CAPACITY + j] = j < batch.count;
    batch.input_rows[j] = UINT32_MAX;
    batch.output_rows[j] = UINT32_MAX;
  }

  // Capture each (slot,token,branch) until its descriptor retires. Branches of
  // one token share an input but have distinct outputs; different tokens also
  // have distinct inputs. Leftovers retain their original age.
  for (uint32_t j = 0; j < batch.count; j++) {
    uint32_t slot = selected.slots[j], token = selected.tokens[j];
    uint32_t branch = selected.branches[j];
    require_request_slot_invariant_DIAGNOSTIC_ONLY(
        slot < EXPERIMENTAL_MOE_STATE_SLOTS &&
        token < experimental_moe_member_rows(op.kind, request_slot_active_rows(config, slot)) &&
        branch < op.num_branches);
    auto const &row = state.pending[slot];
    uint32_t bit = 1u << (token * EXPERIMENTAL_MOE_MEMBER_BRANCHES + branch);
    require_request_slot_invariant_DIAGNOSTIC_ONLY(
        (row.pending_mask & bit) != 0u &&
        row.op_id == batch.op_id && row.experts[token][branch] == batch.expert &&
        config.data_slot_ids[row.data_id] == slot &&
        state.active_data[slot] == row.data_id && state.remaining_branches[slot] > 0u);
    validate_request_slot_iteration(config, row.data_id, row.epoch);
    for (uint32_t earlier = 0; earlier < j; earlier++)
      require_request_slot_invariant_DIAGNOSTIC_ONLY(
          batch.members[earlier].slot != slot ||
          batch.members[earlier].token != token ||
          batch.members[earlier].branch != branch);
    batch.members[j] = {slot, token, branch, row.data_id, row.epoch};
    uint32_t token_row = slot * EXPERIMENTAL_MOE_CHUNK_ROWS + token; //TODO
    uint32_t branch_row = token_row * EXPERIMENTAL_MOE_TOP_K + branch;
    batch.input_rows[j] = op.kind == EXPERIMENTAL_BATCH_W2 ? branch_row : token_row;
    batch.output_rows[j] = experimental_moe_is_expert_projection(op.kind) ? branch_row : token_row;
  }

  //TODO 12/22 we are first copying the data from the previous op(need to figure out where this comes from) to pending, then from pending to batch, then from batch to worker??? This is abit redundant architecturally
  batch.live = 1u;
  state.in_flight++;
  // Kind 77 is a decision snapshot, not a DataId event: data=group_count,
  // task=op_id, epoch=sequence. Its timestamp is the wall time of the decision.
  ETRACE_AT(experimental_moe_decision_wall_DIAGNOSTIC_ONLY(config, decision_now), 77,
            batch.sequence, batch.op_id, selected.group_count, worker, batch.expert);
  ETRACE(71, batch.sequence, batch.op_id, DATA_INVALID_ID, worker,
         (selected.reason_DIAGNOSTIC_ONLY << 16) | batch.count);
#ifdef NAS_SELECTOR_BREAKDOWN_DIAGNOSTIC_ONLY
  auto membership_begin_DIAGNOSTIC_ONLY = nas_probe::clock_DIAGNOSTIC_ONLY();
#endif
#if NAS_SELECTOR_FIFO
  require_request_slot_invariant(
      experimental_moe_fifo_commit(state.fifo, state.pending, selected)); //Removes the selected members from the FIFO
#endif
  for (uint32_t m = 0; m < batch.count; m++) {
    auto const &member = batch.members[m];
    ETRACE(72, member.epoch, config.data_to_task_id[member.data_id], member.data_id,
           worker, batch.sequence);
#ifdef NAS_MOE_BRANCH_TRACE_DIAGNOSTIC_ONLY
    ETRACE(81, member.epoch, config.data_to_task_id[member.data_id], member.data_id,
           worker, experimental_moe_member_trace_DIAGNOSTIC_ONLY(config, batch, m));
#endif
    uint32_t bit = 1u << (member.token * EXPERIMENTAL_MOE_MEMBER_BRANCHES + member.branch);
    state.pending[member.slot].pending_mask &= ~bit;
  }
#ifdef NAS_SELECTOR_BREAKDOWN_DIAGNOSTIC_ONLY
  auto membership_end_DIAGNOSTIC_ONLY = nas_probe::clock_DIAGNOSTIC_ONLY();
#endif
  occupancy_DIAGNOSTIC_ONLY.dispatch_DIAGNOSTIC_ONLY(op.kind, batch.count, selected.reason_DIAGNOSTIC_ONLY); //TODO 12/22 get to the bottom of what occupancy means?

#if defined(NAS_DENSE_PROMPT_STATS_ADDRESS_DIAGNOSTIC_ONLY) || defined(NAS_SELECTOR_BREAKDOWN_DIAGNOSTIC_ONLY)
  state.prepared_reason_DIAGNOSTIC_ONLY[free_batch] = selected.reason_DIAGNOSTIC_ONLY;
#endif
#ifdef NAS_DISPATCH_BREAKDOWN_DIAGNOSTIC_ONLY
  auto &probe_DIAGNOSTIC_ONLY = state.prepared_timing_DIAGNOSTIC_ONLY[free_batch];
  probe_DIAGNOSTIC_ONLY.descriptor_end_DIAGNOSTIC_ONLY = nas_probe::clock_DIAGNOSTIC_ONLY();
  probe_DIAGNOSTIC_ONLY.begin_DIAGNOSTIC_ONLY = dispatch_begin_DIAGNOSTIC_ONLY;
  probe_DIAGNOSTIC_ONLY.lookup_end_DIAGNOSTIC_ONLY = lookup_end_DIAGNOSTIC_ONLY;
  probe_DIAGNOSTIC_ONLY.selection_end_DIAGNOSTIC_ONLY = selection_end_DIAGNOSTIC_ONLY;
#ifdef NAS_SELECTOR_BREAKDOWN_DIAGNOSTIC_ONLY
  probe_DIAGNOSTIC_ONLY.selector_DIAGNOSTIC_ONLY = selection_timing_DIAGNOSTIC_ONLY;
  probe_DIAGNOSTIC_ONLY.group_count_DIAGNOSTIC_ONLY = selected.group_count;
  probe_DIAGNOSTIC_ONLY.membership_begin_DIAGNOSTIC_ONLY = membership_begin_DIAGNOSTIC_ONLY;
  probe_DIAGNOSTIC_ONLY.membership_end_DIAGNOSTIC_ONLY = membership_end_DIAGNOSTIC_ONLY;
#endif
#endif
  return free_batch;
}

// ============================================================================
// 1. puts taskID to worker queue
// ============================================================================
__device__ __forceinline__ void experimental_moe_publish_batch(
    ResidentRuntimeConfig const &config, PreparedDispatch const &prepared,
    size_t *worker_positions) {
#ifdef NAS_DISPATCH_BREAKDOWN_DIAGNOSTIC_ONLY
  auto publication_begin_DIAGNOSTIC_ONLY = nas_probe::clock_DIAGNOSTIC_ONLY();
#endif
  auto const &state = *config.experimental_moe;
  uint32_t index = prepared.descriptor_index; //TODO 12/22: instead of making a new struct why not just pass both the descriptor index and the worker index to this function
  uint32_t worker = prepared.worker;
  auto const &batch = state.batches[index];
  // One controller owns these bounded queues. Release makes the descriptor,
  // including its sequence and captured members, visible to its worker.
  TaskId work = compute_task_id(batch.sequence, EXPERIMENTAL_MOE_ITEM_TAG | index);
  size_t position = worker_positions[worker]++;
  st_relaxed_gpu_u64(&config.worker_queues[worker][position % config.per_worker_queue_len], work);
  __threadfence();
  ETRACE(76, batch.sequence, batch.op_id, DATA_INVALID_ID, worker, batch.expert);
#ifdef NAS_LATENCY_DIAGNOSTIC_ONLY
  nas_probe::buffer_DIAGNOSTIC_ONLY(nas_probe::BATCH_ENQUEUE)[index] = nas_probe::clock_DIAGNOSTIC_ONLY();
#endif
  atom_add_release_gpu_u64(&config.worker_queue_last_ready_task_id[worker], 1);
#ifdef NAS_DENSE_PROMPT_STATS_ADDRESS_DIAGNOSTIC_ONLY
  // Measurement stores follow normal worker-queue publication.
  dense_prompt_probe::published(config, batch, state.prepared_reason_DIAGNOSTIC_ONLY[index]);
#endif
#ifdef NAS_DISPATCH_BREAKDOWN_DIAGNOSTIC_ONLY
  auto publication_end_DIAGNOSTIC_ONLY = nas_probe::clock_DIAGNOSTIC_ONLY();
  auto const &probe_DIAGNOSTIC_ONLY = state.prepared_timing_DIAGNOSTIC_ONLY[index];
#ifdef NAS_SELECTOR_BREAKDOWN_DIAGNOSTIC_ONLY
  nas_probe::selector_DIAGNOSTIC_ONLY(
      probe_DIAGNOSTIC_ONLY.selector_DIAGNOSTIC_ONLY.boundary_DIAGNOSTIC_ONLY,
      probe_DIAGNOSTIC_ONLY.selector_DIAGNOSTIC_ONLY.groups_DIAGNOSTIC_ONLY,
      probe_DIAGNOSTIC_ONLY.group_count_DIAGNOSTIC_ONLY, batch.count,
      state.prepared_reason_DIAGNOSTIC_ONLY[index], true);
  nas_probe::membership_DIAGNOSTIC_ONLY(1u, probe_DIAGNOSTIC_ONLY.membership_begin_DIAGNOSTIC_ONLY,
      probe_DIAGNOSTIC_ONLY.membership_end_DIAGNOSTIC_ONLY, batch.count);
#endif
  nas_probe::dispatch_stage_DIAGNOSTIC_ONLY(nas_probe::PUBLISHED, nas_probe::LOOKUP,
      probe_DIAGNOSTIC_ONLY.begin_DIAGNOSTIC_ONLY, probe_DIAGNOSTIC_ONLY.lookup_end_DIAGNOSTIC_ONLY);
  nas_probe::dispatch_stage_DIAGNOSTIC_ONLY(nas_probe::PUBLISHED, nas_probe::SELECTION,
      probe_DIAGNOSTIC_ONLY.lookup_end_DIAGNOSTIC_ONLY,
      probe_DIAGNOSTIC_ONLY.selection_end_DIAGNOSTIC_ONLY);
  nas_probe::dispatch_stage_DIAGNOSTIC_ONLY(nas_probe::PUBLISHED, nas_probe::DESCRIPTOR,
      probe_DIAGNOSTIC_ONLY.selection_end_DIAGNOSTIC_ONLY,
      probe_DIAGNOSTIC_ONLY.descriptor_end_DIAGNOSTIC_ONLY);
  nas_probe::dispatch_stage_DIAGNOSTIC_ONLY(nas_probe::PUBLISHED, nas_probe::PUBLICATION,
                            publication_begin_DIAGNOSTIC_ONLY, publication_end_DIAGNOSTIC_ONLY);
#endif
}

// ============================================================================
// 1. waits until a worker queue has a ready task
// 2. loads the task descriptor from the all_tasks array (state.batches[descriptor_index])
// 3. logs virtual time
// 4. switch of op.kind and a bunch of kernels
// 5. logs virtual time and waits, then publishes completion
// ============================================================================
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
      bool attention_DIAGNOSTIC_ONLY = op.kind == EXPERIMENTAL_BATCH_ATTENTION;
#if NAS_SCHED_VIRTUAL_TIME
      nas_virtual_time::Sample service_start;
#endif
      if (threadIdx.x == 0) {
        ETRACE(73, batch.sequence, batch.op_id, DATA_INVALID_ID, worker, batch.expert);
        for (uint32_t m = 0; m < batch.count; ++m) {
          auto const &member = batch.members[m];
          require_request_slot_invariant_DIAGNOSTIC_ONLY(
              member.slot < EXPERIMENTAL_MOE_STATE_SLOTS &&
              member.token < experimental_moe_member_rows(op.kind, request_slot_active_rows(config, member.slot)) &&
              member.branch < op.num_branches &&
              config.data_slot_ids[member.data_id] == member.slot);
          uint32_t token_row = member.slot * EXPERIMENTAL_MOE_CHUNK_ROWS + member.token;
          uint32_t branch_row = token_row * EXPERIMENTAL_MOE_TOP_K + member.branch;
          require_request_slot_invariant_DIAGNOSTIC_ONLY(
              batch.input_rows[m] == (op.kind == EXPERIMENTAL_BATCH_W2 ? branch_row : token_row) &&
              batch.output_rows[m] == (experimental_moe_is_expert_projection(op.kind) ? branch_row : token_row));
          validate_request_slot_iteration(config, member.data_id, member.epoch);
          if (!attention_DIAGNOSTIC_ONLY)
            experimental_moe_trace_execution_DIAGNOSTIC_ONLY(config, batch, m, worker, true);
        }
#if NAS_SCHED_VIRTUAL_TIME
        // The following barrier holds all lanes until the leader samples the
        // clock. The measured interval includes execution through the final CTA barrier.
        service_start = config.experimental_moe->virtual_clock.read();
#endif
      }
      __syncthreads();
#ifdef NAS_LATENCY_DIAGNOSTIC_ONLY
      unsigned long long probe_begin_DIAGNOSTIC_ONLY = 0;
      if (threadIdx.x == 0) probe_begin_DIAGNOSTIC_ONLY = nas_probe::clock_DIAGNOSTIC_ONLY();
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
#ifdef NAS_MOE_BRANCH_TRACE_DIAGNOSTIC_ONLY
            if (threadIdx.x == 0)
              ETRACE(93, member.epoch, task_id, member.data_id, worker,
                     experimental_moe_member_trace_DIAGNOSTIC_ONLY(config, batch, m));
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
              experimental_moe_trace_execution_DIAGNOSTIC_ONLY(config, batch, m, worker, true);
            }
            __syncthreads();  // Publish this member's TaskDesc to the CTA.
            _execute_task(&task, config);
            __syncthreads();  // Finish the head before reusing task and scratch.
            if (threadIdx.x == 0)
              experimental_moe_trace_execution_DIAGNOSTIC_ONLY(config, batch, m, worker, false);
          }
          break;
#endif
        default:
          require_request_slot_invariant_DIAGNOSTIC_ONLY(false);
      }
      __syncthreads();
      if (threadIdx.x == 0) {
#if NAS_SCHED_VIRTUAL_TIME
        auto &stamp = config.experimental_moe->finish_stamps[experimental_moe_batch_index(item)];
        stamp.finish_measured(service_start);
#endif
#ifdef NAS_LATENCY_DIAGNOSTIC_ONLY
        auto probe_end_DIAGNOSTIC_ONLY = nas_probe::clock_DIAGNOSTIC_ONLY();
        unsigned int prefill_rows_DIAGNOSTIC_ONLY = 0;
        for (uint32_t m = 0; m < batch.count; ++m)
          if (request_slot_active_rows(config, batch.members[m].slot) > 1) ++prefill_rows_DIAGNOSTIC_ONLY;
        nas_probe::task_DIAGNOSTIC_ONLY(worker, probe_begin_DIAGNOSTIC_ONLY, probe_end_DIAGNOSTIC_ONLY,
            true, batch.op_id, batch.sequence, batch.count, prefill_rows_DIAGNOSTIC_ONLY,
            1u /* experts */, UINT32_MAX, UINT32_MAX, UINT32_MAX, batch.expert,
            experimental_moe_batch_index(item));
#endif
        if (!attention_DIAGNOSTIC_ONLY) {
          for (uint32_t m = 0; m < batch.count; ++m)
            experimental_moe_trace_execution_DIAGNOSTIC_ONLY(config, batch, m, worker, false);
        }
        experimental_moe_delay_branch_TEST_ONLY(config, batch, worker);
        ETRACE(74, batch.sequence, batch.op_id, DATA_INVALID_ID, worker, batch.expert);
#if NAS_SCHED_VIRTUAL_TIME
        auto &clock = config.experimental_moe->virtual_clock;
        auto target = stamp.target;
        while (!clock.target_reached(target)) __nanosleep(64);
#endif
        // Completion publication releases the worker's last access to this
        // generation; its slot in the descriptor pool may then be reused.
#if NAS_SCHED_VIRTUAL_TIME && defined(MIRAGE_END_TRACE)
#ifdef NAS_MOE_BRANCH_TRACE_DIAGNOSTIC_ONLY
        uint32_t op_id_DIAGNOSTIC_ONLY = batch.op_id;
#endif
        auto ring = resident_completion_ring(config, 0);
        auto ticket = ring.reserve_and_write(item);
        auto publication_DIAGNOSTIC_ONLY =
            experimental_moe_publish_stamped_completion_DIAGNOSTIC_ONLY(ring, ticket, clock, stamp);
#ifdef NAS_MOE_BRANCH_TRACE_DIAGNOSTIC_ONLY
        ETRACE_AT(publication_DIAGNOSTIC_ONLY.wall, 92, get_task_iteration_num(item),
            op_id_DIAGNOSTIC_ONLY, DATA_INVALID_ID, worker, experimental_moe_batch_index(item));
#endif
#else
#if NAS_BATCH_ALL_OPS && defined(NAS_MOE_BRANCH_TRACE_DIAGNOSTIC_ONLY)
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
#ifdef NAS_LATENCY_DIAGNOSTIC_ONLY
      unsigned long long probe_begin_DIAGNOSTIC_ONLY = 0;
      if (threadIdx.x == 0) probe_begin_DIAGNOSTIC_ONLY = nas_probe::clock_DIAGNOSTIC_ONLY();
#endif
      _execute_task(&task, config);
      if (threadIdx.x == 0) ETRACE_DELAY(epoch, get_task_position_index(item), data, worker);
      __syncthreads();
      if (threadIdx.x == 0) {
#ifdef NAS_LATENCY_DIAGNOSTIC_ONLY
        auto probe_end_DIAGNOSTIC_ONLY = nas_probe::clock_DIAGNOSTIC_ONLY();
        uint32_t slot_DIAGNOSTIC_ONLY = config.data_slot_ids[data];
        int rows_DIAGNOSTIC_ONLY = request_slot_active_rows(config, slot_DIAGNOSTIC_ONLY);
        nas_probe::task_DIAGNOSTIC_ONLY(worker, probe_begin_DIAGNOSTIC_ONLY, probe_end_DIAGNOSTIC_ONLY,
            false, data, epoch, rows_DIAGNOSTIC_ONLY, rows_DIAGNOSTIC_ONLY > 1 ? rows_DIAGNOSTIC_ONLY : 0,
            0, slot_DIAGNOSTIC_ONLY, config.decode_slot_request_ids[slot_DIAGNOSTIC_ONLY],
            config.slot_token_position[slot_DIAGNOSTIC_ONLY], UINT32_MAX, data);
#endif
        ETRACE(5, epoch, get_task_position_index(item), data, worker, 0);
        publish_completion_item(config, 0, data, epoch);
      }
    }
    __syncthreads();
    cursor++;
  }
}

#ifdef NAS_INVESTIGATE_LOCKSTEP_RESTART_TEST_ONLY
#include "lockstep_restart.cuh"
#endif

#if NAS_SCHED_VIRTUAL_TIME
// The finish stamp says which batches are due. The acquired ring item hands
// off their outputs. Workers can publish while the clock is frozen here.
// ============================================================================
// 1. scans all descriptors inside state.batches to see which of them are finished.
//.   for the finished ones we look at the finish timestamp. If finish <= cutoff.virt
//.   then we increment due_count
// 2. for each due_count we wait until the completion queue has a ready item
// ============================================================================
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
#ifdef NAS_VIRTUAL_TIME_WAIT_FOR_PUBLICATION_TEST_ONLY
      NAS_VIRTUAL_TIME_WAIT_FOR_PUBLICATION_TEST_ONLY();  // Fixture can release a held writer.
#endif
      __nanosleep(64);
    }
    CompletionItem item = ld_relaxed_gpu_u64(&config.completion_queues[0]
        [completion_cursor++ % config.per_completion_queue_len]);
    uint32_t index = experimental_moe_batch_index(item);
    uint32_t sequence = get_completion_iteration_num(item);
    require_request_slot_invariant_DIAGNOSTIC_ONLY(
        experimental_moe_item(item) && index < EXPERIMENTAL_MOE_POOL);
    auto const &batch = state.batches[index];
    auto finish = state.finish_stamps[index].target;
    require_request_slot_invariant_DIAGNOSTIC_ONLY(
        batch.live && batch.sequence == sequence && finish <= cutoff.virt);

    // Read the ring in publication order, retire in (finish, sequence) order.
    // The list is bounded by the descriptor pool (16 in the offline run).
    uint32_t pos = received;
    while (pos > 0) {
      auto previous = state.due_items[pos - 1]; //TODO 12/22: we might not need to read ring in publication order
      require_request_slot_invariant_DIAGNOSTIC_ONLY(previous != item);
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

__device__ __forceinline__ void experimental_moe_inject_decision_delay_TEST_ONLY() {
#ifdef NAS_SCHED_DECISION_DELAY_NS_TEST_ONLY
  auto delay_TEST_ONLY = static_cast<unsigned long long>(NAS_SCHED_DECISION_DELAY_NS_TEST_ONLY);
  if (delay_TEST_ONLY > 0) {
    auto start_TEST_ONLY = experimental_moe_now();
    while (experimental_moe_now() - start_TEST_ONLY < delay_TEST_ONLY) __nanosleep(64);
  }
#endif
}

__device__ __forceinline__ void experimental_moe_resume_decision(
    ExperimentalMoeState &state, unsigned long long decision, unsigned long long next_deadline) {
  // Always resume. Only the returned sample is diagnostic.
  auto end_DIAGNOSTIC_ONLY = state.virtual_clock.resume();
  ETRACE_AT(end_DIAGNOSTIC_ONLY.wall, 95, decision, end_DIAGNOSTIC_ONLY.virt, next_deadline, -1, 0);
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
  require_request_slot_invariant_DIAGNOSTIC_ONLY(
      blockIdx.x == 0 && config.num_local_schedulers == 1);
  NAS_SCHED_TRACE_INIT_DIAGNOSTIC_ONLY();
  NasMoeOccupancy_DIAGNOSTIC_ONLY occupancy_DIAGNOSTIC_ONLY(
      config.num_request_slots, config.num_contexts);
  size_t worker_positions[MAX_WORKER_PER_SCHEDULER] = {};
  unsigned long long completion_cursor = 0u, event_cursor = 0u;
  unsigned long long next_bin_deadline = EXPERIMENTAL_MOE_NO_DEADLINE;
  int next_worker = 0;
#if NAS_SCHED_VIRTUAL_TIME
  unsigned long long decision = 0;
#endif
#ifdef NAS_MOE_WAKE_STATS_ADDRESS_DIAGNOSTIC_ONLY
  NasSchedulerWakeStats_DIAGNOSTIC_ONLY wake_stats_DIAGNOSTIC_ONLY;
#endif
#if defined(MODE_ONLINE_PINNED)
  bool online_stopping = false; // Publish shutdown once, then consume it normally.
  OnlineIdleState *watch_host = nullptr; // FIFO bootstrap enables the idle host probe.
#if NAS_SELECTOR_FIFO
  OnlineIdleState online_idle{};
#endif
#endif
#ifdef NAS_INVESTIGATE_LOCKSTEP_RESTART_TEST_ONLY
  // A local held[] array raises the scheduler launch's local-memory demand.
  // Persistent workers are already running when that launch is submitted.
  // Keep this single-owner state in the scheduler CTA's shared memory instead.
  __shared__ NasInvestigationLockstepRestart lockstep_TEST_ONLY;
  lockstep_TEST_ONLY.initialize();
#endif
  while (true) {
#if NAS_SELECTOR_FIFO
    auto wake = experimental_moe_wake_reason(config, completion_cursor, event_cursor,
        next_bin_deadline
#if defined(MODE_ONLINE_PINNED)
        , online_stopping ? nullptr : watch_host
#endif
        );
#ifdef NAS_MOE_WAKE_STATS_ADDRESS_DIAGNOSTIC_ONLY
    ++wake_stats_DIAGNOSTIC_ONLY.probes_DIAGNOSTIC_ONLY[static_cast<unsigned>(wake)];
#endif
    if (wake == SchedulerWake::idle) {
#ifdef NAS_SCHED_IDLE_PROBE_TEST_ONLY
      NAS_SCHED_IDLE_PROBE_TEST_ONLY(); // Test fixture can release a held producer here.
#endif
      __nanosleep(10);
      continue;
    }
#ifdef NAS_MOE_WAKE_STATS_ADDRESS_DIAGNOSTIC_ONLY
    ++wake_stats_DIAGNOSTIC_ONLY.decisions_DIAGNOSTIC_ONLY;
#endif
#endif
    // Phase 1. Freeze once, then account for every completion due on or before
    // this cutoff, including a worker still publishing at a bin's deadline.
#if NAS_SCHED_VIRTUAL_TIME
    auto &clock = config.experimental_moe->virtual_clock;
    auto cutoff = (++decision == 1) ? clock.bootstrap() : clock.pause(); //checks if we are making the first ever decision where we must zero the clock
    auto const decision_now = cutoff.virt;
    ETRACE_AT(cutoff.wall, 94, decision, cutoff.virt, next_bin_deadline,
              static_cast<int>(wake), 0);
#endif
    NAS_SCHED_TRACE_LOOP_DIAGNOSTIC_ONLY();
    bool progress = false;
    NAS_SCHED_TRACE_BEGIN_DIAGNOSTIC_ONLY(poll_completion_DIAGNOSTIC_ONLY);
#if NAS_SCHED_VIRTUAL_TIME
    auto completion_count = experimental_moe_collect_due(config, cutoff, completion_cursor);
#else
    // Wall-time mode drains the ring prefix published at entry.
    auto completion_end = experimental_moe_acquire(&config.completion_queue_last_ready_data_id[0]);
    auto const decision_now = experimental_moe_now(); //TODO 12/23: does this line be redundant of     auto cutoff = (++decision == 1) ? clock.bootstrap() : clock.pause(); //checks if we are making the first ever decision where we must zero the clock
#ifdef NAS_INVESTIGATE_COMPLETION_BUDGET_TEST_ONLY
    // Optional capped drain for measurement comparisons. Normal runs drain the full prefix.
    static_assert(NAS_INVESTIGATE_COMPLETION_BUDGET_TEST_ONLY > 0 &&
                  NAS_INVESTIGATE_COMPLETION_BUDGET_TEST_ONLY <= 64);
    if (completion_end - completion_cursor > NAS_INVESTIGATE_COMPLETION_BUDGET_TEST_ONLY)
      completion_end = completion_cursor + NAS_INVESTIGATE_COMPLETION_BUDGET_TEST_ONLY;
#endif
    auto completion_count = completion_end - completion_cursor;
#endif
    NAS_SCHED_TRACE_END_DIAGNOSTIC_ONLY(poll_completion_DIAGNOSTIC_ONLY,
        NAS_SCHED_POLL_COMPLETION_DIAGNOSTIC_ONLY, completion_count != 0, DATA_INVALID_ID, 0, 0);
    for (unsigned long long i = 0; i < completion_count; ++i) {
      NAS_SCHED_TRACE_BEGIN_DIAGNOSTIC_ONLY(handle_completion_DIAGNOSTIC_ONLY);
#if NAS_SCHED_VIRTUAL_TIME
      CompletionItem item = config.experimental_moe->due_items[i];
#else
      CompletionItem item = ld_relaxed_gpu_u64(&config.completion_queues[0]
          [completion_cursor++ % config.per_completion_queue_len]);
#endif
      bool batch_completion = experimental_moe_item(item);
#ifdef NAS_LATENCY_DIAGNOSTIC_ONLY
      auto *probe_record_DIAGNOSTIC_ONLY = nas_probe::completion_DIAGNOSTIC_ONLY(batch_completion,
          batch_completion ? experimental_moe_batch_index(item)
                           : get_completion_data_id(item));
#endif
      if (batch_completion) {
        auto &batch = experimental_moe_batch(config, item);
        auto &state = *config.experimental_moe;
        auto const &op = state.operators[batch.op_id];
#if NAS_SCHED_VIRTUAL_TIME && defined(MIRAGE_END_TRACE)
        // The ring acquire covers the worker's timing record as well as its output.
        auto const &stamp_DIAGNOSTIC_ONLY = state.finish_stamps[experimental_moe_batch_index(item)];
        ETRACE(96, batch.sequence, stamp_DIAGNOSTIC_ONLY.issue_DIAGNOSTIC_ONLY,
            stamp_DIAGNOSTIC_ONLY.start_DIAGNOSTIC_ONLY, stamp_DIAGNOSTIC_ONLY.worker_DIAGNOSTIC_ONLY,
            stamp_DIAGNOSTIC_ONLY.target);
        ETRACE(97, batch.sequence, stamp_DIAGNOSTIC_ONLY.service_DIAGNOSTIC_ONLY,
            stamp_DIAGNOSTIC_ONLY.publication_DIAGNOSTIC_ONLY,
            stamp_DIAGNOSTIC_ONLY.worker_DIAGNOSTIC_ONLY, decision_now);
#endif
        for (uint32_t m = 0; m < batch.count; ++m) {
          auto const &member = batch.members[m];
          require_request_slot_invariant_DIAGNOSTIC_ONLY(
              member.slot < EXPERIMENTAL_MOE_STATE_SLOTS);
          uint32_t member_rows = experimental_moe_member_rows(
              op.kind, request_slot_active_rows(config, member.slot));
          require_request_slot_invariant_DIAGNOSTIC_ONLY(
              member.token < member_rows && member.branch < op.num_branches &&
              config.data_slot_ids[member.data_id] == member.slot &&
              state.data_to_op_id[member.data_id] == static_cast<int32_t>(batch.op_id));
          validate_request_slot_iteration(config, member.data_id, member.epoch);
          auto const &row = state.pending[member.slot];
          uint32_t bit = 1u << (member.token * EXPERIMENTAL_MOE_MEMBER_BRANCHES + member.branch);
          require_request_slot_invariant_DIAGNOSTIC_ONLY(
              (row.pending_mask & bit) == 0u &&
              row.data_id == member.data_id &&
              row.epoch == member.epoch && row.op_id == batch.op_id &&
              state.active_data[member.slot] == member.data_id &&
              state.remaining_branches[member.slot] > 0u &&
              state.remaining_branches[member.slot] <= member_rows * op.num_branches);
          // The completion queue was acquired above: this decrement follows
          // physical completion and visibility of this worker item's writes.
          // Only this scheduler owns the counter, so no atomic is needed.
          uint32_t remaining = --state.remaining_branches[member.slot];
#ifdef NAS_MOE_BRANCH_TRACE_DIAGNOSTIC_ONLY
          uint32_t extra_DIAGNOSTIC_ONLY = experimental_moe_branch_trace_extra_DIAGNOSTIC_ONLY(
              member.token * EXPERIMENTAL_MOE_MEMBER_BRANCHES + member.branch,
              remaining, batch.op_id, row.experts[member.token][member.branch]);
          ETRACE(83, member.epoch, config.data_to_task_id[member.data_id],
                 member.data_id, -1, extra_DIAGNOSTIC_ONLY);
#endif
          if (remaining != 0u) continue;
          // Release the optional owner guard BEFORE logical fanout. That fanout
          // can immediately activate the next batched operation in this slot.
          state.active_data[member.slot] = DATA_INVALID_ID;
#ifdef NAS_MOE_BRANCH_TRACE_DIAGNOSTIC_ONLY
          ETRACE(84, member.epoch, config.data_to_task_id[member.data_id],
                 member.data_id, -1, extra_DIAGNOSTIC_ONLY);
#endif
          NAS_SCHED_TRACE_BEGIN_DIAGNOSTIC_ONLY(complete_logical_DIAGNOSTIC_ONLY);
          experimental_moe_complete_logical(config, member.data_id, member.epoch, decision_now,
                                            next_worker, worker_positions, occupancy_DIAGNOSTIC_ONLY
#ifdef NAS_INVESTIGATE_ALL_ROWS_COUNTER_TEST_ONLY
                                            , lockstep_TEST_ONLY.ready_count, lockstep_TEST_ONLY.epoch
#endif
                                            );
          NAS_SCHED_TRACE_END_DIAGNOSTIC_ONLY(complete_logical_DIAGNOSTIC_ONLY,
              NAS_SCHED_COMPLETE_LOGICAL_DIAGNOSTIC_ONLY, 0, member.data_id, member.epoch,
              batch.sequence);
        }
        // The single worker completion covers every member in this descriptor.
        // A slot can still have heads in another descriptor; its own join above
        // guards W_O while this pool entry becomes available immediately.
        ETRACE(75, batch.sequence, batch.op_id, DATA_INVALID_ID, -1, batch.count);
#ifdef NAS_DENSE_PROMPT_STATS_ADDRESS_DIAGNOSTIC_ONLY
        dense_prompt_probe::retired(batch.op_id, experimental_moe_batch_index(item));
#endif
        batch.live = 0u;
        require_request_slot_invariant_DIAGNOSTIC_ONLY(state.in_flight > 0u);
        state.in_flight--;
        occupancy_DIAGNOSTIC_ONLY.retire_DIAGNOSTIC_ONLY(op.kind, batch.count);
      } else {
        NAS_SCHED_TRACE_BEGIN_DIAGNOSTIC_ONLY(complete_logical_DIAGNOSTIC_ONLY);
        experimental_moe_complete_logical(
            config, get_completion_data_id(item), get_completion_iteration_num(item), decision_now,
            next_worker, worker_positions, occupancy_DIAGNOSTIC_ONLY
#ifdef NAS_INVESTIGATE_ALL_ROWS_COUNTER_TEST_ONLY
            ,
            lockstep_TEST_ONLY.ready_count, lockstep_TEST_ONLY.epoch
#endif
        );
        NAS_SCHED_TRACE_END_DIAGNOSTIC_ONLY(complete_logical_DIAGNOSTIC_ONLY,
            NAS_SCHED_COMPLETE_LOGICAL_DIAGNOSTIC_ONLY, 0, get_completion_data_id(item),
            get_completion_iteration_num(item), 0);
      }
#ifdef NAS_LATENCY_DIAGNOSTIC_ONLY
      nas_probe::retire_DIAGNOSTIC_ONLY(probe_record_DIAGNOSTIC_ONLY);
#endif
      NAS_SCHED_TRACE_END_DIAGNOSTIC_ONLY(handle_completion_DIAGNOSTIC_ONLY,
          NAS_SCHED_HANDLE_COMPLETION_DIAGNOSTIC_ONLY, batch_completion,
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
      NAS_SCHED_TRACE_BEGIN_DIAGNOSTIC_ONLY(poll_control_DIAGNOSTIC_ONLY);
      bool control_ready = event_cursor <
          experimental_moe_acquire(&config.sched_queue_last_ready_event_id[0]);
      NAS_SCHED_TRACE_END_DIAGNOSTIC_ONLY(poll_control_DIAGNOSTIC_ONLY,
          NAS_SCHED_POLL_CONTROL_DIAGNOSTIC_ONLY, control_ready, DATA_INVALID_ID, 0, 0);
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
      NAS_SCHED_TRACE_BEGIN_DIAGNOSTIC_ONLY(handle_control_DIAGNOSTIC_ONLY);
      EventId event = ld_relaxed_gpu_u64(&config.sched_queues[0]
          [event_cursor++ % config.per_sched_queue_len]);
      if (event == 0u) {
#ifdef NAS_INVESTIGATE_LOCKSTEP_RESTART_TEST_ONLY
        lockstep_TEST_ONLY.finish(config);
#endif
        require_request_slot_invariant_DIAGNOSTIC_ONLY(
            *config.active_request_slot_count == 0u &&
            config.experimental_moe->in_flight == 0u);
#if NAS_SELECTOR_FIFO
        require_request_slot_invariant_DIAGNOSTIC_ONLY(
            config.experimental_moe->fifo.active_count == 0u);
#endif
        for (uint32_t slot = 0; slot < EXPERIMENTAL_MOE_STATE_SLOTS; slot++) {
          require_request_slot_invariant_DIAGNOSTIC_ONLY(
              config.experimental_moe->remaining_branches[slot] == 0u &&
              config.experimental_moe->active_data[slot] == DATA_INVALID_ID);
          require_request_slot_invariant_DIAGNOSTIC_ONLY(
              config.experimental_moe->pending[slot].pending_mask == 0u);
        }
#if NAS_SCHED_VIRTUAL_TIME
        experimental_moe_inject_decision_delay_TEST_ONLY();
#endif
        for (int worker = 0; worker < config.num_workers; worker++)
          enqueue_worker_item(config, worker, &worker_positions[worker], 0u);
        NAS_SCHED_TRACE_END_DIAGNOSTIC_ONLY(
            handle_control_DIAGNOSTIC_ONLY, NAS_SCHED_HANDLE_CONTROL_DIAGNOSTIC_ONLY, 1, event, 0, 0);
        occupancy_DIAGNOSTIC_ONLY.finish_DIAGNOSTIC_ONLY();
#ifdef NAS_MOE_WAKE_STATS_ADDRESS_DIAGNOSTIC_ONLY
        wake_stats_DIAGNOSTIC_ONLY.finish_DIAGNOSTIC_ONLY();
#endif
        NAS_SCHED_TRACE_FINISH_DIAGNOSTIC_ONLY();
#ifdef NAS_LATENCY_PROBE_DIAGNOSTIC_ONLY
        nas_probe::finish_DIAGNOSTIC_ONLY();
#endif
#if NAS_SCHED_VIRTUAL_TIME
        experimental_moe_resume_decision(*config.experimental_moe, decision, next_bin_deadline);
#endif
        return;
      }
#ifdef NAS_INVESTIGATE_LOCKSTEP_RESTART_TEST_ONLY
      require_request_slot_invariant(
          lockstep_TEST_ONLY.handle(config, event, worker_positions, occupancy_DIAGNOSTIC_ONLY));
#else
      require_request_slot_invariant(handle_slot_restart_event(
          config, event, 0, 0, config.num_workers, worker_positions
#if NAS_BATCH_ALL_OPS
          , &occupancy_DIAGNOSTIC_ONLY, decision_now
#endif
          ));
#endif
#if defined(MODE_ONLINE_PINNED) && NAS_SELECTOR_FIFO
      if (event == static_cast<EventId>(config.end_event_index)) watch_host = &online_idle;
#endif
#ifndef NAS_INVESTIGATE_LOCKSTEP_RESTART_TEST_ONLY
      bool bootstrap_DIAGNOSTIC_ONLY = event == static_cast<EventId>(config.end_event_index);
      bool completed_slot_DIAGNOSTIC_ONLY = is_slot_control_item(event) &&
          (static_cast<uint32_t>(event) & SLOT_DISPATCH_TAG) == 0u;
      if (bootstrap_DIAGNOSTIC_ONLY || completed_slot_DIAGNOSTIC_ONLY) {
        occupancy_DIAGNOSTIC_ONLY.control_DIAGNOSTIC_ONLY(*config.active_request_slot_count,
                          *config.next_request_id, bootstrap_DIAGNOSTIC_ONLY);
      }
#endif
      NAS_SCHED_TRACE_END_DIAGNOSTIC_ONLY(handle_control_DIAGNOSTIC_ONLY,
          NAS_SCHED_HANDLE_CONTROL_DIAGNOSTIC_ONLY, 0, event, event >> 32, 0);
      progress = true;
    }

    // Phase 2. Reserve each winner in the real pool. Only this controller can
    // retire descriptors, so even a fast worker cannot free one mid-decision.
    auto &state = *config.experimental_moe;
    uint32_t prepared_count = 0;
    while (true) {
      NAS_SCHED_TRACE_BEGIN_DIAGNOSTIC_ONLY(dispatch_DIAGNOSTIC_ONLY);
#ifdef NAS_MOE_WAKE_STATS_ADDRESS_DIAGNOSTIC_ONLY
      // A full pool returns from prepare_batch before it calls the selector.
      wake_stats_DIAGNOSTIC_ONLY.fifo_scans_DIAGNOSTIC_ONLY += state.in_flight < EXPERIMENTAL_MOE_POOL;
#endif
      int index = experimental_moe_prepare_batch(
          config, decision_now, next_worker, occupancy_DIAGNOSTIC_ONLY, next_bin_deadline
#ifdef NAS_INVESTIGATE_ALL_ROWS_TEST_ONLY
          ,
          lockstep_TEST_ONLY.open_ops, lockstep_TEST_ONLY.epoch
#endif
#ifdef NAS_INVESTIGATE_ALL_ROWS_COUNTER_TEST_ONLY
          ,
          lockstep_TEST_ONLY.ready_count
#endif
      );
      NAS_SCHED_PREPARE_END_DIAGNOSTIC_ONLY(dispatch_DIAGNOSTIC_ONLY, index, state);
      if (index < 0) break;
      state.prepared_dispatches[prepared_count++] = {
          static_cast<uint32_t>(index), static_cast<uint32_t>(next_worker)};
      next_worker = (next_worker + 1) % config.num_workers;
    }

    // Phase 3. Publish in selection order. A worker may receive several items.
#if NAS_SCHED_VIRTUAL_TIME
    experimental_moe_inject_decision_delay_TEST_ONLY();
#endif
    for (uint32_t i = 0; i < prepared_count; ++i) {
      auto const &entry = state.prepared_dispatches[i];
      NAS_SCHED_TRACE_BEGIN_DIAGNOSTIC_ONLY(publication_DIAGNOSTIC_ONLY);
      experimental_moe_publish_batch(config, entry, worker_positions);
      NAS_SCHED_PUBLISH_END_DIAGNOSTIC_ONLY(publication_DIAGNOSTIC_ONLY, entry, state);
    }
#if NAS_SCHED_VIRTUAL_TIME
    experimental_moe_resume_decision(state, decision, next_bin_deadline);
#endif
#ifdef NAS_MOE_WAKE_STATS_ADDRESS_DIAGNOSTIC_ONLY
    wake_stats_DIAGNOSTIC_ONLY.published_DIAGNOSTIC_ONLY += prepared_count;
#endif
    progress = progress || prepared_count != 0;
    if (!progress) {
      NAS_SCHED_TRACE_BEGIN_DIAGNOSTIC_ONLY(backoff_DIAGNOSTIC_ONLY);
      __nanosleep(10);
      NAS_SCHED_TRACE_END_DIAGNOSTIC_ONLY(
          backoff_DIAGNOSTIC_ONLY, NAS_SCHED_BACKOFF_DIAGNOSTIC_ONLY, 0, DATA_INVALID_ID, 0, 0);
    }
  }
}
