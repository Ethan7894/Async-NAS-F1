#pragma once
#include "experimental_moe_types.h"

#if defined(NAS_INVESTIGATE_ALL_ROWS_COUNTER_TEST_ONLY) && !defined(NAS_INVESTIGATE_ALL_ROWS_TEST_ONLY)
#error "Readiness counters require the all-row cohort policy"
#endif

// Keep selection independent of queues and device state. The GPU scheduler and
// the small deterministic CPU/GPU tests exercise this same policy.
#ifdef __CUDACC__
#define NAS_MOE_SELECTION_INLINE __host__ __device__ __forceinline__
#else
#define NAS_MOE_SELECTION_INLINE inline
#endif

namespace mirage { namespace runtime {

NAS_MOE_SELECTION_INLINE void experimental_moe_selection_stamp_DIAGNOSTIC_ONLY(
    ExperimentalMoeSelectionTiming *timing_DIAGNOSTIC_ONLY, uint32_t boundary_DIAGNOSTIC_ONLY) {
#if defined(NAS_SELECTOR_BREAKDOWN_DIAGNOSTIC_ONLY) && defined(__CUDA_ARCH__)
  if (timing_DIAGNOSTIC_ONLY != nullptr) {
    unsigned long long now_DIAGNOSTIC_ONLY;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now_DIAGNOSTIC_ONLY)::"memory");
    timing_DIAGNOSTIC_ONLY->boundary_DIAGNOSTIC_ONLY[boundary_DIAGNOSTIC_ONLY] = now_DIAGNOSTIC_ONLY;
  }
#else
  (void)timing_DIAGNOSTIC_ONLY;
  (void)boundary_DIAGNOSTIC_ONLY;
#endif
}

struct ExperimentalMoeSelection {
  int32_t op_id = -1;
  uint32_t expert = 0, group_count = 0, count = 0;
  uint32_t reason_DIAGNOSTIC_ONLY = 0; // 1 threshold, 2 deadline.
  // FIFO-only: the winner's position in the active-bin list allows O(1)
  // removal when its last members leave. No per-bin reverse index is needed.
  uint32_t active_bin_index = UINT32_MAX;
  uint32_t slots[EXPERIMENTAL_MOE_BATCH_CAPACITY] = {};
  uint32_t tokens[EXPERIMENTAL_MOE_BATCH_CAPACITY] = {};
  uint32_t branches[EXPERIMENTAL_MOE_BATCH_CAPACITY] = {};
};

#ifdef NAS_INVESTIGATE_ALL_ROWS_TEST_ONLY
static_assert(EXPERIMENTAL_MOE_STATE_SLOTS == 64 &&
              EXPERIMENTAL_BATCH_OPERATORS == 8 && EXPERIMENTAL_MOE_LAYERS == 2,
              "All-row gating is restricted to S64 and two layers");
constexpr uint32_t NAS_ALL_ROWS_OPERATOR_MASK_TEST_ONLY = 0xffu;

// Only the scheduler owns open_ops. Clearing selected rows must not close it.
NAS_MOE_SELECTION_INLINE bool experimental_moe_latch_all_rows_TEST_ONLY(
    ExperimentalMoePendingSlot const (&pending)[EXPERIMENTAL_MOE_STATE_SLOTS],
    ExperimentalBatchOperator const (&operators)[EXPERIMENTAL_BATCH_OPERATORS],
    uint32_t epoch, uint32_t &open_ops_TEST_ONLY) {
  if (epoch == 0u || (open_ops_TEST_ONLY & ~NAS_ALL_ROWS_OPERATOR_MASK_TEST_ONLY) != 0u) return false;
  for (uint32_t op_id = 0; op_id < EXPERIMENTAL_BATCH_OPERATORS; ++op_id) {
    auto const &op = operators[op_id];
    if (!op.present || !op.enabled || op.kind != op_id % EXPERIMENTAL_BATCH_KINDS ||
        op.layer_id != op_id / EXPERIMENTAL_BATCH_KINDS) return false;
    uint32_t bit_TEST_ONLY = 1u << op_id;
    if ((open_ops_TEST_ONLY & bit_TEST_ONLY) != 0u) continue;
    bool all_ready_TEST_ONLY = true;
    for (uint32_t slot = 0; slot < EXPERIMENTAL_MOE_STATE_SLOTS; ++slot) {
      auto const &row = pending[slot];
      if ((row.pending_mask & 1u) == 0u || row.op_id != op_id) {
        all_ready_TEST_ONLY = false;
        continue;
      }
      if (row.epoch != epoch) return false;
    }
    if (all_ready_TEST_ONLY) open_ops_TEST_ONLY |= bit_TEST_ONLY;
  }
  return true;
}

#ifdef NAS_INVESTIGATE_ALL_ROWS_COUNTER_TEST_ONLY
// A closed operation cannot dispatch, so its cumulative arrivals equal its
// pending rows until it opens. Keep the latch after that operation starts draining.
NAS_MOE_SELECTION_INLINE bool experimental_moe_latch_all_rows_TEST_ONLY(
    uint32_t const (&ready_count_TEST_ONLY)[EXPERIMENTAL_BATCH_OPERATORS],
    ExperimentalBatchOperator const (&operators)[EXPERIMENTAL_BATCH_OPERATORS],
    uint32_t epoch, uint32_t &open_ops_TEST_ONLY) {
  if (epoch == 0u || (open_ops_TEST_ONLY & ~NAS_ALL_ROWS_OPERATOR_MASK_TEST_ONLY) != 0u) return false;
  for (uint32_t op_id = 0; op_id < EXPERIMENTAL_BATCH_OPERATORS; ++op_id) {
    auto const &op = operators[op_id];
    if (!op.present || !op.enabled || op.kind != op_id % EXPERIMENTAL_BATCH_KINDS ||
        op.layer_id != op_id / EXPERIMENTAL_BATCH_KINDS ||
        ready_count_TEST_ONLY[op_id] > EXPERIMENTAL_MOE_STATE_SLOTS) return false;
    if (ready_count_TEST_ONLY[op_id] == EXPERIMENTAL_MOE_STATE_SLOTS) open_ops_TEST_ONLY |= 1u << op_id;
  }
  return true;
}
#endif
#endif

// A slot owns only one active operation, so each flat token/branch index has
// one possible row. Returning a plain value keeps selection independent of
// the compact storage layout.
NAS_MOE_SELECTION_INLINE ExperimentalMoePending experimental_moe_row(
    ExperimentalMoePendingSlot const (&pending)[EXPERIMENTAL_MOE_STATE_SLOTS],
    uint32_t index) {
  constexpr uint32_t members_per_slot =
      EXPERIMENTAL_MOE_CHUNK_ROWS * EXPERIMENTAL_MOE_MEMBER_BRANCHES;
  auto const &slot = pending[index / members_per_slot];
  uint32_t member = index % members_per_slot;
  if ((slot.pending_mask & (1u << member)) == 0u) return {};
  uint32_t expert = slot.experts[member / EXPERIMENTAL_MOE_MEMBER_BRANCHES]
                                [member % EXPERIMENTAL_MOE_MEMBER_BRANCHES];
  return {1u, slot.data_id, slot.epoch, expert, slot.op_id, slot.ready_ns};
}

// Reuse the scratch buffer across selections. Each scan starts empty.
NAS_MOE_SELECTION_INLINE void experimental_moe_clear_seen(
    bool (&seen)[EXPERIMENTAL_MOE_PENDING_ROWS]) {
  for (uint32_t row = 0; row < EXPERIMENTAL_MOE_PENDING_ROWS; ++row)
    seen[row] = false;
}

NAS_MOE_SELECTION_INLINE ExperimentalMoeSelection experimental_moe_select(
    ExperimentalMoePendingSlot const (&pending)[EXPERIMENTAL_MOE_STATE_SLOTS],
    ExperimentalBatchOperator const (&operators)[EXPERIMENTAL_BATCH_OPERATORS],
    bool (&seen)[EXPERIMENTAL_MOE_PENDING_ROWS],
    unsigned long long now, uint32_t eligible_ops_TEST_ONLY = ~0u,
    ExperimentalMoeSelectionTiming *timing_DIAGNOSTIC_ONLY = nullptr) {
  experimental_moe_selection_stamp_DIAGNOSTIC_ONLY(timing_DIAGNOSTIC_ONLY, 0);
#ifndef NAS_INVESTIGATE_ALL_ROWS_TEST_ONLY
  // Only the legacy two-layer cohort experiment uses an operation bit mask.
  // Normal async eligibility comes from each bin's threshold or timeout below.
  (void)eligible_ops_TEST_ONLY;
#endif
  ExperimentalMoeSelection selected;
  unsigned long long best_time = ~0ull;
  uint32_t best_row = EXPERIMENTAL_MOE_PENDING_ROWS;
  // One operation owns each slot: an index cannot also belong to another
  // kind. Count each exact (op_id, expert) bin once, even before it is eligible.
  // The explicit tie rules below preserve the old kind-by-kind result.
  experimental_moe_clear_seen(seen);
  experimental_moe_selection_stamp_DIAGNOSTIC_ONLY(timing_DIAGNOSTIC_ONLY, 1);
  for (uint32_t index = 0; index < EXPERIMENTAL_MOE_PENDING_ROWS; index++) {
    auto const candidate = experimental_moe_row(pending, index);
    if (!candidate.pending || seen[index]) continue;
    uint32_t op_id = candidate.op_id;
    auto const &op = operators[op_id];
    if (!op.present || !op.enabled) continue;
#ifdef NAS_INVESTIGATE_ALL_ROWS_TEST_ONLY
    // This experiment is explicitly limited to eight operations above.
    // Do not shift a 32-bit mask by arbitrary full-model operation IDs.
    if ((eligible_ops_TEST_ONLY & (1u << op_id)) == 0u) continue;
#endif
    if (timing_DIAGNOSTIC_ONLY != nullptr) ++timing_DIAGNOSTIC_ONLY->groups_DIAGNOSTIC_ONLY;
    uint32_t count = 0u;
    unsigned long long oldest = ~0ull;
    for (uint32_t s = 0; s < EXPERIMENTAL_MOE_PENDING_ROWS; s++) {
      auto const row = experimental_moe_row(pending, s);
      if (row.pending && row.op_id == op_id && row.expert == candidate.expert) {
        seen[s] = true;
        count++;
        if (row.ready_ns < oldest) oldest = row.ready_ns;
      }
    }
    bool threshold_reached = count >= op.threshold;
    bool timeout_reached = now - oldest >= op.timeout_ns;
    // Retain the original tie order explicitly: lower op_id, then the
    // bin's first flat row. It does not depend on which kind is visited first.
    bool earlier_tie = oldest == best_time && selected.op_id >= 0 &&
        (op_id < static_cast<uint32_t>(selected.op_id) ||
         (op_id == static_cast<uint32_t>(selected.op_id) && index < best_row));
    if ((threshold_reached || timeout_reached) &&
        (oldest < best_time || earlier_tie)) {
      best_time = oldest;
      best_row = index;
      selected.op_id = op_id;
      selected.expert = candidate.expert;
      selected.reason_DIAGNOSTIC_ONLY = threshold_reached ? 1u : 2u;
      selected.group_count = count;
    }
  }
  if (selected.op_id < 0) {
    experimental_moe_selection_stamp_DIAGNOSTIC_ONLY(timing_DIAGNOSTIC_ONLY, 2);
    if (timing_DIAGNOSTIC_ONLY != nullptr)
      timing_DIAGNOSTIC_ONLY->boundary_DIAGNOSTIC_ONLY[3] =
          timing_DIAGNOSTIC_ONLY->boundary_DIAGNOSTIC_ONLY[4] =
              timing_DIAGNOSTIC_ONLY->boundary_DIAGNOSTIC_ONLY[2];
    return selected;
  }

  experimental_moe_selection_stamp_DIAGNOSTIC_ONLY(timing_DIAGNOSTIC_ONLY, 2);
  selected.count = selected.group_count < EXPERIMENTAL_MOE_BATCH_CAPACITY
                       ? selected.group_count : EXPERIMENTAL_MOE_BATCH_CAPACITY;
  unsigned long long previous_time = 0u;
  uint32_t previous_row = 0u;
  // Pick the next oldest (ready_ns,slot,token,branch). At most C*S*P*R comparisons;
  // unselected pending records and their original ages remain untouched.
  for (uint32_t j = 0; j < selected.count; j++) {
    unsigned long long next_time = ~0ull;
    uint32_t next_row = EXPERIMENTAL_MOE_PENDING_ROWS;
    for (uint32_t index = 0; index < EXPERIMENTAL_MOE_PENDING_ROWS; index++) {
      auto const row = experimental_moe_row(pending, index);
      if (!row.pending || row.op_id != static_cast<uint32_t>(selected.op_id) ||
          row.expert != selected.expert) continue;
      if (j != 0 && (row.ready_ns < previous_time ||
          (row.ready_ns == previous_time && index <= previous_row))) continue;
      if (row.ready_ns < next_time ||
          (row.ready_ns == next_time && index < next_row)) {
        next_time = row.ready_ns;
        next_row = index;
      }
    }
    uint32_t token_row = next_row / EXPERIMENTAL_MOE_MEMBER_BRANCHES;
    selected.slots[j] = token_row / EXPERIMENTAL_MOE_CHUNK_ROWS;
    selected.tokens[j] = token_row % EXPERIMENTAL_MOE_CHUNK_ROWS;
    selected.branches[j] = next_row % EXPERIMENTAL_MOE_MEMBER_BRANCHES;
    previous_time = next_time;
    previous_row = next_row;
  }
  experimental_moe_selection_stamp_DIAGNOSTIC_ONLY(timing_DIAGNOSTIC_ONLY, 3);
  if (timing_DIAGNOSTIC_ONLY != nullptr)
    timing_DIAGNOSTIC_ONLY->boundary_DIAGNOSTIC_ONLY[4] =
        timing_DIAGNOSTIC_ONLY->boundary_DIAGNOSTIC_ONLY[3];
  return selected;
}

// Single-expert policy: build every bin's statistics in one flat pass, choose
// the oldest eligible bin, then collect its first C members in one more pass.
// It intentionally does not sort the winning bin's members by readiness age.
// Unselected members keep their original readiness timestamps and pending bits.
NAS_MOE_SELECTION_INLINE ExperimentalMoeSelection experimental_moe_select_histogram(
    ExperimentalMoePendingSlot const (&pending)[EXPERIMENTAL_MOE_STATE_SLOTS],
    ExperimentalBatchOperator const (&operators)[EXPERIMENTAL_BATCH_OPERATORS],
    ExperimentalMoeSelectionScratch &scratch, unsigned long long now,
    uint32_t eligible_ops_TEST_ONLY = ~0u,
    ExperimentalMoeSelectionTiming *timing_DIAGNOSTIC_ONLY = nullptr) {
#ifndef NAS_INVESTIGATE_ALL_ROWS_TEST_ONLY
  (void)eligible_ops_TEST_ONLY;
#endif
  experimental_moe_selection_stamp_DIAGNOSTIC_ONLY(timing_DIAGNOSTIC_ONLY, 0);
  ExperimentalMoeSelection selected;
  uint32_t touched_count = 0u;

  // Phase 1: count every (concrete operation/layer, expert) bin once per row.
  // count[] starts at zero. A first touch records the bin, in flat row order,
  // and initializes oldest[]; stale timestamps need no full-array clearing.
  for (uint32_t index = 0; index < EXPERIMENTAL_MOE_PENDING_ROWS; ++index) {
    auto row = experimental_moe_row(pending, index);
    if (!row.pending) continue;
    auto const &op = operators[row.op_id];
    if (!op.present || !op.enabled) continue;
#ifdef NAS_INVESTIGATE_ALL_ROWS_TEST_ONLY
    if ((eligible_ops_TEST_ONLY & (1u << row.op_id)) == 0u) continue;
#endif
    uint32_t key = row.op_id * EXPERIMENTAL_MOE_EXPERTS + row.expert;
    if (scratch.count[key] == 0u) {
      scratch.touched[touched_count++] = key;
      scratch.oldest[key] = row.ready_ns;
    } else if (row.ready_ns < scratch.oldest[key]) {
      scratch.oldest[key] = row.ready_ns;
    }
    ++scratch.count[key];
  }
  experimental_moe_selection_stamp_DIAGNOSTIC_ONLY(timing_DIAGNOSTIC_ONLY, 1);

  // Phase 2: inspect only touched bins. Ties retain lower op_id, then the bin
  // whose FIRST flat member appeared earlier, exactly as in the old selector.
  // touched[] already supplies that final tie order; no extra index is needed.
  uint64_t best_time = UINT64_MAX;
  for (uint32_t i = 0; i < touched_count; ++i) {
    uint32_t key = scratch.touched[i];
    uint32_t op_id = key / EXPERIMENTAL_MOE_EXPERTS;
    auto const &op = operators[op_id];
    uint32_t count = scratch.count[key];
    uint64_t oldest = scratch.oldest[key];
    bool threshold_reached = count >= op.threshold;
    bool timeout_reached = now - oldest >= op.timeout_ns;
    bool earlier_tie = oldest == best_time && selected.op_id >= 0 &&
        op_id < static_cast<uint32_t>(selected.op_id);
    if ((threshold_reached || timeout_reached) &&
        (oldest < best_time || earlier_tie)) {
      best_time = oldest;
      selected.op_id = op_id;
      selected.expert = key % EXPERIMENTAL_MOE_EXPERTS;
      selected.group_count = count; // Uncapped: permits the >C diagnostic.
      selected.reason_DIAGNOSTIC_ONLY = threshold_reached ? 1u : 2u;
    }
  }
  experimental_moe_selection_stamp_DIAGNOSTIC_ONLY(timing_DIAGNOSTIC_ONLY, 2);

  // Phase 3: select the first C matching positions, without rescanning once
  // per member. Only dispatch later clears these bits; selection is read-only.
  if (selected.op_id >= 0) {
    uint32_t target = selected.group_count < EXPERIMENTAL_MOE_BATCH_CAPACITY
                          ? selected.group_count : EXPERIMENTAL_MOE_BATCH_CAPACITY;
    for (uint32_t index = 0; index < EXPERIMENTAL_MOE_PENDING_ROWS &&
         selected.count < target; ++index) {
      auto row = experimental_moe_row(pending, index);
      if (!row.pending || row.op_id != static_cast<uint32_t>(selected.op_id) ||
          row.expert != selected.expert) continue;
      uint32_t j = selected.count++;
      uint32_t token_row = index / EXPERIMENTAL_MOE_MEMBER_BRANCHES;
      selected.slots[j] = token_row / EXPERIMENTAL_MOE_CHUNK_ROWS;
      selected.tokens[j] = token_row % EXPERIMENTAL_MOE_CHUNK_ROWS;
      selected.branches[j] = index % EXPERIMENTAL_MOE_MEMBER_BRANCHES;
    }
  }
  experimental_moe_selection_stamp_DIAGNOSTIC_ONLY(timing_DIAGNOSTIC_ONLY, 3);

  // Phase 4: reset ONLY touched counts, including when no bin is eligible.
  // The next call therefore starts empty without clearing L*K*E entries.
  for (uint32_t i = 0; i < touched_count; ++i)
    scratch.count[scratch.touched[i]] = 0u;
  experimental_moe_selection_stamp_DIAGNOSTIC_ONLY(timing_DIAGNOSTIC_ONLY, 4);
  if (timing_DIAGNOSTIC_ONLY != nullptr) timing_DIAGNOSTIC_ONLY->groups_DIAGNOSTIC_ONLY = touched_count;
  return selected;
}

}} // namespace mirage::runtime
#undef NAS_MOE_SELECTION_INLINE
