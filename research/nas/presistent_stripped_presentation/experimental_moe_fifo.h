#pragma once
#include "experimental_moe_selection.h"
#ifdef __CUDACC__
#define NAS_MOE_FIFO_INLINE __host__ __device__ __forceinline__
#else
#define NAS_MOE_FIFO_INLINE inline
#endif

namespace mirage { namespace runtime {

constexpr unsigned long long EXPERIMENTAL_MOE_NO_DEADLINE = UINT64_MAX;

// The existing link identifies pending membership. UINT32_MAX terminates a
// linked bin, whereas DETACHED means the member does not belong to any bin.
constexpr uint32_t EXPERIMENTAL_MOE_FIFO_DETACHED = UINT32_MAX - 1u;

NAS_MOE_FIFO_INLINE uint32_t experimental_moe_member_index(
    uint32_t slot, uint32_t token, uint32_t branch) {
  return (slot * EXPERIMENTAL_MOE_CHUNK_ROWS + token) *
             EXPERIMENTAL_MOE_MEMBER_BRANCHES + branch;
}

// The launch initializer stripes this work across threads. Tests call it
// serially. First append initializes the head, tail and age of an empty bin.
NAS_MOE_FIFO_INLINE void experimental_moe_fifo_reset(
    ExperimentalMoeFifo &fifo, uint32_t first = 0, uint32_t stride = 1) {
  if (first == 0) fifo.active_count = 0;
  for (uint32_t key = first; key < EXPERIMENTAL_MOE_SELECTION_BINS; key += stride) {
    fifo.active_position[key] = 0;
  }
  for (uint32_t m = first; m < EXPERIMENTAL_MOE_PENDING_ROWS; m += stride)
    fifo.next[m] = EXPERIMENTAL_MOE_FIFO_DETACHED;
}

NAS_MOE_FIFO_INLINE bool experimental_moe_fifo_contains(
    ExperimentalMoeFifo const &fifo, uint32_t member) {
  return member < EXPERIMENTAL_MOE_PENDING_ROWS &&
         fifo.next[member] != EXPERIMENTAL_MOE_FIFO_DETACHED;
}

// These helpers run on the single controller, and also in the CPU/GPU tests.
// The caller establishes pending metadata before append and reserves a physical
// descriptor before selection. Selection itself never removes any work.
NAS_MOE_FIFO_INLINE bool experimental_moe_fifo_append(
    ExperimentalMoeFifo &fifo, uint32_t key, uint32_t member,
    unsigned long long ready_ns, uint32_t threshold = 0u,
    unsigned long long timeout_ns = 0u) {
  if (key >= EXPERIMENTAL_MOE_SELECTION_BINS ||
      member >= EXPERIMENTAL_MOE_PENDING_ROWS ||
      fifo.next[member] != EXPERIMENTAL_MOE_FIFO_DETACHED) return false;
  uint32_t position = fifo.active_position[key];
  if (position == 0u) {
    if (fifo.active_count >= EXPERIMENTAL_MOE_PENDING_ROWS) return false;
    uint32_t index = fifo.active_count++;
    // Threshold and timeout are immutable operation parameters. Capture once
    // when this bin becomes active; the winner scan needs no operator lookup.
    fifo.active[index] = {ready_ns, timeout_ns, key, threshold, 0u, 0u, 0u};
    position = index + 1u;
    fifo.active_position[key] = position;
    fifo.head[key] = member;
  } else {
    if (fifo.active[position - 1u].count == UINT16_MAX) return false;
    fifo.next[fifo.tail[key]] = member;
  }
  fifo.next[member] = UINT32_MAX;
  fifo.tail[key] = member;
  ++fifo.active[position - 1u].count;
  return true;
}

// Counts and oldest ages are already available. Scan only nonempty bins,
// then follow at most C links for the winner: O(active bins + C).
NAS_MOE_FIFO_INLINE ExperimentalMoeSelection experimental_moe_select_fifo(
    ExperimentalMoePendingSlot const (&pending)[EXPERIMENTAL_MOE_STATE_SLOTS],
    ExperimentalBatchOperator const (&operators)[EXPERIMENTAL_BATCH_OPERATORS],
    ExperimentalMoeFifo const &fifo, unsigned long long now,
    unsigned long long *next_bin_deadline = nullptr) {
  (void)pending;
  (void)operators;
  ExperimentalMoeSelection selected;
  uint64_t best_time = UINT64_MAX;
  uint32_t best_key = UINT32_MAX;
  unsigned long long earliest_deadline = EXPERIMENTAL_MOE_NO_DEADLINE;

  for (uint32_t i = 0; i < fifo.active_count; ++i) {
    auto const &bin = fifo.active[i];
    uint32_t key = bin.key;
    uint32_t op_id = key / EXPERIMENTAL_MOE_EXPERTS;
    uint32_t count = bin.count;
    uint64_t oldest = bin.oldest;
    bool threshold = count >= bin.threshold;
    auto timeout_ns = bin.timeout_ns;
    if (!threshold && now - oldest < timeout_ns) {
      // A winner's commit can change the head. Only a scan that finds no
      // winner supplies the next deadline to the controller.
      if (next_bin_deadline != nullptr && selected.op_id < 0) {
        auto deadline = oldest + timeout_ns;
        if (deadline < earliest_deadline) earliest_deadline = deadline;
      }
      continue;
    }
    // Equal ages use (op_id, expert), independent of active-list swaps.
    // Members of the selected bin leave in FIFO arrival order.
    if (oldest < best_time || (oldest == best_time && key < best_key)) {
      best_time = oldest;
      best_key = key;
      selected.op_id = op_id;
      selected.expert = key % EXPERIMENTAL_MOE_EXPERTS;
      selected.group_count = count;
      selected.active_bin_index = i;
    }
  }

  if (selected.op_id >= 0) {
    uint32_t target = selected.group_count < EXPERIMENTAL_MOE_BATCH_CAPACITY
                          ? selected.group_count : EXPERIMENTAL_MOE_BATCH_CAPACITY;
    uint32_t member = fifo.head[best_key];
    for (uint32_t j = 0; j < target; ++j) {
      uint32_t token_row = member / EXPERIMENTAL_MOE_MEMBER_BRANCHES;
      selected.slots[j] = token_row / EXPERIMENTAL_MOE_CHUNK_ROWS;
      selected.tokens[j] = token_row % EXPERIMENTAL_MOE_CHUNK_ROWS;
      selected.branches[j] = member % EXPERIMENTAL_MOE_MEMBER_BRANCHES;
      member = fifo.next[member];
    }
    selected.count = target;
  } else if (next_bin_deadline != nullptr) {
    *next_bin_deadline = earliest_deadline;
  }
  return selected;
}

// Commit only after the descriptor has captured all selected members. No
// other controller action can run between select and commit. Removing work
// leaves remaining_members unchanged until the worker completion is handled.
NAS_MOE_FIFO_INLINE bool experimental_moe_fifo_commit(
    ExperimentalMoeFifo &fifo,
    ExperimentalMoePendingSlot const (&pending)[EXPERIMENTAL_MOE_STATE_SLOTS],
    ExperimentalMoeSelection const &selected) {
  uint32_t i = selected.active_bin_index;
  if (selected.op_id < 0 || uint32_t(selected.op_id) >= EXPERIMENTAL_BATCH_OPERATORS ||
      selected.expert >= EXPERIMENTAL_MOE_EXPERTS || i >= fifo.active_count ||
      selected.count == 0u || selected.count > EXPERIMENTAL_MOE_BATCH_CAPACITY) return false;
  uint32_t key = uint32_t(selected.op_id) * EXPERIMENTAL_MOE_EXPERTS + selected.expert;
  auto &bin = fifo.active[i];
  if (bin.key != key || fifo.active_position[key] != i + 1u ||
      bin.count != selected.group_count || selected.count > bin.count) return false;
  // Verify the captured prefix before changing any links. A stale selection
  // must never detach another descriptor's rows or skip a new head.
  uint32_t next = fifo.head[key];
  for (uint32_t j = 0; j < selected.count; ++j) {
    if (selected.slots[j] >= EXPERIMENTAL_MOE_STATE_SLOTS ||
        selected.tokens[j] >= EXPERIMENTAL_MOE_CHUNK_ROWS ||
        selected.branches[j] >= EXPERIMENTAL_MOE_MEMBER_BRANCHES) return false;
    uint32_t member = experimental_moe_member_index(
        selected.slots[j], selected.tokens[j], selected.branches[j]);
    if (member != next || !experimental_moe_fifo_contains(fifo, member)) return false;
    next = fifo.next[member];
  }
  if (selected.count == selected.group_count) {
    if (next != UINT32_MAX) return false;
  } else if (!experimental_moe_fifo_contains(fifo, next)) {
    return false;
  }
  // Use the captured indices to avoid chasing the same links twice.
  fifo.head[key] = next;
  for (uint32_t j = 0; j < selected.count; ++j) {
    uint32_t member = experimental_moe_member_index(
        selected.slots[j], selected.tokens[j], selected.branches[j]);
    fifo.next[member] = EXPERIMENTAL_MOE_FIFO_DETACHED;
  }
  bin.count -= selected.count;
  if (bin.count == 0u) {
    fifo.tail[key] = UINT32_MAX;
    uint32_t last_index = --fifo.active_count;
    if (i != last_index) {
      fifo.active[i] = fifo.active[last_index];
      fifo.active_position[fifo.active[i].key] = i + 1u;
    }
    fifo.active_position[key] = 0u;
  } else {
    constexpr uint32_t members_per_slot =
        EXPERIMENTAL_MOE_CHUNK_ROWS * EXPERIMENTAL_MOE_MEMBER_BRANCHES;
    bin.oldest = pending[fifo.head[key] / members_per_slot].ready_ns;
  }
  return true;
}
}} // namespace mirage::runtime
#undef NAS_MOE_FIFO_INLINE
