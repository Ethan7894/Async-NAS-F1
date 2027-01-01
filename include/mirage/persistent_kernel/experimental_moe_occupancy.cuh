#pragma once

// Optional population measurements for the finite offline experiment. Only the
// scheduler's thread 0 touches this object. Workers and scheduling decisions do
// not read it. The host reads the buffer after the complete invocation finishes.
//
// A row moves through four measured populations:
//   pending W13 -> dispatched/unretired W13 -> ordinary work ->
//   pending W2  -> dispatched/unretired W2  -> ordinary work / context save.
// The unretired population includes queued, executing, and completed batches
// whose completion the scheduler has not finished handling.
// This recorder describes the demo's fixed FFN chain: SiLU separates W13/W2,
// and slot restart follows W2 retirement. It is not a generic overlapping-DAG
// accounting scheme. "Other active" is the residual ownership population; an
// ordinary consumer may already execute while its producer remains unretired.
#ifdef NAS_MOE_OCCUPANCY_DIAGNOSTIC_ONLY

#ifndef NAS_MOE_OCCUPANCY_INTERVAL_NS_DIAGNOSTIC_ONLY
#define NAS_MOE_OCCUPANCY_INTERVAL_NS_DIAGNOSTIC_ONLY 1000000ULL
#endif

__device__ __forceinline__ unsigned long long nas_moe_occupancy_clock_DIAGNOSTIC_ONLY() {
  unsigned long long now_DIAGNOSTIC_ONLY;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now_DIAGNOSTIC_ONLY)::"memory");
  return now_DIAGNOSTIC_ONLY;
}

struct NasMoeOccupancy_DIAGNOSTIC_ONLY {
  using Counter = unsigned long long;
  static constexpr Counter WORDS_DIAGNOSTIC_ONLY = 32;
  static constexpr Counter SAVED_STRIDE_DIAGNOSTIC_ONLY = 128;

  enum SnapshotKind : Counter {
    INITIAL = 0, BOOTSTRAP = 1, PROGRESS = 2, TIME = 3, FINAL = 4,
    ADMISSION_CLOSED = 5,
  };

  Counter *buffer_DIAGNOSTIC_ONLY;
  Counter slots_DIAGNOSTIC_ONLY, contexts_DIAGNOSTIC_ONLY, start_ns_DIAGNOSTIC_ONLY,
      last_ns_DIAGNOSTIC_ONLY, last_snapshot_ns_DIAGNOSTIC_ONLY;
  Counter records_DIAGNOSTIC_ONLY = 0, saved_DIAGNOSTIC_ONLY = 0, admitted_DIAGNOSTIC_ONLY = 0,
          active_DIAGNOSTIC_ONLY = 0;
  Counter pending_DIAGNOSTIC_ONLY[2] = {}, in_flight_DIAGNOSTIC_ONLY[2] = {};
  Counter pending_area_DIAGNOSTIC_ONLY[2] = {}, in_flight_area_DIAGNOSTIC_ONLY[2] = {};
  Counter active_area_DIAGNOSTIC_ONLY = 0, absolute_difference_area_DIAGNOSTIC_ONLY = 0;
  Counter squared_difference_area_DIAGNOSTIC_ONLY = 0;
  Counter batches_DIAGNOSTIC_ONLY[2] = {}, rows_DIAGNOSTIC_ONLY[2] = {},
          full_batches_DIAGNOSTIC_ONLY[2] = {};
  Counter timeout_batches_DIAGNOSTIC_ONLY[2] = {}, threshold_batches_DIAGNOSTIC_ONLY[2] = {};
  Counter ready_rows_DIAGNOSTIC_ONLY[2] = {}, retired_rows_DIAGNOSTIC_ONLY[2] = {},
          retired_batches_DIAGNOSTIC_ONLY[2] = {};

  __device__ __forceinline__ NasMoeOccupancy_DIAGNOSTIC_ONLY(int num_slots, int num_contexts)
      : slots_DIAGNOSTIC_ONLY(num_slots), contexts_DIAGNOSTIC_ONLY(num_contexts) {
    static_assert(NAS_MOE_OCCUPANCY_CAPACITY_DIAGNOSTIC_ONLY > 0,
                  "Occupancy output needs at least one record");
    require_request_slot_invariant_DIAGNOSTIC_ONLY(num_slots > 0 && num_contexts >= 0);
    buffer_DIAGNOSTIC_ONLY = reinterpret_cast<Counter *>(NAS_MOE_OCCUPANCY_ADDRESS_DIAGNOSTIC_ONLY);
    buffer_DIAGNOSTIC_ONLY[6] = 0u; // Clear publication before this invocation writes records.
    start_ns_DIAGNOSTIC_ONLY = last_ns_DIAGNOSTIC_ONLY = last_snapshot_ns_DIAGNOSTIC_ONLY =
        nas_moe_occupancy_clock_DIAGNOSTIC_ONLY();
    snapshot_DIAGNOSTIC_ONLY(INITIAL);
  }

  // Integrate the OLD populations up to the transition's timestamp. Integrals
  // are exact for the explicitly placed observation hooks, including long
  // intervals with no scheduler progress. No periodic polling is necessary.
  __device__ __forceinline__ void integrate_DIAGNOSTIC_ONLY(Counter now_DIAGNOSTIC_ONLY) {
    require_request_slot_invariant_DIAGNOSTIC_ONLY(
        now_DIAGNOSTIC_ONLY >= last_ns_DIAGNOSTIC_ONLY);
    Counter elapsed_DIAGNOSTIC_ONLY = now_DIAGNOSTIC_ONLY - last_ns_DIAGNOSTIC_ONLY;
    for (int stage_DIAGNOSTIC_ONLY = 0; stage_DIAGNOSTIC_ONLY < 2; stage_DIAGNOSTIC_ONLY++) {
      pending_area_DIAGNOSTIC_ONLY[stage_DIAGNOSTIC_ONLY] +=
          pending_DIAGNOSTIC_ONLY[stage_DIAGNOSTIC_ONLY] * elapsed_DIAGNOSTIC_ONLY;
      in_flight_area_DIAGNOSTIC_ONLY[stage_DIAGNOSTIC_ONLY] +=
          in_flight_DIAGNOSTIC_ONLY[stage_DIAGNOSTIC_ONLY] * elapsed_DIAGNOSTIC_ONLY;
    }
    active_area_DIAGNOSTIC_ONLY += active_DIAGNOSTIC_ONLY * elapsed_DIAGNOSTIC_ONLY;
    Counter difference_DIAGNOSTIC_ONLY = pending_DIAGNOSTIC_ONLY[0] >= pending_DIAGNOSTIC_ONLY[1]
                             ? pending_DIAGNOSTIC_ONLY[0] - pending_DIAGNOSTIC_ONLY[1]
                             : pending_DIAGNOSTIC_ONLY[1] - pending_DIAGNOSTIC_ONLY[0];
    absolute_difference_area_DIAGNOSTIC_ONLY += difference_DIAGNOSTIC_ONLY * elapsed_DIAGNOSTIC_ONLY;
    squared_difference_area_DIAGNOSTIC_ONLY +=
        difference_DIAGNOSTIC_ONLY * difference_DIAGNOSTIC_ONLY * elapsed_DIAGNOSTIC_ONLY;
    last_ns_DIAGNOSTIC_ONLY = now_DIAGNOSTIC_ONLY;
  }

  __device__ __forceinline__ void validate_DIAGNOSTIC_ONLY() const {
    require_request_slot_invariant_DIAGNOSTIC_ONLY(
        saved_DIAGNOSTIC_ONLY <= admitted_DIAGNOSTIC_ONLY &&
        admitted_DIAGNOSTIC_ONLY <= contexts_DIAGNOSTIC_ONLY &&
        active_DIAGNOSTIC_ONLY <= slots_DIAGNOSTIC_ONLY &&
        active_DIAGNOSTIC_ONLY == admitted_DIAGNOSTIC_ONLY - saved_DIAGNOSTIC_ONLY);
    Counter tracked_DIAGNOSTIC_ONLY = 0;
    for (int stage_DIAGNOSTIC_ONLY = 0; stage_DIAGNOSTIC_ONLY < 2; stage_DIAGNOSTIC_ONLY++) {
      require_request_slot_invariant_DIAGNOSTIC_ONLY(
          ready_rows_DIAGNOSTIC_ONLY[stage_DIAGNOSTIC_ONLY] >=
              rows_DIAGNOSTIC_ONLY[stage_DIAGNOSTIC_ONLY] &&
          rows_DIAGNOSTIC_ONLY[stage_DIAGNOSTIC_ONLY] >=
              retired_rows_DIAGNOSTIC_ONLY[stage_DIAGNOSTIC_ONLY] &&
          pending_DIAGNOSTIC_ONLY[stage_DIAGNOSTIC_ONLY] ==
              ready_rows_DIAGNOSTIC_ONLY[stage_DIAGNOSTIC_ONLY] -
              rows_DIAGNOSTIC_ONLY[stage_DIAGNOSTIC_ONLY] &&
          in_flight_DIAGNOSTIC_ONLY[stage_DIAGNOSTIC_ONLY] ==
              rows_DIAGNOSTIC_ONLY[stage_DIAGNOSTIC_ONLY] -
              retired_rows_DIAGNOSTIC_ONLY[stage_DIAGNOSTIC_ONLY]);
      tracked_DIAGNOSTIC_ONLY += pending_DIAGNOSTIC_ONLY[stage_DIAGNOSTIC_ONLY] +
                                 in_flight_DIAGNOSTIC_ONLY[stage_DIAGNOSTIC_ONLY];
    }
    // All other active slots are in ordinary tasks or waiting for their slot
    // completion/control handling. No context can occupy two measured stages.
    require_request_slot_invariant_DIAGNOSTIC_ONLY(
        tracked_DIAGNOSTIC_ONLY <= active_DIAGNOSTIC_ONLY);
  }

  __device__ __forceinline__ void snapshot_DIAGNOSTIC_ONLY(SnapshotKind kind) {
    Counter index_DIAGNOSTIC_ONLY = records_DIAGNOSTIC_ONLY++;
    last_snapshot_ns_DIAGNOSTIC_ONLY = last_ns_DIAGNOSTIC_ONLY;
    if (index_DIAGNOSTIC_ONLY >= NAS_MOE_OCCUPANCY_CAPACITY_DIAGNOSTIC_ONLY) return;
    Counter *record_DIAGNOSTIC_ONLY =
        buffer_DIAGNOSTIC_ONLY + (index_DIAGNOSTIC_ONLY + 1) * WORDS_DIAGNOSTIC_ONLY;
    record_DIAGNOSTIC_ONLY[0] = last_ns_DIAGNOSTIC_ONLY;
    record_DIAGNOSTIC_ONLY[1] = kind;
    record_DIAGNOSTIC_ONLY[2] = saved_DIAGNOSTIC_ONLY;
    record_DIAGNOSTIC_ONLY[3] = admitted_DIAGNOSTIC_ONLY;
    record_DIAGNOSTIC_ONLY[4] = active_DIAGNOSTIC_ONLY;
    record_DIAGNOSTIC_ONLY[5] = pending_DIAGNOSTIC_ONLY[0];
    record_DIAGNOSTIC_ONLY[6] = pending_DIAGNOSTIC_ONLY[1];
    record_DIAGNOSTIC_ONLY[7] = in_flight_DIAGNOSTIC_ONLY[0];
    record_DIAGNOSTIC_ONLY[8] = in_flight_DIAGNOSTIC_ONLY[1];
    record_DIAGNOSTIC_ONLY[9] = pending_area_DIAGNOSTIC_ONLY[0];
    record_DIAGNOSTIC_ONLY[10] = pending_area_DIAGNOSTIC_ONLY[1];
    record_DIAGNOSTIC_ONLY[11] = in_flight_area_DIAGNOSTIC_ONLY[0];
    record_DIAGNOSTIC_ONLY[12] = in_flight_area_DIAGNOSTIC_ONLY[1];
    record_DIAGNOSTIC_ONLY[13] = active_area_DIAGNOSTIC_ONLY;
    record_DIAGNOSTIC_ONLY[14] = absolute_difference_area_DIAGNOSTIC_ONLY;
    record_DIAGNOSTIC_ONLY[15] = squared_difference_area_DIAGNOSTIC_ONLY;
    record_DIAGNOSTIC_ONLY[16] = batches_DIAGNOSTIC_ONLY[0];
    record_DIAGNOSTIC_ONLY[17] = batches_DIAGNOSTIC_ONLY[1];
    record_DIAGNOSTIC_ONLY[18] = rows_DIAGNOSTIC_ONLY[0];
    record_DIAGNOSTIC_ONLY[19] = rows_DIAGNOSTIC_ONLY[1];
    record_DIAGNOSTIC_ONLY[20] = full_batches_DIAGNOSTIC_ONLY[0];
    record_DIAGNOSTIC_ONLY[21] = full_batches_DIAGNOSTIC_ONLY[1];
    record_DIAGNOSTIC_ONLY[22] = timeout_batches_DIAGNOSTIC_ONLY[0];
    record_DIAGNOSTIC_ONLY[23] = timeout_batches_DIAGNOSTIC_ONLY[1];
    record_DIAGNOSTIC_ONLY[24] = threshold_batches_DIAGNOSTIC_ONLY[0];
    record_DIAGNOSTIC_ONLY[25] = threshold_batches_DIAGNOSTIC_ONLY[1];
    record_DIAGNOSTIC_ONLY[26] = ready_rows_DIAGNOSTIC_ONLY[0];
    record_DIAGNOSTIC_ONLY[27] = ready_rows_DIAGNOSTIC_ONLY[1];
    record_DIAGNOSTIC_ONLY[28] = retired_rows_DIAGNOSTIC_ONLY[0];
    record_DIAGNOSTIC_ONLY[29] = retired_rows_DIAGNOSTIC_ONLY[1];
    record_DIAGNOSTIC_ONLY[30] = retired_batches_DIAGNOSTIC_ONLY[0];
    record_DIAGNOSTIC_ONLY[31] = retired_batches_DIAGNOSTIC_ONLY[1];
  }

  __device__ __forceinline__ void maybe_time_snapshot_DIAGNOSTIC_ONLY() {
    // Opportunistic time snapshots use an existing transition's timestamp.
    // Their spacing may exceed the interval during idle periods; the integrals
    // still cover the entire interval. Set the interval to zero to disable.
    if (NAS_MOE_OCCUPANCY_INTERVAL_NS_DIAGNOSTIC_ONLY != 0u &&
        last_ns_DIAGNOSTIC_ONLY - last_snapshot_ns_DIAGNOSTIC_ONLY >=
            NAS_MOE_OCCUPANCY_INTERVAL_NS_DIAGNOSTIC_ONLY) {
      snapshot_DIAGNOSTIC_ONLY(TIME);
    }
  }

  __device__ __forceinline__ void ready_DIAGNOSTIC_ONLY(uint32_t stage_DIAGNOSTIC_ONLY) {
    require_request_slot_invariant_DIAGNOSTIC_ONLY(stage_DIAGNOSTIC_ONLY < 2u);
    // Retirement may already have been observed after the decision timestamp.
    integrate_DIAGNOSTIC_ONLY(nas_moe_occupancy_clock_DIAGNOSTIC_ONLY());
    pending_DIAGNOSTIC_ONLY[stage_DIAGNOSTIC_ONLY]++;
    ready_rows_DIAGNOSTIC_ONLY[stage_DIAGNOSTIC_ONLY]++;
    validate_DIAGNOSTIC_ONLY();
    maybe_time_snapshot_DIAGNOSTIC_ONLY();
  }

  __device__ __forceinline__ void dispatch_DIAGNOSTIC_ONLY(
      uint32_t stage_DIAGNOSTIC_ONLY, uint32_t count, uint32_t reason) {
    require_request_slot_invariant_DIAGNOSTIC_ONLY(
        stage_DIAGNOSTIC_ONLY < 2u && count > 0u && count <= EXPERIMENTAL_MOE_BATCH_CAPACITY &&
        pending_DIAGNOSTIC_ONLY[stage_DIAGNOSTIC_ONLY] >= count && (reason == 1u || reason == 2u));
    integrate_DIAGNOSTIC_ONLY(nas_moe_occupancy_clock_DIAGNOSTIC_ONLY());
    // Observation boundary: all selected pending flags have just been cleared.
    // Treat this short clear loop as one batch transition, before publication.
    pending_DIAGNOSTIC_ONLY[stage_DIAGNOSTIC_ONLY] -= count;
    in_flight_DIAGNOSTIC_ONLY[stage_DIAGNOSTIC_ONLY] += count;
    batches_DIAGNOSTIC_ONLY[stage_DIAGNOSTIC_ONLY]++;
    rows_DIAGNOSTIC_ONLY[stage_DIAGNOSTIC_ONLY] += count;
    full_batches_DIAGNOSTIC_ONLY[stage_DIAGNOSTIC_ONLY] += count == EXPERIMENTAL_MOE_BATCH_CAPACITY;
    threshold_batches_DIAGNOSTIC_ONLY[stage_DIAGNOSTIC_ONLY] += reason == 1u;
    timeout_batches_DIAGNOSTIC_ONLY[stage_DIAGNOSTIC_ONLY] += reason == 2u;
    validate_DIAGNOSTIC_ONLY();
    maybe_time_snapshot_DIAGNOSTIC_ONLY();
  }

  __device__ __forceinline__ void retire_DIAGNOSTIC_ONLY(uint32_t stage_DIAGNOSTIC_ONLY, uint32_t count) {
    require_request_slot_invariant_DIAGNOSTIC_ONLY(
        stage_DIAGNOSTIC_ONLY < 2u && count > 0u &&
        in_flight_DIAGNOSTIC_ONLY[stage_DIAGNOSTIC_ONLY] >= count);
    integrate_DIAGNOSTIC_ONLY(nas_moe_occupancy_clock_DIAGNOSTIC_ONLY());
    // All logical members have been released and the descriptor is now free.
    in_flight_DIAGNOSTIC_ONLY[stage_DIAGNOSTIC_ONLY] -= count;
    retired_rows_DIAGNOSTIC_ONLY[stage_DIAGNOSTIC_ONLY] += count;
    retired_batches_DIAGNOSTIC_ONLY[stage_DIAGNOSTIC_ONLY]++;
    validate_DIAGNOSTIC_ONLY();
    maybe_time_snapshot_DIAGNOSTIC_ONLY();
  }

  __device__ __forceinline__ void control_DIAGNOSTIC_ONLY(
      uint32_t new_active, uint32_t new_admitted, bool bootstrap) {
    integrate_DIAGNOSTIC_ONLY(nas_moe_occupancy_clock_DIAGNOSTIC_ONLY());
    bool admission_just_closed_DIAGNOSTIC_ONLY =
        admitted_DIAGNOSTIC_ONLY < contexts_DIAGNOSTIC_ONLY && new_admitted == contexts_DIAGNOSTIC_ONLY;
    // Called only for bootstrap or a slot completion. Stores that save the old
    // result and admit its replacement have finished when this hook executes.
    if (!bootstrap) saved_DIAGNOSTIC_ONLY++;
    active_DIAGNOSTIC_ONLY = new_active;
    admitted_DIAGNOSTIC_ONLY = new_admitted;
    validate_DIAGNOSTIC_ONLY();
    if (bootstrap) snapshot_DIAGNOSTIC_ONLY(BOOTSTRAP);
    else if (admission_just_closed_DIAGNOSTIC_ONLY) snapshot_DIAGNOSTIC_ONLY(ADMISSION_CLOSED);
    else if (saved_DIAGNOSTIC_ONLY % SAVED_STRIDE_DIAGNOSTIC_ONLY == 0u)
      snapshot_DIAGNOSTIC_ONLY(PROGRESS);
    else maybe_time_snapshot_DIAGNOSTIC_ONLY();
  }

  __device__ __forceinline__ void finish_DIAGNOSTIC_ONLY() {
    integrate_DIAGNOSTIC_ONLY(nas_moe_occupancy_clock_DIAGNOSTIC_ONLY());
    validate_DIAGNOSTIC_ONLY();
    require_request_slot_invariant_DIAGNOSTIC_ONLY(
        saved_DIAGNOSTIC_ONLY == contexts_DIAGNOSTIC_ONLY &&
        admitted_DIAGNOSTIC_ONLY == contexts_DIAGNOSTIC_ONLY && active_DIAGNOSTIC_ONLY == 0u &&
        pending_DIAGNOSTIC_ONLY[0] == 0u && pending_DIAGNOSTIC_ONLY[1] == 0u &&
        in_flight_DIAGNOSTIC_ONLY[0] == 0u && in_flight_DIAGNOSTIC_ONLY[1] == 0u);
    for (int stage_DIAGNOSTIC_ONLY = 0; stage_DIAGNOSTIC_ONLY < 2; stage_DIAGNOSTIC_ONLY++) {
      require_request_slot_invariant_DIAGNOSTIC_ONLY(
          ready_rows_DIAGNOSTIC_ONLY[stage_DIAGNOSTIC_ONLY] == contexts_DIAGNOSTIC_ONLY &&
          rows_DIAGNOSTIC_ONLY[stage_DIAGNOSTIC_ONLY] == contexts_DIAGNOSTIC_ONLY &&
          retired_rows_DIAGNOSTIC_ONLY[stage_DIAGNOSTIC_ONLY] == contexts_DIAGNOSTIC_ONLY &&
          batches_DIAGNOSTIC_ONLY[stage_DIAGNOSTIC_ONLY] ==
              retired_batches_DIAGNOSTIC_ONLY[stage_DIAGNOSTIC_ONLY] &&
          batches_DIAGNOSTIC_ONLY[stage_DIAGNOSTIC_ONLY] ==
              threshold_batches_DIAGNOSTIC_ONLY[stage_DIAGNOSTIC_ONLY] +
                  timeout_batches_DIAGNOSTIC_ONLY[stage_DIAGNOSTIC_ONLY]);
    }
    snapshot_DIAGNOSTIC_ONLY(FINAL);
    buffer_DIAGNOSTIC_ONLY[0] = records_DIAGNOSTIC_ONLY;
    buffer_DIAGNOSTIC_ONLY[1] = records_DIAGNOSTIC_ONLY > NAS_MOE_OCCUPANCY_CAPACITY_DIAGNOSTIC_ONLY;
    buffer_DIAGNOSTIC_ONLY[2] = start_ns_DIAGNOSTIC_ONLY;
    buffer_DIAGNOSTIC_ONLY[3] = last_ns_DIAGNOSTIC_ONLY;
    buffer_DIAGNOSTIC_ONLY[4] = NAS_MOE_OCCUPANCY_CAPACITY_DIAGNOSTIC_ONLY;
    buffer_DIAGNOSTIC_ONLY[5] = 1u; // Schema version: one header row and 32-word snapshots.
    buffer_DIAGNOSTIC_ONLY[7] = WORDS_DIAGNOSTIC_ONLY;
    buffer_DIAGNOSTIC_ONLY[8] = SAVED_STRIDE_DIAGNOSTIC_ONLY;
    buffer_DIAGNOSTIC_ONLY[9] = NAS_MOE_OCCUPANCY_INTERVAL_NS_DIAGNOSTIC_ONLY;
    buffer_DIAGNOSTIC_ONLY[10] = slots_DIAGNOSTIC_ONLY;
    buffer_DIAGNOSTIC_ONLY[11] = contexts_DIAGNOSTIC_ONLY;
    for (Counter i_DIAGNOSTIC_ONLY = 12; i_DIAGNOSTIC_ONLY < WORDS_DIAGNOSTIC_ONLY; i_DIAGNOSTIC_ONLY++)
      buffer_DIAGNOSTIC_ONLY[i_DIAGNOSTIC_ONLY] = 0u;
    __threadfence();
    buffer_DIAGNOSTIC_ONLY[6] = 1u; // Publish once; host synchronization is still required.
  }
};

#else

// Keep call sites readable. With instrumentation disabled the empty recorder
// and all of these methods compile away, including their timestamp arguments.
struct NasMoeOccupancy_DIAGNOSTIC_ONLY {
  __device__ __forceinline__ NasMoeOccupancy_DIAGNOSTIC_ONLY(int, int) {}
  __device__ __forceinline__ void ready_DIAGNOSTIC_ONLY(uint32_t) {}
  __device__ __forceinline__ void dispatch_DIAGNOSTIC_ONLY(uint32_t, uint32_t, uint32_t) {}
  __device__ __forceinline__ void retire_DIAGNOSTIC_ONLY(uint32_t, uint32_t) {}
  __device__ __forceinline__ void control_DIAGNOSTIC_ONLY(uint32_t, uint32_t, bool) {}
  __device__ __forceinline__ void finish_DIAGNOSTIC_ONLY() {}
};

#endif
