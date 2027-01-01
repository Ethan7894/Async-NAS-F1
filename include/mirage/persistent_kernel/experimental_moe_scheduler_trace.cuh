#pragma once
// Optional aggregate diagnostics. One controller accumulates these counts and
// writes the eight words once, after the final decision. Idle polls add no
// timeline records.
#ifdef NAS_MOE_WAKE_STATS_ADDRESS_DIAGNOSTIC_ONLY
static_assert(NAS_SELECTOR_FIFO, "Wake counters measure the FIFO scheduler");
struct NasSchedulerWakeStats_DIAGNOSTIC_ONLY {
  unsigned long long probes_DIAGNOSTIC_ONLY[5]{}; // Idle miss, completion, control, deadline, host.
  unsigned long long decisions_DIAGNOSTIC_ONLY = 0, fifo_scans_DIAGNOSTIC_ONLY = 0,
                     published_DIAGNOSTIC_ONLY = 0;

  __device__ void finish_DIAGNOSTIC_ONLY() const {
    auto *out_DIAGNOSTIC_ONLY = (unsigned long long *)(NAS_MOE_WAKE_STATS_ADDRESS_DIAGNOSTIC_ONLY);
    for (int i_DIAGNOSTIC_ONLY = 0; i_DIAGNOSTIC_ONLY < 5; ++i_DIAGNOSTIC_ONLY)
      out_DIAGNOSTIC_ONLY[i_DIAGNOSTIC_ONLY] = probes_DIAGNOSTIC_ONLY[i_DIAGNOSTIC_ONLY];
    out_DIAGNOSTIC_ONLY[5] = decisions_DIAGNOSTIC_ONLY;
    out_DIAGNOSTIC_ONLY[6] = fifo_scans_DIAGNOSTIC_ONLY;
    out_DIAGNOSTIC_ONLY[7] = published_DIAGNOSTIC_ONLY;
  }
};
#endif

// Optional, single-writer scheduler timeline. Only the controller's thread 0
// writes this buffer; the host reads it after the entire invocation completes.
// No per-record atomic, fence, or cross-worker synchronization is needed.
#ifdef NAS_LATENCY_DIAGNOSTIC_ONLY
enum NasSchedulerTraceKind {
  NAS_SCHED_POLL_COMPLETION_DIAGNOSTIC_ONLY = 1,
  NAS_SCHED_HANDLE_COMPLETION_DIAGNOSTIC_ONLY = 2,
  NAS_SCHED_COMPLETE_LOGICAL_DIAGNOSTIC_ONLY = 3,
  NAS_SCHED_POLL_CONTROL_DIAGNOSTIC_ONLY = 4,
  NAS_SCHED_HANDLE_CONTROL_DIAGNOSTIC_ONLY = 5,
  NAS_SCHED_DISPATCH_DIAGNOSTIC_ONLY = 6,
  NAS_SCHED_BACKOFF_DIAGNOSTIC_ONLY = 7,
};

// A successful attempt spans two disjoint intervals. Count it once, after
// publication, charging just the time spent preparing and publishing its batch.
__device__ __forceinline__ void nas_scheduler_prepare_end_DIAGNOSTIC_ONLY(
    unsigned long long begin, int index_DIAGNOSTIC_ONLY, ExperimentalMoeState &state) {
  auto elapsed_DIAGNOSTIC_ONLY = nas_probe::clock_DIAGNOSTIC_ONLY() - begin;
  if (index_DIAGNOSTIC_ONLY < 0)
    nas_probe::scope_elapsed_DIAGNOSTIC_ONLY(
        NAS_SCHED_DISPATCH_DIAGNOSTIC_ONLY, false, elapsed_DIAGNOSTIC_ONLY);
  else state.prepare_duration_ns_DIAGNOSTIC_ONLY[index_DIAGNOSTIC_ONLY] = elapsed_DIAGNOSTIC_ONLY;
}

__device__ __forceinline__ void nas_scheduler_publish_end_DIAGNOSTIC_ONLY(
    unsigned long long begin, PreparedDispatch const &entry,
    ExperimentalMoeState const &state) {
  auto elapsed_DIAGNOSTIC_ONLY = nas_probe::clock_DIAGNOSTIC_ONLY() - begin;
  nas_probe::scope_elapsed_DIAGNOSTIC_ONLY(NAS_SCHED_DISPATCH_DIAGNOSTIC_ONLY, true,
      state.prepare_duration_ns_DIAGNOSTIC_ONLY[entry.descriptor_index] + elapsed_DIAGNOSTIC_ONLY);
}

#define NAS_SCHED_TRACE_INIT_DIAGNOSTIC_ONLY() \
  (nas_probe::buffer_DIAGNOSTIC_ONLY(nas_probe::HEADER)[2] = nas_probe::clock_DIAGNOSTIC_ONLY())
#define NAS_SCHED_TRACE_LOOP_DIAGNOSTIC_ONLY() (++nas_probe::buffer_DIAGNOSTIC_ONLY(nas_probe::HEADER)[4])
#define NAS_SCHED_TRACE_BEGIN_DIAGNOSTIC_ONLY(name) auto name = nas_probe::clock_DIAGNOSTIC_ONLY()
#define NAS_SCHED_TRACE_END_DIAGNOSTIC_ONLY(name, kind, result, subject, epoch, sequence) \
  nas_probe::scope_DIAGNOSTIC_ONLY(kind, (result) != 0, name, nas_probe::clock_DIAGNOSTIC_ONLY())
#define NAS_SCHED_PREPARE_END_DIAGNOSTIC_ONLY(name, index_DIAGNOSTIC_ONLY, state) \
  nas_scheduler_prepare_end_DIAGNOSTIC_ONLY(name, index_DIAGNOSTIC_ONLY, state)
#define NAS_SCHED_PUBLISH_END_DIAGNOSTIC_ONLY(name, entry, state) \
  nas_scheduler_publish_end_DIAGNOSTIC_ONLY(name, entry, state)
#define NAS_SCHED_TRACE_FINISH_DIAGNOSTIC_ONLY() \
  (nas_probe::buffer_DIAGNOSTIC_ONLY(nas_probe::HEADER)[3] = nas_probe::clock_DIAGNOSTIC_ONLY())
#elif defined(NAS_MOE_SCHEDULER_TRACE_DIAGNOSTIC_ONLY)
enum NasSchedulerTraceKind {
  NAS_SCHED_POLL_COMPLETION_DIAGNOSTIC_ONLY = 1,
  NAS_SCHED_HANDLE_COMPLETION_DIAGNOSTIC_ONLY = 2,
  NAS_SCHED_COMPLETE_LOGICAL_DIAGNOSTIC_ONLY = 3,
  NAS_SCHED_POLL_CONTROL_DIAGNOSTIC_ONLY = 4,
  NAS_SCHED_HANDLE_CONTROL_DIAGNOSTIC_ONLY = 5,
  NAS_SCHED_PREPARE_DIAGNOSTIC_ONLY = 6,
  NAS_SCHED_BACKOFF_DIAGNOSTIC_ONLY = 7,
  NAS_SCHED_PUBLISH_DIAGNOSTIC_ONLY = 8,
};

__device__ __forceinline__ unsigned long long nas_scheduler_trace_clock_DIAGNOSTIC_ONLY() {
  unsigned long long now_DIAGNOSTIC_ONLY;
  // The compiler memory barrier keeps memory work inside its timed scope.
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now_DIAGNOSTIC_ONLY)::"memory");
  return now_DIAGNOSTIC_ONLY;
}

struct NasSchedulerTrace_DIAGNOSTIC_ONLY {
  unsigned long long *buffer_DIAGNOSTIC_ONLY;
  unsigned long long count_DIAGNOSTIC_ONLY = 0, loops_DIAGNOSTIC_ONLY = 0, start_ns_DIAGNOSTIC_ONLY;
  unsigned int sm_DIAGNOSTIC_ONLY;

  __device__ __forceinline__ NasSchedulerTrace_DIAGNOSTIC_ONLY() {
    buffer_DIAGNOSTIC_ONLY =
        reinterpret_cast<unsigned long long *>(NAS_SCHEDULER_TRACE_ADDRESS_DIAGNOSTIC_ONLY);
    asm volatile("mov.u32 %0, %%smid;" : "=r"(sm_DIAGNOSTIC_ONLY));
    start_ns_DIAGNOSTIC_ONLY = nas_scheduler_trace_clock_DIAGNOSTIC_ONLY();
  }

  __device__ __forceinline__ void append_DIAGNOSTIC_ONLY(
      unsigned long long start, unsigned long long end, unsigned int kind,
      unsigned long long result, unsigned long long subject,
      unsigned long long epoch, unsigned long long batch_sequence) {
    auto index_DIAGNOSTIC_ONLY = count_DIAGNOSTIC_ONLY++;
    // Keep counting on overflow, but never overwrite an earlier record.
    if (index_DIAGNOSTIC_ONLY >= NAS_SCHEDULER_TRACE_CAPACITY_DIAGNOSTIC_ONLY) return;
    auto *r_DIAGNOSTIC_ONLY = buffer_DIAGNOSTIC_ONLY + (index_DIAGNOSTIC_ONLY + 2) * 8;
    r_DIAGNOSTIC_ONLY[0] = start;
    r_DIAGNOSTIC_ONLY[1] = end;
    r_DIAGNOSTIC_ONLY[2] = kind;
    r_DIAGNOSTIC_ONLY[3] = result;
    r_DIAGNOSTIC_ONLY[4] = subject; // DataId for completion, EventId for control, worker for publication.
    r_DIAGNOSTIC_ONLY[5] = epoch;
    r_DIAGNOSTIC_ONLY[6] = batch_sequence; // Distinct from a member's slot epoch.
    r_DIAGNOSTIC_ONLY[7] = loops_DIAGNOSTIC_ONLY;
  }

  __device__ __forceinline__ void finish_DIAGNOSTIC_ONLY() {
    auto end_ns_DIAGNOSTIC_ONLY = nas_scheduler_trace_clock_DIAGNOSTIC_ONLY();
    buffer_DIAGNOSTIC_ONLY[0] = count_DIAGNOSTIC_ONLY;
    buffer_DIAGNOSTIC_ONLY[1] = count_DIAGNOSTIC_ONLY > NAS_SCHEDULER_TRACE_CAPACITY_DIAGNOSTIC_ONLY;
    buffer_DIAGNOSTIC_ONLY[2] = start_ns_DIAGNOSTIC_ONLY;
    buffer_DIAGNOSTIC_ONLY[3] = end_ns_DIAGNOSTIC_ONLY;
    buffer_DIAGNOSTIC_ONLY[4] = loops_DIAGNOSTIC_ONLY;
    buffer_DIAGNOSTIC_ONLY[5] = NAS_SCHEDULER_TRACE_CAPACITY_DIAGNOSTIC_ONLY;
    buffer_DIAGNOSTIC_ONLY[6] = 2; // Version 2 records separate preparation and publication spans.
    buffer_DIAGNOSTIC_ONLY[8] = sm_DIAGNOSTIC_ONLY;
    buffer_DIAGNOSTIC_ONLY[9] = blockIdx.x;
    buffer_DIAGNOSTIC_ONLY[10] = threadIdx.x;
    // Publish once on controller shutdown. Host synchronization is required
    // before reading; this is not a live producer/consumer ring.
    __threadfence();
    buffer_DIAGNOSTIC_ONLY[7] = 1;
  }
};

#define NAS_SCHED_TRACE_INIT_DIAGNOSTIC_ONLY() \
  NasSchedulerTrace_DIAGNOSTIC_ONLY scheduler_trace_DIAGNOSTIC_ONLY
#define NAS_SCHED_TRACE_LOOP_DIAGNOSTIC_ONLY() (++scheduler_trace_DIAGNOSTIC_ONLY.loops_DIAGNOSTIC_ONLY)
#define NAS_SCHED_TRACE_BEGIN_DIAGNOSTIC_ONLY(name) \
  auto name = nas_scheduler_trace_clock_DIAGNOSTIC_ONLY()
#define NAS_SCHED_TRACE_END_DIAGNOSTIC_ONLY(name, kind, result, subject, epoch, sequence) \
  do { \
    auto end_DIAGNOSTIC_ONLY = nas_scheduler_trace_clock_DIAGNOSTIC_ONLY(); \
    scheduler_trace_DIAGNOSTIC_ONLY.append_DIAGNOSTIC_ONLY( \
        name, end_DIAGNOSTIC_ONLY, kind, result, subject, epoch, sequence); \
  } while (0)
#define NAS_SCHED_PREPARE_END_DIAGNOSTIC_ONLY(name, index_DIAGNOSTIC_ONLY, state) \
  NAS_SCHED_TRACE_END_DIAGNOSTIC_ONLY(name, NAS_SCHED_PREPARE_DIAGNOSTIC_ONLY, \
      (index_DIAGNOSTIC_ONLY) >= 0, DATA_INVALID_ID, 0, \
      (index_DIAGNOSTIC_ONLY) >= 0 ? (state).batches[index_DIAGNOSTIC_ONLY].sequence : 0)
#define NAS_SCHED_PUBLISH_END_DIAGNOSTIC_ONLY(name, entry, state) \
  NAS_SCHED_TRACE_END_DIAGNOSTIC_ONLY(name, NAS_SCHED_PUBLISH_DIAGNOSTIC_ONLY, 1, (entry).worker, 0, \
                      (state).batches[(entry).descriptor_index].sequence)
#define NAS_SCHED_TRACE_FINISH_DIAGNOSTIC_ONLY() scheduler_trace_DIAGNOSTIC_ONLY.finish_DIAGNOSTIC_ONLY()
#else
// Compile away every timestamp, metadata expression, and trace write.
#define NAS_SCHED_TRACE_INIT_DIAGNOSTIC_ONLY() ((void)0)
#define NAS_SCHED_TRACE_LOOP_DIAGNOSTIC_ONLY() ((void)0)
#define NAS_SCHED_TRACE_BEGIN_DIAGNOSTIC_ONLY(name) ((void)0)
#define NAS_SCHED_TRACE_END_DIAGNOSTIC_ONLY(...) ((void)0)
#define NAS_SCHED_PREPARE_END_DIAGNOSTIC_ONLY(...) ((void)0)
#define NAS_SCHED_PUBLISH_END_DIAGNOSTIC_ONLY(...) ((void)0)
#define NAS_SCHED_TRACE_FINISH_DIAGNOSTIC_ONLY() ((void)0)
#endif
