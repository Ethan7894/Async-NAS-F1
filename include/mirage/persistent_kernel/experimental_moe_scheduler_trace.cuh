#pragma once
// Optional aggregate diagnostics. One controller accumulates these counts and
// writes the eight words once, after the final decision. Idle polls add no
// timeline records.
#ifdef NAS_MOE_WAKE_STATS_ADDRESS
static_assert(NAS_SELECTOR_FIFO, "Wake counters measure the FIFO scheduler");
struct NasSchedulerWakeStats {
  unsigned long long probes[5]{}; // Idle miss, completion, control, deadline, host.
  unsigned long long decisions = 0, fifo_scans = 0, published = 0;

  __device__ void finish() const {
    auto *out = (unsigned long long *)(NAS_MOE_WAKE_STATS_ADDRESS);
    for (int i = 0; i < 5; ++i) out[i] = probes[i];
    out[5] = decisions;
    out[6] = fifo_scans;
    out[7] = published;
  }
};
#endif

// Optional, single-writer scheduler timeline. Only the controller's thread 0
// writes this buffer; the host reads it after the entire invocation completes.
// No per-record atomic, fence, or cross-worker synchronization is needed.
#ifdef NAS_LATENCY_DIAGNOSTIC
enum NasSchedulerTraceKind {
  NAS_SCHED_POLL_COMPLETION = 1,
  NAS_SCHED_HANDLE_COMPLETION = 2,
  NAS_SCHED_COMPLETE_LOGICAL = 3,
  NAS_SCHED_POLL_CONTROL = 4,
  NAS_SCHED_HANDLE_CONTROL = 5,
  NAS_SCHED_DISPATCH = 6,
  NAS_SCHED_BACKOFF = 7,
};

// A successful attempt spans two disjoint intervals. Count it once, after
// publication, charging just the time spent preparing and publishing its batch.
__device__ __forceinline__ void nas_scheduler_prepare_end(
    unsigned long long begin, int index, ExperimentalMoeState &state) {
  auto elapsed = nas_probe::clock() - begin;
  if (index < 0) nas_probe::scope_elapsed(NAS_SCHED_DISPATCH, false, elapsed);
  else state.prepare_duration_ns[index] = elapsed;
}

__device__ __forceinline__ void nas_scheduler_publish_end(
    unsigned long long begin, PreparedDispatch const &entry,
    ExperimentalMoeState const &state) {
  auto elapsed = nas_probe::clock() - begin;
  nas_probe::scope_elapsed(NAS_SCHED_DISPATCH, true,
                           state.prepare_duration_ns[entry.descriptor_index] + elapsed);
}

#define NAS_SCHED_TRACE_INIT() (nas_probe::buffer(nas_probe::HEADER)[2] = nas_probe::clock())
#define NAS_SCHED_TRACE_LOOP() (++nas_probe::buffer(nas_probe::HEADER)[4])
#define NAS_SCHED_TRACE_BEGIN(name) auto name = nas_probe::clock()
#define NAS_SCHED_TRACE_END(name, kind, result, subject, epoch, sequence) \
  nas_probe::scope(kind, (result) != 0, name, nas_probe::clock())
#define NAS_SCHED_PREPARE_END(name, index, state) nas_scheduler_prepare_end(name, index, state)
#define NAS_SCHED_PUBLISH_END(name, entry, state) nas_scheduler_publish_end(name, entry, state)
#define NAS_SCHED_TRACE_FINISH() (nas_probe::buffer(nas_probe::HEADER)[3] = nas_probe::clock())
#elif defined(NAS_MOE_SCHEDULER_TRACE)
enum NasSchedulerTraceKind {
  NAS_SCHED_POLL_COMPLETION = 1,
  NAS_SCHED_HANDLE_COMPLETION = 2,
  NAS_SCHED_COMPLETE_LOGICAL = 3,
  NAS_SCHED_POLL_CONTROL = 4,
  NAS_SCHED_HANDLE_CONTROL = 5,
  NAS_SCHED_PREPARE = 6,
  NAS_SCHED_BACKOFF = 7,
  NAS_SCHED_PUBLISH = 8,
};

__device__ __forceinline__ unsigned long long nas_scheduler_trace_clock() {
  unsigned long long now;
  // The compiler memory barrier keeps memory work inside its timed scope.
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now) :: "memory");
  return now;
}

struct NasSchedulerTrace {
  unsigned long long *buffer;
  unsigned long long count = 0, loops = 0, start_ns;
  unsigned int sm;

  __device__ __forceinline__ NasSchedulerTrace() {
    buffer = reinterpret_cast<unsigned long long *>(NAS_SCHEDULER_TRACE_ADDRESS);
    asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
    start_ns = nas_scheduler_trace_clock();
  }

  __device__ __forceinline__ void append(
      unsigned long long start, unsigned long long end, unsigned int kind,
      unsigned long long result, unsigned long long subject,
      unsigned long long epoch, unsigned long long batch_sequence) {
    auto index = count++;
    // Keep counting on overflow, but never overwrite an earlier record.
    if (index >= NAS_SCHEDULER_TRACE_CAPACITY) return;
    auto *r = buffer + (index + 2) * 8;
    r[0] = start;
    r[1] = end;
    r[2] = kind;
    r[3] = result;
    r[4] = subject; // DataId for completion, EventId for control, worker for publication.
    r[5] = epoch;
    r[6] = batch_sequence; // Distinct from a member's slot epoch.
    r[7] = loops;
  }

  __device__ __forceinline__ void finish() {
    auto end_ns = nas_scheduler_trace_clock();
    buffer[0] = count;
    buffer[1] = count > NAS_SCHEDULER_TRACE_CAPACITY;
    buffer[2] = start_ns;
    buffer[3] = end_ns;
    buffer[4] = loops;
    buffer[5] = NAS_SCHEDULER_TRACE_CAPACITY;
    buffer[6] = 2; // Version 2 records separate preparation and publication spans.
    buffer[8] = sm;
    buffer[9] = blockIdx.x;
    buffer[10] = threadIdx.x;
    // Publish once on controller shutdown. Host synchronization is required
    // before reading; this is not a live producer/consumer ring.
    __threadfence();
    buffer[7] = 1;
  }
};

#define NAS_SCHED_TRACE_INIT() NasSchedulerTrace scheduler_trace
#define NAS_SCHED_TRACE_LOOP() (++scheduler_trace.loops)
#define NAS_SCHED_TRACE_BEGIN(name) auto name = nas_scheduler_trace_clock()
#define NAS_SCHED_TRACE_END(name, kind, result, subject, epoch, sequence) \
  do { \
    auto name##_end = nas_scheduler_trace_clock(); \
    scheduler_trace.append(name, name##_end, kind, result, subject, epoch, sequence); \
  } while (0)
#define NAS_SCHED_PREPARE_END(name, index, state) \
  NAS_SCHED_TRACE_END(name, NAS_SCHED_PREPARE, (index) >= 0, DATA_INVALID_ID, 0, \
                      (index) >= 0 ? (state).batches[index].sequence : 0)
#define NAS_SCHED_PUBLISH_END(name, entry, state) \
  NAS_SCHED_TRACE_END(name, NAS_SCHED_PUBLISH, 1, (entry).worker, 0, \
                      (state).batches[(entry).descriptor_index].sequence)
#define NAS_SCHED_TRACE_FINISH() scheduler_trace.finish()
#else
// Compile away every timestamp, metadata expression, and trace write.
#define NAS_SCHED_TRACE_INIT() ((void)0)
#define NAS_SCHED_TRACE_LOOP() ((void)0)
#define NAS_SCHED_TRACE_BEGIN(name) ((void)0)
#define NAS_SCHED_TRACE_END(...) ((void)0)
#define NAS_SCHED_PREPARE_END(...) ((void)0)
#define NAS_SCHED_PUBLISH_END(...) ((void)0)
#define NAS_SCHED_TRACE_FINISH() ((void)0)
#endif
