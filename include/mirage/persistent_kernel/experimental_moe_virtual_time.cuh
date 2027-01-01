#pragma once
#include <cuda/atomic>
#include <cuda_runtime.h>

namespace mirage { namespace runtime { namespace nas_virtual_time {
using Time = unsigned long long; // GPU %globaltimer, in nanoseconds.
constexpr Time unknown = ~Time(0);

__device__ inline Time wall_now() {
#ifdef NAS_VIRTUAL_TIME_WALL_NOW_TEST_ONLY
  return NAS_VIRTUAL_TIME_WALL_NOW_TEST_ONLY(); // The scripted replay supplies timer ticks.
#else
  Time now;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now) :: "memory");
  return now;
#endif
}

template <typename T> __device__ inline auto atomic(T &word) {
  return cuda::atomic_ref<T, cuda::thread_scope_device>(word);
}

struct Lock {
  unsigned held;
  __device__ void take() {
    while (atomic(held).exchange(1, cuda::memory_order_acquire)) __nanosleep(64);
  }
  __device__ void release() { atomic(held).store(0, cuda::memory_order_release); }
};

struct Sample { Time wall, virt; };

// Only the controller changes the clock. Workers can sample it during a
// decision and see the same virtual instant throughout that pause.
struct VirtualClock {
  Lock lock;
  Time origin, closed_pauses, pause_wall;
  // Zero means running, including for a zero-initialized clock. Encoding a
  // pause as cutoff+1 lets waiting workers observe a bootstrap cutoff of zero.
  Time frozen_cutoff_plus_one;
  bool paused;

  __device__ Sample sample_locked(Time wall) const {
    return {wall, (paused ? pause_wall : wall) - origin - closed_pauses};
  }
  __device__ Sample read() {
    lock.take();
    Sample result = sample_locked(wall_now());
    lock.release();
    return result;
  }
  __device__ bool target_reached(Time target) {
    // During a decision, future workers can poll this word without taking the
    // clock lock away from a due worker trying to publish. A previous cutoff
    // is a lower bound on virtual time; a later pause publishes its own cutoff.
    Time frozen = atomic(frozen_cutoff_plus_one).load(cuda::memory_order_acquire);
    return frozen ? frozen - 1 >= target : read().virt >= target;
  }
  __device__ Sample bootstrap() {
    // No worker can have a descriptor before the bootstrap decision.
    lock.take();
    origin = pause_wall = wall_now();
    closed_pauses = 0;
    paused = true;
    Sample cutoff{origin, 0};
    atomic(frozen_cutoff_plus_one).store(1, cuda::memory_order_release);
    lock.release();
    return cutoff;
  }
  __device__ Sample pause() {
    lock.take();
    pause_wall = wall_now();
    paused = true;
    Sample cutoff = sample_locked(pause_wall);
    atomic(frozen_cutoff_plus_one).store(cutoff.virt + 1, cuda::memory_order_release);
    lock.release();
    return cutoff;
  }
  __device__ Sample resume() {
    lock.take();
    Sample result = sample_locked(wall_now());
    closed_pauses += result.wall - pause_wall;
    paused = false;
    atomic(frozen_cutoff_plus_one).store(0, cuda::memory_order_release);
    lock.release();
    return result;
  }
};

struct FinishStamp {
  Lock lock;
  Time target;
  // Timing details for traces. Only target participates in scheduling.
  Time issue_DIAGNOSTIC_ONLY, start_DIAGNOSTIC_ONLY, service_DIAGNOSTIC_ONLY, publication_DIAGNOSTIC_ONLY;
  unsigned worker_DIAGNOSTIC_ONLY;

  // Controller owns this entry exclusively between retirement and queue
  // release. The worker writes this generation's timing before its ring release.
  __device__ void reset(Time issue_time_DIAGNOSTIC_ONLY, unsigned worker_id_DIAGNOSTIC_ONLY) {
    // The runtime reads issue and worker only when recording completion traces.
    // Queue publication uses PreparedDispatch::worker to identify the destination.
    issue_DIAGNOSTIC_ONLY = issue_time_DIAGNOSTIC_ONLY;
    worker_DIAGNOSTIC_ONLY = worker_id_DIAGNOSTIC_ONLY;
    target = unknown;
  }

  // Read the end under the scanner's lock. Waiting out a same-tick start
  // guarantees positive service even for an operator with no active lane.
  __device__ Time finish_measured(Sample begin) {
    lock.take();
    Time end_wall = wall_now();
    while (end_wall == begin.wall) end_wall = wall_now();
    const Time elapsed = end_wall - begin.wall;
    target = begin.virt + elapsed;
    start_DIAGNOSTIC_ONLY = begin.virt;
    service_DIAGNOSTIC_ONLY = elapsed;
    lock.release();
    return end_wall;
  }
  __device__ Time read() {
    lock.take();
    Time result = target;
    lock.release();
    return result;
  }
};

// A worker whose stamp is still unknown after this boundary must finish
// beyond the cutoff. A worker already sampling an end owns its stamp lock.
__device__ inline void close_wall_boundary(Sample cutoff) {
  while (wall_now() <= cutoff.wall) __nanosleep(32);
}
}}} // namespace mirage::runtime::nas_virtual_time
