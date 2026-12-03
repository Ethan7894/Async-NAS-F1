#pragma once
#include <cuda/atomic>
#include <cuda_runtime.h>

namespace gpu_replay {
using Time = unsigned long long; // %globaltimer, in ns
constexpr Time unknown = ~Time(0);

__device__ inline Time wall_now() {
  Time now;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now) :: "memory");
  return now;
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

// The scheduler owns pause/resume. Hold this lock only long enough to take
// a consistent sample or change clock state. Workers can read a frozen clock.
struct VirtualClock {
  Lock lock;
  Time origin, closed_pauses, pause_wall;
  bool paused;

  __device__ Sample sample_locked(Time w) const {
    return {w, (paused ? pause_wall : w) - origin - closed_pauses};
  }
  __device__ Sample read() {
    lock.take();
    Sample result = sample_locked(wall_now());
    lock.release();
    return result;
  }
  __device__ Sample pause() {
    lock.take();
    pause_wall = wall_now();
    paused = true;
    Sample cutoff = sample_locked(pause_wall);
    lock.release();
    return cutoff;
  }
  __device__ void resume() {
    lock.take();
    closed_pauses += wall_now() - pause_wall;
    paused = false;
    lock.release();
  }
};

struct FinishStamp {
  Lock lock;
  Time target; // Set to unknown before the scheduler enqueues the descriptor.

  // Capture the end timestamp under the same lock used by the cutoff scan.
  // Otherwise a descheduled worker could hold an already-due end in a register.
  __device__ Time finish_measured(Sample start) {
    lock.take();
    Time end_wall = wall_now();
    target = start.virt + (end_wall - start.wall);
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

// Wait out the actual timer quantum, even for an injected cost of zero. A
// running worker still unstamped after this point can only stamp a later end.
// A worker that already captured an end must release its stamp lock first.
__device__ inline void close_wall_boundary(Sample cutoff) {
  while (wall_now() <= cutoff.wall) __nanosleep(32);
}
} // namespace gpu_replay
