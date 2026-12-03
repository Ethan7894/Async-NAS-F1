#pragma once
#include <cstdint>
#include "mpk_atoms.cuh"

// Multi-producer resident completion ring. The ready tail covers only the
// contiguous prefix whose payloads and worker outputs are visible. Separating
// the two steps also lets the GPU replay hold a producer between them.
struct ResidentCompletionRing {
  using Word = unsigned long long;
  Word *items, *next_free, *ready;
  Word capacity;

  __device__ __forceinline__ Word reserve_and_write(Word item) const {
    Word position = atomicAdd(next_free, 1ULL);
    st_relaxed_gpu_u64(&items[position % capacity], item);
    __threadfence();
    return position;
  }

  __device__ __forceinline__ void publish_reserved(Word position) const {
    while (atomicCAS(ready, position, position + 1) != position) {}
  }

  __device__ __forceinline__ void push(Word item) const {
    publish_reserved(reserve_and_write(item));
  }
};
