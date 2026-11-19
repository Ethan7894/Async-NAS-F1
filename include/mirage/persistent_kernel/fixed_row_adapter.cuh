#pragma once

// Addressing adapters for the existing row arithmetic. A descriptor maps each
// physical member to a token row (slot * chunk_capacity + token). Activations
// stay in their slot allocations; shared weights are never copied here.
#include <cuda_runtime.h>
#include <cute/tensor.hpp>
#include "tasks/ampere/embedding.cuh"
#include "tasks/ampere/silu_mul.cuh"
#include "tasks/blackwell/elementwise_add_sm100.cuh"
#include "tasks/blackwell/mul_sum_add_sm100.cuh"
#include "tasks/blackwell/topk_softmax_sm100.cuh"
#include "tasks/hopper/rmsnorm_hopper.cuh"

namespace nas_row {

constexpr int physical_rows = 16;

// All 256 threads of the worker call these adapters. Both maps contain count
// valid entries; unused entries are never dereferenced. The caller retains the
// descriptor and activation ownership until the worker publishes completion.
// Bounds/shape/ownership validation stays in the host and existing runtime.

template <int H>
__device__ __forceinline__ void rmsnorm(
    void const *input, void const *weight, void *output,
    uint32_t const *input_rows, uint32_t const *output_rows,
    uint32_t count, float eps) {
  // Keep native sequential rows, CTA-wide reduction, and FP32 -> BF16 rounding.
  kernel::rms_norm_hopper_impl<type::bfloat16_t, physical_rows, H, 256, true>(
      input, weight, output, eps, input_rows, output_rows, count);
}

template <int E, int R>
__device__ __forceinline__ void topk(
    void *logits, void *weights, void *ranks,
    uint32_t const *input_rows, uint32_t const *output_rows,
    uint32_t count) {
  static_assert(E == 128 && R >= 1 && R <= 8,
                "Current slot top-k uses 128 experts and 1..8 branches");
  // The native 16-thread subgroups work on different selected rows in parallel.
  // Indexed addressing writes token-major ranks and preserves logits clearing,
  // FP32 weights, lower-expert tie breaking, and renormalization over top R.
  kernel::topk_softmax_task_impl<cute::bfloat16_t, 8, E, 8, 16, true>(
      logits, nullptr, weights, count, R, ranks, nullptr, 0, E, true,
      input_rows, output_rows);
}

template <int H>
__device__ __forceinline__ void embedding(
    void const *ids, void const *table, void *output,
    uint32_t const *input_rows, uint32_t const *output_rows,
    uint32_t count) {
  kernel::embedding_kernel<type::bfloat16_t, physical_rows, H, H, true>(
      ids, table, output, input_rows, output_rows, count);
}

template <int H>
__device__ __forceinline__ void add(
    void const *a, void const *b, void *output,
    uint32_t const *input_rows, uint32_t const *output_rows,
    uint32_t count) {
  kernel::elementwise_add_task_impl<cute::bfloat16_t, physical_rows, H, H, true>(
      a, b, output, input_rows, output_rows, count);
}

template <int I, int R>
__device__ __forceinline__ void silu(
    void const *input, void *output,
    uint32_t const *input_rows, uint32_t const *output_rows,
    uint32_t count) {
  // One member processes R branches. Native arithmetic rounds SiLU(gate) to
  // BF16 before multiplying by up; do not replace this with one FP32 expression.
  kernel::silu_mul_task_impl<type::bfloat16_t, physical_rows, I, 2 * I, I, true, R>(
      input, output, count * R, input_rows, output_rows);
}

template <int H, int R>
__device__ __forceinline__ void weighted_sum(
    void const *branches, void const *weights, void *output,
    uint32_t const *input_rows, uint32_t const *output_rows,
    uint32_t count) {
  // Each member accumulates its complete R-vector join in FP32, then stores
  // BF16. Routing weights follow the source token, independently of scatter.
  kernel::mul_sum_add_sm100_task_impl<
      cute::bfloat16_t, physical_rows, H, R, H, true>(
      branches, weights, nullptr, output, input_rows, output_rows, count);
}

} // namespace nas_row
