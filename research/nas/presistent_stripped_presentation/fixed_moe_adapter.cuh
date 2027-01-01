#pragma once

// Experimental adapter for the existing MPK Hopper MoE implementation.
// This file changes addressing/metadata plumbing only: the matrix arithmetic
// remains kernel::moe_linear_sm90_task_impl from the isolated checkout.
#include <cuda.h>
#include <cuda_runtime.h>
#include <cute/tensor.hpp>
#include "tasks/hopper/moe_linear_swapAB_hopper.cuh"
#include "tasks/hopper/tma_2d.cuh"

namespace nas_moe_probe {

constexpr int physical_rows = 16;
constexpr int num_experts = 128;
constexpr int num_routes = 1;

// Every thread of one worker CTA consumes the same immutable descriptor.
// The controller has already grouped rows by expert. Only the first row_count
// indices participate. W13 can write a different branch row for each input.
template <bool W13, int K, int O, int E>
__device__ __forceinline__ void projection(
    void const *weight_tma_desc,
    void const *input,
    uint32_t expert,
    void *output,
    uint32_t const *state_rows,
    uint32_t row_count,
    uint32_t const *output_rows = nullptr) {
  using T = cute::bfloat16_t;

  using WeightTMA = kernel::tma::tma_2d<
      T, 3, 3, 3, E * O, K, 64, 64, K, 1, 1, 1,
      64 * 64, true>;
  WeightTMA weight_tma(
      static_cast<CUtensorMap *>(const_cast<void *>(weight_tma_desc)));

  auto output_layout = cute::make_layout(
      cute::make_shape(physical_rows, O, num_routes),
      cute::make_stride(num_routes * O, cute::Int<1>{}, O));
  auto out = cute::make_tensor(
      cute::make_gmem_ptr(static_cast<T *>(output)), output_layout);
  auto bias_layout = cute::make_layout(
      cute::make_shape(physical_rows, O, E),
      cute::make_stride(O, cute::Int<1>{}, physical_rows * O));
  auto bias = cute::make_tensor(
      cute::make_gmem_ptr(static_cast<T *>(nullptr)), bias_layout);

  // Native calls use routing and mask tensors. The indexed specialization
  // accepts a direct expert ID instead. Keep W2's explicit route dimension.
  if constexpr (W13) {
    auto input_layout = cute::make_layout(
        cute::make_shape(physical_rows, K),
        cute::make_stride(K, cute::Int<1>{}));
    auto in = cute::make_tensor(
        cute::make_gmem_ptr(static_cast<T const *>(input)), input_layout);
    kernel::moe_linear_sm90_task_impl<
        T, WeightTMA, decltype(in), decltype(bias), decltype(nullptr),
        decltype(nullptr), decltype(out), 64, 16, physical_rows, O, O, K,
        E, num_routes, 1, true, true, 8, true>(
        weight_tma, in, bias, nullptr, nullptr, out, expert, state_rows, row_count, output_rows);
  } else {
    auto input_layout = cute::make_layout(
        cute::make_shape(physical_rows, K, num_routes),
        cute::make_stride(num_routes * K, cute::Int<1>{}, K));
    auto in = cute::make_tensor(
        cute::make_gmem_ptr(static_cast<T const *>(input)), input_layout);
    kernel::moe_linear_sm90_task_impl<
        T, WeightTMA, decltype(in), decltype(bias), decltype(nullptr),
        decltype(nullptr), decltype(out), 64, 16, physical_rows, O, O, K,
        E, num_routes, 1, false, true, 8, true>(
        weight_tma, in, bias, nullptr, nullptr, out, expert, state_rows, row_count, output_rows);
  }
  // Join only this worker's producer/consumer threads before its caller can
  // publish the logical results. This is not a barrier between slots/batches.
  __syncthreads();
}

template <bool W13, int H = 512, int I = 256>
__device__ __forceinline__ void moe_linear(
    void const *weight_tma_desc,
    void const *input,
    uint32_t expert,
    void *output,
    uint32_t const *state_rows,
    uint32_t row_count,
    uint32_t const *output_rows = nullptr) {
  projection<W13, W13 ? H : I, W13 ? 2 * I : H, num_experts>(
      weight_tma_desc, input, expert, output, state_rows, row_count, output_rows);
}

// Dense projections bind a single [N,K] matrix and use expert zero.
template <int K, int N>
__device__ __forceinline__ void dense_linear(
    void const *weight_tma_desc,
    void const *input,
    uint32_t expert,
    void *output,
    uint32_t const *state_rows,
    uint32_t row_count,
    uint32_t const *output_rows = nullptr) {
  projection<true, K, N, 1>(
      weight_tma_desc, input, expert, output, state_rows, row_count, output_rows);
}

} // namespace nas_moe_probe
