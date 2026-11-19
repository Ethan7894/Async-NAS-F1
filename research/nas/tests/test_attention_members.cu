// Compare one CTA walking a descriptor with one ordinary CTA per slot/head.
#include "tasks/common/common_header.cuh"
#include "tasks/hopper/tma.cuh"
namespace kernel { using namespace tma; }
#include "tasks/hopper/multitoken_paged_attention_hopper.cuh"

namespace {
constexpr int kSlots = 3, kCapacity = 4, kHeads = 4, kDim = 128;
constexpr int kSharedBytes = 205824;

template <int Ratio>
__global__ __launch_bounds__(256, 1) void attention_members(
    void *qkv, void *k, void *v, void *output,
    void const *qnorm, void const *knorm, void const *cos, void const *sin,
    int const *positions, int const *rows, int const *members,
    int count, bool binned, bool normalize, bool rope) {
  extern __shared__ int poison[];
  for (int i = threadIdx.x; i < kSharedBytes / sizeof(int); i += blockDim.x)
    poison[i] = 0x7fffffff;
  __syncthreads();
  constexpr int qkv_stride = kHeads * (Ratio + 2) * kDim;
  constexpr int output_stride = kHeads * Ratio * kDim;
  using T = type::bfloat16_t;
  int const calls = binned ? count : 1;
  for (int m = 0; m < calls; ++m) {
    int const slot = binned ? members[2 * m] : blockIdx.x / kHeads;
    int const head = binned ? members[2 * m + 1] : blockIdx.x % kHeads;
    auto *slot_qkv = static_cast<T *>(qkv) + slot * kCapacity * qkv_stride + head * (Ratio + 2) * kDim;
    auto *slot_output = static_cast<T *>(output) + slot * kCapacity * output_stride + head * Ratio * kDim;
    auto *slot_k = static_cast<T *>(k) + slot * 64 * kHeads * kDim + head * kDim;
    auto *slot_v = static_cast<T *>(v) + slot * 64 * kHeads * kDim + head * kDim;
    int query[2] = {0, rows[slot]}, kv[2] = {0, 1}, pages[1] = {0};
    int length[1] = {positions[slot] + rows[slot]};
    kernel::multitoken_paged_attention_hopper_impl<
        T, Ratio, 1, kHeads, kHeads * kDim, qkv_stride, output_stride,
        kDim, -1, 64, 64, 64 / Ratio, false, 1, kDim, 64>(
        slot_k, slot_v, query, kv, pages, length, 0, normalize, rope,
        qnorm, knorm, cos, sin, 1e-6f, 1e-6f, slot_qkv, slot_output);
    // Match the slot wrapper's defined padding and its scratch reuse barrier.
    for (int token = rows[slot]; token < kCapacity; ++token)
      for (int col = threadIdx.x; col < Ratio * kDim; col += blockDim.x)
        slot_output[token * output_stride + col] = T(0.0f);
    __syncthreads();
  }
}

template <int Ratio>
int launch(void *qkv, void *k, void *v, void *output, void const *qnorm,
           void const *knorm, void const *cos, void const *sin,
           int const *positions, int const *rows, int const *members,
           int count, bool binned, bool normalize, bool rope) {
  cudaError_t result = cudaFuncSetAttribute(attention_members<Ratio>,
      cudaFuncAttributeMaxDynamicSharedMemorySize, kSharedBytes);
  if (result != cudaSuccess) return result;
  attention_members<Ratio><<<binned ? 1 : kSlots * kHeads, 256, kSharedBytes>>>(
      qkv, k, v, output, qnorm, knorm, cos, sin, positions, rows, members,
      count, binned, normalize, rope);
  result = cudaGetLastError();
  return result == cudaSuccess ? cudaDeviceSynchronize() : result;
}
}

extern "C" char const *attention_error(int code) {
  return cudaGetErrorString(static_cast<cudaError_t>(code));
}
extern "C" int attention_launch(
    void *qkv, void *k, void *v, void *output, void const *qnorm,
    void const *knorm, void const *cos, void const *sin,
    int const *positions, int const *rows, int const *members,
    int count, int ratio, int binned, int normalize, int rope) {
  if (ratio == 4)
    return launch<4>(qkv, k, v, output, qnorm, knorm, cos, sin, positions,
                     rows, members, count, binned, normalize, rope);
  if (ratio == 8)
    return launch<8>(qkv, k, v, output, qnorm, knorm, cos, sin, positions,
                     rows, members, count, binned, normalize, rope);
  return cudaErrorInvalidValue;
}
