// Compare independent query/head members with the production whole-chunk call.
// Each CTA owns a different (slot, token, KV-head); no launch-order dependency.
#include "tasks/common/common_header.cuh"
#include "tasks/hopper/tma.cuh"
namespace kernel { using namespace tma; }
#include "tasks/hopper/multitoken_paged_attention_hopper.cuh"

namespace {
constexpr int kSlots = 3, kCapacity = 4, kHeads = 4, kDim = 128;
constexpr int kSharedBytes = 205824;

template <int Ratio, bool Selected>
__global__ __launch_bounds__(256, 1) void attention_members(
    void *qkv, void *k, void *v, void *output,
    void const *qnorm, void const *knorm, void const *cos, void const *sin,
    int const *positions, int const *rows, int const *members,
    bool normalize, bool rope) {
  extern __shared__ int poison[];
  for (int i = threadIdx.x; i < kSharedBytes / sizeof(int); i += blockDim.x)
    poison[i] = 0x7fffffff;
  __syncthreads();
  int slot, token, head;
  if constexpr (Selected) {
    slot = members[blockIdx.x * 3];
    token = members[blockIdx.x * 3 + 1];
    head = members[blockIdx.x * 3 + 2];
  } else {
    slot = blockIdx.x / kHeads;
    token = 0;
    head = blockIdx.x % kHeads;
  }
  constexpr int qkv_stride = kHeads * (Ratio + 2) * kDim;
  constexpr int output_stride = kHeads * Ratio * kDim;
  using T = type::bfloat16_t;
  auto *slot_qkv = static_cast<T *>(qkv) + slot * kCapacity * qkv_stride + head * (Ratio + 2) * kDim;
  auto *slot_output = static_cast<T *>(output) + slot * kCapacity * output_stride + head * Ratio * kDim;
  auto *slot_k = static_cast<T *>(k) + slot * 64 * kHeads * kDim + head * kDim;
  auto *slot_v = static_cast<T *>(v) + slot * 64 * kHeads * kDim + head * kDim;
  int query[2] = {0, rows[slot]}, kv[2] = {0, 1}, pages[1] = {0};
  int length[1] = {positions[slot] + rows[slot]};
  kernel::multitoken_paged_attention_hopper_impl<
      T, Ratio, 1, kHeads, kHeads * kDim, qkv_stride, output_stride,
      kDim, -1, 64, 64, 64 / Ratio, false, 1, kDim, 64, Selected>(
      slot_k, slot_v, query, kv, pages, length, 0, normalize, rope,
      qnorm, knorm, cos, sin, 1e-6f, 1e-6f, slot_qkv, slot_output,
      nullptr, 0, token);
  __syncthreads();
}

template <int Ratio, bool Selected>
int launch(void *qkv, void *k, void *v, void *output, void const *qnorm,
           void const *knorm, void const *cos, void const *sin,
           int const *positions, int const *rows, int const *members,
           int count, bool normalize, bool rope) {
  cudaError_t result = cudaFuncSetAttribute(attention_members<Ratio, Selected>,
      cudaFuncAttributeMaxDynamicSharedMemorySize, kSharedBytes);
  if (result != cudaSuccess) return result;
  attention_members<Ratio, Selected><<<Selected ? count : kSlots * kHeads, 256, kSharedBytes>>>(
      qkv, k, v, output, qnorm, knorm, cos, sin, positions, rows, members, normalize, rope);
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
    int count, int ratio, int selected, int normalize, int rope) {
#define CALL(R, S) launch<R, S>(qkv, k, v, output, qnorm, knorm, cos, sin, positions, rows, members, count, normalize, rope)
  if (ratio == 4) return selected ? CALL(4, true) : CALL(4, false);
  if (ratio == 8) return selected ? CALL(8, true) : CALL(8, false);
#undef CALL
  return cudaErrorInvalidValue;
}
