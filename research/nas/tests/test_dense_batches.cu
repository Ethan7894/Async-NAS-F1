// Small standalone launcher for the production compact dense adapter.
// Python owns every tensor and compares the actual GPU results with PyTorch.
#include "fixed_moe_adapter.cuh"

namespace {
constexpr int kThreads = 256;
// Match the resident Hopper worker's dynamic shared-memory allocation. This
// requires cudaFuncAttributeMaxDynamicSharedMemorySize (the default is too low).
constexpr int kSharedBytes = 205824;
constexpr int kRows = nas_moe_probe::physical_rows;

template <int K, int N>
__global__ __launch_bounds__(kThreads, 1) void run_dense(
    CUtensorMap const *weight_map,
    void const *input,
    int32_t const *routing,
    int32_t const *mask,
    void *output,
    uint32_t const *state_rows,
    uint32_t const *row_counts,
    uint32_t const *output_rows) {
  // Fresh shared memory is not promised to contain zero. Poison it so inactive
  // physical rows must use the adapter's zero-fill path, including on replays.
  extern __shared__ int poison[];
  for (int i = threadIdx.x; i < kSharedBytes / sizeof(int); i += blockDim.x) {
    poison[i] = 0x7fffffff;
  }
  __syncthreads();
  int descriptor = blockIdx.x;
  nas_moe_probe::dense_linear<K, N>(
      weight_map, input, routing + descriptor * kRows, mask, output,
      state_rows + descriptor * kRows, row_counts[descriptor],
      output_rows ? output_rows + descriptor * kRows : nullptr);
}

template <int K, int N>
int launch_dense(void const *input,
                 void *weights,
                 int32_t const *routing,
                 int32_t const *mask,
                 void *output,
                 uint32_t const *state_rows,
                 uint32_t const *row_counts,
                 uint32_t const *output_rows,
                 int descriptors) {
  // This is the same five-dimensional, 128-byte-swizzled [N,K] weight map as
  // fill_tma_desc<BF16,3,3,3,2>(..., shape={N,K}, stride={1,K}, tile={64,64}).
  // Encode here to return the driver error instead of the generic helper's
  // print-and-continue behavior. The device TMA instruction is five-dimensional.
  CUtensorMap host_map;
  uint64_t dimensions[5] = {K, N, 1, 1, 1};
  uint64_t strides[4] = {K * sizeof(cute::bfloat16_t), 0, 0, 0};
  uint32_t box[5] = {64, 64, 1, 1, 1};
  uint32_t element_strides[5] = {1, 1, 1, 1, 1};
  CUresult driver_result = cuTensorMapEncodeTiled(
      &host_map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 5, weights, dimensions,
      strides, box, element_strides, CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (driver_result != CUDA_SUCCESS) {
    // Negative codes distinguish CUDA driver errors from runtime errors.
    return -static_cast<int>(driver_result);
  }

  CUtensorMap *device_map = nullptr;
  cudaError_t result = cudaMalloc(&device_map, sizeof(host_map));
  if (result != cudaSuccess) return result;
  result = cudaMemcpy(device_map, &host_map, sizeof(host_map), cudaMemcpyHostToDevice);
  if (result == cudaSuccess) {
    result = cudaFuncSetAttribute(run_dense<K, N>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 kSharedBytes);
  }
  if (result == cudaSuccess) {
    run_dense<K, N><<<descriptors, kThreads, kSharedBytes>>>(
        device_map, input, routing, mask, output, state_rows, row_counts, output_rows);
    result = cudaGetLastError();
    if (result == cudaSuccess) result = cudaDeviceSynchronize();
  }
  cudaError_t free_result = cudaFree(device_map);
  return result == cudaSuccess ? free_result : result;
}
} // namespace

extern "C" int dense_shared_bytes() { return kSharedBytes; }

extern "C" char const *dense_error_string(int code) {
  if (code >= 0) return cudaGetErrorString(static_cast<cudaError_t>(code));
  char const *message = "unknown CUDA driver error";
  cuGetErrorString(static_cast<CUresult>(-code), &message);
  return message;
}

extern "C" int dense_launch(void const *input,
                             void *weights,
                             int32_t const *routing,
                             int32_t const *mask,
                             void *output,
                             uint32_t const *state_rows,
                             uint32_t const *row_counts,
                             uint32_t const *output_rows,
                             int descriptors,
                             int input_width,
                             int output_width) {
  if (descriptors <= 0) return cudaErrorInvalidValue;
  if (input_width == 2048 && output_width == 5120) {
    return launch_dense<2048, 5120>(input, weights, routing, mask, output,
                                   state_rows, row_counts, output_rows, descriptors);
  }
  if (input_width == 4096 && output_width == 2048) {
    return launch_dense<4096, 2048>(input, weights, routing, mask, output,
                                   state_rows, row_counts, output_rows, descriptors);
  }
  if (input_width == 2048 && output_width == 151936) {
    return launch_dense<2048, 151936>(input, weights, routing, mask, output,
                                     state_rows, row_counts, output_rows, descriptors);
  }
  return cudaErrorInvalidValue;
}
