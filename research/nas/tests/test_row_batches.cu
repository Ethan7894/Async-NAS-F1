// Standalone GPU checks for the production indexed row adapters. Python owns
// tensors; the native comparison below uses the same arithmetic on packed rows.
#include "fixed_row_adapter.cuh"

namespace {
constexpr int threads = 256;
constexpr int shared_bytes = 32768; // Enough for three BF16 RMSNorm H<=2048 rows.

enum Operation { RMSNORM, TOPK, EMBEDDING, ADD, SILU, WEIGHTED_SUM };

template <int H, int R, bool Indexed>
__global__ void run_rows(int operation, void *input, void const *aux,
                        void *output, void *second_output,
                        uint32_t const *input_rows,
                        uint32_t const *output_rows, uint32_t count) {
  extern __shared__ int poison[];
  for (int i = threadIdx.x; i < shared_bytes / sizeof(int); i += blockDim.x)
    poison[i] = 0x7fffffff;
  __syncthreads();
  if constexpr (Indexed) {
    switch (operation) {
      case RMSNORM:
        nas_row::rmsnorm<H>(input, aux, output, input_rows, output_rows, count, 1e-6f);
        break;
      case TOPK:
        nas_row::topk<128, R>(input, output, second_output, input_rows, output_rows, count);
        break;
      case EMBEDDING:
        nas_row::embedding<H>(input, aux, output, input_rows, output_rows, count);
        break;
      case ADD:
        nas_row::add<H>(input, aux, output, input_rows, output_rows, count);
        break;
      case SILU:
        nas_row::silu<H, R>(input, output, input_rows, output_rows, count);
        break;
      case WEIGHTED_SUM:
        nas_row::weighted_sum<H, R>(input, aux, output, input_rows, output_rows, count);
        break;
    }
  } else {
    // Test oracle only. Top-k preserves its native multirow subgroup execution;
    // the one-row calls for other ops reproduce existing generated task code.
    using T = type::bfloat16_t;
    if (operation == TOPK) {
      kernel::topk_softmax_task_impl<cute::bfloat16_t, 8, 128, 8, 16>(
          input, nullptr, output, count, R, second_output, nullptr, 0, 128, true);
    } else if (operation == SILU) {
      kernel::silu_mul_task_impl<T, 16, H, 2 * H, H>(input, output, count * R);
    } else {
      for (uint32_t row = 0; row < count; ++row) {
        auto const *x = static_cast<T const *>(input);
        auto *y = static_cast<T *>(output) + size_t(row) * H;
        switch (operation) {
          case RMSNORM:
            kernel::rms_norm_hopper_impl<T, 1, H>(x + size_t(row) * H, aux, y, 1e-6f);
            break;
          case EMBEDDING:
            kernel::embedding_kernel<T, 1, H, H>(static_cast<int64_t const *>(input) + row, aux, y);
            break;
          case ADD:
            kernel::elementwise_add_task_impl<cute::bfloat16_t, 1, H, H>(
                x + size_t(row) * H, static_cast<T const *>(aux) + size_t(row) * H, y);
            break;
          case WEIGHTED_SUM:
            kernel::mul_sum_add_sm100_task_impl<cute::bfloat16_t, 1, H, R, H>(
                x + size_t(row) * R * H, static_cast<float const *>(aux) + size_t(row) * R,
                nullptr, y);
            break;
        }
        __syncthreads();
      }
    }
  }
  __syncthreads();
}

template <int H, int R>
int launch(bool indexed, int operation, void *input, void const *aux,
           void *output, void *second_output, uint32_t const *input_rows,
           uint32_t const *output_rows, uint32_t count) {
  if (indexed) {
    run_rows<H, R, true><<<1, threads, shared_bytes>>>(
        operation, input, aux, output, second_output, input_rows, output_rows, count);
  } else {
    run_rows<H, R, false><<<1, threads, shared_bytes>>>(
        operation, input, aux, output, second_output, input_rows, output_rows, count);
  }
  cudaError_t result = cudaGetLastError();
  return result == cudaSuccess ? cudaDeviceSynchronize() : result;
}

template <int H>
int with_routes(int routes, bool indexed, int operation, void *input, void const *aux,
                void *output, void *second_output, uint32_t const *input_rows,
                uint32_t const *output_rows, uint32_t count) {
#define RUN(R) launch<H, R>(indexed, operation, input, aux, output, second_output, input_rows, output_rows, count)
  switch (routes) {
    case 1: return RUN(1);
    case 3: return RUN(3);
    case 8: return RUN(8);
  }
#undef RUN
  return cudaErrorInvalidValue;
}
} // namespace

extern "C" char const *row_error_string(int result) {
  return cudaGetErrorString(static_cast<cudaError_t>(result));
}

extern "C" int row_launch(int operation, void *input, void const *aux,
                          void *output, void *second_output,
                          uint32_t const *input_rows, uint32_t const *output_rows,
                          int count, int width, int routes, int indexed) {
  if (operation < RMSNORM || operation > WEIGHTED_SUM || count < 1 || count > 16)
    return cudaErrorInvalidValue;
#define WIDTH(H) with_routes<H>(routes, indexed, operation, input, aux, output, second_output, input_rows, output_rows, count)
  switch (width) {
    case 512: return WIDTH(512);
    case 384: return WIDTH(384);
    case 2048: return WIDTH(2048);
  }
#undef WIDTH
  return cudaErrorInvalidValue;
}
