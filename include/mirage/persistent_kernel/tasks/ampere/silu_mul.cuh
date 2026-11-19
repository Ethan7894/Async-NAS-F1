/* Copyright 2025 Mirage Team
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#pragma once
#include "tasks/common/common_header.cuh"
namespace kernel {

template <typename T,
          int BATCH_SIZE,
          int OUTPUT_SIZE,
          int I_STRIDE,
          int O_STRIDE,
          bool INDEXED_ROWS = false, int ROWS_PER_MEMBER = 1>
__device__ __forceinline__ void silu_mul_task_impl(void const *input_ptr,
                                                   void *output_ptr,
                                                   int num_active_tokens,
                                                   uint32_t const *input_rows = nullptr,
                                                   uint32_t const *output_rows = nullptr) {
  T const *__restrict__ d_input = static_cast<T const *>(input_ptr);
  T const *__restrict__ d_mul = static_cast<T const *>(input_ptr) + OUTPUT_SIZE;
  T *__restrict__ d_output = static_cast<T *>(output_ptr);

#pragma unroll
  for (int i = threadIdx.x; i < num_active_tokens * OUTPUT_SIZE;
       i += blockDim.x) {
    int batch_idx = i / OUTPUT_SIZE;
    int offset = i % OUTPUT_SIZE;
    // One selected token owns all R branch vectors. Retain the native flat
    // element loop so threads can work across vectors without serial wrappers.
    uint32_t input_row = batch_idx, output_row = batch_idx;
    if constexpr (INDEXED_ROWS) {
      int const member = batch_idx / ROWS_PER_MEMBER;
      int const branch = batch_idx % ROWS_PER_MEMBER;
      input_row = input_rows[member] * ROWS_PER_MEMBER + branch;
      output_row = output_rows[member] * ROWS_PER_MEMBER + branch;
    }
    float input_val = float(d_input[size_t(input_row) * I_STRIDE + offset]);
    T mul_val = d_mul[size_t(input_row) * I_STRIDE + offset];
    d_output[size_t(output_row) * O_STRIDE + offset] =
        T(input_val / (1.0f + expf(-input_val))) * mul_val;
  }
}

} // namespace kernel
