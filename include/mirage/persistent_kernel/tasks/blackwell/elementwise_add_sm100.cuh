/* Copyright 2025 CMU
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

// Simple element-wise addition: output = input_a + input_b
// Used for residual connections (self.x = self.x + attn_out / mlp_out)
// when the fused with_residual kernels are broken.
//
// Grid: (num_blocks, 1, 1) where num_blocks partitions the output.
// Block: (128, 1, 1) or (256, 1, 1).
// Each task handles BATCH_SIZE * OUTPUT_SIZE elements.

namespace kernel {

template <typename T, int BATCH_SIZE, int OUTPUT_SIZE, int STRIDE,
          bool INDEXED_ROWS = false>
__device__ __forceinline__ void elementwise_add_task_impl(
    void const *input_a_ptr, void const *input_b_ptr, void *output_ptr,
    uint32_t const *input_rows = nullptr,
    uint32_t const *output_rows = nullptr,
    int row_count = BATCH_SIZE) {
  T const *__restrict__ a = static_cast<T const *>(input_a_ptr);
  T const *__restrict__ b = static_cast<T const *>(input_b_ptr);
  T *__restrict__ out = static_cast<T *>(output_ptr);

#pragma unroll
  for (int i = threadIdx.x; i < (INDEXED_ROWS ? row_count : BATCH_SIZE) * OUTPUT_SIZE; i += blockDim.x) {
    int row = i / OUTPUT_SIZE;
    int col = i % OUTPUT_SIZE;
    uint32_t const input_row = INDEXED_ROWS ? input_rows[row] : row;
    uint32_t const output_row = INDEXED_ROWS ? output_rows[row] : row;
    size_t const input_index = size_t(input_row) * STRIDE + col;
    size_t const output_index = size_t(output_row) * STRIDE + col;
    out[output_index] = T(float(a[input_index]) + float(b[input_index]));
  }
}

} // namespace kernel
