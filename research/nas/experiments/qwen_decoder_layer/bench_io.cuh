#pragma once

// The existing ContextIO completion hook calls this after saving a context and
// before reusing its slot. Copies are diagnostic work, included in run time.
__device__ inline void compare_admit_DIAGNOSTIC_ONLY(int) {}

__device__ inline void compare_complete_DIAGNOSTIC_ONLY(int slot, int context) {
  auto *io_DIAGNOSTIC_ONLY = reinterpret_cast<uint64_t const *>(NAS_COMPARE_IO_ADDRESS_DIAGNOSTIC_ONLY);
  auto *copies_DIAGNOSTIC_ONLY = reinterpret_cast<uint64_t const *>(io_DIAGNOSTIC_ONLY[0]);
  reinterpret_cast<int32_t *>(io_DIAGNOSTIC_ONLY[2])[context] += 1;
  reinterpret_cast<int32_t *>(io_DIAGNOSTIC_ONLY[3])[context] = slot;
  for (uint64_t i_DIAGNOSTIC_ONLY = 0; i_DIAGNOSTIC_ONLY < io_DIAGNOSTIC_ONLY[1]; ++i_DIAGNOSTIC_ONLY) {
    auto *src_DIAGNOSTIC_ONLY =
        reinterpret_cast<uint16_t const *>(copies_DIAGNOSTIC_ONLY[3 * i_DIAGNOSTIC_ONLY]);
    auto *dst_DIAGNOSTIC_ONLY =
        reinterpret_cast<uint16_t *>(copies_DIAGNOSTIC_ONLY[3 * i_DIAGNOSTIC_ONLY + 1]);
    uint64_t words_DIAGNOSTIC_ONLY = copies_DIAGNOSTIC_ONLY[3 * i_DIAGNOSTIC_ONLY + 2];
    // Copy bits, including FP32 routing weights and int32 routing ranks.
    for (uint64_t j_DIAGNOSTIC_ONLY = 0; j_DIAGNOSTIC_ONLY < words_DIAGNOSTIC_ONLY; ++j_DIAGNOSTIC_ONLY)
      dst_DIAGNOSTIC_ONLY[size_t(context) * words_DIAGNOSTIC_ONLY + j_DIAGNOSTIC_ONLY] =
          src_DIAGNOSTIC_ONLY[size_t(slot) * words_DIAGNOSTIC_ONLY + j_DIAGNOSTIC_ONLY];
  }
}
