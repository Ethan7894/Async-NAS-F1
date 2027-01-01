#pragma once
#include "experimental_moe_types.h"

namespace mirage { namespace runtime {

struct ExperimentalMoeSelection {
  int32_t op_id = -1;
  uint32_t expert = 0, group_count = 0, count = 0;
  // The winner's position in the active-bin list allows O(1)
  // removal when its last members leave. No per-bin reverse index is needed.
  uint32_t active_bin_index = UINT32_MAX;
  uint32_t slots[EXPERIMENTAL_MOE_BATCH_CAPACITY] = {};
  uint32_t tokens[EXPERIMENTAL_MOE_BATCH_CAPACITY] = {};
  uint32_t branches[EXPERIMENTAL_MOE_BATCH_CAPACITY] = {};
};
}} // namespace mirage::runtime
