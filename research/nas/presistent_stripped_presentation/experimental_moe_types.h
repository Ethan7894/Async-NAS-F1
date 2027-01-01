#pragma once

#include <cstdint>

// The resident binned scheduler uses persistent FIFO bins. Reject stale
// commands that would silently run a different policy than requested.
#if (defined(NAS_SELECTOR_FIFO) && NAS_SELECTOR_FIFO != 1) || \
    (defined(NAS_SELECTOR_HISTOGRAM) && NAS_SELECTOR_HISTOGRAM != 0)
#error "Only FIFO selection is supported. Remove obsolete selector flags."
#endif

// This review assumes offline virtual time, all-op batching and 32-byte active-bin records.
#if !defined(MODE_OFFLINE) || defined(MODE_ONLINE_PINNED) || defined(MODE_ONLINE) || \
    defined(MODE_ONLINE_NOTOKEN) || defined(MODE_ONEPASS) || defined(MODE_MULTI_TURN)
#error "Virtual scheduling requires offline experimental FIFO all-operation batching"
#endif
#include "experimental_moe_virtual_time.cuh"

namespace mirage { namespace runtime {
#ifndef NAS_MOE_STATE_SLOTS
#define NAS_MOE_STATE_SLOTS 16
#endif
// A state slot owns one request's activations. A physical projection can select
// at most sixteen token/branch rows; adding state does not enlarge its GEMM tile.
constexpr uint32_t EXPERIMENTAL_MOE_STATE_SLOTS = NAS_MOE_STATE_SLOTS;
constexpr uint32_t EXPERIMENTAL_MOE_BATCH_CAPACITY = 16;
#ifndef NAS_MOE_TOP_K
#define NAS_MOE_TOP_K 1
#endif
constexpr uint32_t EXPERIMENTAL_MOE_TOP_K = NAS_MOE_TOP_K;
#ifndef NAS_PREFILL_CHUNK_ROWS
#define NAS_PREFILL_CHUNK_ROWS 1
#endif
// A slot still owns one request. Its chunk has capacity P: a full prefill pass
// uses P rows and a decode pass uses one. Physical descriptors select individual
// token/branch members without changing ownership or the capacity-based strides.
constexpr uint32_t EXPERIMENTAL_MOE_CHUNK_ROWS = NAS_PREFILL_CHUNK_ROWS;

// FIFO links identify (slot, token, member branch). A branch is an expert rank
// for W13/W2, a KV head for attention, and zero for an ordinary row operation.
// Use max(top-k, KV heads) so attention and MoE can reuse the same links.
#ifndef NAS_ATTENTION_KV_HEADS
#define NAS_ATTENTION_KV_HEADS 4
#endif
constexpr uint32_t EXPERIMENTAL_MOE_MEMBER_BRANCHES =
    EXPERIMENTAL_MOE_TOP_K > NAS_ATTENTION_KV_HEADS
        ? EXPERIMENTAL_MOE_TOP_K : NAS_ATTENTION_KV_HEADS;
constexpr uint32_t EXPERIMENTAL_MOE_EXPERTS = 128;
// Experiment override: pool capacity limits outstanding physical batches,
// independently of request slots, worker CTAs, and the 16-row GEMM capacity.
#ifndef NAS_MOE_POOL
#define NAS_MOE_POOL 16
#endif
constexpr uint32_t EXPERIMENTAL_MOE_POOL = NAS_MOE_POOL;
enum ExperimentalBatchKind : uint32_t {
  EXPERIMENTAL_BATCH_W13 = 0,
  EXPERIMENTAL_BATCH_W2 = 1,
  EXPERIMENTAL_BATCH_QKV = 2,
  EXPERIMENTAL_BATCH_WO = 3,
  EXPERIMENTAL_BATCH_NORM = 4,
  EXPERIMENTAL_BATCH_TOPK = 5,
  EXPERIMENTAL_BATCH_EMBEDDING = 6,
  EXPERIMENTAL_BATCH_ADD = 7,
  EXPERIMENTAL_BATCH_SILU = 8,
  EXPERIMENTAL_BATCH_WEIGHTED_SUM = 9,
  EXPERIMENTAL_BATCH_ROUTER = 10,
  EXPERIMENTAL_BATCH_ATTENTION = 11,
  EXPERIMENTAL_BATCH_LM_HEAD = 12,
  EXPERIMENTAL_BATCH_ARGMAX = 13,
  EXPERIMENTAL_BATCH_KINDS = 14,
};
#ifndef NAS_MOE_LAYERS
#define NAS_MOE_LAYERS 1
#endif
constexpr uint32_t EXPERIMENTAL_MOE_LAYERS = NAS_MOE_LAYERS;
// The full Qwen checkpoint has 48 layers. Keep this prototype's supported
// range explicit; each layer still owns separate weights and operation IDs.
// Kinds select CUDA code; concrete operations bind each layer's own tensors.
// Four projection IDs per layer retain their old numbering. Additional native
// families are appended; repeated norms/adds each receive their own record.
#ifndef NAS_BATCH_OPERATOR_CAPACITY
#define NAS_BATCH_OPERATOR_CAPACITY 1024
#endif
constexpr uint32_t EXPERIMENTAL_BATCH_OPERATORS = NAS_BATCH_OPERATOR_CAPACITY;
// The comparison uses complete 16-row native windows.
#ifndef NAS_MOE_H
#define NAS_MOE_H 512
#endif
constexpr uint32_t EXPERIMENTAL_MOE_H = NAS_MOE_H;
#ifndef NAS_MOE_I
#define NAS_MOE_I 256
#endif
constexpr uint32_t EXPERIMENTAL_MOE_I = NAS_MOE_I;

// Marked linear operators provide their actual K/N dimensions at compilation.
// QKV and W_O need not be square or have the same input width: for Qwen3 they
// are 2048 -> 5120 and 4096 -> 2048. Keep the old toy defaults for unmarked
// graphs and standalone selector tests, which do not execute dense projections.
#ifndef NAS_DENSE_QKV_K
#define NAS_DENSE_QKV_K NAS_MOE_H
#endif
#ifndef NAS_DENSE_QKV_N
#define NAS_DENSE_QKV_N (3 * NAS_MOE_H / 2)
#endif
#ifndef NAS_DENSE_WO_K
#define NAS_DENSE_WO_K NAS_MOE_H
#endif
#ifndef NAS_DENSE_WO_N
#define NAS_DENSE_WO_N NAS_MOE_H
#endif
// A marked LM head supplies its actual [vocab, hidden] weight shape. The
// unused default shares the W_O instantiation in graphs without a readout.
#ifndef NAS_DENSE_LM_K
#define NAS_DENSE_LM_K NAS_DENSE_WO_K
#endif
#ifndef NAS_DENSE_LM_N
#define NAS_DENSE_LM_N NAS_DENSE_WO_N
#endif
constexpr uint32_t EXPERIMENTAL_DENSE_QKV_K = NAS_DENSE_QKV_K;
constexpr uint32_t EXPERIMENTAL_DENSE_QKV_N = NAS_DENSE_QKV_N;
constexpr uint32_t EXPERIMENTAL_DENSE_WO_K = NAS_DENSE_WO_K;
constexpr uint32_t EXPERIMENTAL_DENSE_WO_N = NAS_DENSE_WO_N;
constexpr uint32_t EXPERIMENTAL_DENSE_LM_K = NAS_DENSE_LM_K;
constexpr uint32_t EXPERIMENTAL_DENSE_LM_N = NAS_DENSE_LM_N;
constexpr uint32_t EXPERIMENTAL_MOE_ITEM_TAG = 0x80000000u;

#ifdef __CUDACC__
#define NAS_BATCH_INLINE __host__ __device__ __forceinline__
#else
#define NAS_BATCH_INLINE inline
#endif
NAS_BATCH_INLINE bool experimental_moe_is_expert_projection(uint32_t kind) {
  return kind == EXPERIMENTAL_BATCH_W13 || kind == EXPERIMENTAL_BATCH_W2;
}
NAS_BATCH_INLINE bool experimental_moe_is_projection(uint32_t kind) {
  return experimental_moe_is_expert_projection(kind) ||
         kind == EXPERIMENTAL_BATCH_QKV || kind == EXPERIMENTAL_BATCH_WO ||
         kind == EXPERIMENTAL_BATCH_ROUTER || kind == EXPERIMENTAL_BATCH_LM_HEAD;
}
// A KV head owns the slot's entire active chunk. Other families enqueue
// token positions individually. The attention kernel still sees active_rows.
NAS_BATCH_INLINE uint32_t experimental_moe_member_rows(uint32_t kind,
                                                       uint32_t active_rows) {
  return kind == EXPERIMENTAL_BATCH_ATTENTION ? 1u : active_rows;
}
#undef NAS_BATCH_INLINE

// One unfinished operation owns a slot. The controller counts both queued
// and dispatched members until it acquires their completions. Even an empty
// FIFO can still have outstanding work for this DataId and epoch.
struct ExperimentalMoePendingSlot {
  uint32_t remaining_members, data_id, epoch, op_id;
  unsigned long long ready_ns;
};

// One native operator family binds one layer's shared tensors. Its kind selects
// CUDA code, while its op_id selects this particular record and weight allocation.
// The host builds these records once; the running kernel never changes them.
struct ExperimentalBatchOperator {
  uint32_t kind, layer_id, resident_task_id, present, enabled;
  uint32_t input_width, output_width, num_experts, num_branches;
  void *input, *output, *weight_map;
  int32_t const *routing; // Only MoE: token-major [S*P,128], ranks 1..R; zero is absent.
  uint32_t threshold;
  unsigned long long timeout_ns;
  // We only support a single input and a single output, these feilds are hacks to
  // add a second input or a second output.
  void *second_input, *norm_weight, *embedding_table;
  int64_t const *token_ids;
  float *topk_weights;
  int32_t *expert_ranks;
  float const *routing_weights;
  uint32_t embedding_vocab;
  float epsilon;
};

struct ExperimentalMoeMember {
  uint32_t slot, token, branch, data_id, epoch;
};

//the structure that we use to hand work to workers. There is a limited number of them
struct alignas(16) ExperimentalMoeBatch {
  // Sequence identifies a dispatch within this invocation, and the index names reusable
  // storage. A late completion may never refer to a new occupant of that storage.
  uint32_t sequence, op_id, expert; // (op_id, expert) identifies the source bin.
  uint32_t live, count;
  // One worker consumes this entire list and publishes a single completion.
  ExperimentalMoeMember members[EXPERIMENTAL_MOE_BATCH_CAPACITY];
  // Note that inputs and outputs may lack spatial locality across rows.
  alignas(16) uint32_t input_rows[EXPERIMENTAL_MOE_BATCH_CAPACITY];
  alignas(16) uint32_t output_rows[EXPERIMENTAL_MOE_BATCH_CAPACITY];
};

// A token routes to distinct experts, so an expert bin has at most S*P
// members. Attention puts S*Hkv whole-chunk heads in one bin.
struct ExperimentalMoeActiveBin {
  uint64_t oldest, timeout_ns;
  uint32_t key, threshold;
  uint16_t count, reserved16;
  uint32_t reserved32;
};

// Each pending (slot, token, branch) has one link shared across all bins.
constexpr uint32_t EXPERIMENTAL_MOE_SELECTION_BINS =
    EXPERIMENTAL_BATCH_OPERATORS * EXPERIMENTAL_MOE_EXPERTS;
constexpr uint32_t EXPERIMENTAL_MOE_PENDING_ROWS =
    EXPERIMENTAL_MOE_STATE_SLOTS * EXPERIMENTAL_MOE_CHUNK_ROWS * EXPERIMENTAL_MOE_MEMBER_BRANCHES;

struct ExperimentalMoeFifo {
  ExperimentalMoeActiveBin active[EXPERIMENTAL_MOE_PENDING_ROWS];
  uint32_t active_position[EXPERIMENTAL_MOE_SELECTION_BINS];
  uint32_t head[EXPERIMENTAL_MOE_SELECTION_BINS];
  uint32_t tail[EXPERIMENTAL_MOE_SELECTION_BINS];
  uint32_t next[EXPERIMENTAL_MOE_PENDING_ROWS];
  uint32_t active_count;
};

struct ExperimentalMoeState {
  ExperimentalBatchOperator operators[EXPERIMENTAL_BATCH_OPERATORS];
  uint32_t num_operators; // Populated prefix; capacity is a checked upper bound.
  // -1 denotes ordinary work. A disabled marked dense operation keeps its ID
  // here, but its ready task follows the ordinary worker path.
  int32_t const *data_to_op_id;
  uint32_t next_sequence;
  // op_id identifies a concrete native family. Ordinary row operations use
  // branch zero; MoE uses R expert branches; attention uses Hkv head branches.
  // A decode pass uses only token zero, keeping the same capacity-based strides.
  ExperimentalMoePendingSlot pending[EXPERIMENTAL_MOE_STATE_SLOTS];
  ExperimentalMoeFifo fifo;
  ExperimentalMoeBatch batches[EXPERIMENTAL_MOE_POOL];
  nas_virtual_time::VirtualClock virtual_clock;
  nas_virtual_time::FinishStamp finish_stamps[EXPERIMENTAL_MOE_POOL];
  // Controller scratch for the acquired generation-tagged completions of one turn.
  unsigned long long due_items[EXPERIMENTAL_MOE_POOL];
  // Controller-only scratch. Only this decision's prepared prefix is read.
  uint32_t prepared_indices[EXPERIMENTAL_MOE_POOL];
};
}} // namespace mirage::runtime
