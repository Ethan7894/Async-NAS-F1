#pragma once

// Isolated overnight experiment. The opt-in runtime has one metadata owner and
// a fixed, small shape; these are storage records, not another scheduler API.
#include <cstdint>

// Opt in in this isolated experiment. Setting this to zero selects the preserved
// selector, so the same graph/kernels can be used for a matched comparison.
#ifndef NAS_SELECTOR_HISTOGRAM
#define NAS_SELECTOR_HISTOGRAM 0
#endif
#ifndef NAS_SELECTOR_FIFO
#define NAS_SELECTOR_FIFO 0
#endif
#if NAS_SELECTOR_FIFO && NAS_SELECTOR_HISTOGRAM
#error "Select either persistent FIFO bins or rebuilt histograms, not both"
#endif
// Independent opt-ins for the winner-loop experiment. Both zero reproduces
// the previous FIFO path, including its storage layout and per-bin checks.
#ifndef NAS_FIFO_CACHE_OLDEST
#define NAS_FIFO_CACHE_OLDEST 0
#endif
#ifndef NAS_FIFO_SKIP_STATIC_CHECKS
#define NAS_FIFO_SKIP_STATIC_CHECKS 0
#endif
#if (NAS_FIFO_CACHE_OLDEST || NAS_FIFO_SKIP_STATIC_CHECKS) && !NAS_SELECTOR_FIFO
#error "FIFO winner optimizations require NAS_SELECTOR_FIFO=1"
#endif

// Compact active records are an independent experiment, off by default.
// Compare against the already-validated cached/unchecked FIFO, not a policy change.
#ifndef NAS_FIFO_HOT_RECORDS
#define NAS_FIFO_HOT_RECORDS 0
#endif
#if NAS_FIFO_HOT_RECORDS && (!NAS_SELECTOR_FIFO || !NAS_FIFO_CACHE_OLDEST || !NAS_FIFO_SKIP_STATIC_CHECKS)
#error "Hot records require the cached, unchecked FIFO baseline"
#endif

// Additional families are opt-in; the preserved four-projection harness stays valid.
#ifndef NAS_BATCH_ALL_OPS
#define NAS_BATCH_ALL_OPS 0
#endif
#if NAS_BATCH_ALL_OPS && !NAS_SELECTOR_FIFO
#error "All-operation batching uses the existing FIFO selector"
#endif
#if NAS_BATCH_ALL_OPS && (defined(NAS_INVESTIGATE_ALL_ROWS) || defined(NAS_MOE_OCCUPANCY) || defined(NAS_COMPARE_TASK_TIMING) || defined(NAS_DENSE_PROMPT_STATS_ADDRESS) || defined(NAS_SLOT_POOL_STATS_ADDRESS) || defined(NAS_LATENCY_DIAGNOSTIC))
#error "Legacy projection-only diagnostics do not describe all-operation bins"
#endif

#ifndef NAS_SCHED_VIRTUAL_TIME
#define NAS_SCHED_VIRTUAL_TIME 0
#endif
#if NAS_SCHED_VIRTUAL_TIME
#if !defined(MIRAGE_EXPERIMENTAL_MOE_BATCHING) || !NAS_SELECTOR_FIFO || !NAS_BATCH_ALL_OPS || \
    !defined(MODE_OFFLINE) || defined(MODE_ONLINE_PINNED) || defined(MODE_ONLINE) || \
    defined(MODE_ONLINE_NOTOKEN) || defined(MODE_ONEPASS) || defined(MODE_MULTI_TURN)
#error "Virtual scheduling requires offline experimental FIFO all-operation batching"
#endif
#if defined(NAS_INVESTIGATE_COMPLETION_BUDGET) || defined(NAS_INVESTIGATE_LOCKSTEP_RESTART)
#error "Virtual scheduling requires full due-completion drains and independent slot restarts"
#endif
#include "experimental_moe_virtual_time.cuh"
#endif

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
// The storage stride is therefore independent of the model's MoE top-k.
#ifndef NAS_ATTENTION_KV_HEADS
#define NAS_ATTENTION_KV_HEADS 4
#endif
constexpr uint32_t EXPERIMENTAL_MOE_MEMBER_BRANCHES = NAS_BATCH_ALL_OPS
    ? (EXPERIMENTAL_MOE_TOP_K > NAS_ATTENTION_KV_HEADS
           ? EXPERIMENTAL_MOE_TOP_K : NAS_ATTENTION_KV_HEADS)
    : EXPERIMENTAL_MOE_TOP_K;
constexpr uint32_t EXPERIMENTAL_MOE_PENDING_ROWS =
    EXPERIMENTAL_MOE_STATE_SLOTS * EXPERIMENTAL_MOE_CHUNK_ROWS * EXPERIMENTAL_MOE_MEMBER_BRANCHES;
static_assert(EXPERIMENTAL_MOE_CHUNK_ROWS >= 1 && EXPERIMENTAL_MOE_CHUNK_ROWS <= 4,
              "Chunk capacity supports one through four token rows");
static_assert(EXPERIMENTAL_MOE_TOP_K >= 1 && EXPERIMENTAL_MOE_TOP_K <= 8,
              "Joined MoE batching supports one through eight branches");
// These older diagnostics describe one physical row per active slot. Reject
// unsupported combinations instead of silently counting branches as requests.
#if (NAS_MOE_TOP_K > 1 || NAS_PREFILL_CHUNK_ROWS > 1) && \
    (defined(NAS_INVESTIGATE_ALL_ROWS) || defined(NAS_INVESTIGATE_LOCKSTEP_RESTART) || \
     defined(NAS_MOE_OCCUPANCY) || defined(NAS_COMPARE_TASK_TIMING))
#error "Legacy cohort, occupancy, and task-timing modes require one token and one branch per slot"
#endif
constexpr uint32_t EXPERIMENTAL_MOE_EXPERTS = 128;
// Experiment override: pool capacity limits outstanding physical batches,
// independently of request slots, worker CTAs, and the 16-row GEMM capacity.
#ifndef NAS_MOE_POOL
#define NAS_MOE_POOL 16
#endif
constexpr uint32_t EXPERIMENTAL_MOE_POOL = NAS_MOE_POOL;
static_assert(NAS_MOE_POOL > 0 && NAS_MOE_POOL < 0x04000000ULL,
              "Descriptor indices must fit below the attention member tag bits");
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
  EXPERIMENTAL_BATCH_KINDS = NAS_BATCH_ALL_OPS ? 14 : 4,
};
#ifndef NAS_MOE_LAYERS
#define NAS_MOE_LAYERS 1
#endif
constexpr uint32_t EXPERIMENTAL_MOE_LAYERS = NAS_MOE_LAYERS;
// The full Qwen checkpoint has 48 layers. Keep this prototype's supported
// range explicit; each layer still owns separate weights and operation IDs.
static_assert(EXPERIMENTAL_MOE_LAYERS >= 1 && EXPERIMENTAL_MOE_LAYERS <= 48,
              "This experiment supports one through 48 sequential layers");
// Kinds select CUDA code; concrete operations bind each layer's own tensors.
// Four projection IDs per layer retain their old numbering. Additional native
// families are appended; repeated norms/adds each receive their own record.
constexpr uint32_t EXPERIMENTAL_PROJECTION_OPERATORS = 4 * EXPERIMENTAL_MOE_LAYERS;
#ifndef NAS_BATCH_OPERATOR_CAPACITY
#define NAS_BATCH_OPERATOR_CAPACITY 1024
#endif
constexpr uint32_t EXPERIMENTAL_BATCH_OPERATORS = NAS_BATCH_ALL_OPS
    ? NAS_BATCH_OPERATOR_CAPACITY : EXPERIMENTAL_PROJECTION_OPERATORS;
static_assert(EXPERIMENTAL_BATCH_OPERATORS >= EXPERIMENTAL_PROJECTION_OPERATORS &&
              EXPERIMENTAL_BATCH_OPERATORS <= 2048,
              "Operation capacity must contain projections and fit the trace ID");
// The comparison uses complete 16-row native windows. Slot indexing and
// pending-table scans also support intermediate multiples of sixteen.
static_assert(EXPERIMENTAL_MOE_STATE_SLOTS >= 16 &&
              EXPERIMENTAL_MOE_STATE_SLOTS <= 4096 &&
              EXPERIMENTAL_MOE_STATE_SLOTS % 16 == 0,
              "This isolated sweep requires 16 through 4096 slots in multiples of 16");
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
static_assert(EXPERIMENTAL_DENSE_QKV_K > 0 && EXPERIMENTAL_DENSE_QKV_N > 0 &&
                  EXPERIMENTAL_DENSE_WO_K > 0 && EXPERIMENTAL_DENSE_WO_N > 0 &&
                  EXPERIMENTAL_DENSE_LM_K > 0 && EXPERIMENTAL_DENSE_LM_N > 0 &&
                  EXPERIMENTAL_DENSE_QKV_K % 64 == 0 &&
                  EXPERIMENTAL_DENSE_QKV_N % 64 == 0 &&
                  EXPERIMENTAL_DENSE_WO_K % 64 == 0 &&
                  EXPERIMENTAL_DENSE_WO_N % 64 == 0 &&
                  EXPERIMENTAL_DENSE_LM_K % 64 == 0 &&
                  EXPERIMENTAL_DENSE_LM_N % 64 == 0,
              "Compact dense projections require positive 64-aligned K/N");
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

// A transient selector row, reconstructed from its slot; never stored in state.
struct ExperimentalMoePending {
  uint32_t pending, data_id, epoch, expert, op_id;
  unsigned long long ready_ns;
};

// One unfinished logical operation owns a slot. Its members share identity and
// readiness, while expert IDs stay per token/branch. A set bit means undispatched
// work; immutable descriptors own the dispatched members. Keep this header and
// expert table until remaining_branches reaches zero, even when the mask is empty.
struct ExperimentalMoePendingSlot {
  uint32_t pending_mask, data_id, epoch, op_id;
  unsigned long long ready_ns;
  uint32_t experts[EXPERIMENTAL_MOE_CHUNK_ROWS][EXPERIMENTAL_MOE_MEMBER_BRANCHES];
};
static_assert(EXPERIMENTAL_MOE_CHUNK_ROWS * EXPERIMENTAL_MOE_MEMBER_BRANCHES <= 32,
              "One pending bit per token/branch member must fit in uint32_t");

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
  // Named row-kernel bindings. Only the fields required by kind are populated;
  // no field doubles as a differently typed output or weight descriptor.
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

struct alignas(16) ExperimentalMoeBatch {
  // Sequence identifies a dispatch within this invocation, and the index names reusable
  // storage. A late completion may never refer to a new occupant of that storage.
  uint32_t sequence, live, op_id, expert, count; // expert is the first mask entry.
  uint32_t expert_count; // At most two for early or deadline coalescing.
  // One worker consumes this entire list and publishes a single completion.
  ExperimentalMoeMember members[EXPERIMENTAL_MOE_BATCH_CAPACITY];
  // Compact physical rows gather/scatter independently. Let t=slot*P+token:
  // W13 reads t and writes t*R+branch; W2 reads/writes t*R+branch.
  // Row operations and dense projections read/write t. SiLU and the weighted
  // sum address all R branch vectors inside their adapter. For attention,
  // token is zero and the copied TaskDesc selects a head of the whole chunk.
  // Argmax uses its native TaskDesc to write one prediction at index slot.
  // This mixes prefill/decode members without moving activation buffers.
  alignas(16) uint32_t input_rows[EXPERIMENTAL_MOE_BATCH_CAPACITY];
  alignas(16) uint32_t output_rows[EXPERIMENTAL_MOE_BATCH_CAPACITY];
  // Expert-major membership. Only mask[0..expert_count) rows are read by the
  // kernel; the controller initializes those complete 16-entry rows on reuse.
  // Each physical row has binary membership in exactly one expert. Logical
  // top-k is expanded by the scheduler; the physical kernel still uses top-1.
  alignas(16) int32_t routing[EXPERIMENTAL_MOE_EXPERTS *
                              EXPERIMENTAL_MOE_BATCH_CAPACITY];
  alignas(16) int32_t mask[EXPERIMENTAL_MOE_EXPERTS + 4];
};

struct PreparedDispatch {
  uint32_t descriptor_index, worker;
};

// Diagnostic boundaries only. The controller aggregates successful selections
// after publishing their descriptors.
struct ExperimentalMoeSelectionTiming {
  unsigned long long boundary[5] = {};
  uint32_t groups = 0u;
};

#ifdef NAS_DISPATCH_BREAKDOWN
struct ExperimentalMoeDispatchTiming {
  unsigned long long begin, lookup_end, selection_end, descriptor_end;
#ifdef NAS_SELECTOR_BREAKDOWN
  ExperimentalMoeSelectionTiming selector;
  uint32_t group_count;
  unsigned long long membership_begin, membership_end;
#endif
};
#endif

// Temporary bin statistics owned by the ONE controller. Separate arrays keep
// the 16-bit counts compact (a count/timestamp struct would have padding).
// A MoE token routes to distinct experts, so each expert bin has at most S*P
// members. Attention puts S*Hkv whole-chunk heads in one bin.
constexpr uint32_t EXPERIMENTAL_MOE_SELECTION_BINS =
    EXPERIMENTAL_BATCH_OPERATORS * EXPERIMENTAL_MOE_EXPERTS;
static_assert(uint64_t(EXPERIMENTAL_MOE_STATE_SLOTS) * EXPERIMENTAL_MOE_CHUNK_ROWS <= UINT16_MAX &&
                  (!NAS_BATCH_ALL_OPS ||
                   uint64_t(EXPERIMENTAL_MOE_STATE_SLOTS) * NAS_ATTENTION_KV_HEADS <= UINT16_MAX),
              "A selector bin must fit in its uint16_t count");
struct ExperimentalMoeSelectionScratch {
  uint16_t count[EXPERIMENTAL_MOE_SELECTION_BINS];
  uint64_t oldest[EXPERIMENTAL_MOE_SELECTION_BINS];
  // There cannot be more touched bins than pending token/branch positions.
  uint32_t touched[EXPERIMENTAL_MOE_PENDING_ROWS];
};

// Persistent bins owned by the ONE controller. count is the FIFO length, not
// another independently maintained histogram. Only undispatched members live
// here; descriptors own members after dispatch. Each flat (slot,token,branch)
// position supplies one link, so we do not reserve a large FIFO for every bin.
// The scan reads this contiguous record without first following key-indexed
// arrays. Count is authoritative here in the hot variant; there is no second
// count to keep in sync. Explicit reserved fields make CPU/GPU replay bytes
// deterministic and keep the record naturally 32 bytes.
struct ExperimentalMoeActiveBin {
  uint64_t oldest, timeout_ns;
  uint32_t key, threshold;
  uint16_t count, reserved16;
  uint32_t reserved32;
};
static_assert(sizeof(ExperimentalMoeActiveBin) == 32);

#if NAS_FIFO_HOT_RECORDS
struct ExperimentalMoeFifo {
  ExperimentalMoeActiveBin active[EXPERIMENTAL_MOE_PENDING_ROWS];
  // Zero means empty; otherwise position+1. Reset invalidates stale records.
  uint32_t active_position[EXPERIMENTAL_MOE_SELECTION_BINS];
  uint32_t head[EXPERIMENTAL_MOE_SELECTION_BINS];
  uint32_t tail[EXPERIMENTAL_MOE_SELECTION_BINS];
  uint32_t next[EXPERIMENTAL_MOE_PENDING_ROWS];
  uint32_t active_count;
};
#else
// Keep the control's byte layout as well as its behavior unchanged.
struct ExperimentalMoeFifo {
  uint16_t count[EXPERIMENTAL_MOE_SELECTION_BINS];
  uint32_t head[EXPERIMENTAL_MOE_SELECTION_BINS];
  uint32_t tail[EXPERIMENTAL_MOE_SELECTION_BINS];
  uint32_t next[EXPERIMENTAL_MOE_PENDING_ROWS];
  uint32_t active[EXPERIMENTAL_MOE_PENDING_ROWS];
  uint32_t active_count;
  // The head member's slot retains ready_ns until all its members complete.
  // Optional duplication saves the dependent head -> slot lookup on every
  // winner scan. Only first append and a partial dispatch change a bin's age.
#if NAS_FIFO_CACHE_OLDEST
  uint64_t oldest[EXPERIMENTAL_MOE_SELECTION_BINS];
#endif
};

#endif

struct ExperimentalMoeState {
  ExperimentalBatchOperator operators[EXPERIMENTAL_BATCH_OPERATORS];
  uint32_t num_operators; // Populated prefix; capacity is a checked upper bound.
  // -1 denotes ordinary work. A disabled marked dense operation keeps its ID
  // here, but its ready task follows the ordinary worker path.
  int32_t const *data_to_op_id;
  uint32_t in_flight, next_sequence;
  uint32_t early_coalesce; // Host opt-ins; preserved across invocation resets.
  uint32_t deadline_coalesce;
  // Sequential layers permit one unfinished batched logical operation per slot.
  // The single scheduler counts unfinished members of this slot's DataId.
  // A chunk of n tokens contributes n row members, n*R expert members, or
  // Hkv whole-chunk attention members. Reaching zero releases the successors.
  uint32_t remaining_branches[EXPERIMENTAL_MOE_STATE_SLOTS];
  // active_data[slot] is an OPTIONAL correctness guard, not needed for valid
  // scheduling or the join. Activation checks remaining==0 and active==INVALID
  // to enforce the one-unfinished-operation assumption. Clear active BEFORE
  // complete_logical, because that call may immediately ready another operation.
  uint32_t active_data[EXPERIMENTAL_MOE_STATE_SLOTS];
  // op_id identifies a concrete native family. Ordinary row operations use
  // branch zero; MoE uses R expert branches; attention uses Hkv head branches.
  // A decode pass uses only token zero, keeping the same capacity-based strides.
  ExperimentalMoePendingSlot pending[EXPERIMENTAL_MOE_STATE_SLOTS];
  // Single-controller storage stays off the thread-local stack. FIFO bins are
  // persistent readiness state. Histogram/legacy instead rebuild scratch on
  // each selection and are retained for comparisons in this isolated copy.
#if NAS_SELECTOR_FIFO
  ExperimentalMoeFifo fifo;
#elif NAS_SELECTOR_HISTOGRAM
  ExperimentalMoeSelectionScratch selection;
#else
  bool selection_seen[EXPERIMENTAL_MOE_PENDING_ROWS];
#endif
  ExperimentalMoeBatch batches[EXPERIMENTAL_MOE_POOL];
#if NAS_SCHED_VIRTUAL_TIME
  nas_virtual_time::VirtualClock virtual_clock;
  nas_virtual_time::FinishStamp finish_stamps[EXPERIMENTAL_MOE_POOL];
  // Controller scratch for the acquired generation-tagged completions of one turn.
  unsigned long long due_items[EXPERIMENTAL_MOE_POOL];
#endif
  // Controller-only scratch. Only this decision's prepared prefix is read.
  PreparedDispatch prepared_dispatches[EXPERIMENTAL_MOE_POOL];
#ifdef NAS_LATENCY_DIAGNOSTIC
  unsigned long long prepare_duration_ns[EXPERIMENTAL_MOE_POOL];
#endif
#if defined(NAS_DENSE_PROMPT_STATS_ADDRESS) || defined(NAS_SELECTOR_BREAKDOWN)
  uint32_t prepared_reason[EXPERIMENTAL_MOE_POOL];
#endif
#ifdef NAS_DISPATCH_BREAKDOWN
  ExperimentalMoeDispatchTiming prepared_timing[EXPERIMENTAL_MOE_POOL];
#endif
};
}} // namespace mirage::runtime
