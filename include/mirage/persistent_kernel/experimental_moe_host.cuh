#pragma once
#include <algorithm>
#include <climits>
#include <initializer_list>
#include <memory>
#include <map>
#include <sstream>
#include <type_traits>

// Host validation for the deliberately small prototype. The native graph keeps
// truthful per-slot tensor views; only these validated views create the physical
// batch template. This does not relax ordinary ownership or dependency checks.
static void *experimental_moe_host_maps[EXPERIMENTAL_BATCH_OPERATORS] = {};
static int32_t *experimental_moe_host_data_to_op = nullptr;

static unsigned long long experimental_moe_unsigned_env(
    char const *name, unsigned long long fallback) {
  char const *text = std::getenv(name);
  if (text == nullptr) return fallback;
  if (*text == '\0') throw std::runtime_error(std::string("Empty ") + name);
  unsigned long long value = 0;
  for (char const *c = text; *c; c++) {
    if (*c < '0' || *c > '9' || value > (ULLONG_MAX - (*c - '0')) / 10ull)
      throw std::runtime_error(std::string("Invalid unsigned value for ") + name);
    value = value * 10ull + (*c - '0');
  }
  return value;
}

// Additional bindings are explicit native families, not every instance of a
// TaskType. In particular, transformer norm and final norm share one TaskType.
struct ExperimentalFamilySetting {
  uint32_t family, kind, enabled;
  int layer;
};

static char const *experimental_batch_kind_name(uint32_t kind) {
  switch (kind) {
    case EXPERIMENTAL_BATCH_W13: return "w13";
    case EXPERIMENTAL_BATCH_W2: return "w2";
    case EXPERIMENTAL_BATCH_QKV: return "qkv";
    case EXPERIMENTAL_BATCH_WO: return "wo";
    case EXPERIMENTAL_BATCH_NORM: return "norm";
    case EXPERIMENTAL_BATCH_TOPK: return "topk";
    case EXPERIMENTAL_BATCH_EMBEDDING: return "embedding";
    case EXPERIMENTAL_BATCH_ADD: return "add";
    case EXPERIMENTAL_BATCH_SILU: return "silu";
    case EXPERIMENTAL_BATCH_WEIGHTED_SUM: return "sum";
    case EXPERIMENTAL_BATCH_ROUTER: return "router";
    case EXPERIMENTAL_BATCH_ATTENTION: return "attention";
    case EXPERIMENTAL_BATCH_LM_HEAD: return "lm_head";
    case EXPERIMENTAL_BATCH_ARGMAX: return "argmax";
    default: return "unknown";
  }
}

static std::vector<ExperimentalFamilySetting> experimental_batch_family_settings() {
  std::vector<ExperimentalFamilySetting> result;
  char const *setting = std::getenv("MIRAGE_BATCH_FAMILIES");
  if (setting == nullptr || *setting == '\0') return result;
#if !NAS_BATCH_ALL_OPS
  throw std::runtime_error("MIRAGE_BATCH_FAMILIES requires NAS_BATCH_ALL_OPS=1");
#else
  std::stringstream entries(setting);
  std::string entry;
  while (std::getline(entries, entry, ',')) {
    std::stringstream fields(entry);
    std::string family, kind, layer, enabled, extra;
    if (!std::getline(fields, family, ':') || !std::getline(fields, kind, ':') ||
        !std::getline(fields, layer, ':') || !std::getline(fields, enabled, ':') ||
        std::getline(fields, extra, ':'))
      throw std::runtime_error("Batch families use family_id:kind:layer:enabled entries");
    auto integer = [](std::string const &text, bool allow_minus_one) -> uint32_t {
      if (allow_minus_one && text == "-1") return UINT32_MAX;
      uint64_t value = 0;
      if (text.empty()) throw std::runtime_error("Empty batch-family number");
      for (char ch : text) {
        if (ch < '0' || ch > '9' || value > (UINT32_MAX - uint32_t(ch - '0')) / 10u)
          throw std::runtime_error("Invalid batch-family number");
        value = value * 10u + uint32_t(ch - '0');
      }
      return static_cast<uint32_t>(value);
    };
    uint32_t selected_kind = EXPERIMENTAL_BATCH_KINDS;
    for (uint32_t k = EXPERIMENTAL_BATCH_NORM; k < EXPERIMENTAL_BATCH_KINDS; ++k)
      if (kind == experimental_batch_kind_name(k)) selected_kind = k;
    if (selected_kind == EXPERIMENTAL_BATCH_KINDS)
      throw std::runtime_error("Unknown additional batch-family kind: " + kind);
    auto layer_id = integer(layer, true);
    auto enabled_value = integer(enabled, false);
    if ((layer_id != UINT32_MAX && layer_id >= EXPERIMENTAL_MOE_LAYERS) || enabled_value > 1u)
      throw std::runtime_error("Invalid batch-family layer or enabled flag");
    result.push_back({integer(family, false), selected_kind, enabled_value,
                      layer_id == UINT32_MAX ? -1 : static_cast<int>(layer_id)});
  }
  std::sort(result.begin(), result.end(), [](auto const &a, auto const &b) {
    return a.family < b.family;
  });
  for (size_t i = 1; i < result.size(); ++i)
    if (result[i - 1].family == result[i].family)
      throw std::runtime_error("Duplicate explicit batch family");
  return result;
#endif
}

static bool experimental_batch_type_matches(uint32_t kind, TaskType type) {
  switch (kind) {
    case EXPERIMENTAL_BATCH_NORM: return type == TASK_RMS_NORM_HOPPER;
    case EXPERIMENTAL_BATCH_TOPK: return type == TASK_MOE_TOP1_ROW;
    case EXPERIMENTAL_BATCH_EMBEDDING: return type == TASK_EMBEDDING_INPUT;
    case EXPERIMENTAL_BATCH_ADD: return type == TASK_ELEMENTWISE_ADD_SM100;
    case EXPERIMENTAL_BATCH_SILU: return type == TASK_SILU_MUL;
    case EXPERIMENTAL_BATCH_WEIGHTED_SUM: return type == TASK_MOE_WEIGHTED_SUM;
    case EXPERIMENTAL_BATCH_ROUTER:
    case EXPERIMENTAL_BATCH_LM_HEAD: return type == TASK_LINEAR_SWAPAB_HOPPER;
    case EXPERIMENTAL_BATCH_ATTENTION: return type == TASK_ATTENTION_SLOT_HOPPER;
    case EXPERIMENTAL_BATCH_ARGMAX: return type == TASK_ARGMAX_ROW;
    default: return experimental_moe_kind(type) == static_cast<int>(kind);
  }
}

static void init_experimental_moe(
    ResidentRuntimeConfig &config,
    std::vector<TaskDesc> const &tasks,
    std::vector<FullDataDesc> const &data,
    std::vector<ResidentTaskDesc> const &resident_tasks,
    std::vector<uint32_t> const &slots,
    std::vector<TaskId> const &data_to_task) {
  auto requested_families = experimental_batch_family_settings();
  bool found = !requested_families.empty(), marked_dense = false;
  for (auto const &task : tasks) {
    int kind = experimental_moe_kind(task.task_type);
    found = found || kind >= 0;
    marked_dense = marked_dense || kind == EXPERIMENTAL_BATCH_QKV ||
                   kind == EXPERIMENTAL_BATCH_WO;
  }
  if (!found) {
#if NAS_SCHED_VIRTUAL_TIME
    throw std::runtime_error("Virtual scheduling requires an enabled binned family for every model DataId");
#else
    return;
#endif
  }
#ifdef NAS_MOE_OCCUPANCY
  // This optional recorder still describes W13/W2 only. Reject marked graphs
  // even with dense batching off, keeping the four comparison modes matched.
  if (marked_dense)
    throw std::runtime_error("NAS_MOE_OCCUPANCY does not support marked dense projections; use task/batch tracing instead");
#endif
  bool const native_prefill = config.prefill_chunk_capacity != 0;
  int const input_width = native_prefill ? 1 : int(EXPERIMENTAL_MOE_CHUNK_ROWS);
  if (config.num_request_slots != EXPERIMENTAL_MOE_STATE_SLOTS ||
      config.num_contexts < 0 || !config.context_input_is_int64 ||
      config.context_input_width != input_width ||
      config.num_gpus != 1 || config.num_local_schedulers != 1 ||
      config.num_workers < 1 || config.num_workers > 16 ||
      config.num_remote_schedulers != 0 || !config.split_worker_scheduler ||
      get_resident_execution_mode(config) != RESIDENT_EXECUTION_SCHEDULER_DISPATCH ||
      tasks.size() >= EXPERIMENTAL_MOE_ITEM_TAG ||
      data.size() >= EXPERIMENTAL_MOE_ITEM_TAG ||
      slots.size() != data.size() || data_to_task.size() != data.size()) {
    throw std::runtime_error("Experimental batching requires the compiled state-slot count, 1..16 workers, finite fixed-width int64 ContextIO, one split scheduler, single GPU resident scheduler_dispatch");
  }
  // Native prefill reads scalar prompt IDs into capacity-P slot storage. The
  // request policy supplies full chunks and then one-token decode passes.
  if (native_prefill &&
      (config.prefill_chunk_capacity != int(EXPERIMENTAL_MOE_CHUNK_ROWS) ||
       config.num_decode_requests < 0)) {
    throw std::runtime_error("Native prefill batching requires the compiled chunk capacity and a finite request queue");
  }
  if (!native_prefill && EXPERIMENTAL_MOE_CHUNK_ROWS > 1 &&
      (config.context_sequence_length != 1 || config.context_prefix_length != 0 ||
       config.num_contexts != config.num_request_slots ||
       config.num_decode_requests >= 0 || config.context_predicted_tokens != nullptr)) {
    throw std::runtime_error("Fixed chunk batching requires one full prefill pass per slot, without decode or imported prefixes");
  }
  // Pending storage grows with slots * tokens * branches. Stage it on the heap
  // so larger valid configurations do not overflow the CPU thread's stack.
  auto host_storage = std::make_unique<ExperimentalMoeState>();
  auto &host = *host_storage;
  for (uint32_t slot = 0; slot < EXPERIMENTAL_MOE_STATE_SLOTS; ++slot) {
    host.active_data[slot] = DATA_INVALID_ID;
  }
  auto early = experimental_moe_unsigned_env("MIRAGE_MOE_EARLY_COALESCE", 0);
  if (early > 1u) throw std::runtime_error("MIRAGE_MOE_EARLY_COALESCE must be 0 or 1");
  host.early_coalesce = static_cast<uint32_t>(early);
  auto deadline = experimental_moe_unsigned_env("MIRAGE_MOE_DEADLINE_COALESCE", 0);
  if (deadline > 1u) throw std::runtime_error("MIRAGE_MOE_DEADLINE_COALESCE must be 0 or 1");
  host.deadline_coalesce = static_cast<uint32_t>(deadline);
#if NAS_SELECTOR_HISTOGRAM || NAS_SELECTOR_FIFO
  // These selectors deliberately select ONE expert.
  // Reject other policies rather than silently ignoring a requested companion.
  if (early || deadline)
    throw std::runtime_error("Histogram/FIFO selection requires early/deadline coalescing disabled");
#endif
#ifdef NAS_MOE_OCCUPANCY
  // The archived recorder assumes one expert per physical batch.
  if (early || deadline) throw std::runtime_error("Coalescing requires batch tracing; the old occupancy recorder is unsupported");
#endif
#ifdef NAS_INVESTIGATE_ALL_ROWS
  if (early || deadline) throw std::runtime_error("Coalescing is only supported with independent progress");
#endif
  char const *setting = std::getenv("MIRAGE_DENSE_BATCHING");
  std::string dense_mode = setting == nullptr ? "none" : setting;
  if (dense_mode != "none" && dense_mode != "qkv" &&
      dense_mode != "wo" && dense_mode != "both")
    throw std::runtime_error("MIRAGE_DENSE_BATCHING must be none, qkv, wo, or both");
  auto moe_rows = experimental_moe_unsigned_env("MIRAGE_MOE_BATCH_ROWS", 4);
  auto moe_us = experimental_moe_unsigned_env("MIRAGE_MOE_TIMEOUT_US", 100);
  auto dense_rows = experimental_moe_unsigned_env("MIRAGE_DENSE_BATCH_ROWS", moe_rows);
  auto dense_us = experimental_moe_unsigned_env("MIRAGE_DENSE_TIMEOUT_US", moe_us);
  if (moe_rows == 0 || moe_rows > EXPERIMENTAL_MOE_BATCH_CAPACITY ||
      dense_rows == 0 || dense_rows > EXPERIMENTAL_MOE_BATCH_CAPACITY ||
      moe_us > 1000000ull || dense_us > 1000000ull)
    throw std::runtime_error("Experimental batching expects batch rows 1..16 and timeout 0..1000000 us");
  // Preserve the original projection identities: 4*layer + {W13,W2,QKV,WO}.
  // New concrete families are appended, regardless of which mode enables them.
  constexpr uint32_t projection_kinds = 4;
  host.num_operators = projection_kinds * EXPERIMENTAL_MOE_LAYERS;
  for (uint32_t op_id = 0; op_id < host.num_operators; ++op_id) {
    auto &op = host.operators[op_id];
    op.kind = op_id % projection_kinds;
    op.layer_id = op_id / projection_kinds;
    op.resident_task_id = RESIDENT_TASK_INVALID_ID;
    bool dense = op.kind == EXPERIMENTAL_BATCH_QKV || op.kind == EXPERIMENTAL_BATCH_WO;
    op.enabled = !dense || dense_mode == "both" ||
        (op.kind == EXPERIMENTAL_BATCH_QKV && dense_mode == "qkv") ||
        (op.kind == EXPERIMENTAL_BATCH_WO && dense_mode == "wo");
    switch (op.kind) {
      case EXPERIMENTAL_BATCH_W13: op.input_width = EXPERIMENTAL_MOE_H; op.output_width = 2 * EXPERIMENTAL_MOE_I; break;
      case EXPERIMENTAL_BATCH_W2: op.input_width = EXPERIMENTAL_MOE_I; op.output_width = EXPERIMENTAL_MOE_H; break;
      case EXPERIMENTAL_BATCH_QKV: op.input_width = EXPERIMENTAL_DENSE_QKV_K; op.output_width = EXPERIMENTAL_DENSE_QKV_N; break;
      case EXPERIMENTAL_BATCH_WO: op.input_width = EXPERIMENTAL_DENSE_WO_K; op.output_width = EXPERIMENTAL_DENSE_WO_N; break;
    }
    op.num_experts = dense ? 1 : EXPERIMENTAL_MOE_EXPERTS;
    op.num_branches = dense ? 1 : EXPERIMENTAL_MOE_TOP_K;
    op.threshold = dense ? dense_rows : moe_rows;
    op.timeout_ns = 1000ull * (dense ? dense_us : moe_us);
  }

  // Record every native family, including ordinary readout. One family must
  // have a single task signature; each enabled family has one DataId per slot.
  std::map<uint32_t, TaskType> native_families;
  for (size_t d = 0; d < data.size(); ++d) {
    if (data_to_task[d] >= tasks.size() || slots[d] >= EXPERIMENTAL_MOE_STATE_SLOTS ||
        data[d].resident_task_id >= static_cast<uint32_t>(config.num_resident_tasks))
      throw std::runtime_error("Invalid native task/family/slot mapping for batching");
    auto inserted = native_families.emplace(data[d].resident_task_id, tasks[data_to_task[d]].task_type);
    if (!inserted.second && inserted.first->second != tasks[data_to_task[d]].task_type)
      throw std::runtime_error("One resident family has different task types");
  }
  std::map<uint32_t, uint32_t> family_to_op;
  uint32_t families_per_kind[projection_kinds] = {};
  for (auto const &family : native_families) {
    int kind = experimental_moe_kind(family.second);
    if (kind < 0 || kind >= static_cast<int>(projection_kinds)) continue;
    uint32_t layer = families_per_kind[kind]++;
    if (layer >= EXPERIMENTAL_MOE_LAYERS)
      throw std::runtime_error("Too many projection families for NAS_MOE_LAYERS");
    uint32_t op_id = projection_kinds * layer + kind;
    auto &op = host.operators[op_id];
    op.resident_task_id = family.first;
    op.present = 1;
    family_to_op.emplace(family.first, op_id);
  }
  auto row_rows = experimental_moe_unsigned_env("MIRAGE_ROW_BATCH_ROWS", 1);
  auto row_us = experimental_moe_unsigned_env("MIRAGE_ROW_TIMEOUT_US", 0);
  if (row_rows == 0 || row_rows > EXPERIMENTAL_MOE_BATCH_CAPACITY || row_us > 1000000ull)
    throw std::runtime_error("Row batching expects threshold 1..16 and timeout 0..1000000 us");
  for (auto const &family : requested_families) {
    auto native = native_families.find(family.family);
    if (native == native_families.end() || !experimental_batch_type_matches(family.kind, native->second))
      throw std::runtime_error("Explicit batch family has a missing or incompatible native task type");
    if (family_to_op.count(family.family) || host.num_operators == EXPERIMENTAL_BATCH_OPERATORS)
      throw std::runtime_error("Duplicate family binding or insufficient operator capacity");
    uint32_t op_id = host.num_operators++;
    family_to_op.emplace(family.family, op_id);
    auto &op = host.operators[op_id];
    op.kind = family.kind;
    op.layer_id = static_cast<uint32_t>(family.layer); // UINT32_MAX for embedding and final readout.
    op.resident_task_id = family.family;
    op.present = 1;
    op.enabled = family.enabled;
    op.num_experts = 1;
    op.num_branches = 1;
    // The LM head uses the dense projection policy and the same indexed GEMM.
    bool const lm_head = family.kind == EXPERIMENTAL_BATCH_LM_HEAD;
    op.threshold = lm_head ? dense_rows : row_rows;
    op.timeout_ns = 1000ull * (lm_head ? dense_us : row_us);
    op.epsilon = 1e-6f; // Same fixed epsilon as the registered ordinary RMSNorm.
  }
  std::vector<std::vector<uint32_t>> count(host.num_operators,
      std::vector<uint32_t>(EXPERIMENTAL_MOE_STATE_SLOTS, 0u));
  std::vector<void *> weights(host.num_operators, nullptr), routing(host.num_operators, nullptr);
  std::vector<int32_t> data_to_op(data.size(), -1);
  auto tensor = [](TensorDesc const &t, int dtype, std::initializer_list<int> dims) {
    if (t.data_type != dtype || t.num_dims != static_cast<int>(dims.size()) || !t.base_ptr)
      throw std::runtime_error("Batch tensor dtype/rank mismatch");
    std::vector<int> shape(dims);
    size_t stride = 1;
    for (int axis = int(shape.size()) - 1; axis >= 0; --axis) {
      // Unit axes have no second element; their native parent stride can exceed
      // the local view's span (for example embedding IDs have shape [1,P]).
      if (t.dim[axis] != shape[axis] || (shape[axis] > 1 && t.stride[axis] != stride))
        throw std::runtime_error("Batch tensors require contiguous compiled-shape local views");
      stride *= shape[axis];
    }
  };
  auto same_pointer = [](void *&base, void *value) {
    if (base && base != value)
      throw std::runtime_error("Rows of one native family must share each bound allocation");
    base = value;
  };
  auto typed_pointer = [&](auto *&base, void *value) {
    if (base && static_cast<void const *>(base) != value)
      throw std::runtime_error("Rows of one native family must share each typed allocation");
    base = reinterpret_cast<std::remove_reference_t<decltype(base)>>(value);
  };
  int const P = EXPERIMENTAL_MOE_CHUNK_ROWS, R = EXPERIMENTAL_MOE_TOP_K;
  int const H = EXPERIMENTAL_MOE_H, I = EXPERIMENTAL_MOE_I, E = EXPERIMENTAL_MOE_EXPERTS;
  for (size_t d = 0; d < data.size(); ++d) {
    auto binding = family_to_op.find(data[d].resident_task_id);
#if NAS_SCHED_VIRTUAL_TIME
    if (binding == family_to_op.end() || !host.operators[binding->second].enabled)
      throw std::runtime_error("Virtual scheduling requires an enabled binned family for DataId " +
                               std::to_string(d) + " (resident family " +
                               std::to_string(data[d].resident_task_id) + ")");
#endif
    if (binding == family_to_op.end()) continue; // Explicitly ordinary family.
    uint32_t op_id = binding->second, slot = slots[d];
    auto &op = host.operators[op_id];
    auto const &task = tasks[data_to_task[d]];
    auto const &family = resident_tasks.at(data[d].resident_task_id);
    if (++count[op_id][slot] != 1 || data[d].initial_predecessor_count < 0)
      throw std::runtime_error("Batching requires one logical DataId per family and slot");
    if (op_id < projection_kinds * EXPERIMENTAL_MOE_LAYERS &&
        data[d].initial_predecessor_count == 0)
      throw std::runtime_error("Existing projection families must retain their non-root dependency");
    // A named family may be a root. Its existing zero predecessor count is
    // retained; dispatch_slot admits it after input preparation and activation.
    auto base = [&](TensorDesc const &view, size_t per_slot_bytes) {
      return static_cast<char *>(view.base_ptr) - size_t(slot) * per_slot_bytes;
    };
    auto const &x = data[d].inputs[0];
    auto const &y = data[d].outputs[0];
    if (experimental_moe_is_projection(op.kind)) {
      bool moe = op.kind == EXPERIMENTAL_BATCH_W13 || op.kind == EXPERIMENTAL_BATCH_W2;
      if (op.kind == EXPERIMENTAL_BATCH_ROUTER) {
        op.input_width = H; op.output_width = E;
      } else if (op.kind == EXPERIMENTAL_BATCH_LM_HEAD) {
        op.input_width = EXPERIMENTAL_DENSE_LM_K; op.output_width = EXPERIMENTAL_DENSE_LM_N;
      }
      int K = op.input_width, N = op.output_width;
      auto const &w = data[d].inputs[1];
      if (family.num_inputs != (moe ? 3 : 2) || family.num_outputs != 1)
        throw std::runtime_error("Projection binding has an unexpected signature");
      if (op.kind == EXPERIMENTAL_BATCH_W2 && (R > 1 || x.num_dims == 3))
        tensor(x, mirage::type::DT_BFLOAT16, {P, R, K});
      else tensor(x, mirage::type::DT_BFLOAT16, {P, K});
      if (moe && (R > 1 || y.num_dims == 3)) tensor(y, mirage::type::DT_BFLOAT16, {P, R, N});
      else tensor(y, mirage::type::DT_BFLOAT16, {P, N});
      if (moe) {
        tensor(w, mirage::type::DT_BFLOAT16, {E, N, K});
        auto const &r = data[d].inputs[2];
        tensor(r, mirage::type::DT_INT32, {P, E});
        same_pointer(routing[op_id], base(r, size_t(P) * E * 4));
        op.routing = static_cast<int32_t const *>(routing[op_id]);
      } else tensor(w, mirage::type::DT_BFLOAT16, {N, K});
      size_t input_rows = size_t(P) * (op.kind == EXPERIMENTAL_BATCH_W2 ? R : 1);
      same_pointer(op.input, base(x, input_rows * K * 2));
      same_pointer(op.output, base(y, size_t(P) * (moe ? R : 1) * N * 2));
      same_pointer(weights[op_id], w.base_ptr);
    } else switch (op.kind) {
      case EXPERIMENTAL_BATCH_NORM:
        if (family.num_inputs != 2 || family.num_outputs != 1) throw std::runtime_error("Norm signature mismatch");
        tensor(x, mirage::type::DT_BFLOAT16, {P, H});
        tensor(y, mirage::type::DT_BFLOAT16, {P, H});
        tensor(data[d].inputs[1], mirage::type::DT_BFLOAT16, {H});
        op.input_width = op.output_width = H;
        same_pointer(op.input, base(x, size_t(P) * H * 2));
        same_pointer(op.output, base(y, size_t(P) * H * 2));
        same_pointer(op.norm_weight, data[d].inputs[1].base_ptr);
        break;
      case EXPERIMENTAL_BATCH_TOPK:
        if (family.num_inputs != 1 || family.num_outputs != 2) throw std::runtime_error("Top-k signature mismatch");
        tensor(x, mirage::type::DT_BFLOAT16, {P, E});
        tensor(y, mirage::type::DT_FLOAT32, {P, R});
        tensor(data[d].outputs[1], mirage::type::DT_INT32, {P, E});
        op.input_width = E; op.output_width = R;
        same_pointer(op.input, base(x, size_t(P) * E * 2));
        typed_pointer(op.topk_weights, base(y, size_t(P) * R * 4));
        typed_pointer(op.expert_ranks, base(data[d].outputs[1], size_t(P) * E * 4));
        break;
      case EXPERIMENTAL_BATCH_EMBEDDING: {
        if (family.num_inputs != 2 || family.num_outputs != 1) throw std::runtime_error("Embedding signature mismatch");
        auto const &table = data[d].inputs[1];
        int vocab = table.dim[0];
        tensor(x, mirage::type::DT_INT64, {1, P});
        tensor(y, mirage::type::DT_BFLOAT16, {P, H});
        tensor(table, mirage::type::DT_BFLOAT16, {vocab, H});
        if (vocab < 1) throw std::runtime_error("Embedding vocabulary is empty");
        op.input_width = 1; op.output_width = H; op.embedding_vocab = vocab;
        typed_pointer(op.token_ids, base(x, size_t(P) * 8));
        same_pointer(op.embedding_table, table.base_ptr);
        same_pointer(op.output, base(y, size_t(P) * H * 2));
        break;
      }
      case EXPERIMENTAL_BATCH_ADD:
        if (family.num_inputs != 2 || family.num_outputs != 1) throw std::runtime_error("Add signature mismatch");
        tensor(x, mirage::type::DT_BFLOAT16, {P, H});
        tensor(data[d].inputs[1], mirage::type::DT_BFLOAT16, {P, H});
        tensor(y, mirage::type::DT_BFLOAT16, {P, H});
        op.input_width = op.output_width = H;
        same_pointer(op.input, base(x, size_t(P) * H * 2));
        same_pointer(op.second_input, base(data[d].inputs[1], size_t(P) * H * 2));
        same_pointer(op.output, base(y, size_t(P) * H * 2));
        break;
      case EXPERIMENTAL_BATCH_SILU:
        if (family.num_inputs != 1 || family.num_outputs != 1) throw std::runtime_error("SiLU signature mismatch");
        tensor(x, mirage::type::DT_BFLOAT16, {P, R, 2 * I});
        tensor(y, mirage::type::DT_BFLOAT16, {P, R, I});
        op.input_width = 2 * I; op.output_width = I;
        same_pointer(op.input, base(x, size_t(P) * R * 2 * I * 2));
        same_pointer(op.output, base(y, size_t(P) * R * I * 2));
        break;
      case EXPERIMENTAL_BATCH_WEIGHTED_SUM:
        if (family.num_inputs != 2 || family.num_outputs != 1) throw std::runtime_error("Weighted sum signature mismatch");
        tensor(x, mirage::type::DT_BFLOAT16, {P, R, H});
        tensor(data[d].inputs[1], mirage::type::DT_FLOAT32, {P, R});
        tensor(y, mirage::type::DT_BFLOAT16, {P, H});
        op.input_width = op.output_width = H;
        same_pointer(op.input, base(x, size_t(P) * R * H * 2));
        typed_pointer(op.routing_weights, base(data[d].inputs[1], size_t(P) * R * 4));
        same_pointer(op.output, base(y, size_t(P) * H * 2));
        break;
      case EXPERIMENTAL_BATCH_ARGMAX:
        if (family.num_inputs != 1 || family.num_outputs != 1 || x.num_dims != 2 || x.dim[1] <= 0)
          throw std::runtime_error("Argmax requires a logits chunk and a scalar prediction");
        if (op.input_width == 0) op.input_width = x.dim[1];
        op.output_width = 1;
        tensor(x, mirage::type::DT_BFLOAT16, {P, int(op.input_width)});
        tensor(y, mirage::type::DT_INT64, {1, 1});
        // Each slot owns P logits rows and one token ID. The native TaskDesc
        // already points at both views; no per-member pointers are needed.
        same_pointer(op.input, base(x, size_t(P) * op.input_width * sizeof(__nv_bfloat16)));
        same_pointer(op.output, base(y, sizeof(int64_t)));
        break;
      case EXPERIMENTAL_BATCH_ATTENTION: {
        if (task.task_metadata.merge_task_offset != 1)
          throw std::runtime_error("Requested attention family must use joined_heads=True registration");
        if (op.enabled && !native_prefill)
          throw std::runtime_error("Binned attention requires native prefill; imported-prefix restoration is ordinary-only");
        auto const &k = data[d].inputs[1];
        int heads = k.dim[2], D = 128;
        if (k.num_dims != 4 || heads < 1 || y.num_dims != 2)
          throw std::runtime_error("Joined attention needs a positive full-head cache view");
        int G = y.dim[1] / (heads * D);
        if ((family.num_inputs != 3 && family.num_inputs != 5 && family.num_inputs != 7) ||
            family.num_outputs != 3 || heads < 1 || (G != 4 && G != 8) ||
            heads > int(EXPERIMENTAL_MOE_MEMBER_BRANCHES))
          throw std::runtime_error("Joined attention has incompatible heads or signature");
        // Queue capacity and the uint16 FIFO-count bound use this compiled
        // head count. The larger MoE member stride alone is not a safe bound.
        if (op.enabled && heads != NAS_ATTENTION_KV_HEADS)
          throw std::runtime_error("Binned attention head count must match NAS_ATTENTION_KV_HEADS");
        tensor(x, mirage::type::DT_BFLOAT16, {P, heads * (G + 2) * D});
        tensor(y, mirage::type::DT_BFLOAT16, {P, heads * G * D});
        tensor(k, mirage::type::DT_BFLOAT16, {1, 64, heads, D});
        tensor(data[d].inputs[2], mirage::type::DT_BFLOAT16, {1, 64, heads, D});
        // Existing attention binding validation checks exact input/output cache
        // aliases, private slot ownership, norm/RoPE inputs, and cross-task aliases.
        // Execution uses the generated TaskDesc; no duplicate cache table needed.
        op.num_branches = heads;
        op.input_width = heads * (G + 2) * D; op.output_width = heads * G * D;
        same_pointer(op.input, base(x, size_t(P) * op.input_width * 2));
        same_pointer(op.output, base(y, size_t(P) * op.output_width * 2));
        break;
      }
      default: throw std::runtime_error("Unsupported explicit batch-family binding");
    }
    data_to_op[d] = static_cast<int32_t>(op_id);
  }
  for (uint32_t op_id = 0; op_id < host.num_operators; ++op_id) {
    auto const &op = host.operators[op_id];
    if (!op.present) continue;
    for (uint32_t slot = 0; slot < EXPERIMENTAL_MOE_STATE_SLOTS; ++slot)
      if (count[op_id][slot] != 1)
        throw std::runtime_error("Missing logical operation/slot binding");
  }
  if ((dense_mode == "qkv" || dense_mode == "both") && !host.operators[EXPERIMENTAL_BATCH_QKV].present)
    throw std::runtime_error("QKV batching requested without a marked QKV operation");
  if ((dense_mode == "wo" || dense_mode == "both") && !host.operators[EXPERIMENTAL_BATCH_WO].present)
    throw std::runtime_error("W_O batching requested without a marked W_O operation");

  // Only matrix projections consume a TMA weight map. Row adapters retain named
  // pointers with their real types.
  for (uint32_t op_id = 0; op_id < host.num_operators; ++op_id) {
    auto &op = host.operators[op_id];
    if (!op.present) continue;
    if (experimental_moe_is_projection(op.kind)) {
      CUtensorMap map;
      uint64_t shape[2] = {uint64_t(op.num_experts) * op.output_width, op.input_width};
      uint64_t stride[2] = {1, op.input_width};
      uint32_t tile[2] = {64, 64};
      mirage::runtime::fill_tma_desc<mirage::runtime::bfloat16, 3, 3, 3, 2>(
          &map, weights[op_id], shape, stride, tile, 1, 1);
      CUDA_CHECK(cudaMalloc(&experimental_moe_host_maps[op_id], sizeof(CUtensorMap)));
      CUDA_CHECK(cudaMemcpy(experimental_moe_host_maps[op_id], &map, sizeof(map), cudaMemcpyHostToDevice));
      op.weight_map = experimental_moe_host_maps[op_id];
    }
    fprintf(stderr, "BATCH_OPERATOR op_id=%u kind=%u kind_name=%s layer=%d resident_task_id=%u enabled=%u K=%u N=%u E=%u threshold=%u timeout_ns=%llu branches=%u chunk_rows=%u\n",
            op_id, op.kind, experimental_batch_kind_name(op.kind), int(op.layer_id), op.resident_task_id,
            op.enabled, op.input_width, op.output_width, op.num_experts, op.threshold,
            op.timeout_ns, op.num_branches, EXPERIMENTAL_MOE_CHUNK_ROWS);
  }
  for (auto const &family : native_families) {
    auto found = family_to_op.find(family.first);
    int op_id = found == family_to_op.end() ? -1 : int(found->second);
    bool enabled = op_id >= 0 && host.operators[op_id].enabled;
    fprintf(stderr, "BATCH_FAMILY resident_task_id=%u task_type=%d op_id=%d execution=%s\n",
            family.first, int(family.second), op_id, enabled ? "binned" : "ordinary");
  }
  CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&experimental_moe_host_data_to_op),
                        data_to_op.size() * sizeof(int32_t)));
  CUDA_CHECK(cudaMemcpy(experimental_moe_host_data_to_op, data_to_op.data(),
                        data_to_op.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
  host.data_to_op_id = experimental_moe_host_data_to_op;
  CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&config.experimental_moe), sizeof(host)));
  CUDA_CHECK(cudaMemcpy(config.experimental_moe, &host, sizeof(host), cudaMemcpyHostToDevice));
  fprintf(stderr, "EXPERIMENTAL_MOE enabled: state_slots=%u batch_capacity=%u workers=%d descriptors=%u dense=%s H=%u I=%u queues(worker,completion,control)=(%llu,%llu,%llu)\n",
          EXPERIMENTAL_MOE_STATE_SLOTS, EXPERIMENTAL_MOE_BATCH_CAPACITY,
          config.num_workers, EXPERIMENTAL_MOE_POOL, dense_mode.c_str(),
          EXPERIMENTAL_MOE_H, EXPERIMENTAL_MOE_I,
          static_cast<unsigned long long>(config.per_worker_queue_len),
          static_cast<unsigned long long>(config.per_completion_queue_len),
          static_cast<unsigned long long>(config.per_sched_queue_len));
}

static void finalize_experimental_moe(ResidentRuntimeConfig &config) {
  if (config.experimental_moe == nullptr) return;
  CUDA_CHECK(cudaFree(config.experimental_moe));
  config.experimental_moe = nullptr;
  CUDA_CHECK(cudaFree(experimental_moe_host_data_to_op));
  experimental_moe_host_data_to_op = nullptr;
  for (uint32_t op_id = 0; op_id < EXPERIMENTAL_BATCH_OPERATORS; op_id++) {
    CUDA_CHECK(cudaFree(experimental_moe_host_maps[op_id]));
    experimental_moe_host_maps[op_id] = nullptr;
  }
}
