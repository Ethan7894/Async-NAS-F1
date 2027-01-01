// Exercise production FIFO links when attention heads, not MoE top-k, set the
// member stride. The oracle stores explicit member IDs in std::deque per bin.
// No CUDA device or scheduler simulation is needed for these selector checks.
#include "experimental_moe_fifo.h"
#include <algorithm>
#include <cassert>
#include <deque>
#include <iostream>
#include <map>
#include <memory>
#include <vector>
using namespace mirage::runtime;

static_assert(NAS_BATCH_ALL_OPS && NAS_SELECTOR_FIFO && NAS_FIFO_HOT_RECORDS);
static_assert(EXPERIMENTAL_MOE_TOP_K == 1);
static_assert(NAS_ATTENTION_KV_HEADS == 3 || NAS_ATTENTION_KV_HEADS == 4);
static_assert(EXPERIMENTAL_MOE_CHUNK_ROWS == 4);
static_assert(EXPERIMENTAL_MOE_MEMBER_BRANCHES == NAS_ATTENTION_KV_HEADS);
static_assert(EXPERIMENTAL_BATCH_OPERATORS > 304);

namespace {
constexpr uint32_t S = EXPERIMENTAL_MOE_STATE_SLOTS;
constexpr uint32_t P = EXPERIMENTAL_MOE_CHUNK_ROWS;
constexpr uint32_t M = EXPERIMENTAL_MOE_MEMBER_BRANCHES;
constexpr uint32_t E = EXPERIMENTAL_MOE_EXPERTS;
constexpr uint32_t N = EXPERIMENTAL_MOE_PENDING_ROWS;
struct Fixture {
  ExperimentalMoePendingSlot pending[S] = {};
  ExperimentalBatchOperator operators[EXPERIMENTAL_BATCH_OPERATORS] = {};
  ExperimentalMoeFifo fifo = {};
};

uint32_t member_id(uint32_t slot, uint32_t token, uint32_t branch) {
  return (slot * P + token) * M + branch;
}
std::vector<uint32_t> members(ExperimentalMoeSelection const &selected) {
  std::vector<uint32_t> result;
  for (uint32_t i = 0; i < selected.count; ++i)
    result.push_back(member_id(selected.slots[i], selected.tokens[i], selected.branches[i]));
  return result;
}
} // namespace

int main() {
  auto owned = std::make_unique<Fixture>();
  auto &f = *owned;
  std::map<uint32_t, std::deque<uint32_t>> oracle;
  uint32_t selections = 0, dispatched = 0, splits = 0;
  auto configure = [&](uint32_t id, uint32_t kind, uint32_t branches,
                       uint32_t threshold, uint64_t timeout) {
    auto &op = f.operators[id];
    op.kind = kind;
    op.present = op.enabled = 1;
    op.num_branches = branches;
    op.num_experts = experimental_moe_is_expert_projection(kind) ? E : 1u;
    op.threshold = threshold;
    op.timeout_ns = timeout;
  };
  configure(300, EXPERIMENTAL_BATCH_NORM, 1, 8, 1000);
  configure(301, EXPERIMENTAL_BATCH_ATTENTION, NAS_ATTENTION_KV_HEADS, 16, 1000);
  configure(302, EXPERIMENTAL_BATCH_SILU, 1, 4, 1000);
  configure(303, EXPERIMENTAL_BATCH_TOPK, 1, 8, 1000);
  configure(304, EXPERIMENTAL_BATCH_W13, 1, 4, 1000);
  configure(2, EXPERIMENTAL_BATCH_QKV, 1, 8, 1000);

  auto check = [&]() {
    assert(f.fifo.active_count == oracle.size());
    std::vector<bool> seen(N, false);
    for (auto const &[key, queue] : oracle) {
      uint32_t position = f.fifo.active_position[key];
      assert(position > 0 && position <= f.fifo.active_count);
      auto const &bin = f.fifo.active[position - 1];
      assert(bin.key == key && bin.count == queue.size());
      assert(bin.threshold == f.operators[key / E].threshold);
      assert(bin.timeout_ns == f.operators[key / E].timeout_ns);
      assert(bin.oldest == f.pending[queue.front() / (P * M)].ready_ns);
      uint32_t next = f.fifo.head[key];
      for (auto member : queue) {
        assert(next == member && member < N && !seen[member]);
        seen[member] = true;
        auto row = experimental_moe_row(f.pending, member);
        assert(row.pending && row.op_id * E + row.expert == key);
        assert(row.epoch == f.pending[member / (P * M)].epoch);
        next = f.fifo.next[member];
      }
      assert(next == UINT32_MAX && f.fifo.tail[key] == queue.back());
    }
    for (uint32_t i = 0; i < f.fifo.active_count; ++i) {
      uint32_t key = f.fifo.active[i].key;
      assert(oracle.count(key) && f.fifo.active_position[key] == i + 1u);
    }
    for (uint32_t member = 0; member < N; ++member)
      assert(bool(experimental_moe_row(f.pending, member).pending) == seen[member]);
  };
  auto append = [&](uint32_t slot, uint32_t op_id, uint32_t active_rows,
                    uint32_t expert, uint64_t ready_ns, uint32_t epoch) {
    auto &header = f.pending[slot];
    assert(header.pending_mask == 0u);
    auto const &op = f.operators[op_id];
    header.op_id = op_id;
    header.data_id = op_id * S + slot;
    header.epoch = epoch;
    header.ready_ns = ready_ns;
    uint32_t member_rows = experimental_moe_member_rows(op.kind, active_rows);
    for (uint32_t token = 0; token < member_rows; ++token) {
      for (uint32_t branch = 0; branch < op.num_branches; ++branch) {
        uint32_t member = member_id(slot, token, branch);
        header.experts[token][branch] = expert;
        header.pending_mask |= 1u << (token * M + branch);
        uint32_t key = op_id * E + expert;
        assert(experimental_moe_fifo_append(f.fifo, key, member, ready_ns,
                                           op.threshold, op.timeout_ns));
        oracle[key].push_back(member);
      }
    }
    check();
  };
  auto select = [&](uint64_t now) {
    ++selections;
    auto selected = experimental_moe_select_fifo(f.pending, f.operators, f.fifo, now);
    uint64_t best_time = UINT64_MAX;
    uint32_t best_key = UINT32_MAX;
    for (auto const &[key, queue] : oracle) {
      auto const &op = f.operators[key / E];
      uint64_t age = f.pending[queue.front() / (P * M)].ready_ns;
      if (queue.size() < op.threshold && now - age < op.timeout_ns) continue;
      if (std::make_pair(age, key) < std::make_pair(best_time, best_key)) {
        best_time = age;
        best_key = key;
      }
    }
    if (best_key == UINT32_MAX) {
      assert(selected.op_id == -1 && selected.count == 0);
    } else {
      auto const &queue = oracle.at(best_key);
      assert(uint32_t(selected.op_id) * E + selected.expert == best_key);
      assert(selected.group_count == queue.size());
      assert(selected.reason_DIAGNOSTIC_ONLY ==
             (queue.size() >= f.operators[best_key / E].threshold ? 1u : 2u));
      std::vector<uint32_t> expected(queue.begin(), queue.begin() + std::min<size_t>(16, queue.size()));
      assert(members(selected) == expected);
    }
    check(); // A peek must not clear pending bits or modify links/counts.
    return selected;
  };
  auto commit = [&](ExperimentalMoeSelection const &selected) {
    uint32_t key = uint32_t(selected.op_id) * E + selected.expert;
    auto captured = members(selected);
    assert(experimental_moe_fifo_commit(f.fifo, f.pending, selected));
    auto &queue = oracle.at(key);
    for (uint32_t member : captured) {
      assert(queue.front() == member);
      queue.pop_front();
      uint32_t slot = member / (P * M), bit = member % (P * M);
      assert(f.pending[slot].pending_mask & (1u << bit));
      f.pending[slot].pending_mask &= ~(1u << bit);
    }
    if (queue.empty()) oracle.erase(key);
    dispatched += selected.count;
    splits += selected.group_count > 16;
    check();
  };
  auto reset = [&]() {
    // Same invalidation as prepare_kernel; stale links/head/tail remain allocated.
    std::fill(std::begin(f.fifo.active_position), std::end(f.fifo.active_position), 0u);
    f.fifo.active_count = 0;
    for (auto &header : f.pending) header.pending_mask = 0;
    oracle.clear();
    check();
  };

  assert(select(0).op_id == -1);
  // Prefill and decode both contribute exactly one member per KV head. With
  // three heads, a full descriptor also takes head 0 of the sixth slot. Its
  // heads 1 and 2 are left in the FIFO for the timeout dispatch.
  constexpr uint32_t heads = NAS_ATTENTION_KV_HEADS;
  constexpr uint32_t capacity = EXPERIMENTAL_MOE_BATCH_CAPACITY;
  constexpr uint32_t last_slot = capacity / heads;
  constexpr uint32_t heads_in_first = capacity % heads;
  for (uint32_t slot = 0; slot <= last_slot; ++slot)
    append(slot, 301, slot % 2 == 0 ? 1 : P, 0, 100 + slot, 7 + slot);
  auto first = select(100 + last_slot);
  assert(first.op_id == 301 && first.count == capacity);
  assert(first.group_count == (last_slot + 1) * heads);
  for (uint32_t i = 0; i < first.count; ++i) {
    assert(first.slots[i] == i / heads);
    assert(first.tokens[i] == 0 && first.branches[i] == i % heads);
  }
  commit(first);
  uint32_t pending_heads = (1u << heads) - (1u << heads_in_first);
  assert(f.pending[last_slot].pending_mask == pending_heads);
  assert(select(1099 + last_slot).op_id == -1);
  auto tail = select(1100 + last_slot);
  assert(tail.op_id == 301 && tail.count == heads - heads_in_first && tail.reason_DIAGNOSTIC_ONLY == 2);
  for (uint32_t i = 0; i < tail.count; ++i) {
    assert(tail.slots[i] == last_slot && tail.tokens[i] == 0);
    assert(tail.branches[i] == heads_in_first + i);
  }
  commit(tail);
  assert(f.pending[last_slot].pending_mask == 0);

  reset();
  // Operation IDs exceed 255 and do not encode kind. SiLU and top-k own one
  // token member even though their arithmetic produces/consumes R vectors.
  append(4, 300, 4, 0, 2000, 2);
  append(5, 303, 1, 0, 2000, 9);
  append(6, 302, 4, 0, 2000, 4);
  append(7, 304, 4, 127, 2000, 3);
  append(8, 2, 4, 0, 2000, 8);
  auto silu = select(2000);
  assert(silu.op_id == 302 && silu.count == 4);
  for (uint32_t i = 0; i < silu.count; ++i) assert(silu.branches[i] == 0);
  commit(silu);
  auto expert = select(2000);
  assert(expert.op_id == 304 && expert.expert == 127);
  commit(expert);
  assert(select(2999).op_id == -1);
  // Equal-age deadline bins choose the full operation/expert key, not kind or
  // active-array order after swaps. Old QKV ID 2 wins, then 300, then 303.
  for (uint32_t expected : {2u, 300u, 303u}) {
    auto selected = select(3000);
    assert(uint32_t(selected.op_id) == expected);
    commit(selected);
  }
  assert(f.fifo.active_count == 0);

  // Reset a nonempty table, then reuse the same flat positions under another
  // operation and epoch. Old FIFO links must be unreachable after reset.
  reset();
  append(1, 301, 4, 0, 4000, 20);
  reset();
  append(1, 300, 1, 0, 5000, 21);
  auto reused = select(6000);
  assert(reused.op_id == 300 && reused.count == 1);
  assert(reused.slots[0] == 1 && reused.tokens[0] == 0 && reused.branches[0] == 0);
  commit(reused);
  assert(!experimental_moe_fifo_append(f.fifo, EXPERIMENTAL_MOE_SELECTION_BINS, 0, 1));
  assert(!experimental_moe_fifo_append(f.fifo, 0, N, 1));
  check();
  std::cout << "PASS all-ops FIFO: top_k=1, kv_heads=" << heads << ", P=4, member_stride=" << M
            << ", high op IDs, partial attention bin, mixed row families, reset; "
            << selections << " selections, " << dispatched << " dispatched members, "
            << splits << " oversized bin(s)\n";
}
