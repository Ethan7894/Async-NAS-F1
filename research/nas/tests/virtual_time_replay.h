// CPU testbench for one controller, two FIFO workers, and one-token rows.
// Inputs enter W13 directly or run a short upstream task which makes W13 ready.
// All times are integer nanoseconds. Only the testbench advances the wall clock.
#pragma once

#include "experimental_moe_fifo.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <deque>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

namespace virtual_time_replay {
using namespace mirage::runtime;
using Time = uint64_t;
constexpr Time never = std::numeric_limits<Time>::max();
constexpr Time us(Time value) { return value * 1000; }

class VirtualClock {
  Time pause_start = never;
  Time total_paused = 0;
  Time wall_time = 0;

public:
  Time wall() const { return wall_time; }
  Time virtual_now() const {
    return (pause_start == never ? wall_time : pause_start) - total_paused;
  }
  void advance_wall_to(Time next) {
    if (next < wall_time || next == never) throw std::logic_error("invalid wall time");
    wall_time = next;
  }
  void pause() {
    if (pause_start != never) throw std::logic_error("decision already open");
    pause_start = wall_time;
  }
  void resume() {
    if (pause_start == never) throw std::logic_error("no open decision");
    total_paused += wall_time - pause_start;
    pause_start = never;
  }
  // Earliest wall time at which this virtual event can fire in the current phase.
  Time wall_when(Time target) const {
    if (target == never) return never;
    if (target <= virtual_now()) return wall_time;
    if (pause_start != never) return never;
    return wall_time + (target - virtual_now());
  }
};

enum Operation : uint32_t { W13, Upstream };
struct Arrival {
  Time time;
  uint32_t slot, expert;
  Operation first_op = W13;
};
struct Settings {
  Time decision_cost = 0;
  Time upstream_duration = us(10);
  Time upstream_ring_delay = 0; // Wall time between becoming due and becoming readable.
  Time w13_timeout = us(20);
  Time first_idle_poll = 0; // Optional late observation after the bootstrap decision.
  uint32_t descriptors = EXPERIMENTAL_MOE_POOL;
  Time duration(Operation op) const { return op == W13 ? us(12) : upstream_duration; }
};
struct Batch {
  Operation op;
  uint32_t expert;
  size_t worker;
  std::vector<uint32_t> slots;
  Time issue = never, start = never, finish_v = never;
  Time start_wall = never, ring_visible_wall = never;
  bool retired = false;

  // The front item starts on its first poll. Return the next wall time at
  // which its worker can progress. Returning the current time publishes it.
  Time poll_worker(VirtualClock const &clock, Settings const &settings) {
    if (start_wall == never) {
      start_wall = clock.wall();
      start = clock.virtual_now();
    }
    if (finish_v == never) {
      Time end_wall = start_wall + settings.duration(op);
      if (clock.wall() < end_wall) return end_wall;
      if (clock.wall() != end_wall) throw std::logic_error("skipped worker finish");
      finish_v = start + (clock.wall() - start_wall);
    }
    if (clock.virtual_now() < finish_v) return clock.wall_when(finish_v);
    if (ring_visible_wall == never) {
      Time lag = op == Upstream ? settings.upstream_ring_delay : 0;
      ring_visible_wall = clock.wall() + lag;
    }
    return ring_visible_wall;
  }
};
enum Phase { Retire, Select, Publish };

class Replay {
  Settings settings;
  ExperimentalMoePendingSlot pending[EXPERIMENTAL_MOE_STATE_SLOTS]{};
  ExperimentalBatchOperator ops[EXPERIMENTAL_BATCH_OPERATORS]{};
  ExperimentalMoeFifo fifo{};
  std::array<uint32_t, EXPERIMENTAL_MOE_STATE_SLOTS> routes{};
  std::array<std::deque<size_t>, 2> workers; // Each entry is a batch sequence number.
  std::vector<size_t> ring;                 // Only fully published completions.
  uint32_t in_flight = 0;

  void ready(Operation op, uint32_t slot) {
    auto &row = pending[slot];
    if (row.pending_mask) throw std::logic_error("slot already pending");
    uint32_t expert = op == W13 ? routes[slot] : 0;
    row.op_id = op;
    row.ready_ns = clock.virtual_now();
    row.experts[0][0] = expert;
    row.pending_mask = 1;
    uint32_t key = op * EXPERIMENTAL_MOE_EXPERTS + expert;
    uint32_t member = slot * EXPERIMENTAL_MOE_CHUNK_ROWS * EXPERIMENTAL_MOE_MEMBER_BRANCHES;
    if (!experimental_moe_fifo_append(fifo, key, member, row.ready_ns,
                                      ops[op].threshold, ops[op].timeout_ns))
      throw std::logic_error("FIFO append failed");
  }

  // Run worker events at this instant and return the next physical event.
  // Workers may finish computation and publish even while the controller is paused.
  Time poll_workers() {
    Time next = never;
    for (auto &queue : workers) {
      while (!queue.empty()) {
        Time when = batches[queue.front()].poll_worker(clock, settings);
        if (when > clock.wall()) {
          next = std::min(next, when);
          break;
        }
        ring.push_back(queue.front());
        queue.pop_front();
      }
    }
    return next;
  }

  void handle_completions() {
    std::vector<size_t> due;
    for (size_t id = 0; id < batches.size(); ++id) {
      auto const &batch = batches[id];
      if (!batch.retired && batch.finish_v <= clock.virtual_now()) due.push_back(id);
    }
    // The controller knows a timestamp can be due before its ring write is visible.
    // Worker events continue in wall time while this decision stays at the cutoff.
    Time snapshot_wall = clock.wall();
    while (ring.size() < due.size()) {
      Time next = poll_workers();
      if (ring.size() < due.size()) clock.advance_wall_to(next);
    }
    publication_wait += clock.wall() - snapshot_wall;
    if (!std::is_permutation(ring.begin(), ring.end(), due.begin(), due.end()))
      throw std::logic_error("published sequences differ from those due at this cutoff");
    std::sort(ring.begin(), ring.end(), [&](size_t a, size_t b) {
      return std::tie(batches[a].finish_v, a) < std::tie(batches[b].finish_v, b);
    });
    for (size_t id : ring) {
      auto &batch = batches[id];
      batch.retired = true;
      --in_flight;
      events.emplace_back(Retire, id);
      if (batch.op == Upstream)
        for (uint32_t slot : batch.slots) ready(W13, slot);
    }
    ring.clear();
  }

  void decide(std::vector<Arrival> const &arrivals, size_t &cursor) {
    clock.pause();
    ++decisions;
    // Phase 1. A completion wins a tie with an arrival or deadline.
    handle_completions();
    while (cursor < arrivals.size() && arrivals[cursor].time <= clock.virtual_now()) {
      auto const &input = arrivals[cursor++];
      routes.at(input.slot) = input.expert;
      ready(input.first_op, input.slot);
    }

    // Phase 2. The new suffix of batches is the private list of reservations.
    size_t first = batches.size();
    while (in_flight < settings.descriptors) {
      auto selected = experimental_moe_select_fifo(pending, ops, fifo, clock.virtual_now());
      if (selected.op_id < 0) break;
      size_t id = batches.size();
      batches.push_back({static_cast<Operation>(selected.op_id), selected.expert,
                         id % workers.size(), {}});
      ++in_flight;
      auto &batch = batches.back();
      batch.slots.assign(selected.slots, selected.slots + selected.count);
      if (!experimental_moe_fifo_commit(fifo, pending, selected))
        throw std::logic_error("FIFO commit failed");
      for (uint32_t slot : batch.slots) pending[slot].pending_mask = 0;
      events.emplace_back(Select, id);
    }

    Time end_wall = clock.wall() + settings.decision_cost;
    while (clock.wall() < end_wall)
      clock.advance_wall_to(std::min(end_wall, poll_workers()));
    poll_workers();

    // Phase 3. Workers see each reservation in order, all at the same virtual time.
    for (size_t id = first; id < batches.size(); ++id) {
      auto &batch = batches[id];
      batch.issue = clock.virtual_now();
      workers[batch.worker].push_back(id);
      events.emplace_back(Publish, id);
    }
    clock.resume();
  }

public:
  VirtualClock clock;
  std::vector<Batch> batches;
  std::vector<std::pair<Phase, size_t>> events;
  Time publication_wait = 0;
  size_t decisions = 0;

  explicit Replay(Settings config) : settings(config) {
    for (Operation op : {W13, Upstream}) {
      ops[op].present = ops[op].enabled = 1;
      ops[op].threshold = op == W13 ? 2 : 1;
      ops[op].timeout_ns = settings.w13_timeout;
    }
  }

  void run(std::vector<Arrival> const &arrivals) {
    size_t cursor = 0;
    decide(arrivals, cursor); // Bootstrap at virtual time zero.
    for (;;) {
      Time worker_event = poll_workers();
      if (clock.virtual_now() < settings.first_idle_poll) {
        // Workers continue executing and publishing while the controller has
        // yet to observe the deadline or completion tail.
        clock.advance_wall_to(std::min(worker_event, clock.wall_when(settings.first_idle_poll)));
        continue;
      }
      Time wake = cursor < arrivals.size() ? arrivals[cursor].time : never;
      if (in_flight < settings.descriptors) {
        for (uint32_t i = 0; i < fifo.active_count; ++i) {
          auto const &bin = fifo.active[i];
          wake = std::min(wake, bin.oldest + bin.timeout_ns);
        }
      }
      if (!ring.empty() || wake <= clock.virtual_now()) {
        decide(arrivals, cursor);
      } else if (cursor == arrivals.size() && !in_flight && !fifo.active_count) {
        return;
      } else {
        clock.advance_wall_to(std::min(worker_event, clock.wall_when(wake)));
      }
    }
  }
};
} // namespace virtual_time_replay
