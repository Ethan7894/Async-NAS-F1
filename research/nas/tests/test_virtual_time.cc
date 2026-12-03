// Fixed inputs and service times give an independent expected GPU dispatch trace.
#include "virtual_time_replay.h"
#include <iostream>
#include <string>

using namespace virtual_time_replay;

namespace {
struct Expected {
  Operation op;
  uint32_t expert;
  std::vector<uint32_t> slots;
  Time issue;
};

void check_case(std::string const &name, Settings settings,
                std::vector<Arrival> const &inputs, std::vector<Expected> const &expected,
                Time expected_ring_wait = 0,
                std::vector<std::pair<Phase, size_t>> const &expected_events = {}) {
  for (Time cost : {us(0), us(20), us(200)}) {
    settings.decision_cost = cost;
    Replay sim(settings);
    sim.run(inputs);
    auto check = [&](bool ok, std::string const &detail) {
      if (!ok) throw std::runtime_error(name + ", decision cost " +
          std::to_string(cost / us(1)) + " us: " + detail);
    };
    check(sim.batches.size() == expected.size(), "batch count");
    std::array<Time, 2> available{};
    for (size_t id = 0; id < expected.size(); ++id) {
      auto const &want = expected[id];
      auto const &got = sim.batches[id];
      size_t worker = id % available.size();
      Time start = std::max(want.issue, available[worker]);
      Time finish = start + settings.duration(want.op);
      available[worker] = finish;
      check(std::tie(got.op, got.expert, got.slots, got.worker, got.issue, got.start, got.finish_v)
                == std::tie(want.op, want.expert, want.slots, worker, want.issue, start, finish),
            "dispatch sequence " + std::to_string(id));
      if (!cost) {
        std::cout << name << ' ' << id << ' ' << (got.op == W13 ? "W13" : "upstream")
                  << ' ' << got.expert << " {";
        for (size_t j = 0; j < got.slots.size(); ++j)
          std::cout << (j ? "," : "") << got.slots[j];
        std::cout << "} " << worker << ' ' << got.issue << ' ' << got.start
                  << ' ' << got.finish_v << '\n';
      }
    }
    check(sim.publication_wait == expected_ring_wait, "wall time waiting for ring writes");
    check(sim.clock.wall() - sim.clock.virtual_now() == sim.decisions * cost + expected_ring_wait,
          "elapsed scheduler wall time");
    if (!expected_events.empty()) check(sim.events == expected_events, "decision phase order");
  }
}

void check_repayment() {
  VirtualClock clock;
  Settings settings;
  Batch batch{Upstream, 0, 0, {1}};
  if (batch.poll_worker(clock, settings) != us(10)) throw std::runtime_error("wrong service time");
  clock.advance_wall_to(us(2));
  clock.pause();
  clock.advance_wall_to(us(6));
  clock.resume();
  clock.advance_wall_to(us(10));
  if (batch.poll_worker(clock, settings) != us(14) ||
      batch.finish_v != us(10) || clock.virtual_now() != us(6))
    throw std::runtime_error("worker owes four unpaused microseconds");

  clock.advance_wall_to(us(12));
  clock.pause();
  clock.advance_wall_to(us(15));
  if (clock.virtual_now() != us(8) || batch.poll_worker(clock, settings) != never)
    throw std::runtime_error("repayment advanced during a second decision");
  clock.resume();
  if (batch.poll_worker(clock, settings) != us(17))
    throw std::runtime_error("worker should publish at wall 17 us");
  clock.advance_wall_to(us(17));
  if (batch.poll_worker(clock, settings) != clock.wall() || clock.virtual_now() != batch.finish_v)
    throw std::runtime_error("worker did not release completion at its virtual target");
}
} // namespace

int main() {
  std::cout << "case sequence op expert slots worker issue_ns start_ns finish_ns\n";
  // A is slot 0. Its lone W13 row times out at 100 us. B is slot 1 and
  // becomes ready only after its upstream completion has been handled.
  std::vector<Arrival> collision = {{us(80), 0, 7}, {us(90), 1, 7, Upstream}};
  std::vector<Expected> together = {{Upstream, 0, {1}, us(90)}, {W13, 7, {0, 1}, us(100)}};
  check_case("already_visible", {}, collision, together);
  Settings delayed;
  delayed.upstream_ring_delay = us(200);
  check_case("write_in_progress", delayed, collision, together, us(200));
  Settings later;
  later.upstream_duration = us(11);
  check_case("due_at_101", later, collision, {
      {Upstream, 0, {1}, us(90)}, {W13, 7, {0}, us(100)}, {W13, 7, {1}, us(121)}});

  // B joins A at 21 us. C's upstream work can physically finish during that
  // decision, but its virtual finish is 24 us, so C reaches its own deadline.
  check_case("arrivals_21_24", {},
      {{us(8), 0, 7}, {us(11), 1, 7, Upstream}, {us(14), 2, 7, Upstream}},
      {{Upstream, 0, {1}, us(11)}, {Upstream, 0, {2}, us(14)},
       {W13, 7, {0, 1}, us(21)}, {W13, 7, {2}, us(44)}});

  // Three winners at 20 us. Sequences 1 and 2 finish together and post in
  // reverse sequence order (worker 0 polls first). Sequence 3 queues behind 1.
  check_case("three_winners", {},
      {{0, 0, 4}, {0, 1, 4}, {us(20), 2, 9}, {us(20), 5, 7},
       {us(20), 4, 7}, {us(20), 3, 9}, {us(20), 6, 11}, {us(20), 7, 11}},
      {{W13, 4, {0, 1}, 0}, {W13, 7, {5, 4}, us(20)}, {W13, 9, {2, 3}, us(20)},
       {W13, 11, {6, 7}, us(20)}}, 0,
      {{Select, 0}, {Publish, 0}, {Retire, 0}, {Select, 1}, {Select, 2}, {Select, 3},
       {Publish, 1}, {Publish, 2}, {Publish, 3}, {Retire, 1}, {Retire, 2}, {Retire, 3}});

  Settings one_descriptor;
  one_descriptor.descriptors = 1;
  check_case("expired_waits_for_release", one_descriptor, {{us(80), 0, 7}, {us(80), 1, 9}},
      {{W13, 7, {0}, us(100)}, {W13, 9, {1}, us(112)}});
  Settings late_poll;
  late_poll.w13_timeout = us(100);
  late_poll.upstream_duration = us(101);
  late_poll.first_idle_poll = us(101) + 300;
  check_case("late_offline_poll", late_poll, {{0, 0, 7}, {0, 1, 7, Upstream}},
      {{Upstream, 0, {1}, 0}, {W13, 7, {0, 1}, us(101) + 300}});

  late_poll.upstream_duration = us(10);
  late_poll.first_idle_poll = us(13);
  check_case("different_finishes", late_poll,
      {{0, 0, 7}, {0, 1, 7}, {0, 2, 9, Upstream}},
      {{W13, 7, {0, 1}, 0}, {Upstream, 0, {2}, 0}, {W13, 9, {2}, us(113)}}, 0,
      {{Select, 0}, {Select, 1}, {Publish, 0}, {Publish, 1},
       {Retire, 1}, {Retire, 0}, {Select, 2}, {Publish, 2}, {Retire, 2}});
  check_repayment();
  std::cout << "PASS: all virtual traces matched at 0, 20, and 200 us per decision.\n"
            << "PASS: interrupted repayment published at wall 17 us / virtual 10 us.\n";
}
