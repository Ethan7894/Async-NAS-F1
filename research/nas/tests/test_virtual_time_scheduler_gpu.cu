// Run the resident controller, bootstrap, slot restarts, descriptor pool and
// queues. Two worker CTAs supply fixed service times and deterministic output.
// Each launch is compared to the independent two-worker CPU event simulator.
#define MIRAGE_BACKEND_USE_CUDA
#define MIRAGE_GRACE_HOPPER
#define MIRAGE_USE_CUTLASS_KERNEL 1
#define MPK_TARGET_CC 90
#define MPK_ENABLE_TMA
#define MODE_OFFLINE
#define MPK_MAX_NUM_BATCHED_REQUESTS 16
#define MPK_MAX_NUM_BATCHED_TOKENS 16
#define MPK_MAX_TOKENS_PER_REQUEST 16
#define MPK_MAX_NUM_PAGES 16
#define MPK_MAX_SEQ_LENGTH 64
#define MPK_PAGE_SIZE 64
#define MAX_WORKER_PER_SCHEDULER 2
#define MIRAGE_EXPERIMENTAL_MOE_BATCHING
#define NAS_SELECTOR_FIFO 1
#define NAS_FIFO_CACHE_OLDEST 1
#define NAS_FIFO_SKIP_STATIC_CHECKS 1
#define NAS_FIFO_HOT_RECORDS 1
#define NAS_BATCH_ALL_OPS 1
#define NAS_BATCH_OPERATOR_CAPACITY 8
#define NAS_MOE_POOL 3
#define NAS_SCHED_VIRTUAL_TIME 1
#define MIRAGE_END_TRACE
#define END_TRACE_CAPACITY 512
#define END_TRACE_DELAY_NS 0
#define END_TRACE_DELAY_TASKS 0

#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <vector>

using Word = unsigned long long;
__device__ Word scripted_wall_TEST_ONLY();
__device__ void advance_idle_TEST_ONLY(Word deadline);
__device__ void wait_for_writer_TEST_ONLY();
__device__ Word *trace_buffer_TEST_ONLY;
__device__ Word decision_delay_TEST_ONLY;
#define END_TRACE_BUFFER_ADDRESS trace_buffer_TEST_ONLY
#define NAS_SCHED_DECISION_DELAY_NS_TEST_ONLY decision_delay_TEST_ONLY
#define NAS_VIRTUAL_TIME_WALL_NOW_TEST_ONLY() scripted_wall_TEST_ONLY()
#define NAS_SCHED_IDLE_PROBE_TEST_ONLY() advance_idle_TEST_ONLY(next_bin_deadline)
#define NAS_VIRTUAL_TIME_WAIT_FOR_PUBLICATION_TEST_ONLY() wait_for_writer_TEST_ONLY()
#include "resident_persistent_kernel.cuh"
#include "virtual_time_replay.h"

// Generated model code normally provides these definitions. The fixture
// drives only binned tasks and supplies its fixed-service worker below.
__device__ __forceinline__ void _execute_task(TaskDesc const *, ResidentRuntimeConfig const &) { __trap(); }
__device__ __forceinline__ void _execute_task(ResidentTaskDesc const *, DataDesc const *,
                                              ResidentRuntimeConfig const &) { __trap(); }
static void _init_persistent_kernel(std::vector<FullTaskDesc> &, std::vector<EventDesc> &,
    std::vector<TaskId> &, std::vector<ResidentTaskDesc> &, std::vector<FullDataDesc> &,
    std::vector<DataEdgeDesc> &, std::vector<DataId> &, std::vector<DataId> &,
    RequestSlotCompletionMetadata &, int, int, std::map<std::string, void *> const &) {
  std::abort();
}

using namespace mirage::runtime;
namespace vt = mirage::runtime::nas_virtual_time;
namespace cpu = virtual_time_replay;
constexpr unsigned workers = 2, lanes = 32, max_slots = 8, max_data = 16, capacity = 32;
__host__ __device__ constexpr Word us(Word microseconds) { return microseconds * 1000; }
enum Case { Visible, BeforeReserve, BeforeReady, Future, Unknown, Late, Reverse, Unequal, Pool, Lone };
constexpr char const *names[] = {"visible", "before_reserve", "before_ready", "future", "unknown",
                                 "late_101.3", "reverse_tie", "finish_before_sequence", "pool", "lone"};

struct Work {
  unsigned started, published, index;
  Word target;
};
struct Driver {
  Case scenario;
  Word raw, freeze_base, real_base, first_poll, upstream_service;
  unsigned held, release_writer, release_unknown, observed_unknown, observed_full_pool;
  Word wait_reserved, wait_ready, wait_cutoff, wait_target;
  Work work[capacity];  // History indexed by dispatch sequence, across pool reuse.
  unsigned stopped;
};
struct Fixture {
  Driver driver;
  Word trace[(END_TRACE_CAPACITY + 1) * 12];
  ExperimentalMoeState state;
  ResidentRuntimeConfig cfg;
  Word worker_items[workers][capacity], controls[capacity], completions[capacity];
  Word *worker_queues[workers], *control_queues[1], *completion_queues[1];
  Word worker_ready[2 * workers], worker_free[2 * workers], control_ready[2], control_free[2];
  Word completion_ready, completion_free;
  uint32_t epochs[max_slots], states[max_slots], limits[max_slots], terminals[max_slots];
  uint32_t slot_offsets[max_slots + 1], data_in_slot[max_data], slot[max_data];
  uint32_t pred[max_data], initial_pred[max_data], edges[max_data], offsets[max_data + 1];
  uint32_t done, terminal_done, completed_slots, active_slots, iteration;
  int next_request, op[max_data], routing[max_slots][EXPERIMENTAL_MOE_EXPERTS];
  TaskId task_for_data[max_data];
  DataId data_for_task[max_data + 1];
  EventDesc events[2];
  unsigned payload[max_slots][lanes];
};
__device__ Fixture *fixture;

__device__ void signal(unsigned &flag) { vt::atomic(flag).store(1, cuda::memory_order_release); }
__device__ void wait(unsigned &flag) {
  Word start = end_trace_clock();
  while (!vt::atomic(flag).load(cuda::memory_order_acquire)) {
    assert(end_trace_clock() - start < 2'000'000'000ULL);
    __nanosleep(64);
  }
}

// Model idle running time in exact event-sized steps. Inside a real scheduler
// pause the raw clock advances by actual GPU wall time, including the requested
// decision delay and ring waits. Only the controller changes the raw clock.
__device__ Word scripted_wall_TEST_ONLY() {
  auto &f = *fixture;
  auto &d = f.driver;
  Word raw = vt::atomic(d.raw).load(cuda::memory_order_acquire);
  if (!blockIdx.y) return raw;
  if (!f.state.virtual_clock.paused) {
    d.freeze_base = raw;
    d.real_base = end_trace_clock();
    return raw;
  }
  Word now = d.freeze_base + (end_trace_clock() - d.real_base);
  vt::atomic(d.raw).store(now, cuda::memory_order_release);
  return now;
}

__device__ void wait_for_writer_TEST_ONLY() {
  auto &f = *fixture;
  auto &d = f.driver;
  assert(d.scenario == BeforeReserve || d.scenario == BeforeReady);
  if (d.release_writer) return;
  wait(d.held);
  d.wait_cutoff = f.state.virtual_clock.read().virt;
  d.wait_target = f.state.finish_stamps[d.work[1].index].read();
  d.wait_reserved = experimental_moe_acquire(&f.completion_free);
  d.wait_ready = experimental_moe_acquire(&f.completion_ready);
  signal(d.release_writer);
}

// Give each worker every action possible at this instant before time advances.
// A queue's second item cannot start until the first has published. Held ring
// writers remain blocked until the real phase-1 collector sees the empty tail.
__device__ Word settle_workers(Fixture &f, Word now) {
  auto &d = f.driver;
  Word next = vt::unknown;
  for (unsigned w = 0; w < workers; ++w) {
    Word tail = experimental_moe_acquire(&f.worker_ready[w]);
    for (unsigned pos = 0; pos < tail; ++pos) {
      unsigned seq = f.worker_items[w][pos] >> 32;
      assert(seq > 0 && seq < capacity);
      auto &entry = d.work[seq];
      wait(entry.started);
      if (entry.target > now) {
        if (entry.target < next) next = entry.target;
        break;
      }
      if (seq == 1 && (d.scenario == BeforeReserve || d.scenario == BeforeReady) &&
          !d.release_writer) {
        wait(d.held);
        break;
      }
      wait(entry.published);
    }
  }
  return next;
}

__device__ void advance_idle_TEST_ONLY(Word deadline) {
  auto &f = *fixture;
  auto &d = f.driver;
  auto from = f.state.virtual_clock.read();
  if (d.scenario == Unknown && from.virt == us(100) && !d.release_unknown) {
    // Sequence 2 has been executing since bootstrap. Phase 1 at 100 did
    // not wait for an unknown stamp and phase 2 issued slot A alone.
    assert(f.state.next_sequence == 3 && f.state.finish_stamps[d.work[2].index].read() == vt::unknown);
    d.observed_unknown = 1;
    signal(d.release_unknown);
  }
  Word next_worker = settle_workers(f, from.virt);
  Word next = deadline < next_worker ? deadline : next_worker;
  if (next < d.first_poll) next = d.first_poll;
  if (d.scenario == Pool && from.virt == us(100)) next = us(106);
  if (d.scenario == Pool && from.virt == us(106)) {
    assert(deadline == vt::unknown && f.state.in_flight == NAS_MOE_POOL && f.state.fifo.active_count == 1);
    d.observed_full_pool = 1;
  }
  assert(next != vt::unknown && next > from.virt);
  vt::atomic(d.raw).store(from.wall + next - from.virt, cuda::memory_order_release);
  settle_workers(f, next);
}

__device__ void scripted_worker(Fixture &f, unsigned worker) {
  auto &d = f.driver;
  __shared__ TaskId item;
  __shared__ vt::Sample start;
  for (unsigned pos = 0;; ++pos) {
    if (!threadIdx.x) {
      while (experimental_moe_acquire(&f.worker_ready[worker]) <= pos) __nanosleep(64);
      item = ld_relaxed_gpu_u64(&f.worker_items[worker][pos]);
      if (item) start = f.state.virtual_clock.read();
    }
    __syncthreads();
    if (!item) return;
    auto &batch = experimental_moe_batch(f.cfg, item);
    unsigned seq = batch.sequence;
    for (unsigned m = 0; m < batch.count; ++m) {
      auto &value = f.payload[batch.members[m].slot][threadIdx.x];
      if (batch.op_id == cpu::Upstream) value += 10000;
      else value = 2 * value + batch.expert;
    }
    __syncthreads();  // The publication makes every member's result visible.
    if (!threadIdx.x) {
      auto &entry = d.work[seq];
      entry.index = experimental_moe_batch_index(item);
      auto &stamp = f.state.finish_stamps[entry.index];
      assert(stamp.read() == vt::unknown && stamp.worker_DIAGNOSTIC_ONLY == worker);
      Word service = batch.op_id == cpu::Upstream ? d.upstream_service : us(12);
      Word target = entry.target = start.virt + service;
      bool unknown_at_cutoff = d.scenario == Unknown && batch.op_id == cpu::Upstream;
      if (unknown_at_cutoff) { signal(entry.started); wait(d.release_unknown); }
      // The fixed-service source is the only substitute for measured compute.
      stamp.lock.take();
      stamp.start_DIAGNOSTIC_ONLY = start.virt;
      stamp.service_DIAGNOSTIC_ONLY = service;
      stamp.target = target;
      stamp.lock.release();
      if (!unknown_at_cutoff) signal(entry.started);
      while (!f.state.virtual_clock.target_reached(target)) __nanosleep(64);
      if (d.scenario == Reverse && seq == 1) wait(d.work[2].published);
      if (d.scenario == Unequal && seq == 2) wait(d.work[1].published);
      if (d.scenario == BeforeReserve && seq == 1) { signal(d.held); wait(d.release_writer); }
      auto ring = resident_completion_ring(f.cfg, 0);
      Word ticket = ring.reserve_and_write(item);
      if (d.scenario == BeforeReady && seq == 1) { signal(d.held); wait(d.release_writer); }
      experimental_moe_publish_stamped_completion_DIAGNOSTIC_ONLY(
          ring, ticket, f.state.virtual_clock, stamp);
      signal(entry.published);  // Separate test-owned history, safe after descriptor release.
    }
    __syncthreads();
  }
}

__global__ void run(Fixture *f) {
  if (!blockIdx.y) {
    scripted_worker(*f, blockIdx.x);
    if (!threadIdx.x) atomicOr(&f->driver.stopped, 1u << blockIdx.x);
  } else if (!blockIdx.x && !threadIdx.x) {
    assert(!f->state.next_sequence && !f->state.in_flight && !f->state.fifo.active_count);
    for (auto &stamp : f->state.finish_stamps) assert(stamp.read() == vt::unknown);
    execute_scheduler_experimental_moe(f->cfg);
  }
}

struct Example {
  std::vector<cpu::Arrival> rows;
  cpu::Settings settings;
};

Example example(Case scenario) {
  Example e;
  e.settings.descriptors = NAS_MOE_POOL;
  e.settings.w13_timeout = us(100);
  e.settings.upstream_duration = us(100);
  if (scenario == Reverse) {
    e.rows = {{0,0,7}, {0,1,7}, {0,2,9}, {0,3,9}, {0,4,11}, {0,5,11}};
  } else if (scenario == Pool) {
    e.rows = {{0,0,7}, {0,1,9}, {0,2,11}, {0,3,13}};
  } else if (scenario == Lone) {
    e.rows = {{0,0,7}};
  } else if (scenario == Unequal) {
    e.rows = {{0,0,7}, {0,1,7}, {0,2,9,cpu::Upstream}};
    e.settings.upstream_duration = us(10);
    e.settings.first_idle_poll = us(13);
  } else {
    e.rows = {{0,0,7}, {0,1,7,cpu::Upstream}};
    if (scenario == Future || scenario == Unknown) {
      // A separate 12-us completion opens an earlier pause while B waits.
      e.rows.push_back({0,2,11});
      e.rows.push_back({0,3,11});
    }
    if (scenario == Future || scenario == Unknown || scenario == Late)
      e.settings.upstream_duration = us(101);
    if (scenario == Late) e.settings.first_idle_poll = us(101) + 300;
  }
  return e;
}

void bind(Fixture &f, Example const &e) {
  auto &c = f.cfg;
  c.experimental_moe = &f.state;
  c.num_local_schedulers = 1;
  c.num_workers = workers;
  c.num_request_slots = c.num_terminal_data = static_cast<int>(e.rows.size());
  c.num_control_tasks = 1;
  c.resident_execution_mode = RESIDENT_EXECUTION_SCHEDULER_DISPATCH;
  c.end_event_index = 1;
  f.events[1].event_type = EVENT_END_OF_TASK_GRAPH;
  c.all_events = f.events;
  c.data_slot_ids = f.slot;
  c.slot_iteration = f.epochs;
  c.slot_state = f.states;
  c.slot_iteration_limits = f.limits;
  c.slot_num_terminal_data = f.terminals;
  c.slot_data_offsets = f.slot_offsets;
  c.slot_data_ids = f.data_in_slot;
  c.data_edge_offsets = f.offsets;
  c.data_edge_targets = f.edges;
  c.data_pending_predecessor_counts = f.pred;
  c.data_initial_predecessor_counts = f.initial_pred;
  c.data_to_task_id = f.task_for_data;
  c.task_to_data_id = f.data_for_task;
  c.active_request_slot_count = &f.active_slots;
  c.completed_request_slot_count = &f.completed_slots;
  c.current_iteration = &f.iteration;
  c.next_request_id = &f.next_request;
  c.completed_terminal_data_count = &f.terminal_done;
  c.completed_data_this_iteration_count = &f.done;
  c.per_completion_queue_len = c.per_worker_queue_len = c.per_sched_queue_len = capacity;
  c.worker_queues = f.worker_queues;
  c.sched_queues = f.control_queues;
  c.completion_queues = f.completion_queues;
  c.worker_queue_last_ready_task_id = f.worker_ready;
  c.worker_queue_next_free_task_id = f.worker_free;
  c.sched_queue_last_ready_event_id = f.control_ready;
  c.sched_queue_next_free_event_id = f.control_free;
  c.completion_queue_last_ready_data_id = &f.completion_ready;
  c.completion_queue_next_free_data_id = &f.completion_free;
  for (unsigned w = 0; w < workers; ++w) f.worker_queues[w] = f.worker_items[w];
  f.control_queues[0] = f.controls;
  f.completion_queues[0] = f.completions;
  f.state.num_operators = 2;
  f.state.data_to_op_id = f.op;
  for (auto id : {cpu::W13, cpu::Upstream}) {
    auto &op = f.state.operators[id];
    op.kind = id == cpu::W13 ? EXPERIMENTAL_BATCH_W13 : EXPERIMENTAL_BATCH_ADD;
    op.num_experts = id == cpu::W13 ? EXPERIMENTAL_MOE_EXPERTS : 1;
    op.enabled = op.present = op.num_branches = 1;
    op.threshold = id == cpu::W13 ? 2 : 1;
    op.timeout_ns = e.settings.w13_timeout;
    op.routing = &f.routing[0][0];
  }
  unsigned data = 0, edge = 0;
  for (auto const &row : e.rows) {
    unsigned slot = row.slot;
    f.slot_offsets[slot] = data;
    f.limits[slot] = f.terminals[slot] = 1;
    std::fill_n(f.routing[slot], EXPERIMENTAL_MOE_EXPERTS, 0);
    f.routing[slot][row.expert] = 1;
    for (unsigned i = 0; i < (row.first_op == cpu::Upstream ? 2u : 1u); ++i, ++data) {
      f.slot[data] = slot;
      f.data_in_slot[data] = data;
      f.op[data] = !i ? row.first_op : cpu::W13;
      f.initial_pred[data] = i;
      f.task_for_data[data] = data + 1;
      f.data_for_task[data + 1] = data;
      f.offsets[data] = edge;
      if (f.op[data] == cpu::Upstream) f.edges[edge++] = data + 1;
    }
  }
  c.num_data = f.slot_offsets[e.rows.size()] = data;
  f.offsets[data] = edge;
}

void check(bool condition, char const *message) {
  if (!condition) { std::fprintf(stderr, "FAIL %s\n", message); std::exit(1); }
}
#define CUDA(call) do { auto error = (call); if (error != cudaSuccess) { \
  std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(error)); std::exit(1); } } while (0)

struct Dispatch {
  unsigned op, expert, worker;
  std::vector<unsigned> slots;
  Word issue, start, finish, publication, cutoff;
};

void verify(Fixture const &f, Example const &e, cpu::Replay const &oracle, unsigned cost, unsigned trial) {
  auto const &d = f.driver;
  check(!f.state.virtual_clock.paused && !f.state.in_flight && !f.state.fifo.active_count &&
        !f.active_slots && d.stopped == 3 && f.done == unsigned(f.cfg.num_data) &&
        f.terminal_done == e.rows.size(), "closed invocation and two worker stops");
  for (auto const &row : e.rows) {
    check(f.epochs[row.slot] == 1 && f.states[row.slot] == REQUEST_SLOT_INACTIVE,
          "slot retired exactly once");
    for (unsigned lane = 0; lane < lanes; ++lane) {
      unsigned input = row.slot * 100 + lane + (row.first_op == cpu::Upstream ? 10000 : 0);
      check(f.payload[row.slot][lane] == 2 * input + row.expert, "successor read the worker output");
    }
  }
  check(f.trace[0] <= END_TRACE_CAPACITY && !f.trace[1], "complete runtime trace");
  std::vector<Dispatch> batches(oracle.batches.size());
  std::vector<unsigned> enqueued, retired;
  std::vector<Word> cutoffs, pause_wall;
  std::vector<int> wake;
  std::vector<Word> armed;
  unsigned closed = 0, prepared = 0;
  for (Word i = 0; i < f.trace[0]; ++i) {
    auto r = &f.trace[(i + 1) * 12];
    check(r[11] == 1, "complete record");
    Word kind = r[1], seq = r[2];
    if (kind == 94) {
      cutoffs.push_back(r[3]); armed.push_back(r[4]); wake.push_back(int(r[5]));
      pause_wall.push_back(r[0]);
      check(seq == cutoffs.size() && seq == closed + 1, "one open decision");
      prepared = 0;
    } else if (kind == 95) {
      check(++closed == seq && cutoffs.back() == r[3] && r[0] - pause_wall.back() >= us(cost),
            "real frozen delay and common virtual instant");
    } else if (kind == 71) {
      check(seq == enqueued.size() + ++prepared, "reserve winners before any queue publication");
    } else if (kind == 72) {
      batches.at(r[6] - 1).slots.push_back(f.slot[r[4]]);
    } else if (kind == 76) {
      enqueued.push_back(seq);
      check(seq == enqueued.size(), "queue publication order");
      auto &b = batches.at(seq - 1);
      b.op = r[3]; b.worker = r[5]; b.expert = r[6];
    } else if (kind == 96) {
      auto &b = batches.at(seq - 1);
      check(b.worker == r[5], "dequeued by assigned worker");
      b.issue = r[3]; b.start = r[4]; b.finish = r[6];
    } else if (kind == 97) {
      auto &b = batches.at(seq - 1);
      b.publication = r[4]; b.cutoff = r[6];
      check(r[3] == b.finish - b.start && b.finish <= b.publication && b.publication <= b.cutoff,
            "fixed service, publication and retirement");
    } else if (kind == 75) {
      retired.push_back(seq);
    }
  }
  check(closed == cutoffs.size() && !cutoffs.empty() && !cutoffs.front() &&
        f.state.next_sequence == batches.size() && retired.size() == batches.size() &&
        enqueued.size() == batches.size() && f.completion_ready == batches.size(),
        "all decisions, dispatches and completions accounted for");
  for (unsigned i = 0; i < batches.size(); ++i) {
    auto const &b = batches[i];
    auto const &ref = oracle.batches[i];
    check(std::tie(b.op,b.expert,b.slots,b.worker,b.issue,b.start,b.finish) ==
              std::tie(ref.op,ref.expert,ref.slots,ref.worker,ref.issue,ref.start,ref.finish_v),
          "ordered dispatch differs from the CPU oracle");
    std::printf("DISPATCH %s %u %u %u %s %u {", names[d.scenario], trial, cost, i + 1,
                b.op == cpu::W13 ? "W13" : "upstream", b.expert);
    for (unsigned j = 0; j < b.slots.size(); ++j) std::printf("%s%u", j ? "," : "", b.slots[j]);
    std::printf("} %u %llu %llu %llu\n", b.worker, b.issue, b.start, b.finish);
  }
  if (d.scenario == BeforeReserve || d.scenario == BeforeReady) {
    check(d.held && d.release_writer && !d.wait_ready && d.wait_reserved == (d.scenario == BeforeReady)
          && d.wait_cutoff == us(100) && d.wait_target == d.wait_cutoff,
          "inclusive cutoff waited at the forced publication window");
  } else {
    check(!d.release_writer, "unexpected wait on readable ring or future work");
  }
  if (d.scenario == Future || d.scenario == Unknown) {
    check(cutoffs.size() >= 4 && cutoffs[1] == us(12) && cutoffs[2] == us(100) &&
          batches[1].finish == us(101) && batches[1].publication == us(101) &&
          d.observed_unknown == (d.scenario == Unknown), "B stayed outstanding over both scheduler pauses");
  }
  if (d.scenario == Late)
    check(armed.at(1) == us(100) && cutoffs.at(1) == us(101) + 300 && batches[1].slots.size() == 2,
          "late observation includes a target after the nominal deadline");
  if (d.scenario == Reverse || d.scenario == Unequal) {
    unsigned first = d.scenario == Reverse ? 2 : 1;
    check((f.completions[0] >> 32) == first && (f.completions[1] >> 32) == 3 - first &&
          retired.at(0) == 3 - first && retired.at(1) == first, "ring order reversed by retirement sort");
  }
  if (d.scenario == Lone || d.scenario == Pool)
    check(wake.at(1) == int(SchedulerWake::deadline) && cutoffs.at(1) == us(100),
          "deadline woke a controller with both workers idle");
  if (d.scenario == Pool)
    check(d.observed_full_pool && d.work[4].index == d.work[1].index && batches[3].issue == us(112),
          "expired bin waited for descriptor release and reused its generation");
  std::printf("PASS %s trial=%u delay_us=%u decisions=%u dispatches=%zu frozen_ns=%llu\n",
              names[d.scenario], trial, cost, closed, batches.size(), f.state.virtual_clock.closed_pauses);
}

int main() {
  cudaDeviceProp gpu{};
  CUDA(cudaGetDeviceProperties(&gpu, 0));
  int active = 0;
  CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, run, lanes, 0));
  check(gpu.major == 9 && gpu.cooperativeLaunch && active * gpu.multiProcessorCount >= 4,
        "four co-resident Hopper CTAs");
  Fixture *f;
  CUDA(cudaMallocManaged(&f, sizeof(Fixture)));
  new (f) Fixture{};
  CUDA(cudaMemcpyToSymbol(fixture, &f, sizeof(f)));
  Word *trace = f->trace;
  CUDA(cudaMemcpyToSymbol(trace_buffer_TEST_ONLY, &trace, sizeof(trace)));
  std::printf("GPU %s; real offline scheduler, two fixed-service workers, pool=%u\n", gpu.name, NAS_MOE_POOL);
  for (auto scenario : {Visible, BeforeReserve, BeforeReady, Future, Unknown, Late, Reverse, Unequal, Pool, Lone}) {
    auto e = example(scenario);
    bind(*f, e);
    cpu::Replay oracle(e.settings);
    oracle.run(e.rows);  // The same zero-delay CPU trace is required at every GPU delay.
    for (unsigned cost : {0u, 20u, 200u}) {
      Word delay = us(cost);
      CUDA(cudaMemcpyToSymbol(decision_delay_TEST_ONLY, &delay, sizeof(delay)));
      for (unsigned trial = 0; trial < 2; ++trial) {
        f->driver = {};
        f->driver.scenario = scenario;
        f->driver.first_poll = e.settings.first_idle_poll;
        f->driver.upstream_service = e.settings.upstream_duration;
        f->trace[0] = f->trace[1] = 0;
        for (auto const &row : e.rows)
          for (unsigned lane = 0; lane < lanes; ++lane) f->payload[row.slot][lane] = 100 * row.slot + lane;
        // Reuse all production allocations. Only the real invocation entry
        // resets clocks, stamps, FIFO, descriptors, slot state and queues.
        std::printf("RUN %s trial=%u delay_us=%u\n", names[scenario], trial, cost);
        std::fflush(stdout);
        prepare_kernel<<<1, 1>>>(f->cfg, f->cfg.end_event_index);
        CUDA(cudaGetLastError());
        void *args[] = {&f};
        CUDA(cudaLaunchCooperativeKernel((void *)run, dim3(workers, 2), lanes, args));
        CUDA(cudaDeviceSynchronize());
        verify(*f, e, oracle, cost, trial);
      }
    }
  }
  f->~Fixture();
  CUDA(cudaFree(f));
}
