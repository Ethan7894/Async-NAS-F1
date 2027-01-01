// The resident scheduler and both resident workers run the production GPU code.
// A fourth CTA controls the arrival of external completions and a shutdown
// message. Idle and trace hooks place the tested races at known program points.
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
#define NAS_MOE_BRANCH_TRACE_DIAGNOSTIC_ONLY 1
#define MIRAGE_END_TRACE
#define END_TRACE_CAPACITY 256
#define END_TRACE_DELAY_NS 0
#define END_TRACE_DELAY_TASKS 0

#include <cuda/atomic>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <utility>
#include <vector>
#include "experimental_moe_types.h"
using namespace mirage::runtime;
using Word = unsigned long long;
enum Scenario { Pool, Boundary, EmptyControl, LoneDeadline, CompletionBurst };
constexpr Word timeout_ns = 5'000'000;
constexpr Word pool_timeout_ns = 100'000;
constexpr unsigned queue_size = 16;
constexpr unsigned held_probes_TEST_ONLY = 32;

struct Hooks {
  Scenario scenario;
  ExperimentalMoeState *state;
  Word *reserved, *ready, *queues[2];
  Word trace[(END_TRACE_CAPACITY + 1) * 12];
  Word wake_stats[8], deadline, wait_begin, wait_end;
  unsigned staged, release_writer, writer_published, idle_while_pending, ordinary_retired,
      release_first, release_rest, stopped, ordinary;
};
__device__ Hooks *hooks_TEST_ONLY;
#define END_TRACE_BUFFER_ADDRESS (hooks_TEST_ONLY->trace)
#include "end_trace.cuh"

__device__ void ensure(bool ok) {
  if (!ok) __trap();
}
__device__ void signal(unsigned &flag) {
  cuda::atomic_ref<unsigned, cuda::thread_scope_device>(flag).store(1, cuda::memory_order_release);
}
__device__ void wait_for(unsigned &flag) {
  Word start = end_trace_clock();
  while (!cuda::atomic_ref<unsigned, cuda::thread_scope_device>(flag).load(cuda::memory_order_acquire)) {
    ensure(end_trace_clock() - start < 2'000'000'000ULL);
    __nanosleep(64);
  }
}

__device__ void record_TEST_ONLY(Word ts, int kind, Word epoch, Word task, Word data,
                       int worker, Word extra) {
  end_trace_record_at(ts, kind, epoch, task, data, worker, extra);
  if (hooks_TEST_ONLY->scenario == Boundary) {
    if (kind == 3 && data == 2) { // A is being handled, past the snapshot.
      ensure(*hooks_TEST_ONLY->reserved == 2 && *hooks_TEST_ONLY->ready == 1);
      signal(hooks_TEST_ONLY->release_writer);
      wait_for(hooks_TEST_ONLY->writer_published); // B is now readable during phase 1.
    }
    if (kind == 70 && data == 3) hooks_TEST_ONLY->deadline = ts + timeout_ns;
    if (kind == 71 && epoch == 1) {
      hooks_TEST_ONLY->wait_begin = end_trace_clock();
      ensure(hooks_TEST_ONLY->wait_begin < hooks_TEST_ONLY->deadline);
      while (end_trace_clock() < hooks_TEST_ONLY->deadline) __nanosleep(64);
      hooks_TEST_ONLY->wait_end = end_trace_clock();
    }
  } else if (hooks_TEST_ONLY->scenario == Pool) {
    if (kind == 70 && data == 6) hooks_TEST_ONLY->deadline = ts + pool_timeout_ns;
    if (kind == 8 && data == 1) hooks_TEST_ONLY->ordinary_retired = 1;
    if (kind == 71 && epoch <= 3) {
      // Read the actual ring words. No tagged store can precede any of
      // these three reservations, even if its ready release were deferred.
      for (auto q : hooks_TEST_ONLY->queues)
        for (unsigned j = 0; j < 3; ++j)
          ensure(!(uint32_t(q[j]) & EXPERIMENTAL_MOE_ITEM_TAG));
    }
    if (kind == 76 && epoch == 1) {
      ensure(hooks_TEST_ONLY->state->in_flight == 3 && hooks_TEST_ONLY->state->next_sequence == 3);
      for (unsigned i = 0; i < 3; ++i) {
        auto const &p = hooks_TEST_ONLY->state->prepared_dispatches[i];
        ensure(p.descriptor_index == i && p.worker == (i + 1) % 2);
      }
    }
    if (kind == 74 && epoch <= 3)
      wait_for(epoch == 1 ? hooks_TEST_ONLY->release_first : hooks_TEST_ONLY->release_rest);
    if (kind == 71 && epoch == 4) signal(hooks_TEST_ONLY->release_rest);
  }
}
#undef ETRACE
#undef ETRACE_AT
#define ETRACE(...) record_TEST_ONLY(end_trace_clock(), __VA_ARGS__)
#define ETRACE_AT(...) record_TEST_ONLY(__VA_ARGS__)
#define NAS_MOE_WAKE_STATS_ADDRESS_DIAGNOSTIC_ONLY (hooks_TEST_ONLY->wake_stats)
#include "experimental_moe_scheduler_trace.cuh"
__device__ void missed_probe_TEST_ONLY(NasSchedulerWakeStats_DIAGNOSTIC_ONLY const &stats) {
  if (hooks_TEST_ONLY->scenario == EmptyControl) {
    // The producer cannot post the control until we have seen empty polls.
    ensure(!stats.decisions_DIAGNOSTIC_ONLY && !stats.fifo_scans_DIAGNOSTIC_ONLY);
    if (stats.probes_DIAGNOSTIC_ONLY[0] == held_probes_TEST_ONLY) signal(hooks_TEST_ONLY->release_writer);
  } else if (hooks_TEST_ONLY->scenario == Pool && hooks_TEST_ONLY->ordinary_retired &&
             hooks_TEST_ONLY->state->in_flight == 3 && hooks_TEST_ONLY->state->next_sequence == 3 &&
             end_trace_clock() >= hooks_TEST_ONLY->deadline) {
    // A and its ordinary successor have retired. Three descriptors remain
    // live on the two workers, and a below-threshold bin is past its deadline.
    ensure(stats.decisions_DIAGNOSTIC_ONLY == 2 && stats.fifo_scans_DIAGNOSTIC_ONLY == 3);
    if (++hooks_TEST_ONLY->idle_while_pending == held_probes_TEST_ONLY)
      signal(hooks_TEST_ONLY->release_first);
  } else if (hooks_TEST_ONLY->scenario == LoneDeadline && hooks_TEST_ONLY->state->fifo.active_count) {
    ensure(stats.decisions_DIAGNOSTIC_ONLY == 1 && stats.fifo_scans_DIAGNOSTIC_ONLY == 1);
    ++hooks_TEST_ONLY->idle_while_pending;
  }
}
#define NAS_SCHED_IDLE_PROBE_TEST_ONLY() missed_probe_TEST_ONLY(wake_stats_DIAGNOSTIC_ONLY)
#include "resident_persistent_kernel.cuh"

// The transpiler normally supplies these task bodies and the host graph.
// Tagged rows run the native ADD adapter. Only the disabled ordinary family
// runs this counter. The fixture binds its finite graph directly below.
__device__ __forceinline__ void _execute_task(TaskDesc const *, ResidentRuntimeConfig const &) {
  if (threadIdx.x == 0) atomicAdd(&hooks_TEST_ONLY->ordinary, 1u);
}
__device__ __forceinline__ void _execute_task(ResidentTaskDesc const *, DataDesc const *,
                                              ResidentRuntimeConfig const &) { __trap(); }
static void _init_persistent_kernel(std::vector<FullTaskDesc> &, std::vector<EventDesc> &,
    std::vector<TaskId> &, std::vector<ResidentTaskDesc> &, std::vector<FullDataDesc> &,
    std::vector<DataEdgeDesc> &, std::vector<DataId> &, std::vector<DataId> &,
    RequestSlotCompletionMetadata &, int, int, std::map<std::string, void *> const &) {
  std::abort();
}

struct Fixture {
  Hooks h;
  ExperimentalMoeState moe;
  ResidentRuntimeConfig cfg;
  Word worker[2][queue_size], completion[queue_size], control[queue_size];
  Word *workers[2], *completions[1], *controls[1], worker_ready[2],
       completion_ready, completion_free, control_ready, control_free;
  uint32_t slot[7], edges[6], offsets[8], pred[7], terminal, done, zero;
  int op[7];
  TaskId task_for_data[7];
  DataId data_for_task[8];
  TaskDesc tasks[8];
  __nv_bfloat16 a[7][EXPERIMENTAL_MOE_H], b[7][EXPERIMENTAL_MOE_H], out[7][EXPERIMENTAL_MOE_H];
};

void setup(Fixture &f, Scenario scenario) {
  auto &c = f.cfg;
  c.experimental_moe = &f.moe;
  c.num_local_schedulers = 1;
  c.num_workers = 2;
  c.num_control_tasks = 1;
  c.data_slot_ids = f.slot;
  c.data_edge_offsets = f.offsets;
  c.data_edge_targets = f.edges;
  c.data_pending_predecessor_counts = f.pred;
  c.data_to_task_id = f.task_for_data;
  c.task_to_data_id = f.data_for_task;
  c.all_tasks = f.tasks;
  c.active_request_slot_count = c.current_iteration = &f.zero;
  c.completed_terminal_data_count = &f.terminal;
  c.completed_data_this_iteration_count = &f.done;
  c.end_event_index = 0; // The final shared terminal posts the shutdown word.
  c.per_completion_queue_len = c.per_worker_queue_len = c.per_sched_queue_len = queue_size;
  c.worker_queues = f.workers;
  c.sched_queues = f.controls;
  c.completion_queues = f.completions;
  c.worker_queue_last_ready_task_id = f.worker_ready;
  c.sched_queue_last_ready_event_id = &f.control_ready;
  c.sched_queue_next_free_event_id = &f.control_free;
  c.completion_queue_last_ready_data_id = &f.completion_ready;
  c.completion_queue_next_free_data_id = &f.completion_free;
  f.completions[0] = f.completion;
  f.controls[0] = f.control;
  for (int w = 0; w < 2; ++w) f.h.queues[w] = f.workers[w] = f.worker[w];
  f.h.scenario = scenario;
  f.h.state = &f.moe;
  f.h.ready = &f.completion_ready;
  f.h.reserved = &f.completion_free;
  f.moe.data_to_op_id = f.op;
  for (auto &owner : f.moe.active_data) owner = DATA_INVALID_ID;
  for (auto &op : f.moe.operators) {
    op.kind = EXPERIMENTAL_BATCH_ADD;
    op.present = op.enabled = op.threshold = op.num_branches = op.num_experts = 1;
    op.input = f.a;
    op.second_input = f.b;
    op.output = f.out;
    op.timeout_ns = timeout_ns;
  }
  if (scenario == Pool) {
    c.num_data = 7;
    c.num_terminal_data = 6;
    // The first three eligible bins fill the pool. The fourth bin's two rows
    // are in reversed slot order and must wait for its deadline and a descriptor.
    int ops[] = {-1, 4, 0, 1, 2, 3, 3};
    uint32_t edges[] = {1, 2, 3, 4, 6, 5};
    std::copy_n(ops, 7, f.op);
    std::copy_n(edges, 6, f.edges);
    std::fill(f.offsets + 1, f.offsets + 8, 6u);
    f.moe.operators[4].enabled = 0;
    f.moe.operators[3].threshold = 3;
    f.moe.operators[3].timeout_ns = pool_timeout_ns;
  } else if (scenario == Boundary) {
    c.num_data = 5;
    c.num_terminal_data = 3;
    // A -> rows 2 and 3; B -> row 4. Rows 2 and 4 share a bin. Row
    // 3 alone is below threshold and its deadline is crossed during prepare.
    int ops[] = {-1, -1, 0, 1, 0};
    std::copy_n(ops, 5, f.op);
    f.edges[0] = 2; f.edges[1] = 3; f.edges[2] = 4;
    f.offsets[1] = 2;
    std::fill(f.offsets + 2, f.offsets + 6, 3u);
    f.moe.operators[1].threshold = 2;
  } else if (scenario == LoneDeadline) {
    c.num_data = 2;
    c.num_terminal_data = 1;
    f.op[0] = -1;
    f.op[1] = 0;
    f.edges[0] = 1;
    f.offsets[1] = f.offsets[2] = 1;
    f.moe.operators[0].threshold = 2;
  } else if (scenario == CompletionBurst) {
    c.num_data = 4;
    c.num_terminal_data = 1;
    // All three external predecessors must be consumed to release row 3.
    for (uint32_t d = 0; d < 3; ++d) {
      f.op[d] = -1;
      f.edges[d] = 3;
      f.offsets[d + 1] = d + 1;
    }
    f.op[3] = 0;
    f.offsets[4] = 3;
  }
  f.tasks[0].task_type = TASK_TERMINATE;
  for (int d = 0; d < c.num_data; ++d) {
    f.slot[d] = f.data_for_task[d + 1] = d;
    f.task_for_data[d] = d + 1;
    f.tasks[d + 1].task_type = TASK_IDENTITY;
    f.pred[d] = scenario == CompletionBurst && d == 3 ? 3u : 1u;
    for (unsigned i = 0; i < EXPERIMENTAL_MOE_H; ++i) {
      f.a[d][i] = __float2bfloat16(float(d));
      f.b[d][i] = __float2bfloat16(float(i % 16));
    }
  }
}

__global__ __launch_bounds__(256, 1) void run(Fixture *f) {
  if (!blockIdx.y) {
    execute_worker_experimental_moe(f->cfg);
    if (!threadIdx.x) atomicOr(&hooks_TEST_ONLY->stopped, 1u << blockIdx.x);
  } else if (!blockIdx.x) {
    if (threadIdx.x) return;
    wait_for(hooks_TEST_ONLY->staged);
    execute_scheduler_experimental_moe(f->cfg);
  } else if (!threadIdx.x) {
    if (hooks_TEST_ONLY->scenario == EmptyControl) {
      signal(hooks_TEST_ONLY->staged);
      wait_for(hooks_TEST_ONLY->release_writer);
      publish_scheduler_event(f->cfg, 0, 0);
      return;
    }
    ResidentCompletionRing ring{f->completion, &f->completion_free, &f->completion_ready, queue_size};
    ring.push(make_completion_item(1, 0));
    if (hooks_TEST_ONLY->scenario == CompletionBurst) {
      ring.push(make_completion_item(1, 1));
      ring.push(make_completion_item(1, 2));
    }
    if (hooks_TEST_ONLY->scenario != Boundary) {
      signal(hooks_TEST_ONLY->staged);
      return;
    }
    Word ticket = ring.reserve_and_write(make_completion_item(1, 1));
    signal(hooks_TEST_ONLY->staged);
    wait_for(hooks_TEST_ONLY->release_writer);
    ring.publish_reserved(ticket);
    signal(hooks_TEST_ONLY->writer_published);
  }
}

void check(bool ok, char const *what) {
  if (!ok) { std::fprintf(stderr, "FAIL %s\n", what); std::exit(1); }
}
void verify(Fixture const &f) {
  bool pool = f.h.scenario == Pool;
  check(f.h.stopped == 3 && f.done == unsigned(f.cfg.num_data) &&
        f.terminal == unsigned(f.cfg.num_terminal_data), "two worker stops and all joins");
  check(!f.moe.in_flight && !f.moe.fifo.active_count && f.h.ordinary == unsigned(pool),
        "shutdown state and ordinary fallback");
  for (int d = 0; d < f.cfg.num_data; ++d) {
    if (f.op[d] < 0 || !f.moe.operators[f.op[d]].enabled) continue;
    for (unsigned i = 0; i < EXPERIMENTAL_MOE_H; ++i)
      check(__bfloat162float(f.out[d][i]) == float(d + i % 16), "native ADD output");
  }

  Word const *trace = f.h.trace;
  check(trace[0] <= END_TRACE_CAPACITY && !trace[1], "complete trace");
  constexpr unsigned reserve = 71, publish = 76;
  using Events = std::vector<std::pair<unsigned, unsigned>>;
  Events events;
  std::vector<unsigned> workers, pool_indices(5, UINT32_MAX);
  std::array<std::vector<unsigned>, 5> members;
  Word policy[5]{}, ready[7]{};
  unsigned reasons[5]{};
  // Keep reservation order from the trace buffer's atomic record index. A
  // timestamp sort would move policy time ahead of later wall-clock events.
  for (unsigned i = 0; i < trace[0]; ++i) {
    auto r = trace + (i + 1) * 12;
    unsigned kind = r[1], seq = r[2], data = r[4];
    check(r[11] == 1, "trace record published");
    if (kind == 77) { check(seq < 5, "valid sequence"); policy[seq] = r[0]; }
    if (kind == 70) { check(data < 7, "valid row"); ready[data] = r[0]; }
    if (kind == reserve || kind == publish) {
      check(seq < 5, "valid selection/enqueue");
      events.emplace_back(kind, seq);
      if (kind == reserve) reasons[seq] = r[6] >> 16;
      else workers.push_back(r[5]);
    }
    if (kind == 72) { check(r[6] < 5, "valid member sequence"); members[r[6]].push_back(data); }
    if (kind == 92) { check(seq < 5, "valid worker sequence"); pool_indices[seq] = r[6]; }
  }
  auto const &stats = f.h.wake_stats;
  enum Stat { Miss, Completion, Control, Deadline, Host, Decisions, Scans, Published };
  check(stats[Completion] + stats[Control] + stats[Deadline] + stats[Host] == stats[Decisions] && !stats[Host],
        "one first-observed wake reason per full decision");
  check(stats[Published] == workers.size(), "published counter matches real queue enqueues");
  if (pool) {
    check(events == Events{{reserve,1}, {reserve,2}, {reserve,3}, {publish,1},
                           {publish,2}, {publish,3}, {reserve,4}, {publish,4}},
          "three reservations before any enqueue");
    check(workers == std::vector<unsigned>{1,0,1,0}, "worker rotation through a busy worker");
    check(policy[1] == policy[2] && policy[2] == policy[3] && policy[4] > policy[3],
          "pool-bound turn cutoff");
    check(f.h.idle_while_pending >= held_probes_TEST_ONLY && !stats[Deadline] && reasons[4] == 2 &&
          policy[4] >= f.h.deadline && pool_indices == std::vector<unsigned>{UINT32_MAX,0,1,2,0} &&
          members[4] == std::vector<unsigned>{6,5}, "expired full pool, generation reuse and FIFO carryover");
    std::printf("POOL workers 1,0,1; %u expired full-pool misses at 2 decisions/3 scans; "
                "completion released descriptor 0 for sequence 4 (rows 6,5); stopped=%u\n",
                f.h.idle_while_pending, f.h.stopped);
  } else if (f.h.scenario == Boundary) {
    check(events == Events{{reserve,1}, {publish,1}, {reserve,2}, {reserve,3},
                           {publish,2}, {publish,3}}, "separate boundary decisions");
    check(members[1] == std::vector<unsigned>{2} && members[2] == std::vector<unsigned>{3} &&
          members[3] == std::vector<unsigned>{4}, "published and held completion membership");
    check(ready[2] == ready[3] && ready[2] == policy[1] && ready[4] > policy[1] &&
          ready[4] == policy[2] && policy[2] == policy[3], "completion snapshot and common admission time");
    check(f.h.writer_published && f.h.wait_begin < f.h.deadline && f.h.wait_end >= f.h.deadline &&
          policy[2] >= f.h.deadline && reasons[2] == 2, "deadline crossed within the first prepare");
    check(stats[Decisions] == stats[Completion], "published B takes wake priority over the due deadline");
    std::printf("BOUNDARY ready tail 1/reserved 2; B published during A's handler; "
                "first=%llu deadline=%llu prepare_hold=[%llu,%llu] next=%llu; stopped=%u\n",
                policy[1], f.h.deadline, f.h.wait_begin, f.h.wait_end, policy[2], f.h.stopped);
  } else if (f.h.scenario == EmptyControl) {
    check(stats[Miss] >= held_probes_TEST_ONLY && stats[Decisions] == 1 && stats[Control] == 1 &&
              stats[Scans] == 0,
        "empty queues and bins wake only for delayed control");
    std::printf("EMPTY misses=%llu full_decisions=%llu control=%llu fifo_scans=%llu stopped=%u\n",
                stats[Miss], stats[Decisions], stats[Control], stats[Scans], f.h.stopped);
  } else if (f.h.scenario == LoneDeadline) {
    Word due = ready[1] + timeout_ns;
    check(members[1] == std::vector<unsigned>{1} && reasons[1] == 2 && policy[1] >= due &&
          f.h.idle_while_pending > 0 && stats[Decisions] == 3 && stats[Completion] == 2 &&
          stats[Deadline] == 1 && stats[Scans] == 3, "no additional producer traffic before lone deadline");
    std::printf("LONE pending_misses=%u ready=%llu deadline=%llu decision=%llu lag_ns=%llu "
                "full_decisions=%llu deadline_wakes=%llu fifo_scans=%llu\n", f.h.idle_while_pending,
                ready[1], due, policy[1], policy[1] - due, stats[Decisions], stats[Deadline], stats[Scans]);
  } else {
#ifdef NAS_INVESTIGATE_COMPLETION_BUDGET_TEST_ONLY
    constexpr unsigned limit = NAS_INVESTIGATE_COMPLETION_BUDGET_TEST_ONLY;
#else
    constexpr unsigned limit = 3; // All three staged completions fit in one snapshot.
#endif
    unsigned prefix_decisions = (3 + limit - 1) / limit;
    check(members[1] == std::vector<unsigned>{3} && !f.pred[3] &&
          stats[Completion] == prefix_decisions + 1 && stats[Decisions] == stats[Completion],
          "all staged completions consumed from an unchanged published tail");
    std::printf("BURST initial_tail=3 prefix_decisions=%u completion_wakes=%llu batches=%llu\n",
                prefix_decisions, stats[Completion], stats[Published]);
  }
}

int main() {
  cudaDeviceProp gpu{};
  CUDA_CHECK(cudaGetDeviceProperties(&gpu, 0));
  int active = 0;
  CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, run, 256, 0));
  check(gpu.major == 9 && gpu.cooperativeLaunch && active * gpu.multiProcessorCount >= 4,
        "four co-resident Hopper blocks");
  std::printf("GPU %s; 1 resident scheduler, 2 resident workers, 1 completion producer\n", gpu.name);
  for (auto scenario : {EmptyControl, LoneDeadline, Pool, Boundary, CompletionBurst}) {
    Fixture *f;
    CUDA_CHECK(cudaMallocManaged(&f, sizeof(Fixture)));
    new (f) Fixture{};
    setup(*f, scenario);
    Hooks *h = &f->h;
    CUDA_CHECK(cudaMemcpyToSymbol(hooks_TEST_ONLY, &h, sizeof(h)));
    void *args[] = {&f};
    CUDA_CHECK(cudaLaunchCooperativeKernel((void *)run, dim3(2,2), 256, args));
    CUDA_CHECK(cudaDeviceSynchronize());
    verify(*f);
    f->~Fixture();
    CUDA_CHECK(cudaFree(f));
  }
}
