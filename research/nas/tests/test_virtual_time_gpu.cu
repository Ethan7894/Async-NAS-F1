// Two real worker CTAs, one controller, finite rings. Script virtual service
// times for exact deadline ties; exercise the wall clock separately below.
#include "experimental_moe_virtual_time.cuh"
#include "experimental_moe_fifo.h"
#include "resident_completion_ring.cuh"
#include <cassert>
#include <cstdio>
#include <cstdlib>

using namespace mirage::runtime::nas_virtual_time;
using namespace mirage::runtime;
namespace {
constexpr unsigned lanes = 32, workers = 2, capacity = 4;
constexpr unsigned slots = 2, expert = 7;
enum Op : unsigned { W13, Upstream };
enum Window { Visible, BeforeReserve, BeforeReady, Future };
constexpr char const *names[] = {"already_visible", "before_reserve", "before_ready", "due_at_101"};
__host__ __device__ constexpr Time us(Time n) { return n * 1000; }

__device__ void signal(unsigned &flag) { atomic(flag).store(1, cuda::memory_order_release); }
__device__ void wait_for(unsigned &flag) {
  while (!atomic(flag).load(cuda::memory_order_acquire)) __nanosleep(64);
}
__device__ Time acquire(Time &n) { return atomic(n).load(cuda::memory_order_acquire); }
__device__ void delay_wall(Time ns) {
  Time start = wall_now();
  while (wall_now() - start < ns) __nanosleep(32);
}

struct Ring {
  Time words[capacity], reserved, ready;
  __device__ ResidentCompletionRing writer() { return {words, &reserved, &ready, capacity}; }
};

struct WorkerQueue {
  Time words[capacity], ready;
  __device__ void push(Time word) {
    Time i = acquire(ready); // Exactly one producer; the invocation fits in the ring.
    assert(i < capacity);
    st_relaxed_gpu_u64(&words[i], word);
    __threadfence();
    atom_add_release_gpu_u64(&ready, 1);
  }
  __device__ Time pop(unsigned cursor) {
    while (acquire(ready) <= cursor) __nanosleep(64);
    return ld_relaxed_gpu_u64(&words[cursor]);
  }
};

struct Batch {
  Op op;
  unsigned expert, worker, count, slot[slots];
  Time issue, start;
  FinishStamp finish;
  unsigned output[lanes];
  bool received, retired;
  unsigned registered_TEST_ONLY; // One scripted worker signals the clock driver.
};
__device__ Time item(unsigned id) {
  return (Time(id) << 32) | (EXPERIMENTAL_MOE_ITEM_TAG | id);
}
struct Script {
  ExperimentalMoePendingSlot pending[EXPERIMENTAL_MOE_STATE_SLOTS];
  ExperimentalBatchOperator ops[EXPERIMENTAL_BATCH_OPERATORS];
  ExperimentalMoeFifo fifo;
  Ring ring;
  WorkerQueue queue[workers];
  Batch batches[capacity];
  unsigned batch_count, cursor, input[slots];
  Time now, observed_reserved, observed_ready;
  unsigned hook_reached, release_writer, due_at_cutoff, waited_for_writer;
};

__device__ void append(Script &s, unsigned slot, Op op, Time now) {
  auto &row = s.pending[slot];
  assert(!row.pending_mask);
  unsigned route = op == W13 ? expert : 0;
  row.ready_ns = now;
  row.op_id = op;
  row.pending_mask = 1;
  row.experts[0][0] = route;
  unsigned key = op * EXPERIMENTAL_MOE_EXPERTS + route;
  unsigned member = slot * EXPERIMENTAL_MOE_CHUNK_ROWS * EXPERIMENTAL_MOE_MEMBER_BRANCHES;
  bool ok = experimental_moe_fifo_append(s.fifo, key, member, now,
                                         s.ops[op].threshold, s.ops[op].timeout_ns);
  assert(ok);
}

__device__ void retire_due(Script &s, Time cutoff) {
  // Read registered targets first. An empty readable prefix alone says
  // nothing about a worker that is due but still writing its ring entry.
  bool due[capacity]{};
  unsigned count = 0;
  for (unsigned i = 0; i < s.batch_count; ++i) {
    auto &b = s.batches[i];
    due[i] = !b.retired && b.finish.read() <= cutoff;
    count += due[i];
  }
  if (cutoff == us(100)) s.due_at_cutoff = count;
  while (count > 0) {
    while (s.cursor >= acquire(s.ring.ready)) {
      // Test interlock: release the delayed producer only after phase 1 has
      // actually seen a due descriptor AND an unreadable completion ring.
      if (cutoff == us(100) && !s.waited_for_writer) {
        s.waited_for_writer = 1;
        signal(s.release_writer);
      }
      __nanosleep(64);
    }
    Time word = ld_relaxed_gpu_u64(&s.ring.words[s.cursor++]);
    unsigned id = word >> 32;
    assert(id < s.batch_count && word == item(id) && due[id] && !s.batches[id].received);
    s.batches[id].received = true;
    --count;
  }
  // All earlier cutoffs were drained. Equal-time completions enter bins in
  // dispatch order even if different workers published in the opposite order.
  for (unsigned i = 0; i < s.batch_count; ++i) {
    if (!due[i]) continue;
    auto &b = s.batches[i];
    assert(b.received);
    b.retired = true;
    if (b.op == Upstream) {
      // The result written by worker 0 becomes the W13 input for slot B.
      s.input[1] = b.output[0];
      append(s, 1, W13, cutoff);
    }
  }
}

__device__ void decide(Script &s, Time cutoff, Time cost) {
  atomic(s.now).store(cutoff, cuda::memory_order_release); // Script controls virtual instants.
  if (cutoff == us(100)) {
    wait_for(s.hook_reached);
    s.observed_reserved = acquire(s.ring.reserved);
    s.observed_ready = acquire(s.ring.ready);
  }
  retire_due(s, cutoff);
  if (cutoff == us(80)) append(s, 0, W13, cutoff);
  if (cutoff == us(90)) append(s, 1, Upstream, cutoff);

  unsigned first = s.batch_count;
  for (;;) {
    auto winner = experimental_moe_select_fifo(s.pending, s.ops, s.fifo, cutoff);
    if (winner.op_id < 0) break;
    assert(s.batch_count < capacity && winner.count <= slots);
    unsigned id = s.batch_count++;
    auto &b = s.batches[id];
    b.op = static_cast<Op>(winner.op_id);
    b.worker = id % workers;
    b.expert = winner.expert;
    b.count = winner.count;
    b.issue = cutoff;
    b.finish.target = unknown;
    for (unsigned j = 0; j < b.count; ++j) {
      b.slot[j] = winner.slots[j];
      s.pending[b.slot[j]].pending_mask = 0;
    }
    bool ok = experimental_moe_fifo_commit(s.fifo, s.pending, winner);
    assert(ok);
  }
  delay_wall(cost);
  for (unsigned id = first; id < s.batch_count; ++id)
    s.queue[s.batches[id].worker].push(item(id));
  // Hold scripted time still until each worker has sampled its start and
  // registered a finish. Poll the test signal without taking the writer's
  // lock repeatedly. Still check the real stamp before advancing time.
  for (unsigned id = first; id < s.batch_count; ++id) {
    auto &batch = s.batches[id];
    wait_for(batch.registered_TEST_ONLY);
    assert(batch.finish.read() != unknown);
  }
}

__device__ void run_controller(Script &s, Window window, Time cost) {
  for (unsigned op = 0; op <= Upstream; ++op) s.ops[op].present = s.ops[op].enabled = 1;
  s.ops[W13].threshold = 2;
  s.ops[W13].timeout_ns = us(20);
  s.ops[Upstream].threshold = 1;
  s.input[0] = 11;
  decide(s, us(80), cost);
  decide(s, us(90), cost);
  decide(s, us(100), cost);
  if (window == Future) decide(s, us(101), cost);
  decide(s, us(112), cost);
  if (window == Future) {
    decide(s, us(121), cost);
    decide(s, us(133), cost);
  }
  assert(s.cursor == s.batch_count && s.fifo.active_count == 0);
  for (auto &q : s.queue) q.push(unknown); // Wake both workers for shutdown.
}

__device__ void scripted_worker(Script &s, unsigned worker, Window window) {
  __shared__ Time work;
  for (unsigned cursor = 0;; ++cursor) {
    if (!threadIdx.x) work = s.queue[worker].pop(cursor);
    __syncthreads();
    if (work == unknown) return;
    unsigned id = work >> 32;
    auto &b = s.batches[id];
    if (!threadIdx.x) b.start = acquire(s.now);
    unsigned value = 23; // Upstream's deterministic output for B.
    if (b.op == W13) {
      value = 0;
      for (unsigned j = 0; j < b.count; ++j) value += s.input[b.slot[j]];
    }
    b.output[threadIdx.x] = value + threadIdx.x;
    __syncthreads();
    if (!threadIdx.x) {
      Time service = b.op == W13 ? us(12) : (window == Future ? us(11) : us(10));
      b.finish.lock.take();
      Time target = b.finish.target = b.start + service;
      b.finish.lock.release();
      signal(b.registered_TEST_ONLY);
      if (b.op == Upstream && window == Future) signal(s.hook_reached);
      while (acquire(s.now) < target) __nanosleep(64);
      auto writer = s.ring.writer();
      if (b.op == Upstream && window == BeforeReserve) {
        signal(s.hook_reached);
        wait_for(s.release_writer);
      }
      Time ticket = writer.reserve_and_write(work);
      if (b.op == Upstream && window == BeforeReady) {
        signal(s.hook_reached);
        wait_for(s.release_writer);
      }
      writer.publish_reserved(ticket);
      if (b.op == Upstream && window == Visible) signal(s.hook_reached);
    }
    __syncthreads();
  }
}

__global__ void scripted(Script *s, Window window, Time cost) {
  if (blockIdx.x == 0) {
    if (!threadIdx.x) run_controller(*s, window, cost);
  } else {
    scripted_worker(*s, blockIdx.x - 1, window);
  }
}

// Independent clock test. Run the same fixed CTA workload with either full
// or partial overlap between execution and the first decision. In both cases
// the controller opens a second decision while the worker is repaying time.
struct Live {
  VirtualClock clock;
  FinishStamp stamp;
  WorkerQueue queue;
  Ring ring;
  unsigned registered, second_pause, worker_saw_second;
  unsigned halfway, first_pause;
  Sample first, start, second, second_end, publish, consumed;
  Time end_wall, v_after_work, v_during_second;
  unsigned output[lanes];
};
constexpr unsigned arithmetic_steps = 65536;

__device__ unsigned arithmetic_half(unsigned x) {
  for (unsigned i = 0; i < arithmetic_steps / 2; ++i)
    asm volatile("mad.lo.u32 %0, %0, 1664525, 1013904223;" : "+r"(x));
  return x;
}

__device__ void measured_worker(Live &s, bool partial) {
  if (!threadIdx.x) {
    Time work = s.queue.pop(0);
    assert(work == item(0));
    s.start = s.clock.read();
  }
  __syncthreads();
  unsigned x = arithmetic_half(threadIdx.x + 1);
  if (partial) {
    // Force the first half into running time and the second half into a
    // decision. This small test rendezvous is inside the measured interval.
    __syncthreads();
    if (!threadIdx.x) { signal(s.halfway); wait_for(s.first_pause); }
    __syncthreads();
  }
  s.output[threadIdx.x] = arithmetic_half(x);
  __syncthreads(); // Measure through the last lane's store.
  if (threadIdx.x) return;
  s.end_wall = s.stamp.finish_measured(s.start);
  Time target = s.stamp.read();
  s.v_after_work = s.clock.read().virt;
  signal(s.registered);
  bool saw_second = false;
  for (;;) {
    if (!saw_second && atomic(s.second_pause).load(cuda::memory_order_acquire)) {
      s.v_during_second = s.clock.read().virt;
      saw_second = true;
      signal(s.worker_saw_second);
    }
    if (s.clock.target_reached(target)) {
      s.publish = s.clock.read();
      s.ring.writer().push(item(0));
      return;
    }
    __nanosleep(64);
  }
}

__global__ void live(Live *state, Time cost, bool partial) {
  auto &s = *state;
  if (blockIdx.x == 1) { measured_worker(s, partial); return; }
  if (threadIdx.x) return;
  s.clock.origin = wall_now();
  s.stamp.target = unknown;
  if (partial) {
    s.queue.push(item(0));
    wait_for(s.halfway);
  }
  s.first = s.clock.pause();
  close_wall_boundary(s.first);
  assert(s.stamp.read() == unknown);
  if (partial) signal(s.first_pause);
  else s.queue.push(item(0));
  wait_for(s.registered);
  delay_wall(cost);
  s.clock.resume();

  Time target = s.stamp.read();
  // Let some repayment happen before freezing the clock a second time.
  while (s.clock.read().virt < s.first.virt + us(2)) __nanosleep(64);
  s.second = s.clock.pause();
  close_wall_boundary(s.second);
  assert(s.second.virt < target);
  signal(s.second_pause);
  wait_for(s.worker_saw_second);
  // Enough WALL time to repay the entire task, if the clock were running.
  delay_wall((target - s.second.virt) + cost + us(10));
  s.second_end = s.clock.read();
  assert(acquire(s.ring.reserved) == 0 && acquire(s.ring.ready) == 0);
  s.clock.resume();
  while (!acquire(s.ring.ready)) __nanosleep(64);
  assert(ld_relaxed_gpu_u64(s.ring.words) == item(0));
  s.consumed = s.clock.read();
}

void cuda_check(cudaError_t error, char const *call) {
  if (error == cudaSuccess) return;
  std::fprintf(stderr, "%s: %s\n", call, cudaGetErrorString(error));
  std::exit(1);
}
#define CUDA(call) cuda_check((call), #call)

void check(bool ok, char const *what) {
  if (ok) return;
  std::fprintf(stderr, "Replay failed: %s\n", what);
  std::exit(1);
}

void check_script(Script const &s, Window window, unsigned trial, unsigned cost) {
  check(s.observed_reserved == (window == Visible || window == BeforeReady) &&
        s.observed_ready == (window == Visible), "forced ring window");
  check(s.due_at_cutoff == (window != Future) &&
        s.waited_for_writer == (window == BeforeReserve || window == BeforeReady),
        "phase 1 waited exactly for due unreadable work");
  check(s.batch_count == (window == Future ? 3u : 2u) &&
        s.cursor == s.batch_count && s.ring.ready == s.batch_count, "retirement");
  std::printf("BOUNDARY %u %u %s %llu %llu %u %u\n", trial, cost, names[window],
              s.observed_reserved, s.observed_ready, s.due_at_cutoff, s.waited_for_writer);
  for (unsigned i = 0; i < s.batch_count; ++i) {
    auto const &b = s.batches[i];
    check(b.retired && b.worker == i % workers && b.count && b.count <= slots, "worker/descriptor");
    unsigned value = b.op == Upstream ? 23u : 0u;
    for (unsigned j = 0; j < b.count; ++j) {
      check(b.slot[j] < slots, "member slot");
      if (b.op == W13) value += b.slot[j] == 0 ? 11 : 23;
    }
    for (unsigned lane = 0; lane < lanes; ++lane)
      check(b.output[lane] == value + lane, "worker result after ring acquire");
    std::printf("TRACE %u %u %s %u %s %u {", trial, cost, names[window], i,
                b.op == W13 ? "W13" : "upstream", b.expert);
    for (unsigned j = 0; j < b.count; ++j) std::printf("%s%u", j ? "," : "", b.slot[j]);
    std::printf("} %u %llu %llu %llu\n", b.worker, b.issue, b.start, b.finish.target);
  }
}

void check_live(Live const &s, unsigned trial, unsigned cost, bool partial) {
  Time service = s.end_wall - s.start.wall;
  Time target = s.stamp.target;
  check(service > 0 && target == s.start.virt + service, "measured duration");
  check(s.v_after_work == s.first.virt && (partial ? s.start.virt < s.first.virt
                                                    : s.start.virt == s.first.virt),
        "work overlapped the intended portion of the first decision");
  check(s.second.virt > s.v_after_work && s.second.virt < target &&
        s.second.virt == s.v_during_second && s.second.virt == s.second_end.virt,
        "repayment stopped throughout second decision");
  check(s.second_end.wall - s.second.wall > target - s.second.virt &&
        s.publish.virt >= target && s.consumed.virt >= s.publish.virt &&
        s.ring.ready == 1, "repayment and completion visibility");
  for (unsigned lane = 0; lane < lanes; ++lane) {
    unsigned x = lane + 1;
    for (unsigned i = 0; i < arithmetic_steps; ++i) x = x * 1664525u + 1013904223u;
    check(s.output[lane] == x, "measured CUDA result");
  }
  std::printf("LIVE %u %u %s %llu %llu %llu %llu %llu %llu %llu %llu %llu %llu\n",
              trial, cost, partial ? "partial" : "full",
              s.start.virt, service, target, s.v_after_work, s.second.virt,
              s.second_end.virt, s.second_end.wall - s.second.wall, s.publish.virt,
              s.consumed.virt, s.publish.wall - s.start.wall);
}
} // namespace

int main() {
  cudaDeviceProp gpu{};
  CUDA(cudaGetDeviceProperties(&gpu, 0));
  int active = 0;
  CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, scripted, lanes, 0));
  check(gpu.cooperativeLaunch && active * gpu.multiProcessorCount >= 3,
        "three co-resident cooperative CTAs required");
  int driver = 0, runtime = 0;
  CUDA(cudaDriverGetVersion(&driver));
  CUDA(cudaRuntimeGetVersion(&runtime));
  std::printf("GPU %s sm_%d%d driver=%d runtime=%d; 1 controller + 2 workers, 32 lanes/CTA\n",
              gpu.name, gpu.major, gpu.minor, driver, runtime);
  Script *device = nullptr, *result = new Script;
  Live *timing = nullptr;
  CUDA(cudaMalloc(&device, sizeof(Script)));
  CUDA(cudaMalloc(&timing, sizeof(Live)));
  for (unsigned trial = 0; trial < 8; ++trial) {
    for (unsigned cost : {0u, 20u, 200u}) {
      Time cost_ns = us(cost);
      for (auto window : {Visible, BeforeReserve, BeforeReady, Future}) {
        CUDA(cudaMemset(device, 0, sizeof(Script)));
        void *args[] = {&device, &window, &cost_ns};
        CUDA(cudaLaunchCooperativeKernel((void *)scripted, 3, lanes, args));
        CUDA(cudaMemcpy(result, device, sizeof(Script), cudaMemcpyDeviceToHost));
        check_script(*result, window, trial, cost);
      }
      for (bool partial : {false, true}) {
        CUDA(cudaMemset(timing, 0, sizeof(Live)));
        void *args[] = {&timing, &cost_ns, &partial};
        CUDA(cudaLaunchCooperativeKernel((void *)live, 2, lanes, args));
        Live measured{};
        CUDA(cudaMemcpy(&measured, timing, sizeof(Live), cudaMemcpyDeviceToHost));
        check_live(measured, trial, cost, partial);
      }
    }
  }
  CUDA(cudaFree(timing));
  CUDA(cudaFree(device));
  delete result;
}
