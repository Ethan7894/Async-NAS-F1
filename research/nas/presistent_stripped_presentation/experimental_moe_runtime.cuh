#pragma once

// Worker adapters for expert projections and row operations.
#include "fixed_moe_adapter.cuh"
#include "fixed_row_adapter.cuh"
#include "experimental_moe_fifo.h"
#include <cstdlib>
#include <limits>

__device__ __forceinline__ unsigned long long experimental_moe_now() {
  unsigned long long now;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now) :: "memory");
  return now;
}

// A published queue word makes mutable descriptors and outputs visible. Keep
// both the GPU acquire and a compiler memory barrier in this experimental path;
// the existing baseline queue helpers remain unchanged.
__device__ __forceinline__ unsigned long long experimental_moe_acquire(
    unsigned long long *address) {
  unsigned long long value;
  asm volatile("ld.acquire.gpu.u64 %0, [%1];"
               : "=l"(value) : "l"(address) : "memory");
  return value;
}

__host__ __device__ __forceinline__ int experimental_moe_kind(TaskType type) {
  switch (type) {
    case TASK_MOE_SLOT_W13: return EXPERIMENTAL_BATCH_W13;
    case TASK_MOE_SLOT_W2: return EXPERIMENTAL_BATCH_W2;
    case TASK_LINEAR_QKV_HOPPER: return EXPERIMENTAL_BATCH_QKV;
    case TASK_LINEAR_WO_HOPPER: return EXPERIMENTAL_BATCH_WO;
    default: return -1;
  }
}

__device__ __forceinline__ bool experimental_moe_item(TaskId item) {
  return (static_cast<uint32_t>(item) & EXPERIMENTAL_MOE_ITEM_TAG) != 0u;
}

// All binned work items name a descriptor. The high word carries its sequence.
__device__ __forceinline__ uint32_t experimental_moe_batch_index(TaskId item) {
  return static_cast<uint32_t>(item) & ~EXPERIMENTAL_MOE_ITEM_TAG;
}

// ============================================================================
// Essentially just this
// return config.experimental_moe->batches[experimental_moe_batch_index(item)]; ==
// return config.experimental_moe->batches[static_cast<uint32_t>(item) & ~EXPERIMENTAL_MOE_ITEM_TAG];
// ============================================================================
//TODO 12/22: it seems like our system when using all binned operations moves away from using
// taskID, we simply do not use epoch|0|task index, we instead use batch sequence 1
// descriptor index. But that raises the concern that we lose compatibility and might first
// need to get more clarity on what I need to implement
__device__ __forceinline__ ExperimentalMoeBatch &experimental_moe_batch(
    ResidentRuntimeConfig const &config, TaskId item) {
  return config.experimental_moe->batches[experimental_moe_batch_index(item)];
}

// All pending metadata belongs to the scheduler. FIFO links track waiting
// members and immutable descriptors retain those selected for a worker.
// ============================================================================
// Updates/advances Slot Metadata and Appends Rows/Entries to Bins
// ============================================================================
__device__ __forceinline__ void experimental_moe_ready(
    ResidentRuntimeConfig const &config, DataId data, uint32_t epoch, unsigned long long decision_now,
    int &next_worker, size_t *worker_positions) {
  TaskId task = config.data_to_task_id[data];
  ExperimentalMoeState &state = *config.experimental_moe;
  int32_t op_id = state.data_to_op_id[data];

  //the path for non binned tasks, we just enqueue to worker
  if (op_id < 0 || !state.operators[op_id].enabled) {
    // Marked QKV/W_O nodes retain ordinary dense CUDA bodies. Disabling a bin
    // changes physical dispatch only; the native dependencies remain identical.
    enqueue_worker_item(config, next_worker, &worker_positions[next_worker],
                        compute_task_id(epoch, task));
    next_worker = (next_worker + 1) % config.num_workers;
    return;
  }
  uint32_t slot = config.data_slot_ids[data];
  // A decode pass uses one row. Full prefill uses the chunk capacity.
  uint32_t const active_rows = request_slot_active_rows(config, slot);
  auto const &op = state.operators[op_id];
  bool moe = experimental_moe_is_expert_projection(op.kind);
  uint32_t const member_rows = experimental_moe_member_rows(op.kind, active_rows);
  // One unfinished batched logical operation owns this slot.
  // pending.remaining_members counts token/branch members and needs
  // no worker atomics. Dense contributes one member per token, MoE contributes
  // top-k per token, and attention contributes one per KV head for the chunk.
  auto &pending = state.pending[slot];
  // TODO 12/22: Review the temporary storage for decode. We only need
  // token-to-expert ranks for MoE. Attention can have more heads than top-k.
  uint32_t experts[EXPERIMENTAL_MOE_CHUNK_ROWS][EXPERIMENTAL_MOE_TOP_K];
  if (moe) {
    for (uint32_t token = 0; token < member_rows; ++token) {
      // Each token has its own one-based ranks. Assume every branch occurs exactly
      // once; all tokens still belong to this single logical DataId/epoch.
      // TODO: Expose selected_experts[S*P,R] from top-k to avoid scanning E
      // experts here. That changes routing transport, not this completion join.
      uint32_t token_row = slot * EXPERIMENTAL_MOE_CHUNK_ROWS + token;
      for (uint32_t expert = 0; expert < op.num_experts; ++expert) {
        int rank = op.routing[token_row * op.num_experts + expert];
        if (rank > 0) experts[token][rank - 1] = expert;
      }
    }
  }

  // Establish the full logical join before
  // publishing any member. A descriptor may retire while other members run.
  uint32_t const members = member_rows * op.num_branches;
// ----------------------------------------------------------------------------
// begin of:  copies data into pending slot state, and appends rows/entries inside the slot to bins
// ----------------------------------------------------------------------------
  pending = {members, data, epoch, static_cast<uint32_t>(op_id), decision_now};
  for (uint32_t token = 0; token < member_rows; ++token) {
    for (uint32_t branch = 0; branch < op.num_branches; ++branch) {
      // Non-MoE rows still need a FIFO key. All heads of this attention
      // operation use expert zero with token zero as the chunk base.
      uint32_t expert = moe ? experts[token][branch] : 0u;
      // Rows admitted in one decision have the same age. FIFO order breaks
      // ties between members of the same bin.
      uint32_t key = uint32_t(op_id) * EXPERIMENTAL_MOE_EXPERTS + expert;
      uint32_t member = experimental_moe_member_index(slot, token, branch);
      require_request_slot_invariant(
          experimental_moe_fifo_append(state.fifo, key, member, decision_now,
                                       op.threshold, op.timeout_ns));
      //TODO: verify what is is, it is not the first time I got confused by it
      // All members share logical readiness. Physical completion order is free.
    }
  }
// ----------------------------------------------------------------------------
// end of:  copies data into pending slot state, and appends rows/entries inside the slot to bins
// ----------------------------------------------------------------------------
}

// Scalar version of the scheduler's logical completion path. Batch members and
// ordinary tasks use exactly this function; it contains no block-wide barrier.
// ============================================================================
// Checks all sucessors of dataID that got completion and see if all dpendencies arrived.
// Calls experimental_moe_ready to enqueue sucessor data IDs to bins if all dependies met
// ============================================================================
__device__ __forceinline__ void experimental_moe_complete_logical(
    ResidentRuntimeConfig const &config, DataId data, uint32_t epoch, unsigned long long decision_now,
    int &next_worker, size_t *worker_positions) {
  DataId begin = config.data_edge_offsets[data];
  DataId end = config.data_edge_offsets[data + 1];
  if (begin == end) {
    report_terminal_data_completion(config, data, epoch);
    return;
  }
  for (DataId edge = begin; edge < end; edge++) {
    DataId successor = config.data_edge_targets[edge];
    unsigned int remaining = atomicSub(
        &config.data_pending_predecessor_counts[successor], 1u);
    if (remaining == 1u) {
      experimental_moe_ready(config, successor, epoch, decision_now, next_worker,
                             worker_positions);
    }
  }
}

// ============================================================================
// 1. Gets avalible batch descriptor from pool, which lives inside state.batches[free_batch]
// 2. Selects eligible operators from the pending bins
// 3. copies data from rows in the bins to the batch descriptor, which lives inside state.batches[free_batch]
// 4. removes the selected rows from the bins an
// ============================================================================
__device__ __forceinline__ int experimental_moe_prepare_batch(
    ResidentRuntimeConfig const &config, unsigned long long decision_now,
    unsigned long long &next_bin_deadline) {
  ExperimentalMoeState &state = *config.experimental_moe;
  //looks for a free batch descriptor
  int free_batch = -1;
  for (uint32_t b = 0; b < EXPERIMENTAL_MOE_POOL; b++) {
    if (state.batches[b].live == 0u) { free_batch = b; break; }
  }
  if (free_batch < 0) {
    // Outstanding descriptors can only be freed by a later completion.
    next_bin_deadline = EXPERIMENTAL_MOE_NO_DEADLINE;
    return -1;
  }

  auto selected = experimental_moe_select_fifo(state.pending, state.operators, state.fifo, decision_now,
      &next_bin_deadline);
  if (selected.op_id < 0) {
    return -1; //either all bins emptry or no eligible bins found
  }
  auto const &op = state.operators[selected.op_id];

  auto &batch = state.batches[free_batch];
  batch.sequence = ++state.next_sequence; //increments batch id
  // This generation starts with an unknown finish. The worker first sees it
  // after the phase-3 queue release.
  state.finish_stamps[free_batch].reset();
  batch.op_id = selected.op_id;
  batch.expert = selected.expert;
  batch.count = selected.count;

  // Capture each (slot,token,branch) until its descriptor retires. Branches of
  // one token share an input but have distinct outputs; different tokens also
  // have distinct inputs. Leftovers retain their original age.
  for (uint32_t j = 0; j < batch.count; j++) {
    uint32_t slot = selected.slots[j], token = selected.tokens[j];
    uint32_t branch = selected.branches[j];
    auto const &row = state.pending[slot];
    batch.members[j] = {slot, token, branch, row.data_id, row.epoch};
    uint32_t token_row = slot * EXPERIMENTAL_MOE_CHUNK_ROWS + token; //TODO
    uint32_t branch_row = token_row * EXPERIMENTAL_MOE_TOP_K + branch;
    batch.input_rows[j] = op.kind == EXPERIMENTAL_BATCH_W2 ? branch_row : token_row;
    batch.output_rows[j] = experimental_moe_is_expert_projection(op.kind) ? branch_row : token_row;
  }

  //TODO 12/22 we are first copying the data from the previous op(need to figure out where this comes from) to pending, then from pending to batch, then from batch to worker??? This is abit redundant architecturally
  // The descriptor copies row IDs and epochs only. Activations stay in place.
  batch.live = 1u;
  require_request_slot_invariant(
      experimental_moe_fifo_commit(state.fifo, state.pending, selected)); //Removes the selected members from the FIFO
  //TODO 12/22 get to the bottom of what occupancy means?
  // In the full build, that probe moves these rows from pending to in flight.

  return free_batch;
}

// ============================================================================
// 1. puts taskID to worker queue
// ============================================================================
__device__ __forceinline__ void experimental_moe_publish_batch(
    ResidentRuntimeConfig const &config, uint32_t index, uint32_t worker,
    size_t *worker_positions) {
  auto const &state = *config.experimental_moe;
  auto const &batch = state.batches[index];
  // One controller owns these bounded queues. Release makes the descriptor,
  // including its sequence and captured members, visible to its worker.
  TaskId work = compute_task_id(batch.sequence, EXPERIMENTAL_MOE_ITEM_TAG | index);
  size_t position = worker_positions[worker]++;
  st_relaxed_gpu_u64(&config.worker_queues[worker][position % config.per_worker_queue_len], work);
  __threadfence();
  atom_add_release_gpu_u64(&config.worker_queue_last_ready_task_id[worker], 1);
}

// ============================================================================
// 1. waits until a worker queue has a ready task
// 2. loads the task descriptor from the all_tasks array (state.batches[descriptor_index])
// 3. logs virtual time
// 4. switch of op.kind and a bunch of kernels
// 5. logs virtual time and waits, then publishes completion
// ============================================================================
__device__ __forceinline__ void execute_worker_experimental_moe(
    ResidentRuntimeConfig config) {
  // Loading one item at a time keeps tagged batch descriptors out of the old
  // TaskDesc prefetch path.
  __shared__ TaskId item;
  __shared__ TaskDesc task;
  unsigned long long cursor = 0u;
  int worker = blockIdx.x;
  while (true) {
    if (threadIdx.x == 0) {
      while (experimental_moe_acquire(&config.worker_queue_last_ready_task_id[worker]) <= cursor)
        __nanosleep(10);
      item = ld_relaxed_gpu_u64(&config.worker_queues[worker]
          [cursor % config.per_worker_queue_len]);
      if (!experimental_moe_item(item)) {
        uint32_t index = get_task_position_index(item);
        task = config.all_tasks[index];
      }
    }
    __syncthreads();
    if (experimental_moe_item(item)) {
      auto &batch = experimental_moe_batch(config, item);
      auto const &op = config.experimental_moe->operators[batch.op_id];
      nas_virtual_time::Sample service_start;
      // The following barrier holds all lanes until the leader samples the
      // clock. The measured interval includes execution through the final CTA barrier.
      if (threadIdx.x == 0) service_start = config.experimental_moe->virtual_clock.read();
      __syncthreads();
      // Native bindings were checked against these compiled dimensions before
      // launch. The operation record selects tensors; kind selects CUDA code.
      switch (op.kind) {
        case EXPERIMENTAL_BATCH_W13:
          nas_moe_probe::moe_linear<true, EXPERIMENTAL_MOE_H, EXPERIMENTAL_MOE_I>(
              op.weight_map, op.input, batch.expert,
              op.output, batch.input_rows, batch.count, batch.output_rows);
          break;
        case EXPERIMENTAL_BATCH_W2:
          nas_moe_probe::moe_linear<false, EXPERIMENTAL_MOE_H, EXPERIMENTAL_MOE_I>(
              op.weight_map, op.input, batch.expert,
              op.output, batch.input_rows, batch.count, batch.output_rows);
          break;
        case EXPERIMENTAL_BATCH_QKV:
          nas_moe_probe::dense_linear<EXPERIMENTAL_DENSE_QKV_K, EXPERIMENTAL_DENSE_QKV_N>(
              op.weight_map, op.input, batch.expert,
              op.output, batch.input_rows, batch.count, batch.output_rows);
          break;
        case EXPERIMENTAL_BATCH_WO:
          nas_moe_probe::dense_linear<EXPERIMENTAL_DENSE_WO_K, EXPERIMENTAL_DENSE_WO_N>(
              op.weight_map, op.input, batch.expert,
              op.output, batch.input_rows, batch.count, batch.output_rows);
          break;
        case EXPERIMENTAL_BATCH_NORM:
          nas_row::rmsnorm<EXPERIMENTAL_MOE_H>(op.input, op.norm_weight, op.output,
              batch.input_rows, batch.output_rows, batch.count, op.epsilon);
          break;
        case EXPERIMENTAL_BATCH_TOPK:
          nas_row::topk<EXPERIMENTAL_MOE_EXPERTS, EXPERIMENTAL_MOE_TOP_K>(
              op.input, op.topk_weights, op.expert_ranks,
              batch.input_rows, batch.output_rows, batch.count);
          break;
        case EXPERIMENTAL_BATCH_EMBEDDING:
          nas_row::embedding<EXPERIMENTAL_MOE_H>(op.token_ids, op.embedding_table,
              op.output, batch.input_rows, batch.output_rows, batch.count);
          break;
        case EXPERIMENTAL_BATCH_ADD:
          nas_row::add<EXPERIMENTAL_MOE_H>(op.input, op.second_input, op.output,
              batch.input_rows, batch.output_rows, batch.count);
          break;
        case EXPERIMENTAL_BATCH_SILU:
          nas_row::silu<EXPERIMENTAL_MOE_I, EXPERIMENTAL_MOE_TOP_K>(
              op.input, op.output, batch.input_rows, batch.output_rows, batch.count);
          break;
        case EXPERIMENTAL_BATCH_WEIGHTED_SUM:
          nas_row::weighted_sum<EXPERIMENTAL_MOE_H, EXPERIMENTAL_MOE_TOP_K>(
              op.input, op.routing_weights, op.output,
              batch.input_rows, batch.output_rows, batch.count);
          break;
        case EXPERIMENTAL_BATCH_ROUTER:
          nas_moe_probe::dense_linear<EXPERIMENTAL_MOE_H, EXPERIMENTAL_MOE_EXPERTS>(
              op.weight_map, op.input, batch.expert,
              op.output, batch.input_rows, batch.count, batch.output_rows);
          break;
        case EXPERIMENTAL_BATCH_LM_HEAD:
          nas_moe_probe::dense_linear<EXPERIMENTAL_DENSE_LM_K, EXPERIMENTAL_DENSE_LM_N>(
              op.weight_map, op.input, batch.expert,
              op.output, batch.input_rows, batch.count, batch.output_rows);
          break;
        case EXPERIMENTAL_BATCH_ARGMAX:
          for (uint32_t m = 0; m < batch.count; ++m) {
            auto const &member = batch.members[m];
            // Every token retires normally. Only the last active token needs
            // to write the next ID. Rows stay fixed until retirement, so all
            // CTA threads take the same branch before touching any logits.
            uint32_t rows = request_slot_active_rows(config, member.slot);
            if (member.token + 1 != rows) continue;
            TaskId task_id = config.data_to_task_id[member.data_id];
            _execute_task(&config.all_tasks[task_id], config);
            __syncthreads();  // Finish reading reduction scratch before the next slot reuses it.
          }
          break;
        case EXPERIMENTAL_BATCH_ATTENTION:
          // Each call uses one slot's private cache and all its active tokens
          // for this KV head. All threads run the same calls in FIFO order.
          for (uint32_t m = 0; m < batch.count; ++m) {
            if (threadIdx.x == 0) {
              auto const &member = batch.members[m];
              task = config.all_tasks[config.data_to_task_id[member.data_id]];
              task.task_metadata.kv_idx = 0x8000u | member.branch;
            }
            __syncthreads();  // Publish this member's TaskDesc to the CTA.
            _execute_task(&task, config);
            __syncthreads();  // Finish the head before reusing task and scratch.
          }
          break;
      }
      __syncthreads();
      if (threadIdx.x == 0) {
        auto &stamp = config.experimental_moe->finish_stamps[experimental_moe_batch_index(item)];
        stamp.finish_measured(service_start);
        auto &clock = config.experimental_moe->virtual_clock;
        auto target = stamp.target;
        while (!clock.target_reached(target)) __nanosleep(64);
        // Completion publication releases the worker's last access to this
        // generation; its slot in the descriptor pool may then be reused.
        publish_completion_item(config, 0, static_cast<uint32_t>(item),
                                static_cast<uint32_t>(item >> 32));
      }
    } else {
      if (task.task_type == TASK_TERMINATE) return;
      DataId data = config.task_to_data_id[get_task_position_index(item)];
      uint32_t epoch = get_task_iteration_num(item);
      _execute_task(&task, config);
      __syncthreads();
      if (threadIdx.x == 0) {
        publish_completion_item(config, 0, data, epoch);
      }
    }
    __syncthreads();
    cursor++;
  }
}

// The finish stamp says which batches are due. The acquired ring item hands
// off their outputs. Workers can publish while the clock is frozen here.
// ============================================================================
// 1. scans all descriptors inside state.batches to see which of them are finished.
//.   for the finished ones we look at the finish timestamp. If finish <= cutoff.virt
//.   then we increment due_count
// 2. for each due_count we wait until the completion queue has a ready item
// ============================================================================
__device__ __forceinline__ uint32_t experimental_moe_collect_due(
    ResidentRuntimeConfig const &config, nas_virtual_time::Sample cutoff,
    unsigned long long &completion_cursor) {
  auto &state = *config.experimental_moe;
  nas_virtual_time::close_wall_boundary(cutoff);  // Once for the whole scan.
  uint32_t due_count = 0;
  for (uint32_t index = 0; index < EXPERIMENTAL_MOE_POOL; ++index) {
    if (!state.batches[index].live) continue;
    auto finish = state.finish_stamps[index].read();
    if (finish != nas_virtual_time::unknown && finish <= cutoff.virt) ++due_count;
  }

  for (uint32_t received = 0; received < due_count; ++received) {
    while (completion_cursor >= experimental_moe_acquire(
               config.completion_queue_last_ready_data_id)) {
      __nanosleep(64);
    }
    CompletionItem item = ld_relaxed_gpu_u64(&config.completion_queues[0]
        [completion_cursor++ % config.per_completion_queue_len]);
    uint32_t index = experimental_moe_batch_index(item);
    uint32_t sequence = get_completion_iteration_num(item);
    auto finish = state.finish_stamps[index].target;

    // Read the ring in publication order, retire in (finish, sequence) order.
    // The list is bounded by the descriptor pool (16 in the offline run).
    uint32_t pos = received;
    while (pos > 0) {
      auto previous = state.due_items[pos - 1]; //TODO 12/22: we might not need to read ring in publication order
      auto previous_finish = state.finish_stamps[experimental_moe_batch_index(previous)].target;
      if (previous_finish < finish ||
          (previous_finish == finish && get_completion_iteration_num(previous) < sequence)) {
        break;
      }
      state.due_items[pos] = previous;
      --pos;
    }
    state.due_items[pos] = item;
  }
  return due_count;
}

enum class SchedulerWake { idle, completion, control, deadline, host };

// Observe readiness only. Phase 1 takes its own completion snapshot and owns
// every dequeue, retirement, slot transition and FIFO append.
// ============================================================================
// Decides if we need to wake scheduler, returns idle if not
// ============================================================================
__device__ __forceinline__ SchedulerWake experimental_moe_wake_reason(
    ResidentRuntimeConfig const &config, unsigned long long completion_cursor,
    unsigned long long event_cursor, unsigned long long next_bin_deadline
#if defined(MODE_ONLINE_PINNED)
    , OnlineIdleState *online
#endif
    ) {
  if (completion_cursor < experimental_moe_acquire(config.completion_queue_last_ready_data_id))
    return SchedulerWake::completion;
  if (event_cursor < experimental_moe_acquire(config.sched_queue_last_ready_event_id))
    return SchedulerWake::control;

  bool need_clock = next_bin_deadline != EXPERIMENTAL_MOE_NO_DEADLINE;
#if defined(MODE_ONLINE_PINNED)
  need_clock |= online && online->retry_armed();
#endif
  auto now = need_clock ? config.experimental_moe->virtual_clock.read().virt : 0ULL;
  if (next_bin_deadline != EXPERIMENTAL_MOE_NO_DEADLINE && now >= next_bin_deadline)
    return SchedulerWake::deadline;
#if defined(MODE_ONLINE_PINNED)
  if (online && online_progress_possible(config, *online, now))
    return SchedulerWake::host;
#endif
  return SchedulerWake::idle;
}

__device__ __forceinline__ void execute_scheduler_experimental_moe(
    ResidentRuntimeConfig config) {
  if (threadIdx.x != 0) return;
  size_t worker_positions[MAX_WORKER_PER_SCHEDULER] = {};
  unsigned long long completion_cursor = 0u, event_cursor = 0u;
  unsigned long long next_bin_deadline = EXPERIMENTAL_MOE_NO_DEADLINE;
  int next_worker = 0;
  unsigned long long decision = 0;
#if defined(MODE_ONLINE_PINNED)
  bool online_stopping = false; // Publish shutdown once, then consume it normally.
  OnlineIdleState *watch_host = nullptr; // FIFO bootstrap enables the idle host probe.
  OnlineIdleState online_idle{};
#endif
  while (true) {

// ----------------------------------------------------------------------------
//polling if we need to wake scheduler
    auto wake = experimental_moe_wake_reason(config, completion_cursor, event_cursor,
        next_bin_deadline
#if defined(MODE_ONLINE_PINNED)
        , online_stopping ? nullptr : watch_host
#endif
        );
    if (wake == SchedulerWake::idle) {
      __nanosleep(10);
      continue;
    }
// ----------------------------------------------------------------------------

// ----------------------------------------------------------------------------
    // Phase 1:
    // 1. gather all completions items and add the continueation to bins
    // 2. if end of epoch then we enquene to event queue instead

    // Stop the clock, then account for every completion due on or before
    // this cutoff, including a worker still publishing at a bin's deadline.
    auto &clock = config.experimental_moe->virtual_clock;
    auto cutoff = (++decision == 1) ? clock.bootstrap() : clock.pause(); //checks if we are making the first ever decision where we must zero the clock
    auto const decision_now = cutoff.virt;
    bool progress = false;
    auto completion_count = experimental_moe_collect_due(config, cutoff, completion_cursor);
    for (unsigned long long i = 0; i < completion_count; ++i) {
      CompletionItem item = config.experimental_moe->due_items[i];
      bool batch_completion = experimental_moe_item(item);
      if (batch_completion) {
        auto &batch = experimental_moe_batch(config, item);
        auto &state = *config.experimental_moe;
        for (uint32_t m = 0; m < batch.count; ++m) {
          auto const &member = batch.members[m];
          // Need this because 1 dataID assigned for all experts in Top-k, and the whole chunk has 1 dataID
          // TODO 12/22: should we break this into multiple dataIDs for each expert and for every token in chunk
          // attention might still need 1 dataID for whole chunk tho.
          // Only this scheduler owns the counter, so no atomic is needed.
          uint32_t remaining = --state.pending[member.slot].remaining_members;
          if (remaining != 0u) continue;
          experimental_moe_complete_logical(config, member.data_id, member.epoch, decision_now,
                                            next_worker, worker_positions);
        }
        // The single worker completion covers every member in this descriptor.
        // A slot can still have heads in another descriptor; its own join above
        // guards W_O while this pool entry becomes available immediately.
        batch.live = 0u;
      } else {
        experimental_moe_complete_logical(
            config, get_completion_data_id(item), get_completion_iteration_num(item), decision_now,
            next_worker, worker_positions);
      }
      progress = true;
    }

// ----------------------------------------------------------------------------

// ----------------------------------------------------------------------------
// phase 1.5: process all contol events (ex. end of epoch)
// 1. pop control events from the control queue if there is one
// 2. if termination event then we enqueue to worker queue and return
// 3. if end of epoch event then call handle_slot_restart_event
#if defined(MODE_ONLINE_PINNED)
    bool online_polled = false;
#endif
    while (true) {
      bool control_ready = event_cursor <
          experimental_moe_acquire(&config.sched_queue_last_ready_event_id[0]);
      if (!control_ready) {
#if defined(MODE_ONLINE_PINNED)
        // Poll once even if every slot is idle. Admission may post new controls.
        if (!online_polled) {
          online_polled = true;
          if (poll_online_requests(config, online_stopping, watch_host)) {
            progress = true;
            continue;
          }
        }
#endif
        break;
      }
      EventId event = ld_relaxed_gpu_u64(&config.sched_queues[0]
          [event_cursor++ % config.per_sched_queue_len]);
      if (event == 0u) {
        for (int worker = 0; worker < config.num_workers; worker++)
          enqueue_worker_item(config, worker, &worker_positions[worker], 0u);
        clock.resume();
        return;
      }
      require_request_slot_invariant(handle_slot_restart_event(
          config, event, 0, 0, config.num_workers, worker_positions, decision_now));
#if defined(MODE_ONLINE_PINNED)
      if (event == static_cast<EventId>(config.end_event_index)) watch_host = &online_idle;
#endif
      progress = true;
    }
// ----------------------------------------------------------------------------

// ----------------------------------------------------------------------------
    // Phase 2: Read bins and choose what to dispatch
    auto &state = *config.experimental_moe;
    uint32_t prepared_count = 0;
    while (true) {
      int index = experimental_moe_prepare_batch(
          config, decision_now, next_bin_deadline);
      if (index < 0) break;
      state.prepared_indices[prepared_count++] = static_cast<uint32_t>(index);
    }
// ----------------------------------------------------------------------------

// ----------------------------------------------------------------------------
    // Phase 3. Publish in selection order. A worker may receive several items.
    for (uint32_t i = 0; i < prepared_count; ++i) {
      uint32_t index = state.prepared_indices[i];
      experimental_moe_publish_batch(config, index, next_worker, worker_positions);
      next_worker = (next_worker + 1) % config.num_workers;
    }
// ----------------------------------------------------------------------------
    clock.resume();
    progress = progress || prepared_count != 0;
    if (!progress) {
      __nanosleep(10);
    }
  }
}
