/* Bounded live-arrival serving for the single resident controller. */
#pragma once

#if defined(MODE_ONLINE_PINNED)
#ifndef NAS_RESIDENT_ONLINE_MAX_REQUESTS
#error "Resident online mode requires a finite NAS_RESIDENT_ONLINE_MAX_REQUESTS budget"
#endif

// Reuse native MPK's pinned request ring and system-scope acquire/release
// handshake. The host may submit while workers execute other slots. This
// function never waits: a missing request simply leaves this slot inactive.
__device__ __forceinline__ bool
try_admit_online_request(ResidentRuntimeConfig const &config, uint32_t slot) {
  int head = *config.gpu_req_head;
  int index = head % MPK_PINNED_RING_CAPACITY;
  if (ld_acquire_sys_i32(&config.pinned_req_ready[index]) == 0) return false;

  int request = *config.decode_next_request; // Unique session history row.
  int rid = config.pinned_req_request_id[index]; // Host-visible request ID.
  int length = config.pinned_req_prompt_len[index];
  require_request_slot_invariant(request >= 0 &&
      request < NAS_RESIDENT_ONLINE_MAX_REQUESTS &&
      request < config.num_decode_requests && rid >= 0 &&
      length > 0 && length < 64 &&
      config.pinned_req_initial_step[index] == 0 &&
      config.request_rids[slot] == -1);

  // Future online inputs are writable staging allocations, unlike offline
  // preloaded inputs. They retain the same ContextIO addressing after copy.
  // prompt points to this internal request's ContextIO row of 64 token IDs.
  // Preparation reads it across later prefill chunks after the inbox is reused.
  // The internal request index is distinct from the host rid and reusable slot.
  auto *prompt = const_cast<int64_t *>(
      static_cast<int64_t const *>(config.context_inputs)) + size_t(request) * 64;
  // history is the slot-indexed output row read by the native host interface.
  // It starts with the prompt; save_online_prediction appends generated IDs.
  auto *history = config.tokens + size_t(slot) * 64;
  // length counts prompt tokens; token is the zero-based position within it.
  for (int token = 0; token < length; ++token) {
    // index selects an incoming ring entry, independent of request/slot IDs.
    // Each entry has an inbox row of 64 int64 token IDs written by the CPU.
    int64_t id = config.pinned_inbox_tokens[size_t(index) * 64 + token];
    // id selects an embedding-table row; online_vocab_size bounds valid IDs.
    require_request_slot_invariant(id >= 0 && id < config.online_vocab_size);
    // Keep the input for subsequent prefill passes.
    prompt[token] = id;
    // Keep the prompt alongside generated tokens for the host-facing result.
    history[token] = id;
  }
  // Both copies finish before pinned_req_ready is cleared below: that release
  // lets the CPU overwrite this inbox while the admitted request is running.
  const_cast<int32_t *>(config.decode_prompt_lengths)[request] = length;
  config.decode_generated_lengths[request] = 0;
  config.decode_slot_request_ids[slot] = request;
#ifdef NAS_LATENCY_PROBE
  nas_probe::admit(request, slot);
  // Preserve the external request ID when concurrent host arrivals are reordered.
  nas_probe::buffer(nas_probe::ADMISSIONS)[size_t(request) * 4 + 3] = rid;
#endif
  config.request_rids[slot] = rid;
  config.request_ids[slot] = request * 64;
  config.slot_token_position[slot] = 0;
  config.slot_chunk_rows[slot] = 0;
  config.online_output_state[slot] = 0;
  config.step[slot] = length - 1;
  *config.decode_next_request = request + 1;

  // Output row ownership becomes visible only after the prompt copy. Clearing
  // request-ready lets the host reuse the inbox without racing that copy.
  st_release_sys_i32(&config.pinned_step[slot], length - 1);
  st_release_sys_i32(&config.pinned_rid_at_row[slot], rid);
  st_release_sys_i32(&config.pinned_req_ready[index], 0);
  *config.gpu_req_head = head + 1;
  return true;
}

// Native clients read one stable [prompt, predictions] token row. A prediction
// at position 63 fills that row; it is saved but never fed back into attention.
__device__ __forceinline__ bool
save_online_prediction(ResidentRuntimeConfig const &config, uint32_t slot,
                       int position, int64_t predicted) {
  require_request_slot_invariant(position >= 0 && position < 64);
  config.tokens[size_t(slot) * 64 + position] = predicted;
  config.step[slot] = position;
  st_release_sys_i32(&config.pinned_step[slot], position);
  bool finished = predicted == config.eos_token_id || position == 63;
  if (finished) config.online_output_state[slot] = 1;
  return finished;
}

// A full host completion ring must not block the controller: unrelated slots
// may still need it to retire work. Retry this small publication on later polls.
__device__ __forceinline__ bool
publish_online_completion(ResidentRuntimeConfig const &config, uint32_t slot) {
  require_request_slot_invariant(config.online_output_state[slot] == 1);
  int tail = *config.gpu_comp_tail;
  int index = tail % MPK_PINNED_RING_CAPACITY;
  if (ld_acquire_sys_i32(&config.pinned_comp_ready[index]) != 0) return false;
  config.pinned_comp_request_id[index] = config.request_rids[slot];
  config.pinned_comp_buffer_row[index] = static_cast<int32_t>(slot);
  config.pinned_comp_final_step[index] = config.step[slot];
  st_release_sys_i32(&config.pinned_comp_ready[index], 1);
  *config.gpu_comp_tail = tail + 1;
  config.online_output_state[slot] = 2;
  return true;
}
#endif
