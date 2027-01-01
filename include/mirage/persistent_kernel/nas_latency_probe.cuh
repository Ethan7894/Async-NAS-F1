#pragma once
// Measurement only. Nothing is compiled unless the isolated launcher opts in.
// All timestamps use the GPU-global nanosecond timer, not an SM cycle counter.
// The host reads these buffers only after torch.cuda.synchronize(). Existing
// queue release/acquire operations publish worker records to the controller.
#if defined(NAS_DISPATCH_BREAKDOWN_DIAGNOSTIC_ONLY) && !defined(NAS_LATENCY_DIAGNOSTIC_ONLY)
#error "Dispatch breakdown requires the diagnostic probe buffers"
#endif
#if defined(NAS_SELECTOR_BREAKDOWN_DIAGNOSTIC_ONLY) && !defined(NAS_DISPATCH_BREAKDOWN_DIAGNOSTIC_ONLY)
#error "Selector breakdown requires the dispatch diagnostic buffers"
#endif
#ifdef NAS_LATENCY_PROBE_DIAGNOSTIC_ONLY
namespace nas_probe {
using Word = unsigned long long;
enum Buffer { HEADER, ADMISSIONS, PASSES, TOKENS, WORKER_COUNTS, WORKER_RECORDS,
              DATA_RECORDS, DATA_ENQUEUE, BATCH_RECORDS, BATCH_ENQUEUE, SCHEDULER, DISPATCH,
              SELECTOR_PHASES, SELECTOR_STATS, MEMBERSHIP };
__device__ __forceinline__ Word clock_DIAGNOSTIC_ONLY() {
  Word value_DIAGNOSTIC_ONLY;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(value_DIAGNOSTIC_ONLY)::"memory");
  return value_DIAGNOSTIC_ONLY;
}
__device__ __forceinline__ Word *buffer_DIAGNOSTIC_ONLY(Buffer index_DIAGNOSTIC_ONLY) {
  auto *addresses_DIAGNOSTIC_ONLY = reinterpret_cast<Word const *>(NAS_LATENCY_ADDRESS_DIAGNOSTIC_ONLY);
  return reinterpret_cast<Word *>(addresses_DIAGNOSTIC_ONLY[index_DIAGNOSTIC_ONLY]);
}
__device__ __forceinline__ void start_DIAGNOSTIC_ONLY() {
  buffer_DIAGNOSTIC_ONLY(HEADER)[0] = clock_DIAGNOSTIC_ONLY();
}
__device__ __forceinline__ void finish_DIAGNOSTIC_ONLY() {
  buffer_DIAGNOSTIC_ONLY(HEADER)[1] = clock_DIAGNOSTIC_ONLY();
}
__device__ __forceinline__ void admit_DIAGNOSTIC_ONLY(int request, int slot) {
  Word *record_DIAGNOSTIC_ONLY = buffer_DIAGNOSTIC_ONLY(ADMISSIONS) + request * 4;
  record_DIAGNOSTIC_ONLY[0] = clock_DIAGNOSTIC_ONLY();
  record_DIAGNOSTIC_ONLY[1] = slot;
  record_DIAGNOSTIC_ONLY[2]++;
}
__device__ __forceinline__ void begin_pass_DIAGNOSTIC_ONLY(
    int pass, int slot, Word epoch, int rows, int64_t const *input) {
  Word *record_DIAGNOSTIC_ONLY = buffer_DIAGNOSTIC_ONLY(PASSES) + pass * 16;
  record_DIAGNOSTIC_ONLY[0] = clock_DIAGNOSTIC_ONLY();
  record_DIAGNOSTIC_ONLY[2] = slot;
  record_DIAGNOSTIC_ONLY[3] = epoch;
  record_DIAGNOSTIC_ONLY[4] = rows;
  // Four scalar IDs suffice for this unchanged P=4 workload. These small
  // captures verify feedback without copying intermediate activation vectors.
  for (int i_DIAGNOSTIC_ONLY = 0; i_DIAGNOSTIC_ONLY < NAS_LATENCY_CHUNK_ROWS_DIAGNOSTIC_ONLY;
      ++i_DIAGNOSTIC_ONLY)
    record_DIAGNOSTIC_ONLY[6 + i_DIAGNOSTIC_ONLY] = input[i_DIAGNOSTIC_ONLY];
  record_DIAGNOSTIC_ONLY[10]++;
}
__device__ __forceinline__ void end_pass_DIAGNOSTIC_ONLY(int pass, int64_t predicted) {
  Word *record_DIAGNOSTIC_ONLY = buffer_DIAGNOSTIC_ONLY(PASSES) + pass * 16;
  record_DIAGNOSTIC_ONLY[1] = clock_DIAGNOSTIC_ONLY();
  record_DIAGNOSTIC_ONLY[5] = predicted;
  record_DIAGNOSTIC_ONLY[11]++;
}
__device__ __forceinline__ void token_DIAGNOSTIC_ONLY(
    int output, int slot, Word epoch, int64_t value_DIAGNOSTIC_ONLY) {
  Word *record_DIAGNOSTIC_ONLY = buffer_DIAGNOSTIC_ONLY(TOKENS) + output * 4;
  record_DIAGNOSTIC_ONLY[0] = clock_DIAGNOSTIC_ONLY();
  record_DIAGNOSTIC_ONLY[1] = value_DIAGNOSTIC_ONLY;
  record_DIAGNOSTIC_ONLY[2] = slot;
  record_DIAGNOSTIC_ONLY[3] = epoch;
}

#ifdef NAS_LATENCY_DIAGNOSTIC_ONLY
// Each worker owns its append cursor. The controller only fills fields 3/4 of
// a completed record after acquiring the normal completion queue publication.
// A per-DataId/pool lookup is safe because the next use cannot begin before
// the previous completion retires. No new synchronization is introduced.
__device__ __forceinline__ void task_DIAGNOSTIC_ONLY(
    int worker, Word begin, Word end, bool batch, Word id, Word epoch,
    Word rows, Word prefill_rows, Word experts, Word slot, Word request,
    Word position, Word expert, Word lookup) {
  Word *header_DIAGNOSTIC_ONLY = buffer_DIAGNOSTIC_ONLY(WORKER_COUNTS) + worker * 2;
  Word index_DIAGNOSTIC_ONLY = header_DIAGNOSTIC_ONLY[0]++;
  Word *records_DIAGNOSTIC_ONLY = buffer_DIAGNOSTIC_ONLY(batch ? BATCH_RECORDS : DATA_RECORDS);
  records_DIAGNOSTIC_ONLY[lookup] = 0;
  if (index_DIAGNOSTIC_ONLY >= NAS_LATENCY_TASK_CAPACITY_DIAGNOSTIC_ONLY) {
    header_DIAGNOSTIC_ONLY[1] = 1;
    return;
  }
  Word *r_DIAGNOSTIC_ONLY =
      buffer_DIAGNOSTIC_ONLY(WORKER_RECORDS) +
      (worker * NAS_LATENCY_TASK_CAPACITY_DIAGNOSTIC_ONLY + index_DIAGNOSTIC_ONLY) * 16;
  unsigned int sm_DIAGNOSTIC_ONLY;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(sm_DIAGNOSTIC_ONLY));
  r_DIAGNOSTIC_ONLY[0] = begin;
  r_DIAGNOSTIC_ONLY[1] = end;
  r_DIAGNOSTIC_ONLY[2]=buffer_DIAGNOSTIC_ONLY(batch ? BATCH_ENQUEUE : DATA_ENQUEUE)[lookup];
  r_DIAGNOSTIC_ONLY[3] = 0;
  r_DIAGNOSTIC_ONLY[4] = 0;
  r_DIAGNOSTIC_ONLY[5] = batch;
  r_DIAGNOSTIC_ONLY[6] = id;
  r_DIAGNOSTIC_ONLY[7] = epoch;
  r_DIAGNOSTIC_ONLY[8] = rows;
  r_DIAGNOSTIC_ONLY[9] = prefill_rows;
  r_DIAGNOSTIC_ONLY[10] = experts;
  r_DIAGNOSTIC_ONLY[11] = slot;
  r_DIAGNOSTIC_ONLY[12] = request;
  r_DIAGNOSTIC_ONLY[13] = position;
  r_DIAGNOSTIC_ONLY[14] = sm_DIAGNOSTIC_ONLY;
  r_DIAGNOSTIC_ONLY[15] = expert;
  records_DIAGNOSTIC_ONLY[lookup] = reinterpret_cast<Word>(r_DIAGNOSTIC_ONLY);
}
__device__ __forceinline__ Word *completion_DIAGNOSTIC_ONLY(bool batch, Word id) {
  auto *record_DIAGNOSTIC_ONLY =
      reinterpret_cast<Word *>(buffer_DIAGNOSTIC_ONLY(batch ? BATCH_RECORDS : DATA_RECORDS)[id]);
  if (record_DIAGNOSTIC_ONLY) record_DIAGNOSTIC_ONLY[3] = clock_DIAGNOSTIC_ONLY();
  return record_DIAGNOSTIC_ONLY;
}
__device__ __forceinline__ void retire_DIAGNOSTIC_ONLY(Word *record_DIAGNOSTIC_ONLY) {
  if (record_DIAGNOSTIC_ONLY) record_DIAGNOSTIC_ONLY[4] = clock_DIAGNOSTIC_ONLY();
}
__device__ __forceinline__ void scope_elapsed_DIAGNOSTIC_ONLY(
    int kind, bool result, Word duration_DIAGNOSTIC_ONLY) {
  // One controller owns all statistics. This avoids an unbounded poll trace
  // and a large scheduler-local array. Nested logical completion is reported
  // separately and must not be added to its enclosing handler a second time.
  Word *stat_DIAGNOSTIC_ONLY = buffer_DIAGNOSTIC_ONLY(SCHEDULER) + (kind * 2 + result) * 3;
  stat_DIAGNOSTIC_ONLY[0]++;
  stat_DIAGNOSTIC_ONLY[1] += duration_DIAGNOSTIC_ONLY;
  if (duration_DIAGNOSTIC_ONLY > stat_DIAGNOSTIC_ONLY[2])
    stat_DIAGNOSTIC_ONLY[2] = duration_DIAGNOSTIC_ONLY;
}
__device__ __forceinline__ void scope_DIAGNOSTIC_ONLY(int kind, bool result, Word begin, Word end) {
  scope_elapsed_DIAGNOSTIC_ONLY(kind, result, end - begin);
}
#ifdef NAS_DISPATCH_BREAKDOWN_DIAGNOSTIC_ONLY
enum DispatchOutcome { NO_DESCRIPTOR, NO_ELIGIBLE, PUBLISHED };
enum DispatchPhase { LOOKUP, SELECTION, DESCRIPTOR, PUBLICATION };
__device__ __forceinline__ void dispatch_stage_DIAGNOSTIC_ONLY(
    DispatchOutcome outcome, DispatchPhase phase_DIAGNOSTIC_ONLY, Word begin, Word end) {
  // One controller; fixed-size aggregates, no atomics or per-attempt records.
  Word *stat_DIAGNOSTIC_ONLY =
      buffer_DIAGNOSTIC_ONLY(DISPATCH) + (outcome * 4 + phase_DIAGNOSTIC_ONLY) * 3;
  Word duration_DIAGNOSTIC_ONLY = end - begin;
  stat_DIAGNOSTIC_ONLY[0]++;
  stat_DIAGNOSTIC_ONLY[1] += duration_DIAGNOSTIC_ONLY;
  if (duration_DIAGNOSTIC_ONLY > stat_DIAGNOSTIC_ONLY[2])
    stat_DIAGNOSTIC_ONLY[2] = duration_DIAGNOSTIC_ONLY;
}
#endif
#ifdef NAS_SELECTOR_BREAKDOWN_DIAGNOSTIC_ONLY
__device__ __forceinline__ void membership_DIAGNOSTIC_ONLY(
    uint32_t phase_DIAGNOSTIC_ONLY, Word begin, Word end, uint32_t members) {
  // Include work moved OUT of selection. Phase 0 installs ready members;
  // phase 1 removes a captured batch. Both are nested in existing scopes.
  Word *stat_DIAGNOSTIC_ONLY = buffer_DIAGNOSTIC_ONLY(MEMBERSHIP) + phase_DIAGNOSTIC_ONLY * 4;
  Word duration_DIAGNOSTIC_ONLY = end - begin;
  ++stat_DIAGNOSTIC_ONLY[0];
  stat_DIAGNOSTIC_ONLY[1] += duration_DIAGNOSTIC_ONLY;
  if (duration_DIAGNOSTIC_ONLY > stat_DIAGNOSTIC_ONLY[2])
    stat_DIAGNOSTIC_ONLY[2] = duration_DIAGNOSTIC_ONLY;
  stat_DIAGNOSTIC_ONLY[3] += members;
}
__device__ __forceinline__ void selector_DIAGNOSTIC_ONLY(
    Word const (&boundary)[5], uint32_t groups, uint32_t winning_count,
    uint32_t members, uint32_t reason, bool published) {
  // One controller owns these bounded aggregates. No per-attempt trace buffer.
  for (int phase_DIAGNOSTIC_ONLY = 0; phase_DIAGNOSTIC_ONLY < 4; ++phase_DIAGNOSTIC_ONLY) {
    Word *stat_DIAGNOSTIC_ONLY =
        buffer_DIAGNOSTIC_ONLY(SELECTOR_PHASES) + (published * 4 + phase_DIAGNOSTIC_ONLY) * 3;
    Word duration_DIAGNOSTIC_ONLY = boundary[phase_DIAGNOSTIC_ONLY + 1] - boundary[phase_DIAGNOSTIC_ONLY];
    ++stat_DIAGNOSTIC_ONLY[0];
    stat_DIAGNOSTIC_ONLY[1] += duration_DIAGNOSTIC_ONLY;
    if (duration_DIAGNOSTIC_ONLY > stat_DIAGNOSTIC_ONLY[2])
      stat_DIAGNOSTIC_ONLY[2] = duration_DIAGNOSTIC_ONLY;
  }
  // calls, groups sum/max, winning count sum/max, selected rows,
  // winning bins above capacity, threshold-selected wins.
  Word *stat_DIAGNOSTIC_ONLY = buffer_DIAGNOSTIC_ONLY(SELECTOR_STATS) + published * 8;
  ++stat_DIAGNOSTIC_ONLY[0];
  stat_DIAGNOSTIC_ONLY[1] += groups;
  if (groups > stat_DIAGNOSTIC_ONLY[2]) stat_DIAGNOSTIC_ONLY[2] = groups;
  stat_DIAGNOSTIC_ONLY[3] += winning_count;
  if (winning_count > stat_DIAGNOSTIC_ONLY[4]) stat_DIAGNOSTIC_ONLY[4] = winning_count;
  stat_DIAGNOSTIC_ONLY[5] += members;
  if (published && winning_count > 16u) ++stat_DIAGNOSTIC_ONLY[6];
  if (published && reason == 1u) ++stat_DIAGNOSTIC_ONLY[7];
}
#endif
#endif
} // namespace nas_probe
#endif
