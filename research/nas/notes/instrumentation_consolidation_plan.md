# Patch 3C instrumentation consolidation

**For review.** The naming cleanup is in place. The consolidation below is proposed.

The first change I recommend is to count each scheduler outcome once where it happens.
That would answer two common questions with a small buffer. How often did the
scheduler have pending work but no eligible bin? How often did it run out of
descriptors?

## What the names mean today

| Suffix | Purpose | Examples |
|---|---|---|
| `_DIAGNOSTIC_ONLY` | Observe execution or capture data for validation | Wake counters, selector timers, branch tracing, activation copies |
| `_TEST_ONLY` | Supply a test input or change execution in a controlled experiment | Scripted clock, forced publication wait, injected delay, capped completion drain, cohort gating |

The ETRACE interface and record layout stay unchanged. The scheduler's virtual
clock, finish target, lock, due list and completion publication are required for
correctness. Only the fixture hook inside the publication wait is test-only.
A traced build still has to publish each completion exactly once.

The in-tree launchers pass the new names. An external launcher must update its
compile definitions and any use of `MIRAGE_COMPARE_SEQUENCE_REPEATS_TEST_ONLY`.
For example, use `NAS_LATENCY_DIAGNOSTIC_ONLY`, `NAS_MOE_BRANCH_TRACE_DIAGNOSTIC_ONLY`
and `NAS_VIRTUAL_TIME_WAIT_FOR_PUBLICATION_TEST_ONLY`. Rebuild generated CUDA
after switching branches. The Python command-line options and saved result keys
stay the same.

## 1. Combine counts first

Today the wake counters infer FIFO scans from the descriptor count.
The slot-pool probe counts unsuccessful attempts, the dispatch timers also
classify attempts, and the selector probe counts wins. The historical
`dense_prompt_probe` definitions live outside this checkout. The old population
recorder assumes two projection stages and one member per slot.
[The build guards](../../../include/mirage/persistent_kernel/experimental_moe_types.h)
reject those older diagnostics in all-operation mode.

Use one optional controller-owned summary. The worker needs no new atomic
operations. Keep the existing eight wake fields available to readers.

| Observation point | Record once | Derive or retire |
|---|---|---|
| Idle probe and wake | Idle misses and wake reason | Keep these separate from decisions and dispatch attempts |
| Phase 2, descriptor lookup fails | No descriptor | Skip the selector, leave pending members intact |
| Phase 2, selector returns no winner | Empty FIFO or pending but ineligible, using the current active count | Combine both for the old no-eligible count |
| Phase 3, queue publication | Operation ID, member count, selection reason, winning bin depth | Derive batch sizes, overflow frequency, threshold and deadline fractions |
| Completion acquired and descriptor retired | One retirement per sequence, with the member count | Derive outstanding descriptors independently of logical joins |

Keep the existing threshold-first reason when both triggers fire. A reason
identifies the winning trigger under this rule. It cannot tell us how many
threshold wins were also overdue.

For a completed invocation, verify these identities.

- Attempts = published + no descriptor + empty + pending but ineligible.
- FIFO scans = published + empty + pending but ineligible.
- Published = retired, and the final outstanding count is zero.
- Each decision that enters phase 2 ends with one unsuccessful attempt.
  Shutdown can return before phase 2. Idle polling never counts as a decision.

## 2. Extend the counts to every family

Replace the old dense-prompt and pool probes with the summary above. Use
`state.num_operators` and the host family mapping. Two RMSNorm calls in the
same layer must retain distinct IDs. Keep the descriptor sequence as the
identity across reuse of the same pool index.

| Family | Counted member | Extra work metric |
|---|---|---|
| W13 and W2 | One token and top-k branch of one expert | Useful rows and padded capacity |
| Attention | One KV head covering a slot's active chunk | Query tokens processed by that head |
| Ordinary binned rows, final norm and LM head | One active token | Useful rows |
| Argmax | One admitted token | Actual reductions, one per slot pass |

Record prefill and decode membership separately, including mixed descriptors.
Classify a member at admission using the pass's position and prompt length.
A single active row alone does not prove the pass is decode. If time-weighted
occupancy is needed, integrate changes in pending and outstanding counts when
they occur. Per-descriptor counts alone cannot recover time spent waiting.

## 3. Share timing points and keep detailed traces optional

- Use the same prepare and publish boundaries for the aggregate timers and
  scheduler timeline in [the scheduler trace header](../../../include/mirage/persistent_kernel/experimental_moe_scheduler_trace.cuh).
  A successful dispatch costs preparation plus publication. Exclude the gap
  between them while the scheduler prepares other descriptors. Retain separate
  intervals in the timeline. Selection is nested in preparation, and logical
  completion is nested in completion handling.
- Keep ETRACE for ordering and individual members. Reconstruct per-batch
  execution from events 73 and 74. Events 87 and 82 describe a member and can
  overlap other members in the same CTA. Summing them would overstate worker
  time. Use events 94–97 to connect virtual decisions and finish targets to
  wall-clock samples. Keep each timestamp's clock explicit.
- Keep token timings for TTFT and TPOT independent of activation copies.
  Request arrival, admission, first output and later outputs answer different
  questions. Make the expensive tensor copy opt-in for numerical checks.
- Derive duplicate reports on the host. Retain aggregate counters for large
  runs where the trace would overflow. Compare counts against a complete trace
  from the **same invocation**. Instrumentation can change batch formation.

In GH200 job 3844854, two traced trials of the same seeded two-layer graph
published 1,614 and 1,594 descriptors. Both matched the saved 116 generated
tokens and hidden values exactly. Each trace agreed with its own publication
counter. Comparing the first trial's counter with the second trial's trace
would have reported a false discrepancy of 20 descriptors.

## 4. Isolate test controls

Group the scripted clock, idle probe, held writer and delay settings in a
test fixture header. Keep their call sites at the current ordering boundaries.
A writer delayed before reserving a ring position and one delayed after
reservation exercise different races. Keep both cases. The real wait for a
due completion, the acquire of the published prefix and the release of its
descriptor belong in the runtime.

Keep capped draining and cohort gating as explicit experiments. Preserve the
virtual-time guard against capped drains. Review the external lockstep and
sequence-repeat fixtures separately before retiring either.

## Proposed review and acceptance

1. Approve the outcome definitions above. Add summary counters alongside the
   current readers and compare both on one short trace.
2. Add per-family counters and tests for top-k, partial bins, mixed prefill
   and decode, head joins, argmax skips and descriptor reuse. Retire the old
   projection-only producers after the overlapping metrics agree.
3. Compare wall-clock timing scopes and virtual deadline ties. Verify replay
   at 0, 20 and 200 microseconds of injected decision delay. Run a build with
   no probes, one with counters and one with tracing. Check tokens, lengths,
   joins, and zero missing or duplicate publications in each.
4. Keep the old report readers for saved runs. Measure probe overhead separately
   with the same workload before deciding which counters to enable by default.

My recommendation is to keep diagnostics off by default, keep ETRACE as the
detailed record, and start with steps 1 and 2. The old two-stage occupancy
recorder can stay available for its original experiment until we decide whether
we still need its time-weighted statistics.
