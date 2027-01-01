# How binned MPK runs a top-2 MoE block

## 2. Task graph JSON

[example/task_graph.json:2](example/task_graph.json#L2) · [example/task_graph.json:828](example/task_graph.json#L828) · [example/task_graph.json:114](example/task_graph.json#L114) · [example/task_graph.json:1472](example/task_graph.json#L1472)

- For slot A’s W13, follow task T4 → DataId D2 → resident family 1.

**Next possible paths** → [5. From JSON to runtime operators](#5-from-json-to-runtime-operators)

## 5. From JSON to runtime operators

[saved/graph_loader.cu:20](saved/graph_loader.cu#L20) · [resident_persistent_kernel.cuh:2784](resident_persistent_kernel.cuh#L2784)

- The CPU parses the task graph JSON directly into the C++ vectors.
- `init_experimental_moe()` at [experimental_moe_host.cuh:116](experimental_moe_host.cuh#L116) then uses those records and the batching settings to build the `operators[]` table that the scheduler and workers read.
- Don't forget to talk about the size of operators is NAS_BATCH_OPERATOR_CAPACITY is should be configurable.

**Fields in `ResidentRuntimeConfig`** · [resident_runtime_header.h:286](resident_runtime_header.h#L286)

| Field group | Jump to the C++ declarations |
|---|---|
| `resident_tasks`, `all_data` | [resident_runtime_header.h:380](resident_runtime_header.h#L380) |
| `data_edge_offsets`, `data_edge_targets`, `data_initial_predecessor_counts` | [resident_runtime_header.h:382](resident_runtime_header.h#L382) |
| `task_to_data_id`, `data_to_task_id` | [resident_runtime_header.h:388](resident_runtime_header.h#L388) |
| `data_slot_ids` | [resident_runtime_header.h:302](resident_runtime_header.h#L302) |
| `slot_num_terminal_data` | [resident_runtime_header.h:307](resident_runtime_header.h#L307) |
| `slot_data_offsets`, `slot_data_ids` | [resident_runtime_header.h:315](resident_runtime_header.h#L315) |
| `first_data_ids` | [resident_runtime_header.h:408](resident_runtime_header.h#L408) |
| `all_tasks` (inherited from `RuntimeConfig`) | [runtime_header.h:355](runtime_header.h#L355) |

**Operator record** · [experimental_moe_types.h:159](experimental_moe_types.h#L159)

**W2 walkthrough** · [W2.md:1](W2.md#L1)

## 7. Talk about the other feilds in ExperimentalMoeState

[experimental_moe_types.h:218](experimental_moe_types.h#L218)

- Follow one top-2 W13 operation from the operator table to the worker. Each structure name links to its declaration.
- worker --> batch.inputs --> op

| Order | Structure | Question to answer |
|---|---|---|
| 1 | [ExperimentalMoeState](experimental_moe_types.h#L218) | What state does the binned system maintain? |
| 2 | [ExperimentalBatchOperator](experimental_moe_types.h#L159) | What information do we need to execute an operation? |
| 3 | [ExperimentalMoePendingSlot](experimental_moe_types.h#L151) | How do we track each slot’s progress? |
| 4 | [ExperimentalMoeFifo](experimental_moe_types.h#L209) | Where do ready members wait? |
| 5 | [ExperimentalMoeActiveBin](experimental_moe_types.h#L196) | What information does the scheduler need to select a bin? |
| 6 | [ExperimentalMoeSelection](experimental_moe_selection.h#L6) | What does the selection algorithm return? |
| 7 | [ExperimentalMoeMember](experimental_moe_types.h#L177) | How do we identify an individual piece of work? |
| 8 | [ExperimentalMoeBatch](experimental_moe_types.h#L182) | What exactly do we give a worker to execute? |
| 9 | [VirtualClock](experimental_moe_virtual_time.cuh#L31), [FinishStamp](experimental_moe_virtual_time.cuh#L84), [due_items](experimental_moe_types.h#L234) | How do we account for scheduler overhead? |

**Next possible paths** → [8. Draw the FIFO](#8-draw-the-fifo)

## 8. Draw the FIFO

[FIFO.md:7](FIFO.md#L7) · [experimental_moe_types.h:196](experimental_moe_types.h#L196) · [experimental_moe_types.h:209](experimental_moe_types.h#L209)

- One FIFO structure stores many linked lists. `head` and `tail` use the bin key. `next` uses the member index. The activation buffers stay in place.
- `active[0..active_count)` contains 32-byte records. `active_position[key]` stores index plus one, with zero meaning empty. Only active bins enter the winner scan.

**FIFO interface**

| Operation | FIFO definition | Runtime call |
|---|---|---|
| Append a ready member to the tail | [experimental_moe_fifo_append](experimental_moe_fifo.h#L44) | [experimental_moe_runtime.cuh:126](experimental_moe_runtime.cuh#L126) |
| Select a bin and read its first members without removing them | [experimental_moe_select_fifo](experimental_moe_fifo.h#L73) | [experimental_moe_runtime.cuh:184](experimental_moe_runtime.cuh#L184) |
| Remove the selected members once the descriptor holds them | [experimental_moe_fifo_commit](experimental_moe_fifo.h#L135) | [experimental_moe_runtime.cuh:218](experimental_moe_runtime.cuh#L218) |

**Next possible paths** → [10. Start the two persistent loops](#10-start-the-two-persistent-loops)

## 10. Start the two persistent loops

· [resident_persistent_kernel.cuh:469](resident_persistent_kernel.cuh#L469)

- We start system by inserting bootstrapped start/end event, which wakes the scheduler
- next talk about, ok, the scheduler is woken up now, and it started enqueing things to the worker, lets see how the worker executes them

**Next possible paths**

- Worker block → [W1. Read a worker queue](#w1-read-a-worker-queue)
- Controller thread → [S1. What wakes the scheduler](#s1-what-wakes-the-scheduler)

## S1. What wakes the scheduler

[experimental_moe_runtime.cuh:473](experimental_moe_runtime.cuh#L473) · [experimental_moe_runtime.cuh:454](experimental_moe_runtime.cuh#L454)

- Only thread 0 runs this loop. It checks the completion ring, the control queue and the next armed bin deadline.
- When all three checks fail, the thread sleeps briefly and polls again. A lone row can still reach its deadline.

*For the first walkthrough, skip the clock details and jump to [S2B. Count due batches](#s2b-count-due-batches).*

**Next possible paths**

- Idle → [S1. What wakes the scheduler](#s1-what-wakes-the-scheduler)
- Any wake condition → [S2A. Freeze time](#s2a-freeze-time)
- [S2B. Count due batches](#s2b-count-due-batches)

## S2A. Freeze time

[experimental_moe_runtime.cuh:510](experimental_moe_runtime.cuh#L510) · [experimental_moe_virtual_time.cuh:55](experimental_moe_virtual_time.cuh#L55) · [experimental_moe_virtual_time.cuh:66](experimental_moe_virtual_time.cuh#L66) · [experimental_moe_runtime.cuh:403](experimental_moe_runtime.cuh#L403) · [experimental_moe_virtual_time.cuh:114](experimental_moe_virtual_time.cuh#L114)

- The first decision sets virtual time to zero. Later decisions pause the clock. The scheduler uses that same cutoff for completions, bin admissions and selection.
- Before scanning descriptors, the scheduler waits once for the GPU timer to advance past the sampled wall time.

**Next possible paths** → [S2B. Count due batches](#s2b-count-due-batches)

## S2B. Count due batches

[experimental_moe_runtime.cuh:513](experimental_moe_runtime.cuh#L513) · [experimental_moe_runtime.cuh:404](experimental_moe_runtime.cuh#L404) · [experimental_moe_runtime.cuh:408](experimental_moe_runtime.cuh#L408)

- Scan the live batch descriptors. Count each batch whose worker has recorded a finish time at or before the cutoff.

**Next possible paths**

- At least one batch due → [S3. Acquire the due completions](#s3-acquire-the-due-completions)
- None due, including bootstrap → [C1. Check the control queue](#c1-check-the-control-queue)

## S3. Acquire the due completions

[experimental_moe_runtime.cuh:412](experimental_moe_runtime.cuh#L412) · [experimental_moe_runtime.cuh:425](experimental_moe_runtime.cuh#L425)

- A worker may have stamped its finish and still be writing its completion. Wait for the ring to publish all the items counted at the cutoff.
- Read in ring order. Insert each item into `due_items` by finish time, breaking ties by batch sequence.

**Next possible paths** → [J1. Count down one slot](#j1-count-down-one-slot)

## C1. Check the control queue

[experimental_moe_runtime.cuh:553](experimental_moe_runtime.cuh#L553) · [experimental_moe_runtime.cuh:569](experimental_moe_runtime.cuh#L569) · [resident_slot_restart.cuh:460](resident_slot_restart.cuh#L460)

- The controller drains controls after retiring all due batches. A restart can add another control during this loop.
- The initial END index starts the run. A queue word of zero shuts it down. A slot control carries its slot, epoch and dispatch bit.

**Next possible paths**

- Initial END → [C2. Bootstrap the slots](#c2-bootstrap-the-slots)
- Slot completed → [C3. Prepare a pass](#c3-prepare-a-pass)
- Slot dispatch → [C5. Admit the roots](#c5-admit-the-roots)
- Zero → [X1. Stop the scheduler](#x1-stop-the-scheduler)
- Queue empty → [B1. Find a free descriptor](#b1-find-a-free-descriptor)

## C2. Bootstrap the slots

[resident_slot_restart.cuh:467](resident_slot_restart.cuh#L467) · [resident_slot_restart.cuh:474](resident_slot_restart.cuh#L474)

- Set the bootstrap marker once. Try to start each slot with completed epoch zero, then record how many became active.
- The controller finishes this scan before consuming any root dispatches it generates.

**Next possible paths** → [C3. Prepare a pass](#c3-prepare-a-pass)

## C3. Prepare a pass

[resident_slot_restart.cuh:246](resident_slot_restart.cuh#L246) · [resident_slot_restart.cuh:272](resident_slot_restart.cuh#L272) · [resident_slot_restart.cuh:296](resident_slot_restart.cuh#L296)

- At startup, take the next offline request. On later passes, advance the token position by the number of rows just processed.
- Save the prediction starting with the last prompt chunk. EOS or position 64 ends the request. If one is waiting, reuse the slot immediately.
- In the saved run, prefill supplies four IDs per pass. Decode feeds back one predicted ID. The slot epoch counts passes, so it can differ from the token position.

**Next possible paths**

- Input ready → [C4. Activate the slot](#c4-activate-the-slot)
- No request left → [C6. Leave the slot inactive](#c6-leave-the-slot-inactive)

## C4. Activate the slot

[resident_slot_restart.cuh:345](resident_slot_restart.cuh#L345) · [resident_persistent_kernel.cuh:217](resident_persistent_kernel.cuh#L217) · [resident_slot_restart.cuh:354](resident_slot_restart.cuh#L354)

- Reset just this slot's predecessor counts, increment its epoch and mark it running.
- Post a slot dispatch control. The controller will read it in the control loop.

**Next possible paths**

- More slots to try during bootstrap → [C3. Prepare a pass](#c3-prepare-a-pass)
- Bootstrap finished or a slot restarted → [C1. Check the control queue](#c1-check-the-control-queue)

## C5. Admit the roots

[resident_slot_restart.cuh:422](resident_slot_restart.cuh#L422) · [resident_slot_restart.cuh:440](resident_slot_restart.cuh#L440)

- Walk this slot's DataIds and pick those with zero initial predecessors. The saved graph starts with embedding. In the five-op graph the root is top-2.
- The root enters `experimental_moe_ready` exactly once. The `continue` skips the ordinary worker enqueue below it.

**Next possible paths** → [A1. Expand one ready DataId](#a1-expand-one-ready-dataid)

## C6. Leave the slot inactive

[resident_slot_restart.cuh:339](resident_slot_restart.cuh#L339) · [resident_slot_restart.cuh:482](resident_slot_restart.cuh#L482) · [resident_slot_restart.cuh:493](resident_slot_restart.cuh#L493) · [resident_persistent_kernel.cuh:698](resident_persistent_kernel.cuh#L698)

- Bootstrap counts only successfully activated slots. A later failed restart decrements the active count.
- When no slot remains active, the offline controller posts event zero. Other slots can keep running until then.

**Next possible paths**

- More slots to try during bootstrap → [C3. Prepare a pass](#c3-prepare-a-pass)
- Resume reading controls → [C1. Check the control queue](#c1-check-the-control-queue)

## A1. Expand one ready DataId

[experimental_moe_runtime.cuh:65](experimental_moe_runtime.cuh#L65) · [experimental_moe_runtime.cuh:81](experimental_moe_runtime.cuh#L81) · [experimental_moe_types.h:142](experimental_moe_types.h#L142)

- Roots and successors use the same entry point. D144 resolves to slot 0 and `operators[0]`. The fully binned host check rules out the ordinary enqueue here.
- For one W13 DataId, four active tokens times two experts means eight members. Decode has two. SiLU has one member per token and processes both branches inside that member.
- Attention uses one member per KV head. Each head sees the whole active chunk.

**Next possible paths**

- W13 or W2 → [A2. Recover the selected experts](#a2-recover-the-selected-experts)
- All other operations use expert zero → [A3. Append the members](#a3-append-the-members)

## A2. Recover the selected experts

[experimental_moe_runtime.cuh:101](experimental_moe_runtime.cuh#L101) · [experimental_moe_runtime.cuh:104](experimental_moe_runtime.cuh#L104)

- For each token, scan all 128 rank entries. Zero means absent. Rank 1 goes to branch 0 and rank 2 goes to branch 1.
- Suppose A picks `[7, 11]` and B picks `[11, 7]`. Expert 7 receives A’s branch 0 and B’s branch 1. We chose these routes for the example.

**Next possible paths** → [A3. Append the members](#a3-append-the-members)

## A3. Append the members

[experimental_moe_runtime.cuh:111](experimental_moe_runtime.cuh#L111) · [experimental_moe_runtime.cuh:123](experimental_moe_runtime.cuh#L123) · [experimental_moe_fifo.h:44](experimental_moe_fifo.h#L44)

- Set `pending[slot].remaining_members` to the full count before the first append. All members share the DataId, epoch and ready time.
- `key = op_id × 128 + expert` chooses a bin. `member = (slot × P + token) × M + branch` chooses a link. `P` is chunk capacity and `M` is the larger of top-k and the KV head count.
- First arrival creates the active record. Later arrivals link onto the tail. Only indices enter the FIFO.

**Next possible paths**

- Return from admitting the slot root → [C1. Check the control queue](#c1-check-the-control-queue)
- Return from admitting a successor → [J3. Finish the descriptor](#j3-finish-the-descriptor)

## B1. Find a free descriptor

[experimental_moe_runtime.cuh:590](experimental_moe_runtime.cuh#L590) · [experimental_moe_runtime.cuh:174](experimental_moe_runtime.cuh#L174)

- Scan for a descriptor with `live == 0`. Each successful selection consumes one descriptor.
- A full pool disarms the deadline wakeup. The next completion can free space. A worker may already have several items queued.

**Next possible paths**

- Free descriptor → [B2. Select a bin](#b2-select-a-bin)
- Pool full → [P1. Publish the prepared work](#p1-publish-the-prepared-work)

## B2. Select a bin

[experimental_moe_fifo.h:85](experimental_moe_fifo.h#L85) · [experimental_moe_fifo.h:104](experimental_moe_fifo.h#L104) · [experimental_moe_fifo.h:126](experimental_moe_fifo.h#L126)

- A bin qualifies when its count reaches threshold or its oldest member reaches the timeout. Choose the oldest qualifying bin, then the smaller key.
- The saved W13 threshold is two and the timeout is 100 µs. Both example bins reach two at the same time. Expert 7 wins the tie. Both lists stay intact.
- A scan with no winner records the earliest pending deadline. With no rows it leaves the deadline disarmed.

**Next possible paths**

- Winner → [B3. Fill the descriptor](#b3-fill-the-descriptor)
- No eligible bin → [P1. Publish the prepared work](#p1-publish-the-prepared-work)

## B3. Fill the descriptor

[experimental_moe_fifo.h:114](experimental_moe_fifo.h#L114) · [experimental_moe_runtime.cuh:191](experimental_moe_runtime.cuh#L191) · [experimental_moe_runtime.cuh:207](experimental_moe_runtime.cuh#L207)

- Take up to 16 members from the head. Assign a sequence, reset the finish stamp to unknown and copy each member's DataId and epoch.
- Let `t = slot × P + token` and `b = t × top_k + branch`. W13 reads `t` and writes `b`. W2 reads and writes `b`.
- Take A then B at token index 0. In the saved layout, B’s second choice, expert 7, uses FIFO link 17. W13 reads row 4 and writes row 9.

| Layout | DataIds | FIFO indices | W13 reads | W13 writes |
|---|---|---|---|---|
| Example, P=1, M=4 assumed | 2, 3 | 0, 5 | 0, 1 | 0, 3 |
| Saved, P=4, M=4 | 144, 145 | 0, 17 | 0, 4 | 0, 9 |

**Next possible paths** → [B4. Remove the selected members](#b4-remove-the-selected-members)

## B4. Remove the selected members

[experimental_moe_runtime.cuh:216](experimental_moe_runtime.cuh#L216) · [experimental_moe_fifo.h:135](experimental_moe_fifo.h#L135) · [experimental_moe_fifo.h:172](experimental_moe_fifo.h#L172) · [experimental_moe_runtime.cuh:594](experimental_moe_runtime.cuh#L594)

- Mark the descriptor live. `experimental_moe_fifo_commit` checks the selected prefix and removes it. A partial batch advances the head and updates the oldest time.
- If the bin empties, move the last active record into its place and repair the reverse lookup. Store the descriptor index in `prepared_indices`.
- Repeat for expert 11. **Both bins are now empty.** Each slot still has two unfinished W13 branches.

**Next possible paths** → [B1. Find a free descriptor](#b1-find-a-free-descriptor)

## P1. Publish the prepared work

[experimental_moe_runtime.cuh:600](experimental_moe_runtime.cuh#L600) · [experimental_moe_runtime.cuh:235](experimental_moe_runtime.cuh#L235) · [resident_persistent_kernel.cuh:159](resident_persistent_kernel.cuh#L159) · [experimental_moe_virtual_time.cuh:75](experimental_moe_virtual_time.cuh#L75)

- Publish in selection order, rotating through workers. The queue word holds the batch sequence in the high 32 bits and `0x80000000 | index` in the low 32 bits.
- The controller writes the item, fences and releases the ready counter. A worker can pick up an item before the controller finishes publishing the rest.
- Resume the virtual clock even if nothing was prepared. The clock subtracts the time spent making the decision.

**Next possible paths**

- A worker sees an item → [W1. Read a worker queue](#w1-read-a-worker-queue)
- Controller resumes polling → [S1. What wakes the scheduler](#s1-what-wakes-the-scheduler)

## W1. Read a worker queue

 · [experimental_moe_runtime.cuh:257](experimental_moe_runtime.cuh#L257) · [experimental_moe_runtime.cuh:269](experimental_moe_runtime.cuh#L269)

- the forget to talk about the possible gotchas where we actully loop through some binned items sequentially rather than actually execute them in parallel. This is a kernel level choice
- The worker sees `TASK_TERMINATE` and exits without publishing another completion.
[experimental_moe_runtime.cuh:377](experimental_moe_runtime.cuh#L377)

**Kernel possible paths: TODO, not even sure if I should talk about the actual kernel themselves or should they be blackboxed**

- Expert or dense projection → [W3. Run a projection](#w3-run-a-projection)
- Row operation → [W4. Run a row operation](#w4-run-a-row-operation)
- Attention or argmax → [W5. Use the slot task descriptor](#w5-use-the-slot-task-descriptor)

**vitual time possible paths** → [W6. Record when the batch finishes](#w6-record-when-the-batch-finishes)

**To transition to the scheduler possible paths** → [W7. Publish one completion](#w7-publish-one-completion)


## W3. Run a projection

[experimental_moe_runtime.cuh:280](experimental_moe_runtime.cuh#L280) · [fixed_moe_adapter.cuh:80](fixed_moe_adapter.cuh#L80) · [tasks/hopper/moe_linear_swapAB_hopper.cuh:439](tasks/hopper/moe_linear_swapAB_hopper.cuh#L439) · [tasks/hopper/moe_linear_swapAB_hopper.cuh:603](tasks/hopper/moe_linear_swapAB_hopper.cuh#L603)

- W13 uses one expert’s weights for all selected members. The row maps let the kernel gather A and B and store each result at its own branch row.
- `batch.count` bounds the useful rows of the 16-row tile. W2 consumes the branch rows that SiLU wrote. Dense projections use a single weight bank.

**Next possible paths** → [W6. Record when the batch finishes](#w6-record-when-the-batch-finishes)

## W4. Run a row operation

[fixed_row_adapter.cuh:35](fixed_row_adapter.cuh#L35) · [fixed_row_adapter.cuh:66](fixed_row_adapter.cuh#L66) · [fixed_row_adapter.cuh:77](fixed_row_adapter.cuh#L77)

- Top-k writes weights and ranks. The scheduler will read the ranks when W13 becomes ready.
- SiLU computes each branch separately. After W2, weighted sum multiplies the two branch vectors by their routing weights and accumulates them in FP32.
- Embedding, RMSNorm and residual add also use indexed rows.

**Next possible paths** → [W6. Record when the batch finishes](#w6-record-when-the-batch-finishes)

## W5. Use the slot task descriptor

[experimental_moe_runtime.cuh:336](experimental_moe_runtime.cuh#L336) · [experimental_moe_runtime.cuh:349](experimental_moe_runtime.cuh#L349)

- Attention copies the member's original `TaskDesc` and sets its KV head. One block processes the heads in FIFO order, using each slot's private cache.
- Argmax skips every token except the last active one in each slot. Skipped members still count toward completion.

**Next possible paths** → [W6. Record when the batch finishes](#w6-record-when-the-batch-finishes)

## W6. Record when the batch finishes

[experimental_moe_runtime.cuh:364](experimental_moe_runtime.cuh#L364) · [experimental_moe_virtual_time.cuh:96](experimental_moe_virtual_time.cuh#L96) · [experimental_moe_virtual_time.cuh:48](experimental_moe_virtual_time.cuh#L48)

- After the final block barrier, thread 0 samples the end time under the stamp lock. It records `target = start.virt + (end_wall − start.wall)`.
- A batch that starts at virtual time 100 µs and runs for 30 µs can publish at virtual time 130 µs. Work continues during a clock pause. The worker waits only if its target is still ahead.

**Next possible paths** → [W7. Publish one completion](#w7-publish-one-completion)

## W7. Publish one completion

[experimental_moe_runtime.cuh:373](experimental_moe_runtime.cuh#L373) · [resident_persistent_kernel.cuh:882](resident_persistent_kernel.cuh#L882) ·

- workers push the batch index onto the completion queue, which then wakes the scheduler

**Next possible paths**

- Polling controller sees a completion → [S1. What wakes the scheduler](#s1-what-wakes-the-scheduler)
- Controller already waiting for this item → [S3. Acquire the due completions](#s3-acquire-the-due-completions)

## J1. Count down one slot

[experimental_moe_runtime.cuh:520](experimental_moe_runtime.cuh#L520) · [experimental_moe_runtime.cuh:526](experimental_moe_runtime.cuh#L526)

- Visit each member once. Only the controller decrements `pending[member.slot].remaining_members`.
- If expert 7 finishes first in our example, A and B both go from two to one. Neither SiLU is ready. Finishing expert 11 takes each to zero.

**Next possible paths**

- Members still outstanding for this slot → [J3. Finish the descriptor](#j3-finish-the-descriptor)
- Last member of this logical operation → [J2. Release graph edges](#j2-release-graph-edges)

## J2. Release graph edges

[experimental_moe_runtime.cuh:143](experimental_moe_runtime.cuh#L143) · [experimental_moe_runtime.cuh:154](experimental_moe_runtime.cuh#L154)

- Look up the completed DataId's outgoing edges. For D144, decrement D160's predecessor count. `atomicSub` returns the old value, so 1 means the successor just became ready.
- Now change B’s route to `[13, 7]`. Both slots still use expert 7. After the timeout, 11 and 13 can each run alone. **If 7 and 11 retire first, A can run SiLU while B waits for 13.**

**Next possible paths**

- Successor reaches zero → [A1. Expand one ready DataId](#a1-expand-one-ready-dataid)
- No outgoing edges → [J4. Report a completed pass](#j4-report-a-completed-pass)

## J3. Finish the descriptor

[experimental_moe_runtime.cuh:515](experimental_moe_runtime.cuh#L515) · [experimental_moe_runtime.cuh:534](experimental_moe_runtime.cuh#L534)

- Finish visiting the current descriptor before clearing its `live` flag. The slot may still have members in another descriptor.
- Retire all due batches before looking at controls or selecting new work.

**Next possible paths**

- Another member or another due batch → [J1. Count down one slot](#j1-count-down-one-slot)
- All due batches retired → [C1. Check the control queue](#c1-check-the-control-queue)

## J4. Report a completed pass

[resident_persistent_kernel.cuh:1108](resident_persistent_kernel.cuh#L1108) · [resident_persistent_kernel.cuh:1141](resident_persistent_kernel.cuh#L1141) · [resident_persistent_kernel.cuh:1148](resident_persistent_kernel.cuh#L1148)

- Each slot has one terminal in these graphs. In the saved run D464 completes slot 0's pass. Mark that slot complete and queue its slot ID and epoch.
- The control loop later decides whether to continue this request, replace it or leave the slot idle.

**Next possible paths** → [J3. Finish the descriptor](#j3-finish-the-descriptor)

## X1. Stop the scheduler

[experimental_moe_runtime.cuh:571](experimental_moe_runtime.cuh#L571)

- Event zero sends a stop item to every worker. The controller resumes the clock and returns.

**End of path**


## 5A. Stop at the input contract

[experimental_moe_host.cuh:136](experimental_moe_host.cuh#L136) · [resident_slot_restart.cuh:831](resident_slot_restart.cuh#L831) · [resident_slot_restart.cuh:902](resident_slot_restart.cuh#L902)

- This controller requires fixed-width int64 ContextIO. The five calls read precomputed BF16 tensors and never consume an input token ID.
- Supplying an unused ContextIO buffer still fails the per-slot read check. The example is enough to study the graph.

**End of path**

## 6A. Reject an unbinned operation

[experimental_moe_host.cuh:280](experimental_moe_host.cuh#L280)

- Virtual time requires an enabled binding for every model DataId. The host throws before launch if one is missing or disabled.

**End of path**
