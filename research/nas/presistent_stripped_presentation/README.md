# Binned MPK architecture review

Open this folder in VS Code. Open [REVIEW.md](REVIEW.md) and run **Markdown: Open Preview to the Side**. Keep the preview visible while following the source links. The map starts at [the task graph JSON](REVIEW.md#2-task-graph-json). It uses relative paths, so copy the whole folder if you present on another machine.

For the slides, use the [two-slot DAG](example/dag.svg) or its [PNG copy](example/dag.png). For the whiteboard, open [FIFO.md](FIFO.md#two-slots-at-the-whiteboard). Pause after removing both expert batches and ask whether SiLU can start.

## Scheduler and worker overview

**When two requests share a W13 batch, what lets one reach SiLU before the other?**

I’ll follow one W13 from the compiler’s graph to the worker that runs it. We’ll look at what the compiler and CPU hand to the GPU, then spend most of our time in the scheduler.

Watch two counters. `remaining_members` counts unfinished W13 branches for a slot. When it reaches zero, the scheduler decrements SiLU’s predecessor count once.

```text
slot roots or successors → bins → descriptor → worker queue
                            ▲                       │
                            │                       ▼
                      ready DataId                worker
                            ▲                       │
                            └── retire ← completion ring
                                   │
                              slot complete
                                   ↓
                             next pass or stop
```

**Scheduler** · one controller thread

```text
wait for a completion, control item or bin deadline
freeze virtual time at V
retire every completion due by V
drain control items, including any new slot starts
while a descriptor is free and a bin is eligible
    select members, fill the descriptor, remove members
publish prepared descriptors in order, round-robin
resume virtual time and repeat
```

**Worker** · one thread block per worker queue

```text
pop a descriptor reference, or stop on shutdown
sample the clock, execute the batch, synchronize the block
record finish = start.virtual + elapsed wall time
wait for virtual time to reach finish
publish one completion and repeat
```

## The five operations

[example/block.py:9](example/block.py#L9) · [example/block.py:33](example/block.py#L33)

- We start with `x` and precomputed router logits. Two slots share the W13 and W2 weight banks. Each slot has one token.
- Top-2 produces two weights and 128 expert ranks per token. W13 and W2 each have one logical node per slot, even with two selected experts.
- D2 is A’s W13. D3 is B’s. If both tokens pick expert 7, those two branches can run together.

![Two independent slot chains with both W13 nodes highlighted](example/dag.svg)

## Which example is on screen?

- [The five-op block](example/block.py) and [its JSON](example/task_graph.json) reproduce the registration excerpt and graph supplied for the talk. The Python excerpt assumes the original compiler harness. We use it to read the graph.
- [The saved graph](saved/task_graph_rank0.json) comes from offline job 3883197. It includes the embedding and readout required by the runtime. The [family map](saved/families.json), [graph checks](saved/graph_validation.json) and [selected settings](saved/settings.json) describe that two-layer run. [The generated loader](saved/graph_loader.cu) is an excerpt of its CUDA source.
- Expert choices 7, 11 and 13 are examples for the whiteboard. The graph describes tensor views and dependencies. The router chooses experts at execution time.

## Scope of the copy

The 19 headers come from Patch 3C’s `presistent_stripped_cleanup`. This copy assumes all-op batching (`MIRAGE_EXPERIMENTAL_MOE_BATCHING` and `NAS_BATCH_ALL_OPS` enabled). It also keeps the virtual clock and 32-byte FIFO records. The preprocessor branches for `NAS_SCHED_VIRTUAL_TIME` and `NAS_FIFO_HOT_RECORDS` have been resolved, along with the two options required by hot records, `NAS_FIFO_CACHE_OLDEST` and `NAS_FIFO_SKIP_STATIC_CHECKS`. Other independent build switches remain.

The saved GPU run used the full checkout. This folder is for reading. The offline review launcher compiled with these headers and the existing checkout dependencies. The two example routes were checked on the CPU with the FIFO helpers.
