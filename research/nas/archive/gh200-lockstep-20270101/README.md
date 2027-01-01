# How much independence did the faster scheduler keep?

**The two-scheduler run reached 850 generated tokens/s. Each scheduler advanced eight slots together.** On this burst of 16 short questions, 94.1% of the offers to share work with the other scheduler found a partner. The result shows how much the GPU gained from sharing work. It leaves open how fast we can run with fully independent slots.

[43 settings](summary.csv) · [Individual trials](trials.csv) · [Expert tile counts](expert_tiles.csv) · [Output lengths](output_lengths.csv)

## Where slots wait

Suppose A and B belong to one scheduler. All of A’s W13 branches finish while B still has an expert tile running. [Patch 3C](../../../../include/mirage/persistent_kernel/experimental_moe_runtime.cuh#L1173) can make A’s SiLU ready at that point. The grouped scheduler waits for all participating worker blocks to acknowledge the W13 work list. A and B then enter SiLU together. A slot may finish its request earlier and leave the group.

| Decision | Patch 3C with FIFO | Grouped experiment |
|---|---|---|
| What becomes ready? | A slot’s successors, using [graph edges and predecessor counts](../../../../include/mirage/persistent_kernel/experimental_moe_runtime.cuh#L371) | The next operator family in a fixed traversal of 628 families |
| Which bin runs? | [Oldest eligible bin](../../../../include/mirage/persistent_kernel/experimental_moe_runtime.cuh#L465) across operations | Form bins for the current family using actual top-8 routes for expert projections |
| How is work distributed? | A queued descriptor holds up to 16 members | Workers split output tiles from a shared list. Expert kernels use 8, 16 or 32 rows per tile |
| What signals completion? | One completion per descriptor, with a separate join per slot | One acknowledgment per participating worker. One counter protects the list |
| What can overlap? | Several families can be in flight under one scheduler | Different schedulers can advance independently between shared dispatches |

The final `jointpredict1` build also chains eligible weighted sum, residual add and RMSNorm work on a worker. It evaluates the LM head and argmax only on rows that produce a prediction. On a successful W13 pairing, the schedulers stay together for SiLU and W2 and reuse W13’s expert membership. Each of those three operations has its own completion boundary.

## What did sharing buy us?

Job 3898883 used 16 slots. Both binned builds used two schedulers and 128 workers. All 16 requests produced the same 107 output IDs as the native comparison. Changing the sharing window within a binned row budget kept the binary fixed. The bin threshold stayed at one and the bin deadline at zero. The **10 µs window** limits how long a scheduler looks for a partner at W13 or the LM head.

| System | Total prompt rows | Sharing | Tokens/s | TTFT, ms | TPOT, ms | Offers paired |
|---|---:|---|---:|---:|---:|---:|
| Native MPK | 16 | — | 319.8 | 231.36 | 11.55 | — |
| Grouped | 16 | Off | 309.6 | 260.15 | 10.77 | — |
| Grouped | 16 | 10 µs | 354.7 | 220.82 | 9.61 | 98.7% |
| Grouped | 512 | Off | 775.2 | 48.06 | 11.18 | — |
| Grouped | 512 | 10 µs | 849.9 | 42.29 | 10.07 | 94.1% |

At equal prompt capacity the throughput advantage over native was **10.9%**. The **2.66×** comparison includes a 32× larger prefill budget. At 512 rows the 5 µs setting reached 851.9 tokens/s. The table uses 10 µs at both capacities to make the comparison consistent. The paired percentage is twice the number of joint dispatch groups divided by total offers from the timestamp runs. This percentage counts decisions at sharing points. The probes do not measure how long the GPU spent in sync.

## How did scheduler count affect throughput?

These earlier builds used 32 prompt rows per slot. Compare within the same job and workload. More schedulers divide the available workers into smaller teams and can reduce the total worker count. The final readout build above was only measured with two schedulers and 16 slots.

**Local execution.** One scheduler gives a global lockstep control. Every slot in that run reaches the next dispatch boundary together.

| Job | Slots and requests | Schedulers | Slots per scheduler | Workers | Tokens/s | TTFT, ms | TPOT, ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| 3898569 | 16 | 1 | 16 | 128 | 821.1 | 45.96 | 10.28 |
| 3898569 | 16 | 2 | 8 | 128 | 736.5 | 50.94 | 11.56 |
| 3898569 | 16 | 4 | 4 | 128 | 637.5 | 61.37 | 13.20 |
| 3898569 | 16 | 8 | 2 | 124 | 473.7 | 87.62 | 17.38 |
| 3898569 | 16 | 16 | 1 | 116 | 352.9 | 130.42 | 20.14 |
| 3898442 | 32 | 1 | 32 | 128 | 952.5 | 72.47 | 12.45 |
| 3898442 | 32 | 2 | 16 | 128 | 874.3 | 73.04 | 11.50 |
| 3898442 | 64 | 2 | 32 | 128 | 1,041.5 | 133.45 | 18.64 |
| 3898442 | 64 | 4 | 16 | 128 | 952.1 | 140.24 | 19.47 |

The [separate 16-slot tile probe](expert_tiles.csv) helps explain this trend. Two schedulers processed 69,888 useful W13 and W2 decode rows in 37,358 expert tiles, or 1.87 rows per tile. With one scheduler per slot each tile contained one useful row. Each team also had fewer workers, so these counts alone cannot isolate the effect of batching.

**Pairing schedulers.** Job 3898653 kept 16 slots and allowed pairs to cooperate on QKV through W_O, W13 through W2 and the LM head. Each row compares the same build with sharing off and on.

| Schedulers | Slots per scheduler | Workers | Off, tokens/s | 10 µs, tokens/s |
|---:|---:|---:|---:|---:|
| 2 | 8 | 128 | 738.2 | 809.0 |
| 4 | 4 | 128 | 642.2 | 688.6 |
| 8 | 2 | 124 | 474.3 | 558.2 |
| 16 | 1 | 116 | 350.7 | 399.4 |

**One scheduler per slot still allowed near-synchronization.** Job 3898670 let all 16 schedulers form groups with four-token prefill chunks. At 10 µs, 63,729 offers formed 4,947 groups over three measured counter runs. The longest response needed 17 passes (eight prompt chunks and nine further decode steps). Each pass had 97 sharing points. The observed group count reached the minimum of 17 × 97 × 3. There was no mandatory global barrier, yet the shared operations behaved like synchronized execution on this workload.

Job 3898078 also tested 64 slots with four-token chunks and 16, 20, 24 and 32 schedulers. Throughput fell from 383.0 to 249.1 tokens/s across those endpoints. That early build did not record TTFT or TPOT.

## What would isolate the cost of independent slots?

In job 3898780, a separate program counter per slot reached 775.8 tokens/s and the grouped build reached 815.7. The two runs used different partner windows (10 and 5 µs), families eligible for cooperation and root admission rules. The per-slot scheduler still issued one family at a time. **The 4.9% gap cannot be assigned to slot independence.** A controlled comparison would fix worker assignment, operator kernels, admission, sharing and prefill capacity, then vary only the rule for advancing a ready slot.

## Measurement and verification

- January 1, 2027. One GH200 per job. All 48 layers of Qwen3-30B-A3B, actual routing, offline arrivals at time zero, 32 prompt tokens per request. The 16, 32 and 64 request sets generated 107, 159 and 420 tokens including EOS. The 64-request results compare binned configurations only.
- GPU elapsed time covers prefill and decode through shutdown, excluding model loading and compilation. Virtual time was off. Throughput is generated IDs divided by that interval. Medians use three trials per build after warmup, or seven for jobs 3898780 and 3898883.
- Separate timestamp builds measure mean TTFT from preparation and mean TPOT across requests with at least two outputs. Each request contributes its own mean gap. Blank fields indicate an unavailable measurement or an inapplicable counter.
- In [trials.csv](trials.csv), `code` identifies the actual build and `setting` pairs a timing build with its uninstrumented counterpart. For the native row `controllers` counts 16 scheduler warps in four blocks. For binned runs it counts scheduler blocks.
- Run `python3 summarize.py` here to regenerate [summary.csv](summary.csv). The script checks reported completion, output agreement and throughput, then separates the latency probes from the timed runs. The archive contains measurements from experimental builds. The runtime on this branch remains Patch 3C.
