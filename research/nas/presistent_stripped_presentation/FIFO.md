# How the binned scheduler uses its FIFO

Each nonempty bin has a linked list of members. One scheduler owns all the lists.

[The reference below](#1-what-the-fifo-stores) gives the memory layout and costs for 48-layer Qwen.

## Two slots at the whiteboard

A and B each have one token. Suppose A ranks experts 7 then 11. B ranks 11 then 7. Both reach W13 in the same decision. We enqueue A first. Each expert bin needs two members.

`A0` means A's first choice, `A1` its second. The number in brackets is the FIFO link index.

```text
                 head        tail
Expert  7        A0 [0]  →   B1 [5]
Expert 11        A1 [1]  →   B0 [4]
```

| Step | What changed | W13 branches left per slot |
|---|---|---:|
| [Append both tokens](experimental_moe_fifo.h#L44) | Each expert has two members. | 2 |
| [Select 7](experimental_moe_fifo.h#L85) | Same time, smaller key wins. Both lists stay intact. | 2 |
| [Remove 7](experimental_moe_fifo.h#L135) | One descriptor holds A0 and B1. | 2 |
| Select and remove 11 | Another holds A1 and B0. Both lists are empty. | 2 |

**After dispatch, both lists are empty. Can SiLU start?**

| What the scheduler retires | What changed | W13 branches left per slot |
|---|---|---:|
| [Expert 7](experimental_moe_runtime.cuh#L526) | Each slot has one result. Both still need expert 11. | 1 |
| Expert 11 | Each slot can release its own SiLU. | 0 |

Now give B experts 13 and 7. A and B still share 7. If 7 and 11 finish first, A can start SiLU while B waits for 13.

**Where did index 5 come from?** In the [two-slot example](example/block.py#L33), assume one token position per slot, two expert choices and a compiled branch stride of four. B's second choice uses link `1 × 4 + 1 = 5`. Its W13 output uses row `1 × 2 + 1 = 3`. The FIFO reserves space for KV heads too.

## 1. What the FIFO stores

The rest of this page uses the 48-layer Qwen configuration with 16 slots, four token positions per slot, top-8 routing and four KV heads.

[ExperimentalMoeFifo](experimental_moe_types.h#L209) holds three groups of metadata.

- **Bin directory** — `head[key]` and `tail[key]` identify the first and last waiting members. `active_position[key]` locates the bin's record in the active array.
- **Member links** — `next[member]` identifies the next waiting member of the same bin.
- **Nonempty bins** — The winner scan visits `active[0]` through `active[active_count - 1]`. Each record holds the fields used to decide eligibility and priority.

```cpp
struct ExperimentalMoeFifo {  // Example sizes for S=16, P=4, M=8, 1024 op IDs, 128 experts.
  ExperimentalMoeActiveBin active[EXPERIMENTAL_MOE_PENDING_ROWS];   // 512 x 32 B = 16 KiB
  // Zero means empty; otherwise position+1. Reset invalidates stale records.
  uint32_t active_position[EXPERIMENTAL_MOE_SELECTION_BINS];        // 131072 x 4 B = 512 KiB
  uint32_t head[EXPERIMENTAL_MOE_SELECTION_BINS];                   // 131072 x 4 B = 512 KiB
  uint32_t tail[EXPERIMENTAL_MOE_SELECTION_BINS];                   // 131072 x 4 B = 512 KiB
  uint32_t next[EXPERIMENTAL_MOE_PENDING_ROWS];                     // 512 x 4 B = 2 KiB
  uint32_t active_count;                                            // 4 B
};
```

## 2. Bin keys and member indices

A **key** answers “Which bin?” A **member index** answers “Which piece of the slot's work?” The scheduler needs both when it [appends a member](experimental_moe_runtime.cuh#L116).

### Bin key

```cpp
key = op_id * 128 + expert;
```

The [host assigns four projection IDs per layer](experimental_moe_host.cuh#L220). Other operation families receive IDs after the projection IDs. Operations without routing use expert zero.

| Operation | op_id | Expert | Key |
|---|---:|---:|---:|
| Layer 0 W13 | 0 | 7 | 7 |
| Layer 0 W13 | 0 | 10 | 10 |
| Layer 0 W2 | 1 | 7 | 135 |
| Layer 1 W13 | 4 | 7 | 519 |

### Member index

[experimental_moe_member_index()](experimental_moe_fifo.h#L17) flattens three zero-based indices.

```cpp
member = (slot * P + token) * M + branch;
```

`P = 4` is the chunk capacity. The [branch stride](experimental_moe_types.h#L45) is `M = max(top_k, num_kv_heads) = max(8, 4) = 8`. Each slot has room for 32 links. A slot uses the same links for successive operations.

| Slot | Token | Branch | Member index |
|---:|---:|---:|---:|
| 2 | 0 | 1 | 65 |
| 0 | 0 | 3 | 3 |
| 5 | 0 | 0 | 160 |

### Why a KV head is a branch

A branch identifies a piece of work that can finish independently within one logical operation. Its meaning depends on the operation.

| Operation | Meaning of branch | Members per slot for 4 prefill tokens | Members per slot for decode |
|---|---|---:|---:|
| RMSNorm | Always 0 | 4 | 1 |
| W13 or W2 | Zero-based rank among the token's top-8 experts | 32 | 8 |
| Attention | KV head index, 0 through 3 | 4 | 4 |

For attention, the [host checks the cache head count against `NAS_ATTENTION_KV_HEADS`](experimental_moe_host.cuh#L419) and sets `op.num_branches = heads`. Each KV head handles its own K/V slice and the query heads that share it. In Qwen, 32 query heads share 4 KV heads, so each member handles 8 query heads.

Each head processes **all active tokens in the chunk**. [experimental_moe_member_rows()](experimental_moe_types.h#L142) therefore returns 1 for attention. Token index 0 identifies the chunk base. All four heads for slot 2 enter the same attention bin under expert zero.

```text
(slot 2, token 0, branch 0)  →  member 64  →  KV head 0
(slot 2, token 0, branch 1)  →  member 65  →  KV head 1
(slot 2, token 0, branch 2)  →  member 66  →  KV head 2
(slot 2, token 0, branch 3)  →  member 67  →  KV head 3
```

With the same slot and token index, omitting the branch would give all four heads the same member index. The FIFO would reject the second append as a duplicate. The [worker passes the branch to the attention task](experimental_moe_runtime.cuh#L349) through `kv_idx`. One worker processes the members of a descriptor in sequence. If the four heads span descriptors, [the slot's completion counter](experimental_moe_runtime.cuh#L526) still releases W_O only after all four finish.

## 3. Follow three members through one expert bin

Suppose the three example W13 members route to layer 0, expert 7, in order 65, 3, 160. The branch ranks differ because each token can rank expert 7 differently.

```text
fifo.head[7]                                       fifo.tail[7]
     │                                                  │
     ▼                                                  ▼
┌─────────────┐          ┌─────────────┐          ┌─────────────┐
│  member 65  │ ───────► │  member 3   │ ───────► │ member 160  │
│  next = 3   │          │ next = 160  │          │ next = END  │
└─────────────┘          └─────────────┘          └─────────────┘
```

The [append helper](experimental_moe_fifo.h#L44) produces these values in preallocated arrays.

```cpp
fifo.head[7]   = 65;
fifo.tail[7]   = 160;
fifo.next[65]  = 3;
fifo.next[3]   = 160;
fifo.next[160] = UINT32_MAX;
```

`UINT32_MAX` marks the end of a live list. [`EXPERIMENTAL_MOE_FIFO_DETACHED`](experimental_moe_fifo.h#L15) marks a member outside every bin. That distinction lets the scheduler detect a duplicate append even for the last member. The activation values stay in their GPU buffers.

## 4. What the scheduler reads to pick a bin

Each nonempty bin has one [32-byte record](experimental_moe_types.h#L196). The [scheduler](experimental_moe_fifo.h#L85) can choose a bin without following any member links.

```cpp
struct ExperimentalMoeActiveBin {
  uint64_t oldest, timeout_ns;   // 8 B each
  uint32_t key, threshold;       // 4 B each
  uint16_t count, reserved16;    // 2 B each
  uint32_t reserved32;           // 4 B
};
```

| Field | Offset | Size | Meaning |
|---|---:|---:|---|
| `oldest` | 0 | 8 B | Readiness timestamp of the head member, in ns |
| `timeout_ns` | 8 | 8 B | Maximum wait before the deadline trigger, in ns |
| `key` | 16 | 4 B | Operation and expert encoded together |
| `threshold` | 20 | 4 B | Member count that makes the bin eligible |
| `count` | 24 | 2 B | Current number of waiting members |
| `reserved16` | 26 | 2 B | Explicit padding |
| `reserved32` | 28 | 4 B | Explicit padding |

For example, with `fifo.active_count = 3`, the scan visits the following records. Times are shown in µs for readability.

| Active index | Key | Count | Oldest | Threshold | Timeout |
|---:|---:|---:|---:|---:|---:|
| 0 | 7 | 3 | 100 µs | 8 | 1,000 µs |
| 1 | 135 | 5 | 120 µs | 8 | 1,000 µs |
| 2 | 519 | 2 | 150 µs | 8 | 1,000 µs |

`active_position` maps a key back to its record. Zero means empty, so the scheduler stores the array index plus one.

```cpp
fifo.active_position[7]   = 1;  // active[0]
fifo.active_position[135] = 2;  // active[1]
fifo.active_position[519] = 3;  // active[2]
```

At 1,100 µs, bin 7 reaches its deadline with three members. If a descriptor is available, it takes all three. [Commit](experimental_moe_fifo.h#L172) moves the last record, key 519, into index 0. The scheduler sets `active_position[519] = 1`, `active_position[7] = 0` and `active_count = 2`. Moving the record leaves bin 519's linked list intact.

On a partial dispatch, the record stays in place. The scheduler advances the head, refreshes `oldest` from the new head and decreases `count`. The tail stays at the last waiting member.

### Why store these fields together?

The older implementation loaded a key first, then used it to read three other arrays.

```cpp
key       = fifo.active[i];
count     = fifo.count[key];
oldest    = fifo.oldest[key];
threshold = operators[key / 128].threshold;
timeout   = operators[key / 128].timeout_ns;
```

In this version, the scheduler reads adjacent fields in one record.

```cpp
auto const &bin = fifo.active[i];
key       = bin.key;
count     = bin.count;
oldest    = bin.oldest;
threshold = bin.threshold;
timeout   = bin.timeout_ns;
```

The scheduler copies the threshold and timeout into a record when its bin first becomes nonempty. This removes key-dependent lookups from the winner loop. The scheduling rule stays the same.

## 5. Memory footprint for 16 slots

```text
EXPERIMENTAL_MOE_PENDING_ROWS   = 16 slots × 4 positions × 8 branches = 512
EXPERIMENTAL_MOE_SELECTION_BINS = 1,024 operator IDs × 128 experts = 131,072
```

The 1,024 operator IDs represent allocated capacity. The arrays reserve space for unused IDs and for all 128 expert keys even when an operation such as RMSNorm uses only expert zero.

| FIFO field | Entries | Bytes per entry | Total |
|---|---:|---:|---:|
| `active` | 512 | 32 | 16 KiB |
| `active_position` | 131,072 | 4 | 512 KiB |
| `head` | 131,072 | 4 | 512 KiB |
| `tail` | 131,072 | 4 | 512 KiB |
| `next` | 512 | 4 | 2 KiB |
| `active_count` | 1 | 4 | 4 B |
| Trailing padding for 8-byte alignment | | | 4 B |
| **Total `sizeof(ExperimentalMoeFifo)`** | | | **1,591,304 B** |

**The bin directory accounts for 1.5 MiB, about 98.8% of the FIFO.** Every nonempty bin needs at least one member, so at most 512 bins can be active here. The three directory arrays scale with the number of possible keys. The active record array and member links scale with the number of possible members.

## 6. Scheduler work

A bin becomes eligible when its count reaches the threshold or its oldest member reaches the deadline. The scheduler chooses the oldest eligible head, breaking ties by smaller key. It takes up to 16 members from that bin in FIFO order.

| Operation | Cost |
|---|---|
| Append a member | O(1) |
| Find the winning bin | O(number of nonempty bins) |
| Collect the selected members | O(batch size) |
| Validate and detach selected members | O(batch size) |
| Remove an empty bin from the active array | O(1) |

[Selection](experimental_moe_fifo.h#L73) reads the active records and follows the winning list. [Commit](experimental_moe_fifo.h#L135) detaches the members after the descriptor has captured them. The slot's completion count changes later, when the worker reports completion. Only the [reset path](experimental_moe_fifo.h#L25) needs to initialize the whole directory.
