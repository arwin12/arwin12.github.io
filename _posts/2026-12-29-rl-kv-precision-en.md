---
layout: post
title: "The Post-Training Era: RL Infrastructure, KV Economics, and Low-Precision Numerics"
---

> **Volume II** of the [*Path to AI Infra Expertise*](/2026/12/29/ai-infra-expert-path-en.html) series (Tier 2: RL infrastructure, KV economics, low-precision numerics).
> 中文版：[《后训练时代：RL 基础设施、KV 经济学与低精度数值》](/2026/12/29/rl-kv-precision.html)
>
> Tier 1 was about pushing known things to their limit. This volume is about **an industry rewriting the problem statement.** None of these three areas has a settled answer yet — which is precisely why they are valuable.
>
> Companion tools (zero dependencies, run as-is):
> [`rlplace.py`](https://github.com/arwin12/arwin12.github.io/blob/main/tools/rlplace.py) ·
> [`kvcalc.py`](https://github.com/arwin12/arwin12.github.io/blob/main/tools/kvcalc.py) ·
> [`fp8sim.py`](https://github.com/arwin12/arwin12.github.io/blob/main/tools/fp8sim.py)
>
> Every tool takes `--lang en`; that is the mode used for all output quoted in this article. Without it they print Chinese. The numbers are the same either way.

---

## Prologue: Three Paradigm Shifts

Each of this volume's three topics corresponds to a shift that is happening right now:

| | Old paradigm | New paradigm |
|---|---|---|
| **RL infrastructure** | The inference engine is a product | **The inference engine is a component inside a training system** |
| **Inference serving** | Throughput is set by batch size | **Throughput is set by KV cache hit rate** |
| **Numerical precision** | Lowering precision is an inference-time optimization | **Low precision is the default starting point for training** |

Every shift invalidates old experience. That is why these three areas are "short of people" — not because there are few engineers, but because **the ones with experience have to unlearn first.**

---

# Part I — RL Post-Training Infrastructure

## 1.1 How the Inference Engine Became a Training Component

Before 2023, training and inference were two worlds. Training teams used Megatron/DeepSpeed, inference teams used TensorRT/vLLM, and the two groups barely spoke.

RLHF tore the wall down. One RL step looks like this:

```
(1) generate a batch of responses with the current policy   <- INFERENCE
(2) score those responses with a reward model               <- INFERENCE
(3) update the policy with those scores                     <- TRAINING
(4) sync the new weights back into the inference engine     <- A NEW PROBLEM
(5) back to (1)
```

**Step (4) is genuinely new, and it is the one most often botched.**

Then reasoning models (long CoT) after 2024 amplified the problem by an order of magnitude: generation length went from hundreds of tokens to thousands or tens of thousands. **Rollout went from one stage of the RL loop to over 70% of its wall-clock time.**

So the system's center of gravity moved: **the core problem of RL infrastructure is not "how to train" but "how to generate efficiently, and how to keep generation and training from waiting on each other."**

## 1.2 The First Decision: Colocate or Disaggregate

This is the first fork in RL system design.

**Colocate.** All GPUs alternate between two jobs. Everyone does rollout; when that finishes, free the inference engine's memory, load the training engine for backprop, then switch back.

- Pro: fewer GPUs, weight sync travels over intra-node NVLink
- Con: two **engine switches** per step (memory shuffling, KV cache rebuild, CUDA context switch), and the training engine's memory sits idle during rollout

**Disaggregate.** Some GPUs permanently host the inference engine, others the training engine.

- Pro: the two sides can pipeline and overlap, each with its own optimal parallelism
- Con: weight sync crosses machines, and a wrong split leaves one side idle

Let the tool do the arithmetic:

```bash
python3 rlplace.py --gpus 256 --params 70e9 \
    --prompts 1024 --samples 8 --gen 4096 \
    --roll-tps 900 --train-tps 1800
```

```
RL step size: 1024 prompts x 8 samples x 4096 tokens = 33.55 M tokens / step

[2] Colocate: all GPUs alternate between rollout and training
  rollout           : 2 m 25 s
  long-tail wait     : 51.0 s   (the slowest sample holds up the batch)
  training          : 1 m 12 s
  weight sync        : 0.3 s
  engine switch      : 15.0 s   (memory shuffle / KV cache rebuild)
  per step           : 4 m 44 s   -> 12.6 steps/h

[3] Disaggregate: separate rollout and training pools
  optimal split      : rollout 187 GPUs / training 69 GPUs  (73% : 27%)
  after overlap      : 4 m 30 s  (pools in parallel, take max)
  per step           : 4 m 32 s   -> 13.2 steps/h

Conclusion
  1. async disaggregated  4 m 30 s/step     13.3 steps/h   1.00x
  2. disaggregated        4 m 32 s/step     13.2 steps/h   1.01x
  3. colocated            4 m 44 s/step     12.6 steps/h   1.05x
```

**This result is far subtler than "disaggregation wins," and it is worth reading carefully:**

Disaggregation beats colocation by only 5%. Why so little? Because **the gain comes from overlap, and the ceiling on overlap is set by how balanced the two pools are.** The optimal split already tuned them to nearly equal time (4m29s vs 4m30s), so total = max = 4m30s. Colocation is a sum: 2m25s + 1m12s = 3m37s, reaching 4m44s only after the long tail and switching.

**The real conclusion is that the split ratio must track the workload.** When generation length goes from 4096 to 16384, the rollout/train ratio changes, and a fixed split immediately leaves one side idle.

> **A usage note that must be emphasized:** `--roll-tps` and `--train-tps` must be **measured on your own cluster**. Borrowed numbers will skew the conclusion entirely. This tool's value is in getting the structure right, not in guessing your parameters for you.

**Rules of thumb:**

| Rollout share of pure compute time | Recommendation |
|---|---|
| < 40% | **Colocate.** Disaggregation saves little and adds a cross-machine sync |
| 40%–70% | **Disaggregate** — maximum overlap benefit |
| > 70% | Forget placement; **optimize the rollout engine itself** (prefix caching, speculative decoding) for a much larger win |

## 1.3 Weight Sync: The Most Underestimated Item

At the end of every RL step, new weights move from the training engine to the inference engine. It sounds like a copy. It is the dirtiest part of the system.

**The difficulty is that the two sides have completely different layouts:**

- Training engine (Megatron): TP=8, PP=4; weights split by column and by layer, possibly sharded further by ZeRO
- Inference engine (vLLM): TP=2; weights split differently, with operator fusion applied (QKV's three matrices merged into one)

So this is not a copy. It is a **reshard + format conversion + cross-process transfer.**

The tool gives the magnitude:

```
[1] weight sync cost
  weight volume          : 130.4 GiB
  intra-node NVLink      : 0.31 s   (450 GB/s)
  cross-node RDMA        : 2.80 s   (50 GB/s effective)
  naive (disk + reload)  : 140 s    <- the real state of many open-source implementations
```

**0.3 seconds versus 140. A factor of 450. And you pay it every single step.**

The naive path is: training engine gathers all weights to rank 0 → writes a file → inference engine reads the file → reshards → uploads H2D. Every step is a bottleneck.

**Three points for doing it right:**

1. **Never touch disk.** Transfer point-to-point between GPUs with NCCL. Training rank *i* knows exactly which position on inference rank *j* its shard belongs to.
2. **Never gather everything.** Precompute a reshard map (which block goes where), then let each rank send its own, so bandwidth runs in parallel.
3. **Update in place.** The inference engine's weight tensors keep their addresses and receive data directly. Do not reallocate — that triggers CUDA allocator synchronization and risks fragmentation.

```python
# Skeleton of weight sync. A real implementation handles TP/PP dimension
# mapping; this shows only the core idea.
class WeightSyncer:
    def __init__(self, train_model, infer_engine, group):
        self.group = group
        # Build the map ONCE at startup:
        # (training param name, slice range) -> (inference rank, tensor, offset)
        self.plan = self._build_reshard_plan(train_model, infer_engine)

    @torch.no_grad()
    def sync(self, train_model):
        """Called once per step. Key: no disk, no CPU hop, no reallocation."""
        handles = []
        for item in self.plan:
            src = item.get_train_slice(train_model)   # a GPU view, zero copy
            # Fire asynchronously so multiple links saturate at once
            h = dist.isend(src, dst=item.dst_rank, group=self.group)
            handles.append(h)
        for h in handles:
            h.wait()
        # The inference side irecv's into ALREADY EXISTING weight tensors, in place
```

**Measurement advice:** put a timer around weight sync in your RL system and divide by total step time. **If it exceeds 5%, that is your top optimization target** — ahead of any algorithmic tuning.

## 1.4 The Long Tail: 1% of Samples Eat 20% of Throughput

This is the most concrete pain point in long-CoT RL.

A batch of 8192 samples with a median generation length of 2000 tokens, but 1% of samples run to 20000. Under synchronous RL, **the entire batch waits on that 1%.**

The cost, computed:

```
  long-tail cost: at tail=0.35, this consumes 51.0 s/step.
  with partial rollout compressing the tail to 0.05:
    colocated step 4 m 44 s -> 4 m 01 s, 18% faster
```

**18% faster, with no new hardware and no model changes.**

**Three remedies, ordered by implementation difficulty:**

**(1) Partial rollout**

Truncate at a time limit, save the unfinished samples along with their KV cache state, and continue generating next step.

- Implementation cost: moderate. You need to save and restore generation state.
- Side effect: a single sample spans multiple steps, so policy versions become inconsistent and the algorithm side must handle it.

**(2) Length-bucketed scheduling**

Use a cheap predictor (prompt length, historical statistics) to split samples into "probably short" and "probably long," and batch them separately. The short group finishes fast and releases resources; the long group runs on its own.

- Implementation cost: low. A pure scheduling change.
- Effect: eliminates the padding waste and tail idling that come from mixing lengths in one batch.

**(3) Asynchronous off-policy**

Remove the synchronization barrier entirely. The rollout pool generates continuously, the training pool consumes continuously, and a queue decouples them.

```
  async disaggregated: 4 m 30 s/step -> 13.3 steps/h
  >> the sync barrier disappears; weight sync hides entirely behind rollout.
```

- Implementation cost: high.
- **The price is algorithmic:** rollout uses weights from one or two steps ago, so the data is off-policy relative to the current policy and needs importance-sampling correction. Past some staleness threshold, convergence degrades.

> **This is the intersection of algorithms and systems, and currently the most valuable area in RL infrastructure.** Pure systems people cannot do it (they do not know the staleness tolerance); pure algorithms people cannot either (they do not know how to build the pipeline). Very few can do both.

## 1.5 Agentic RL: An Entirely New Infrastructure Problem

Tool-use RL — teaching a model to use search, code execution, a browser — creates a problem that has nothing to do with GPUs: **you need thousands of isolated sandbox environments.**

One step might execute 8192 code sandboxes concurrently. That is not GPU scheduling; it is:

- **Container orchestration**: sub-second startup and teardown, image prewarming
- **Security isolation**: model-generated code is untrusted and needs strong isolation like gVisor/Firecracker, not ordinary containers
- **Elastic scaling**: load pulses with the step cycle; you cannot provision for peak permanently
- **Timeouts and idempotency**: environments must be safely killable and replayable
- **State management**: how to maintain session state across multi-turn tool calls

**There is almost no public engineering experience here yet**, and it is becoming the real bottleneck for training agentic models. For anyone with a cloud infrastructure background this is an obvious entry point — **your existing container, isolation, and autoscaling experience is directly transferable and scarce here.**

## 1.6 Part I Checklist

- [ ] Instrument your RL system with four separate timers: rollout / train / weight sync / engine switch
- [ ] Feed your measured `roll-tps` and `train-tps` into `rlplace.py` and see how far your current split is from optimal
- [ ] Collect the rollout length distribution, compute p50 / p99 / max, quantify the long-tail cost
- [ ] Read veRL's or OpenRLHF's placement strategy and weight sync implementation

---

# Part II — The KV Economics of Inference

## 2.1 Throughput's Determining Factor Has Changed Three Times

**Generation 1 (pre-2022): static batching**

Collect requests into a batch, run them together, return when all have finished. Short requests die waiting on long ones; GPU utilization in the single digits.

**Generation 2 (2023): PagedAttention + Continuous Batching**

- **Continuous Batching**: a request leaves the batch the moment it finishes, and a new one takes its slot immediately. No more waiting for the whole batch.
- **PagedAttention**: KV cache stops reserving large contiguous blocks and is paged like OS virtual memory, eliminating internal fragmentation. The vLLM paper measured that in prior systems only **20.4%–38.2%** of KV memory actually held token state, the rest lost to reservation and fragmentation; after paging, waste drops below 4%.

The core insight of this generation is decode's arithmetic intensity:

```bash
python3 roofline.py decode --params 70e9 --gpu h100 --tp 2 --bs 32
```

```
  arith intensity : 32.00 FLOP/Byte
  balance point   : 295.2 FLOP/Byte
  verdict         : MEMORY-BOUND
  achievable      : 107.2 TFLOPS  = 10.8% of peak
  TPOT floor      : 20.90 ms/token  -> 48 tok/s single stream
  batch to saturate compute ~= 295  (= balance point)
```

**At batch=1 the arithmetic intensity is 1 FLOP/Byte** (each 2-byte BF16 weight participates in one multiply-add = 2 FLOP). The balance point is 295. **So batch=1 decode can use 1/295th of an H100's compute.**

And doubling the batch **adds no weight traffic** — one weight read is shared by all requests. **That is the entire economic basis of continuous batching**: piling on batch is the only way to make decode efficient.

**Generation 3 (2024–present): KV cache economics**

Once agents and multi-turn conversation became the dominant workload, the rules changed again. **Prefix overlap between requests routinely exceeds 80%** — the same system prompt, the same tool definitions, the same conversation history, prefilled over and over.

At that point throughput is no longer set by batch size but by **whether the router can send a request to the instance that already holds its prefix.**

> **The objective function of load balancing changed from "who is least busy" to "who has the cache."**
>
> This is the most important paradigm shift in inference systems in two years, and plenty of teams still run round-robin gateways.

## 2.2 Lesson One: Which Hits the Ceiling First, Memory or Bandwidth?

This is the first question to answer when designing an inference service, and the answer is often surprising.

```bash
python3 kvcalc.py capacity --model llama3-70b --gpu h100 --tp 4
```

```
weights (group)    : 131.50 GiB  / total VRAM 298.0 GiB
KV space available : 136.72 GiB  (at 90% utilization)
KV per token       : 320.0 KiB (group) / 80.0 KiB (per GPU)
GQA compression    : 8x   (q_heads 64 : kv_heads 8)

seq length     KV per request  concurrency
--------------------------------------------
1024                 0.31 GiB          437
4096                 1.25 GiB          109
8192                 2.50 GiB           54
32768               10.00 GiB           13
131072              40.00 GiB            3

batch to saturate compute ~= 295 (balance point).
At seq=8192 memory allows only 54 concurrent requests.
>> Memory hits the ceiling first: you will never reach compute saturation.
   This machine works for its KV cache.
```

**54 < 295.** At 8K context, memory allows 54 concurrent requests while saturating compute needs 295. **This four-GPU H100 box can never become compute-bound — its bottleneck is KV memory.**

That conclusion directly sets the optimization order: **quantize KV > quantize weights > buy more compute.** Putting a B200 (2.3× the compute) in this machine returns almost nothing, because compute was never the limit.

### The Value of GQA, in Numbers

The same 70B model without GQA (kv_heads = q_heads = 64):

```bash
python3 kvcalc.py capacity --model mha-70b-nogqa --gpu h100 --tp 4
```

```
KV per token       : 2560.0 KiB (group) / 640.0 KiB (per GPU)   <- 8x the GQA build
GQA compression    : 1x   (q_heads 64 : kv_heads 64)

seq length     KV per request  concurrency
--------------------------------------------
8192                20.00 GiB            6   <- the GQA build gets 54
32768               80.00 GiB            1
131072             320.00 GiB            0   <- does not fit at all
```

**At 8192 context: 54 concurrent vs 6. At 128K: 3 vs 0.**

GQA is not a minor optimization. **It is the precondition for long-context serving existing at all.** Understand that and you understand why work like MLA (DeepSeek's multi-head latent attention) that compresses KV further is so valuable — it does not buy a few percent, it buys an order of magnitude in serving capacity.

## 2.3 TTFT and TPOT: Two Entirely Different Physical Constraints

```bash
python3 kvcalc.py latency --model llama3-70b --gpu h100 --tp 4 --prompt 4000 --bs 32
```

```
--- TTFT (time to first token, compute-bound) ---
  Prefill FLOPs   : 5.648e+14  (= 2 x 70.6B params x 4000 tokens)
  physical floor  : 142.8 ms   (TP=4, peak 989 TFLOPS/GPU)
  at 55% efficiency : 259.6 ms

--- TPOT (time per output token, bandwidth-bound) ---
  weight traffic  : 32.88 GiB
  active KV read  : 10.08 GiB  (batch=32, mean context 4128)
  total per step  : 42.95 GiB
  physical floor  : 13.77 ms/token  -> 73 tok/s per stream
  cluster thruput : 1278 tok/s
  KV share of step: 23.5%
```

**The two metrics obey different physical laws, so their remedies differ completely:**

| | TTFT | TPOT |
|---|---|---|
| Bound by | **compute** | **bandwidth** |
| Grows with | prompt length (at least linearly; attention's O(n²) makes it steeper) | batch and context length |
| Adding TP GPUs | helps (compute doubles) | helps (bandwidth doubles) |
| Adding batch | worse | **unchanged** (weight traffic is shared) |
| Quantizing weights | small gain | **large gain** |
| Quantizing KV | none | large gain at long context |

**One key criterion is in that output: `KV share of step traffic: 23.5%`.**

- KV share < 50% → weights dominate bandwidth → **quantize weights first**
- KV share > 50% → KV dominates → **quantize KV first**, and KV quantization usually hurts accuracy far less than weight quantization

Many teams reach for INT4 weight quantization immediately, but if their workload is long-context, KV is the bulk and weight quantization returns much less. **Compute first, then optimize.**

## 2.4 Prefix Caching: From Optimization to Architectural Center

```bash
python3 kvcalc.py prefix --model llama3-70b --gpu h100 --tp 4 --prompt 8000 --hit 0.8
```

```
  TTFT, no cache  : 519 ms
  TTFT, cached    : 104 ms   (only the remaining 1599 tokens are prefilled)
  TTFT reduction  : 80.0%
  KV to cache     : 1.95 GiB / session
```

**An 80% hit rate drops prefill compute demand to 20%.** In agent workloads this is not theoretical — one agent's system prompt plus tool definitions is often several thousand tokens, identical on every turn.

### Deciding on Tiered KV Storage

What if the cache does not fit? Put it on slower media. But reading back from slow media may be worse than recomputing. The tool finds the break-even:

```
  break-even bandwidth : 9.2 GB/s  <- aggregate; below this, recompute instead

  medium (aggregate bw)              GB/s     fetch 1 token   verdict
  --------------------------------------------------------
  HBM                        3350.0     0.0001 ms   worth it
  DRAM PCIe5 x16               55.0     0.0060 ms   worth it
  local NVMe, single drive      7.0     0.0468 ms   recompute instead
  local NVMe, 4-drive stripe   28.0     0.0117 ms   worth it
  remote RDMA, single 400G     50.0     0.0066 ms   worth it
  remote RDMA, 4 rails        200.0     0.0016 ms   worth it
```

**What to remember is the break-even bandwidth: 9.2 GB/s.** Caching only makes sense if fetching beats recomputing; below that number, let the GPU recompute.

**And here is a trap that is extremely easy to fall into: bandwidth must be counted in aggregate.** At TP=4 each GPU fetches only its own quarter of the KV, in parallel across its own drive and NIC. Counting single-device bandwidth yields the conclusion "local NVMe loses to recompute" — but while one 7 GB/s drive loses, a 4-drive stripe (28 GB/s, a common GPU-node configuration) wins comfortably. **A single unit-of-account error flips the conclusion completely.**

> I fell into this one myself. The first version of this table counted a single link, so I wrote up "local NVMe loses to recompute" as a counterintuitive finding. On review it turned out the counterintuitive thing was not the hardware — it was my arithmetic.

So why do Mooncake, LMCache and similar systems still use "DRAM + a remote RDMA pool" rather than local SSD? **Not because of bandwidth**, but for three other reasons:

1. **Latency, especially tail latency** — KV blocks are small random reads, and SSD IOPS and p99 look far worse than sequential bandwidth
2. **Cost per byte versus hit rate** — DRAM is fast and expensive, SSD cheap and slow; only tiering gets both
3. **Cross-node sharing** — the decisive one. **A local disk's cache serves only that machine; a remote pool lets the whole cluster reuse one copy of a prefix.** Under agent workloads, dozens of instances may need the same system prompt simultaneously

> **So do not memorize the conclusion; memorize the method and its unit of account.** Switch to a model with larger KV (an older MHA model, say) and recompute cost stays fixed while transfer cost grows 8×, moving the break-even. Recompute it for every configuration.

### Cache-Aware Routing

With a cache in play, the gateway has to change. The core logic:

```python
def route(request, instances):
    """Cache-aware routing. The fundamental difference from traditional load
    balancing: 'how much of my prefix does this instance already hold'
    becomes the primary metric."""
    prefix_hash = rolling_hash(request.prompt)   # block hashing, for partial matches

    best, best_score = None, -1
    for inst in instances:
        # (1) how many tokens of my prefix this instance has cached
        hit_tokens = inst.cache_index.longest_prefix_match(prefix_hash)
        # (2) but do not pile everything onto one instance; account for load
        load_penalty = inst.pending_tokens / inst.capacity

        # The benefit of a hit is prefill time saved -- directly comparable
        score = hit_tokens * PREFILL_MS_PER_TOKEN - load_penalty * QUEUE_PENALTY_MS
        if score > best_score:
            best, best_score = inst, score
    return best
```

**Design points:**

- **Block hashing, not whole-prompt hashing.** A whole-prompt hash only matches exactly; blocks (say 256 tokens each) enable longest-prefix matching.
- **The load penalty is mandatory.** Without it every request stampedes to the instance with the fullest cache and crushes it. This is the most common way this design fails in practice.
- **The cache index must be centralized or broadcast.** The gateway needs to know what each instance holds, which is itself a distributed state synchronization problem.

## 2.5 PD Disaggregation: A Widely Misapplied Technique

Prefill and decode have opposite characteristics (one compute-bound, one bandwidth-bound), so splitting them into separate pools with separate optimal configurations sounds obviously right.

But do the arithmetic first:

```bash
python3 kvcalc.py pd --model llama3-70b --gpu h100 --tp 4 --prompt 8000 --link 400
```

```
  KV to transfer  : 2.44 GiB
  transfer time   : 52.4 ms
  prefill itself  : 519.2 ms
  transfer/compute: 10.1%
  >> Transfer overhead is acceptable. The gains from PD disaggregation:

  On units: the transfer time above counts a SINGLE LINK, which is conservative.
  If each of the TP=4 GPUs transfers over its own NIC, divide by 4:
    52.4 ms -> 13.1 ms, transfer/compute 10.1% -> 2.5%
```

**The same unit-of-account issue applies here, with even bigger impact.** Before judging PD disaggregation, confirm how many rails your instances actually have — 10.1% on a single link, 2.5% across four. **That one fact moves the conclusion from "barely acceptable" to "clearly worth it."**

**But the tool offers a more important insight:**

```
  Note: both scale linearly with prompt length P, so this ratio is
  INDEPENDENT OF PROMPT LENGTH. It depends only on
  (KV bytes per token / interconnect bandwidth) vs (2N / compute).
  I.e. what decides PD disaggregation is MODEL STRUCTURE AND NETWORK,
  not workload length.
  Higher GQA compression (smaller KV) and faster interconnect make it
  more worthwhile. Old MHA model + 100G network = never do PD split.
```

**This one deserves rereading.** Intuition says "long prompts suit PD disaggregation," but KV transfer volume and prefill compute **both** scale with prompt length, so the ratio is constant. **What actually decides it is your model's KV size and your network bandwidth.**

**Recommended priority in practice:**

1. **Do chunked prefill first.** Slice long prefills into chunks interleaved with decode, solving TPOT jitter **within a single instance**. Far simpler, far lower risk, and it handles 80% of the problem.
2. **Adopt PD disaggregation when you genuinely need independent scaling.** Its real value is not performance but **operational flexibility**: the prefill and decode pools can use different GPU models, scale independently, and match your actual input/output length ratio.
3. **Measure before building.** Compute your transfer/compute ratio; above 25%, do not do it.

## 2.6 Part II Checklist

- [ ] Run `kvcalc.py capacity` for every model you serve and confirm whether the bottleneck is memory or bandwidth
- [ ] Run `kvcalc.py latency`, read the KV share of step traffic, and set quantization priority from it
- [ ] Measure real traffic's prefix overlap (block-hashed at 256 tokens) and compute the potential hit rate
- [ ] Run `kvcalc.py pd`, compute your transfer/compute ratio, and decide whether PD disaggregation is justified
- [ ] Read vLLM's `core/scheduler.py` and the PagedAttention block manager

---

# Part III — Low-Precision Numerics

## 3.1 Why BF16 Won

When mixed-precision training appeared in 2017 it used FP16, and everyone hit the same wall: **loss goes NaN.**

Run this:

```bash
python3 fp8sim.py overflow
```

```
gradient mag.              FP16           BF16           E5M2
--------------------------------------------------------------
2^-10 = 9.8e-04       9.766e-04      9.766e-04      9.766e-04
2^-15 = 3.1e-05       3.052e-05      3.052e-05      3.052e-05
2^-20 = 9.5e-07       9.537e-07      9.537e-07 underflow->0!!
2^-25 = 3.0e-08  underflow->0!!      2.980e-08 underflow->0!!
```

**FP16's smallest subnormal is 2⁻²⁴. Gradients around 2⁻²⁵ are extremely common in deep networks, and they become exactly zero in FP16.**

While you are here, look at E5M2: it has the same 5 exponent bits as FP16, but only 2 mantissa bits, so its subnormal range is far shallower — its smallest subnormal is 2⁻¹⁶, and 2⁻²⁰ already underflows. **Exponent bits set how small you can go; mantissa bits set how far the subnormal range extends below that. You have to read both.**

The fix at the time was **loss scaling**: multiply the loss by 2^k before backprop (lifting all gradients into FP16's representable range), then divide back before the update. And k had to be adjusted dynamically — too small and gradients still underflow, too large and they overflow. Extremely fragile in practice.

**BF16 attacked the root: put the exponent back to 8 bits, identical to FP32.** The price is a mantissa cut from 10 bits to 7 (8× worse precision).

```bash
python3 fp8sim.py formats
```

```
format   bits                  max     min normal rel. precision
----------------------------------------------------------------
E4M3     1+4+3           4.480e+02      1.562e-02     1.25e-01
E5M2     1+5+2           5.734e+04      6.104e-05     2.50e-01
FP16     1+5+10          6.550e+04      6.104e-05     9.77e-04
BF16     1+8+7           3.390e+38      1.175e-38     7.81e-03
```

**The logic of this trade: in training, the dynamic range of gradients matters far more than their precision.** A gradient becoming zero is catastrophic; a gradient being 8× less precise just converges slightly slower.

> **This reasoning transfers to every numerical format decision: ask first whether the dynamic range is sufficient, then whether the precision is. Reverse the order and you repeat FP16's mistakes.**

## 3.2 The Core Experiment: What Actually Separates FP8 from INT8

This is the most misunderstood point in the whole low-precision topic. Experiment first, conclude second.

```bash
python3 fp8sim.py scaling
```

```
test tensor: 4096 elements, body ~N(0,1), 4 blocks (128 each) polluted by
outliers at x200 magnitude
  amax = 658.3,  median = 0.73,  dynamic range span = 899x

quantization scheme             clean SNR   global SNR   scale overhead
------------------------------------------------------------------------
INT8  per-tensor                     0.16        33.50      4B / tensor
INT8  per-block 128                 43.73        41.73    0.25 bit/elem
FP8   per-tensor (E4M3)             31.54        31.40      4B / tensor
FP8   per-block 128                 31.55        32.54    0.25 bit/elem
FP8   MX block 32 (2^k)             31.64        30.42    0.25 bit/elem
```

> **One experimental detail worth explaining:** the outliers are placed **block-aligned**, not scattered uniformly. Transformer activation outliers are **channel-aligned** — values on a few specific channels are systematically one or two orders of magnitude larger. This detail determines whether block scaling helps at all.
>
> Also, SNR is measured only over **uncontaminated elements.** Model quality depends on whether the vast majority of ordinary weights survived quantization, not on how precisely the handful of outliers was represented.

**Three conclusions, each at odds with the popular account:**

### One: only INT8 per-tensor collapses, at 0.16 dB

The cause is very specific: **INT8's quantization step is absolute**, equal to amax/127. The outliers raised amax by 899×, so the step grew 899× too, crushing the body of values near 1 into a handful of levels.

**This is the starting point of the entire LLM.int8() / SmoothQuant research line.** Everything they do — computing outliers separately at high precision, migrating activation outlierness into the weights — exists to work around this one problem.

### Two: FP8 is nearly immune to outliers

Per-tensor and per-block differ by 0.01 dB. Because **floating-point step size is relative**: large values get large steps, small values small ones, and relative error stays at ~2⁻⁴. Outliers raising amax merely shrinks the scale; **it does not hurt the body's relative precision.**

> **So the real reason FP8 displaced INT8 is not "same bit count, better precision." It is that FP8 is immune to outliers and therefore needs almost no calibration.**
>
> INT8 needs calibration, clipping-threshold search, SmoothQuant migration. FP8 you simply turn on. **What you save is an entire engineering pipeline, not just a few points of accuracy.**

### Three: when a block is homogeneous, INT8 is *more* accurate than FP8

Note that INT8 per-block reaches **43.73 dB** while FP8 per-block manages only **31.55 dB**.

This is not a bug. Within a block of uniform magnitude, INT8 spends all 8 bits on uniform levels, while E4M3 spends 4 bits on the exponent, leaving only 3 mantissa bits. **The more homogeneous the block, the more INT8 wins.**

**Do not treat "FP8 is more accurate than INT8" as a general truth — it holds only when the distribution is difficult.** This also explains why INT4/INT8 remain widely used for weight quantization (well-behaved distributions) while FP8 dominates activation quantization (severe outliers).

### Then Why Does FP8 Need Block Scaling at All?

Two real reasons, neither visible in that table:

**(1) Accumulation error.** A GEMM accumulates a great many FP8 products. Accumulate in low precision and error grows linearly along the K dimension. Blocking keeps magnitudes uniform within a block, which combined with FP32 accumulation is what makes it stable. **DeepSeek-V3's 128×128 blocking plus periodic promotion to FP32 accumulation solves exactly this.**

**(2) Cross-block magnitude differences.** In real tensors, different blocks can differ by orders of magnitude (different experts, different layers' gradients). Per-tensor scaling drops the low-magnitude blocks wholesale into the subnormal range.

This one is directly verifiable:

```bash
python3 fp8sim.py scaling --outlier 10000      # FP8 per-tensor: 31.54 -> 27.51
python3 fp8sim.py scaling --outlier 1000000    # FP8 per-tensor: -> 0.00  total collapse
```

**Push outliers far enough and FP8 per-tensor collapses too** — the body gets squeezed into subnormals. Block scaling is the insurance policy for that case.

## 3.3 MX Formats: Why Blackwell Chose Powers of Two

In the fifth row, `FP8 MX block 32 (2^k)`, the scale is an **integer power of two** occupying just 8 bits (the E8M0 format).

It is slightly less precise than an FP32 scale, but it has one decisive advantage: **scaling by a power of two is exponent addition in hardware — no multiplier required.** So it can sit directly in the Tensor Core datapath at zero scaling cost.

That is the design logic behind Blackwell's MXFP8 / NVFP4. **NVFP4 is a 4-bit mantissa with one E4M3 scale per 16 or 32 elements** — extremely fine blocking to compensate for extremely low bit width.

**A trap to watch:** NVIDIA quotes B200 FP4 at 9 PFLOPS (dense) / 18 PFLOPS (sparse), and different materials cite different conventions. **Before computing any performance budget, confirm whether your number is dense or sparse.**

## 3.4 An Engineering Checklist for FP8 Training

When FP8 training diverges, check in this order — **the order matters, because the first item occurs far more often than the other three:**

**(1) Accumulation precision (the number one cause)**

```python
# Wrong: the accumulator is also low precision
acc = tl.zeros([BLOCK], dtype=tl.float8e4nv)   # absolutely not

# Right: whatever the input precision, accumulate in FP32
acc = tl.zeros([BLOCK], dtype=tl.float32)
```

**(2) amax freshness**

Delayed scaling (using amax history from previous steps) saves a global reduction, but it cannot react in time to a sudden shift in magnitudes and overflows.

- Use **current scaling** (compute amax on the spot) while debugging; consider delayed only once stable
- The moment unexplained inf/nan appears, **the first move is switching back to current scaling to verify**

**(3) Scaling granularity**

per-tensor → per-block(128) → MX(32). Finer is more stable, but scale storage and compute overhead grow.

**(4) Where precision must never be reduced**

| Location | Why |
|---|---|
| **Optimizer state** | Master weights and momentum must be FP32; see the 16 bytes/param discussion in Volume I |
| **LayerNorm / RMSNorm** | Sums of squares; low-precision accumulation error explodes |
| **Softmax exponential sums** | Same, and exp is extremely sensitive to input error |
| **Residual accumulation** | In deep networks, error accumulates along the residual stream |
| **Gradient AllReduce reduction** | Reduction is accumulation by definition |

**One rule of thumb: anywhere you add many numbers together, use high precision.** Low precision belongs on multiplication only.

## 3.5 Determinism and Reproducibility: An Underrated Problem

Same input, same weights — **change the batch size and the inference result changes.**

The reason is reduction order: a different batch makes the kernel pick different tiling and split-K strategies, and floating-point addition is not associative: `(a+b)+c ≠ a+(b+c)`.

**This is a real problem in three settings:**

1. **RL**: the logprobs used in training do not match those computed by the inference engine, importance-sampling ratios acquire a systematic bias, and the policy drifts in the wrong direction.
2. **Production debugging**: a user reports a bad case you cannot reproduce locally, because the batch composition differs.
3. **Regression testing**: you cannot write assertions, only watch statistical metrics, and bugs slip through.

**Direction for a fix: batch-invariant kernels** — kernels whose reduction order does not depend on batch size. The cost is giving up some performance (no free choice of split-K).

**When that cost is worth paying:** in the RL training path, yes; in a user-facing inference service, usually not. **But worth or not, you should know this phenomenon exists — otherwise you will spend days debugging something that is not a bug.**

## 3.6 Part III Checklist

- [ ] Run `fp8sim.py scaling`, sweep `--outlier` from 10 to 1000000, and plot each scheme's SNR curve
- [ ] Measure the outlier distribution of activations in your model: the amax / p99 ratio per layer
- [ ] Convert one real GEMM to FP8, compare against BF16 output, and quantify relative error
- [ ] Verify determinism: the logprob difference for one prompt at batch=1 versus batch=32
- [ ] Read the FP8 training section of the DeepSeek-V3 technical report and check it line by line against this chapter's list

---

# The Seven-Day Plan

| Day | Topic | Output |
|---|---|---|
| **D1** | Get `rlplace.py` running with throughput measured on your own cluster | The gap between your current split and the optimum |
| **D2** | Add four timers to the RL system; measure weight sync share | A four-segment time breakdown; is sync > 5%? |
| **D3** | Collect the rollout length distribution and quantify long-tail cost | p50/p99/max plus the throughput percentage the tail consumes |
| **D4** | Run all four `kvcalc.py` subcommands; identify each production model's bottleneck | A table: bottleneck / optimization priority |
| **D5** | Measure real-traffic prefix overlap; estimate the gain from cache-aware routing | Potential hit rate plus projected TTFT improvement |
| **D6** | Run every `fp8sim.py` experiment; reproduce the INT8/FP8 comparison on real weights | SNR curves and your own conclusions |
| **D7** | Audit your training configuration against the FP8 checklist; verify determinism once | A configuration review write-up |

**By the end of day seven you should be able to answer:** where each RL step's time goes, whether my inference service is memory- or bandwidth-bound, whether to quantize weights or KV, and where the landmines are in my FP8 configuration.

---

# Recommended Reading

### Source code, by priority

| Project | What to read | What you can answer afterwards |
|---|---|---|
| **vLLM** | `core/scheduler.py`, the PagedAttention block manager, prefix caching | What happens to a request from enqueue to dequeue |
| **SGLang** | The RadixAttention prefix-tree implementation | How prefix caching does longest-match and eviction |
| **veRL** | Placement strategy, weight sync | Reference answers to RL's two core engineering problems |
| **OpenRLHF** | A cleaner RL implementation; read it before veRL | The minimum viable structure of an RL pipeline |
| **TransformerEngine** | FP8 recipes, amax management, delayed scaling | What FP8 actually does at the framework layer |

### Papers and reports

- **PagedAttention / vLLM** — the foundational work on paged management
- **Orca** — the original continuous batching paper
- **The DeepSeek-V3 technical report** — FP8 training plus MoE engineering; **the single most important document for this volume**
- **Mooncake** — system design for tiered KV storage and PD disaggregation
- **LLM.int8() / SmoothQuant** — the origin and development of the outlier problem
- **The MX format specification (OCP)** — the standard definition of microscaling
- **DeepSeekMath (GRPO)** — what RL algorithms actually demand of infrastructure

### One standard for judging material quality

> Material that gives conclusions without boundaries ("X improves Y by Z%") has limited value.
> Good material tells you **under what conditions X stops working.**
>
> Every conclusion in this volume carries its boundary: PD disaggregation fails with large KV or slow networks; FP8 fails at extreme outliers; NVMe caching loses to recomputation below 9.2 GB/s aggregate. **Remembering boundaries matters more than remembering conclusions.**

---

# Companion Tools

| Tool | Purpose | Typical use |
|---|---|---|
| [`rlplace.py`](https://github.com/arwin12/arwin12.github.io/blob/main/tools/rlplace.py) | Colocate/disaggregate/async comparison, weight sync cost, long-tail cost | `python3 rlplace.py --gpus 256 --gen 4096` |
| [`kvcalc.py`](https://github.com/arwin12/arwin12.github.io/blob/main/tools/kvcalc.py) | Serving capacity, TTFT/TPOT floors, prefix cache gains, PD break-even | `python3 kvcalc.py capacity --tp 4` |
| [`fp8sim.py`](https://github.com/arwin12/arwin12.github.io/blob/main/tools/fp8sim.py) | Pure-Python float quantization, INT8/FP8 scaling strategy comparison | `python3 fp8sim.py scaling` |

---

**Previous volume:** [*You Don't Understand It Until You Can Compute It*](/2026/12/29/kernel-perf-reliability-en.html)
**Next volume:** [*The Limits of Compute: Storage, Heterogeneous Hardware, and Power Economics*](/2026/12/29/storage-heterogeneous-power-en.html)
