---
layout: post
title: "The Limits of Compute: Storage, Heterogeneous Hardware, and Power Economics"
---

> **Volume III** of the [*Path to AI Infra Expertise*](/2026/12/29/ai-infra-expert-path-en.html) series (Tier 3: storage and the data path, heterogeneous hardware, power and TCO).
> 中文版：[《算力的边界：存储、异构与电力经济学》](/2026/12/29/storage-heterogeneous-power.html)
>
> The first two volumes were about making GPUs run faster. This one is about **three things that stop GPUs from running at all** — data you cannot feed in, a chip swap that resets everything, and not enough power.
>
> What they have in common: **none of them is on the GPU, and all of them set the GPU's ceiling.** And because they are not on the GPU, most AI infrastructure engineers have never looked at them closely.
>
> This volume stands on its own; you do not need the first two.
>
> Companion tool: [`tco.py`](https://github.com/arwin12/arwin12.github.io/blob/main/tools/tco.py)
>
> Every tool takes `--lang en`; that is the mode used for all output quoted in this article. Without it they print Chinese. The numbers are the same either way.

---

## Prologue: The Ceiling Is Somewhere Else

A common scenario: a training job sits at 40% GPU utilization. The team spends three weeks optimizing kernels and parallelism strategy and gets to 43%.

Then someone finds the bottleneck in the dataloader — CPU-side JPEG decoding cannot keep up. Switched to GPU decoding, utilization hits 85% overnight.

**Three weeks of kernel work, worth less than one correct attribution.**

All three topics in this volume have that character: **they are someone else's ceiling, and you do not even know where they are.**

- **Storage and the data path** — the most overlooked layer, and the most common true root cause of "GPU utilization will not go up"
- **Heterogeneous hardware** — the point is not to learn every platform, but to develop judgment about what ports and what does not
- **Power and TCO** — past a certain scale, the binding constraint is not GPUs, it is electricity

---

# Part I — Storage and the Data Path

## 1.1 Why the Data Path Kept Getting Ignored

The CV-era data pipeline was a solved problem: a few hundred GB of images, a few machines, PyTorch's DataLoader with a handful of workers.

LLMs stretched three dimensions at once:

| | CV era | LLM era |
|---|---|---|
| Dataset | 100 GB – 1 TB | **10 – 100 TB** (PB for multimodal) |
| Compute nodes | 1 – 8 | **1000+** |
| Data per step | tens of MB | **several GB** (long sequences × large batch) |
| Checkpoint | hundreds of MB | **hundreds of GB – several TB** |

**Scale all three together and every previously adequate design fails.** And it fails silently — it shows up as low GPU utilization, not as an error.

## 1.2 Lesson One: Determine Whether You Are Data-Bound

Before any optimization, make this 30-second determination:

```python
import torch, time

def is_data_bound(loader, model, steps=50):
    """Decide whether training is data-bound or compute-bound.
    Method: run twice -- once with the real loader, once with one fixed
    fake batch. If fake data is clearly faster, the data path is the
    bottleneck."""
    it = iter(loader)
    real_batch = next(it)

    # (1) real loader
    torch.cuda.synchronize(); t0 = time.perf_counter()
    for _ in range(steps):
        b = next(it)
        loss = model(b); loss.backward()
    torch.cuda.synchronize()
    t_real = time.perf_counter() - t0

    # (2) fixed batch (zero data-loading cost)
    torch.cuda.synchronize(); t0 = time.perf_counter()
    for _ in range(steps):
        loss = model(real_batch); loss.backward()
    torch.cuda.synchronize()
    t_fake = time.perf_counter() - t0

    ratio = t_real / t_fake
    print(f"real {t_real:.2f}s / fixed {t_fake:.2f}s = {ratio:.2f}x")
    if ratio > 1.10:
        print(f">> Data-bound. {(1-1/ratio)*100:.0f}% of GPU time is spent waiting on data.")
        print("   Check first: worker count, CPU vs GPU preprocessing,")
        print("   storage bandwidth, whether reads cross the network.")
    else:
        print(">> Compute-bound. The data path is not the bottleneck;")
        print("   go optimize kernels and parallelism.")
    return ratio
```

**Run this before deciding where to push.** It is the most useful twenty lines in this volume.

## 1.3 Four Common Data-Path Bottlenecks

### (1) CPU-side preprocessing cannot keep up

A GPU node with 8 cards and 96 CPU cores looks generous at 12 cores per GPU, but:

- Tokenization, decompression, and augmentation all run on CPU
- DataLoader worker processes serialize data between each other (pickle)
- `pin_memory` copies consume CPU too

**Diagnosis:** watch `htop` during training. All CPU cores pegged while GPU utilization is low means this.

**Remedies, in order:**
1. **Move preprocessing offline.** Do deterministic work like tokenization ahead of time and store a binary format (`.bin` plus an index). Training then does `memmap` reads and slicing with nearly zero CPU cost. **This is standard practice for LLM pretraining and has the largest payoff.**
2. **Decode on GPU.** For images and video, use NVIDIA DALI or `nvjpeg`.
3. **Add workers.** Consider this last, since it is capped by core count.

### (2) Insufficient storage bandwidth

Do the arithmetic: 1000 GPU nodes, each reading 500 MB per second:

```
total bandwidth required = 1000 x 500 MB/s = 500 GB/s
```

**500 GB/s of sustained random read** is a severe test for any shared storage. And training is **synchronous**, so every node issues reads at nearly the same moment, producing periodic spikes.

**Remedies:**
- **Local caching**: each node's NVMe caches a portion, reducing trips to origin
- **Shard instead of share**: each rank reads only its own shard, turning random reads into sequential ones
- **Staggered prefetch**: start fetching several steps ahead and hide latency in the pipeline

### (3) Checkpoint I/O spikes

The most underestimated item. A complete 405B checkpoint including optimizer state:

```
405e9 x 16 bytes = 6.48 TB
```

**6.5 TB, written every hour.** Funneled through a single writer at 10 GB/s, that is 11 minutes with every GPU idle.

**Doing it right:**
- **Sharded parallel writes**: each rank writes its own part so bandwidth runs in parallel
- **Asynchronous**: copy to CPU memory first, let the GPU resume, write to disk in the background
- **Tiered**: local NVMe first (fast), sync to object storage in the background (durable)

Volume I did this arithmetic: compressing checkpoint blocking time from 10 minutes to 1 takes **total waste from 33% down to 10.5%**.

### (4) Cross-availability-zone reads

**A basic but extremely common mistake:** the storage bucket is in zone A, the GPU cluster in zone B. Every byte crosses the inter-zone network — low bandwidth, high latency, and you pay egress on top.

**How to check:** compare your object storage endpoint's region with your GPU nodes'. Five minutes of work — and I have watched it waste months of compute.

## 1.4 GPUDirect Storage: Bypassing the CPU

The normal path is **NVMe → CPU memory → GPU memory**, with the CPU as an intermediary.

GPUDirect Storage (GDS) lets NVMe DMA straight into GPU memory, **skipping the CPU and system memory entirely.**

**The gain:** noticeably higher bandwidth on large sequential reads, and a large drop in CPU usage.

**But state the limits honestly:**
- It needs a supported filesystem and driver stack (`nvidia-fs`); the deployment bar is not low
- Gains on small random reads are limited — the bottleneck there is IOPS, not bandwidth
- **Only worth the investment after you have confirmed you are I/O-bound**

**Good fit:** checkpoint save and load, large contiguous reads. **Poor fit:** vast numbers of small files, which is the normal shape of multimodal training.

## 1.5 The Extra Challenges of Multimodal

Text training pipelines are mature. Multimodal doubles the problem again:

| Problem | Symptom | Direction |
|---|---|---|
| **Huge numbers of small files** | Hundreds of millions of images at tens of KB each; metadata operations crush the filesystem | Pack into WebDataset / tar shards and read sequentially |
| **Decoding dominates** | JPEG/video decode is slower than the model's forward pass | GPU decode (DALI / nvjpeg / NVDEC) |
| **Highly variable sample size** | Different resolutions and durations; padding waste within a batch | Bucket by size |
| **Multi-stream alignment** | Image-text pairs, video-audio-subtitle must stay synchronized | Align and pack during preprocessing; never join at training time |

**One rule: in multimodal training, the data pipeline is often more engineering work than the model training itself.** Budget accordingly.

## 1.6 Part I Checklist

- [ ] Run `is_data_bound()` and determine whether your training is data-bound
- [ ] Open `htop` during training and check whether CPUs are pegged
- [ ] Compute your cluster's total data bandwidth requirement and compare it against what storage actually delivers
- [ ] Measure checkpoint blocking time as a percentage of step time
- [ ] Confirm storage and compute are in the same availability zone

---

# Part II — Heterogeneous Hardware and Portability

## 2.1 Why This Matters

Three forces, all necessary:

1. **Supply and price** — a single vendor means no negotiating leverage and real supply risk
2. **Different workloads have different optima** — training, inference, and fine-tuning make very different hardware demands
3. **Architectures are diverging** — TPU systolic arrays, Trainium's design, GPU SIMT; the underlying assumptions differ completely

But state it honestly: **CUDA's moat is real, and it is not in the hardware. It is in accumulated software.** Everyone who underestimated migration cost has paid for the lesson.

## 2.2 The Core Judgment: What Ports and What Does Not

This is the most important table in the chapter. **Internalize it and you do not need to learn every platform.**

| Layer | Portability | Notes |
|---|---|---|
| **Algorithms and model structure** | ✅ Fully portable | A Transformer is a Transformer |
| **Parallelism strategy (DP/TP/PP)** | ✅ Concepts port | But communication primitives perform differently, so the optimal configuration changes |
| **Framework-level code** | 🟡 Mostly portable | Most PyTorch code runs on ROCm, but performance needs retuning |
| **Communication library behavior** | 🟡 API similar, performance not | RCCL's API is NCCL-compatible, but topology detection and algorithm selection differ |
| **Custom kernels** | ❌ Essentially a rewrite | HIP handles syntax translation; performance tuning starts over |
| **Memory model assumptions** | ❌ Not portable | Shared memory size, warp/wavefront width, cache hierarchy all differ |
| **Performance tuning experience** | ❌ Not portable | The largest hidden cost |

**That last row is the key.** Everything you learned on H100 — "BLOCK_SIZE 128 works well," "fuse this operator," "TP=8 is the sweet spot" — is invalid on another platform, and **it fails quietly**: the code runs, the results are correct, it is just slow.

> **A concrete example:** AMD's wavefront is 64 threads; NVIDIA's warp is 32. Every optimization hardcoded to warp width — warp shuffles, warp-granular task partitioning — is suboptimal on AMD, and nothing will warn you.

## 2.3 An Honest Assessment of Three Alternatives

### AMD ROCm

- **Advantage**: MI300X has 192 GB of HBM (2.4× the H100) and 5.3 TB/s of bandwidth. **For large-model inference this is a genuine advantage** — run `kvcalc.py` and you will see that doubling memory doubles concurrency.
- **Migration cost**: HIP provides a CUDA syntax mapping and `hipify` converts most code automatically. **But performance tuning starts from scratch.**
- **Maturity**: mainstream frameworks and inference engines (PyTorch, vLLM) support ROCm; the training ecosystem is still catching up.
- **Practical advice**: **inference first.** Inference kernels are relatively standard (GEMM plus attention), migration risk is manageable, and the memory advantage pays off immediately. Evaluate training migration carefully.

### Google TPU

- **Advantage**: high engineering maturity for large-scale training, excellent interconnect (ICI), and an XLA compiler that optimizes static graphs thoroughly.
- **Paradigm gap**: **this is the real obstacle.** TPUs go through XLA's whole-graph compilation and demand static shapes. PyTorch habits (dynamic shapes, Python control flow) cause repeated recompilation and a sharp performance drop.
- **Practical advice**: **commit fully to JAX, or stay away.** Bridging through PyTorch/XLA usually goes badly — you inherit the drawbacks of both sides.

### Domestic Chinese accelerators

- **Current state**: compute specifications are closing in; the software stack gap remains obvious. Ecosystem maturity is the main bottleneck.
- **How to evaluate**: **ignore nameplate compute, measure.** Use three benchmarks:
  1. The equivalent of `nccl-tests` — does communication bandwidth meet spec
  2. End-to-end MFU on a real model — not single-operator performance
  3. **Operator coverage** — how many operators in your model will you have to write yourself
- **The third matters most.** Low operator coverage means staffing a kernel team, and that cost frequently exceeds the hardware savings.

## 2.4 How to Evaluate a New Platform: A Checklist

Do not go on instinct. Follow this order and **you can reach a credible conclusion in two weeks:**

**Week one: does it run**

- [ ] Does the framework install? How far is the version from what you run today?
- [ ] Does your model complete a forward pass? Does the numerical output match?
- [ ] Operator coverage: list every operator in your model and confirm each has a native implementation
- [ ] Does the communication library work multi-node? What percentage of nameplate bandwidth does `all_reduce` reach?

**Week two: how fast does it run**

- [ ] Single-GPU GEMM microbenchmark: measured TFLOPS / nameplate TFLOPS = ?
- [ ] Single-GPU memory bandwidth microbenchmark: measured / nameplate = ?
- [ ] End-to-end training MFU, compared against your NVIDIA number
- [ ] End-to-end inference throughput, likewise

**Then total it up:**

```
true cost = hardware price / measured performance
          + migration engineering
          + ongoing maintenance
```

**The third term is the one most often underestimated.** Switching platforms is not a one-time investment; it is long-term dual-stack maintenance: two CI systems, two image sets, two bodies of tuning experience, twice the debugging surface.

**A pragmatic rule:** if your measured performance is 60% of NVIDIA's at 50% of the price, **do not switch.** The 10% you save does not come close to covering migration and maintenance. It takes something like 70% performance at 50% price before it deserves serious consideration.

## 2.5 Part II Checklist

- [ ] Memorize the portability table in §2.2 — it is the most valuable thing here
- [ ] Get one real model's forward pass running on any non-NVIDIA platform
- [ ] Evaluate a platform with the §2.4 checklist and produce a report with numbers in it
- [ ] Read ROCm's HIP porting guide and understand the implications of warp(32) vs wavefront(64)

---

# Part III — Power, Capacity, and TCO

## 3.1 When Electricity Became the Constraint

In the early days of GPU clusters the bottleneck was whether you could buy the cards. That is no longer true.

A 1024-GPU H100 cluster:

```bash
python3 tco.py --gpus 1024
```

```
[POWER]
  GPUs alone      :      717 kW
  full systems    :      968 kW   (+35%)
  facility total  :     1210 kW   (x PUE 1.25)
  annual energy   :     10.6 GWh
  at 130kW/rack   :        9 racks  (this density requires liquid cooling)
```

**1.2 megawatts. 10.6 GWh a year.**

For comparison: a traditional data center rack is 5–10 kW. An 8-GPU H100 node is about 10 kW by itself, so four per rack is 40 kW. **A GB200 NVL72 rack is 120+ kW.**

That density creates three hard constraints:

1. **Power delivery** — utility capacity, distribution, and UPS all need redesign
2. **Cooling** — above 40 kW, air cooling is essentially at its limit; **liquid cooling becomes mandatory**
3. **Floor loading** — a fully populated liquid-cooled rack exceeds two tons, which many older facilities cannot carry

> **Getting the GPUs but not the power or the cooling means the GPUs sit in a warehouse.** This is not hypothetical; it has happened repeatedly across the industry since 2024.

## 3.2 Cost Structure: Where the Money Goes

```
[COST / HOUR, WHOLE CLUSTER]
  depreciation    : $  1008.22   (84%)
  electricity     : $   120.96   (10%)
  ops + colo      : $    70.14   (6%)
  ---------------------------------
  total           : $  1199.32

[PER-GPU COST]
  raw cost        : $1.171 /GPU/h   (assuming 100% availability)
  effective util  : 64.4%  = 70% utilization x (1 - 8% fragmentation)
  per effective h : $1.819 /GPU/h   <- this is your real cost
  gross margin    : 27.3%
```

**Depreciation is 84%.** That ratio is the starting point for understanding GPU cloud economics:

- **Electricity is only 10%** — so where power prices are reasonable, saving power is not the main problem
- **Depreciation is sunk** — once bought, the card depreciates **whether you use it or not**

**The second point yields the most important economic corollary in the industry:**

> **A GPU's cost is not determined by how much you use it. It is determined by how many you bought.**
> **So utilization is everything.**

## 3.3 Utilization: The Biggest Lever

```
  effective util             $/GPU/h          gross margin
  --------------------------------------------
  40%                     2.928         -17.1%
  50%                     2.342           6.3%
  60%                     1.952          21.9%  <-- current
  70%                     1.673          33.1%
  80%                     1.464          41.4%
  90%                     1.301          47.9%
```

**Going from 60% to 80% utilization cuts per-GPU cost by 25%.**

Compare that against the alternatives:

| Approach | Cost reduction | Timeline | Difficulty |
|---|---|---|---|
| Utilization 60% → 80% | **−25%** | months | scheduling and product design |
| Wait for the next generation | −30% to −40% | 1–2 years | requires new procurement |
| Negotiate the purchase price | −5% to −15% | one-time | depends on leverage |

**Utilization is the only lever entirely under your control**, and it is a scheduling and product-design problem, not a hardware one.

### Fragmentation: The Invisible Killer

```
[COST OF FRAGMENTATION]
  frag    0%  ->  effective util 70.0%  cost $1.673/h  annual loss $0.00 M
  frag    5%  ->  effective util 66.5%  cost $1.761/h  annual loss $0.55 M
  frag   10%  ->  effective util 63.0%  cost $1.859/h  annual loss $1.17 M
  frag   20%  ->  effective util 56.0%  cost $2.091/h  annual loss $2.63 M
```

**On a 1024-GPU cluster, every additional 10% of fragmentation burns $1.17 M a year.**

Fragmentation comes from **gang scheduling**: an 8-GPU job needs 8 GPUs **simultaneously**. The cluster may have 50 idle GPUs, but scattered across 20 machines with no single machine offering 8 — **the job queues and the GPUs sit idle.**

**Remedies:**

1. **Topology-aware bin packing**: schedule onto partially occupied nodes first rather than spreading evenly. This is **the opposite** of ordinary load balancing instinct.
2. **Periodic defragmentation**: preempt small jobs, migrate interruptible ones, consolidate free capacity into whole blocks.
3. **Multiple SKUs**: offer 1/2/4/8-GPU shapes so small jobs fill the gaps.
4. **MIG partitioning**: slice a card into instances for small inference jobs.

### Preemptible Instances: Turning Idle into Revenue

```
[BREAK-EVEN PRICE FOR PREEMPTIBLE/SPOT]
  marginal cost (power only): $0.118 /GPU/h
  >> For cards that WOULD SIT IDLE ANYWAY, depreciation is already sunk.
     Any price above $0.118 is pure gain.
  currently 365 idle GPUs; sold at 30% of on-demand, +$2.40 M/year
```

**This is the most economically dense passage in the volume.**

For a card that was going to sit idle, **depreciation has already been paid.** Its marginal cost is electricity alone, $0.118/hour. Therefore:

- A card at $2.50 on-demand, sold preemptibly at $0.75 (30%), still carries an **84% gross margin**
- Selling the 365 idle cards in a 1024-GPU cluster at that price adds **$2.4 M a year**

**This is why every cloud provider offers preemptible instances**, and it is the only correct pricing logic for monetizing idle compute. **Miss the distinction between marginal and average cost and you simply give this revenue away.**

## 3.4 PUE and Liquid Cooling: When It Is Worth It

```bash
python3 tco.py --gpus 1024 --compare
```

```
[PUE vs ELECTRICITY PRICE SENSITIVITY]
  PUE\price        $0.05       $0.08       $0.10       $0.15       $0.20
  ----------------------------------------------------------------------
  1.05             1.712       1.758       1.789       1.866       1.943
  1.15             1.720       1.770       1.804       1.888       1.973
  1.25             1.727       1.782       1.819       1.910       2.002
  1.40             1.738       1.800       1.841       1.943       2.046
  1.60             1.753       1.823       1.870       1.987       2.105
```

**Read this table carefully: taking PUE from 1.6 to 1.05 at $0.10/kWh moves per-GPU cost from $1.870 to $1.789 — under 5%.**

**Why so little? Because depreciation is 84% and electricity only 10%.** Taking PUE from 1.25 to 1.05 cuts facility power by 16%, which lands as under 2% of total cost.

**So the real case for liquid cooling is not the power bill. It is:**

1. **Power density** — above 40 kW per rack, air cooling cannot do it. **Without liquid cooling you cannot deploy these cards at all.** That is a feasibility question, not an economic one.
2. **Avoiding throttling** — air cooling under heavy load readily triggers `HwThermalSlowdown` and costs 10–30% of performance. **And lost performance maps directly onto wasted depreciation, which is where the real money is.**
3. **Noise, space, and long-term reliability**

> **A common argument error: justifying liquid cooling's ROI with "it saves on electricity."** The payback period comes out very long, because electricity was never the big line item. The correct argument is "without it these cards cannot be deployed" or "air cooling costs me 15% of performance, and lost performance is wasted depreciation."

**At $0.20/kWh the picture changes**: PUE 1.6 vs 1.05 is a $0.162/GPU/hour difference, which across 1024 GPUs is $1.45 M a year. **In high-power-price regions the arithmetic finally works.**

## 3.5 The Platform Layer: SLA Tiers and a Model Gateway

With a cost model in hand, product design has a basis.

### SLA tiers

| Tier | Guarantee | Price | Fits | Implementation |
|---|---|---|---|---|
| **Dedicated** | Exclusive, never preempted | 100% | production training | reserved pool |
| **On-demand** | Start any time | 70–90% | experiments, fine-tuning | shared pool |
| **Preemptible** | Reclaimable at any time | 20–40% | batch jobs, preprocessing | **fills fragmentation, priced at marginal cost** |

**The value of three tiers is not "more products." It is that the preemptible tier converts idle into revenue, and its existence raises overall utilization.** That is a positive feedback loop.

### A model gateway: the utilization lever on the inference side

```python
class ModelGateway:
    """Pushes 'utilization' down from the cluster level to the model level."""
    def route(self, req):
        # (1) Split by SLA: paying users to the dedicated pool, free to shared
        pool = self.pools[req.tier]
        # (2) Cache-aware: prefer the instance holding the prefix (see Volume II)
        # (3) Model tiering: simple requests to a small model, only hard ones
        #     to the large one. This is the single highest-return inference
        #     cost optimization; it often halves spend.
        model = self.classify_and_pick(req)
        # (4) Overload protection: reject past a queue depth limit rather than
        #     letting everyone slow down
        if pool.queue_depth > pool.limit:
            raise Overloaded()
        return pool.dispatch(model, req)
```

**Point (3) deserves its own emphasis: model tiering — routing simple requests to a small model — frequently beats any systems optimization.** A 7B model costs a tenth of a 70B, and a large share of real requests never needed the 70B. **This is a product decision, not an infrastructure decision, but the infra team is best placed to propose it — because only you know the cost structure.**

## 3.6 Part III Checklist

- [ ] Use `tco.py` to compute your cluster's true per-GPU cost (not purchase price divided by time)
- [ ] Measure your actual fragmentation rate and compute the annual loss
- [ ] Compute the break-even price for preemptible instances and assess the revenue potential of idle capacity
- [ ] Compute your facility's power density and establish whether liquid cooling is necessary (argue feasibility, not power savings)
- [ ] Profile the complexity distribution of inference requests and estimate the savings from model tiering

---

# The Seven-Day Plan

| Day | Topic | Output |
|---|---|---|
| **D1** | Run `is_data_bound()` and determine whether training is data-bound | A ratio and an attribution |
| **D2** | Diagnose the data path: CPU usage, storage bandwidth, cross-zone check | A bottleneck list |
| **D3** | Measure checkpoint blocking time and design an async scheme | Before/after timing |
| **D4** | Internalize the §2.2 portability table; evaluate one non-NVIDIA platform | An assessment with measured numbers |
| **D5** | Use `tco.py` for true per-GPU cost and utilization sensitivity | A cost structure breakdown |
| **D6** | Measure fragmentation, compute annual loss, design a packing improvement | A defragmentation plan |
| **D7** | Design SLA tiers and preemptible pricing; estimate model-tiering savings | A product/cost proposal |

**By the end of day seven you should be able to answer:** which layer my training is actually stuck at, whether switching platforms is worth it, what one of my GPU-hours really costs, and what one point of utilization is worth in dollars.

---

# Recommended Reading

### Storage and data

- **WebDataset / MosaicML Streaming** — engineering references for large-scale data pipelines
- **NVIDIA DALI docs** — GPU-side data processing
- **GPUDirect Storage docs** — read the "when it applies" section rather than the performance marketing
- **PyTorch `DataLoader` source** — understand what workers, pin_memory, and prefetch actually do

### Heterogeneous hardware

- **ROCm HIP porting guide** — focus on the incompatibility list
- **JAX / XLA docs** — understand the whole-graph compilation paradigm difference
- **MLPerf submission results** — real cross-platform comparisons on the same benchmark, **far more trustworthy than vendor material**

### Power and data centers

- **Uptime Institute's annual PUE report** — the industry baseline
- **OCP (Open Compute Project) liquid cooling specifications** — engineering detail
- **Cloud providers' instance pricing pages** — reverse-engineer their cost structure; the best textbook available

### One cross-chapter piece of advice

> Material on these three areas is thinner than for the first two volumes, because they are dirtier and more environment-specific.
> **So the way to learn this volume is to measure in your own environment, not to read.**
> Every tool and snippet here is designed to make you produce numbers from your own system.

---

# Companion Tools

| Tool | Purpose | Typical use |
|---|---|---|
| [`tco.py`](https://github.com/arwin12/arwin12.github.io/blob/main/tools/tco.py) | Power, cost structure, utilization/fragmentation sensitivity, preemptible break-even | `python3 tco.py --gpus 1024 --compare` |
| `is_data_bound()` | Whether training is data-bound or compute-bound | See §1.2, twenty lines |

Full tool index at [tools/](https://github.com/arwin12/arwin12.github.io/tree/main/tools).

---

# Closing the Series: The Three Things That Make an Expert

Three tiers, nine topics. Looking back, they converge on three things:

**First, be able to compute.**
For any performance number, derive its physical limit before calling it fast or slow. That is the whole of Volume I and the foundation of all three.

**Second, know the boundaries.**
Every technique has conditions under which it fails: PD disaggregation fails with large KV or slow networks; FP8 fails at extreme outliers; NVMe caching loses to recomputation below the break-even bandwidth; liquid cooling's ROI does not clear at low power prices. **Boundaries matter more than conclusions** — conclusions expire, the physics behind the boundaries does not.

**Third, know where the lever is.**
Three weeks of kernel work lost to one correct attribution; twenty points of utilization beating a hardware generation; taming the long tail often beating new cards. **An expert's value is not in knowing more techniques. It is in pushing in the right place every time.**

---

**Previous volume:** [*The Post-Training Era: RL Infrastructure, KV Economics, and Low-Precision Numerics*](/2026/12/29/rl-kv-precision-en.html)
**Volume I:** [*You Don't Understand It Until You Can Compute It*](/2026/12/29/kernel-perf-reliability-en.html)
