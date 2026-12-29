---
layout: post
title: "The Path to AI Infra Expertise: From First Principles to the 10,000-GPU Cluster"
---

> This is the **overview volume** of the *Path to AI Infra Expertise* series. The three advanced volumes and the companion tools are listed in the [series index](/2026/12/29/ai-infra-series-index.html).
> 中文版：[《AI Infra 专家之路：从第一性原理到万卡集群》](/2026/12/29/ai-infra-expert-path.html)

## Prologue: Treat Ten Thousand GPUs as One Computer

This book makes one claim: an AI infrastructure expert is worth something because they can see every layer from the power feed to the token as a part of the same computer, and explain why any given number is the number it is. Knowing tool names is not skill. Tracing "throughput dropped 30%" all the way down to "a NIC under one PCIe switch negotiated down to Gen4" is skill.

### Who this is for

- **Engineers starting out**: you know Linux and Python and want a systematic way into GPU clusters, training, and inference platforms.
- **Backend, network, storage, and operations engineers changing tracks**: you already have one deep skill and need the other layers filled in.
- **Architects and tech leads**: you need a causal framework you can explain to your team, your customers, and your management, plus the arithmetic for capacity and cost decisions.

### How the book is organized

Four parts, matching four capabilities an expert grows into.

| Part | The question it answers | What you should be able to do after it |
| --- | --- | --- |
| Part I — The Industry | Why the field looks the way it does; where the money and the bottlenecks are | Place a technology, a chip, or an architecture in its industrial context |
| Part II — Principles (Chapters 1–12) | How each layer works, and where the numbers come from | Estimate compute, memory, bandwidth, and communication time with pencil and paper |
| Part III — Practice | How to deploy, accept, benchmark, debug, and plan capacity | Deliver a multi-node GPU cluster and an inference service on your own |
| Part IV — Growth | How to get from newcomer to expert | Build a personal roadmap and check your level against the self-test |

The twelve chapters of Part II map one-to-one onto the twelve modules of the knowledge map: AI fundamentals, GPU hardware, high-performance networking, servers and data centers, Linux, distributed training, inference, Kubernetes scheduling, storage, observability, the software ecosystem, and platform engineering.

### Three methods that run through the whole book

1. **Estimate first, measure second.** Before any optimization, compute the theoretical ceiling: how long an AllReduce should take, how long a decode step should take. Only a gap larger than 20% between theory and measurement is worth digging into.
2. **Localize top-down, verify bottom-up.** Work down from business metrics (TTFT, MFU, step time) to kernels, communication, network, hardware; after the fix, confirm layer by layer from the hardware back up that the metrics recovered.
3. **Everything is relative to a baseline.** The GPU, NCCL, and storage baselines you record when a cluster is delivered are the yardstick for every later investigation. Without a baseline there is no such conclusion as "it got slower."

### How to read it

- Newcomers: read in order, and answer the practice questions at the end of each chapter before reading the solutions.
- Experienced readers: start from Part III and jump back to the matching chapter in Part II whenever a principle is unclear.
- Every product specification and industry figure carries its source and its date (current as of December 2026). Vendor spec pages routinely mix sparse and dense compute figures; this book labels them consistently and always compares dense values.

> ℹ️ Product and market data move fast. This book separates the numbers that will go stale from the principles that will not: the derivations in the principles sections stay usable, while the industry numbers should be checked against their sources before you rely on them.

## Part I — The Industry: Why the Field Looks the Way It Does

AI infrastructure is not driven by papers. It is driven by three constraints: the growth rate of per-chip compute, the growth rate of memory bandwidth, and the cost of wiring chips into one machine. Understand the history of those three and you can anticipate where the next generation of architecture goes.

### 1. Four phases

**Phase one (2012–2017), the single-GPU era.** AlexNet trained on two GTX 580s. Models fit in one card's memory, and the infrastructure question was "how many servers with GPUs do we buy." This phase built CUDA's moat — not because CUDA was the best, but because everyone's code was already written against it.

**Phase two (2017–2020), the data-parallel era.** The Transformer arrived and parameter counts went from hundreds of millions to billions. Eight GPUs per server became standard, and NVLink plus NCCL AllReduce became the critical path. The central question was "how do we keep gradient synchronization from slowing training down," which produced ring AllReduce, gradient compression, and mixed precision.

**Phase three (2020–2023), the model-parallel era.** GPT-3's 175 billion parameters fit in no single card and had to be cut up. Tensor parallelism, pipeline parallelism, and ZeRO appeared in succession; Megatron-LM and DeepSpeed became the de facto standard. The question became "how do we split one model across thousands of GPUs and still run efficiently." Clusters grew from rack scale to data-center scale, and InfiniBand went from an HPC niche to an AI necessity.

**Phase four (2023–present), inference and scale.** After ChatGPT, inference overtook training as the dominant cost. Every technique in this phase serves one goal: **lower the cost per million tokens.** PagedAttention, continuous batching, quantization, speculative decoding, and PD disaggregation are all facets of that goal. At the same time rack-scale architectures appeared — designs like NVL72 that put 72 GPUs into a single NVLink domain — because the AllToAll traffic of MoE models does not run on a conventional eight-GPU box.

### 2. Three constraint curves

This is the most important figure in the book. Every architectural shift can be explained with it.

![Every GPU generation needs arithmetic intensity in the hundreds to stay fed](/assets/2026-12-29/machine-balance-point-en.svg)

*That hundredfold gap is the entire reason batching, KV cache reuse, quantization, and operator fusion exist.*

How to read it: the **machine balance point** is the ratio of per-GPU compute to bandwidth — how many operations you must perform per byte read from memory to avoid wasting compute. Across six generations the value has stayed between 139 and 295 and has never come down. The arithmetic intensity of single-request decode, meanwhile, is **1** (FP16 weights: 2 bytes read and 2 operations performed per parameter).

**The gap is over a hundredfold. That is the full quantitative content of "inference is bandwidth-bound."** Every token decode reads the entire weight set out of HBM; however much compute you have, you cannot consume it. That is why batching, KV cache reuse, and quantization deliver order-of-magnitude gains, and why swapping in a card with more compute but no more bandwidth usually delivers nothing.

Two procurement signals hide in the curve. **H100 to H200 drops the balance point from 295 to 206**: compute unchanged, bandwidth up 43% — an upgrade built specifically for inference. **B200 rebounds to 281**, meaning its compute grew faster than its bandwidth; on pure decode you cannot consume that compute unless your batch is large enough or you drop to lower precision.

The third constraint is interconnect. Per-GPU NVLink bandwidth went from V100's 300 GB/s to Rubin's 3 TB/s ([NVIDIA spec page](https://www.nvidia.com/en-us/data-center/vera-rubin-nvl72/)), a 10× increase. Inter-node networking (InfiniBand/RoCE) went from 100G to 800G per port, only 8×. The result is a clear bandwidth hierarchy: **on-die > HBM > NVLink > inter-node network**, each level an order of magnitude apart. Every parallelism strategy follows one design rule: put the split that carries the most traffic at the level with the most bandwidth.

### 3. Where the money went

As of November 2026, NVIDIA reported $115.8 billion in total revenue for Q3 of fiscal 2027 (quarter ended October 25, 2026), up 103% year over year, of which data center accounted for $107.6 billion, up 110%, or roughly 93% of the total ([NVIDIA earnings release](https://nvidianews.nvidia.com/news/nvidia-announces-financial-results-for-third-quarter-fiscal-2027)). Networking revenue for the quarter exceeded $21 billion (the CFO's characterization on the earnings call, as reported by [The Next Platform](https://www.nextplatform.com/compute/2026-11-18/nvidia-breaks-revenue-and-profit-records-and-will-keep-doing-it/5310669)).

What that means for an engineer: **networking is now a non-trivial share of total AI infrastructure cost.** $21 billion of networking revenue in a quarter implies that in a typical large training cluster, networking can be 10%–15% of total hardware spend. That is why the RoCE-versus-InfiniBand decision and the design of topology oversubscription ratios are among the questions an infrastructure architect gets pressed on most.

On capital expenditure, reporting that aggregated first-half 2026 earnings put the combined 2026 capex guidance of Microsoft, Amazon, Alphabet, and Meta at roughly $725 billion, up about 77% from the prior year's record $410 billion ([Tom's Hardware](https://www.tomshardware.com/tech-industry/big-tech/big-techs-ai-spending-plans-reach-725-billion)). Microsoft at one point attributed roughly $25 billion of that to rising memory and component prices ([Tom's Hardware](https://www.tomshardware.com/tech-industry/big-tech/microsoft-attributed-25-billion-of-its-record-ai-budget-to-memory-chip-costs)).

> ⚠️ These figures were public at the time of writing, but they move fast and the companies do not define them the same way (Meta's guidance, for instance, includes finance lease principal). Go back to the original filings before citing them.

### 4. The current landscape

| Layer | Incumbent | Challengers | What it means for you |
| --- | --- | --- | --- |
| Accelerators | NVIDIA | AMD Instinct, Google TPU, AWS Trainium, Huawei Ascend | Decides whether you write CUDA or ROCm/CANN; ecosystem maturity differs enormously |
| Interconnect | NVIDIA (NVLink, InfiniBand) | The Ethernet camp (Broadcom, Spectrum-X, UEC) | Decides whether you tune PFC/ECN or an IB subnet manager |
| Training frameworks | PyTorch + Megatron/DeepSpeed | JAX | Decides how parallelism strategy is expressed |
| Inference engines | vLLM, SGLang | TensorRT-LLM | Decides scheduling, KV management, and the quantization path |
| Scheduling | Kubernetes | Slurm (HPC lineage) | Decides the job model and multi-tenant design |

Two shifts worth noting.

**First, the inference-engine field has consolidated.** Hugging Face's TGI entered maintenance mode in December 2025; the official documentation states that it accepts only small bug fixes, documentation improvements, and light maintenance ([TGI docs](https://huggingface.co/docs/text-generation-inference/index)). For new projects, vLLM and SGLang are the two live choices.

**Second, the Chinese domestic path trades scale for per-chip performance.** Huawei's Ascend 950 series — the 950PR and 950DT — share one die with roughly 1 PFLOPS of FP8 and 2 PFLOPS of FP4 per chip and 2 TB/s of interconnect bandwidth; the difference is mainly the memory subsystem, with the 950PR carrying 128 GB of HiBL 1.0 at 1.6 TB/s and the 950DT 144 GB of HiZQ 2.0 at 4.0 TB/s ([Tom's Hardware, from Huawei's roadmap](https://www.tomshardware.com/tech-industry/artificial-intelligence/huawei-ascend-npu-roadmap-examined-company-targets-4-zettaflops-fp4-performance-by-2028-amid-manufacturing-constraints)). On those numbers alone the 950DT's memory bandwidth is close to H200 territory, but below the 19.2 TB/s of the contemporaneous Rubin.

Huawei's answer is to scale out. The largest announced Atlas 950 SuperPoD configuration is 8,192 Ascend 950DT chips, 2,048 Kunpeng 950 CPUs, and 160 racks (128 compute plus 32 communication), for 8 EFLOPS of FP8 and 16 PB/s of aggregate interconnect bandwidth ([Tom's Hardware](https://www.tomshardware.com/tech-industry/artificial-intelligence/huawei-unveils-atlas-950-supercluster-touting-1-fp4-zettaflops-performance-for-ai-inference-and-524-fp8-exaflops-for-ai-training-features-hundreds-of-thousands-of-950dt-apus)). For comparison, NVIDIA's Vera Rubin NVL72 is one NVLink domain of 72 GPUs.

That comparison yields an important engineering judgment: **when the chip is constrained, the only way out is to enlarge the high-bandwidth interconnect domain and make up for the chip with tighter coupling across more of them.** The price is that power, cooling, failure rate, and scheduling complexity all rise at once — and those four are precisely the AI infrastructure engineer's job. So the domestic path demands *more* infrastructure talent than an all-NVIDIA path, not less.

> ⚠️ Most of the domestic-silicon figures above come from roadmap announcements and third-party reporting, not vendor datasheets. For procurement decisions, rely on the official specifications and your own measurements.

### 5. Three engineering conclusions from the landscape

1. **Bandwidth is scarcer than compute, so optimize data movement first.** This has been the most stable rule of the past decade and should be your first hypothesis for any performance problem.
2. **The size of the interconnect domain determines the shape of the architecture.** How to split the model, how to route MoE, how to disaggregate prefill and decode — the first constraint is always "which GPUs have high bandwidth between them."
3. **The cost structure is shifting from training to inference.** That means the most valuable infrastructure skill over the next few years is driving GPU utilization and cost per token to their limits, not merely getting a training job to run.

## Part II — Principles: From Electrons to Tokens

This part is written differently from most textbooks: **every section ends with a number you can compute by hand.** What separates an expert from a newcomer is not how many terms they know, but whether they can judge instantly whether a metric is plausible.

The twelve chapters depend on each other as follows: each layer's output is the layer above's input. Debug top-down; build bottom-up.

![A bottleneck in any layer propagates upward, so debugging must work downward](/assets/2026-12-29/stack-map-en.svg)

*When debugging, start at the top and confirm layer by layer that each one's metrics are within baseline; when building, reverse it and accept each layer upward from the physical plant.*

This figure is the book's map and its most practical troubleshooting checklist. Remember one principle: **a problem in a lower layer disguises itself as a performance problem in a higher one.** A GPU throttling because of a high inlet temperature shows up in the metrics as "training got 15% slower"; a marginal optical module shows up as "AllReduce stalls occasionally." Tune parameters only at the top layer and you will never find the real cause.

### Chapter 1 — Model Fundamentals: Why They Need So Much Hardware

#### 1.1 Why Transformers need GPUs

The answer is not "lots of computation" but **lots of computation with a regular shape**. The body of a Transformer is matrix multiplication: QKᵀ in attention, the product of attention output with V, and the two projections of the feed-forward network. Matrix multiplication is a textbook data-parallel problem — no output element depends on another — which matches a GPU's structure of tens of thousands of simple arithmetic units working at once.

The Tensor Core matters even more. It performs small block matrix multiply-accumulate, completing a 16×16-scale multiply-add in a single instruction. That, not core count, is the real reason GPU and CPU compute differ by two orders of magnitude.

> ℹ️ **A common misconception.** Many people believe GPUs are fast because they have "lots of cores." In fact the H100 SXM's general FP32 throughput is 67 TFLOPS, while its dense BF16 Tensor Core throughput is 989 TFLOPS (the 1,979 TFLOPS the vendor advertises includes 2:4 sparsity — [NVIDIA H100 spec page](https://www.nvidia.com/en-us/data-center/h100/)). That is over 14×, all of it from dedicated units. Code that does not use Tensor Cores is a sports car driven in first gear.

#### 1.2 Why attention consumes so much memory

Two things that are routinely conflated.

**First: the attention matrix during training.** A naive implementation writes the full n×n score matrix to memory, so memory grows as the square of sequence length. That is what FlashAttention solves — it tiles the attention computation, completes the softmax in on-chip SRAM, and never writes the full n×n matrix back to HBM. Memory drops from O(n²) to O(n), and it gets faster as a side effect of touching HBM less.

**Second: the KV cache during inference.** This is the real memory killer in production. Every generated token must attend to the keys and values of all preceding tokens; to avoid recomputing them, you cache them. Work it out for a Llama-3-70B-style model (80 layers, GQA with 8 KV heads, head\_dim 128, FP16):

```latex
\text{KV per token} = 2 \times L \times n_{kv} \times d_h \times \text{bytes} = 2 \times 80 \times 8 \times 128 \times 2 = 327{,}680\ \text{B}
```

That is 0.3125 MiB per token. Which gives (this book always states KV capacity in binary units, GiB):

| Context length | KV cache per request |
| --- | --- |
| 4K | 1.25 GiB |
| 32K | 10.0 GiB |
| 128K | 40.0 GiB |

**An H200 has 141 GB of memory; after the FP8 weights of a 70B model (70 GB) there are 71 GB left, and each 32K request wants 10 GiB (about 10.7 GB) — room for six.** That single number explains nearly every design decision in an inference service: why PagedAttention (eliminate fragmentation), why prefix reuse (share KV), why quantization (free up room for KV), why KV offload to host memory.

#### 1.3 Why GQA saves so much

If the same model used standard MHA (64 KV heads), KV per token would be 2.5 MB, eight times the GQA figure. At 128K context a single request's KV would reach 320 GB — it does not fit on a GPU at all.

That is the logic of the MHA → MQA → GQA progression:

| Scheme | KV heads | KV cache | Quality |
| --- | --- | --- | --- |
| MHA | = number of Q heads | largest | baseline |
| MQA | 1 | smallest | degraded |
| GQA | in between (e.g. 8) | controllable | close to MHA |

GQA is an engineering compromise that won: 8 KV heads serving 64 Q heads, KV cache down to one eighth, quality essentially intact. **It is a textbook case of an infrastructure constraint reshaping model architecture**, and it is what this book keeps trying to show: model design and infrastructure are not two separate things.

#### 1.4 Why MoE lowers activated compute

MoE replaces the feed-forward layer with N experts and routes each token to k of them. DeepSeek-V3 has 671 billion total parameters and activates 37 billion per token ([paper](https://arxiv.org/abs/2412.19437)).

Compute scales with activated parameters; memory scales with total parameters. So MoE's benefit and its price are both explicit:

- **Benefit**: for the same compute budget, model capacity is more than ten times larger.
- **First cost**: memory must hold every expert. 671B of weights is 671 GB even in FP8, which forces multi-GPU.
- **Second cost**: AllToAll communication. Tokens must be sent to the GPU holding their expert and collected back after. That is two AllToAlls, and the traffic grows with batch size and top-k.

**MoE's demands on AllToAll are the direct reason rack-scale architectures exist** — designs like NVL72 that make 72 GPUs one NVLink domain. If expert parallelism exceeds the NVLink domain, AllToAll crosses the inter-node network, bandwidth falls by an order of magnitude, and communication eats the benefit immediately.

#### 1.5 Why prefill and decode have completely different resource profiles

This is the single most important distinction in inference optimization.

|  | Prefill | Decode |
| --- | --- | --- |
| What it does | Processes the entire input prompt | Generates one token |
| Parallelism | All tokens at once | One token |
| Bottleneck | Compute | Memory bandwidth |
| Arithmetic intensity | High (hundreds of FLOP/Byte) | Very low (about 1 FLOP/Byte with FP16 weights) |
| Metric | TTFT | TPOT |

In numbers. A prefill over 8K of context needs roughly 2×70e9×8192 = 1.15×10¹⁵ FLOPs; one decode step needs 2×70e9 = 1.4×10¹¹ FLOPs. **A ratio of 8,192** — exactly the context length, because prefill processes 8,192 tokens in parallel.

Decode's problem is at the other end. Every generated token reads the whole weight set out of HBM:

| Precision | 70B weights | H100 per-step floor | H200 | B200 |
| --- | --- | --- | --- | --- |
| FP16 | 140 GB | 41.8 ms | 29.2 ms | 17.5 ms |
| FP8 | 70 GB | 20.9 ms | 14.6 ms | 8.8 ms |
| INT4 | 35 GB | 10.4 ms | 7.3 ms | 4.4 ms |

(Bandwidths: H100 3.35 TB/s, H200 4.8 TB/s, B200 8.0 TB/s. This assumes all weights fit on one GPU; FP16's 140 GB in fact does not, and is included only as a bandwidth-floor reference. Under tensor parallelism the weights are sharded and effective bandwidth adds up across GPUs.)

The table says two things. **First, quantization is a direct linear speedup for decode** — FP16 to FP8 halves latency. **Second, at batch size 1 you are wasting almost all of your compute.** The H100's machine balance point is 295 FLOP/Byte while single-request decode's arithmetic intensity with FP16 weights is 1, meaning over 99% of the compute sits idle. To saturate it you need a batch of roughly 295. There is a trap here: switching to FP8 does not necessarily lower that threshold. If you quantize only the weights and still compute the matrix multiply in BF16, arithmetic intensity doubles and the threshold drops to about 148; but if the matrix multiply also runs in FP8, peak doubles too (H100 FP8 dense is about 1,979 TFLOPS, balance point about 591) and the threshold is still about 295. **FP8 saves bandwidth and per-step latency, not the batch size needed to saturate compute.**

Which gives continuous batching its entire value: gather concurrent requests together and serve dozens or hundreds of them with one pass over the weights. **In the decode phase, batching is almost free throughput.**

And it gives PD disaggregation its logic: prefill wants compute, decode wants bandwidth, and mixing them in one batch means one long prefill stalls every request currently decoding (the classic TTFT-versus-TPOT conflict). Two fixes: chunked prefill (slice a long prefill and interleave the chunks between decode steps) and PD disaggregation (use separate GPU pools outright).

#### 1.6 Precision formats at a glance

| Format | Width | Typical use | Watch out for |
| --- | --- | --- | --- |
| FP32 | 32 | Optimizer state, precision-sensitive accumulation | Rarely used for the forward pass now |
| TF32 | 19 | FP32 replacement from Ampere onward | Slightly lower precision, enabled by default |
| FP16 | 16 | Early mixed precision | Narrow dynamic range, needs loss scaling |
| BF16 | 16 | Today's training default | FP32's range, lower precision, no loss scaling needed |
| FP8 | 8 | Used in both training and inference | Needs per-tensor or per-block scaling |
| INT8 / INT4 | 8 / 4 | Inference quantization | Needs calibration, costs quality |
| FP4 / NVFP4 | 4 | Inference format from Blackwell onward | Block-level scaling; better than naive INT4 |

**The practical point: BF16 displaced FP16 as the training default because its exponent field is as wide as FP32's.** FP16's dynamic range is too narrow — small gradients underflow to zero, and you need engineering scaffolding like loss scaling to catch them. BF16 removes that problem at the cost of mantissa bits, and training tolerates reduced precision far better than reduced range.

#### Practice questions

1. A 32-layer 8B model with GQA, 4 KV heads, head\_dim 128, FP16, at 64K context: how large is a single request's KV cache? (Answer: 2×32×4×128×2 = 65,536 B/token; at 64K context, 4 GB)
2. Your inference service shows a TPOT of 25 ms for a 70B FP16 model (140 GB of weights, which does not fit in one H100's 80 GB) running TP=2 on two H100s. Is that plausible? (Each GPU reads only its half of the weights per step: 70 GB ÷ 3.35 TB/s ≈ 20.9 ms, the bandwidth floor. 25 ms implies 84% efficiency, which is high for a single request — and that ignores TP's AllReduce overhead, so the batch is probably very small. If the batch is large, throughput rather than TPOT is the number to watch.)
3. Why is it true that "swapping in a card with more compute but no more bandwidth may leave inference throughput completely unchanged"?

### Chapter 2 — GPU Hardware: How to Read a Spec Sheet

#### 2.1 The four numbers on a spec sheet that actually matter

A vendor spec page has dozens of rows, but capacity planning and procurement need four:

1. **Dense compute (excluding sparsity)** — sets prefill and training speed.
2. **Memory capacity** — sets whether the model fits and how much KV cache you get.
3. **Memory bandwidth** — sets decode speed.
4. **NVLink bandwidth** — sets how wide tensor parallelism can go.

Official specifications (note the sparse/dense labeling):

| Model | Memory | Bandwidth | NVLink/GPU | BF16 dense | TDP |
| --- | --- | --- | --- | --- | --- |
| [H100 SXM](https://www.nvidia.com/en-us/data-center/h100/) | 80 GB HBM3 | 3.35 TB/s | 900 GB/s | ~989 TFLOPS | up to 700 W |
| [H200 SXM](https://www.nvidia.com/en-us/data-center/h200/) | 141 GB HBM3e | 4.8 TB/s | 900 GB/s | ~989 TFLOPS | up to 700 W |
| [Rubin (in NVL72)](https://www.nvidia.com/en-us/data-center/vera-rubin-nvl72/) | 288 GB HBM4 | 19.2 TB/s | 3 TB/s | 4 PFLOPS | not published |

The table tells a story on its own: **from H100 to H200, compute did not move at all, while bandwidth rose 43% and capacity 76%.** That is not a vendor withholding progress; it is a direct answer to the gap curve in Part I — inference workloads are short on bandwidth and capacity, not compute. If your workload is decode-dominated, H100 to H200 is a real upgrade; if it is prefill-dominated, the gain is close to zero.

> ⚠️ **Rule one for reading a spec sheet: establish whether it is sparse or dense.** NVIDIA's Tensor Core performance rows include structured 2:4 sparsity by default, marked in a page footnote. The dense value is usually half the sparse one. Real training and inference are almost always dense, so **if you compute MFU from a spec page and forget to divide by two, your utilization number is halved out of thin air** — and then you spend a week optimizing a problem that does not exist.

The Vera Rubin NVL72 spec page is a good example: NVFP4 inference is listed at 50 PFLOPS (footnoted as sparse) and NVFP4 training at 35 PFLOPS (footnoted as dense). **Those two numbers cannot be compared directly**, even though they are printed on adjacent rows of the same table.

#### 2.2 The GPU memory hierarchy

Understand this hierarchy and techniques like FlashAttention stop being magic.

| Level | Capacity scale | Bandwidth scale | Latency |
| --- | --- | --- | --- |
| Registers | hundreds of KB per SM | extremely high | ~1 cycle |
| Shared memory / L1 | ~200 KB per SM | ~10 TB/s | tens of cycles |
| L2 | tens of MB | several TB/s | hundreds of cycles |
| HBM | 80–288 GB | 3–19 TB/s | ~500 cycles |
| Host memory (over PCIe) | TB scale | ~64 GB/s | microseconds |

**The key realization: HBM is called "high-bandwidth memory," but inside the GPU it is the slowest level.** One HBM access costs tens of times what on-chip SRAM costs. So the central question in GPU kernel optimization is always the same: **touch HBM as little as possible.** Operator fusion (merge small operators so intermediates stay in registers), FlashAttention (tile and finish softmax in SRAM), persistent kernels — all are the same idea implemented differently.

**A note on the execution model, because debugging keeps coming back to it.** A launched kernel is divided into thread blocks, each of which executes on one SM; within an SM, threads are scheduled in lockstep groups of 32 (a warp), one instruction acting on all 32 at once. Three consequences follow. First, if a block's thread count is not a multiple of 32, some threads idle. Second, when threads in the same warp take different branches of a conditional (warp divergence), the two branches execute serially. Third, the number of warps resident on an SM at once (occupancy) is limited by register and shared-memory usage; use too much and the SM has too few warps to hide memory latency. **This is also why "too many tiny kernels" is fatal:** each launch carries a fixed cost on the order of a microsecond, and the launch overhead of a thousand small kernels can exceed the computation itself — §6.9's debugging order runs into it again.

#### 2.3 MIG, MPS, and time-slicing: three ways to share a GPU

| Method | Isolation | Blast radius | Fits |
| --- | --- | --- | --- |
| MIG | Hardware partitioning; memory and SMs physically isolated | Independent | Multi-tenant, small-model inference |
| MPS | Processes share a context, no memory isolation | One crash can take out others | Trusted multi-process within one tenant |
| Time-slicing | Time-division multiplexing, no isolation | Mutual preemption, heavy latency jitter | Development and test environments |

**The practical call: if you sell compute externally or run multi-tenant, MIG is the only option.** Neither MPS nor time-slicing isolates memory, so one tenant's OOM hits the others, and the performance interference cannot be explained to a customer. The price is that MIG's partition granularity is fixed and partitions cannot do NVLink communication with each other — so MIG only suits inference workloads that fit on one GPU.

#### 2.4 XID: the GPU's language for failure

XIDs are the error codes NVIDIA's driver uses to report GPU anomalies; they appear in `dmesg` and `nvidia-smi -q`. They are the most important signal set in GPU operations. By how you respond, they fall into three classes:

| Class | Typical XIDs | Meaning | Response |
| --- | --- | --- | --- |
| Application-level | 13, 31 | Illegal instruction or illegal memory access | Usually a bug in user code; no need to swap the card |
| Recoverable hardware | 63, 64, 94 | ECC page retirement or row remapping | Log it, watch the rate, reboot at a convenient time |
| Serious hardware | 48, 74, 79, 95, 119, … | Double-bit ECC, uncontained ECC (95), NVLink errors, GPU off the bus, GSP timeout | Isolate the node and start the repair process |

**The operating principle: judge XIDs by rate, not by occurrence.** An occasional single-bit ECC correction is normal (HBM has error correction for a reason); but a card producing dozens of row remappings a day is an HBM on its way out, and it should be swapped before it fails outright and takes a thousand-GPU training job down with it.

> ⚠️ XID numbering and meaning change across driver versions, and some codes have several causes. The table above is a way of thinking, not a reference; for the official explanation of a specific code, consult NVIDIA's XID Errors documentation for your driver version. This book does not enumerate codes, because such a list goes stale quickly while "sort into three classes, watch the rate, correlate with topology position" does not.

#### 2.5 How a fault propagates into business impact

This is the chain newcomers overlook and experts reach for constantly:

**One GPU throttles → its tensor-parallel group slows → the whole data-parallel AllReduce waits for it → cluster-wide step time rises.**

Synchronous distributed training runs at the speed of its slowest GPU. One card throttling 20% because of a cooling problem produces, on a 10,000-GPU cluster, exactly this: **the whole cluster is 20% slower.** That is why infrastructure engineers watch `nvidia-smi`'s clock throttle reasons, and why automatic slow-node detection and eviction exist.

A useful diagnostic command:

```bash
nvidia-smi --query-gpu=index,clocks_throttle_reasons.active,temperature.gpu,power.draw --format=csv
```

If the throttle reasons include `SW Thermal Slowdown` or `HW Power Brake`, this is a cooling or power problem, not a broken GPU — go check the facility inlet temperature and the PDU rather than filing an RMA.

#### Practice questions

1. A vendor advertises an accelerator at "2,000 TFLOPS of FP16, more than twice the H100." What two questions do you ask? (Does it include sparsity; what is the memory bandwidth — double the compute with unchanged bandwidth will not make inference faster)
2. One card in an 8-GPU node has a persistently non-zero `clocks_throttle_reasons.active` and training step time is up 18%. What do you check first? (That card's temperature and power draw, to tell cooling from power delivery; also confirm whether the card is in a tensor-parallel group, which explains why a single-card problem slows everything)
3. Why is it said that "MIG suits inference but not training"?

### Chapter 3 — High-Performance Networking and GPU Communication

#### 3.1 What RDMA actually saves

Sending a packet over conventional TCP/IP moves the data from the application buffer to a kernel buffer to the NIC. The receiver does it in reverse. Every copy costs CPU time and memory bandwidth, plus context switches.

What RDMA does is **let the NIC read and write the remote application's memory directly, with no kernel involvement and no CPU copying.** The application registers memory with the NIC in advance (pinning the pages and building the address mapping), after which transfers are NIC-to-NIC operations.

Add GPUDirect RDMA and host memory drops out as well:

| Path | Data flow | Performance |
| --- | --- | --- |
| Plain TCP | GPU → host memory → kernel → NIC | Worst, high CPU usage |
| RDMA (no GPUDirect) | GPU → host memory → NIC | Middling, one extra PCIe round trip |
| GPUDirect RDMA | GPU memory → NIC | Best, data never touches the host |

**There is a crucial hardware precondition: the GPU and the NIC must sit under the same PCIe switch, or at least in the same NUMA node.** Otherwise the data detours through the CPU's root complex, possibly across QPI/UPI, and both bandwidth and latency degrade visibly. That is what `nvidia-smi topo -m` is for:

```bash
nvidia-smi topo -m
```

The path markers in the output, best to worst: `NV#` (NVLink, best) > `PIX` (same PCIe switch) > `PXB` (across switches) > `NODE` (same NUMA, different root complex) > `SYS` (across NUMA, worst).

**When accepting a new cluster, run this on every machine and archive the output.** Assembly errors, inconsistent BIOS settings, and NICs in the wrong slot all show up here. The most typical failure I have seen: a few machines in a batch had their NIC in the wrong slot, giving them half everyone else's inter-node bandwidth, while every software-layer setting was correct.

#### 3.2 InfiniBand versus RoCE: how to choose

|  | InfiniBand | RoCEv2 |
| --- | --- | --- |
| Physical layer | Dedicated | Ethernet |
| Flow control | Link-layer credits, lossless by construction | Configured via PFC + ECN |
| Management | Unified subnet manager | Switch-by-switch configuration |
| Tuning difficulty | Low, works out of the box | High; misconfiguration means drops or deadlock |
| Ecosystem | Largely single-vendor | Multi-vendor, integrates with existing networks |

**A very practical conclusion: if your team has no dedicated network engineer, choose InfiniBand.** RoCE's cost advantage is real, but it shifts the complexity into configuration: PFC priority mapping, ECN thresholds, DCQCN parameters, buffer allocation. Get any of them wrong and it surfaces under heavy traffic as intermittent performance collapse, which is extremely hard to reproduce.

**The two most common RoCE traps:**

1. **PFC deadlock.** PFC is hop-by-hop backpressure; if the topology contains a cycle, the backpressure waits on itself and the whole network stops forwarding. This is RoCE's most frightening failure mode.
2. **ECN thresholds set too high.** Marking only when the queue is nearly full leaves DCQCN no time to slow down; the overflow triggers PFC and performance falls off a cliff. The correct approach is to set the ECN threshold well below the PFC trigger point so congestion control acts before backpressure does.

#### 3.3 Collective communication: four operations to know cold

| Operation | What it does | Where it is used | Traffic |
| --- | --- | --- | --- |
| AllReduce | Sum across all GPUs, result broadcast to all | Data-parallel gradient synchronization | 2(N-1)/N × S |
| AllGather | Every GPU collects every other GPU's data | ZeRO parameter gathering |  (N-1)/N × S |
| ReduceScatter | Sum, then each GPU keeps one slice | ZeRO gradient reduction | (N-1)/N × S |
| AllToAll | Every GPU sends different data to every other | MoE expert routing | Heaviest, most topology-sensitive |

**AllReduce = ReduceScatter + AllGather.** That identity explains why ZeRO saves memory without adding traffic: it splits one AllReduce in half, and in the interval each GPU holds only part of the data.

#### 3.4 Working out how long an AllReduce takes

Ring AllReduce moves 2(N-1)/N × S. As N grows the coefficient approaches 2, which means **however large the cluster gets, ring AllReduce never moves more than 2S.** That is the ring algorithm's most elegant property.

Take a 70B model's FP16 gradients (140 GB):

| Scenario | Link bandwidth | 64-GPU AllReduce time |
| --- | --- | --- |
| Within an NVLink domain | 450 GB/s | ~0.6 s |
| Inter-node, one 400G port | 50 GB/s | ~5.5 s |
| Inter-node, 8 NICs in parallel rails | 400 GB/s | ~0.7 s |

**This is the most important table in the chapter.** It explains why a modern GPU server has eight NICs (one per GPU) and why rail-optimized topologies exist — give every GPU its own NIC and its own switch plane and the bandwidth adds up. Get it wrong (all GPUs crowding onto one NIC) and you land on the middle row: **eight times slower.**

#### 3.5 How NCCL picks an algorithm

NCCL selects automatically based on message size and topology:

- **Ring**: best bandwidth, latency grows linearly with N. Use for large messages.
- **Tree**: O(log N) latency, poorer bandwidth utilization. Use for small messages and large clusters.
- **NVLS** (NVLink SHARP): offloads the reduction into NVSwitch hardware so the data traverses once.

**The first step in tuning is not changing the algorithm — it is confirming NCCL did not take the wrong path.** With `NCCL_DEBUG=INFO` the log prints the channels and algorithms actually in use. A common problem is NCCL falling back to host memory or even TCP because a NIC was not detected or GPUDirect was not enabled.

```bash
# The three debug switches you will use most
export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=INIT,NET,GRAPH
# Show which NIC and protocol are actually in use
export NCCL_IB_DISABLE=0
```

If the log shows `NET/Socket` instead of `NET/IB`, RDMA is not in effect at all, and tuning any algorithm parameter is wasted effort.

#### 3.6 Overlapping computation and communication

This is the core idea in distributed-training performance work: communication time hidden behind computation might as well not exist.

Concretely: backpropagation runs back to front, so the last layer's gradients are ready first. While the second-to-last layer is computing, the last layer's gradients can already be on the wire. That is the principle behind gradient bucketing: accumulate to a threshold, then fire an asynchronous AllReduce.

**But overlap has a precondition: communication must take less time than computation.** If your AllReduce takes 5 seconds and a step's computation takes 2, no amount of overlapping hides it. At that point you check the network, not the bucket size.

#### Practice questions

1. `ib_write_bw` between two machines measures 23 GB/s on 400G NICs. Normal? (400 Gb/s = 50 GB/s theoretical, so 23 GB/s is 46% — not normal. Check in order: is PCIe running at Gen5 x16, NUMA affinity between NIC and GPU, negotiated link rate)
2. An MoE model's AllToAll is fine on one 8-GPU node, but at 16 GPUs across two nodes throughput falls to a twelfth. Why? (You left the NVLink domain; AllToAll now goes entirely over the network, and AllToAll is the most bandwidth-sensitive of all the collectives)
3. Why are "RoCE cluster performance problems often intermittent"? (PFC/ECN effects are congestion-triggered and only surface under particular traffic patterns, which routine testing rarely reproduces)

### Chapter 4 — Servers and Data Centers

#### 4.1 Why an AI rack is not an ordinary rack

A traditional data center rack draws 5–10 kW and air cooling suffices. An eight-GPU H100 server draws 8×700 W = 5.6 kW in GPUs alone; with CPUs, memory, NICs, and fans the box clears 10 kW comfortably. **Four per rack is 40 kW — more than four times what a conventional facility was designed for.**

That is the starting point for the whole physical transformation of the data center:

| Problem | Conventional approach | AI data center approach |
| --- | --- | --- |
| Cooling | Air | Liquid (direct-to-chip cold plates), with CDUs and manifolds |
| Power | A PDU per rack | Busbar, 48 V DC or HVDC |
| Density | 5–10 kW/rack | 40–130+ kW/rack |
| Unit of delivery | The server | The whole rack |

**What this means for you: you cannot deploy a modern AI cluster in a conventional facility.** This is not a configuration problem, it is a physical one. Many "we bought the GPUs but we cannot power them" situations start here.

#### 4.2 NUMA: an underrated performance killer

A modern dual-socket server has two CPUs, each with its own memory and PCIe lanes. Cross-NUMA access traverses the inter-CPU link (UPI) at lower bandwidth and higher latency.

The classic trap: the data-loading process runs on NUMA 0 while the GPU it feeds hangs off PCIe under NUMA 1. Every batch crosses UPI. What you see is GPU utilization hovering around 60% while everyone reads the model code.

```bash
# See the topology clearly
lscpu | grep -i numa
numactl --hardware
nvidia-smi topo -m

# Run bound to the right NUMA node
numactl --cpunodebind=0 --membind=0 python train.py
```

**The practical rule: the process, its memory, its GPU, and its NIC all belong to the same NUMA node.** In multi-GPU training, the usual approach is to bind each rank to the NUMA node its GPU belongs to.

#### 4.3 PCIe: work out whether you have enough lanes

| Generation | Per-lane rate | x16 unidirectional bandwidth |
| --- | --- | --- |
| Gen3 | 8 GT/s | ~16 GB/s |
| Gen4 | 16 GT/s | ~32 GB/s |
| Gen5 | 32 GT/s | ~64 GB/s |
| Gen6 | 64 GT/s | ~128 GB/s |

**An arithmetic you must be able to do: a 400G NIC needs 50 GB/s, which already exceeds PCIe Gen4 x16's 32 GB/s.** So a 400G NIC must sit in a Gen5 x16 slot. If one machine's NIC ends up in a Gen4 slot, or negotiates down to Gen4 because of signal integrity, its inter-node bandwidth is halved.

```bash
# Compare the negotiated rate (LnkSta) against the capability (LnkCap)
lspci -vvv -s <bdf> | grep -E 'LnkCap|LnkSta'
```

**LnkSta below LnkCap is a mandatory check at cluster acceptance.** This kind of downgrade raises no error and triggers no alert; it just makes your cluster half as fast, and very likely only two or three machines out of a dozen are affected — and synchronous training is held back by the slowest.

#### 4.4 What rack-scale architecture solves

A conventional eight-GPU server's NVLink domain is eight GPUs. Rack-scale architectures (GB200/GB300 NVL72, Vera Rubin NVL72) put 72 GPUs into one NVLink domain.

Take [GB200 NVL72](https://www.nvidia.com/en-us/data-center/gb200-nvl72/): the rack provides 13.4 TB of HBM3E, 576 TB/s of memory bandwidth, and 130 TB/s of NVLink bandwidth. By [Vera Rubin NVL72](https://www.nvidia.com/en-us/data-center/vera-rubin-nvl72/) those three become 20.7 TB of HBM4, 1,400 TB/s, and 216 TB/s.

**It solves one very specific problem: expert parallelism for MoE models.** With 256 experts and expert parallelism of 8, each GPU holds 32 experts; at 64, each holds 4, and the memory pressure drops sharply. But EP=64 on eight-GPU boxes means AllToAll across eight machines, and the communication cost eats the gain. Put it in a 72-GPU NVLink domain and EP=64's AllToAll stays entirely on NVLink.

**The hardware that holds up an NVLink domain is NVSwitch.** All-to-all direct GPU links inside an eight-GPU box reach that scale and no further; beyond it you must switch. NVSwitch is a dedicated switching chip that aggregates each GPU's NVLink lanes so that any two GPUs in the domain have a full-bandwidth path. A rack-scale 72-GPU domain rests on a set of NVSwitches — so "how large is the NVLink domain" is physically the same question as "how many GPUs has NVSwitch wired into one switching fabric." At acceptance it is a line item of its own: NVSwitch reports its own XIDs and link errors, and whole-system all-to-all bandwidth that misses spec is frequently not the GPUs' fault.

**While we are here, three names that get confused.** HGX is the eight-GPU baseboard (NVSwitch included) that NVIDIA sells to server vendors, around which every vendor builds its system; DGX is NVIDIA's own complete-system brand; MGX is a modular rack reference design. The "eight-GPU box" you buy is almost always some vendor's HGX system. There is also a physical detail that gets overlooked: whether GPU-to-switch links use DAC (passive copper — under three meters, cheap, no power) or AOC / optical modules (long reach, expensive, needs cooling, and fails) directly determines cabling cost and failure rate — §10.1's "find the marginal optical module before the link fails outright" is about the bit-error counters at this layer.

#### 4.5 What rack delivery acceptance involves

Many people have never done this and all of them eventually will. In order:

1. **Physical and environmental**: inlet temperature, liquid-cooling loop pressure and leak detection, power redundancy.
2. **Firmware consistency**: BIOS, BMC, CPLD, GPU firmware, NIC firmware all identical across the rack. **Version mismatch is the number one source of hard-to-diagnose faults.**
3. **Topology verification**: identical `nvidia-smi topo -m` output on every machine; PCIe LnkSta as expected.
4. **Single-GPU baseline**: memory bandwidth, compute, memory capacity, power curve.
5. **Single-node multi-GPU**: NVLink bandwidth test (P2P), `nccl-tests` across eight GPUs.
6. **Inter-node**: `ib_write_bw` point to point, `nccl-tests` across the cluster, burn-in.
7. **Sustained load**: at least 24 hours at full load, watching temperature, throttling, and XIDs.

**Step 7 is the one most people skip, and the one they should skip least.** Cooling and power problems only surface after hours at sustained full load; a short test looks perfect. Discovering them after production traffic arrives costs far more.

#### Practice questions

1. A 400G NIC is in a PCIe Gen4 x16 slot. What is the measured bandwidth ceiling? (~32 GB/s, under two thirds of what the NIC can do)
2. Why is "firmware version mismatch the number one source of hard-to-diagnose faults"?
3. One machine in your cluster has 30% higher step time than the rest, with normal GPU utilization, temperature, and XIDs. What else do you check? (PCIe negotiated rate, NUMA binding, NIC rate, whether GPUDirect is actually in use)

### Chapter 5 — Linux and the System Layer

This chapter does not repeat a general Linux tutorial; it covers only what matters especially for AI infrastructure.

#### 5.1 Debugging tools at a glance

| Problem | Tool | What to look at |
| --- | --- | --- |
| Low GPU utilization | `nvidia-smi dmon`, Nsight Systems | Not enough computation, or waiting on data |
| CPU is the bottleneck | `top`, `perf top` | Is preprocessing saturating the cores |
| Slow I/O | `iostat -x 1`, `fio` | await, %util |
| Memory | `free -h`, `dmesg \| grep -i oom` | Has the OOM killer been at work |
| Network | `ethtool -S`, `ib_write_bw` | Drops, bit errors, actual bandwidth |
| Hardware events | `dmesg -T`, `journalctl -k` | XIDs, PCIe errors, thermal alerts |
| Topology | `lscpu`, `lspci -tv`, `numactl -H` | NUMA and PCIe hierarchy |

#### 5.2 Four tuning points people forget

1. **HugePages.** Under large-model memory access patterns, TLB misses are a real cost.
2. **IRQ affinity.** If all NIC interrupts land on CPU 0, that core saturates under high bandwidth and becomes an invisible bottleneck. Spread the interrupts across several cores on the NIC's NUMA node.
3. **CPU frequency governor.** The default `powersave` makes latency erratic; training nodes should use `performance`.
4. **File descriptor and shared memory limits.** Multi-process DataLoaders hit `ulimit` and `/dev/shm` limits easily, showing up as random training crashes.

```bash
# Insufficient shared memory is the most common trap when running PyTorch in a container
docker run --shm-size=32g ...
```

#### 5.3 GPUs inside containers

Using a GPU from a container requires three layers to cooperate: the host driver, the container runtime (NVIDIA Container Toolkit), and the CUDA runtime inside the container.

**The key rule: the CUDA runtime in the container may be older than what the host driver supports, but never newer.** That is a hard constraint when upgrading a cluster: keeping up with a new framework often means upgrading the driver cluster-wide first, which is a rolling-restart-scale operation. Budget for it when planning maintenance windows.

**More important than that single rule is the whole version matrix.** A working AI cluster has at least five things whose versions must line up: the GPU driver, CUDA, NCCL, the training framework (PyTorch and friends), and on the RDMA side the OFED / rdma-core stack plus NIC firmware. Every pair has a compatibility window, and the typical symptom of a mismatch is not an error — it is performance that is inexplicably short of where it should be, or multi-node training that hangs intermittently. There is only one engineering answer: **lock those five versions, together with NIC and GPU firmware, into a single table; keep it uniform cluster-wide; upgrade as a unit; and make it a daily health check item** (§11.2). §4.5's "firmware version mismatch is the number one source of hard-to-diagnose faults" has its root cause right here.

#### Practice questions

1. Training crashes at random mid-run and the log says only "DataLoader worker killed." What do you check first? (The size of `/dev/shm`, and OOM records in `dmesg`)
2. Why can GPU utilization read 100% while training is slow? (Utilization only means "a kernel is running," not that the compute units are saturated. It may be a flood of tiny kernels, or communication kernels occupying the GPU)

### Chapter 6 — Distributed Training

#### 6.1 Why multi-node multi-GPU is mandatory: a memory calculation

Training stores four things. Take a 70B model with BF16 mixed precision and Adam:

| Item | Bytes per parameter | 70B total |
| --- | --- | --- |
| Weights (BF16) | 2 | 140 GB |
| Gradients (BF16) | 2 | 140 GB |
| Adam first moment (FP32) | 4 | 280 GB |
| Adam second moment (FP32) | 4 | 280 GB |
| FP32 master weights | 4 | 280 GB |
| **Total** | **16** | **~1,120 GB** |

**And that is before activations.** An H100 has 80 GB — model state alone needs 14 of them. That is the origin of distributed training: not speed, but fitting at all.

Remember the **16 bytes per parameter** rule of thumb (BF16 mixed precision with Adam). To estimate any model's training memory, start by multiplying the parameter count by 16.

**Those 16 bytes are not arbitrary; unpack them and every one is causal.** Backpropagation produces a gradient per parameter, so gradients match parameters in count (BF16, 2 bytes). Adaptive optimizers like Adam keep a first moment per parameter (a moving average of the gradient, deciding which direction to go) and a second moment (a moving average of the squared gradient, deciding how big a step to take in that dimension), both stored in FP32 for 8 bytes. And you keep an FP32 master copy of the weights: BF16 has only 8 mantissa bits, so a very small update added to a BF16 weight is rounded straight away and training stalls; so updates accumulate in the FP32 copy and are cast back to BF16 for the forward pass. 2 + 2 + 4 + 4 + 4 = 16. **Switch to an optimizer that keeps no moments (SGD, say) and the number changes** — which is why any memory calculation must state which optimizer it assumes.

#### 6.2 Five kinds of parallelism and what each solves

| Parallelism | What it splits | What it solves | Communication cost | Which level it belongs at |
| --- | --- | --- | --- | --- |
| DP / DDP | Data | Not enough throughput | One AllReduce per step | Inter-node (lowest frequency, overlappable) |
| TP | A single layer's matrices | A layer too large to fit | Several AllReduces per layer, very frequent | Inside the NVLink domain |
| PP | Layers into stages | The whole model does not fit | Only boundary activations, small | Inter-node acceptable |
| EP | Experts | Too many MoE experts | AllToAll, large and irregular | Inside the NVLink domain |
| SP / CP | Sequence | Activations too large at long sequence | Works with TP | Follows TP |

**The last column is the essence of the chapter.** There is one mapping rule for parallelism strategy: **put the splits with large, frequent traffic at the level with high bandwidth.** Concretely:

- TP does an AllReduce in both the forward and the backward pass of every layer — an 80-layer model does hundreds per step. **So TP must never cross machines** (unless you are inside a rack-scale NVLink domain such as NVL72).
- DP does one AllReduce per step and it can overlap with the backward pass. **So DP goes on the outside, across machines.**
- PP moves only layer-boundary activations, the smallest traffic of all — **also suitable across machines**, but it has the bubble problem.

A typical 10,000-GPU configuration: TP=8 (NVLink within a node) × PP=16 (inter-node) × DP=78 (inter-node).

#### 6.3 The pipeline bubble

PP cuts the model into P stages by layer. Naively, stage one finishes and waits for stage two; while stage two computes, stage one idles. The idle fraction is the bubble ratio.

Splitting a batch into m microbatches:

```latex
\text{bubble ratio} = \frac{P - 1}{m + P - 1}
```

| P (pipeline stages) | m=1 | m=8 | m=32 | m=128 |
| --- | --- | --- | --- | --- |
| 4 | 75% | 27% | 8.6% | 2.3% |
| 16 | 94% | 65% | 32% | 10.5% |

**Conclusion: the microbatch count must far exceed the stage count — at least 4× as a rule of thumb.** That is also why PP and a large global batch size go together: without enough microbatches, the pipeline is burning money.

**Gradient accumulation is the tool directly related to microbatches.** The mechanism is simple: run k microbatches back to back, accumulating gradients without synchronizing, and only on the k-th trigger an AllReduce and a parameter update. It buys two things — a large effective global batch on small memory (memory only has to hold one microbatch's activations) and a k-fold reduction in communication count. The price is that parameters do not update across those k steps, so convergence behaves like one large batch rather than k small ones. Microbatches in pipeline parallelism are gradient accumulation in essence; they are two names for the same thing: **global batch = microbatch size × accumulation steps × data parallelism degree**, and those three numbers have to be tuned together.

Interleaved 1F1B scheduling compresses the bubble further at the cost of more communication.

#### 6.4 ZeRO's three stages

ZeRO's insight: most of those 1,120 GB — the optimizer state — is an identical copy on every GPU, which is pure waste.

| Stage | What it shards | 70B model memory on 64 GPUs | Extra communication |
| --- | --- | --- | --- |
| None | — | 1,120 GB/GPU | — |
| ZeRO-1 | Optimizer state | ~293 GB/GPU | None |
| ZeRO-2 | + gradients | ~155 GB/GPU | None |
| ZeRO-3 | + weights | ~17.5 GB/GPU | About 50% more |

(The table splits §6.1's 16 bytes per parameter as weights 2 + gradients 2 + optimizer-related 12, sharded across 64 GPUs. Activations not included.)

**ZeRO-1 and ZeRO-2 are a free lunch and should be on by default.** The identity from earlier (AllReduce = ReduceScatter + AllGather) is the reason: you were going to do both steps anyway, so you may as well hold only your own slice in between.

ZeRO-3 is different: every time a layer's weights are needed they are AllGathered back temporarily and discarded after. **That is trading communication for memory, and it hurts when inter-node bandwidth is short.**

#### 6.5 Activation recomputation

Activations — the intermediate results saved for the backward pass — can exceed the model weights at long sequence lengths. Activation checkpointing stores only block boundaries and recomputes the interiors during the backward pass.

**The trade: memory drops to roughly the square root scale at the cost of one extra forward pass, about 33% more computation.** When memory is tight this is a good deal, because the alternatives (more TP, more PP) cost more.

#### 6.6 Fault tolerance: the real problem at 10,000 GPUs

This is the part tutorials cover least and that matters most in practice.

The Llama 3 training report provides a valuable data point: on a cluster of up to 16,384 H100s, a 54-day training run saw 419 unexpected interruptions, with GPU-related problems the largest category, and effective training time above 90% ([Llama 3 paper](https://arxiv.org/abs/2407.21783)).

Work it out: 419 / 54 days = **one interruption every 3.1 hours on average**. That implies a per-GPU MTBF of roughly 51,000 hours (about 5.8 years). With that per-GPU MTBF you can extrapolate to any scale:

| Cluster size | Expected interval between failures |
| --- | --- |
| 1,024 GPUs | ~48 hours |
| 8,192 GPUs | ~6 hours |
| 65,536 GPUs | ~0.8 hours |

**This table changes everything.** At the thousand-GPU scale something breaks every two days and humans can keep up; at ten thousand, **something breaks less than every hour**, and automated failure detection, node eviction, and job restart become mandatory. That is the entire reason elastic training and fast checkpointing exist.

#### 6.7 How to set the checkpoint interval

This question has a standard answer. The Young/Daly formula gives the optimum:

```latex
T_{opt} = \sqrt{2 \times C \times \text{MTBF}}
```

where C is the time to write one checkpoint. Plugging in the MTBFs above:

| Cluster size | MTBF | Checkpoint time | Optimal interval | Total waste |
| --- | --- | --- | --- | --- |
| 1,024 GPUs | 48 h | 120 s | ~108 min | 3.7% |
| 8,192 GPUs | 6 h | 300 s | ~60 min | 16.7% |
| 65,536 GPUs | 0.8 h | 600 s | ~30 min | 64.5% |

**The last row is a warning: at ten thousand GPUs, if a checkpoint takes ten minutes you will spend more than half your compute on saving and rolling back.** So very large clusters must do asynchronous checkpointing, tiered checkpointing (to memory first, flushed in the background), or redundant in-memory checkpointing. Bring C down from 600 s to 60 s and the waste falls from 64.5% to 20.4%. One caveat: the last row's optimal interval (~31 minutes) is already the same order as the MTBF (48 minutes), so Young/Daly's premise that the interval is much smaller than the MTBF no longer holds there — treat that 64.5% as an order-of-magnitude upper bound.

#### 6.8 MFU: the only measure of training efficiency

GPU utilization — the percentage in `nvidia-smi` — **cannot be used to measure training efficiency.** It only says "a kernel is running"; a kernel using 1% of the compute still reads 100%.

Use MFU (Model FLOPs Utilization):

```latex
\text{MFU} = \frac{6 \times N \times \text{tokens/s/GPU}}{\text{per-GPU dense peak FLOPS}}
```

(6N is the rule-of-thumb training FLOPs per token: 2N forward, 4N backward. For MoE models, substitute activated parameters.)

Reference values (H100, dense BF16 peak ~989 TFLOPS):

| 70B model throughput | MFU |
| --- | --- |
| 589 tok/s/GPU | 25% |
| 800 tok/s/GPU | 34% |
| 942 tok/s/GPU | 40% |

**The yardstick: 40%–50% MFU on dense-model training is respectable; below 30% means there is an obvious bottleneck.**

A cross-check. The DeepSeek-V3 paper reports 2.788 million H800 GPU hours in total, 14.8T tokens, and 37B activated parameters. By 6×N\_act×D the total is about 3.29×10²⁴ FLOPs; divide by GPU hours and then by 3,600 and you get about 328 TFLOPS per GPU per second. The next step is where it goes wrong most easily: which peak belongs in the denominator? Against the dense BF16 peak (~989 TFLOPS), **MFU is about 33%**; against the dense FP8 peak (~1,979 TFLOPS), **MFU is about 17%**. V3's main matrix multiplications ran in FP8, so a like-for-like comparison should use the latter. A rule follows: **an MFU that does not state which precision's peak is in the denominator, and whether it includes sparsity, is meaningless** — the same training run can be reported as 33% or as 17%, with only the denominator changing. Whenever you see an impressive MFU anywhere, the first thing to ask is "against which peak?" Note the numerator's scope too: the 2.788 million GPU hours are the paper's total across the whole pipeline, while the 14.8T tokens are pretraining only, so the MFU computed here is a conservative lower bound.

#### 6.9 The order to debug low GPU utilization

Work this order and do not skip steps:

1. **Check whether it is waiting on data.** `iostat`, DataLoader worker count, whether the data is local. This is the most common cause.
2. **Check whether it is waiting on communication.** Use Nsight Systems to see how much of the timeline NCCL kernels occupy.
3. **Check whether the kernels are too small.** When a flood of tiny kernels costs more in launch overhead than in computation, consider operator fusion or CUDA Graphs.
4. **Check for a slow node.** Look at the distribution of step time across ranks; the slowest one sets the pace.
5. **Check whether memory bandwidth is saturated.** If you get here and bandwidth is already full, that is normal — switch strategy and reduce data movement.

**This order is sorted by probability × cost to check.** The common newcomer mistake is to start at step 3 (because it looks the most technical), spend three days on kernel optimization, and discover the data was on NFS.

#### Practice questions

1. A 13B model trained with BF16 + Adam: how much memory does the model state need? Can it run on one H100 (80 GB)? (13×16 = 208 GB — it does not fit on one GPU. Use ZeRO-3, or at least 4 GPUs)
2. PP=8, microbatch=16: what is the bubble ratio and how do you reduce it? (7/(16+7) = 30%, too high; raising it to microbatch=64 brings it to 9.9%)
3. Your 70B training runs on 512 H100s at 280 tok/s/GPU. What is the MFU, and is it worth optimizing? (About 23.8%, on the low side — debug in §6.9's order)
4. Why is it said that "TP must never cross machines," and how did NVL72 change that conclusion?

### Chapter 7 — Inference Serving and Optimization

#### 7.1 Four metrics and the tensions between them

| Metric | Meaning | Determined by |
| --- | --- | --- |
| TTFT | Time to first token | Prefill compute, queueing time |
| TPOT | Interval between output tokens | Memory bandwidth, batch size |
| Throughput | System-wide tok/s | Batch size, GPU utilization |
| Concurrency | Requests served at once | KV cache memory |

**Every pair of these trades off against the others; they cannot all be optimal.** That is the fundamental difficulty of inference service design, and the object of all tuning work:

- **Larger batch → throughput up, but each step is longer and queues are longer → both TPOT and TTFT get worse.**
- **Chasing low TTFT → start immediately with a small batch → throughput collapses.**
- **More concurrency → KV cache eats memory → the usable batch shrinks → throughput falls.**

**So the first step in any inference-optimization conversation is to establish which one the business needs.** A chat application and a bulk document-processing application have exactly opposite optimal configurations.

#### 7.2 What PagedAttention solved

Early inference systems preallocated a contiguous block of memory per request, sized for the maximum possible length. The problem is that actual lengths are far below the maximum, so a great deal of memory is reserved and never used.

The vLLM paper measured that in the systems of the day, **only 20.4%–38.2% of KV cache memory actually held token state**; the rest was lost to reservation and internal and external fragmentation ([vLLM paper](https://arxiv.org/abs/2309.06180)).

PagedAttention borrows the operating system's virtual memory idea: cut the KV cache into fixed-size blocks mapped through a block table, with no requirement for physical contiguity. The paper reports near-zero waste and a 2–4× throughput improvement at equal latency.

**A bonus is that sharing becomes nearly free.** Several requests sharing one system prompt? Point them at the same blocks. That is the implementation basis for prefix caching.

#### 7.3 Continuous batching

Traditional static batching: gather N requests, compute them together, and start the next batch only when all are done. The problem is that a request generating 1,000 tokens holds up a request in the same batch that needed 10.

Continuous batching (also called in-flight batching) schedules per token: the batch is re-formed every step, finished requests leave immediately, and new requests join at any time.

**Look at this alongside Chapter 1's numbers:** decode's arithmetic intensity is 1 FLOP/Byte while the H100's balance point is 295. So going from batch=1 to batch in the hundreds gives **near-linear throughput growth with almost no change in per-request latency** — because it is all the same weight read. This is the highest-return move in inference optimization.

#### 7.4 Chunked prefill and PD disaggregation

The problem: a prefill over 8K of context needs the compute of 8,192 decode steps. Squeeze it into the batch and every decoding request waits.

Two answers:

|  | Chunked prefill | PD disaggregation |
| --- | --- | --- |
| Mechanism | Slice long prefills and interleave between decode steps | Separate GPU pools for prefill and decode |
| Advantage | Simple to implement, one cluster | Independent scaling, no interference |
| Drawback | Interference remains | KV cache must cross nodes |
| Fits | Small and medium scale | Large scale, divergent load characteristics |

**PD disaggregation's hard part is KV cache transfer.** When prefill finishes, the whole KV cache has to go to the decode node. Using the earlier numbers: 8K of context is 2.5 GiB of KV, and transferring it within 100 ms needs about 27 GB/s of effective bandwidth — **already beyond a single 200G NIC**. So PD disaggregation is an architecture with heavy network requirements; without RDMA, do not consider it.

#### 7.5 Capacity planning: how much concurrency can you support

The question an inference engineer is asked most often, and it has a fixed algorithm:

```latex
\text{concurrency} = \frac{\text{total memory} \times \text{usable fraction} - \text{weights}}{\text{KV cache per request}}
```

For a 70B model with FP8 weights (70 GB) on H200s (141 GB) at an average 8K of context (2.5 GiB of KV per request, on §1.2's convention), with a 90% usable fraction:

| TP | Total memory | Available for KV | Theoretical concurrency |
| --- | --- | --- | --- |
| 1 | 141 GB | 57 GB | 21 |
| 2 | 282 GB | 184 GB | 68 |
| 4 | 564 GB | 438 GB | 163 |
| 8 | 1,128 GB | 945 GB | 352 |

Note that concurrency grows **superlinearly**: double TP and the weight footprint is unchanged (merely sharded), so all the added space goes to KV. This is a hidden benefit of TP in high-concurrency large-model serving and it is frequently overlooked.

Two corrections to apply:

1. **Use the measured distribution of context length, not the maximum.** Planning against the maximum wastes resources by more than an order of magnitude.
2. **More TP means more communication overhead and higher latency.** TP=8's per-step latency is not one eighth of TP=1's.

#### 7.6 Choosing a quantization scheme

| Scheme | Type | Quality | Fits |
| --- | --- | --- | --- |
| FP8 | Hardware-native (Hopper onward) | Minimal loss | First choice, for weights and activations |
| AWQ / GPTQ | Weight-only to 4 bits | Small loss | When memory is tight |
| NVFP4 | Hardware-native (Blackwell onward) | Better than naive INT4 | Maximum throughput on new hardware |
| KV cache quantization | KV stored as FP8/INT8 | Some loss | Long context, high concurrency |

**Suggested priority: FP8 weights first, then KV cache quantization, and 4-bit weights last.** The reason is that FP8 is natively supported, nearly lossless, and halves bandwidth demand directly, while 4-bit weights carry dequantization overhead that cancels the benefit at large batch sizes.

#### 7.7 Speculative decoding

The idea: use a small model (or a lightweight head on the model itself, such as EAGLE) to guess k tokens at once, then verify them with the large model in a single pass. Correct guesses are profit; wrong ones roll back.

**Why does this pay? Back to the bandwidth accounting.** Verifying k tokens and generating one token read the same weights, at the same bandwidth cost. As long as the acceptance rate is adequate, it is free.

**But there is an important precondition: speculative decoding pays at low concurrency and can be slower at high concurrency.** At high concurrency the batch already saturates the compute, and speculation's extra computation becomes a real cost. That is why many teams adopt speculative decoding and get slower.

#### 7.8 Choosing an engine

| Engine | Character | Fits |
| --- | --- | --- |
| vLLM | Largest ecosystem, broadest model support | General first choice |
| SGLang | Strong scheduling and structured output, RadixAttention | Complex prompts, multi-turn, agents |
| TensorRT-LLM | NVIDIA-native, maximum performance | Fixed model, maximum tuning |

As noted earlier, TGI entered maintenance mode in December 2025 ([official docs](https://huggingface.co/docs/text-generation-inference/index)) and is not recommended for new projects.

#### Practice questions

1. The business requires TTFT < 500 ms for a 70B model with an average 4K input. Can one GPU do it? (At 40% MFU on one GPU, about 2.9 s — nowhere near; you need TP=8 to get to about 362 ms, and still leave headroom for queueing)
2. You adopted speculative decoding and throughput went down. Why? (Concurrency was already high and compute already saturated, so the speculative work became a real cost)
3. A customer complains that "latency is high during the day" while monitoring shows GPU utilization at only 50% during the day. What is going on? (Most likely concurrency queueing: the KV cache is full so requests queue, rather than a shortage of compute. Check KV cache occupancy and waiting-queue length instead of adding GPUs)

### Chapter 8 — Cluster Scheduling and Kubernetes

#### 8.1 Why AI workloads cannot use an ordinary scheduler

Ordinary microservice scheduling: start when resources are free, and a few more or fewer replicas is fine. Distributed training is not like that: **either all 64 pods start, or none of them should.**

Start 60 and wait for the remaining 4, and those 60 hold GPUs doing nothing while nobody can run. If another job has taken half the resources at the same time, both sides wait on each other: **resource deadlock.** That is what gang scheduling solves — allocate everything, or allocate nothing.

It is also why Slurm, out of the HPC world, is still alive in AI: it was designed for group jobs from the start.

#### 8.2 Choosing a scheduler

| Option | Gang scheduling | Ecosystem | Fits |
| --- | --- | --- | --- |
| Stock kube-scheduler | Needs an extension | Broadest | Pure inference serving |
| Volcano | Native | Mature | K8s clusters dominated by training |
| Kueue | Queue and quota oriented | Official subproject | Multi-tenant quota management |
| Slurm | Native | HPC tradition | Pure training, research settings |

Worth noting that the Kubernetes community is bringing gang scheduling into the main line: the Workload and PodGroup APIs were introduced in v1.35 (alpha), and by v1.37 the core API and workload-aware preemption reached beta ([Kubernetes blog](https://kubernetes.io/blog/2026/09/08/kubernetes-v1-37-advancing-workload-aware-scheduling/)).

> ⚠️ These APIs are still evolving and have had incompatible changes between releases (v1.36 moved the API group from v1alpha1 to v1alpha2). Check the actual state in your Kubernetes version before making a production decision; do not go by the version numbers in this book.

#### 8.3 How a GPU gets scheduled

The traditional path is the device plugin: the GPU Operator deploys the NVIDIA device plugin, which registers GPUs as the extended resource `nvidia.com/gpu`, and pods request them through `resources.limits`.

```yaml
resources:
  limits:
    nvidia.com/gpu: 8
```

**The limitation of that model is obvious: it can only count. It cannot express "I want 8 GPUs in the same NVLink domain" or "I want the GPU affine to this NIC."** For a single eight-GPU box that is tolerable; the moment topology-sensitive allocation matters, it is not enough.

DRA (Dynamic Resource Allocation) exists to fix that: a declarative model like PVCs for describing complex device requirements, with attribute selection and inter-device constraints.

**The scheduler's second job is bin packing.** The same 100 idle GPUs arranged as "12 whole machines plus 4 stragglers" versus "100 GPUs scattered across 20 machines" are worlds apart when the next 8-GPU job arrives. Fragmentation is the most direct reason GPU cluster utilization stays low, and it is self-reinforcing: small jobs land randomly → stray GPUs appear → large jobs cannot get in → only more small jobs can be placed. The countermeasures are to pack onto partially used nodes first (rather than spreading onto the emptiest), to reserve whole machines for large jobs, and to migrate or preempt small jobs that camp on stray GPUs long-term. **Quantify before acting: plot "idle GPU count" and "whole machines you could assemble" as two curves, and the gap between them is the cost of fragmentation** — which is exactly where §12.1's utilization arithmetic begins.

#### 8.4 Three layers of multi-tenant isolation

| Layer | Mechanism | What it prevents |
| --- | --- | --- |
| Resources | Namespace + ResourceQuota | Overcommitment |
| Permissions | RBAC + NetworkPolicy | Unauthorized access |
| Hardware | MIG, dedicated nodes, dedicated networking | Performance interference |

**The third layer is the one most often forgotten.** Even with quotas and permissions correct, two tenants' jobs on one machine will interfere: one saturates PCIe bandwidth and consumes host memory bandwidth, and the other's performance jitters inexplicably. **On a GPU cloud serving external customers, training jobs should have whole machines to themselves.**

#### Practice questions

1. Why is it said that "a cluster without gang scheduling cannot run distributed training well"? Describe a deadlock. (12 GPUs free; two 8-GPU jobs submitted at once. A per-pod scheduler may give A six and B six; neither reaches eight, and neither releases what it holds — all 12 GPUs are occupied and actual throughput is zero)
2. Neither tenant is over quota, but both complain of unstable performance. What do you check? (Shared resources outside the quota: PCIe/NVLink contention on the same node, shared-storage IOPS, network bandwidth contention under the same leaf. Quotas isolate "quantity," not "bandwidth" — precisely the layer most often missed in §8.4's three)

### Chapter 9 — Storage and Data

#### 9.1 How training I/O limits GPU utilization

Do the arithmetic. Suppose 512 GPUs train a multimodal model, each processing 20 samples per second at 500 KB per sample:

512 × 20 × 500 KB = **5 GB/s of sustained read bandwidth.**

That number eliminates several options outright: ordinary NFS cannot do it, nor can a single SATA SSD. And this is the average — real reads are bursty.

**A very practical diagnostic: if GPU utilization shows a regular sawtooth (full, drop, full again), it is almost certainly the data pipeline failing to keep up.** A compute bottleneck gives a flat curve; an I/O bottleneck gives a wave.

#### 9.2 Tiered storage design

| Tier | Medium | What goes there |
| --- | --- | --- |
| Local cache | Node NVMe | Data needed for the current epoch |
| Parallel file system | Lustre, BeeGFS, Ceph | The full training set, checkpoints |
| Object storage | S3, MinIO | Raw data, model registry |

**The core idea: push hot data down to the compute node's local disk.** Local NVMe beats any network storage by an order of magnitude in both bandwidth and latency, with no sharing contention. Many teams spend heavily upgrading shared storage when adding a local cache layer would work better and cost less.

#### 9.3 The checkpoint write storm

This is the storage system's cruelest moment: **512 GPUs writing a checkpoint at the same time.**

A full checkpoint of a 70B model (including optimizer state) is about 1 TB. Requiring it to complete in 60 seconds needs **17 GB/s of aggregate write bandwidth**, instantaneously.

That is why distributed checkpointing (each rank writes only its own shard), asynchronous checkpointing (to memory first, flushed in the background), and staggered checkpointing exist. Back to Chapter 6's formula: **bringing C from 600 s down to 60 s takes a 10,000-GPU cluster's waste from 64.5% to 20.4%. That is the largest contribution a storage engineer can make.**

#### Practice questions

1. GPU utilization shows a regular sawtooth between 20% and 95%. Most likely cause? (Data loading cannot keep up: the GPU finishes a batch and waits for the next. Check DataLoader worker count and prefetch depth, the storage's measured bandwidth, and whether metadata is being rescanned every epoch)
2. You are designing storage for a 256-GPU training cluster needing 50 MB/s per GPU. What is the total bandwidth requirement and how do you tier it? (256 × 50 MB/s = 12.8 GB/s. Hot data on local NVMe, the training set on a parallel file system, cold data and checkpoints archived to object storage; that is the average, so leave 2–3× headroom for bursts)

### Chapter 10 — Monitoring and Observability

#### 10.1 Metrics you must collect

| Layer | Metrics | Source |
| --- | --- | --- |
| GPU | Utilization, memory, power, temperature, **throttle reasons** | DCGM |
| GPU faults | XIDs, ECC counts, row remapping | DCGM, `dmesg` |
| Network | Bandwidth, drops, **port bit errors** | Switches, `ethtool` |
| InfiniBand | Port state, symbol errors, link recovery | Subnet manager |
| Jobs | Step time, MFU, per-rank duration distribution | Training framework |
| Serving | TTFT, TPOT, queue length, KV occupancy | Inference engine |

**The three in bold are the most commonly missed and the best early warnings.** Throttle reasons can alert before performance degrades; port bit errors find the marginal optical module before the link fails outright.

#### 10.2 The single most important chart

**The histogram of step time across ranks.**

Synchronous training is set by the slowest node, so the mean is meaningless. Look at the distribution: if 511 ranks are at 2.0 s and one is at 2.6 s, **that machine is the problem** — while the mean reads 2.001 s and shows nothing.

**This is the first chart for large-cluster debugging, with no close second.** Build it when you build the cluster.

#### 10.3 The procedure for a sudden performance drop

1. **Compare against baseline.** Without a baseline there is no such conclusion as "a drop."
2. **Determine whether it is global or local.** Look at the step-time histogram.
3. **Local: isolate that machine.** Check XIDs, temperature, throttling, PCIe rate.
4. **Global: check shared resources.** Storage, network, whether another job arrived.
5. **Re-run the benchmarks.** Compare `nccl-tests` and `ib_write_bw` against the delivery numbers.

**Step 5 is the crux, and the baseline data from delivery is what saves you.** A cluster with no stored baseline starts every investigation by guessing.

#### Practice questions

1. Training is 15% slower, every GPU reads 95%+ utilization, no XID anomalies. What next? (High utilization does not mean useful work. Look at the per-rank step-time distribution and find the rank that is consistently slower than the rest — synchronous training is set by the slowest; then look at changes in the communication fraction, and whether anything is stuck throttling)
2. Why is "monitoring mean step time meaningless"? (Synchronous training waits on the slowest rank every step, so overall speed is set by the tail of the distribution. One rank ten times slower with the rest normal moves the mean barely at all, while training is already ten times slower. Look at P99 and the per-rank histogram)

### Chapter 11 — The Software Ecosystem and Development Skills

#### 11.1 Skills you need

| Skill | What for | Depth |
| --- | --- | --- |
| Python | Automation, health checks, data processing | Fluent |
| Bash | Operations scripts, debugging | Fluent |
| CUDA / Triton | Read kernels, modify when necessary | Read and modify |
| C++ | Read framework source | Read |
| Go | Write K8s operators | Role-dependent |

**A very practical suggestion: do not start with CUDA.** Most AI infrastructure engineers produce value at the system level, not by hand-writing kernels. Getting to where you can read someone else's kernel and interpret an Nsight profile has the best return.

#### 11.2 A skeleton for an automated health check

Every AI infrastructure team should have one. The minimum viable version should check:

```bash
#!/usr/bin/env bash
# Minimum GPU cluster health check
set -euo pipefail

echo "=== GPU count and model ==="
nvidia-smi --query-gpu=index,name,memory.total --format=csv

echo "=== Throttling and temperature ==="
nvidia-smi --query-gpu=index,clocks_throttle_reasons.active,temperature.gpu,power.draw --format=csv

echo "=== ECC and row remapping ==="
nvidia-smi --query-gpu=index,ecc.errors.uncorrected.volatile.total,retired_pages.pending --format=csv

echo "=== XID records ==="
dmesg -T | grep -i xid | tail -20 || echo "no XIDs"

echo "=== PCIe link rate ==="
for bdf in $(lspci -D | grep -i nvidia | awk '{print $1}'); do
  echo -n "$bdf: "
  lspci -vvv -s "$bdf" 2>/dev/null | grep -oP 'LnkSta:.*?Width x\d+' | head -1
done

echo "=== Topology ==="
nvidia-smi topo -m
```

**Save this script's output as a baseline and diff against it on every fault — the highest-return operational investment there is.**

#### Practice question

1. Write a script that compares driver version, firmware version, and topology across every node in the cluster and reports the outliers. (The point is not the script: collect `nvidia-smi`'s driver and VBIOS versions, NIC firmware from `ibstat`, and the topology matrix from `nvidia-smi topo -m`, with nodes as rows, and compare each against the majority. What matters is making it a daily, history-comparable check — see §11.2)

### Chapter 12 — Platform Engineering and Commercialization

#### 12.1 The cost structure of a GPU cloud

Running a platform means getting this arithmetic right. A simplified TCO model:

```latex
\text{cost per GPU hour} = \frac{\text{hardware amortization} + \text{power} + \text{facility} + \text{network} + \text{staff}}{\text{GPU count} \times 8760 \times \text{availability} \times \text{utilization}}
```

**The last two terms in the denominator are the platform engineer's battleground.** Hold hardware and operating cost fixed: taking utilization from 40% to 70% cuts unit cost by 43%. That beats any procurement negotiation.

**Three levers for utilization:**

1. **Tidal co-location.** Inference by day, training and batch work at night.
2. **Multi-model sharing.** Partition with MIG for small models instead of giving them whole GPUs.
3. **Elastic reclamation.** Scale idle inference instances down promptly.

#### 12.2 What a model gateway has to do

| Function | Why it is needed |
| --- | --- |
| Unified API | Hide backend engine differences |
| Routing | Split by model, tenant, priority |
| Fallback | Switch to a standby when the primary fails |
| Rate limiting | Limit by tokens, not request count |
| Metering | The basis for billing and cost allocation |
| Audit | Compliance and debugging |

**Note especially that rate limiting must be by tokens, not request count.** A 100K-context request and a 100-token request differ in cost by three orders of magnitude. A gateway that limits by request count will be flattened by long-context requests.

#### 12.3 How to write an SLA

| Metric | Typical commitment | Note |
| --- | --- | --- |
| Availability | 99.9% | No more than 43 minutes of monthly downtime |
| TTFT | P95 < 1 s | Must be banded by context length |
| TPOT | P95 < 50 ms | Tied to concurrency |
| Throughput | Floor in tok/s | Needs matching quotas |

**The most common SLA design error: promising a TTFT that does not depend on context length.** Chapter 1's numbers already show the promise cannot be kept: prefill compute is proportional to context length, so 1K and 32K differ by at least 32× — and since attention is O(n²), the real gap at long context is larger still. **Doing the arithmetic before writing the SLA is the greatest value an infrastructure expert brings to the business.**

#### Practice questions

1. Your GPU cluster averages 35% utilization and the boss wants costs down 30%, with no purchases and no layoffs. How? (Utilization is the only lever; by §12.1's arithmetic it is the large one. First quantify separately how much is "GPUs held but idle" and how much is "GPUs never requested" — those two numbers decide what you do: the former means fixing fragmentation and idling, the latter means filling with low-priority preemptible work and returning long-idle capacity)
2. Sales promised a customer "TTFT under 500 ms" without specifying context length. How do you get out of this? (TTFT is roughly proportional to input length, so a TTFT promise with no context limit is a promise with no upper bound. Rewrite the SLA in bands: a target per input-token range, explicitly unguaranteed beyond the range, and state the concurrency conditions — the same hardware gives completely different TTFT at 10 concurrent requests and at 100)

## Part III — Practice: You Know It When You Have Built It

Understanding every chapter of Part II does not mean you can deliver a cluster. This part gives projects you can follow directly, plus a troubleshooting handbook.

### Project One: Accepting a GPU Cluster from Scratch

This is the AI infrastructure engineer's rite of passage. Work up level by level, and **do not move to the next level until the current one passes** — skipping steps is the source of all later pain.

#### Level 1: single-GPU baseline

```bash
# Inventory and driver
nvidia-smi
nvidia-smi --query-gpu=index,name,serial,vbios_version,memory.total --format=csv

# Memory bandwidth (CUDA samples or nvbandwidth)
./bandwidthTest --memory=pinned --mode=shmoo
```

**Acceptance criteria**: memory bandwidth at 85% of nameplate or better (H100 at roughly 2.8 TB/s or above). No more than 5% spread across cards.

#### Level 2: topology and links

```bash
nvidia-smi topo -m          # GPU-to-NIC affinity
lspci -vvv | grep -E 'LnkCap|LnkSta'   # actual PCIe rate
numactl --hardware          # NUMA layout
ibstat                      # IB port state and rate
```

**Acceptance criteria**: `topo -m` output identical on every node; LnkSta equals LnkCap; all IB ports Active and at rate.

> ⚠️ **This level finds the most problems and is the most often skipped.** One machine in ten with a NIC in the wrong slot, or PCIe negotiated down to Gen4, is visible here at a glance; find it after training starts and it costs days.

#### Level 3: intra-node multi-GPU communication

```bash
# NVLink point to point
./p2pBandwidthLatencyTest

# Eight-GPU single-node AllReduce
./build/all_reduce_perf -b 8 -e 8G -f 2 -g 8
```

**Acceptance criteria**: for large messages (≥ 1 GB), bus bandwidth (busbw) should approach the NVLink theoretical figure. Eight H100s should reach 300 GB/s of busbw or better.

#### Level 4: inter-node communication

```bash
# Point-to-point RDMA. Server side:
ib_write_bw -d mlx5_0 -a -F
# Client side:
ib_write_bw -d mlx5_0 -a -F <server_ip>

# Cluster-wide AllReduce
mpirun -np 64 -H node1:8,node2:8,... \
  ./build/all_reduce_perf -b 8 -e 8G -f 2 -g 1
```

**Acceptance criteria**:

| Test | Criterion |
| --- | --- |
| `ib_write_bw`, one 400G port | ≥ 45 GB/s (50 theoretical) |
| 64-GPU inter-node busbw | ≥ 70% of the single-node figure |
| Node-to-node spread | within 10% |

**Save these numbers as a baseline file.** Every later "the cluster got slower" investigation starts by re-running these commands and comparing.

#### Level 5: real workload and burn-in

Run a full training of a small model for 24 hours continuously. Monitor:

- Per-rank step-time distribution (any slow nodes)
- GPU temperature and throttle reasons (is cooling holding up)
- XID counts (any cards going bad)
- Whether MFU is stable

**24 hours is the floor.** Cooling and power problems will not appear in a short test.

### Project Two: Deploying a Production Inference Service

#### Step 1: do the arithmetic before deploying

This is the watershed between expert and newcomer. Answer four questions before deployment:

1. How large are the model weights? (parameter count × bytes per parameter)
2. How large is the KV cache per request? (2 × L × n\_kv × d\_h × bytes × average context)
3. What is the target concurrency?
4. Therefore how much memory do you need, and what TP?

Put them into Chapter 7's formula to get TP and replica count. **Computing first is ten times faster than deploying and then tuning.**

#### Step 2: start the service

```bash
vllm serve meta-llama/Llama-3.1-70B-Instruct \
  --tensor-parallel-size 4 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.90 \
  --enable-prefix-caching
```

What the parameters mean:

- `--gpu-memory-utilization`: how much memory to leave for the system. Too high and you OOM; too low and you waste KV space. Start at 0.90.
- `--max-model-len`: **set it from the actual distribution, not the model maximum.** Setting 128K makes the scheduler reserve for the worst case and concurrency collapses.
- `--enable-prefix-caching`: a large win when there is a shared system prompt.

#### Step 3: benchmark

```bash
vllm bench serve \
  --model meta-llama/Llama-3.1-70B-Instruct \
  --dataset-name random \
  --random-input-len 2048 --random-output-len 256 \
  --max-concurrency 64 --num-prompts 500
```

**Benchmarking means sweeping a curve, not measuring a point.** Sweep `--max-concurrency` from 1 to 256, recording TTFT, TPOT, and throughput at each. You will get the characteristic shape: throughput rises linearly, flattens at some point, and latency climbs steeply from that same point.

**That knee is your capacity.** Set the SLA inside it and leave 20%–30% of headroom.

#### Step 4: the order to tune in

Sorted by return:

1. **Turn on prefix caching.** With a shared prefix, the gain is immediate.
2. **Set `--max-model-len` to the actual P99.** It directly sets the concurrency ceiling.
3. **Move to FP8 weights.** Bandwidth demand halves, quality essentially intact.
4. **Enable chunked prefill** (for mixed workloads). Keeps long prefills from stalling decode.
5. **Consider KV cache quantization.** Large gains for long-context workloads.
6. **Only then consider speculative decoding.** And verify it actually helps at your real concurrency.

### Troubleshooting Handbook: Five Common Scenes

#### Fault 1: training is 15% slower than a few days ago

| Step | Action | If it hits |
| --- | --- | --- |
| 1 | Look at the per-rank step-time distribution | Outlier → step 2; uniform rise → step 4 |
| 2 | Check that machine's throttle reasons and temperature | Cooling/power problem, check the facility |
| 3 | Check that machine's XIDs and PCIe rate | Hardware problem, isolate the node |
| 4 | Re-run `nccl-tests` against the baseline | Network degradation, check link bit errors |
| 5 | Check storage and the data pipeline | I/O bottleneck |
| 6 | Check whether another job is crowding shared resources | Scheduling problem |

#### Fault 2: NCCL initialization hangs or times out

```bash
export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=INIT,NET,GRAPH
```

Two things to look for in the log: **which network backend is in use** (`NET/IB` or `NET/Socket`), and **where channel establishment stops**.

Common causes:

- An IB port on some node is not Active
- A firewall is blocking the bootstrap connection
- `NCCL_SOCKET_IFNAME` is unset and NCCL picked the wrong NIC (the management network, typically)
- The container lacks `--ipc=host` or `--shm-size`

#### Fault 3: sawtooth GPU utilization

**Almost certainly the data pipeline.** Check in order:

1. Is the DataLoader worker count too low
2. Is the data on network storage
3. Is preprocessing saturating the CPU
4. Is `/dev/shm` large enough

#### Fault 4: intermittent latency spikes in an inference service

Check these three metrics rather than adding GPUs:

1. **KV cache occupancy.** When it is full, requests queue, which looks like latency spikes.
2. **Waiting-queue length.** Persistently non-zero means insufficient capacity.
3. **The distribution of request context lengths.** An occasional very long request blocking everyone is the classic source of spikes — the fix is chunked prefill.

#### Fault 5: multi-node training OOMs at startup while single-node is fine

Common causes:

- NCCL's communication buffers take memory, and they are larger multi-node than single-node
- Activation recomputation is not enabled
- Memory fragmentation was not accounted for (try `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`)
- The parallelism configuration does not match the actual GPU count

### Capacity Planning Cheat Sheet

Print this and put it on your desk.

| What to compute | Formula |
| --- | --- |
| Training memory (BF16+Adam) | parameters × 16 bytes |
| KV cache per token | 2 × layers × KV heads × head\_dim × bytes |
| Decode latency floor | weight bytes ÷ memory bandwidth |
| Prefill FLOPs | 2 × parameters × context length |
| MFU | 6 × parameters × tok/s/GPU ÷ dense peak |
| Ring AllReduce traffic | 2(N-1)/N × data size |
| Pipeline bubble ratio | (P-1)/(m+P-1) |
| Optimal checkpoint interval | √(2 × checkpoint time × MTBF) |
| Inference concurrency | (total memory × usable fraction − weights) ÷ KV per request |

**These nine formulas solve most of the quantitative questions in day-to-day AI infrastructure work.** Memorize them, compute on the spot in meetings, and you are already more professional than most.

## Part IV — Growth: From Newcomer to Expert

### Four levels and what separates them

Judging your level is not about how many terms you know; it is about what you can finish on your own.

| Level | Defining capability | Typical output |
| --- | --- | --- |
| L1 Beginner | Can follow documentation to set up an environment and run single-node training and inference | Environment deployment docs |
| L2 Competent | Can deploy a multi-node cluster alone, read monitoring, handle common faults | Cluster acceptance report |
| L3 Senior | Can localize cross-layer performance problems, do capacity planning and tuning | Performance reports, capacity models |
| L4 Expert | Can design a whole architecture and justify the trade-offs among cost, performance, and reliability | Platform architecture proposals, technical decisions |

**L2 to L3 is the hardest step.** The dividing line is explicit: **faced with a performance problem you have not seen before, do you search for how someone else solved it, or can you derive which layer the bottleneck is in?** The former stays at L2 forever.

### A six-month starting roadmap

![Deliver something every two months, rather than finishing a stack of documentation](/assets/2026-12-29/roadmap-en.svg)

*Month 3's multi-node communication is the watershed: clear it and you are really in the field; miss it and you stay a single-node engineer forever.*

The point of this figure is not the schedule but the three acceptance points. **Measure progress by "what you can deliver," not "what you have read."** Ten people who finished the documentation and never ran multi-node training themselves are worth less than one who has debugged an NCCL failure alone.

### Eight topics worth going deep on

After the starting roadmap, taking one or two very deep is worth more than knowing a little of each.

| Topic | Entry question | Sign you have gone deep |
| --- | --- | --- |
| GPU architecture | How do you get Tensor Cores going | You can read an Nsight Compute roofline |
| Collective communication | How does NCCL pick topology and algorithm | You can predict communication time from topology and verify it |
| Distributed training | How do the five parallelisms combine | You can design a parallelism plan for a given model and cluster and justify it |
| LLM inference | How is the KV cache managed | You can read and modify vLLM's scheduler |
| GPU scheduling | How is gang scheduling implemented | You can write a custom scheduler plugin |
| Inference optimization | How do you choose quantization and speculation | You can A/B on real traffic and explain the difference |
| AI data centers | How are liquid cooling and power designed | You can take part in rack-scale delivery acceptance |
| AI cloud platforms | How do multi-tenancy and billing work | You can build a complete TCO model |

### Self-test: which level are you

Answer without looking anything up. What you can answer is what you have.

**L2 (can work independently)**

1. A 32-layer model with GQA, 8 heads, head\_dim 128, FP16, 32K context: how large is one request's KV cache?
2. What do `SYS` and `PIX` mean in `nvidia-smi topo -m`? Which is better?
3. How much PCIe bandwidth does a 400G NIC need? Is Gen4 x16 enough?
4. What problem does gang scheduling solve?

**L3 (can localize problems)**

5. A 70B model on 512 H100s delivers 280 tok/s/GPU. What is the MFU? Is it normal? What do you check next?
6. Why can TP not cross machines while DP can? Explain in terms of traffic.
7. An inference service cannot raise concurrency and GPU utilization is only 50%. List the three most likely causes.
8. On an 8,192-GPU cluster, one checkpoint takes 5 minutes. What is the optimal interval? How much is wasted? How do you improve it?

**L4 (can make decisions)**

9. Fixed budget, must support 1,000 concurrent requests on a 70B inference service. Design it and give the numerical justification for each step.
10. A customer requires TTFT P95 < 500 ms, with input lengths ranging from 500 to 100K. How do you negotiate that SLA?
11. Cluster utilization is 35% and you must cut cost 30%, with no purchases and no layoffs. Give a plan.
12. A domestic accelerator has lower per-chip compute than NVIDIA but a larger interconnect domain. What workloads suit it? Which do not?

**Scoring**: 1–4 is L2, 5–8 is L3, and giving complete, numerically justified plans for 9–12 is L4.

### Closing: one definition of an expert

This book has a great many formulas and numbers in it, but the only thing I want to leave you with is one habit:

**Faced with any performance number, first ask what it ought to be, then ask why it is not.**

That habit separates people into two kinds. One sees 60% GPU utilization and thinks "that seems a bit low, let me look for tuning flags"; the other thinks "what should this model reach on this cluster in theory, and in which layer is the missing part?"

Every investigation by the second kind compounds into reusable judgment. The first kind will still be searching for the same problem ten years from now.

The stack will change. HBM3 becomes HBM4, vLLM may be displaced by a new engine, and CUDA's grip is not necessarily permanent. But "compute the theoretical ceiling, then explain the measured gap" holds on every generation of hardware.

That is the whole difference between an expert and a skilled operator.

---

## Appendix A: Sources

Product specifications and industry data are current as of December 2026; check the latest sources before relying on them.

**Hardware specifications**

- Official spec pages: [NVIDIA H100](https://www.nvidia.com/en-us/data-center/h100/), [H200](https://www.nvidia.com/en-us/data-center/h200/), [GB200 NVL72](https://www.nvidia.com/en-us/data-center/gb200-nvl72/), [GB300 NVL72](https://www.nvidia.com/en-us/data-center/gb300-nvl72/), [Vera Rubin NVL72](https://www.nvidia.com/en-us/data-center/vera-rubin-nvl72/)

**Papers**

- [Llama 3 technical report](https://arxiv.org/abs/2407.21783) — failure-rate data at 10,000-GPU scale
- [DeepSeek-V3](https://arxiv.org/abs/2412.19437) — MoE training cost and engineering optimizations
- [vLLM / PagedAttention](https://arxiv.org/abs/2309.06180) — KV cache waste and throughput data

**Industry and software**

- [NVIDIA FY2027 Q3 results](https://nvidianews.nvidia.com/news/nvidia-announces-financial-results-for-third-quarter-fiscal-2027), [The Next Platform's reporting](https://www.nextplatform.com/compute/2026-11-18/nvidia-breaks-revenue-and-profit-records-and-will-keep-doing-it/5310669)
- [Capex summary](https://www.tomshardware.com/tech-industry/big-tech/big-techs-ai-spending-plans-reach-725-billion), [Huawei Ascend roadmap reporting](https://www.tomshardware.com/tech-industry/artificial-intelligence/huawei-ascend-npu-roadmap-examined-company-targets-4-zettaflops-fp4-performance-by-2028-amid-manufacturing-constraints)
- [Kubernetes workload-aware scheduling](https://kubernetes.io/blog/2026/09/08/kubernetes-v1-37-advancing-workload-aware-scheduling/), [TGI maintenance-mode notice](https://huggingface.co/docs/text-generation-inference/index)

> ℹ️ Every worked example in this book was checked by script, and readers can reproduce them from the formulas. The gap between an estimate and a measurement is exactly where debugging starts — which is the method this book keeps returning to.

## Appendix B: The Engineering Ecosystem and a Tool Map

The twelve chapters covered principles: why a number is what it is, and which layer the bottleneck sits in. But actually running a cluster means facing a pile of specific component names. This appendix queues them up by **what problem they solve** — **problem first, tool second**. Reverse the order and learning becomes memorizing names.

| Layer | Representative components | Problem solved | What matters in selection |
| --- | --- | --- | --- |
| Bare-metal provisioning | Ansible, Terraform, Redfish/IPMI, PXE | Take hundreds of machines from power-on to loginable | Idempotent and re-entrant; firmware and driver versions must be locked into one table |
| Containers and drivers | NVIDIA GPU Operator, nvidia-container-toolkit, containerd | Let containers see the GPU | Host driver ≥ in-container CUDA runtime (the hard constraint in §5.3) |
| Resource scheduling | Kubernetes + Volcano/Kueue, Slurm | Group allocation, queueing, preemption | Gang scheduling is mandatory, or partial allocation deadlocks (Chapter 8) |
| Networking | InfiniBand / RoCEv2, Multus + SR-IOV, UCX, NCCL, NVSHMEM | Let processes inside containers use RDMA | The management network and the RDMA network are two networks; do not expect the default CNI to wire the second one up |
| Storage | Lustre/GPFS/Weka, NVMe-oF, GPUDirect Storage, CSI | Keep the data flowing, survive the checkpoint write storm | Tier it as in Chapter 9; one storage system will not cover everything |
| Training frameworks | Megatron-LM, DeepSpeed, PyTorch FSDP, TorchTitan | Turn a parallelism strategy into code | Parallelism dimensions must map onto the bandwidth hierarchy (§6.2) |
| Inference serving | vLLM, SGLang, TensorRT-LLM, Triton, KServe | Turn weights into a stable API | See §7.8 on engine selection |
| Gateway and metering | LiteLLM, Envoy/APISIX plus in-house code, model registry | Multi-tenancy, token-based limits and billing | See §12.2 |
| Observability | Prometheus + DCGM-Exporter, Grafana, Alertmanager, Loki/Fluent Bit/ELK, OpenTelemetry | Answer "what is slow right now, and what is broken" | See Chapter 10 |
| Workflows | Kubeflow, Ray/KubeRay, Argo Workflows, MLflow | Chain data → training → evaluation → release | Get to reproducible first, then talk about automation |

Every row could be a book. Below are the four areas that trip people up most and come up repeatedly in interviews and in practice, followed by a glossary and four easily missed cells.

### B.1 GPU clusters on Kubernetes: four things you must get right

**First, let pods see the GPU.** The device plugin's expressiveness gap and DRA were covered in §8.3; here is the deployment reality: production clusters almost all use the NVIDIA GPU Operator to install drivers, container toolkit, device plugin, DCGM-Exporter, and MIG manager in one pass. The price is that **it takes over driver installation** — if you already installed drivers on the host with Ansible, the two will fight, and you must pick one and keep it uniform cluster-wide.

> ⚠️ DRA's API stability and distribution support keep changing. Before adopting it, check the official documentation for your cluster's version; do not make an architectural decision from this book or any other secondhand description.

**Second, let processes in pods use RDMA.** This is the most common reason for "NCCL is fast on bare metal and ten times slower on K8s." The default CNI gives you an overlay network through the kernel stack, and RDMA is never used at all. The correct approach is Multus to attach a second interface to the pod and the SR-IOV device plugin to pass a VF through. Two accompanying requirements get missed: the pod needs the `IPC_LOCK` capability, and a large enough memlock limit, or memory registration fails. How to verify: run `ib_write_bw` inside the pod and compare against bare metal; more than 10% off means it is not working.

**Third, let the scheduler understand topology.** An eight-GPU job must land inside one machine's NVLink domain; multi-node jobs should prefer to land under the same leaf switch. That takes Volcano's topology-aware plugin, node labels, and kubelet's Topology Manager working together. Getting it scattered does not cost you a little speed — it drops the whole job down to the network-bandwidth layer (Chapter 3).

**Fourth, do not let storage kill itself.** Training data goes on a ReadOnlyMany PVC; checkpoint writes get their own volume. Mixing them means every checkpoint's write storm starves the data reads, showing up as "training stalls every half hour." Use the MPI Operator or PyTorchJob (launcher plus worker) for job orchestration, and it must work with gang scheduling. Autoscaling applies to inference only, and the metric must be queue depth or GPU utilization — **an HPA based on CPU usage does nothing on a GPU service**; training does not scale, it only restarts on failure.

### B.2 Network topology design: why a 10,000-GPU cluster is necessarily three tiers

The biggest difference between an AI cluster's network and a conventional data center's is the **oversubscription ratio**. Conventional workloads live happily at 1:3 or 1:4 because east-west traffic is sparse; a training cluster must be **1:1, non-oversubscribed**, because AllReduce has every node transmitting at full rate simultaneously.

That requirement alone sets the ceiling on cluster size. Building a non-oversubscribed Clos from N-port switches: two tiers connect at most N²/2 endpoints, three tiers at most N³/4. With 64-port switches:

| Tiers | Maximum endpoints | What it means |
| --- | --- | --- |
| Two (leaf-spine) | 64²/2 = 2,048 | The ceiling for thousand-GPU clusters |
| Three (+ core) | 64³/4 = 65,536 | Ten thousand GPUs has to go here |

With one NIC per GPU, a two-tier structure stops at 2,048 GPUs. That is the whole answer to "why is a 10,000-GPU cluster three tiers," and it also explains why cross-tier communication costs two extra hops — at scale you pay that price.

On that skeleton, four optimizations are worth remembering:

- **Rail-optimized layout**: every server's i-th NIC connects to the i-th leaf. GPUs at the same rank position do AllReduce in one hop; this is standard for large-scale training.
- **SHARP** (in-switch aggregation): move the reduction into the switch so traffic no longer makes two trips, cutting AllReduce network traffic by up to half.
- **Adaptive routing**: static hash routing collides several large flows onto the same uplink (flow collision), showing up as bandwidth at half the theoretical value. Adaptive routing picks paths by queue depth and fixes it.
- **Multi-rail and NVSHMEM/UCX**: the former lets one process use several NICs at once; the latter is the communication substrate beneath NCCL, which you deal with directly when you need fine-grained one-sided communication (the typical case: MoE's AllToAll).

Dragonfly topologies are common in supercomputing, with less cabling and fewer long-distance links, but they depend heavily on adaptive routing, and their worst-case inter-group bandwidth is less predictable than a non-oversubscribed Clos.

### B.3 What observability looks like in practice

Chapter 10 covered which metrics to watch; here is what to watch them with. Three pipelines, each with its own job:

| Pipeline | Components | What it collects | What happens without it |
| --- | --- | --- | --- |
| Metrics | DCGM-Exporter → Prometheus → Grafana / Alertmanager | SM activity, memory, power, temperature, throttle reasons, NVLink/PCIe traffic, XIDs | You run `nvidia-smi` by hand and learn about faults from users |
| Logs | Fluent Bit → Loki or ELK | Container logs, dmesg, raw XID entries, NCCL DEBUG output | When a GPU drops you log into machines one by one, and the evidence has already been wiped by the restart |
| Traces | OpenTelemetry (inference services) | Per-request TTFT / TPOT / queueing breakdown | Only averages; when P99 degrades you cannot tell queueing from computation |

Map alerts onto §2.4's XID classes in three tiers: **isolate immediately and move traffic off** (memory and bus hardware faults), **maintain after the current job finishes** (recoverable errors recurring, sustained throttling), and **log and observe** (application-level errors). Three tiers that all ring are three tiers that none ring.

§6.8 said `nvidia-smi`'s utilization cannot measure efficiency. On a dashboard it should be replaced by three things: DCGM's Tensor Core activity, computed MFU (§6.8), and Chapter 10's per-rank step-time histogram. **A dashboard with nothing but GPU utilization on it is not monitoring.**

### B.4 Training frameworks and post-training infrastructure

A framework-layer question people get stuck on: how are FSDP and ZeRO-3 related? The answer is that they are **two implementations of the same idea** — shard parameters, gradients, and optimizer state, and AllGather a layer back when you need it (see §6.4). FSDP is native to PyTorch, ZeRO-3 lives in DeepSpeed; pick on ecosystem and team familiarity, not on a difference in principle. Megatron-LM takes a different path: split the model by hand into TP + PP. The two paths are frequently combined (Megatron-DeepSpeed, TorchTitan), because the splitting dimensions are orthogonal to begin with.

Post-training deserves more attention. Many people assume "post-training is easier than pretraining, there is less data," which is wrong on the infrastructure side:

| Stage | Models resident at once | Resource shape | Infrastructure difficulty |
| --- | --- | --- | --- |
| Pretraining | 1 | Long jobs, large scale, homogeneous | Fault tolerance and MFU |
| SFT | 1 | Short jobs, medium scale, many concurrent tasks | Data pipeline and queue fairness |
| DPO | 2 (policy + reference) | Roughly double the memory | The reference model can be frozen and quantized — that is where the memory savings are |
| GRPO | 3 (no value model) | Training plus sampling mixed | Rollout throughput is the bottleneck |
| RLHF (PPO) | 4 (policy, reference, reward, value) | Training plus inference mixed | Hardest: training and inference on the same GPUs |

Hidden in that table is a fact with enormous architectural consequences: **reinforcement-learning post-training turns the inference engine into a component of the training system.** Every round samples a batch of responses from the current policy (rollout), which is a classic inference workload; after the policy updates, the new weights must be synchronized back into the inference engine. One weight synchronization for a 70B model is a broadcast on the order of 140 GB, and doing it every step makes it the dominant cost by itself. So cluster design for RL post-training comes down to three questions: are training and sampling GPUs separated or time-shared? How often do weights synchronize? What do you do about long-tail sampling requests holding up the batch? None of the three has a general answer, which makes this one of the most worthwhile new problems to work on.

### B.5 The rest of the glossary

The following do not each merit a section, but you cannot afford to not recognize any of them. The way to read it: remember "when will I run into this," and dig in when you do.

| Term | One line | When you will meet it |
| --- | --- | --- |
| GPUDirect Storage | Lets NVMe DMA straight into GPU memory, bypassing the host memory hop | When data loading saturates the CPU, or checkpoint restore is absurdly slow |
| NVMe-oF | Use remote NVMe as a local disk, over RDMA | Building a shared hot-tier cache pool without stacking local disks in every machine |
| Parquet / Arrow / JSONL | Columnar storage, in-memory columnar format, line-oriented text | When the dataset goes from hundreds of GB to hundreds of TB and one JSONL scan takes hours |
| Spark / Ray Data | Large-scale data cleaning and preprocessing | When cleaning becomes the longest phase before training and a single-machine script cannot finish |
| Milvus / Qdrant / Weaviate | Vector databases | Building RAG; note their bottleneck is usually memory and index construction, not the GPU |
| Infrastructure differences for VLM / diffusion | The former has wildly variable input length (one image is worth a thousand tokens), the latter is a fixed multi-step compute-bound load | Batching strategy and memory planning have to be redone; the text-only playbook does not carry over |
| Pruning / distillation | Trade structure or a smaller model for inference cost | When quantization is exhausted and you need another 10% off; the price is re-evaluating quality |
| Benchmarks / perplexity | The former measures capability, the latter language-modeling quality | After any quantization, pruning, or engine change — otherwise you do not know what you lost |
| Redfish / IPMI / SEL | Out-of-band management interfaces and the hardware event log | When a machine will not come up; bulk firmware queries, bulk reboots, chasing power and thermal alerts |
| CXL / MRDIMM / DDR5 | The capacity and bandwidth evolution of host memory | Data preprocessing, KV offload to host memory, hugepage planning |
| SR-IOV / KVM / QEMU | Virtualization and device passthrough | Multi-tenant isolation, or handing RDMA NICs to several customers |
| Triton (the language) / CUTLASS / FlashInfer | Three routes to writing operators: high-level DSL, template library, inference operator library | When the framework's built-in operators fall short of theory, or you need a new attention variant |
| iperf3 / ib\_write\_bw / nccl-tests | The three network rulers: TCP, raw RDMA bandwidth, collectives | Every cluster acceptance; when you suspect the network, work down in this order |

> ℹ️ Note that "Triton" is two different things: OpenAI Triton is a language for writing GPU kernels, and NVIDIA Triton Inference Server is a serving framework. When an interviewer asks "how do you use Triton," ask which one first.

### B.6 Four cells people miss

The table above follows the NVIDIA-plus-Kubernetes main line. Four common departures deserve a mention of their own:

**Slurm is not a legacy holdover.** For "a few very large jobs, run to completion and leave" cases like large-model pretraining, Slurm's job model (`sbatch` submits a script, `srun` brings up every rank, group allocation is inherent) is more direct than K8s and needs no extra gang-scheduling layer. K8s wins on multi-tenancy, online inference, and ecosystem. The real choice at many large clusters is **to run both**: Slurm on the training partition, K8s for inference and platform services.

**Profiling is the fourth pipeline.** B.3's metrics, logs, and traces answer "where is it slow"; answering "why is it slow" takes Nsight Systems (the timeline: how much is computation, communication, and waiting; are the kernels too small) and Nsight Compute (one kernel: memory-bound or compute-bound, what occupancy). Steps 2 and 3 of §6.9's debugging order both land on these two tools; they are not continuously collected, they are captured on demand.

**The non-NVIDIA equivalents.** Part I said the domestic path demands more of infrastructure people; here is specifically where. The whole ecosystem swaps out. On the AMD side it is ROCm (for CUDA) plus RCCL (for NCCL); on the Ascend side CANN plus HCCL, with each framework carrying its own adaptation. **Every conclusion at the principles layer — bandwidth floors, balance points, parallelism-dimension mapping, bubble ratios — applies unchanged**, and all you have to relearn is tool names and each stack's maturity boundaries. Which is the payoff for reading this book as causality rather than as vocabulary.

**Reproducibility comes from code and images, not documents.** B.1 ended with "get to reproducible first"; in practice that is three things: training code and configuration in Git, the runtime pinned as a tagged image (freezing §5.3's version matrix along with it), and CI that gates every change on "the image comes up + single-node runs + nccl-tests meets spec." Without those three, "it was fine last week" can never be reproduced.

This appendix is a map, not an outline. Print it, put it on your desk, and mark it every time you run into one of these terms; a year later, the ones you have marked are the real boundary of what you can do.

---

**The three advanced volumes:**
[*You Don't Understand It Until You Can Compute It: Kernels, Performance Modeling, and Reliability at 10,000 GPUs*](/2026/12/29/kernel-perf-reliability-en.html) ·
[*The Post-Training Era: RL Infrastructure, KV Economics, and Low-Precision Numerics*](/2026/12/29/rl-kv-precision-en.html) ·
[*The Limits of Compute: Storage, Heterogeneous Hardware, and Power Economics*](/2026/12/29/storage-heterogeneous-power-en.html)
