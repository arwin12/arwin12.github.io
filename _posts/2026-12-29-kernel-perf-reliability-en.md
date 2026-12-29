---
layout: post
title: "You Don't Understand It Until You Can Compute It: Kernels, Performance Modeling, and Reliability at 10,000 GPUs"
---

> **Volume I** of the *Path to AI Infra Expertise* series (Tier 1: kernels, performance modeling, reliability).
> 中文版：[《算得出，才叫懂：Kernel、性能建模与万卡可靠性》](/2026/12/29/kernel-perf-reliability.html)
>
> This volume is not about knowing more. It is about something harder: **predicting performance from first principles, and tracing a real failure back to its root cause.**
>
> Every tool ships with zero dependencies (Python 3 standard library only) and runs as-is:
> [`roofline.py`](https://github.com/arwin12/arwin12.github.io/blob/main/tools/roofline.py) ·
> [`memcalc.py`](https://github.com/arwin12/arwin12.github.io/blob/main/tools/memcalc.py) ·
> [`straggler.py`](https://github.com/arwin12/arwin12.github.io/blob/main/tools/straggler.py) ·
> [`gpuhealth.sh`](https://github.com/arwin12/arwin12.github.io/blob/main/tools/gpuhealth.sh) ·
> [`nccl_fingerprint.sh`](https://github.com/arwin12/arwin12.github.io/blob/main/tools/nccl_fingerprint.sh)

> **A note on the tool output in this article.** The scripts currently print their column headers and verdicts in Chinese. Every block below is reproduced with **the numbers exactly as printed** and the labels translated, so the article reads cleanly while still matching what you see on your own terminal.

---

## Prologue: Where the Line Is

Plenty of people can tune `--tensor-parallel-size` and read a DCGM dashboard. The ceiling on that skill is obvious: **when the knobs run out and the problem is still there, you are done.**

That is exactly where the expert starts. The move is always the same three steps:

1. **Compute how fast this should run** (performance modeling)
2. **Measure how fast it actually runs** (profiling)
3. **Explain which layer the gap comes from** (root cause)

Fewer than one in a hundred can walk all three. And those steps map onto three bodies of knowledge: **kernels and compilers** (what the hardware can actually do), **performance modeling** (where the theoretical number comes from), and **large-scale reliability** (what breaks at 10,000 GPUs, and how).

That is this book.

One test, stated up front, that runs through everything:

> **For any performance number you see, ask first: how far is this from the physical limit?**
> If you cannot answer, you do not yet understand the system.

---

# Part I — Kernels and Compilers: What the Hardware Can Actually Do

## 1.1 How the GPU Got This Way

To read a kernel you first need to know what it is accommodating. GPU architecture evolved along a very clear line, and **every step solved the bottleneck the previous step exposed.**

**Stage 1: SIMT (2006, Tesla)**

CPUs hide the latency of a single instruction stream with enormous out-of-order engines, branch predictors, and deep cache hierarchies. GPUs went the other way: throw all of that out, pack in thousands of simple arithmetic units, and hide latency with **thread count**. When one warp (32 threads) stalls on memory, the scheduler instantly switches to another. That is SIMT.

The price is two constraints that are still with us:

- **Warp divergence.** All 32 threads in a warp must follow the same instruction path. An `if/else` executes both branches, masking half the threads each time. Branches in GPU code are expensive.
- **Memory coalescing.** If a warp's 32 accesses land in one contiguous 128-byte region, the hardware merges them into a single transaction. Scattered, they become 32 transactions. **Same FLOPs, different data layout, an order of magnitude in performance.**

**Stage 2: Tensor Cores (2017, Volta)**

Deep learning pushed compute demand up by orders of magnitude, and general-purpose FP32 units could not keep pace. Volta's answer was a dedicated matrix unit: one instruction completes a small matrix multiply-accumulate. The V100 does 15.7 TFLOPS in FP32 and 125 TFLOPS on FP16 Tensor Cores — **8×**.

This step planted the central tension of all AI infrastructure. Run it:

```bash
python3 roofline.py balance
```

```
GPU                  dtype        TFLOPS      TB/s     balance      VRAM GB
----------------------------------------------------------------------
V100 SXM2 32GB       fp16            125     0.900        139       32
A100 SXM 80GB        bf16            312     2.039        153       80
H100 SXM 80GB        bf16            989     3.350        295       80
H200 SXM 141GB       bf16            989     4.800        206      141
B200 SXM 192GB       bf16           2250     8.000        281      192
AMD MI300X 192GB     bf16           1307     5.300        247      192
```

**Machine balance point** = peak compute ÷ memory bandwidth, in FLOP/Byte. It says: **for every byte you move from memory, you must perform at least this many floating-point operations to have any hope of saturating the math units.**

From the V100's 139 to the H100's 295, this curve says one thing: **compute has grown far faster than bandwidth.** The hardware keeps getting thirstier. The H200 pulls the balance point back to 206 — not by cutting compute, but by raising HBM bandwidth from 3.35 to 4.8 TB/s. That is NVIDIA conceding, in silicon, that bandwidth is the bottleneck.

> **A trap that has to be stated plainly.** Vendor compute figures carrying an asterisk are **2:4 sparse** numbers; halve them for the dense value. The H100's BF16 is widely quoted as 1979 TFLOPS; the dense figure is 989. The chart in the overview volume once said 148 for the H100 — that is dividing by two a second time. The correct value is 295, and it has been fixed.
>
> This episode *is* the thesis of this book: **compute every number yourself.** The most widely circulated figures are exactly the ones most likely to be wrong.

**Stage 3: Asynchrony (2022, Hopper)**

By the H100 the tension had become: Tensor Cores are so fast you **cannot feed them**. A warp issues a global→shared copy, then waits; during the wait the Tensor Cores idle. Even rotating through multiple warps, register pressure caps how many copies can be in flight.

Hopper's answer was to decouple "moving" from "computing" into two asynchronous engines:

- **TMA (Tensor Memory Accelerator).** A dedicated async copy engine. Software posts a descriptor; the hardware moves a multidimensional tile from global to shared memory and signals on completion. **No registers, no threads consumed.**
- **`wgmma` (warpgroup MMA).** Asynchronous matrix multiply, issued per 128-thread warpgroup. It returns immediately; results land in the accumulator later.
- **Warp specialization.** Warps within a block divide labor — some act as producers (issuing TMA copies), some as consumers (issuing `wgmma`), joined by a circular buffer in shared memory and barriers.

Together these form a **software pipeline**: while the Tensor Cores compute tile *k*, TMA is already fetching tile *k+1*, and tile *k−1*'s results are being written back.

**Understand this and you understand why FlashAttention-3 is 1.5–2× faster than v2 — not one line of the algorithm changed; all of it is pipelining.**

## 1.2 Your First Kernel: Start with RMSNorm

Go straight to FlashAttention's CUTLASS implementation and 99% of people bounce off the layout algebra. The right entry point is Triton, and the right first kernel is RMSNorm — simple enough to hold in your head, yet containing every element of kernel optimization.

First, what the naive PyTorch version actually does:

```python
def rmsnorm_naive(x, w, eps=1e-6):
    # x: [M, N]
    v = x.pow(2)                   # ① read x, write temporary v
    m = v.mean(-1, keepdim=True)   # ② read v, write m
    r = torch.rsqrt(m + eps)       # ③ read m, write r
    return x * r * w               # ④ read x, read r, read w, write output
```

**Four kernel launches, x read from memory twice, plus a temporary tensor the same size as x.** That is the real cost of unfused operators.

Work out how wasteful with `roofline.py`. Take M=8192, N=8192, BF16:

- Ideal (fused): read x once + write output once = 2 × 8192 × 8192 × 2 B = **268 MB**
- Naive: ① read x + write v, ② read v, ④ read x + write y = **671 MB**

**2.5×.** For a purely memory-bound operator, 2.5× the traffic is 2.5× the time. There is no algorithmic reason for it — it is pure implementation waste.

The fused version:

```python
import triton
import triton.language as tl

@triton.jit
def rmsnorm_kernel(
    X, W, Y,              # pointers
    stride_xm,            # row stride of x
    N: tl.constexpr,      # number of columns, compile-time constant
    EPS: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # One program per row. The simplest and most common partitioning.
    row = tl.program_id(0)
    X += row * stride_xm
    Y += row * stride_xm

    # ---- Pass 1: accumulate the sum of squares ----
    # Note acc is fp32. The input is bf16, but accumulation must happen
    # in higher precision, or error grows linearly with N.
    # This is the iron law of low-precision compute.
    acc = tl.zeros([BLOCK_N], dtype=tl.float32)
    for off in range(0, N, BLOCK_N):
        idx = off + tl.arange(0, BLOCK_N)
        mask = idx < N
        x = tl.load(X + idx, mask=mask, other=0.0).to(tl.float32)
        acc += x * x
    rms = tl.sqrt(tl.sum(acc) / N + EPS)

    # ---- Pass 2: normalize and write back ----
    # x is read twice, but the second read almost certainly hits L2,
    # which is far cheaper than going back to HBM.
    for off in range(0, N, BLOCK_N):
        idx = off + tl.arange(0, BLOCK_N)
        mask = idx < N
        x = tl.load(X + idx, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(W + idx, mask=mask, other=0.0).to(tl.float32)
        tl.store(Y + idx, (x / rms * w).to(tl.bfloat16), mask=mask)
```

**Four things worth remembering from this code:**

1. **`tl.constexpr` means compile-time constant.** Marking `N` and `BLOCK_N` as constexpr makes Triton generate specialized code per concrete value, unrolling loop bounds and masks at compile time. This is a major source of Triton's performance — and it means **highly variable shapes trigger heavy recompilation**. Production services must warm up.

2. **Accumulate at higher precision than you store.** `acc` is fp32 while the input is bf16. This rule returns again and again when we reach FP8; it is the first cause of every low-precision numerical problem.

3. **`mask` handles the tail block.** When N is not a multiple of `BLOCK_N`, out-of-range lanes are masked. Half of all kernel bugs live at boundaries.

4. **Reading x twice is not waste.** The first pass pulls x into L2 (the H100 has 50 MB of it); the second reads from L2. **Trading one cheap L2 read for an HBM temporary the size of x — that is the entire point of fusion.**

### How to Verify You Actually Optimized Something

**Do not conclude anything from wall-clock time.** Compute effective bandwidth:

```python
import torch, time

def bench(fn, x, w, iters=100):
    for _ in range(10):          # warmup, non-negotiable
        fn(x, w)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn(x, w)
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) / iters * 1e3
    # Ideal traffic: read x + read w + write y
    bytes_moved = x.numel() * x.element_size() * 2 + w.numel() * w.element_size()
    gbps = bytes_moved / (ms * 1e-3) / 1e9
    return ms, gbps

# The H100's HBM bandwidth is 3350 GB/s.
# A memory-bound operator has to reach 2800+ GB/s (~84%) to pass.
# At 1200 GB/s there is 2x left on the table: check coalescing and BLOCK_N.
```

**Effective bandwidth is the only KPI for a memory-bound operator.** Wall-clock time moves with batch size; bandwidth utilization does not.

## 1.3 FlashAttention: Trading Compute for Bandwidth

This is the single optimization in AI infrastructure most worth reading closely. Its beauty: **FLOPs do not decrease — recomputation actually adds some — and yet it runs several times faster.**

First, see the shape of the problem:

```bash
python3 roofline.py attn --seq 8192 --gpu h100
```

```
--- Naive (materializing the attention matrix) ---
  FLOPs           : 1.100e+12
  memory traffic  : 8.858e+09 B (8.25 GiB)
  arithmetic int. : 124.12 FLOP/Byte
  verdict         : MEMORY-BOUND
  achievable      : 415.8 TFLOPS  = 42.0% of peak

--- FlashAttention (tiled, S never materialized) ---
  FLOPs           : 1.100e+12
  memory traffic  : 2.684e+08 B (0.25 GiB)
  arithmetic int. : 4096.00 FLOP/Byte
  verdict         : COMPUTE-BOUND
  achievable      : 989.0 TFLOPS  = 100.0% of peak
```

**8.25 GiB → 0.25 GiB.** The 8 GiB that disappeared is `S = QK^T`, the `[seq, seq]` intermediate. The naive implementation writes it to memory (to take the softmax), then reads it back (to multiply by V). At seq=8192 it is 8192×8192×2 B = 128 MB **per head**; 32 heads is 4 GB; one write plus one read is 8 GB.

And the cost is **O(n²)**: double the sequence, quadruple the traffic. That is the fundamental reason long context was once impractical.

### The Core Trick: Online Softmax

The difficulty is that softmax needs global normalization: `softmax(x)_i = exp(x_i - max) / Σ exp(x_j - max)`. Computing the denominator means seeing every element — **which appears to require materializing the whole row.**

Online softmax resolves it by **scanning in blocks and correcting earlier results as it goes.**

Having processed some blocks, keep two running values: the maximum seen so far, `m`, and the running sum of exponentials, `l`. A new block arrives with local max `m_new`:

```
m' = max(m, m_new)                               # new global max
l' = l * exp(m - m') + l_new * exp(m_new - m')   # rebase both sides
o' = o * exp(m - m') + o_new * exp(m_new - m')   # rebase the output too
```

As code — the algorithmic skeleton of FlashAttention, with all engineering detail stripped out:

```python
def flash_attention_reference(Q, K, V, block_size=128):
    """The algorithmic core of FlashAttention. All of the complexity in a
    real implementation is in making a GPU execute this loop efficiently,
    not in the algorithm itself."""
    seq, dim = Q.shape
    O = torch.zeros_like(Q)
    # Two scalars per row: this is the entire extra storage, O(seq) not O(seq^2)
    m = torch.full((seq, 1), float('-inf'))   # running max
    l = torch.zeros((seq, 1))                 # running sum of exp

    for j in range(0, seq, block_size):
        Kj = K[j:j+block_size]                # this block of K, V lands in SRAM
        Vj = V[j:j+block_size]

        S = Q @ Kj.T                          # [seq, block] -- only this big
        m_blk = S.max(dim=-1, keepdim=True).values
        m_new = torch.maximum(m, m_blk)

        # The three key lines: rebase history and the current block
        # onto the new maximum.
        correction = torch.exp(m - m_new)     # correction factor for history
        P = torch.exp(S - m_new)              # current block, unnormalized

        l = l * correction + P.sum(-1, keepdim=True)
        O = O * correction + P @ Vj           # the output is rebased too

        m = m_new

    return O / l                              # one normalization at the end
```

**What to take from this code: `O` and `l` are repeatedly rescaled.** Each new block multiplies the accumulated result by `exp(m_old - m_new)` to bring it onto the new basis. That factor is always ≤ 1, so nothing overflows.

The price: the backward pass has no stored S and must recompute it. **About 30% more FLOPs in exchange for eliminating O(n²) HBM traffic.** On a memory-bound operator that trade is overwhelmingly good — which is exactly what the table above quantifies.

### Three Generations: The Algorithm Stayed, the Pipeline Changed

| | Key change | Where the speed comes from |
|---|---|---|
| **v1** (2022) | tiling + online softmax + recomputation | eliminates O(n²) HBM traffic |
| **v2** (2023) | swapped loop order (Q outer, KV inner), fewer non-matmul ops, better warp partitioning | raises Tensor Core occupancy, less shared-memory synchronization |
| **v3** (2024) | TMA async copy, `wgmma` async MMA, warp specialization, FP8 | **pure pipelining** — movement and compute genuinely overlap |

The 1.5–2× from v2 to v3 contains **no algorithmic change at all**. It is entirely the Hopper async trio from §1.1. This is why "you cannot read kernels without understanding the hardware" — otherwise v3 just looks like more complicated code.

### In Practice: How to Read the Source

Working through the `flash-attention` repository, go in this order. Do not open the CUTLASS templates first:

1. `flash_attn/flash_attn_interface.py` — the Python entry point; get the parameter semantics straight (how causal, window, alibi are passed)
2. Read the **Triton version** (if the repo has one), or any teaching implementation, to build algorithmic intuition
3. Then the C++ kernel launch logic: how blocks are partitioned, which Q rows each block owns
4. Only then the CUTLASS mainloop, focusing on **pipeline stage count** and **barrier placement**

**The test that you understood it: can you say why Q is the outer loop and not KV?** (The answer ties directly to the v1→v2 change: with Q outer, each Q block's O/m/l state stays in registers instead of being written back repeatedly.)

## 1.4 The Compiler Layer: Graph Breaks Are the Most Common Trap

The biggest problem with `torch.compile` in real projects is not that it is too slow — it is that it **silently does nothing**.

```python
import torch._dynamo as dynamo

# First diagnostic: how many graphs did it actually cut this into?
explanation = dynamo.explain(model)(sample_input)
print(explanation)
# Look at graph_break_count.
# Zero is the goal. Above 5, compilation is essentially not working.
```

Common sources of graph breaks, ordered by how often they show up:

| Trigger | Typical code | Fix |
|---|---|---|
| Data-dependent control flow | `if x.sum() > 0:` | Use `torch.where`, or lift the branch out of the graph |
| Printing / logging | `print(x.shape)` | Remove it from the training hot path |
| `.item()` / `.cpu()` | `loss.item()` inside the loop | Accumulate, synchronize once at the end |
| Dynamic shapes | Different sequence length per batch | `mark_dynamic`, or pad into buckets |
| Unsupported custom ops | Third-party CUDA extensions | Register a `torch.library` meta implementation |

**A single `print` can disable compilation for an entire region.** This is by far the most common reason I see for "the optimization did nothing."

### CUDA Graphs: An Order of Magnitude in Decode

In small-batch decode each kernel runs only tens of microseconds, while **the CPU cost of one kernel launch is 5–10 microseconds**. A Transformer layer is a dozen-plus kernels; 80 layers is well over a thousand launches.

In small-batch decode, **launch overhead can be twenty to thirty percent** — the GPU waiting on the CPU to feed it. The exact fraction depends on layer count, kernel granularity, and CPU clock; measure it once with `nsys` and look at how much of the GPU timeline is gaps.

CUDA Graphs record the whole step's kernel sequence into one graph, submitted in a single call:

```python
# Recording. Note: input and output addresses must be fixed.
# This is the biggest usage constraint.
static_input = torch.zeros_like(sample_input)
g = torch.cuda.CUDAGraph()

# Warm up first so cuBLAS and friends finish lazy initialization
for _ in range(3):
    model(static_input)
torch.cuda.synchronize()

with torch.cuda.graph(g):
    static_output = model(static_input)

# Replay: copy new data into the fixed address, then replay
def step(new_input):
    static_input.copy_(new_input)
    g.replay()
    return static_output
```

**Remember the constraints:** no dynamic shapes inside the graph, no CPU-GPU synchronization, all tensor addresses fixed. This is precisely why engines like vLLM bucket batch sizes and record one graph per bucket — **dynamism and CUDA Graphs are fundamentally in conflict, and bucketing is the engineering compromise.**

## 1.5 Part I Checklist

Without these, everything above is just concepts:

- [ ] Write RMSNorm in Triton, measure effective bandwidth with `bench()`, reach 80%+ of HBM peak
- [ ] Add a fused residual add on top and verify bandwidth utilization does not drop
- [ ] Run `--seq 2048`, `--seq 8192`, `--seq 32768` separately (`python3 roofline.py attn --seq 8192`) and watch how the naive-vs-Flash gap scales with sequence length
- [ ] Run `dynamo.explain` on your real model and get graph breaks under 3
- [ ] Put CUDA Graphs on the decode path and measure the gain at batch=1

**Passing bar:** take a composition of PyTorch operators, hand-write it as a Triton kernel, and prove with data that your version beats the native implementation on effective bandwidth.

---

# Part II — Performance Modeling: Compute What It *Should* Be First

## 2.1 Why This Is the Real Dividing Line

The ordinary engineer sees something slow and starts flipping switches: change the batch, change the parallelism degree, toggle recomputation, swap the NCCL algorithm. Some combination comes out faster, and they stop.

**The problem with this is not that it is slow. It is that it has no end.** You never know how much is left, or whether to keep investing.

The expert models first: **this job on this hardware should run in X. It measures Y. The X−Y gap lives in layer Z.** With X in hand, optimization has a finish line and investment has a basis.

## 2.2 Three Roofs

Every AI workload is bounded simultaneously by three ceilings:

```
compute:  t_compute = FLOPs / (peak compute x efficiency)
memory:   t_memory  = bytes moved / HBM bandwidth
network:  t_comm    = bytes communicated / effective network bandwidth
```

**Actual time ≥ max(the three).** With perfect overlap you get the max; with poor overlap you approach the sum.

**The first move is always: compute all three, see which is largest.** That decides where to push. Get the direction wrong and all effort is wasted — putting a memory-bound operator on a card with more compute returns exactly zero.

## 2.3 A Full Predictive Model for Training Step Time

Combine the three roofs and you can predict a training job's step time. Here is the version I use day to day; the logic is deliberately plain:

```python
def predict_step_time(
    params,          # model parameter count
    tokens_per_step, # tokens in the global batch
    n_gpus,
    peak_tflops,     # dense peak, per GPU
    mfu_target=0.45, # empirical: 40-50% for dense models, lower for MoE
    dp=1, tp=1, pp=1,
    net_gbps=400,    # per-GPU network bandwidth
    micro_batches=1,
):
    """Predict the time of one training step. Error target: within 15%."""
    # --- Compute side: the 6ND rule ---
    # Forward 2ND, backward 4ND (2ND for input grads + 2ND for weight grads)
    flops = 6.0 * params * tokens_per_step
    t_compute = flops / (n_gpus * peak_tflops * 1e12 * mfu_target)

    # --- Network side: gradient AllReduce for DP ---
    # Ring AllReduce moves 2 * (N-1)/N * data; for large N this is ~2x
    grad_bytes = params / (tp * pp) * 2      # BF16 gradients
    t_allreduce = 2.0 * grad_bytes / (net_gbps * 1e9 / 8)

    # --- Pipeline bubble ---
    bubble = (pp - 1) / float(micro_batches + pp - 1) if pp > 1 else 0.0

    # --- Combine ---
    # Optimistic: communication fully hidden. Pessimistic: fully serial.
    # Reality lands between them.
    t_optimistic = max(t_compute, t_allreduce) / (1 - bubble)
    t_pessimistic = (t_compute + t_allreduce) / (1 - bubble)

    return {
        "compute_s": t_compute,
        "allreduce_s": t_allreduce,
        "bubble_pct": bubble * 100,
        "predicted_s": (t_optimistic + t_pessimistic) / 2,
        "range_s": (t_optimistic, t_pessimistic),
        "bound": "compute" if t_compute > t_allreduce else "communication",
    }
```

**Understand the constant `6ND`, do not memorize it:** forward is one multiply-add per parameter = 2 FLOP; backward computes two gradients (w.r.t. input and w.r.t. weights) at 2 FLOP each = 4; total 6.

Invert it to get MFU:

```
MFU = 6ND / (step_time x n_gpus x peak_tflops)
```

**MFU is the test of whether you understand your own system.** If it comes out above 100%, something is wrong — most likely you used a sparsity-inflated peak, or used an MoE model's total parameters instead of its active parameters.

> **A trap that must be spelled out: computing MFU for MoE.**
> DeepSeek-V3 has 671B total parameters but activates only 37B per token. FLOPs must use the **active** count (37B); using the total inflates MFU by 18×.
> Conversely, memory must use the **total** (671B) — every expert has to live in memory.
> **One uses active, the other uses total. Swap them and everything is wrong.**

For the memory side, use the companion tool:

```bash
python3 memcalc.py --preset llama3-70b --dp 128 --tp 8 --pp 2 --seq 8192
```

```
ZeRO               weights        grads      optimizer   activations    per-GPU total
----------------------------------------------------------------------------
stage 0        8.22 GiB     8.22 GiB    49.31 GiB    10.62 GiB    76.38 GiB  <-- will not fit
stage 1        8.22 GiB     8.22 GiB     0.39 GiB    10.62 GiB    27.45 GiB
stage 2        8.22 GiB     0.06 GiB     0.39 GiB    10.62 GiB    19.29 GiB
stage 3        0.06 GiB     0.06 GiB     0.39 GiB    10.62 GiB    11.14 GiB
```

**You must be able to derive `16 bytes/param` on the spot**, not recite it:

| Item | Precision | Bytes/param |
|---|---|---|
| Weights | BF16 | 2 |
| Gradients | BF16 | 2 |
| Master weight copy | FP32 | 4 |
| Adam first moment m | FP32 | 4 |
| Adam second moment v | FP32 | 4 |
| **Total** | | **16** |

**Why keep FP32 master weights?** Because BF16 has only 7 mantissa bits, a relative precision of 2⁻⁷ ≈ 0.8%. When the update is three orders of magnitude smaller than the weight, `w + Δw` equals `w` in BF16 — **the update simply vanishes.** The FP32 master copy exists to catch those small updates.

The same tool also prices activation recomputation:

```
  none        110.62 GiB   extra compute 0%
  selective    10.62 GiB   extra compute ~2%    <- almost always the right default
  full          0.62 GiB   extra compute ~33%
```

**What selective recomputation throws away is precisely the attention matrix — which FlashAttention already recomputes anyway, so the marginal cost is near zero.** 110 GiB → 10.6 GiB for 2%. This is the highest-return switch in the entire training configuration, and the default is frequently wrong.

## 2.4 Reading a Profile: From Timeline to Root Cause

With a prediction in hand, the next job is finding the gap.

### Nsight Systems: Start Macro

```bash
nsys profile -t cuda,nvtx,osrt,cudnn,cublas \
     --capture-range=cudaProfilerApi \
     -o report python train.py
```

Annotate with NVTX in the code, or the timeline is nothing but unreadable kernel names:

```python
import torch.cuda.nvtx as nvtx

for step, batch in enumerate(loader):
    nvtx.range_push(f"step_{step}")
    nvtx.range_push("forward");  loss = model(batch);  nvtx.range_pop()
    nvtx.range_push("backward"); loss.backward();      nvtx.range_pop()
    nvtx.range_push("optimizer"); opt.step(); opt.zero_grad(); nvtx.range_pop()
    nvtx.range_pop()
    if step == 12:
        torch.cuda.profiler.stop(); break   # a dozen steps is plenty
```

**Four things to look at when the timeline opens, in order:**

1. **Are there gaps in the GPU row?** Gaps mean the GPU is waiting on the CPU. Check whether the CPU row is doing data preprocessing or synchronizing on `.item()`. This is the easiest class of problem to fix and usually the highest payoff.
2. **Do NCCL kernels overlap compute kernels?** If the NCCL bars and compute bars never intersect in time, communication is not being hidden — look at gradient bucketing or the `backward` hooks.
3. **How is time distributed across individual kernels?** Whatever sits at the top of that list is your optimization target.
4. **Is step-to-step time consistent?** High jitter means something else is interfering (another job, ECC correction, network retransmission).

### NCCL Logs: The Truth About Communication

```bash
export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=INIT,GRAPH,ENV
```

Three things to confirm in the log:

```
NCCL INFO Channel 00/24 : ...        # <- channel count; more means more parallelism
NCCL INFO Using network IB           # <- must be IB or IBext; "Socket" means TCP
NCCL INFO Trees [0] ... NVLS enabled # <- is NVLink SHARP being used
```

**Seeing `via NET/Socket` is the most serious signal there is** — RDMA is not active, all communication is going over TCP, and bandwidth may be a tenth of what it should be. Usual causes: the container lacks `IPC_LOCK`, `ulimit -l` is too small, or the OFED driver and NIC firmware do not match.

### Establish a Cluster Fingerprint

**A performance number means nothing outside its environment.** Without a baseline, "it feels slower" is an argument nobody can win.

```bash
# Establish the baseline once, while the cluster is healthy
bash nccl_fingerprint.sh baseline

# Compare after every change: driver upgrade, NCCL version, firmware, switch config
bash nccl_fingerprint.sh check
```

The script records the environment alongside the bandwidth: driver version, NCCL version, OFED version, a topology hash, and every `NCCL_*` environment variable. **Comparing bandwidth without comparing environments produces differences you cannot attribute.**

> **Being the person who can produce historical baseline data in a postmortem changes the weight of everything you say.** This is the highest-return piece of infrastructure there is, and most teams have not built it.

## 2.5 Part II Passing Bar

> For a training job you have never seen, **write down your predicted step time before you measure it.** Within 15% is a pass. If you are off by more, you must be able to say which layer the gap is in.

Do this exercise ten times and your intuition for systems changes qualitatively.

---

# Part III — Large-Scale Reliability: The Real Subject at 10,000 GPUs

## 3.1 The Arithmetic of Failure

Single-GPU MTBF looks respectable. Suppose a GPU has an MTBF of 50,000 hours (about 5.7 years). Fine.

But 16,384 of them **in series** — any one failure interrupts the whole synchronous job:

```
cluster MTBF = 50,000 / 16,384 ~= 3.05 hours
```

**An interruption every three hours.** This is not a pessimistic estimate; the measured figures in Meta's Llama 3 405B training report are exactly this magnitude.

That one division changes everything:

- At a hundred GPUs, reliability is an operations problem. Something breaks, you swap it.
- At ten thousand, **reliability is a performance problem.** If each failure costs an hour to recover and failures come every three hours, 25% of your compute is going into recovery.

**This is the primary reason AI infrastructure teams exist at scale.**

## 3.2 Silent Data Corruption: The Worst Category

A crash is not frightening — it alarms, and you know. **What is frightening is computing the wrong answer without an error.**

Typical SDC: one compute unit on one GPU returns wrong results under specific conditions. No ECC error, no XID, normal temperature, 100% utilization. The loss curve drifts slowly, or shows an occasional spike. Thousands of GPU-hours later you notice the model is wrong — and every checkpoint from that window is untrustworthy.

**Detection method 1: cross-DP-rank gradient consistency probes**

Different ranks in a DP group process different data, so their gradients legitimately differ and cannot be compared directly. But you can do this: **periodically have two ranks run the same batch and compare.**

```python
import torch, torch.distributed as dist, hashlib

def sdc_probe(model, probe_batch, rank, world_size, tol=1e-3):
    """SDC probe: every rank runs the same fixed batch and compares gradients.
    Under deterministic algorithms these gradients MUST match exactly;
    any deviation points at hardware. Run every N steps -- it is cheap."""
    model.zero_grad(set_to_none=True)
    # Turn off every source of nondeterminism
    with torch.backends.cudnn.flags(deterministic=True, benchmark=False):
        loss = model(probe_batch).sum()
        loss.backward()

    # Fingerprint a fixed slice of the gradients; no need to ship all of it
    sig = torch.cat([
        p.grad.flatten()[:1024].float()
        for p in model.parameters() if p.grad is not None
    ])

    gathered = [torch.zeros_like(sig) for _ in range(world_size)]
    dist.all_gather(gathered, sig)

    ref = gathered[0]
    bad = []
    for r, g in enumerate(gathered):
        diff = (g - ref).abs().max().item()
        if diff > tol:
            bad.append((r, diff))
    if bad and rank == 0:
        print(f"[SDC ALERT] step probe failed on ranks: {bad}")
    return bad
```

**The critical detail: you must disable nondeterminism first.** cuDNN algorithm selection, atomic addition ordering, and NCCL reduction ordering all introduce legitimate numerical differences. Leave them on and you drown in false positives, then disable the check — which is the real reason most teams abandon SDC detection.

**Detection method 2: intake burn-in**

New cards arriving, and repaired cards coming back, get a stress pass first: repeated GEMMs on fixed input with result verification; an hour at full power watching for throttling; `nccl-tests` to confirm bandwidth. **No pass, no entry into the production pool.**

**Detection method 3: checkpoint verification**

Store a checksum of the weights alongside each checkpoint and verify on load. This lets you bisect *when* corruption started rather than re-running for days.

## 3.3 Stragglers: One Card Drags Down the Field

A synchronous training step takes **as long as the slowest rank**. One GPU running 20% slow makes the whole cluster 20% slow.

And it may look completely normal on single-card metrics. The only thing that catches it is the **per-rank step time distribution**:

```bash
python3 straggler.py --demo
```

```
actual wall clock 186.1 s   ideal (all at median) 160.0 s   loss 16.4%

rank         median        p99         max      vs cluster  distribution
----------------------------------------------------------------------------
17          897.1      913.2      913.8      12.2%  ########################....  <== persistently slow
55          858.7      924.4      927.8       7.4%  #######################.....  <== persistently slow
40          799.8     1454.3     1469.5       0.0%  ######################......  <== intermittent spikes

--- drift detection (first 25% window vs last 25% window) ---
  rank 55    810.1 ms -> 905.0 ms  (+11.7%)   <== degrading
```

**Look at rank 40: a median of 799.8 ms, exactly in line with the cluster; but a p99 of 1454 ms.** It stalls once every twenty steps, costing 80% extra each time. Sorted by median it sits dead center among all ranks — **any monitoring that looks only at the mean, or only at the top N, will miss it entirely.**

> I fell into this trap writing the script. The first version only scanned for spikes among the top 12 ranks by median, so rank 40 escaped perfectly. **That is the actual mechanism by which spike-type faults go undetected in production for long periods.**

Root causes and triage order for the three types:

| Pattern | Typical cause | First command to run |
|---|---|---|
| **Persistently slow** | Clock throttling, PCIe negotiated down to x8 | `nvidia-smi -q -d PERFORMANCE`<br>`nvidia-smi --query-gpu=pcie.link.width.current,pcie.link.width.max` |
| **Intermittent spikes** | ECC correction, network retransmission, noisy neighbors | `dmesg -T \| grep -i xid`, NIC error counters |
| **Progressive degradation** | Accumulating memory row remaps, cooling decay | `nvidia-smi -q -d ROW_REMAPPER` |

**Progressive degradation is the signal to care most about**, because it is **predictable**. A card whose step time rose 12% over a week is on its way to failing. Pulling it before it dies outright is an order of magnitude cheaper than recovering from a checkpoint afterwards.

For machine-level inspection, use the companion script:

```bash
bash gpuhealth.sh report.txt
```

It runs nine checks, each paired with "what goes wrong if this number is off" rather than dumping raw `nvidia-smi` output. Check 3 (PCIe link negotiation) and check 6 (GPU-NIC topology affinity) are the two most commonly overlooked and most performance-relevant — **neither lowers GPU utilization; they just make everything slower.**

### Using XID Correctly

XID should not be an alarm switch. It should be a **time series**:

| XID | Meaning | Action |
|---|---|---|
| 13 / 31 | Illegal memory access by the application | **Most likely a bug in your kernel**, not hardware |
| 48 | Double-bit ECC | Replace the card |
| 63 / 64 | Row remapping event | Record it, watch the trend |
| 74 | NVLink error | Check NVSwitch, reseat |
| 79 | GPU fell off the bus | Most severe; check power delivery and PCIe |
| 94 | Correctable ECC (contained) | Recoverable, but keep count |
| 95 | **Uncorrectable ECC (uncontained)** | This process's data is contaminated; the job must restart |

> **Get the 94/95 distinction exactly right: 94 is contained (the blast radius was limited, recovery is possible); 95 is uncontained (contamination has spread, the current job's data is untrustworthy).** Treating 95 as recoverable means continuing to train on dirty data.

**One card going from 0 to 50 occurrences of XID 94 in a week deserves preemptive replacement more than one sudden XID 48 does.**

## 3.4 Checkpointing: Design It as an I/O System

### How Often: the Young/Daly Formula

```
optimal interval T* = sqrt(2 x C x MTBF)
```

C is the time one checkpoint takes; MTBF is mean time between failures.

Example: C = 10 minutes, MTBF = 3 hours (180 minutes):

```
T* = sqrt(2 x 10 x 180) = sqrt(3600) = 60 minutes
total waste ~= sqrt(2C/MTBF) = sqrt(20/180) = 33.3%
```

**A third of your compute goes into checkpointing and recomputation.** What that number says is: **driving C down matters far more than tuning T.**

Push C from 10 minutes to 1:

```
T* = sqrt(2 x 1 x 180) = 19 minutes
total waste = sqrt(2/180) = 10.5%
```

**Waste falls from 33% to 10.5%.** That is the entire value of asynchronous checkpointing.

> **State the formula's limits.** Young/Daly assumes T ≪ MTBF. When the computed T\* is the same order as MTBF (60 vs 180 minutes in the first example is already stretching it), the approximation degrades and real waste exceeds what the formula gives. The right response is not to find a more precise formula — **it is to recognize that you must lower C or raise MTBF.**

### How to Drive C Down

1. **Asynchronous checkpointing.** Copy weights quickly to CPU memory (or another GPU's memory), let the GPU resume immediately, and have a background thread write to disk. Blocking time drops from "write time" to "copy time."
2. **Tiered storage.** Write to local NVMe first (fast), sync to object storage in the background (durable).
3. **Sharded parallel writes.** Each rank writes its own portion. Do not funnel through rank 0, or bandwidth is pinned to a single point.
4. **Store only what is needed.** Optimizer state is 12/16 = 75% of the bytes; if you can accept re-warming the momentum, emergency recovery can load weights only.

**Target: keep checkpoint blocking time under 1% of step time.**

## 3.5 Failure Recovery: Aim for Minutes

Putting it all together, a mature recovery flow looks like this:

```
failure occurs
  v (seconds) detect:  NCCL timeout / health check failure / straggler alert
  v (seconds) locate:  which rank, what class (hardware / software / network)
  v (seconds) decide:  retry in place? swap the node? roll back a checkpoint?
  v (seconds) isolate: mark the node unschedulable, remove it from the pool
  v (seconds) replace: pull a node from the warm spare pool
  v (minutes) recover: load the latest checkpoint, rebuild the communicator
  v           resume training
```

**Three design points that matter:**

1. **You must have a warm spare pool.** Requesting nodes on demand means scheduling, image pulls, and initialization — fifteen minutes minimum. Hold 2–5% of nodes in reserve; that money is cheaper than downtime.

2. **In-job restart beats a full restart.** A full restart re-queues, re-pulls images, and rebuilds the NCCL communicator from scratch (at ten thousand GPUs that step alone takes minutes). Better: keep the processes alive and rebuild only the communicator and the affected ranks.

3. **Automate it completely.** Any step requiring a human becomes an hour at three in the morning. **The goal is fully automatic from detection to recovery, with people reading the report afterwards.**

**Passing bar:** be able to draw this diagram and state **the time budget for each stage**.

## 3.6 Part III Checklist

- [ ] Get `straggler.py --demo` running, then wire it to your own step-time logs
- [ ] Add an SDC probe to the training loop and watch the false-positive rate for a week
- [ ] Run `gpuhealth.sh` on your cluster and list every check whose reading is abnormal
- [ ] Compute your C and MTBF, derive T\* from Young/Daly, compare with your current setting
- [ ] Convert checkpointing to asynchronous and measure the change in blocking time

---

# The Seven-Day Plan

You cannot learn this book's content in seven days. But **seven days is enough to complete the shift from tuning to modeling** — and that shift is itself the transformation.

| Day | What to do | Verifiable output |
|---|---|---|
| **D1** | Run every `roofline.py` subcommand. For each model you run, compute the machine balance point, the decode TPOT floor, and the prefill TTFT floor | A table: the theoretical limit for every model you serve |
| **D2** | Write RMSNorm in Triton, measure effective bandwidth, tune to 80%+ of HBM peak | One kernel and one bandwidth number |
| **D3** | Read FlashAttention's Python entry point and algorithmic implementation; derive online softmax by hand | Able to explain to someone else why Q is the outer loop |
| **D4** | Predict a real training job: write down the step time, then measure | Prediction vs measurement, error < 15%, with the gap attributed |
| **D5** | Capture one `nsys` profile and answer the four questions (GPU gaps, communication overlap, biggest consumer, step jitter) | A profile analysis write-up |
| **D6** | Run `nccl_fingerprint.sh baseline` to establish a cluster baseline; run a full `gpuhealth.sh` sweep | A baseline CSV and a list of anomalies |
| **D7** | Wire up `straggler.py`; compute Young/Daly; draw the recovery flow with time budgets annotated | A recovery diagram and a proposal to improve checkpoint configuration |

**By the end of day seven you should be able to:** face any performance or stability problem and state, in order, what it should be, what it actually is, and which layer the gap lives in.

---

# Recommended Reading

**Reading source code ranks above reading papers.** Papers tell you what. Source tells you why, and at what cost.

### First priority: four projects whose source you must read

| Project | What to read | What you can answer afterwards |
|---|---|---|
| **NCCL** | `src/graph/` topology detection, `src/transport/` transport selection | Why identical GPUs differ 2× in bandwidth on different topologies |
| **FlashAttention** | Python entry → algorithm → CUTLASS mainloop | Why v3 beats v2 with no algorithmic change |
| **Megatron-LM** | `megatron/core/parallel_state.py`, `tensor_parallel/` | How TP/PP/DP communicators are actually built, and who talks to whom |
| **Triton** | Run every official tutorial; focus on 03/05/06 | Where the gains from operator fusion come from |

### Second priority: papers and technical reports

- **FlashAttention v1 / v2 / v3** — read in order, paying attention to each version's motivation section
- **The Megatron-LM series** (TP → 3D parallelism → activation recomputation) — the source of the activation memory formula
- **ZeRO / ZeRO-Infinity** — the framework for trading memory against communication
- **The Llama 3 technical report** — the most detailed public account of **failure reality at ten thousand GPUs**; section 3 is required
- **The DeepSeek-V3 technical report** — the textbook on FP8 training and MoE engineering

### Third priority: tool documentation

- **Nsight Systems / Compute user guides** — no need to read cover to cover, but know which column every metric lives in
- **CUDA C++ Programming Guide**, the chapters on async copy, CUDA Graphs, and cooperative groups
- **CUTLASS / CuTe docs** — read the layout algebra section; it is the language for reasoning about data layout

### One reading habit

> **For any performance number in any paper or blog post, ask first: how far is this from the theoretical limit, and is that gap reasonable?**
>
> Every figure in this book was computed with a script before it was written down. Every error caught in two review rounds of the previous volume — ZeRO-2 memory, the machine balance point, checkpoint waste, the FP8 batch threshold — **was found by recomputing, without exception.** Not one was found by reading.

---

# Companion Tools

All zero-dependency (Python 3 standard library / bash), downloadable and runnable as-is:

| Tool | Purpose | Typical use |
|---|---|---|
| [`roofline.py`](https://github.com/arwin12/arwin12.github.io/blob/main/tools/roofline.py) | Machine balance point; roofline verdicts for GEMM/attention/decode | `python3 roofline.py attn --seq 8192` |
| [`memcalc.py`](https://github.com/arwin12/arwin12.github.io/blob/main/tools/memcalc.py) | Training memory, ZeRO stages, activation recomputation, pipeline bubble | `python3 memcalc.py --preset llama3-70b --dp 128 --tp 8` |
| [`straggler.py`](https://github.com/arwin12/arwin12.github.io/blob/main/tools/straggler.py) | Straggler detection (persistent / spike / drift) | `python3 straggler.py --demo` |
| [`gpuhealth.sh`](https://github.com/arwin12/arwin12.github.io/blob/main/tools/gpuhealth.sh) | Nine single-machine checks, each with an interpretation | `bash gpuhealth.sh report.txt` |
| [`nccl_fingerprint.sh`](https://github.com/arwin12/arwin12.github.io/blob/main/tools/nccl_fingerprint.sh) | Cluster communication fingerprint and baseline comparison | `bash nccl_fingerprint.sh baseline` |

---

**Next volume:** [*The Post-Training Era: RL Infrastructure, KV Economics, and Low-Precision Numerics*](/2026/12/29/rl-kv-precision-en.html) — Tier 2, the three areas the industry is shortest of people in right now.
