---
layout: post
title: "算得出，才叫懂：Kernel、性能建模与万卡可靠性"
---

> English version: [*You Don't Understand It Until You Can Compute It*](/2026/12/29/kernel-perf-reliability-en.html)
> 本文是《AI Infra 专家之路》系列的**第一部**（第一梯队：Kernel / 性能建模 / 可靠性）。建议先读[总纲](/2026/12/29/ai-infra-expert-path.html)；完整阅读顺序见[系列导读](/2026/12/29/ai-infra-series-index.html)。
> 这是《AI Infra 专家之路》的第一本进阶分册，对应三个梯队里的**第一梯队**。
> 它要解决的不是"知道得更多"，而是一件更难的事：**从第一性原理预测性能，并在真实故障里定位到根因。**
>
> 配套工具全部零依赖（纯 Python 标准库），可直接运行：
> [`roofline.py`](https://github.com/arwin12/arwin12.github.io/blob/main/tools/roofline.py) ·
> [`memcalc.py`](https://github.com/arwin12/arwin12.github.io/blob/main/tools/memcalc.py) ·
> [`straggler.py`](https://github.com/arwin12/arwin12.github.io/blob/main/tools/straggler.py) ·
> [`gpuhealth.sh`](https://github.com/arwin12/arwin12.github.io/blob/main/tools/gpuhealth.sh) ·
> [`nccl_fingerprint.sh`](https://github.com/arwin12/arwin12.github.io/blob/main/tools/nccl_fingerprint.sh)

---

## 序：分水岭在哪里

会调 `--tensor-parallel-size`、会看 DCGM 曲线的人很多。这类能力的上限很清楚：**当参数调完了，问题还在，就没招了。**

真正的专家在这里才开始工作。他们的动作是固定的三步：

1. **先算出这件事应该跑多快**（性能建模）
2. **再测出它实际跑多快**（profiling）
3. **解释清楚两者之间的差距来自哪一层**（根因）

能完整走完这三步的人，一百个里不到一个。而这三步分别落在三个知识区：**Kernel 与编译器**（知道硬件到底能干什么）、**性能建模方法论**（知道理论值怎么来）、**大规模可靠性**（知道万卡下什么会坏、怎么坏）。

这本书就是这三块。

一个判断标准放在最前面，贯穿全书：

> **看到任何一个性能数字，先问"它离物理上限有多远"。**
> 答不上来，说明你还没有理解这个系统。

---

# 第一部分　Kernel 与编译器：知道硬件到底能干什么

## 1.1 前因后果：GPU 为什么长成今天这样

要读懂一个 kernel，得先知道它在迎合什么。GPU 架构的演化有一条非常清晰的主线，**每一步都是在解决上一步暴露出来的瓶颈**。

**第一阶段：SIMT（2006，Tesla 架构）**

CPU 用巨大的乱序执行引擎、分支预测器、多级缓存去隐藏单条指令流的延迟。GPU 反其道而行：扔掉所有这些，塞进几千个简陋的算术单元，用**线程数量**来隐藏延迟。一个 warp（32 线程）卡在访存上，调度器立刻切到另一个 warp。这就是 SIMT。

代价是两条至今仍在的约束：

- **warp divergence**：一个 warp 里 32 个线程必须走同一条指令路径。`if/else` 两个分支都要走一遍，各自屏蔽一半线程。所以 GPU 代码里的分支是昂贵的。
- **访存合并（coalescing）**：一个 warp 的 32 次访存，如果落在连续的 128 字节里，硬件合成一次事务；如果散落各处，就是 32 次事务。**同样的 FLOPs，数据布局不同，性能差一个数量级。**

**第二阶段：Tensor Core（2017，Volta）**

深度学习把算力需求推高了几个数量级，而通用 FP32 单元的提升已经跟不上。Volta 的答案是专用矩阵单元：一条指令完成一个小矩阵乘加。V100 的 FP32 是 15.7 TFLOPS，FP16 Tensor Core 是 125 TFLOPS——**8 倍**。

这一步埋下了整个 AI Infra 的核心矛盾。我们跑一下：

```bash
python3 roofline.py balance
```

```
GPU                  dtype        TFLOPS      TB/s        平衡点     显存GB
----------------------------------------------------------------------
V100 SXM2 32GB       fp16            125     0.900        139       32
A100 SXM 80GB        bf16            312     2.039        153       80
H100 SXM 80GB        bf16            989     3.350        295       80
H200 SXM 141GB       bf16            989     4.800        206      141
B200 SXM 192GB       bf16           2250     8.000        281      192
AMD MI300X 192GB     bf16           1307     5.300        247      192
```

**机器平衡点** = 峰值算力 ÷ 显存带宽，单位 FLOP/Byte。它的含义是：**每从显存搬运 1 个字节，至少要做这么多次浮点运算，才可能把算力打满。**

从 V100 的 139 涨到 H100 的 295，这条曲线说明了一件事：**算力的增长速度远快于带宽。** 硬件在变得越来越"渴"。H200 把平衡点拉回 206，靠的不是砍算力，而是把 HBM 带宽从 3.35 提到 4.8 TB/s——这是 NVIDIA 用一代产品承认了带宽才是瓶颈。

> **这里有个必须说清楚的坑。** 厂商标称的算力带 `*` 号的，是 **2:4 稀疏**下的数字，要除以 2 才是稠密值。H100 的 BF16 常被引用为 1979 TFLOPS，稠密值是 989。总纲那本书的配图里，H100 一度被填成 148——等于又多除了一次 2；正确值是 295，现已更正。
>
> 这件事本身就是本书的论点：**所有数字都要自己算一遍。** 流传最广的数字，恰恰最容易是错的。

**第三阶段：异步化（2022，Hopper）**

到了 H100，矛盾变成：Tensor Core 太快了，快到**喂不饱**。一个 warp 发起 global→shared 的拷贝，然后等待；等待期间 Tensor Core 空转。即使有多个 warp 轮转，寄存器压力也限制了能同时在飞的拷贝数量。

Hopper 的解法是把"搬运"和"计算"彻底解耦成两个异步引擎：

- **TMA（Tensor Memory Accelerator）**：专用的异步拷贝引擎。软件发一条描述符，硬件自己把一个多维 tile 从 global 搬到 shared，完成后发信号。**不占寄存器，不占线程。**
- **`wgmma`（warpgroup MMA）**：异步矩阵乘。以 128 线程的 warpgroup 为单位发射，发射后立即返回，结果稍后到达累加器。
- **warp specialization**：一个 block 里的 warp 分工，一部分专职当 producer（发 TMA 拷贝），一部分专职当 consumer（发 `wgmma`），中间用 shared memory 上的循环缓冲区和 barrier 衔接。

这三件事合起来，就是一条**软件流水线**：当 Tensor Core 在算第 k 块时，TMA 已经在搬第 k+1 块，而第 k-1 块的结果正在写回。

**理解这一点，就理解了 FlashAttention-3 为什么比 v2 快 1.5~2 倍——算法一个字没改，改的全是流水线。**

## 1.2 第一个 kernel：从 RMSNorm 读起

直接去读 FlashAttention 的 CUTLASS 实现，99% 的人会被 layout 代数劝退。正确的入口是 Triton，而正确的第一个 kernel 是 RMSNorm——它足够简单，又包含了 kernel 优化的全部要素。

先看 PyTorch 的朴素写法会发生什么：

```python
def rmsnorm_naive(x, w, eps=1e-6):
    # x: [M, N]
    v = x.pow(2)              # ① 读 x, 写临时张量 v
    m = v.mean(-1, keepdim=True)  # ② 读 v, 写 m
    r = torch.rsqrt(m + eps)      # ③ 读 m, 写 r
    return x * r * w              # ④ 读 x, 读 r, 读 w, 写输出
```

**四次 kernel launch，x 被从显存读了两遍，还产生了一个和 x 等大的临时张量 v。** 这就是"算子未融合"的真实代价。

用 `roofline.py` 算一下它有多亏。设 M=8192, N=8192，BF16：

- 理想情况（融合后）：读 x 一次 + 写输出一次 = 2 × 8192 × 8192 × 2 B = **268 MB**
- 朴素实现：①读 x + 写 v，②读 v，④读 x + 写 y = **671 MB**

**2.5 倍。** 对一个纯 memory-bound 的算子，读写量翻 2.5 倍就是耗时翻 2.5 倍。没有任何算法上的理由，纯粹是实现方式造成的浪费。

融合版本：

```python
import triton
import triton.language as tl

@triton.jit
def rmsnorm_kernel(
    X, W, Y,              # 指针
    stride_xm,            # x 的行步长
    N: tl.constexpr,      # 列数，编译期常量
    EPS: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # 每个 program 负责一行。这是最简单也最常见的并行划分方式。
    row = tl.program_id(0)
    X += row * stride_xm
    Y += row * stride_xm

    # ---- 第一遍：累加平方和 ----
    # 注意 acc 用 fp32。输入是 bf16，但累加必须在高精度做，
    # 否则 N 很大时误差会线性累积。这是低精度计算的铁律。
    acc = tl.zeros([BLOCK_N], dtype=tl.float32)
    for off in range(0, N, BLOCK_N):
        idx = off + tl.arange(0, BLOCK_N)
        mask = idx < N
        x = tl.load(X + idx, mask=mask, other=0.0).to(tl.float32)
        acc += x * x
    rms = tl.sqrt(tl.sum(acc) / N + EPS)

    # ---- 第二遍：归一化并写回 ----
    # x 被读了两遍，但第二遍大概率命中 L2，代价远低于回 HBM。
    for off in range(0, N, BLOCK_N):
        idx = off + tl.arange(0, BLOCK_N)
        mask = idx < N
        x = tl.load(X + idx, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(W + idx, mask=mask, other=0.0).to(tl.float32)
        tl.store(Y + idx, (x / rms * w).to(tl.bfloat16), mask=mask)
```

**这段代码里值得记住的四件事：**

1. **`tl.constexpr` 是编译期常量。** `N` 和 `BLOCK_N` 标成 constexpr，Triton 会为每个具体取值生成一份特化代码，循环边界、掩码全部在编译期展开。这是 Triton 性能的重要来源，也意味着**形状多变的场景会触发大量重编译**——线上服务要预热。

2. **累加精度必须高于存储精度。** `acc` 是 fp32 而输入是 bf16。这条规则在后面讲 FP8 时会反复出现，它是所有低精度数值问题的第一元凶。

3. **`mask` 处理尾块。** N 不是 BLOCK_N 整数倍时，越界的 lane 被屏蔽。写 kernel 的 bug 一半出在边界上。

4. **两遍读 x 不是浪费。** 第一遍把 x 带进了 L2（H100 有 50 MB L2），第二遍是从 L2 读。**用一次廉价的 L2 读，换掉一个和 x 等大的 HBM 临时张量——这就是融合的全部意义。**

### 怎么验证你真的优化了

**不要用墙钟时间下结论。** 要算有效带宽：

```python
import torch, time

def bench(fn, x, w, iters=100):
    for _ in range(10):          # warmup，必须有
        fn(x, w)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn(x, w)
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) / iters * 1e3
    # 理想读写量：读 x + 读 w + 写 y
    bytes_moved = x.numel() * x.element_size() * 2 + w.numel() * w.element_size()
    gbps = bytes_moved / (ms * 1e-3) / 1e9
    return ms, gbps

# H100 的 HBM 带宽是 3350 GB/s。
# 一个 memory-bound 算子跑到 2800+ GB/s（~84%）才算合格。
# 跑到 1200 GB/s 说明还有一倍的空间，去查访存是否合并、BLOCK_N 是否合适。
```

**有效带宽才是 memory-bound 算子的唯一 KPI。** 墙钟时间会随 batch 变化，带宽利用率不会。

## 1.3 FlashAttention：一次典型的"用算力换带宽"

这是整个 AI Infra 领域最值得精读的一个优化。它的妙处在于：**FLOPs 一点没减少，甚至因为重算还增加了，但速度快了好几倍。**

先用工具看清楚问题的形状：

```bash
python3 roofline.py attn --seq 8192 --gpu h100
```

```
--- 朴素实现 (物化 attention 矩阵) ---
  FLOPs           : 1.100e+12
  显存读写        : 8.858e+09 B (8.25 GiB)
  算术强度        : 124.12 FLOP/Byte
  判定            : MEMORY-BOUND
  可达算力        : 415.8 TFLOPS  = 峰值的 42.0%

--- FlashAttention (分块, 不物化 S) ---
  FLOPs           : 1.100e+12
  显存读写        : 2.684e+08 B (0.25 GiB)
  算术强度        : 4096.00 FLOP/Byte
  判定            : COMPUTE-BOUND
  可达算力        : 989.0 TFLOPS  = 峰值的 100.0%
```

**8.25 GiB → 0.25 GiB。** 消失的那 8 GiB 就是 `S = QK^T` 这个 `[seq, seq]` 的中间矩阵。朴素实现要把它写回显存（算 softmax），再读回来（乘 V）。seq=8192 时它有 8192×8192×2 B = 128 MB **每个头**，32 个头就是 4 GB，一写一读 8 GB。

而且这个开销是 **O(n²)**：seq 翻倍，它涨 4 倍。这就是长上下文曾经做不下去的根本原因。

### 核心技术：online softmax

问题在于 softmax 需要全局归一化：`softmax(x)_i = exp(x_i - max) / Σ exp(x_j - max)`。要算分母就得先看过所有元素——**看起来必须物化整行。**

online softmax 的解法是：**边分块扫描，边修正之前的结果。**

设已经处理了前面若干块，维护两个状态：当前见过的最大值 `m`，以及当前的指数和 `l`。来了新的一块，算出它的局部最大值 `m_new`：

```
m' = max(m, m_new)                           # 新的全局最大值
l' = l * exp(m - m') + l_new * exp(m_new - m')   # 两边都修正到新基准
o' = o * exp(m - m') + o_new * exp(m_new - m')   # 输出同样修正
```

写成代码（这是 FlashAttention 的算法骨架，去掉了所有工程细节）：

```python
def flash_attention_reference(Q, K, V, block_size=128):
    """FlashAttention 的算法核心。真实实现的全部复杂度都在
    '怎么让 GPU 高效地执行这个循环'，而不在算法本身。"""
    seq, dim = Q.shape
    O = torch.zeros_like(Q)
    # 每一行维护两个标量状态，这就是全部的额外存储：O(seq) 而非 O(seq^2)
    m = torch.full((seq, 1), float('-inf'))   # running max
    l = torch.zeros((seq, 1))                 # running sum of exp

    for j in range(0, seq, block_size):
        Kj = K[j:j+block_size]                # 这一块 K、V 被载入 SRAM
        Vj = V[j:j+block_size]

        S = Q @ Kj.T                          # [seq, block] —— 只有这么大
        m_blk = S.max(dim=-1, keepdim=True).values
        m_new = torch.maximum(m, m_blk)

        # 关键三行：把历史结果和当前块都修正到新的最大值基准上
        correction = torch.exp(m - m_new)     # 历史的修正因子
        P = torch.exp(S - m_new)              # 当前块的概率（未归一化）

        l = l * correction + P.sum(-1, keepdim=True)
        O = O * correction + P @ Vj           # 输出也要同步修正

        m = m_new

    return O / l                              # 最后统一归一化
```

**读这段代码要抓住的是：`O` 和 `l` 都在被反复"重新标定"。** 每来一块就把之前的累积乘上 `exp(m_old - m_new)` 拉到新基准。这个修正因子永远 ≤ 1，所以不会溢出。

代价是：反向传播时没有 S 可用，必须重算。**多付约 30% 的 FLOPs，换掉 O(n²) 的 HBM 读写。** 在一个 memory-bound 的算子上，这笔交易是压倒性划算的——这正是上面那张表量化出来的东西。

### 三代演进：算法没变，变的是流水线

| | 核心改进 | 性能来源 |
|---|---|---|
| **v1** (2022) | tiling + online softmax + 重算 | 消掉 O(n²) HBM 读写 |
| **v2** (2023) | 换循环顺序（外层 Q 内层 KV）、减少非矩阵运算、更好的 warp 分工 | 提高 Tensor Core 占比，减少 shared memory 同步 |
| **v3** (2024) | TMA 异步拷贝、`wgmma` 异步 MMA、warp specialization、FP8 支持 | **纯流水线优化**，让搬运和计算真正重叠 |

v2 → v3 的 1.5~2 倍提升里，**没有一行算法改动**。全部来自 1.1 节讲的 Hopper 异步三件套。这就是为什么"不懂硬件就读不懂 kernel"——你会觉得 v3 只是把代码写复杂了。

### 实战：怎么读源码

读 `flash-attention` 仓库时，按这个顺序，不要一上来就看 CUTLASS 模板：

1. `flash_attn/flash_attn_interface.py` —— Python 入口，看清楚参数语义（causal、window、alibi 怎么传）
2. 先读 **Triton 版本**（如果仓库里有）或任何一个教学实现，建立算法直觉
3. 再看 C++ 侧的 kernel 启动逻辑：block 怎么划分、每个 block 负责哪些 Q 行
4. 最后才是 CUTLASS 的 mainloop，重点看 **pipeline 的 stage 数**和 **barrier 的位置**

**判断你读懂了的标准：能说出"为什么是 Q 在外层循环，而不是 KV 在外层"。** （答案和 v1→v2 的改动直接相关：Q 在外层时，每个 Q 块的 O/m/l 状态可以一直待在寄存器里，不用反复写回。）

## 1.4 编译器层：graph break 是最常见的性能陷阱

`torch.compile` 在实际项目里最大的问题不是它不够快，而是它**悄悄地没生效**。

```python
import torch._dynamo as dynamo

# 诊断的第一件事：看它到底切成了几张图
explanation = dynamo.explain(model)(sample_input)
print(explanation)
# 重点看 graph_break_count。
# 理想是 0。超过 5，说明编译基本没起作用。
```

常见的 graph break 来源，按出现频率排：

| 触发原因 | 典型代码 | 怎么修 |
|---|---|---|
| 数据依赖的控制流 | `if x.sum() > 0:` | 改成 `torch.where`，或把判断提到图外 |
| 打印/日志 | `print(x.shape)` | 训练热路径里删掉 |
| `.item()` / `.cpu()` | `loss.item()` 在循环里 | 累积到最后再同步 |
| 动态形状 | 每个 batch 长度不同 | `mark_dynamic` 或 padding 到桶 |
| 不支持的自定义算子 | 第三方 CUDA 扩展 | 注册 `torch.library` 的 meta 实现 |

**一个 `print` 就能让整段编译失效。** 这是我见过最多的"优化没效果"的原因。

### CUDA Graph：Decode 阶段的数量级收益

小 batch Decode 时，每个 kernel 只跑几十微秒，而**一次 kernel launch 的 CPU 开销就有 5~10 微秒**。一层 Transformer 十几个 kernel，80 层就是上千次 launch。

在小 batch 的 Decode 里，**launch 开销可以占到两三成**——GPU 在等 CPU 喂指令。具体比例取决于模型层数、kernel 粒度和 CPU 主频，自己用 `nsys` 量一次：看 GPU 时间线上的空隙占多少。

CUDA Graph 把整个 step 的 kernel 序列录制成一张图，之后一次提交：

```python
# 录制（注意：输入输出的显存地址必须固定，这是最大的使用约束）
static_input = torch.zeros_like(sample_input)
g = torch.cuda.CUDAGraph()

# 先跑几次预热，让 cuBLAS 等库完成惰性初始化
for _ in range(3):
    model(static_input)
torch.cuda.synchronize()

with torch.cuda.graph(g):
    static_output = model(static_input)

# 回放：把新数据拷进固定地址，然后 replay
def step(new_input):
    static_input.copy_(new_input)
    g.replay()
    return static_output
```

**约束也要记住：** 图内不能有动态形状、不能有 CPU-GPU 同步、所有张量地址固定。这就是为什么 vLLM 这类引擎要把 batch size 分成若干个桶，每个桶录一张图——**动态性和 CUDA Graph 是天然冲突的，工程上只能用分桶来调和。**

## 1.5 第一部分的实战清单

不做这些，上面全是概念：

- [ ] 用 Triton 写出 RMSNorm，用 `bench()` 测出有效带宽，达到 HBM 峰值的 80% 以上
- [ ] 在上面加 fused residual add，验证带宽利用率不降
- [ ] 分别跑 `--seq 2048`、`--seq 8192`、`--seq 32768`（`python3 roofline.py attn --seq 8192`），观察朴素 vs Flash 的差距如何随 seq 变化
- [ ] 对你的真实模型跑 `dynamo.explain`，把 graph break 数降到 3 以内
- [ ] 给 Decode 路径加上 CUDA Graph，量出 batch=1 时的提升

**过关标准：** 拿一个 PyTorch 算子组合手写成 Triton kernel，并用数据证明你的版本在有效带宽上超过原生实现。

---

# 第二部分　性能建模：先算出"应该是多少"

## 2.1 为什么这是真正的分水岭

普通工程师看到慢，开始试开关：改 batch、换并行度、开/关重算、换 NCCL 算法。试到某个组合快了一点，就停下来。

**这种做法的问题不是慢，是它没有终点。** 你永远不知道还剩多少空间，也不知道该不该继续投入。

专家的做法是先建模：**这个任务在这套硬件上，理论上应该跑 X。实测 Y。X-Y 的差距在哪一层。** 有了 X，优化才有终点，投入才有判断依据。

## 2.2 三条屋顶线

任何一个 AI workload，都同时受三个上限约束：

```
算力上限：  t_compute = FLOPs / (峰值算力 × 效率)
带宽上限：  t_memory  = 显存读写字节数 / HBM 带宽
通信上限：  t_comm    = 通信字节数 / 有效网络带宽
```

**实际耗时 ≥ max(三者)**。如果三者能完美重叠，就等于 max；重叠得不好，就趋近于和。

**第一个动作永远是：算出三个数，看谁最大。** 这决定了你该往哪个方向使劲。搞错了方向，所有努力都是浪费——给一个 memory-bound 的算子换更强算力的卡，收益是零。

## 2.3 训练 step time 的完整预测模型

把三条线合起来，就能预测一个训练任务的 step time。下面这段代码是我日常用的版本，逻辑很直白：

```python
def predict_step_time(
    params,          # 模型参数量
    tokens_per_step, # 全局 batch 的 token 数
    n_gpus,
    peak_tflops,     # 单卡稠密峰值
    mfu_target=0.45, # 经验值：密集模型 40~50%，MoE 低一些
    dp=1, tp=1, pp=1,
    net_gbps=400,    # 单卡网络带宽
    micro_batches=1,
):
    """预测一个训练 step 的耗时。误差目标：15% 以内。"""
    # --- 计算侧：6ND 法则 ---
    # 前向 2ND，反向 4ND（算输入梯度 2ND + 算权重梯度 2ND），共 6ND
    flops = 6.0 * params * tokens_per_step
    t_compute = flops / (n_gpus * peak_tflops * 1e12 * mfu_target)

    # --- 通信侧：DP 的梯度 AllReduce ---
    # Ring AllReduce 的总线字节数 = 2 * (N-1)/N * 数据量，N 大时 ≈ 2 倍
    grad_bytes = params / (tp * pp) * 2      # BF16 梯度
    t_allreduce = 2.0 * grad_bytes / (net_gbps * 1e9 / 8)

    # --- 流水线气泡 ---
    bubble = (pp - 1) / float(micro_batches + pp - 1) if pp > 1 else 0.0

    # --- 合成 ---
    # 乐观：通信完全被计算掩盖；悲观：完全串行。真实在两者之间。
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

**`6ND` 这个常数要理解而不是背：** 前向每个参数一次乘加 = 2 FLOP；反向要算两个梯度（对输入的、对权重的），各 2 FLOP，共 4；合计 6。

用它反推 MFU：

```
MFU = 6ND / (step_time × n_gpus × peak_tflops)
```

**MFU 是检验你是否理解自己系统的试金石。** 算出来超过 100%，说明你某个地方搞错了——很可能是用了带稀疏的峰值算力，或者 N 用了 MoE 的总参数而非激活参数。

> **一个必须说清楚的陷阱：MoE 的 MFU 怎么算。**
> DeepSeek-V3 有 671B 总参数，但每个 token 只激活 37B。算 FLOPs 时必须用**激活参数**（37B），用总参数会把 MFU 算高 18 倍。
> 反过来，算显存时必须用**总参数**（671B）——所有专家都得放在显存里。
> **一个用激活参数，一个用总参数，弄反了就全错。**

显存侧用配套工具：

```bash
python3 memcalc.py --preset llama3-70b --dp 128 --tp 8 --pp 2 --seq 8192
```

```
ZeRO                 权重           梯度          优化器           激活       单卡合计
----------------------------------------------------------------------------
stage 0        8.22 GiB     8.22 GiB    49.31 GiB    10.62 GiB    76.38 GiB  <-- 放不下
stage 1        8.22 GiB     8.22 GiB     0.39 GiB    10.62 GiB    27.45 GiB
stage 2        8.22 GiB     0.06 GiB     0.39 GiB    10.62 GiB    19.29 GiB
stage 3        0.06 GiB     0.06 GiB     0.39 GiB    10.62 GiB    11.14 GiB
```

**`16 bytes/param` 这个数必须能当场推导出来**，不能背：

| 项 | 精度 | 字节/参数 |
|---|---|---|
| 权重 | BF16 | 2 |
| 梯度 | BF16 | 2 |
| 主权重副本 | FP32 | 4 |
| Adam 一阶动量 m | FP32 | 4 |
| Adam 二阶动量 v | FP32 | 4 |
| **合计** | | **16** |

**为什么要存 FP32 主权重？** 因为 BF16 只有 7 位尾数，相对精度 2⁻⁷ ≈ 0.8%。当更新量比权重小 3 个数量级时，`w + Δw` 在 BF16 下等于 `w`——**更新直接消失了**。FP32 主副本就是为了接住这些小更新。

同样的工具还会告诉你激活重算的账：

```
  none        110.62 GiB   额外算力开销 0%
  selective    10.62 GiB   额外算力开销 ~2%    <- 几乎总是对的默认值
  full          0.62 GiB   额外算力开销 ~33%
```

**selective（选择性重算）丢掉的正是 attention 矩阵，而这部分本来就被 FlashAttention 重算掉了，所以边际成本接近 0。** 110 GiB → 10.6 GiB，代价 2%。这是整个训练配置里性价比最高的一个开关，而默认值经常是错的。

## 2.4 读 profile：从时间线到根因

有了预测值，接下来是找差距。

### Nsight Systems：先看宏观

```bash
nsys profile -t cuda,nvtx,osrt,cudnn,cublas \
     --capture-range=cudaProfilerApi \
     -o report python train.py
```

在代码里用 NVTX 打标记，否则时间线上全是看不懂的 kernel 名：

```python
import torch.cuda.nvtx as nvtx

for step, batch in enumerate(loader):
    nvtx.range_push(f"step_{step}")
    nvtx.range_push("forward");  loss = model(batch);  nvtx.range_pop()
    nvtx.range_push("backward"); loss.backward();      nvtx.range_pop()
    nvtx.range_push("optimizer"); opt.step(); opt.zero_grad(); nvtx.range_pop()
    nvtx.range_pop()
    if step == 12:
        torch.cuda.profiler.stop(); break   # 只抓十来个 step 就够
```

**打开时间线要看的四件事，按顺序：**

1. **GPU 行有没有空隙。** 有空隙 = GPU 在等 CPU。去看 CPU 行是不是在做数据预处理、是不是在 `.item()` 同步。这是最容易修、收益最大的一类问题。
2. **NCCL kernel 和计算 kernel 是否重叠。** 如果 NCCL 的条块和计算的条块在时间上完全不交叠，说明通信没有被掩盖，梯度 bucket 的划分或 `backward` 的 hook 有问题。
3. **单个 kernel 的耗时分布。** 排在前面的几个 kernel 占了多少比例，那才是优化目标。
4. **step 之间的时间是否一致。** 抖动大说明有别的东西在干扰（其它任务、ECC 纠错、网络重传）。

### NCCL 日志：通信的真相

```bash
export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=INIT,GRAPH,ENV
```

日志里必须确认的三件事：

```
NCCL INFO Channel 00/24 : ...        # ← channel 数，越多并行度越好
NCCL INFO Using network IB           # ← 必须是 IB 或 IBext，出现 Socket 就是走 TCP 了
NCCL INFO Trees [0] ... NVLS enabled # ← 有没有用上 NVLink SHARP
```

**看到 `via NET/Socket` 是最严重的信号**——它意味着 RDMA 没生效，所有通信走 TCP，带宽可能只有十分之一。常见原因：容器里缺 `IPC_LOCK` 能力、`ulimit -l` 太小、OFED 驱动和网卡固件不匹配。

### 建立集群指纹

**性能数字离开环境就没有意义。** 没有基线，"感觉变慢了"永远是扯皮。

```bash
# 建立基线（在集群状态良好时做一次）
bash nccl_fingerprint.sh baseline

# 每次变更之后比对：驱动升级、NCCL 换版、固件更新、交换机改配置
bash nccl_fingerprint.sh check
```

脚本会连同环境一起记录：驱动版本、NCCL 版本、OFED 版本、拓扑哈希、所有 `NCCL_*` 环境变量。**只比带宽不比环境，比出来的差异没法归因。**

> **能在故障复盘会上拿出历史基线数据的人，说话的分量完全不同。** 这是投入产出比最高的一项基础建设，而绝大多数团队没做。

## 2.5 第二部分的过关标准

> 对一个你没见过的训练任务，**先写下预测的 step time，再实测**。误差在 15% 以内算过关。误差大，要能说清楚差在哪一层。

这个练习做够十次，你对系统的直觉会发生质变。

---

# 第三部分　大规模可靠性：万卡集群的真正主题

## 3.1 故障的算术

单卡 MTBF 看起来很体面。假设一张 GPU 的 MTBF 是 50,000 小时（约 5.7 年），很不错。

但 16,384 张卡**串联**——任何一张坏了，整个同步训练就中断：

```
集群 MTBF = 50,000 / 16,384 ≈ 3.05 小时
```

**三小时一次中断。** 这不是悲观估计，Meta 在 Llama 3 405B 的训练报告里给出的实测数字正是这个量级。

这个简单的除法改变了一切：

- 在百卡规模，可靠性是运维问题，坏了换一台就行。
- 在万卡规模，**可靠性就是性能问题**。如果每次故障要花 1 小时恢复，3 小时坏一次，你有 25% 的算力在恢复上。

**这是 AI Infra 团队在大规模下存在的首要理由。**

## 3.2 静默数据损坏（SDC）：最可怕的那一类

宕机不可怕——它会报警，你会知道。**真正可怕的是算错了但不报错。**

SDC 的典型表现：某张卡的某个计算单元在特定条件下给出错误结果，没有任何 ECC 报错、没有 XID、温度正常、利用率 100%。loss 曲线慢慢跑偏，或者偶尔出现一个尖刺。几千 GPU-hour 之后你才发现模型不对劲，而这期间的 checkpoint 全部不可信。

**检测手段一：跨 DP rank 的梯度一致性抽查**

同一个 DP group 里的不同 rank 处理不同数据，梯度本来就不同，不能直接比。但可以这样：**定期让两个 rank 跑同一批数据，比对结果。**

```python
import torch, torch.distributed as dist, hashlib

def sdc_probe(model, probe_batch, rank, world_size, tol=1e-3):
    """SDC 探针：让所有 rank 跑同一批固定数据，比对梯度。
    这批数据的梯度【必须】完全一致（确定性算法下），
    任何偏差都指向硬件。建议每 N 个 step 跑一次，开销很小。"""
    model.zero_grad(set_to_none=True)
    # 关掉所有非确定性来源
    with torch.backends.cudnn.flags(deterministic=True, benchmark=False):
        loss = model(probe_batch).sum()
        loss.backward()

    # 取一个固定的梯度切片做指纹，不必传全量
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

**关键细节：必须先关掉非确定性。** cuDNN 的算法选择、atomic 加法的顺序、NCCL 的归约顺序都会引入正常的数值差异。不关掉这些，你会被海量误报淹没，然后关掉这个检查——这是大多数团队放弃 SDC 检测的真实原因。

**检测手段二：入场 burn-in**

新卡上架、故障卡修复回来，先跑一轮压力测试：固定输入反复做 GEMM，校验结果；跑满功耗一小时看降频；跑 `nccl-tests` 看带宽是否达标。**不通过不许进生产池。**

**检测手段三：checkpoint 校验**

保存 checkpoint 时同时存一份权重的校验和。加载时校验。这能把"什么时候开始坏的"二分到具体的时间点，而不是重跑几天。

## 3.3 慢节点：一张卡拖垮全场

同步训练的 step 时间 = **最慢那个 rank 的时间**。一个掉速 20% 的 GPU，让整个集群掉速 20%。

而它在单卡指标上可能完全正常。唯一能抓住它的是**逐 rank 的 step time 分布**：

```bash
python3 straggler.py --demo
```

```
实际墙钟 186.1 s   理想(全部按中位数) 160.0 s   损失 16.4%

rank           中位        p99         最大       vs集群  分布
----------------------------------------------------------------------------
17          897.1      913.2      913.8      12.2%  ########################....  <== 持续慢
55          858.7      924.4      927.8       7.4%  #######################.....  <== 持续慢
40          799.8     1454.3     1469.5       0.0%  ######################......  <== 偶发尖刺

--- 趋势漂移检测 (前 25% 窗口 vs 后 25% 窗口) ---
  rank 55    810.1 ms -> 905.0 ms  (+11.7%)   <== 正在劣化
```

**注意 rank 40：中位数 799.8 ms，和集群完全一致；但 p99 是 1454 ms。** 它每 20 个 step 卡一次，每次多花 80%。按中位数排序，它排在所有 rank 的正中间——**任何只看均值或只看 Top-N 的监控都会漏掉它。**

> 写这个脚本时我自己就踩了这个坑：第一版只在"按中位数排序的前 12 名"里检测尖刺，于是 rank 40 完美逃逸。**这正是尖刺型故障在生产环境里长期被漏掉的真实机制。**

三类慢节点的根因和排查顺序：

| 形态 | 典型根因 | 第一个要看的命令 |
|---|---|---|
| **持续慢** | 时钟降频、PCIe 协商到 x8 | `nvidia-smi -q -d PERFORMANCE`<br>`nvidia-smi --query-gpu=pcie.link.width.current,pcie.link.width.max` |
| **偶发尖刺** | ECC 纠错、网络重传、邻居噪声 | `dmesg -T \| grep -i xid`、网卡 error counter |
| **持续劣化** | 显存行重映射累积、散热衰减 | `nvidia-smi -q -d ROW_REMAPPER` |

**持续劣化是最该重视的信号**，因为它是**可预测的**。一张卡的 step time 一周内涨了 12%，意味着它正在走向失效。在它彻底坏掉之前主动换下来，比事后恢复 checkpoint 便宜一个数量级。

机器级的巡检用配套脚本：

```bash
bash gpuhealth.sh report.txt
```

它检查九项，每一项都附带"这个数不对会导致什么后果"，而不是把 `nvidia-smi` 的输出原样倒出来。其中第 3 项（PCIe 链路协商）和第 6 项（GPU-NIC 拓扑亲和性）是最容易被忽略、又最影响性能的两项——**它们都不会让 GPU 利用率变低，只会让一切变慢。**

### XID 的正确用法

XID 不该当成告警开关，而应该做成**时间序列**：

| XID | 含义 | 处理 |
|---|---|---|
| 13 / 31 | 应用非法访存 | **大概率是你的 kernel 的 bug**，不是硬件 |
| 48 | 双比特 ECC | 换卡 |
| 63 / 64 | 行重映射事件 | 记录，看趋势 |
| 74 | NVLink 错误 | 查 NVSwitch / 重插 |
| 79 | GPU 掉出总线 | 最严重，查供电和 PCIe |
| 94 | 可纠正 ECC（contained） | 可恢复，但要记账 |
| 95 | **不可纠正 ECC（uncontained）** | 该进程数据已污染，必须重启任务 |

> **94 和 95 的区别必须记准：94 是 contained（影响被限制住了，可以恢复），95 是 uncontained（污染已经扩散，当前任务的数据不可信）。** 把 95 当成可恢复错误处理，等于继续用脏数据训练。

**同一张卡一周内 94 从 0 涨到 50，比突然来一次 48 更值得你提前换它。**

## 3.4 Checkpoint：把它当成一个 I/O 系统来设计

### 该多久存一次：Young/Daly 公式

```
最优间隔 T* = √(2 × C × MTBF)
```

C 是一次 checkpoint 的耗时，MTBF 是平均无故障时间。

举例：C = 10 分钟，MTBF = 3 小时（180 分钟）：

```
T* = √(2 × 10 × 180) = √3600 = 60 分钟
总浪费 ≈ √(2C/MTBF) = √(20/180) = 33.3%
```

**三分之一的算力花在 checkpoint 和重算上。** 这个数字说明：**降低 C 是比调整 T 重要得多的事。**

把 C 从 10 分钟压到 1 分钟：

```
T* = √(2 × 1 × 180) = 19 分钟
总浪费 = √(2/180) = 10.5%
```

**浪费从 33% 降到 10.5%。** 这就是异步 checkpoint 的全部价值。

> **公式的适用边界要讲清楚：** Young/Daly 的推导假设 T ≪ MTBF。当算出来的 T* 和 MTBF 同一个量级时（上面第一个例子 60 分钟 vs 180 分钟已经偏大了），这个近似开始失真，实际浪费会比公式给的更高。此时正确的反应不是去算更精确的公式，**而是认识到你必须降低 C 或提高 MTBF**。

### 怎么把 C 压下去

1. **异步 checkpoint**：先把权重快速拷到 CPU 内存（或另一块显存），GPU 立刻继续训练，后台线程慢慢写盘。阻塞时间从"写盘时间"降到"拷贝时间"。
2. **分层存储**：先写本地 NVMe（快），后台再同步到对象存储（持久）。
3. **分片并行写**：每个 rank 写自己那部分，不要汇聚到 rank 0——否则带宽被单点锁死。
4. **只存必要的**：优化器状态占 12/16 = 75%，但如果能接受从头预热动量，紧急恢复时可以只加载权重。

**目标：checkpoint 的阻塞时间控制在 step time 的 1% 以内。**

## 3.5 故障恢复流程：目标是分钟级

把上面所有东西串起来，一个成熟的恢复流程长这样：

```
故障发生
  ↓ (秒级) 检测：NCCL timeout / 健康检查失败 / straggler 告警
  ↓ (秒级) 定位：哪个 rank、什么类型（硬件 / 软件 / 网络）
  ↓ (秒级) 决策：可原地重试？需要换节点？需要回滚 checkpoint？
  ↓ (秒级) 隔离：把故障节点标记不可调度，从资源池摘除
  ↓ (秒级) 替换：从热备池取一个节点补位
  ↓ (分钟) 恢复：加载最近的 checkpoint，重建通信域
  ↓        继续训练
```

**三个关键设计点：**

1. **热备池必须有。** 临时去申请节点要走调度、拉镜像、初始化，十几分钟起步。预留 2~5% 的节点待命，这笔钱比停机便宜。

2. **In-job restart 优于整体重启。** 整体重启要重新排队、重新拉镜像、重新初始化 NCCL 通信域（万卡规模下光这一步就要几分钟）。更好的做法是进程保活，只重建通信域和被影响的 rank。

3. **自动化到底。** 任何需要人介入的环节，在半夜三点都会变成一小时。**目标是从检测到恢复全自动，人只看事后报告。**

**过关标准：** 能画出这张图，并说出**每一环的时间预算**。

## 3.6 第三部分的实战清单

- [ ] 用 `straggler.py --demo` 跑通，然后接上你自己的 step time 日志
- [ ] 在训练循环里加入 SDC 探针，跑一周看误报率
- [ ] 在你的集群上跑 `gpuhealth.sh`，把所有"判读"不正常的项列出来
- [ ] 算出你的 C 和 MTBF，用 Young/Daly 算出 T*，和你现在的配置比
- [ ] 把 checkpoint 改成异步，量出阻塞时间的变化

---

# 七天蜕变计划

这本书的内容不可能七天学完，但**七天足够完成从"调参"到"建模"的思维切换**。这个切换本身就是蜕变。

| 天 | 做什么 | 产出（可验证） |
|---|---|---|
| **D1** | 跑完 `roofline.py` 全部子命令。对你手上的每个模型算出：机器平衡点、Decode 的 TPOT 下限、Prefill 的 TTFT 下限 | 一张表：你的每个线上模型的理论极限 |
| **D2** | 用 Triton 写 RMSNorm，测有效带宽，调到 HBM 峰值 80% 以上 | 一个 kernel + 一条带宽数字 |
| **D3** | 读 FlashAttention 的 Python 入口和算法实现，手写出 online softmax 的推导 | 能向别人讲清楚"为什么 Q 在外层循环" |
| **D4** | 对一个真实训练任务做预测：写下 step time 预测值，再实测 | 预测 vs 实测，误差 < 15%；差距的归因 |
| **D5** | `nsys` 抓一次 profile，回答四个问题（GPU 有无空隙、通信是否重叠、谁最耗时、step 是否抖动） | 一份 profile 分析报告 |
| **D6** | 跑 `nccl_fingerprint.sh baseline` 建立集群基线；跑 `gpuhealth.sh` 全量巡检 | 一份基线 CSV + 一份异常清单 |
| **D7** | 接上 `straggler.py`；算 Young/Daly；设计故障恢复流程图并标注时间预算 | 一张恢复流程图 + 一个 checkpoint 配置的改进提案 |

**第七天结束时，你应该能做到：** 面对任何一个性能或稳定性问题，先说出"它应该是多少"，再说"它实际是多少"，最后说"差距在哪一层"。

---

# 推荐研读资料

**读源码的优先级高于读论文。** 论文讲 what，源码才讲 why 和 at what cost。

### 第一优先：必须读源码的四个项目

| 项目 | 读什么 | 读完能回答 |
|---|---|---|
| **NCCL** | `src/graph/` 拓扑探测、`src/transport/` 传输选择 | 为什么同样的卡，拓扑不同带宽差一倍 |
| **FlashAttention** | Python 入口 → 算法实现 → CUTLASS mainloop | 为什么 v3 比 v2 快，而算法没变 |
| **Megatron-LM** | `megatron/core/parallel_state.py`、`tensor_parallel/` | TP/PP/DP 的通信域到底怎么建、谁和谁通信 |
| **Triton** | 官方 tutorials 全部跑一遍，重点 03/05/06 | 融合算子的收益从哪来 |

### 第二优先：论文与技术报告

- **FlashAttention v1 / v2 / v3** —— 按顺序读，重点看每一版的"动机"章节
- **Megatron-LM 系列**（TP → 3D 并行 → 激活重算）—— 激活显存公式的来源
- **ZeRO / ZeRO-Infinity** —— 显存与通信的取舍框架
- **Llama 3 技术报告** —— 目前公开材料里关于**万卡故障实况**最详实的一份，第 3 节必读
- **DeepSeek-V3 技术报告** —— FP8 训练与 MoE 工程的教科书

### 第三优先：工具文档

- **Nsight Systems / Compute 用户手册** —— 不用通读，但要知道每个指标在哪一栏
- **CUDA C++ Programming Guide** 的异步拷贝、CUDA Graph、协作组三章
- **CUTLASS / CuTe 文档** —— 读 layout 代数那部分，这是理解数据布局的语言

### 一条读书方法

> **看到任何论文或博客里的性能数字，先问"这个数跟理论上限差多少，差距合理吗"。**
>
> 这本书里的每个数据都是先用脚本算出来再写进去的。上一本书两轮审稿抓出的全部错误——ZeRO-2 显存、机器平衡点、checkpoint 浪费率、FP8 batch——**无一例外都是靠重算发现的**，没有一个是靠读出来的。

---

# 配套工具清单

全部零依赖（Python 3 标准库 / bash），可直接下载运行：

| 工具 | 用途 | 典型用法 |
|---|---|---|
| [`roofline.py`](https://github.com/arwin12/arwin12.github.io/blob/main/tools/roofline.py) | 机器平衡点、GEMM/Attention/Decode 的 roofline 判定 | `python3 roofline.py attn --seq 8192` |
| [`memcalc.py`](https://github.com/arwin12/arwin12.github.io/blob/main/tools/memcalc.py) | 训练显存、ZeRO 分级、激活重算、流水线气泡 | `python3 memcalc.py --preset llama3-70b --dp 128 --tp 8` |
| [`straggler.py`](https://github.com/arwin12/arwin12.github.io/blob/main/tools/straggler.py) | 慢节点检测（持续慢 / 偶发尖刺 / 持续劣化） | `python3 straggler.py --demo` |
| [`gpuhealth.sh`](https://github.com/arwin12/arwin12.github.io/blob/main/tools/gpuhealth.sh) | 单机九项巡检，每项附判读 | `bash gpuhealth.sh report.txt` |
| [`nccl_fingerprint.sh`](https://github.com/arwin12/arwin12.github.io/blob/main/tools/nccl_fingerprint.sh) | 集群通信性能指纹与基线比对 | `bash nccl_fingerprint.sh baseline` |

---

**下一册：** [《后训练时代：RL 基础设施、KV 经济学与低精度数值》]({{ site.baseurl }}/2026/12/29/rl-kv-precision.html) —— 第二梯队，当下产业最缺人的三个方向。
