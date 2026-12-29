---
layout: post
title: "LLM 推理专家成长手册"
---

推理优化只做一件事：在满足延迟目标的前提下，让同一批 GPU 每秒多产出 token。本手册带没有推理经验的工程师，从一次请求的原理走到能独立部署、压测、定位瓶颈和调优。

## 目录

- [速查](#cheatsheet) · [术语表](#glossary)
- **[第一部分 原理](#part1)**：[第 1 章 一次请求的旅程](#ch1) · [第 2 章 GPU 性能模型](#ch2) · [第 3 章 KV Cache](#ch3) · [第 4 章 推理调度](#ch4) · [第 5 章 PD 分离](#ch5)
- **[第二部分 工具](#part2)**：[第 6 章 环境准备](#ch6) · [第 7 章 vLLM](#ch7) · [第 8 章 SGLang](#ch8) · [第 9 章 PD 分离与多实例部署](#ch9) · [第 10 章 引擎怎么选](#ch10)
- **[第三部分 优化](#part3)**：[第 11 章 Kernel 优化（待补）](#ch11) · [第 12 章 量化](#ch12) · [第 13 章 投机解码](#ch13) · [第 14 章 并行与 MoE](#ch14)
- **[第四部分 数据与排障](#part4)**：[第 15 章 指标](#ch15) · [第 16 章 压测](#ch16) · [第 17 章 Profiling](#ch17) · [第 18 章 故障排查](#ch18) · [第 19 章 调优演练](#ch19)
- **[第五部分 成长](#part5)**：[第 20 章 学习路线](#ch20) · [第 21 章 岗位能力清单](#ch21) · [第 22 章 延伸阅读](#ch22)
- **[来源与实验](#sources)**：[没核实的和没实测的](#unverified) · [动手实验代码](#labs)

## 这份手册怎么用

**写给谁：** 有工程基础、没做过推理的人。不假设你熟悉 CUDA，不假设你读过相关论文。

**怎么读：** 第一到五章是地基，建议按顺序。之后按需跳着读，每章开头都写了「学完能做什么」。急着解决问题的人直接看下面的速查表。

### 证据怎么标

这个领域变得快，二手说法很容易过期。所以本手册里每个数字都标了来历：

<div style="overflow-x:auto" markdown="1">

| 标注 | 意思 |
| --- | --- |
| 不标 | 来自官方文档、源码或论文。有对应网页的都带了链接；读自随包文档或源码、没有网页可指的，出处写在文末「[来源与实验](#sources)」 |
| 实测 | 在本手册的 4 核 CPU 环境里跑出来的 |
| 计算值 | 用公式算的，不是测的 |
| 模拟 | 调度模拟器的输出，参数是假设值 |
| 未实测 | 命令或配置没在 GPU 上跑过 |
| 待补 | 该章没写完 |

</div>

所有 GPU 相关的数字都是计算值或来自官方资料，因为写这份手册时没有 GPU。完整的来源清单和没能核实的条目，都在文末「[来源与实验](#sources)」。

### 版本基线

<div style="overflow-x:auto" markdown="1">

|  | 版本 | 发布日期 |
| --- | --- | --- |
| vLLM | 0.36.0 | 2026-12-25 |
| SGLang | 1.0.1 | 2026-12-19 |

</div>

参数名、默认值和命令都按这两个版本写。用别的版本时，先跑一遍 `--help` 或读对应版本的源码。第 22 章列了源码里该看哪几个文件。

### 一个说明

第 11 章「Kernel 优化」暂时留空，待补。这里的 Kernel 指 GPU 算子层面（attention 实现、算子融合、量化算子、编译），不是操作系统内核。

## 全书地图

![全书地图：四层都服务于同一个目标，在延迟达标的前提下让同一批 GPU 每秒多产出 token](/assets/2026-12-29/llm-inference-book-map.svg)

四层是有顺序的：原理解释为什么，工具解决怎么做，优化在前两层的基础上换性能，数据层负责证明前面做的改动真的有效。跳过数据层的优化都是猜。

第五部分（第 20 到 22 章）不在图里，它是学习路线、能力清单和延伸阅读。

## 速查 {#cheatsheet}

看到现象，先查什么，先动哪个参数。参数名按 vLLM 0.36.0。

<div style="overflow-x:auto" markdown="1">

| 现象 | 先查 | 先动 | 详解 |
| --- | --- | --- | --- |
| 首字慢 | 队列深度、前缀命中率 | 调大 `--max-num-batched-tokens` | [第 4 章](#ch4) |
| 吐字卡顿 | 最大卡顿、是否有长请求 | 调小 `--max-num-batched-tokens` | [第 4 章](#ch4) |
| 延迟越跑越差 | `vllm:num_preemptions` | 降 `--max-num-seqs`，或扩 KV | [第 3 章](#ch3) |
| 启动就说 KV 不够 | 启动日志的 KV 容量 | `--max-model-len auto` | [第 7 章](#ch7) |
| 吞吐低但卡显示满 | DCGM 1002 和 1005 | 先查 CPU 和批大小 | [第 15 章](#ch15) |
| 前缀命中率低 | 提示词的固定部分在哪 | 把固定内容前置 | [第 3 章](#ch3) |
| 启动很慢 | 是否在编译 kernel | `vllm download-kernels` | [第 6 章](#ch6) |
| 多卡启动卡死 | `IPC_LOCK` 和 `/dev/shm` | 按 RDMA 要求重配容器 | [第 6 章](#ch6) |
| 升级后输出变了 | 采样默认值来源 | `--generation-config vllm` 做对照 | [第 18 章](#ch18) |
| 量化后没变快 | 启动日志的后端表 | `VLLM_STRICT_QUANT_SCHEME=1` 验证 | [第 12 章](#ch12) |

</div>

### 三个常用公式

每 token 的 KV 字节数：

```text
每 token 的 KV 字节数 = 2 × L × H_kv × d_head × b
```

端到端延迟：

```text
T_e2e = TTFT + (N_out − 1) × TPOT
```

投机解码每步期望输出（a 为接受率，k 为草稿长度）：

```text
E = (1 − a^(k+1)) ÷ (1 − a)
```

## 术语表 {#glossary}

<div style="overflow-x:auto" markdown="1">

| 中文 | 英文 | 一句话 |
| --- | --- | --- |
| 预填充 | prefill | 一次算完整段输入，常受算力限制 |
| 解码 | decode | 每步出一个 token，常受显存带宽限制 |
| 首字延迟 | TTFT | 发出请求到收到第一个输出 |
| 每输出 token 耗时 | TPOT | 扣掉首字后的平均吐字速度 |
| 输出间隔 | ITL | 相邻两次输出的间隔 |
| 达标吞吐 | goodput | 只算满足 SLO 的那部分吞吐 |
| 连续批处理 | continuous batching | 每步重组批，完成就走，等待就加 |
| 分块预填充 | chunked prefill | 把长 prompt 切块，和 decode 混批 |
| 前缀缓存 | prefix caching | 开头相同的请求共用已算好的 KV |
| 抢占 | preemption | KV 不够时踢掉运行中的请求，稍后重算 |

</div>

还有几个经常出现的简写：TP 是张量并行，PP 是流水线并行，DP 是数据并行，EP 是专家并行，MoE 是混合专家模型，PD 分离指把 prefill 和 decode 放到不同实例。

# 第一部分 原理 {#part1}

## 第 1 章 一次请求的旅程 {#ch1}

**学完能做什么：** 说清一次请求慢在哪一段，并知道该看哪个指标。

![一次请求先整段 prefill，再逐 token decode](/assets/2026-12-29/llm-inference-request-flow.svg)

大模型一次只能预测下一个 token。所以服务一次请求分两段：先把输入整段算完（prefill），再一个接一个地生成输出（decode）。这两段的脾气完全不同，后面所有优化都从这里出发。

<div style="overflow-x:auto" markdown="1">

|  | Prefill | Decode |
| --- | --- | --- |
| 每步处理 | 一个请求的几百到几万个 token | 每个请求 1 个 token |
| 常见瓶颈 | 算力 | 显存带宽 |
| 用户的感受 | 首字等多久（TTFT） | 吐字快不快（TPOT） |
| 提高效率的办法 | 复用前缀、分块、加算力 | 加大批、压缩权重和 KV、投机解码 |

</div>

端到端延迟可以拆成一个式子：

```text
T_e2e = TTFT + (N_out − 1) × TPOT
```

例：TTFT 为 0.5 秒，TPOT 为 20 毫秒，输出 500 个 token，总时长约 0.5 + 499 × 0.02 = 10.5 秒。这时把 TTFT 砍一半只省 0.25 秒，把 TPOT 降到 15 毫秒能省 2.5 秒。**先拆开，再优化。**

**练习：** 你的业务是输入 6000、输出 100 的文档问答。TTFT 1.5 秒，TPOT 25 毫秒。先优化哪一段？（答案：总时长约 4.0 秒，decode 占 2.5 秒；但用户先感受到的是 1.5 秒的空白，所以先问清 SLO 写的是首字还是总时长。）

## 第 2 章 GPU 性能模型 {#ch2}

**学完能做什么：** 开压测之前，先用纸笔算出理论上限，判断实测数字合不合理。

GPU 做一步推理的时间，至少是“算完需要的时间”和“把数据搬进来需要的时间”里较大的那个：

```text
t_step ≥ max( FLOPs ÷ 算力, 读写字节数 ÷ 显存带宽 )
```

### Decode 为什么受带宽限制

decode 一步只算 1 个 token，却要把整份权重从显存读一遍，还要读每个请求的 KV。以 80 亿参数、BF16（每参数 2 字节）的模型为例，权重约 16 GB。

H100 SXM 的显存带宽是 3.35 TB/s，FP16 算力是 1,979 TFLOPS，后者带稀疏加速（[NVIDIA H100 规格页](https://www.nvidia.com/en-us/data-center/h100/)）。NVIDIA 在 [HGX 页](https://www.nvidia.com/en-us/data-center/hgx/) 注明稠密值是稀疏值的一半，下面按 990 TFLOPS 算。

- **搬数据：** 16 GB ÷ 3.35 TB/s ≈ 4.8 毫秒。
- **做计算：** 2 × 80 亿 ÷ 990 TFLOPS ≈ 0.016 毫秒。

单请求 decode 时，算力有 99% 以上的时间在等数据。所以这时换算力更强、带宽不变的卡，几乎没有收益。

### 批处理是吞吐的来源

权重读一遍可以给整批请求共用，KV 却要按请求各读各的。下表是计算值，不是实测，条件是 80 亿参数模型、BF16、每个请求上下文 4096 token、单张 H100 SXM。

<div style="overflow-x:auto" markdown="1">

| 批大小 | 每步下限（毫秒） | 总吞吐上限（token/s） | 每个请求的速度（token/s） |
| --- | --- | --- | --- |
| 1 | 4.9 | 203 | 203 |
| 16 | 7.3 | 2,180 | 136 |
| 64 | 15.0 | 4,257 | 67 |
| 128 | 25.3 | 5,061 | 40 |

</div>

批从 1 加到 16，吞吐涨约 10 倍。从 64 加到 128，吞吐只涨 19%，每个请求却慢了 40%。这就是吞吐和延迟的取舍，后面的调度和压测都在找这条曲线上的合适位置。

### Prefill 为什么受算力限制

同一个模型处理 4096 个输入 token，计算量是 2 × 80 亿 × 4096，按 990 TFLOPS 至少要 66 毫秒。权重只读一遍，仍是约 5 毫秒。计算成了大头。

> ⚠️ 这些都是下限。它们忽略了 attention 自身的计算、通信、调度和软件开销，真实值一定更慢。用途是查错：实测若快过下限，说明测错了，最常见的原因是命中了前缀缓存。

**练习：** 700 亿参数、BF16 的模型放在 4 张 H100 上，批大小为 1 时，decode 上限是多少？（答案：140 GB ÷（4 × 3.35 TB/s）≈ 10.4 毫秒，约 96 token/s。这里还没算卡间通信。）

## 第 3 章 KV Cache {#ch3}

**学完能做什么：** 给定模型、显卡和上下文长度，算出能同时服务多少请求，并知道不够时先动哪里。

### 它解决什么问题

生成第 1000 个 token 时，前 999 个 token 的 Key 和 Value 都没有变。把它们存下来，每步就只需要计算新 token。不存，每步都要从头再算。

本手册用随机权重的小模型在 4 核 CPU 上实测：输入 512、输出 64 个 token，两种做法输出完全一致，有缓存时快 27 到 36 倍（共 4 次）。倍数会随长度和硬件变化，代码在文末「[动手实验代码](#labs)」。

### 显存公式

```text
每 token 字节数 = 2 × L × H_kv × d_head × b
```

2 代表 K 和 V 两份，L 是层数，H\_kv 是 KV 头数，d\_head 是每个头的维度，b 是每个数的字节数。结构参数取自 [Llama 3 论文](https://arxiv.org/abs/2407.21783) 表 3。

<div style="overflow-x:auto" markdown="1">

| 模型 | 层数 | KV 头数 | 头维度 | 每 token（BF16） | 8192 token 的请求 |
| --- | --- | --- | --- | --- | --- |
| Llama 3 8B | 32 | 8 | 128 | 128 KiB | 1.0 GiB |
| Llama 3 70B | 80 | 8 | 128 | 320 KiB | 2.5 GiB |

</div>

这个公式适用于所有层都是普通全注意力的模型。滑动窗口、MLA、Mamba 混合模型要按各自的结构算，或者直接看引擎启动日志。

### 能装多少请求

可用 KV 显存 = 总显存 − 权重 − 运行开销。下表是计算值，假设每张卡留 4 GiB 开销，显存按十进制 GB 计，每个请求占满表头长度。B300 单卡显存 288 GB，来自 [Supermicro 数据表](https://www.supermicro.com/datasheet/Datasheet_Supermicro_NVIDIA_AI_Factories_HGX_B300.pdf)。

<div style="overflow-x:auto" markdown="1">

| 部署 | KV 可用（GiB） | 可存 token | 4096 token 请求数 | 8192 token 请求数 |
| --- | --- | --- | --- | --- |
| 8B，1 × H100，BF16 | 55.6 | 45.6 万 | 111 | 55 |
| 70B，4 × H100，BF16 | 151.6 | 49.7 万 | 121 | 60 |
| 70B，4 × H100，FP8 权重 | 216.8 | 71.1 万 | 173 | 86 |
| 70B，1 × B300，BF16 | 133.8 | 43.9 万 | 107 | 53 |
| 70B，1 × B300，FP8 权重 | 199.0 | 65.2 万 | 159 | 79 |

</div>

部署后要用日志核对。vLLM 启动时会打印 `GPU KV cache size: … tokens` 和 `Maximum concurrency for … tokens per request`（[官方说明](https://docs.vllm.ai/en/stable/serving/parallelism_scaling/)）。差距超过两成，就回头检查假设。

### 分页：为什么不浪费

早期做法是按最大长度给每个请求预留一整块连续显存，大部分空着。PagedAttention 借用操作系统的分页思路，把 KV 切成小块，用到再分配。论文报告 KV 浪费接近零，在相同延迟下吞吐是当时系统的 2 到 4 倍（[vLLM 论文](https://arxiv.org/abs/2309.06180)，2023）。

### 前缀复用

两个请求开头相同，这一段的 KV 就能共用，prefill 直接跳过。vLLM 给每个写满的块算哈希，内容包括前面所有块和本块的 token，默认算法是 `sha256`。由此得到三条实用规则：

1. **固定内容放前面：** 系统提示、工具定义和文档在前，时间戳、用户名和问题在后。开头差一个字，后面全部失效。
2. **只有写满的块能复用：** 很短的公共前缀没有收益。
3. **多租户要隔离：** 命中缓存会更快，别人可以借此猜测内容。vLLM 支持在请求里带 `cache_salt`，只有盐相同的请求才能共用。

SGLang 用基数树管理同一件事，称为 RadixAttention（[SGLang 论文](https://arxiv.org/abs/2312.07104)）。

### 不够用时按这个顺序处理

<div style="overflow-x:auto" markdown="1">

| 顺序 | 做法 | 代价 |
| --- | --- | --- |
| 1 | 检查 `--max-model-len` 和输出上限是否远超业务需要 | 超长请求被拒绝 |
| 2 | 整理提示词，提高前缀命中 | 要改应用 |
| 3 | 权重改用 FP8 | 要做精度回归 |
| 4 | KV 改用 FP8（`--kv-cache-dtype fp8`），KV 约减半 | 要做精度回归，官方建议用校准数据集 |
| 5 | 卸载到 CPU 内存或 SSD | 取回要时间，适合多轮对话和长公共前缀 |
| 6 | 加卡，或拆成更多实例 | 成本 |

</div>

依据：vLLM 的 [KV 量化](https://docs.vllm.ai/en/latest/features/quantization/quantized_kvcache/)、[KV 卸载](https://docs.vllm.ai/en/stable/features/kv_offloading_usage/) 和 [前缀缓存](https://docs.vllm.ai/en/stable/features/automatic_prefix_caching/) 文档。排序是本手册按改动成本给出的建议。

**练习：** 8B 模型，单张 H100，平均每请求 6000 token，要求 100 并发，够吗？（答案：需要 60 万 token，上表只有 45.6 万，不够。按上表估算，KV 改 FP8 后约 91 万，够。）

## 第 4 章 推理调度 {#ch4}

**学完能做什么：** 解释清楚为什么加大批量会让尾延迟变坏，并为自己的 SLO 选出批量预算。

### 一步一调度

早期服务把一批请求凑齐再一起跑，先完成的要等最慢的，新来的要等整批结束。Orca 提出按迭代调度：每做完一步就重新组批，完成的立刻退出，等待的随时加入。论文在 GPT-3 175B 上报告，相同延迟下比 FasterTransformer 高 36.9 倍吞吐（[OSDI 2022](https://www.usenix.org/conference/osdi22/presentation/yu)）。这就是现在所说的连续批处理，vLLM 和 SGLang 都这么做。

### 分块 prefill

连续批处理还剩一个麻烦：一个长 prompt 的 prefill 会占住一整步，这一步里所有正在 decode 的请求都卡住，用户看到吐字卡顿。Sarathi-Serve 的办法是把 prefill 切成大小相近的块，和 decode 混在同一步里跑（[arXiv 2403.02310](https://arxiv.org/abs/2403.02310)）。

vLLM 默认开启分块 prefill，并且先排 decode，再用剩下的 token 预算排 prefill。关键参数是 `--max-num-batched-tokens`，即一步最多处理多少 token。

### 用模拟器看三种调度

下面是本手册自带的模拟器结果，不是硬件实测：步耗时按「固定开销 + 每个 prefill token 的开销 + 每个 decode 请求的开销」计算，1500 个请求泊松到达，平均输入 1568、输出 199 个 token，一成是 8000 token 的长请求。代码在文末「[动手实验代码](#labs)」。

<div style="overflow-x:auto" markdown="1">

| 调度方式 | 吞吐（token/s） | TTFT p50（毫秒） | 卡顿最久（毫秒） | 达标率 |
| --- | --- | --- | --- | --- |
| 整批进整批出 | 1132 | 4070 | 4513 | 0.1% |
| 连续批处理，prefill 优先 | 1154 | 79 | 3852 | 97.3% |
| 连续批处理，分块混合 | 1154 | 83 | 109 | 97.3% |

</div>

三者吞吐几乎一样，差别全在延迟。prefill 优先已经把 TTFT 压到 79 毫秒，但一个 8000 token 的长请求进来时，正在吐字的用户会卡住将近 4 秒。分块之后，最久的一次卡顿降到 109 毫秒，正好是一块 2048 token 的处理时间。

### 预算怎么选

预算就是一次卡顿的上限，也是 prefill 的推进速度。同一组模拟里：

<div style="overflow-x:auto" markdown="1">

| 预算（token） | TTFT p99（毫秒） | 卡顿最久（毫秒） |
| --- | --- | --- |
| 512 | 1542 | 32 |
| 1024 | 1208 | 58 |
| 2048 | 1123 | 109 |
| 4096 | 1109 | 211 |

</div>

预算翻倍，卡顿上限跟着翻倍，TTFT 的改善却越来越小。先定下能接受的卡顿上限，再按它选预算，比反过来调容易得多。vLLM 官方文档给的经验是：追求 ITL 用 2048 左右，追求吞吐用 8192 以上（[优化与调优](https://docs.vllm.ai/en/stable/configuration/optimization/)）。

### 两个引擎的默认值

默认值随显存容量变化，下面取自 0.36.0 与 1.0.1 的源码。

<div style="overflow-x:auto" markdown="1">

| 显存 | vLLM 批 token 上限（API 服务） | SGLang 分块大小 |
| --- | --- | --- |
| 小于 20 GiB | 2048 | 2048 |
| 20 到 60 GiB | 2048 | 4096 |
| 60 到 160 GiB | 8192 | 8192 |
| 160 GiB 以上 | 16384 | 16384 |

</div>

vLLM 的并发上限 `--max-num-seqs` 在 70 GiB 以上的卡默认 1024，其余 256；A100 被单独排除在大默认值之外。SGLang 用 `--max-running-requests` 控制同一件事，默认由显存和 CUDA graph 的 `max_bs` 推出。两边的排队策略默认都是先到先服务，vLLM 还支持 `--scheduling-policy priority`。

### 显存不够时会发生什么

KV 装不下时，vLLM 会抢占正在跑的请求：释放它的 KV，放回等待队列，之后重算。V1 的默认抢占方式是重算而不是换出到内存。日志里出现 `is preempted by PreemptionMode.RECOMPUTE` 就是这件事，频繁出现说明 KV 太紧。SGLang 对应的现象叫 retract，官方建议把 `--schedule-conservativeness` 调到 1.3 左右，让调度更保守（[调参文档](https://docs.sglang.io/docs/advanced_features/hyperparameter_tuning.md)）。

### 吞吐不等于有用

![模拟器结果：超过 8 请求/秒后，达标吞吐从 5.7 跌到 0](/assets/2026-12-29/llm-inference-goodput.svg)

同一组模拟里，到达率从 2 涨到 16，token 吞吐从 388 一路涨到 1974 就不动了，看上去系统越忙越划算。但达标的请求数在 8 请求/秒见顶，到 12 就几乎归零：机器满负荷在产出没人要的 token。

这就是 goodput 这个词的用处，它只统计满足 SLO 的那部分吞吐。压测时同时看这两个数，才知道容量上限在哪（[DistServe 论文](https://arxiv.org/abs/2401.09670) 对此有系统讨论）。

**练习：** 你的 SLO 是 TTFT 2 秒、TPOT 50 毫秒。用上面的方法画出自己服务的 goodput 曲线，找到拐点，再把线上限流阈值设在拐点之前。

## 第 5 章 PD 分离 {#ch5}

**学完能做什么：** 判断自己的集群该不该拆 PD，并算出拆了以后网络要多宽。

![prefill 和 decode 拆到不同实例，各自定规格](/assets/2026-12-29/llm-inference-pd-disaggregation.svg)

### 为什么要拆

第 2 章的结论是 prefill 吃算力、decode 吃带宽。混在一个实例里，并行策略、批大小和显存分配只能按一套配，两边都不是最优。拆开之后，P 和 D 可以各自选并行度和批量，互不干扰。

SGLang 文档补了一个在 DP attention 下更明显的理由：一个 worker 的 prefill 会拖慢另一个 worker 的 decode（[PD 文档](https://docs.sglang.io/docs/advanced_features/pd_disaggregation.md)）。

### 它不提高吞吐

vLLM 文档写得很直：分离式 prefill 不提高吞吐，它的价值是让 TTFT 和 ITL 能分开调，并控制尾部 ITL，且该功能仍标为实验性（[分离式 prefill](https://docs.vllm.ai/en/stable/features/disagg_prefill/)）。学术结果里的大倍数说的是另一件事：在固定 SLO 下能接多少请求。DistServe 报告同样 SLO 下多服务 7.4 倍请求，或满足严 12.6 倍的 SLO；Mooncake 报告真实负载下多处理 75% 的请求（[DistServe](https://arxiv.org/abs/2401.09670)、[Mooncake](https://arxiv.org/abs/2407.00079)）。

所以评估 PD 时，比的不是 token/s，而是达标吞吐。

### 网络要多宽

P 算完的 KV 要送给 D。用第 3 章的公式算一下，下表是 8192 token 的请求，BF16 的 KV，计算值：

<div style="overflow-x:auto" markdown="1">

| 模型 | 单请求 KV | 400 Gb/s 耗时 | 10 请求/秒所需 |
| --- | --- | --- | --- |
| Llama 3 8B | 1.07 GB | 21.5 毫秒 | 86 Gb/s |
| Llama 3 70B | 2.68 GB | 53.7 毫秒 | 215 Gb/s |

</div>

这是裸带宽下限，不含协议开销和建连。两个结论：没有 RDMA 的环境不要拆；用 MLA 或 FP8 KV 的模型传输量小很多，更适合拆。

### 怎么起

两边的形状很像：启两组实例，前面放一个代理或路由。

vLLM 用 `--kv-transfer-config` 指定连接器和角色，官方示例是两张卡各跑一个实例，再起一个代理（未实测，来自 [NIXL 使用指南](https://docs.vllm.ai/en/stable/features/nixl_connector_usage/)）：

```bash
# 第一张卡做 prefill
CUDA_VISIBLE_DEVICES=0 UCX_NET_DEVICES=all VLLM_NIXL_SIDE_CHANNEL_PORT=5600 \
  vllm serve Qwen/Qwen3-0.6B --port 8100 --enforce-eager \
  --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_producer","kv_load_failure_policy":"fail"}'

# 第二张卡做 decode
CUDA_VISIBLE_DEVICES=1 UCX_NET_DEVICES=all VLLM_NIXL_SIDE_CHANNEL_PORT=5601 \
  vllm serve Qwen/Qwen3-0.6B --port 8200 --enforce-eager \
  --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_consumer","kv_load_failure_policy":"fail"}'
```

SGLang 把角色做成了启动参数，传输后端默认 mooncake（未实测，来自 PD 文档）：

```bash
sglang serve --model-path meta-llama/Llama-3.1-8B-Instruct \
  --disaggregation-mode prefill --port 30000 --disaggregation-ib-device mlx5_roce0

sglang serve --model-path meta-llama/Llama-3.1-8B-Instruct \
  --disaggregation-mode decode --port 30001 --base-gpu-id 1 --disaggregation-ib-device mlx5_roce0

sgl-router --model-id meta-llama/Llama-3.1-8B-Instruct --no-tokenizer \
  --worker-urls http://127.0.0.1:30000 http://127.0.0.1:30001 --host 0.0.0.0 --port 8000
```

### 什么时候不该拆

- 没有 RDMA，或网络达不到上面算出的带宽。
- 输入短。prefill 本来就快，拆完多出一次传输，反而慢。
- 卡少。拆成两组后每组都很小，调度空间反而变窄。
- 团队没有人能排查 RDMA 和连接器问题。先把分块 prefill 调好，往往已经够。

**练习：** 你的集群是 200 Gb/s RoCE，跑 70B、平均 8000 token 输入。按上表，每秒最多能送多少个请求的 KV？（答案：上表里 70B 要做到 10 请求/秒需要 215 Gb/s，所以 200 Gb/s 大约只够 9 个，还没扣协议开销。超过这个速度，网络就是新瓶颈。）

# 第二部分 工具 {#part2}

## 第 6 章 环境准备 {#ch6}

**学完能做什么：** 把一台裸机器装成能跑推理的机器，并在出问题时分清是环境问题还是服务问题。

### 版本是一条链

推理框架、PyTorch、CUDA 和驱动是绑在一起的。下表读自两个包自带的依赖声明，不是网上的二手说法：

<div style="overflow-x:auto" markdown="1">

|  | vLLM 0.36.0 | SGLang 1.0.1 |
| --- | --- | --- |
| PyTorch | 2.14.0 | 2.15.0 |
| transformers | 5.18 到 5.28 之间 | 5.19.0 |
| FlashInfer | 0.7.6.post1 | 0.7.7 |
| xgrammar | 0.2.9 | 0.2.9 |

</div>

两者的 PyTorch 不同，所以要装在两个虚拟环境里。装在一起会有一方被覆盖，出问题时很难查。

### 装 vLLM

```bash
uv pip install vllm --torch-backend=auto
vllm download-kernels
```

`vllm download-kernels` 装的是 FlashInfer 预编译 kernel。不装也能跑，但启动时会现场编译，官方说明在 Hopper 及更新的卡上可能多花几分钟，Blackwell 尤其明显。每次升级后要重新跑一遍。

容器是更稳的起法（未实测，来自安装文档）：

```bash
docker run --runtime nvidia --gpus all \
    -v ~/.cache/huggingface:/root/.cache/huggingface \
    --env "HF_TOKEN=$HF_TOKEN" \
    -p 8000:8000 \
    --ipc=host \
    vllm/vllm-openai:latest \
    --model Qwen/Qwen3-0.6B
```

`--ipc=host` 不能省，否则共享内存太小，多进程通信会报错。用 GPUDirect RDMA 时还要加 `--shm-size=16G` 和 `IPC_LOCK` 权限。

### 装 SGLang

```bash
uv pip install --prerelease=allow sglang
```

官方安装文档给的就是这条，不钉版本；写本书时它解析到的是 1.0.1，和版本基线一致。官方镜像是 `lmsysorg/sglang:latest`。PyPI 包要求 CUDA 13 驱动和 CUDA toolkit 13.0 以上，镜像只要求驱动。从 0.5 升上来的人要注意：1.0 把废弃参数全部删了，用了就启动失败并提示替代品；管理类接口改用 `--admin-api-key`，原来的 `--api-key` 不再放行（[1.0 发布说明](https://www.lmsys.org/blog/2026-12-04-sglang-v1)）。

### CPU 和内存别给少

vLLM 是多进程架构：N 张卡至少有 1 个 API 进程、 1 个引擎进程和 N 个 worker，共 2 + N 个。官方警告过：物理核数少于进程数会明显拖慢吞吐和延迟，引擎进程跑的是忙等循环，最怕抢 CPU。GPU 利用率上不去时，先查 CPU 是不是被挤满了。

### 装完先跑这几条

1. `nvidia-smi`：卡数、显存、驱动版本、是不是有残留进程占着显存。
2. `nvidia-smi topo -m`：卡间是 NVLink 还是 PCIe，直接决定 TP 能不能开大。
3. 起一个小模型，`curl localhost:8000/health` 返回 200。
4. `curl localhost:8000/metrics | head`：指标端点通了，后面的压测和监控才有落点。

vLLM 还有一个 `/health_generate`：它不只看进程活着，还检查每个引擎 rank 现在能不能跑模型，返回 503 时会带原因，比如 `engine_dead`、`sleeping`、`probe_timeout`。做 Kubernetes 探针时，官方建议就绪探针用 `/health_generate`，存活探针用 `/health`，因为前者在权重同步时会返回 503，当成存活探针会被白白重启。

### 常见的环境坑

<div style="overflow-x:auto" markdown="1">

| 现象 | 常见原因 |
| --- | --- |
| 导入时找不到 `libcudart.so.<版本>` | 装成了另一个 CUDA 大版本的轮子 |
| 多卡启动卡死在 NCCL 初始化 | 缺 `IPC_LOCK` 权限，或 `/dev/shm` 没挂载 |
| 启动很慢，每次都慢 | kernel 没预装，每次现场编译 |
| 显存明明够却 OOM | 同卡有别的进程；或显存比例设得太满 |

</div>

**交付物：** 一份写清版本、启动命令和四条检查结果的环境说明，让别人能照着复现。

## 第 7 章 vLLM {#ch7}

**学完能做什么：** 独立部署一个 vLLM 服务，读懂启动日志，并知道每个关键参数改的是什么。

> ℹ️ 本章的命令都用 vLLM 0.36.0 自带的命令行解析器验证过参数名，但没有在 GPU 上实际运行。默认值读自 0.36.0 的源码。

### 跑起来

```bash
vllm serve Qwen/Qwen3-8B \
  --max-model-len 16384 \
  --max-num-seqs 256 \
  --max-num-batched-tokens 8192 \
  --port 8000
```

接口是 OpenAI 兼容的，`/v1/completions` 和 `/v1/chat/completions` 直接能用。

### 进程长什么样

N 张卡、DP 为数据并行度、A 为 API 进程数时：

<div style="overflow-x:auto" markdown="1">

| 进程 | 个数 | 职责 |
| --- | --- | --- |
| API 服务 | A（默认等于 DP） | HTTP、分词、多模态输入处理 |
| 引擎核心 | DP（默认 1） | 调度和 KV 管理 |
| GPU worker | N | 前向计算 |
| DP 协调器 | DP > 1 时为 1 | 跨 rank 负载均衡 |

</div>

调度器跑在引擎核心进程里。它按 token 预算工作，没有分开的 prefill 和 decode 阶段：每一步把 `max_num_batched_tokens` 的预算洒在正在跑的和等待的请求上，分块 prefill、前缀缓存和投机解码全在这一个循环里完成。

### 必记的几个参数

<div style="overflow-x:auto" markdown="1">

| 参数 | 默认 | 改它影响什么 |
| --- | --- | --- |
| `--max-model-len` | 模型配置值 | 单请求最长，调小只是让服务能启动，不增加 KV |
| `--max-num-batched-tokens` | 见第 4 章 | 一步的 token 预算，越大 TTFT 越好、卡顿越久 |
| `--max-num-seqs` | 1024 或 256 | 并发上限，也决定 CUDA graph 捕获规模 |
| `--gpu-memory-utilization` | CUDA 上 1.0 | 显存上限，调低就是把 KV 的地盘让出去 |
| `--kv-cache-dtype` | `auto` | 改 `fp8` 约减半 KV，需做精度回归 |

</div>

`--gpu-memory-utilization` 在 0.36.0 里有一个容易踩空的变化。CUDA 和 ROCm 上默认开启可扩展 KV，vLLM 在 CUDA graph 捕获和热身之后按实际剩余显存来定 KV 大小，所以默认值是 1.0，官方建议不要动；其他平台或回退到估算模式时默认 0.92。只有当同卡上还有别的进程、统一内存设备、权重热更新或连接器自己要显存时，才要调到 1.0 以下。

### 启动日志要读三行

1. `GPU KV cache size: … tokens`：和第 3 章算的数对一下。
2. `Maximum concurrency for … tokens per request: …x`：按最大长度估的并发上限。
3. 后端选择表：哪个 attention 后端、哪个线性层 kernel、哪个 MoE kernel，每行带层数和模块名。换了量化格式或换了卡之后，这张表是最快的确认方式。

### 要盯的指标

`/metrics` 暗含了整个调优思路：

<div style="overflow-x:auto" markdown="1">

| 指标 | 看什么 |
| --- | --- |
| `vllm:num_requests_running` 和 `_waiting` | 排队深度，等的持续涨就是过载 |
| `vllm:kv_cache_usage_perc` | KV 占用，长期贴顶就要被抢占 |
| `vllm:num_preemptions` | 抢占次数，持续增长说明 KV 不够 |
| `vllm:prefix_cache_queries` 和 `_hits` | 前缀命中率，改提示词后看这两个 |
| `vllm:time_to_first_token_seconds` | TTFT 分布，和客户端测的对照 |

</div>

默认桶边界最小是 0.3 秒，如果 SLO 在百毫秒级，用 `--custom-histogram-buckets` 换成自己的边界，否则百分位数没有分辨率。

### 显存不够时的正确顺序

官方故障排查文档给的是：先确认 `--gpu-memory-utilization` 没被调低；再把 `--max-model-len` 降到业务真正需要的长度，或直接用 `--max-model-len auto` 让它按显存选最大可行值。这里有个常见误解：调小最大长度并不会给 KV 增加显存，它只是降低了单请求的需求，让服务能启动。

**练习：** 用一张卡跑一个小模型，把 `--max-num-batched-tokens` 从 1024 改到 8192，记录启动日志里的 KV 容量和压测出的 TTFT、ITL，解释变化。

## 第 8 章 SGLang {#ch8}

**学完能做什么：** 部署一个 SGLang 服务，读懂它的运行日志，并知道它和 vLLM 的参数怎么对应。

> ℹ️ 本章的参数名和默认值读自 SGLang 1.0.1 的源码，命令来自官方文档，均未在 GPU 上实测。

### RadixAttention

SGLang 把缓存下来的前缀组织成一棵基数树，新请求进来时沿树匹配最长公共前缀，匹上的部分直接复用。论文报告在当时的对比中吞吐最多提高到 6.4 倍（[arXiv 2312.07104](https://arxiv.org/abs/2312.07104)）。效果取决于负载：多轮对话和共享系统提示词的场景最明显，全是不相关短问的场景几乎没有。

### 跑起来

```bash
sglang serve --model-path Qwen/Qwen3-8B --tp 2 --port 30000
```

默认端口是 30000。注意 `--enable-metrics` 默认关闭，要接 Prometheus 必须显式打开；`--enable-cache-report` 打开后，每个响应的 `usage` 里会带命中的缓存 token 数，调提示词时很好用。

### 和 vLLM 的参数对应

<div style="overflow-x:auto" markdown="1">

| 做的事 | vLLM | SGLang |
| --- | --- | --- |
| 一步的 token 预算 | `--max-num-batched-tokens` | `--chunked-prefill-size` |
| 并发上限 | `--max-num-seqs` | `--max-running-requests` |
| 显存占比 | `--gpu-memory-utilization` | `--mem-fraction-static` |
| 关前缀缓存 | `--no-enable-prefix-caching` | `--disable-radix-cache` |
| 张量并行 | `--tensor-parallel-size` | `--tp-size` |

</div>

两者的显存参数含义不同。SGLang 的 `--mem-fraction-static` 指的是「权重加 KV 池」占显存的比例，其余留给激活和 CUDA graph；不填时由分块大小和 graph 规模推导。把 vLLM 的值原样搬过来会出问题。

### 读运行日志

decode 批的日志行里有几个字段值得盯，官方调参文档给了健康范围：

<div style="overflow-x:auto" markdown="1">

| 字段 | 含义 | 官方给的参考 |
| --- | --- | --- |
| `#running-req` | 正在跑的请求数 | — |
| `token usage` | KV 占用比例 | 0.9 以上算好 |
| `#queue-req` | 等待请求数 | 100 到 2000 算健康 |
| `gen throughput` | 生成吞吐 | — |
| `available_gpu_mem` | 启动后剩余显存 | 5 到 8 GB |

</div>

`#queue-req` 长期为 0 不是好事，官方解释是客户端发得太慢，机器在空转；这时该调的是压测客户端，不是服务。

### 调度策略

`--schedule-policy` 默认 `fcfs`。官方调参文档给了两个换法：共享前缀多用 `lpm`（代价是调度开销），长短混合的负载用 `uniboost` 降尾延迟。被回退（retract）得多时，把 `--schedule-conservativeness` 从 1.0 调到 1.3 左右；堆了请求但 `token usage` 上不去时，调到 0.3 左右。

### 分层缓存

`--enable-hierarchical-cache` 把前缀缓存扩到主机内存（L2）与外部存储（L3）。官方最佳实践给的起点是 `--page-size 64`、`--hicache-ratio 2`（主机池为显存池的两倍），写策略默认 `write_through`，存储后端默认没有，需要 `--hicache-storage-backend` 显式指定。

### 从 0.5 升到 1.0 要改的

1.0 不再默默忽略废弃参数，而是直接启动失败。常见的几个（来自 1.0.0 发布说明）：

<div style="overflow-x:auto" markdown="1">

| 旧写法 | 新写法 |
| --- | --- |
| `--disable-cuda-graph` | `--disable-decode-cuda-graph` 加 `--disable-prefill-cuda-graph` |
| `--dp-size N --enable-dp-attention` | `--attn-dp-size N` |
| `sgl-model-gateway` | `sgl-router` |
| `--api-key` 用于管理接口 | `--admin-api-key` |

</div>

**练习：** 用同一个模型、同一份数据集，在两个引擎上各跑一次基线，对照启动日志里的 KV 容量和压测的 TTFT、TPOT。数字不同时，先找是哪个默认值不一样，再下结论。

## 第 9 章 PD 分离与多实例部署 {#ch9}

**学完能做什么：** 把第 5 章的思路落成一套多实例部署，并知道哪些件是自己要做的。

> ℹ️ 本章全部未实测，命令和默认值来自官方文档与源码。

### 连接器是怎么分工的

vLLM 把 KV 传输做成可插拔的连接器，文档里列了九类。常用的几个：

<div style="overflow-x:auto" markdown="1">

| 连接器 | 用在哪 |
| --- | --- |
| `NixlConnector` | 生产 PD，全异步收发，支持多种传输后端 |
| `MooncakeConnector` | 生产 PD，RDMA 零拷贝 |
| `LMCacheConnectorV1` | 带多级缓存的 KV 复用 |
| `OffloadingConnector` | 不拆 PD，只把 KV 卸到 CPU 或文件 |
| `MultiConnector` | 把上面几个组合起来 |

</div>

两边必须用同一个连接器名，协议不互通。文档明确写着：混用会让请求失败，而不是传出一堆没人认得的字节。

### 一个最小 PD 部署有哪几件

1. 一组 P 实例和一组 D 实例，各自的并行度和批量参数。
2. 一个代理或路由，负责先发 P 再发 D，并把 P 返回的传输参数带给 D。
3. 一条 RDMA 通路，带宽按第 5 章的表估算。
4. 监控：两组实例的队列深度要分开看，否则不知道是 P 不够还是 D 不够。

vLLM 仓库自带了用于测试的代理脚本；生产环境一般用编排层，官方文档列了 llm-d、NVIDIA Dynamo 等项目。SGLang 用自带的 `sgl-router`。

### 路由策略

sgl-router 的 `--policy` 有四种：`cache_aware`、`round_robin`、`random`、`power_of_two`。官方在多数场景推荐 `cache_aware`，它把缓存局部性和负载均衡摆在一起；没有副本命中前缀时回退到 `power_of_two`。

路由到持有前缀的副本，是多实例部署里性价比最高的一步：它不改引擎，只改请求落在哪里。轮询负载均衡会把同一个会话的轮次打散到不同副本，每轮都重算前缀。

### 多轮对话的优化

vLLM 的 NIXL 连接器支持双向传输：D 上已经有上一轮生成的 KV，下一轮让 P 从 D 拉过来，只算新增的 token。需要一个记录会话的代理，并且两边都要开 `bidirectional_kv_xfer`，且 P 和 D 的流水线并行度都得是 1。

### 传坏了怎么办

KV 在网上走，就有传错的可能。vLLM 支持在传输配置里开 `enable_kv_checksum`：生产方算校验和，消费方校对，不匹配时按 `kv_load_failure_policy` 处理，可选直接失败或重算。两边都要开。上线初期建议开着，稳定之后再衡量开销。

### 没有 RDMA 时的替代路

不拆 PD，改用 KV 卸载：`OffloadingConnector` 把写满的 KV 块卸到主机内存（可再加文件层），命中时再拉回 GPU。它扩的是前缀缓存的容量，对多轮对话和长共享前缀特别有用，且只涉及单机，运维复杂度远低于 PD。SGLang 这边对应的是分层缓存。

**交付物：** 一张部署图，标清实例数、每组的并行度、网络带宽和路由策略，并写明每一项的依据。

## 第 10 章 引擎怎么选 {#ch10}

**学完能做什么：** 用自己的数据做出选型决定，而不是拿别人的榜单当结论。

### 先说清楚一件事

本手册没有 GPU 环境，所以不给任何两者的性能对比数字。网上的对比榜单多数没写清版本、批量参数和数据集，换一个默认值结论就反转。唯一可靠的做法是自己跑一次，方法在第 16 章。

### 可以直接比的是这些

<div style="overflow-x:auto" markdown="1">

| 维度 | 怎么看 |
| --- | --- |
| 模型支持 | 你要上的模型在哪边支持更成熟，查官方支持列表和发布说明 |
| 功能覆盖 | PD、分层缓存、投机解码、结构化输出、多模态，哪些是你真要的 |
| 周边生态 | 路由、编排、监控是否现成 |
| 团队熟悉度 | 出事时能不能读源码定位 |
| 升级节奏 | 版本迭代快，破坏性变更多，要有人跟 |

</div>

### 一条实用建议

先精通一个。两个引擎的核心概念是一样的：分页 KV、前缀复用、连续批处理、分块 prefill、PD 分离。把一边的默认值和日志读透，换到另一边只是换参数名。反过来，两边都只会背启动命令，出事时两边都定不了位。

### 什么时候两个都要

有些团队会同时跑：一类模型在 A 上更快，另一类在 B 上更快，或者某个功能只有一边有。这成立，但成本是两套镜像、两套监控面板、两套升级流程。决定之前先把这部分运维成本算进去。

**练习：** 写一页选型备忘，列出你的模型、SLO、必须有的功能和团队现状，每一条都指向一个可验证的依据。

# 第三部分 优化 {#part3}

## 第 11 章 Kernel 优化（待补） {#ch11}

这一章暂时留空，待补。这里的 Kernel 指的是 GPU 算子层面（attention 实现、算子融合、量化算子、编译），不是操作系统内核。

待补的内容：attention 后端的选择和差异、算子融合、`torch.compile` 与编译缓存、CUDA graph 的作用和显存代价、从 trace 定位到具体算子的方法。

在补上之前，第 17 章的 profiling 部分可以先用：它解决的是「怎么看出哪个算子慢」，这是做 kernel 优化的前提。

## 第 12 章 量化 {#ch12}

**学完能做什么：** 选对量化方案，并知道哪些组合在你的卡上会静静地回退。

### 三处可以压

<div style="overflow-x:auto" markdown="1">

| 压哪里 | 省什么 | 代价 |
| --- | --- | --- |
| 权重 | 显存，腾出的地方给 KV | 精度损失；需要对应 kernel |
| 激活 | 计算量，主要利好 prefill | 更易掉点，硬件要求高 |
| KV Cache | 显存，直接换成并发 | 长上下文下精度影响更明显 |

</div>

W8A8 表示权重 8 位、激活 8 位，W4A16 表示权重 4 位、激活 16 位。读懂这个记法，文档就好查了。

### FP8 的两种格式

E4M3 有 4 位指数、3 位尾数，范围到 ±448；E5M2 有 5 位指数、2 位尾数，范围到 ±57344 但精度更低。vLLM 文档说 FP8 让模型显存需求减半，吞吐最多提升约 1.6 倍，对精度影响很小（[FP8 量化](https://docs.vllm.ai/en/stable/features/quantization/llm_compressor/fp8/)）。

### 硬件门槛

FP8 计算需要算力 8.9 以上（Ada、Hopper、Blackwell）。算力 7.5 以上（Turing、Ampere）也能跑 FP8 模型，但会走成权重只量化的 W8A16，用 Marlin kernel，省显存但不省计算。

这里有个容易被忽略的行为：当请求的激活量化 kernel 在当前设备上不可用时，vLLM **默认会静静回退**到权重只量化，W8A8 跑成 W8A16，W4A4 跑成 W4A16，只在日志里警告一次。精度不会变差，但性能和你以为的不一样。要禁止回退，设 `VLLM_STRICT_QUANT_SCHEME=1`，没有可用 kernel 时直接启动失败。

启动日志的后端选择表会列出每类层实际用的 kernel 和精度，`a=none` 就表示激活没量化。换了量化格式后先看这张表。

### KV 量化的两条路

`--kv-cache-dtype fp8` 不做校准时，所有缩放因子都是 1.0。vLLM 文档推荐的是用 llm-compressor 在校准数据集上估计缩放因子，精度更好。按注意力头的每头量化更细，但目前只在 Flash Attention 后端上可用，且依赖该校准流程。

滑动窗口层对 KV 量化更敏感，`--kv-cache-dtype-skip-layers sliding_window` 可以把它们留在原精度。

### 实用顺序

1. 先用模型作者或可信渠道发布的量化检查点，比自己量化省事。
2. 先压权重，跑一轮精度回归。
3. 显存还紧再压 KV，再跑一轮回归，重点测长上下文。
4. 每一步都重新跑基准测试。量化省下的显存要换成更大的批或更长的上下文才有意义，否则白损精度。

**练习：** 在你的卡上跑一个 FP8 检查点，从启动日志的后端表里找出激活到底是不是量化的，写下结论和依据。

## 第 13 章 投机解码 {#ch13}

**学完能做什么：** 判断投机解码在你的负载上会加速还是减速，并用指标验证。

### 原理

用一个便宜的草稿来源一次猜 k 个 token，再让大模型一次前向并行验证。接受的部分直接输出，第一个被拒的地方重采。关键在于验证是并行的，而 decode 本来就在等显存，多算几个 token 几乎不加时间。原始论文证明了输出分布不变，并在 T5-XXL 上报告相对标准 T5X 实现 2 到 3 倍的加速（[arXiv 2211.17192](https://arxiv.org/abs/2211.17192)）。

### 收益有上限

设每个草稿 token 被接受的概率是 a，一步期望输出的 token 数是：

```text
E = (1 − a^(k+1)) ÷ (1 − a)
```

<div style="overflow-x:auto" markdown="1">

| 接受率 | k=1 | k=3 | k=5 | k=8 |
| --- | --- | --- | --- | --- |
| 0.5 | 1.50 | 1.88 | 1.97 | 2.00 |
| 0.7 | 1.70 | 2.53 | 2.94 | 3.20 |
| 0.9 | 1.90 | 3.44 | 4.69 | 6.13 |

</div>

接受率 0.5 时，k 从 5 加到 8 几乎没有增益，却要多跑草稿。这解释了为什么 k 不是越大越好。

### 什么时候会变慢

上面的公式没算成本。草稿要计算，验证要多占 token 预算，草稿模型还要占显存和 KV。批已经满了的时候，GPU 不再闲着，这些成本就是净损失。vLLM 文档把这个功能定位在中低 QPS、显存带宽受限的负载上。

### 选哪种草稿

<div style="overflow-x:auto" markdown="1">

| 方法 | 特点 |
| --- | --- |
| n-gram | 从提示词里找重复片段，零额外模型，最容易试 |
| 后缀解码 | 还能匹配历史回复，同样不要草稿模型 |
| EAGLE | 模型类方法，文档标为通用场景收益高 |
| MTP | 模型自带多 token 预测头时最省事 |
| 独立草稿模型 | 灵活，但要多维护一个模型 |

</div>

文档的定性建议是：低 QPS 追延迟时模型类方法收益最大；高 QPS 时改善有限。具体数字和模型、流量、硬件都有关，必须自己测。

### 用指标验证，不要靠感觉

```bash
vllm serve $MODEL \
  --speculative-config '{"method":"ngram","num_speculative_tokens":5,"prompt_lookup_max":4}' \
  --per-request-spec-decode-metrics summary
```

开启后，响应的 `metrics.speculative_decoding` 里会带两个关键数：`mean_acceptance_length`（每步实际输出多少 token，含奖励 token，下限 1.0）和 `draft_acceptance_rate`（草稿被接受的比例）。把实测的接受率带回上面的公式，就知道 k 该设多少。该字段官方标为实验性，升级时要复查。

**练习：** 用 n-gram 方法在你的真实提示词上测一次接受率。低于 0.5 就别调 k 了，换方法或放弃。

## 第 14 章 并行与 MoE {#ch14}

**学完能做什么：** 给定模型和机器，选出一套并行切法，并说出每一步的理由。

### 四种切法

<div style="overflow-x:auto" markdown="1">

| 切法 | 切什么 | 什么时候用 |
| --- | --- | --- |
| 张量并行 TP | 每层内部的权重 | 单卡装不下，或要腾显存给 KV |
| 流水线并行 PP | 按层切 | 跨节点，或卡数除不尽，或没 NVLink |
| 数据并行 DP | 整个模型复制 | 卡够多，要扩吞吐 |
| 专家并行 EP | MoE 的专家 | MoE 模型，平衡专家负载 |

</div>

vLLM 文档的默认建议很直：能单卡就单卡；单节点装不下用 TP，并且 TP 尺寸取每节点卡数；跨节点时 PP 取节点数。

### 两个容易错的地方

**TP 不是越大越好。** 每层都要 all-reduce，卡间没有 NVLink 时（比如 L40S），官方建议改用 PP，吞吐更高、通信更少。先跑 `nvidia-smi topo -m` 看清拓扑再决定。

**卡数除不尽时用 PP。** TP 要求均分，PP 按层切，允许不均。

### MoE 的特殊之处

MoE 模型常见的做法是注意力走 DP、专家走 EP。vLLM 里 EP 的规模是自动算出来的：

```text
EP_SIZE = TP_SIZE × DP_SIZE
```

开关是 `--enable-expert-parallel`，不开时 MoE 层走张量并行。通信后端用 `--all2all-backend` 选，默认 `auto`；文档单独标出了两个场景化的选项：`deepep_high_throughput` 面向 prefill 为主的负载，`deepep_low_latency` 面向 decode 为主的负载。这正好和 PD 分离对上：P 组和 D 组可以选不同的后端。

DP 下还有一个同步代价：有任何一个 rank 在忙，其他 rank 就算没请求也要跑空转的前向，否则专家层的集合通信对不齐。所以 DP 场景下负载均衡比单实例重要得多。

### 一个容易踩的坑

`--max-num-seqs` 是每个 DP rank 的，`--max-num-queued-reqs` 和 `--max-num-queued-tokens` 是整个服务的。文档举了个例子：DP=4、每 rank 256 并发，如果排队上限也写 256，全服务才 256 个在飞请求就开始拒，而四个 rank 本来能跑 1024 个。设成大约 DP 乘以并发数再加队列深度。

**练习：** 把你现有部署的并行配置写下来，每一项都回答一个问题：换成另一种切法会怎样？答不上来的那一项，就是下一个实验。

# 第四部分 数据与排障 {#part4}

## 第 15 章 指标 {#ch15}

**学完能做什么：** 把业务诉求翻译成可测量的数，并知道哪些数不能单独看。

### 四个基本量

<div style="overflow-x:auto" markdown="1">

| 指标 | 定义 | 对应的用户感受 |
| --- | --- | --- |
| TTFT | 发出请求到收到第一个输出 | 点了之后的空白 |
| ITL | 相邻两次输出的间隔 | 吐字顺不顺 |
| TPOT | （端到端 − TTFT）÷（输出 token 数 − 1） | 平均吐字速度 |
| 吞吐 | 单位时间的 token 或请求数 | 成本 |

</div>

普通解码下，一次输出就是一个 token，ITL 和 TPOT 差不多。开了投机解码就不一样：一次输出可能带出好几个 token。ITL 只记录输出之间的间隔，不为同一次输出里的多个 token 补零间隔；TPOT 则把解码时间摊到每个 token 上。所以跟人比数字时，先对齐定义，再对齐数值。

vLLM 文档举了个例子：两个 40 毫秒的 ITL 样本，其中第二次输出带了 3 个 token，则平均 ITL 是 40 毫秒，TPOT 是（180 − 100）÷（5 − 1）= 20 毫秒。

### goodput

只统计同时满足 SLO 的请求。第 4 章的曲线已经显示过：吞吐见顶后还能涨，goodput 已经在崩。`vllm bench serve` 支持直接计算：

```bash
--goodput ttft:1000 tpot:30
```

单位是毫秒。定义来自 DistServe，vLLM 的参数说明里直接引了这篇论文。

### GPU 利用率为什么会骗人

`nvidia-smi` 里的利用率，NVML 文档的定义是「过去一个采样周期内，有一个或多个 kernel 在执行的时间占比」。它只回答「是不是有活」，不回答「干了多少活」。一个单线程的小 kernel 持续跑着，这个数就是 100%。

要知道真实忙闲，用 DCGM 的 profiling 字段：

<div style="overflow-x:auto" markdown="1">

| 字段 | ID | 含义 |
| --- | --- | --- |
| SM 活跃度 | 1002 | 至少有一个 warp 活跃的时间占比 |
| SM 占用率 | 1003 | 驻留 warp 占最大并发数的比例 |
| Tensor 活跃度 | 1004 | tensor 管线活跃的周期占比 |
| 显存带宽利用 | 1005 | 有数据进出显存的周期占比 |

</div>

```bash
dcgmi dmon -e 1001,1004,1005
```

DCGM 文档自己指出：SM 活跃度是有效利用的必要条件而非充分条件，低于 0.5 通常意味着没用好。对 decode 为主的负载，显存带宽利用比 SM 活跃度更能说明问题：第 2 章已经说过，那一段本来就在搬数据。

### 一套最小监控

客户端侧：TTFT、TPOT、ITL 的 p50 和 p99，还有错误率。服务端侧：队列深度、KV 占用、抢占次数、前缀命中率。机器侧：SM 活跃度、显存带宽利用、显存占用。三层都有，才能分清是客户端发慢了、服务在排队，还是机器真的满了。

**练习：** 把你业务的一句话要求（比如「试用起来要流畅」）写成一组带百分位数的 SLO，每一条都能用上面的命令测出来。

## 第 16 章 压测 {#ch16}

**学完能做什么：** 跑出一条别人能复现的容量曲线，而不是一个孤零零的吞吐数字。

> ℹ️ 下面的命令用 vLLM 0.36.0 的解析器验证过参数名，未在 GPU 上实跑。

### 六步

1. **固定变量。** 模型、版本、并行配置、数据集、随机种子、输入和输出长度，全记下来。
2. **先测单并发基线。** 这是延迟的下限，也是后面所有数字的参照。
3. **扫并发。** 每个点跑够请求数，记录 TTFT、TPOT、ITL 的 p50 和 p99。
4. **找拐点。** 延迟开始陡升那一点就是容量上限。
5. **用 goodput 收官。** 带上 SLO 重算一遍，得到真正能对外承诺的容量。
6. **改一个参数，重跑一遍。** 一次改两个，结果就读不出因果。

### 基线和压测命令

```bash
# 单并发基线
vllm bench serve --backend vllm --model Qwen/Qwen3-0.6B \
  --endpoint /v1/completions --dataset-name random \
  --random-input-len 1024 --random-output-len 128 \
  --max-concurrency 1 --num-prompts 30 --ignore-eos --seed 0

# 带速率和 SLO 的正式压测
vllm bench serve --backend vllm --model Qwen/Qwen3-0.6B \
  --endpoint /v1/completions --dataset-name random \
  --random-input-len 1024 --random-output-len 128 \
  --num-prompts 200 --request-rate 4 --num-warmups 5 --ignore-eos --seed 1 \
  --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,95,99 \
  --goodput ttft:1000 tpot:30 --save-result --result-dir ./results
```

`--ignore-eos` 让每个请求都吐满指定长度，否则输出长度随机，批次之间没法比。`--num-warmups` 的热身请求会带唯一的 `cache_salt`，不会把前缀缓存晒热。

### 最常见的假数据

官方文档专门警告过：对同一个服务重复跑 `vllm bench serve`，会命中上一轮留在前缀缓存里的提示词，把吞吐抬高。固定种子的随机数据集是可复现的，所以第二轮就是全命中。三个办法：换 `--seed`、重启或重置缓存、用 `vllm bench sweep serve`（它每轮之间会调缓存重置接口）。

这条对真实业务同样重要：如果线上请求有大量共享前缀，压测数据集也该有；否则测出来的容量会偏低。`--dataset-name prefix_repetition` 就是做这个的。

### 自动扫参

```bash
vllm bench sweep serve_workload \
  --serve-cmd 'vllm serve $MODEL' \
  --bench-cmd 'vllm bench serve --model $MODEL --backend vllm --endpoint /v1/completions --dataset-name random --num-prompts 100' \
  --workload-var max_concurrency \
  --num-runs 1 --output-dir ./results --experiment-name demo
```

它先跑单并发，再跑全量并发，然后在中间均匀取点，正好是上面六步的自动版。官方说明里提到 `--workload-var max_concurrency` 比按速率扫更可靠，因为它直接控制加在引擎上的压力。

### 报告该写什么

一份能被复现的报告至少包含：硬件和驱动、框架版本、完整启动命令、数据集和种子、并发或速率、各指标的 p50 和 p99、goodput、以及一句话结论。少了前四项，数字就不能跨团队比较。

**交付物：** 一张容量曲线图加一页说明，标出拐点和对应的限流阈值。

## 第 17 章 Profiling {#ch17}

**学完能做什么：** 从「慢」一路查到「哪个算子慢」，而不是停在猜。

### 先后顺序

1. **客户端指标：** 是 TTFT 慢还是 TPOT 慢？这决定了查 prefill 还是查 decode。
2. **服务端指标：** 排队深度、KV 占用、抢占次数。排队长就是容量问题，不是 kernel 问题。
3. **机器指标：** SM 活跃度和显存带宽利用。两个都低，先查 CPU 和网络。
4. **trace：** 前三步都排除了，再抓 trace。

查到第 2 步往往就有答案了。直接上来抓 trace 是最贵的起手方式。

### 怎么抓

```bash
vllm serve $MODEL --profiler-config '{"profiler":"torch","torch_profiler_dir":"./vllm_profile"}'

vllm bench serve --backend vllm --model $MODEL --endpoint /v1/completions \
  --dataset-name random --num-prompts 200 --profile
```

生成的 trace 用 <https://ui.perfetto.dev/> 打开，不用解压。每个 worker 按 rank 写自己的文件。

四件事要注意。官方文档说 profiling 面向开发者，终端用户不要在生产里开，因为会明显拖慢推理。只发少量请求，trace 会很大。停止时要等落盘，文档给的例子是约 100 个请求的 70B 模型在 H100 上约要 10 分钟。追求低开销时文档推荐 Nsight Systems，要栈和张量形状这些调试信息时用 PyTorch profiler。

### trace 里看什么

<div style="overflow-x:auto" markdown="1">

| 看到 | 通常意味着 |
| --- | --- |
| 核函数之间有大片空白 | CPU 跟不上，或在等网络 |
| 很多很短的 kernel | 批太小，或没用上 CUDA graph |
| 单个 kernel 占比极高 | 找到了热点，进一步看是哪个实现 |
| 每步都有固定开销 | 调度或同步开销，往上查主循环 |

</div>

vLLM 还有一个专门查意外同步的开关：启动前设 `VLLM_GPU_SYNC_CHECK=error`，热身之后一旦出现 GPU 和 CPU 的意外同步就报错。GPU 有空白而排队不长时，这个开关很快能定位。

### 先排除便宜的原因

找 kernel 之前，先确认不是这几件：CPU 核数少于进程数；没用上 CUDA graph（带了 `--enforce-eager`）；前缀缓存没命中；批太小；被抢占。这五条都不用看一行 kernel 代码就能排除，所以放在最前面。

**练习：** 在自己的环境里抓一次 decode 阶段的 trace，算出单步里真正在跑 kernel 的时间占比。低于一半时，先找空白的来源，别急着换 kernel。

## 第 18 章 故障排查 {#ch18}

**学完能做什么：** 碰到常见故障时，知道先看哪里、怎么验证、改什么。

### 通用流程

先问三个问题：什么时候开始的？改过什么（版本、参数、模型、流量）？是所有请求还是一部分？第二个问题最值得问清楚，因为答案往往直接指向原因。

### 启动类

<div style="overflow-x:auto" markdown="1">

| 现象 | 先查 | 常见处理 |
| --- | --- | --- |
| 说 KV 装不下一个最大长度的请求 | 启动日志的 KV 容量 | 按第 7 章的顺序：先看显存比例，再降最大长度 |
| `No available memory for the cache blocks` | 权重占了多少 | 量化权重，或加 TP |
| 启动很慢 | 是不是在编译 kernel | 跑 `vllm download-kernels`，复用编译缓存 |
| `Failed to infer device type` | 驱动和容器里的设备 | 按官方排查文档开 DEBUG 日志 |
| NCCL 初始化报未处理的系统错误 | `IPC_LOCK` 和 `/dev/shm` | 按 GPUDirect RDMA 的要求重配容器 |

</div>

### 运行类

<div style="overflow-x:auto" markdown="1">

| 现象 | 先查 | 常见处理 |
| --- | --- | --- |
| 吞吐尚可，尾延迟很差 | 最大卡顿和批 token 预算 | 调小预算，见第 4 章 |
| 延迟随时间慢慢变差 | 抢占次数和 KV 占用 | 降并发，或扩 KV |
| 吞吐低但 GPU 显示 100% | SM 活跃度和带宽利用 | 见第 15 章，利用率不等于忙 |
| 偶发超长 TTFT | 队列深度和长请求占比 | 分块 prefill，或限制最长输入 |
| 前缀命中率很低 | 提示词是不是把时间戳放在开头 | 固定内容前置，见第 3 章 |

</div>

### 质量类

升级后输出风格变了，常见原因不是模型。vLLM 从 v0.8.0 起默认采用模型作者提供的 `generation_config.json` 里的采样参数，而不是 vLLM 自己的中性默认值。用 `--generation-config vllm` 可以切回旧行为做对照。

量化后质量下降，先看启动日志的后端表确认实际跑的方案，再试有校准的检查点，最后才怀疑模型本身。

### PD 和多实例类

传输失败或校验和不匹配时，先确认两边用的是同一个连接器、同一个模型和兼容的并行配置，再查 RDMA 设备和端口。请求在 D 端一直等，通常是握手或租期问题，而不是算得慢。把 P 组和 D 组的队列指标分开看，否则分不清是谁在等。

### 升级类

SGLang 1.0 对废弃参数直接报错，这其实是好事：错误信息会告诉你换成什么。真正难查的是默认值静静变了，所以升级前后都要存一份启动日志，逐行对比。

**交付物：** 把这张表改成你自己的版本，每条加上你部署里的具体日志关键字和监控面板链接。

## 第 19 章 调优演练 {#ch19}

**学完能做什么：** 把前面所有章节串成一条可重复的工作流。

### 场景

文档问答服务，8B 模型，单张 H100。平均输入 6000 token（大量共享的文档前缀），输出 300 token。要求：TTFT p95 小于 2 秒，TPOT p95 小于 30 毫秒。问能支持多少并发。

### 第一步：纸笔估算

显存：权重 BF16 约 15 GiB，按第 3 章的表，KV 可用约 55.6 GiB，约 45.6 万 token。每个请求峰值 6300 token，则理论上约 72 个并发。

延迟：TPOT 30 毫秒的预算下，按第 2 章的表，批 64 时每步下限约 15 毫秒，还有余量；批 128 时约 25 毫秒，已经贴线且没算 attention 和调度开销。所以目标并发定在 64 左右，显存和延迟两边对得上。

### 第二步：选起始参数

TTFT 预算 2 秒，输入 6000 token，分块预算可以给到 4096；但卡顿上限会变成大约一块的处理时间，要和 TPOT 预算折中。起步配置：

```bash
vllm serve $MODEL --max-model-len 8192 --max-num-seqs 64 \
  --max-num-batched-tokens 2048 --enable-prefix-caching --port 8000
```

前缀缓存默认就是开的，这里写出来只是为了让配置自带说明。

### 第三步：测基线

单并发跑一次，得到延迟下限。然后按并发 8、16、32、64、128 扫，每次记录三个指标的 p50 和 p95，并带上 `--goodput ttft:2000 tpot:30`。注意数据集要带共享前缀，否则和真实负载对不上。

### 第四步：读数字

<div style="overflow-x:auto" markdown="1">

| 观察到 | 下一步 |
| --- | --- |
| TTFT 超标，KV 占用不高 | 调大批 token 预算 |
| TPOT 超标，并发不高 | 调小预算，或降并发上限 |
| 两者都超标，排队很长 | 到容量上限了，要限流或加卡 |
| 前缀命中率低于预期 | 回头改提示词结构 |
| 抢占次数持续增长 | KV 不够，走第 3 章的顺序 |

</div>

### 第五步：定下限流

找到 goodput 的拐点，把线上限流设在它之前。vLLM 有两个服务级别的闸门：`--max-num-queued-reqs` 和 `--max-num-queued-tokens`，超过时返回 503 让客户端重试别的实例。文档给了一个好用的估算式：把 token 闸门设成目标 TTFT 乘以 prefill 吞吐，就是「排到我时已经超时」的那条线。

不限流的服务在过载时会把所有人的体验一起拖垮，这正是第 4 章那张图的形状。

### 第六步：再找一轮收益

显存还紧就试 KV 量化；共享前缀多就试卸载或分层缓存；低峰时段延迟敏感就试投机解码；TTFT 和 TPOT 的要求实在打架再考虑 PD 分离。每次只改一个，每次重跑第三步。

**交付物：** 一份调优记录：每行是一次改动、一个假设、一组数字和一句结论。这份记录比最终参数更值钱。

# 第五部分 成长 {#part5}

## 第 20 章 学习路线 {#ch20}

**学完能做什么：** 知道下一步该做什么，以及怎么判断自己是不是真的过关了。

![学习路线的四个阶段：跑通、读懂、会调、能改，每段都有练习、交付物和自测](/assets/2026-12-29/llm-inference-learning-path.svg)

### 阶段 1 · 跑通

目标是手感，不是理解。起一个小模型的服务，读一遍启动日志，跑一次 `vllm bench serve`，把 TTFT、TPOT、ITL 的 p50 和 p99 记下来。这一步不要跳：后面所有概念都要挂在你亲眼见过的数字上。

### 阶段 2 · 读懂

目标是能解释现象。手算一遍 KV 显存，和启动日志对账；把批大小从 1 推到满，解释吞吐为什么先快后慢；把批 token 预算调两次，解释 TTFT 和卡顿为什么反向动。解释不了的地方，就是该回去读的章节。

### 阶段 3 · 会调

目标是能对外承诺容量。按第 16 章的六步跑完整一轮，画出 goodput 曲线，定下限流阈值。到这一步，你给出的数字才是别人能照着做容量规划的。

### 阶段 4 · 能改

目标是能动源码层面的东西。抓 trace，找热点，读引擎源码里对应的那段，提一个有数字支撑的改动。到这一步，读源码比读文档快。

### 怎么判断该不该进下一阶段

看交付物，不看时间。每个阶段的交付物都要能拿给同事看懂，并且每一个数字都能说出来源。做不到这两条，就是还没过。

### 一个常见的弯路

从论文开始学。论文讲的是为什么，但在没有见过真实数字之前，那些「为什么」是悬空的。先跑、再算、最后读论文，效率高得多。

## 第 21 章 岗位能力清单 {#ch21}

**怎么用：** 勾一遍，没勾上的就是下个月的学习清单。每一条都要能举出你自己做过的例子，只是知道这个词不算。

### 基础

- [ ] 能说清 prefill 和 decode 的瓶颈差别，并举出数字
- [ ] 能手算一个模型的 KV 显存和并发上限
- [ ] 能解释分页和前缀复用各解决什么问题
- [ ] 能区分 ITL 和 TPOT，并知道什么时候两者不等
- [ ] 能说出 GPU 利用率为什么不能单独作数

### 实践

- [ ] 能独立部署 vLLM 或 SGLang，并读懂启动日志
- [ ] 能跑一轮可复现的压测，并解释每一个参数为什么这么设
- [ ] 能根据 SLO 选出批 token 预算和并发上限
- [ ] 能定位一次抢占，并给出两种解决方案
- [ ] 能把一个模糊的「慢」拆成可测量的问题

### 深入

- [ ] 能判断该不该上 PD 分离，并算出带宽需求
- [ ] 能评估量化方案，并知道哪些组合会静静回退
- [ ] 能用接受率判断投机解码是否值得开
- [ ] 能根据拓扑选并行策略，并解释通信代价
- [ ] 能抓 trace 并定位到具体算子

### 协作

- [ ] 能写出别人能复现的压测报告
- [ ] 能在升级前列出风险点，并做好回滚准备
- [ ] 能把容量结论翻译成业务能听懂的话

最后一组容易被忽略。推理服务很少是一个人的事，能把数字说清楚的人，比只会调参的人走得远。

## 第 22 章 延伸阅读 {#ch22}

**怎么用：** 按需查，不要从头读到尾。每条后面注明了什么时候读它。

### 论文

- [PagedAttention 与 vLLM](https://arxiv.org/abs/2309.06180)：想明白分页怎么来的时读。
- [Orca](https://www.usenix.org/conference/osdi22/presentation/yu)：想明白连续批处理为什么是转折点时读。
- [Sarathi-Serve](https://arxiv.org/abs/2403.02310)：调分块 prefill 预算之前读。
- [DistServe](https://arxiv.org/abs/2401.09670)：考虑 PD 分离和 goodput 时读。
- [Mooncake](https://arxiv.org/abs/2407.00079)：做大规模 KV 缓存和调度时读。
- [SGLang](https://arxiv.org/abs/2312.07104)：想了解 RadixAttention 时读。
- [投机解码](https://arxiv.org/abs/2211.17192)：想知道为什么输出分布不变时读。

### 官方文档

- [vLLM 优化与调优](https://docs.vllm.ai/en/stable/configuration/optimization/)：调参前先读这一页。
- [vLLM 故障排查](https://docs.vllm.ai/en/stable/usage/troubleshooting/)：出问题时第一站。
- [vLLM 压测 CLI](https://docs.vllm.ai/en/stable/benchmarking/cli/) 和 [参数扫描](https://docs.vllm.ai/en/stable/benchmarking/sweeps/)。
- [vLLM 生产指标](https://docs.vllm.ai/en/stable/usage/metrics/)：配监控时查。
- [vLLM 分离式 prefill](https://docs.vllm.ai/en/stable/features/disagg_prefill/) 和 [NIXL 指南](https://docs.vllm.ai/en/stable/features/nixl_connector_usage/)。
- [SGLang PD 文档](https://docs.sglang.io/docs/advanced_features/pd_disaggregation.md) 和 [调参文档](https://docs.sglang.io/docs/advanced_features/hyperparameter_tuning.md)。
- [SGLang 1.0 发布说明](https://www.lmsys.org/blog/2026-12-04-sglang-v1)：升级前必读。
- [NVIDIA DCGM profiling 指标](https://docs.nvidia.com/datacenter/dcgm/latest/learn/modules/profiling.html)：配 GPU 监控时查。

### 源码入口

文档会滞后，源码不会。几个值得记住的位置（路径对应 vLLM 0.36.0）：

<div style="overflow-x:auto" markdown="1">

| 想查 | 看哪里 |
| --- | --- |
| 调度逻辑 | `vllm/v1/core/sched/scheduler.py` |
| KV 块管理 | `vllm/v1/core/kv_cache_manager.py` |
| 调度参数和默认值 | `vllm/config/scheduler.py` |
| 缓存参数和默认值 | `vllm/config/cache.py` |
| 默认值怎么随显存变 | `vllm/engine/arg_utils.py` |
| KV 连接器 | `vllm/distributed/kv_transfer/` |

</div>

SGLang 这边，参数定义在 `sglang/srt/arg_groups/fields/`，默认值推导在 `sglang/srt/arg_groups/memory_hook.py`，调度在 `sglang/srt/managers/scheduler.py`。

一个实用习惯：下载源码包（`pip download --no-deps`）而不是只看网页，这样看到的是你装的那个版本的代码。本手册的默认值就是这么核的。

# 来源与实验 {#sources}

## 来源清单

写这份手册时读过的东西，按可信度分三层。版本以写作当天（2026-12-29）能看到的为准。

### 一手：源码和随包文档

从 PyPI 取的发行包，解开后直接读里面的 `docs/` 和 `.py`。这是最可靠的一层，参数名和默认值都来自这里。

<div style="overflow-x:auto" markdown="1">

| 包 | 版本 | 发布日期 | 本书用到的部分 |
| --- | --- | --- | --- |
| vLLM 源码包 | 0.36.0 | 2026-12-25 | `vllm/config/scheduler.py`、`config/cache.py`、`engine/arg_utils.py`、`benchmarks/serve.py` |
| vLLM 随包文档 | 0.36.0 | 2026-12-25 | `configuration/optimization.md`、`design/prefix_caching.md`、`features/disagg_prefill.md`、`features/quantization/`、`features/speculative_decoding/`、`usage/metrics.md`、`usage/troubleshooting.md` |
| SGLang | 1.0.1 | 2026-12-19 | `srt/arg_groups/fields/`、`srt/arg_groups/memory_hook.py`、`srt/observability/metrics_collector.py` |

</div>

两个包的依赖版本也是从包里的 METADATA 读的：vLLM 0.36.0 配 torch 2.14.0、transformers 5.18 到 5.28、flashinfer-python 0.7.6.post1、xgrammar 0.2.9；SGLang 1.0.1 配 torch 2.15.0、transformers 5.19.0、flashinfer\_python\[cu13\] 0.7.7、xgrammar 0.2.9。

### 一手：参数校验

第 7 章和第 16 章的 19 条命令行，逐条喂给 vLLM 0.36.0 自己的参数解析器跑过，全部通过（见下面的实验三）。所以参数名和取值是对的，但命令本身没在 GPU 上跑过。

### 二手：官方在线文档

`docs.vllm.ai` 和 `docs.sglang.io` 的页面，通过网页抓取读的。内容和随包文档基本一致，个别地方更新更快。

### 论文

下面这些是本书原理部分的出处。正文引用的每一个数字都对照过论文摘要（12 月 29 日核对），与摘要一致；但没有逐篇读正文，所以实验条件、基线系统和适用范围要以论文原文为准。

<div style="overflow-x:auto" markdown="1">

| 主题 | 论文 | 出处 |
| --- | --- | --- |
| 分页 KV Cache | Efficient Memory Management for Large Language Model Serving with PagedAttention | SOSP 2023 |
| 迭代级批处理 | Orca: A Distributed Serving System for Transformer-Based Generative Models | OSDI 2022 |
| 分块预填充 | Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve | OSDI 2024 |
| PD 分离 | DistServe: Disaggregating Prefill and Decoding for Goodput-optimized LLM Serving | OSDI 2024 |
| PD 分离 | Splitwise: Efficient Generative LLM Inference Using Phase Splitting | ISCA 2024 |
| KV 池化 | Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving | FAST 2025 |
| 前缀树复用 | SGLang: Efficient Execution of Structured Language Model Programs | NeurIPS 2024 |

</div>

### 硬件文档

NVML 对 `utilization.gpu` 的定义（第 15 章反复用到的那句「过去一个采样周期内有至少一个 kernel 在执行的时间占比」）来自 NVIDIA 的 NVML 文档；DCGM 字段编号 1001 到 1005 来自 DCGM 的字段文档。

## 没核实的和没实测的 {#unverified}

这一节是这份手册的短板清单。先看这里，再决定哪些内容可以直接拿去用。

### 整体限制

写这份手册的机器没有 GPU，也连不上模型仓库。所以：

- **所有 GPU 性能数字都是算出来的，不是测出来的。** 显存容量、解码带宽上限、预填充算力下限、PD 传输时间，都按厂商标称的带宽和算力推。真实硬件一定比这些数字差，差多少取决于实现效率和负载。本手册不给这个折扣的区间，因为没有可引用的来源，也没法在这台机器上验证。
- **所有 `vllm serve`、`sglang` 启动命令和压测命令都标了未实测。** 参数名和取值经过 0.36.0 解析器校验，但没有一条真的起过服务。第一次用，请在非生产环境跑一遍。
- **第 4 章的调度对比来自模拟器，不是真实系统。** 步耗时模型是 `A + B×prefill_token + C×decode请求数`，三个系数是假设值。它能说明三种调度方式的相对关系（静态批处理的首字延迟塌陷、分块预填充把间隔压住），但绝对数字没有意义。

### 具体没核实的条目

<div style="overflow-x:auto" markdown="1">

| 条目 | 情况 | 建议 |
| --- | --- | --- |
| vLLM 0.36.0 的 CUDA 版本 | 安装文档说预编译包是 CUDA 13.0，发布说明的摘要说默认构建是 CUDA 13.2，两处对不上 | 装之前用 `pip download` 看 wheel 文件名，或装完 `python -c "import torch; print(torch.version.cuda)"` |
| SGLang 1.0.0 发布说明 | 通过第三方镜像站读的，最后约 11.6 KB 没读完 | 要确认某个特性是哪版引入的，去 GitHub 的 release 页面 |
| SGLang HiCache 文档 | 官方文档站的 hicache 页面只返回了索引，正文没拿到 | 以源码 `srt/mem_cache/` 为准 |
| 第 11 章 Kernel 优化 | 整章没写，留待以后补 | 见下 |

</div>

### 第 11 章怎么补

这一章要讲的是 GPU 算子层：attention 的几种实现和怎么选、算子融合、量化算子、图捕获和编译。缺了它，这本书从「调参」到「改实现」之间断了一层。补的时候可以从这几个入口进：

- vLLM 源码的 `vllm/attention/` 和 `vllm/compilation/`
- vLLM 随包文档里 `design/` 目录下和 attention 后端、优化级别相关的两篇
- FlashAttention 系列论文
- 启动日志里实际选中的 attention 后端名字，这是最快确认当前跑的是哪条路径的办法

### 一条使用建议

凡是本书给了数字的地方，把它当成「数量级参考」和「该往哪个方向调」的提示，不要当成验收标准。真要定 SLO 或者给客户承诺，用第 16 章的方法在你自己的硬件上压一遍。

## 动手实验代码 {#labs}

三个纯 CPU 脚本，不需要 GPU，不需要下载模型。只装 numpy 就能跑完前两个，第三个连 numpy 都不用。建议按顺序跑，每个都读一遍代码再跑。

### 实验一：KV Cache 到底省了什么

一个最小的自回归解码器，随机权重，对比「每步重算整段」和「用 KV Cache」。重点看两件事：输出是否完全一致，以及缓存占用是否等于第 3 章的公式。

```python
# 最小自回归解码：对比“每步重算”与“KV Cache”。随机权重，只看计算量和一致性。
import numpy as np, time
rng=np.random.default_rng(0); L,H,D,V=4,8,256,1000; hd=D//H
W=[{k:rng.normal(0,.02,(D,D)).astype(np.float32) for k in("q","k","v","o")} for _ in range(L)]
F=[(rng.normal(0,.02,(D,4*D)).astype(np.float32),rng.normal(0,.02,(4*D,D)).astype(np.float32)) for _ in range(L)]
E=rng.normal(0,1,(V,D)).astype(np.float32)
norm=lambda x:x/np.sqrt((x*x).mean(-1,keepdims=True)+1e-6)
split=lambda x:x.reshape(-1,H,hd).transpose(1,0,2)
def forward(tok,cache=None):
    x=E[tok]; new=[]; past=0 if cache is None else cache[0][0].shape[1]
    for l in range(L):
        h=norm(x); q,k,v=(split(h@W[l][n]) for n in "qkv")
        if cache is not None: k=np.concatenate([cache[l][0],k],1); v=np.concatenate([cache[l][1],v],1)
        new.append((k,v)); s=q@k.transpose(0,2,1)/hd**.5
        T,S=s.shape[1:]; s=np.where(np.arange(S)[None]>np.arange(T)[:,None]+past,-1e9,s)
        a=np.exp(s-s.max(-1,keepdims=True)); a/=a.sum(-1,keepdims=True)
        x=x+(a@v).transpose(1,0,2).reshape(T,D)@W[l]["o"]; x=x+np.maximum(norm(x)@F[l][0],0)@F[l][1]
    return norm(x[-1])@E.T,new
prompt=list(rng.integers(0,V,512)); N=64
t=time.perf_counter(); seq=prompt[:]
for _ in range(N): seq.append(int(forward(np.array(seq))[0].argmax()))
t_no=time.perf_counter()-t
t=time.perf_counter(); lg,c=forward(np.array(prompt)); out=[int(lg.argmax())]; t_pre=time.perf_counter()-t
t=time.perf_counter()
for _ in range(N-1): lg,c=forward(np.array(out[-1:]),c); out.append(int(lg.argmax()))
t_dec=time.perf_counter()-t
print("输出一致:",seq[512:]==out)
print(f"无缓存 {t_no:.2f}s | 有缓存 prefill {t_pre*1e3:.1f}ms + decode {t_dec*1e3:.1f}ms ({t_dec/(N-1)*1e3:.2f} ms/token) | 加速 {t_no/(t_pre+t_dec):.1f}x")
print("缓存字节:",sum(k.nbytes+v.nbytes for k,v in c),"公式:",2*L*H*hd*(512+N-1)*4)
```

**实测结果**（4 核 CPU，这一版代码跑了 4 次）：每次都打印 `输出一致: True`；加速比在 27 倍到 36 倍之间波动，取决于机器当时的负载。缓存字节打印 `4710400`，和公式算出来的完全一致。

两个值得注意的地方。第一，加速比随提示词长度增长，这里用 512 token，换成 2048 再跑一次，差距会更大。第二，这段代码的第一版里缓存字节对不上公式，8243200 对 4710400，正好两倍 —— 原因是中间某步把 float32 提升成了 float64。这正是真实系统里 KV 显存超预期的常见原因之一：你以为是 fp16，实际某一层按 fp32 存了。

### 实验二：调度方式怎么影响延迟

离散时间模拟器，比较静态批处理、预填充优先的连续批处理、分块预填充三种调度。不需要 numpy。

```python
# 离散时间调度模拟器。步耗时 = A + B*prefill_token + C*decode请求数（假设值，不是硬件实测）。
import random, statistics as st
A,B,C=0.006,0.00005,0.00006      # 秒；秒/token；秒/请求
def load(rate,n=1500,seed=1,long=0.1):
    r=random.Random(seed); t=0; out=[]
    for _ in range(n):
        t+=r.expovariate(rate); p=8000 if r.random()<long else r.randint(200,1500)
        out.append(dict(t=t,p=p,o=r.randint(50,350),done=0,gen=0,ts=[]))
    return out
def run(reqs,mode,budget=2048,max_seqs=128,slo=(1.0,0.030)):
    now=0; wait=reqs[:]; run_=[]; i=0; q=[]; fin=[]
    while len(fin)<len(reqs):
        while i<len(reqs) and reqs[i]["t"]<=now: q.append(reqs[i]); i+=1
        if not q and not run_: now=reqs[i]["t"]; continue
        pre=0; dec=[]; first=[]
        if mode=="static":                       # 整批进、整批出
            if not run_: run_=q[:max_seqs]; q=q[max_seqs:]
            new=[r for r in run_ if r["done"]==0]
            if new: r=new[0]; pre=r["p"]; r["done"]=r["p"]; first=[r]
            else: dec=[r for r in run_ if r["gen"]<r["o"]]
            slots=len(run_)
        elif mode=="prefill_first":              # 连续批处理，但整条 prefill 优先且独占一步
            if q and len(run_)<max_seqs: r=q.pop(0); run_.append(r); pre=r["p"]; r["done"]=pre; first=[r]
            else: dec=run_[:]
            slots=0
        else:                                    # chunked：先放 decode，再用剩余预算放 prefill
            dec=[r for r in run_ if r["done"]==r["p"]]; left=budget-len(dec)
            for r in [r for r in run_ if r["done"]<r["p"]]:
                c=min(left,r["p"]-r["done"]); r["done"]+=c; pre+=c; left-=c
                if r["done"]==r["p"]: first.append(r)
            while q and left>0 and len(run_)<max_seqs:
                r=q.pop(0); run_.append(r); c=min(left,r["p"]); r["done"]=c; pre+=c; left-=c
                if c==r["p"]: first.append(r)
            slots=len(dec)
        now+=A+B*pre+C*(slots if mode=="static" and dec else len(dec))
        for r in dec+first: r["gen"]+=1; r["ts"].append(now)
        if mode=="static":
            if all(r["gen"]>=r["o"] for r in run_): fin+=run_; run_=[]
        else:
            fin+=[r for r in run_ if r["gen"]>=r["o"]]; run_=[r for r in run_ if r["gen"]<r["o"]]
    ttft=sorted(r["ts"][0]-r["t"] for r in fin); tpot=sorted((r["ts"][-1]-r["ts"][0])/(r["o"]-1) for r in fin)
    itl=sorted(b-a for r in fin for a,b in zip(r["ts"],r["ts"][1:])); P=lambda x,q:x[int(q*(len(x)-1))]
    end=max(r["ts"][-1] for r in fin); ok=sum((r["ts"][0]-r["t"])<=slo[0] and (r["ts"][-1]-r["ts"][0])/(r["o"]-1)<=slo[1] for r in fin)
    return dict(tok_s=round(sum(r["o"] for r in fin)/end),ttft50=round(P(ttft,.5)*1e3),ttft99=round(P(ttft,.99)*1e3),tpot50=round(P(tpot,.5)*1e3,1),itl99=round(P(itl,.99)*1e3,1),itlmax=round(itl[-1]*1e3),slo_ok=f"{ok/len(fin):.1%}",goodput=round(ok/end,2))
if __name__=="__main__":
    print("负载 6 req/s")
    for m in ("static","prefill_first","chunked"): print(m,run(load(6),m))
    print("chunk 预算扫描，6 req/s")
    for b in (256,512,1024,2048,4096,8192,16384): print(b,run(load(6),"chunked",budget=b))
    print("到达率扫描，预算 2048")
    for q in (2,4,6,8,10,12,14,16): print(q,run(load(q),"chunked"))
```

**模拟结果**（1500 条请求，泊松到达，10% 是 8000 token 的长提示词）。6 req/s 时三种调度的对比：

<div style="overflow-x:auto" markdown="1">

| 调度 | 吞吐 token/s | TTFT 中位数 ms | ITL 最大 ms | 达标率 |
| --- | --- | --- | --- | --- |
| 静态批处理 | 1132 | 4070 | 4513 | 0.1% |
| 预填充优先 | 1154 | 79 | 3852 | 97.3% |
| 分块预填充 | 1154 | 83 | 109 | 97.3% |

</div>

后两行吞吐一样、达标率一样，差别全在 ITL 最大值：3852 毫秒对 109 毫秒。这就是第 4 章说的「长请求插队」—— 一条 8000 token 的预填充独占一步，所有正在解码的请求都卡住近 4 秒。分块预填充把这一步切开，代价是吞吐几乎没变。

预算扫描（6 req/s）显示的就是那个权衡：预算 512 时 TTFT p99 是 1542 毫秒、ITL 最大 32 毫秒；预算 4096 时变成 1109 毫秒和 211 毫秒。预算越大首字越快、间隔越抖。

到达率扫描能看到拐点：达标吞吐从 2 req/s 的 1.95 一路涨到 8 req/s 的 5.73，到 10 req/s 掉到 1.36，12 req/s 只剩 0.06，再往上归零。而同一区间里 token 吞吐还在涨。**系统最忙的时候，恰恰是它为用户产出最少的时候。** 这是本书最重要的一张图背后的数据。

### 实验三：算容量和校验参数

第三个脚本不贴全文了，它就是把第 2、3、5、13 章的公式写成代码：每 token 的 KV 字节、不同卡上能放多少 token、解码的带宽上限、预填充的算力下限、PD 传输时间、投机解码的期望加速。书里所有标「计算值」的数字都出自它。

真正值得你自己做一遍的是参数校验。思路是：不起服务，直接拿 vLLM 自己的参数解析器去验你的命令行。

```python
import sys
import vllm.platforms as P
type(P.current_platform).device_type = "cuda"      # 让无 GPU 的机器也能解析
from vllm.entrypoints.common.cli_args import make_arg_parser
from vllm.utils.argparse_utils import FlexibleArgumentParser

sys.argv = ["vllm", "serve", "--help"]
parser = make_arg_parser(FlexibleArgumentParser())

CMDS = [
    "--model MODEL --max-model-len 8192 --gpu-memory-utilization 0.90",
    # 把你要上线的命令一条条放进来
]
for c in CMDS:
    try:
        parser.parse_args(c.split()); print("OK  ", c)
    except SystemExit:
        print("FAIL", c)
```

**实测结果**：本书第 7 章和第 16 章里的 19 条命令，全部打印 OK。顺便从解析结果里读到了这些默认值，和正文一致：`performance_mode` 是 `balanced`，`scheduling_policy` 是 `fcfs`，`kv_cache_dtype` 是 `auto`，`stream_interval` 是 1，`optimization_level` 是 2，端口 8000。而 `max_num_seqs`、`max_num_batched_tokens`、`gpu_memory_utilization`、`enable_prefix_caching`、`block_size` 在解析阶段都是 `None` —— 它们的真实默认值要等引擎启动时按显卡型号和显存大小算出来，所以**不要从 `--help` 推断这几个的默认值**，要看启动日志。

这个小脚本值得放进你的 CI。升级 vLLM 时跑一遍，参数改名或者废弃会立刻暴露出来，不用等到发布当天服务起不来。
