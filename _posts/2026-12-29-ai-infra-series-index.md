---
layout: post
title: "《AI Infra 专家之路》系列导读：四篇怎么读，九个工具怎么用"
---

这是《AI Infra 专家之路》系列的导读。四篇文章，一套工具：总纲建立框架，三个分册往下钻。

**最重要的一条使用说明写在最前面：这里所有的数字都是算出来的，不是抄来的——但算的是我假设的配置，不是你的集群。** 每篇都配了可执行脚本，把你自己的参数代进去重算一遍，再决定信不信结论。

---

## English versions

四篇都有英文版：

- [*The Path to AI Infra Expertise: From First Principles to the 10,000-GPU Cluster*](/2026/12/29/ai-infra-expert-path-en.html)（总纲）
- [*You Don't Understand It Until You Can Compute It: Kernels, Performance Modeling, and Reliability at 10,000 GPUs*](/2026/12/29/kernel-perf-reliability-en.html)
- [*The Post-Training Era: RL Infrastructure, KV Economics, and Low-Precision Numerics*](/2026/12/29/rl-kv-precision-en.html)
- [*The Limits of Compute: Storage, Heterogeneous Hardware, and Power Economics*](/2026/12/29/storage-heterogeneous-power-en.html)

英文版按技术写作习惯重写，不是逐句直译；数字、代码和结论与中文版完全一致。

---

## 读哪一篇

<div style="overflow-x:auto">
<table>
<thead><tr><th>如果你现在的问题是……</th><th>读这篇</th></tr></thead>
<tbody>
<tr><td>我刚入行，不知道 AI Infra 到底包含什么</td><td><a href="/2026/12/29/ai-infra-expert-path.html">总纲</a></td></tr>
<tr><td>训练慢，但不知道慢在哪；或者想写 kernel</td><td><a href="/2026/12/29/kernel-perf-reliability.html">第一部</a></td></tr>
<tr><td>集群三天两头挂，checkpoint 策略拍脑袋定的</td><td><a href="/2026/12/29/kernel-perf-reliability.html">第一部</a></td></tr>
<tr><td>推理成本降不下来，或者要上 RL 后训练</td><td><a href="/2026/12/29/rl-kv-precision.html">第二部</a></td></tr>
<tr><td>要不要上 FP8，量化掉点说不清原因</td><td><a href="/2026/12/29/rl-kv-precision.html">第二部</a></td></tr>
<tr><td>要给集群做预算，或者老板问为什么不买国产卡</td><td><a href="/2026/12/29/storage-heterogeneous-power.html">第三部</a></td></tr>
<tr><td>GPU 利用率低，但优化 kernel 没用</td><td><a href="/2026/12/29/storage-heterogeneous-power.html">第三部</a></td></tr>
<tr><td>想要一张知识清单，对照着查漏补缺</td><td><a href="/2026/12/30/ai-infra-knowledge-system.html">知识体系</a></td></tr>
<tr><td>知道要学什么，但不知道按什么顺序学、怎么练</td><td><a href="/2026/12/30/ai-infra-growth-roadmap.html">成长路线</a></td></tr>
<tr><td>没做过推理，想学会部署、压测和调优 vLLM / SGLang</td><td><a href="/2026/12/29/llm-inference-handbook.html">推理专家手册</a></td></tr>
<tr><td>要设计多租户 GPU 平台：调度、配额、网关、计费</td><td><a href="/2026/12/30/ai-platform-architect-handbook.html">平台架构师手册</a></td></tr>
</tbody>
</table>
</div>

---

## 总纲：[AI Infra 专家之路：从第一性原理到万卡集群](/2026/12/29/ai-infra-expert-path.html)

建立整个领域的坐标系：从 GPU 的物理约束出发，推到并行策略、通信拓扑、推理引擎、平台工程。

**核心是一个反复出现的方法**——任何性能问题，先算出理论上限，再看实测差多少，差距本身就是线索。书里那张机器平衡点的图是这个方法的起点：**H100 的平衡点是 295 FLOP/Byte**，意味着每从显存读 1 字节，得安排 295 次浮点运算才算物尽其用。达不到，就是带宽受限，优化算力没有任何意义。

> 这张图我第一版画错了（填了 148，等于把稠密峰值又除了一次 2），后来修正。过程记在[第一部](/2026/12/29/kernel-perf-reliability.html)里，因为它恰好是本书方法论最好的反面教材。

---

## 第一部：[算得出，才叫懂：Kernel、性能建模与万卡可靠性](/2026/12/29/kernel-perf-reliability.html)

2.6 万字 · 对应第一梯队：Kernel/编译器、性能建模、大规模可靠性

往下钻到两个方向：**单卡上算子怎么快**，**万卡上作业怎么不挂**。

- 手写 Triton RMSNorm，实测有效带宽，解释为什么融合能省 2.5 倍读写
- FlashAttention 的在线 softmax 参考实现——它消掉的是 O(n²) 的 HBM 读写，不是计算
- `predict_step_time()`：先算再测，误差 15% 以内才算你真懂这个作业
- XID 码速查、慢节点三种形态（持续/尖峰/漂移）的判别法
- Young/Daly 最优 checkpoint 间隔：**MTBF 3 小时的集群，checkpoint 要 10 分钟，33% 的算力花在容错上**

**前置**：懂 Transformer 结构，会写 PyTorch。不需要 CUDA 经验。

---

## 第二部：[后训练时代：RL 基础设施、KV 经济学与低精度数值](/2026/12/29/rl-kv-precision.html)

2.2 万字 · 对应第二梯队：RL 基础设施、KV 经济学、低精度数值

训练范式转向后训练之后，三个新的硬骨头。

- RL 三种部署形态（共置/分离/异步）的量化对比；权重同步做成跨 TP 布局的 reshard，**0.3 秒 vs 140 秒，差 450 倍**
- KV cache 容量账：GQA 把并发从 6 提到 54；判断该先量化权重还是先量化 KV
- 前缀缓存与 PD 分离的决策公式——**搬运/计算比与 prompt 长度无关**
- 纯 Python 的 FP8/INT8 量化模拟器，亲手看到离群值如何摧毁 per-tensor 量化（INT8 per-tensor 信噪比 **0.16 dB**，per-block 43.73 dB）

**前置**：读过总纲，或者有推理服务的实践经验。

---

## 第三部：[算力的边界：存储、异构与电力经济学](/2026/12/29/storage-heterogeneous-power.html)

1.4 万字 · 对应第三梯队：存储与数据通路、异构硬件、电力与 TCO

往上走，看三个常被工程师忽略但决定成败的约束。

- 数据通路：GPU 利用率 40% 优化三周只到 43%，换 GPU 解码后一夜到 85%——瓶颈从来不在它看起来在的地方
- 异构硬件的可移植性现实，以及一条务实判据：**性能 60%、价格 50%，不要换**
- TCO 拆解：**折旧占 84%，电费只占 10%**，所以提利用率远比省电重要
- 碎片率每多 10%，1024 卡集群一年多烧 117 万美元
- 液冷的正确论证方式（不是"省电费"）

**前置**：无。这部可以独立读，适合需要做决策而非写代码的人。

---

## 延伸阅读

下面四篇不属于系列正文，也不在下面的工具集范围内，可以各自独立阅读。

- **[AI Infra 专家知识体系](/2026/12/30/ai-infra-knowledge-system.html)**：知识地图。12 个模块的核心知识点和实战问题，加上工具清单和学习优先级，适合用来查漏补缺。
- **[AI Infra 专家成长路线与实践方法](/2026/12/30/ai-infra-growth-roadmap.html)**：行动计划。怎么选深度方向、12 个月路线、前 30 天做什么，以及怎么衡量自己到了哪一级。
- **[LLM 推理专家成长手册](/2026/12/29/llm-inference-handbook.html)**：推理方向的完整手册，共 22 章。从一次请求的旅程讲起，到 vLLM 和 SGLang 部署、量化、投机解码、压测与排障，文末附三个不需要 GPU 的小实验（第 11 章 Kernel 优化待补）。
- **[AI 平台架构师成长手册](/2026/12/30/ai-platform-architect-handbook.html)**：平台方向的完整手册，共 30 章。从 GPU 接入、调度与资源池，讲到多租户、模型网关、计量计费和运营，最后用一个 416 卡的设计案例串起来。

---

## 工具集

九个脚本，[全在这里](https://github.com/arwin12/arwin12.github.io/tree/main/tools)，纯 Python 标准库 / Bash，**不依赖 numpy，拿来就能跑**。

<div style="overflow-x:auto">
<table>
<thead><tr><th>脚本</th><th>回答的问题</th></tr></thead>
<tbody>
<tr><td><code>roofline.py</code></td><td>这个算子是算力受限还是带宽受限？理论上限是多少？</td></tr>
<tr><td><code>memcalc.py</code></td><td>这个模型这个并行策略，单卡显存够不够？ZeRO 开到几级？</td></tr>
<tr><td><code>kvcalc.py</code></td><td>能支撑多少并发？TTFT/TPOT 下限？该不该做 PD 分离？</td></tr>
<tr><td><code>rlplace.py</code></td><td>RL 该共置还是分离？权重同步要多久？长尾吃掉多少吞吐？</td></tr>
<tr><td><code>fp8sim.py</code></td><td>FP8/INT8 量化到底损失了什么？分块缩放有没有用？</td></tr>
<tr><td><code>straggler.py</code></td><td>哪个 rank 在拖后腿？是持续慢、尖峰还是在漂移？</td></tr>
<tr><td><code>tco.py</code></td><td>单卡真实成本多少？定价留多少毛利？液冷值不值？</td></tr>
<tr><td><code>gpuhealth.sh</code></td><td>这张卡/这台机器现在健康吗？（九项只读检查）</td></tr>
<tr><td><code>nccl_fingerprint.sh</code></td><td>今天的通信带宽和上次基线比，掉了没有？</td></tr>
</tbody>
</table>
</div>

跑起来：

```bash
git clone https://github.com/arwin12/arwin12.github.io.git
cd arwin12.github.io/tools
python3 roofline.py balance
```

---

## 一条使用建议

这四篇加起来七万多字，但**真正的价值不在读完，在于把你自己集群的参数代进脚本里算一遍**，然后拿算出来的数字去对实测。

对不上的地方，就是你最该深入的地方。

> 写作过程中我自己抓出过二十多处错误，绝大多数是口径混淆——把稀疏峰值当稠密、把全组字节当单卡、把单链路当多轨。这类错误写的时候完全没有自觉，**只有在把数字代进公式、发现结论自相矛盾时才会暴露**。所以不要记结论，要记算法。
