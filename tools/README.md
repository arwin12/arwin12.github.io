# AI Infra 计算器工具集

《AI Infra 专家之路》进阶三册的配套工具。

**全部零依赖**——只用 Python 3 标准库和 bash，不需要 numpy、不需要 pip install、不需要 GPU。
在 Python 3.7+ 上实测通过（开发环境为 Python 3.9.6）。

```bash
git clone https://github.com/arwin12/arwin12.github.io.git
cd arwin12.github.io/tools
python3 roofline.py balance
```

## 语言 / Language

所有工具默认输出中文；加 `--lang en` 输出英文。数字、列宽和行为完全相同，只有文字不同。

All tools print Chinese by default. Pass `--lang en` for English output — the
numbers, column widths and behaviour are identical, only the wording changes.

```bash
python3 roofline.py balance --lang en
python3 kvcalc.py capacity --tp 4 --lang en
bash gpuhealth.sh --lang en
bash nccl_fingerprint.sh check --lang en
```

## 工具一览

| 工具 | 回答什么问题 | 对应分册 |
|---|---|---|
| [`roofline.py`](roofline.py) | 这个算子/模型的理论极限是多少？瓶颈是算力还是带宽？ | 第一册 |
| [`memcalc.py`](memcalc.py) | 这个模型在这套卡上放不放得下？ZeRO 开到几级？激活重算省多少？ | 第一册 |
| [`straggler.py`](straggler.py) | 哪个 rank 在拖后腿？是持续慢、偶发尖刺，还是正在劣化？ | 第一册 |
| [`gpuhealth.sh`](gpuhealth.sh) | 这台机器哪里不对劲？（九项巡检，每项附判读） | 第一册 |
| [`nccl_fingerprint.sh`](nccl_fingerprint.sh) | 升级之后通信变慢了吗？（建立基线并比对） | 第一册 |
| [`rlplace.py`](rlplace.py) | RL 该共置还是分离？权重同步花多少时间？长尾吃掉多少吞吐？ | 第二册 |
| [`kvcalc.py`](kvcalc.py) | 能挂多少并发？TTFT/TPOT 下限？该量化权重还是 KV？PD 分离划算吗？ | 第二册 |
| [`fp8sim.py`](fp8sim.py) | FP8 和 INT8 到底差在哪？缩放策略怎么选？为什么 loss 会飞？ | 第二册 |
| [`tco.py`](tco.py) | 一张卡一小时真实成本多少？利用率提一个点值多少钱？ | 第三册 |

## 快速上手

```bash
# 各代 GPU 的机器平衡点（算力/带宽比）—— 理解一切性能问题的起点
python3 roofline.py balance

# FlashAttention 到底快在哪：朴素实现 vs 分块实现的 roofline 对比
python3 roofline.py attn --seq 8192

# 70B 模型 2048 卡训练，显存够不够，ZeRO 该开几级
python3 memcalc.py --preset llama3-70b --dp 128 --tp 8 --pp 2 --seq 8192

# 70B 在 4 卡 H100 上能挂多少并发，瓶颈是显存还是带宽
python3 kvcalc.py capacity --model llama3-70b --gpu h100 --tp 4

# FP8 vs INT8 的核心实验（纯 Python 实现的浮点量化）
python3 fp8sim.py scaling

# 慢节点检测（自带样例数据，注入了三类典型故障）
python3 straggler.py --demo

# 1024 卡集群的电力、成本结构与利用率敏感性
python3 tco.py --gpus 1024 --compare
```

## 两条使用原则

**一、所有硬件参数都是稠密（dense）值。**

厂商标称里带 `*` 的通常是 2:4 稀疏下的数字，要除以 2。比如 H100 的 BF16 常被引用为 1979 TFLOPS，稠密值是 **989**。用错口径会让你的性能预算差一倍。

**二、需要实测值的地方，必须用你自己集群的数字。**

`rlplace.py` 的 `--roll-tps` / `--train-tps`、`kvcalc.py` 的 `--eff`，这些参数抄来的数会让结论整个跑偏。这些工具的价值是帮你算清**结构**，不是替你猜参数。

## 配套文章

- [《算得出，才叫懂：Kernel、性能建模与万卡可靠性》](https://arwin12.github.io/2026/12/29/kernel-perf-reliability.html)
- [《后训练时代：RL 基础设施、KV 经济学与低精度数值》](https://arwin12.github.io/2026/12/29/rl-kv-precision.html)
- [《算力的边界：存储、异构与电力经济学》](https://arwin12.github.io/2026/12/29/storage-heterogeneous-power.html)
- [《AI Infra 专家之路：从第一性原理到万卡集群》（总纲）](https://arwin12.github.io/2026/12/29/ai-infra-expert-path.html)
