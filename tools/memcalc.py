#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""memcalc.py - 训练显存与并行策略计算器

零依赖。回答三个问题:
  1. 这个模型在这套卡上到底放不放得下?
  2. ZeRO 开到哪一级才够? 代价是多少通信?
  3. 激活占多少? 重算能省多少、代价多少?

用法:
    python3 memcalc.py --params 70e9 --dp 64 --gpu-mem 80
    python3 memcalc.py --preset llama3-70b --dp 128 --tp 8 --pp 2 --seq 8192 --micro-bs 1
    python3 memcalc.py --preset llama3-70b --dp 128 --tp 8 --recompute full
"""
import i18n
from i18n import T as _T
import argparse

GiB = 2.0 ** 30

# name -> (params, layers, hidden, heads, kv_heads, vocab)
PRESETS = {
    "llama3-8b":   (8.03e9,  32, 4096,  32, 8,  128256),
    "llama3-70b":  (70.6e9,  80, 8192,  64, 8,  128256),
    "llama3-405b": (405e9,  126, 16384, 128, 8, 128256),
    "qwen2.5-72b": (72.7e9,  80, 8192,  64, 8,  152064),
    "deepseek-v3": (671e9,   61, 7168, 128, 128, 129280),  # MoE, 激活参数 37B
}


def fmt(x):
    return "%8.2f GiB" % (x / GiB)


def optimizer_breakdown(n, dp, stage):
    """返回 (权重, 梯度, 优化器状态) 单卡字节数。

    Adam + BF16 混合精度的 16 bytes/param 拆解:
        BF16 权重   2 B
        BF16 梯度   2 B
        FP32 主权重 4 B  |
        FP32 动量 m 4 B  | 共 12 B 的优化器状态
        FP32 方差 v 4 B  |
    """
    w, g, o = 2.0 * n, 2.0 * n, 12.0 * n
    if stage >= 1:
        o /= dp
    if stage >= 2:
        g /= dp
    if stage >= 3:
        w /= dp
    return w, g, o


def activation_bytes(layers, hidden, heads, seq, micro_bs, tp, recompute, sp):
    """Megatron-LM 的激活显存模型 (单位: 字节, BF16)。

    无重算   : s*b*h*(34 + 5*a*s/h)  每层
    选择性重算: s*b*h*34             每层 (丢掉 O(s^2) 的 attention 矩阵)
    全量重算 : s*b*h*2               每层 (只存每层输入)
    TP 把大部分激活切成 1/t; 开 SP 后 LayerNorm/Dropout 那部分也切开。
    """
    s, b, h, a, t = seq, micro_bs, hidden, heads, tp
    per_layer_full = s * b * h * (34 + 5.0 * a * s / h)
    per_layer_sel = s * b * h * 34.0
    per_layer_recomp = s * b * h * 2.0
    per = {"none": per_layer_full, "selective": per_layer_sel, "full": per_layer_recomp}[recompute]
    return per / t * layers


def main():
    i18n.init_from_argv()
    p = argparse.ArgumentParser(description=_T("训练显存与并行策略计算器"))
    p.add_argument("--preset", choices=sorted(PRESETS))
    p.add_argument("--params", type=float)
    p.add_argument("--layers", type=int, default=80)
    p.add_argument("--hidden", type=int, default=8192)
    p.add_argument("--heads", type=int, default=64)
    p.add_argument("--dp", type=int, default=1)
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--pp", type=int, default=1)
    p.add_argument("--seq", type=int, default=8192)
    p.add_argument("--micro-bs", type=int, default=1)
    p.add_argument("--recompute", choices=["none", "selective", "full"], default="selective")
    p.add_argument("--sp", action="store_true", help=_T("开启 Sequence Parallel"))
    p.add_argument("--gpu-mem", type=float, default=80.0, help=_T("单卡显存 GB"))
    args = p.parse_args()

    if args.preset:
        n, layers, hidden, heads, kvh, vocab = PRESETS[args.preset]
        name = args.preset
    elif args.params:
        n, layers, hidden, heads = args.params, args.layers, args.hidden, args.heads
        name = "custom"
    else:
        raise SystemExit(_T("需要 --preset 或 --params"))

    dp, tp, pp = args.dp, args.tp, args.pp
    world = dp * tp * pp
    # TP 和 PP 都会把模型状态切开
    n_shard = n / (tp * pp)

    print("=" * 76)
    print(_T("模型 %s  参数 %.1f B    并行 DP=%d TP=%d PP=%d  共 %d 卡")
          % (name, n / 1e9, dp, tp, pp, world))
    print(_T("单卡承载参数 %.2f B  (= 总参数 / (TP*PP))") % (n_shard / 1e9))
    print("=" * 76)

    act = activation_bytes(layers / pp, hidden, heads, args.seq, args.micro_bs,
                           tp, args.recompute, args.sp)

    budget = args.gpu_mem * 1e9  # 厂商标称按 10^9
    print(_T("\n%-10s %12s %12s %12s %12s %10s") % ("ZeRO", _T("权重"), _T("梯度"), _T("优化器"), _T("激活"), _T("单卡合计")))
    print("-" * 76)
    best = None
    for stage in (0, 1, 2, 3):
        w, g, o = optimizer_breakdown(n_shard, dp, stage)
        total = w + g + o + act
        flag = "" if total < budget * 0.90 else _T("  <-- 放不下")
        if total < budget * 0.90 and best is None:
            best = stage
        print("%-10s %12s %12s %12s %12s %10s%s"
              % ("stage %d" % stage, fmt(w), fmt(g), fmt(o), fmt(act), fmt(total), flag))

    print(_T("\n显存预算: %.0f GB 标称 = %.1f GiB, 按 90%% 可用计 %.1f GiB")
          % (args.gpu_mem, budget / GiB, budget * 0.9 / GiB))
    if best is None:
        print(_T(">> 四级都放不下。先加 TP/PP 把 n_shard 降下来，再谈 ZeRO。"))
    else:
        print(_T(">> 最低可行: ZeRO stage %d") % best)

    print(_T("""
通信代价对照 (每个 step, 以单卡视角):
  stage 0/1 : 梯度 AllReduce  = 2*(dp-1)/dp * 梯度字节      约 %s
  stage 2   : 梯度 ReduceScatter + 参数 AllGather, 总量同上, 但分两次
  stage 3   : 额外 fwd/bwd 各一次参数 AllGather             约 %s x2
  >> ZeRO-3 省的是显存，花的是带宽。跨机 ZeRO-3 在 RoCE 集群上
     常常是负收益 —— 先把 TP 关在机内，再谈要不要上 ZeRO-3。""") % (
        fmt(2.0 * n_shard * 2.0), fmt(2.0 * n_shard)))

    # 激活重算的账
    a_none = activation_bytes(layers / pp, hidden, heads, args.seq, args.micro_bs, tp, "none", args.sp)
    a_sel = activation_bytes(layers / pp, hidden, heads, args.seq, args.micro_bs, tp, "selective", args.sp)
    a_full = activation_bytes(layers / pp, hidden, heads, args.seq, args.micro_bs, tp, "full", args.sp)
    print(_T("""
激活重算三档 (seq=%d, micro_bs=%d, TP=%d):
  none      %s   额外算力开销 0%%
  selective %s   额外算力开销 ~2%%    <- 几乎总是对的默认值
  full      %s   额外算力开销 ~33%%   (多一次完整前向)
  >> selective 丢掉的正是 O(s^2) 的 attention 矩阵, 而这部分本来就被
     FlashAttention 重算掉了, 所以它的边际成本接近 0。长序列下尤其明显:
     seq 翻倍, none 的激活涨 %.1fx, selective 只涨 2.0x。""") % (
        args.seq, args.micro_bs, tp, fmt(a_none), fmt(a_sel), fmt(a_full),
        (2 * args.seq * 34 * hidden + 5 * heads * (2 * args.seq) ** 2) /
        float(args.seq * 34 * hidden + 5 * heads * args.seq ** 2) ))

    if pp > 1:
        m = max(1, args.dp)
        print(_T("""
流水线气泡 (PP=%d):
  bubble = (P-1)/(m + P-1), m = 每个 step 的 micro-batch 数
  m=%d  -> 气泡 %.1f%%
  m=%d  -> 气泡 %.1f%%
  m=%d  -> 气泡 %.1f%%
  >> 想压气泡只有堆 m 一条路, 而 m 受全局 batch 和显存双重约束。
     这就是 PP 层数不能开太深的根本原因。""") % (
            pp, pp, (pp - 1) / float(pp + pp - 1) * 100,
            pp * 4, (pp - 1) / float(pp * 4 + pp - 1) * 100,
            pp * 16, (pp - 1) / float(pp * 16 + pp - 1) * 100))


if __name__ == "__main__":
    main()
