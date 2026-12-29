#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""rlplace.py - RL 后训练的放置策略与权重同步成本计算器

零依赖。RL 基础设施最核心的三个决策, 这里全部量化:
  1. 共置(colocate) 还是 分离(disaggregate)? 分几比几?
  2. 权重同步到底花多少时间? 它占不占大头?
  3. 长尾 rollout 吃掉多少吞吐? partial rollout / 异步能救回多少?

用法:
    python3 rlplace.py --gpus 256 --params 70e9 \\
        --prompts 1024 --samples 8 --gen 4096 \\
        --roll-tps 900 --train-tps 1800

  --roll-tps  : 单卡 rollout 生成吞吐 (tok/s/GPU), 实测值, 用 vLLM 压测得到
  --train-tps : 单卡训练吞吐 (tok/s/GPU), 实测值
  这两个数必须是你自己集群上压出来的 —— 任何抄来的数都会让结论跑偏。
"""
import i18n
from i18n import T as _T
import argparse

GiB = 2.0 ** 30


def hms(sec):
    if sec < 60:
        return "%.1f s" % sec
    return "%d m %02d s" % (int(sec // 60), int(sec % 60))


def main():
    i18n.init_from_argv()
    p = argparse.ArgumentParser(description=_T("RL 放置策略计算器"))
    p.add_argument("--gpus", type=int, default=256)
    p.add_argument("--params", type=float, default=70e9)
    p.add_argument("--prompts", type=int, default=1024, help=_T("每个 step 的 prompt 数"))
    p.add_argument("--samples", type=int, default=8, help=_T("每个 prompt 采样几条 (GRPO 的 group size)"))
    p.add_argument("--gen", type=int, default=4096, help=_T("平均生成长度"))
    p.add_argument("--roll-tps", type=float, default=900, help=_T("单卡 rollout 吞吐 tok/s"))
    p.add_argument("--train-tps", type=float, default=1800, help=_T("单卡训练吞吐 tok/s"))
    p.add_argument("--sync-bw", type=float, default=50e9, help=_T("权重同步可用带宽 B/s (跨机)"))
    p.add_argument("--nvlink-bw", type=float, default=450e9, help=_T("机内带宽 B/s"))
    p.add_argument("--switch", type=float, default=15.0, help=_T("共置下训练/推理引擎切换开销 秒"))
    p.add_argument("--tail", type=float, default=0.35, help=_T("长尾系数: 最慢样本比平均慢多少倍"))
    p.add_argument("--price", type=float, default=2.5, help=_T("GPU 单价 $/小时"))
    args = p.parse_args()

    G = args.gpus
    roll_tokens = args.prompts * args.samples * args.gen
    train_tokens = roll_tokens  # on-policy: 生成多少就训多少

    wbytes = args.params * 2.0  # BF16 权重

    print("=" * 74)
    print(_T("RL step 规模: %d prompts x %d samples x %d tokens = %.2f M tokens / step")
          % (args.prompts, args.samples, args.gen, roll_tokens / 1e6))
    print(_T("模型 %.1fB, BF16 权重 %.1f GiB, 共 %d 卡 @ $%.2f/h")
          % (args.params / 1e9, wbytes / GiB, G, args.price))
    print("=" * 74)

    # ---------- 权重同步 ----------
    print(_T("\n【1】权重同步成本"))
    t_sync_net = wbytes / args.sync_bw
    t_sync_nv = wbytes / args.nvlink_bw
    print(_T("  权重体积          : %.1f GiB") % (wbytes / GiB))
    print(_T("  机内 NVLink 同步  : %.2f s   (%.0f GB/s)") % (t_sync_nv, args.nvlink_bw / 1e9))
    print(_T("  跨机 RDMA 同步    : %.2f s   (%.0f GB/s 有效)") % (t_sync_net, args.sync_bw / 1e9))
    print(_T("  朴素实现(落盘+重载): %.0f s   <- 很多开源实现的真实水平")
          % (wbytes / 2e9 + wbytes / 2e9))
    print(_T("  >> 权重同步是 RL 里最容易被低估的一项。训练引擎(Megatron/FSDP)和推理引擎"))
    print(_T("     (vLLM/SGLang)的分片格式不同、并行度不同, 做得差的实现要在 CPU 上做一次"))
    print(_T("     全量 gather + reshard + H2D, 几十秒起步; 做得好的用 NCCL 点对点直接"))
    print(_T("     原地更新 GPU 显存, 压到 1~2 秒。这中间差了一个数量级, 而它【每个 step"))
    print(_T("     都要付一次】。先量这个数, 再谈别的优化。"))

    # ---------- 共置 ----------
    print(_T("\n【2】共置 (colocate): 所有卡轮流做 rollout 和 training"))
    t_roll_c = roll_tokens / (G * args.roll_tps)
    t_train_c = train_tokens / (G * args.train_tps)
    t_tail_c = t_roll_c * args.tail
    t_c = t_roll_c + t_tail_c + t_train_c + t_sync_nv + args.switch
    print("  rollout           : %s" % hms(t_roll_c))
    print(_T("  长尾等待          : %s   (最慢的样本拖住整批)") % hms(t_tail_c))
    print("  training          : %s" % hms(t_train_c))
    print(_T("  权重同步          : %s") % hms(t_sync_nv))
    print(_T("  引擎切换          : %s   (显存腾挪/KV cache 重建)") % hms(args.switch))
    print("  ----------------------------")
    print(_T("  单 step           : %s   -> %.1f steps/h") % (hms(t_c), 3600 / t_c))
    print(_T("  成本              : $%.2f / step") % (t_c / 3600 * G * args.price))

    # ---------- 分离 ----------
    print(_T("\n【3】分离 (disaggregate): rollout 池和 training 池各占一部分卡"))
    best = None
    for gr in range(1, G):
        gt = G - gr
        tr = roll_tokens / (gr * args.roll_tps) * (1 + args.tail)
        tt = train_tokens / (gt * args.train_tps)
        t = max(tr, tt) + t_sync_net
        if best is None or t < best[0]:
            best = (t, gr, gt, tr, tt)
    t_d, gr, gt, tr, tt = best
    print(_T("  最优切分          : rollout %d 卡 / training %d 卡  (%.0f%% : %.0f%%)")
          % (gr, gt, gr * 100.0 / G, gt * 100.0 / G))
    print(_T("  rollout 池耗时    : %s") % hms(tr))
    print(_T("  training 池耗时   : %s") % hms(tt))
    print(_T("  重叠后            : %s  (两池并行, 取 max)") % hms(max(tr, tt)))
    print(_T("  权重同步(跨机)    : %s") % hms(t_sync_net))
    print("  ----------------------------")
    print(_T("  单 step           : %s   -> %.1f steps/h") % (hms(t_d), 3600 / t_d))
    print(_T("  成本              : $%.2f / step") % (t_d / 3600 * G * args.price))

    # ---------- 异步 ----------
    print(_T("\n【4】异步 off-policy: rollout 不等 training, 用稍旧的权重继续生成"))
    t_a = max(tr, tt)
    print(_T("  单 step           : %s   -> %.1f steps/h") % (hms(t_a), 3600 / t_a))
    print(_T("  >> 同步屏障彻底消失, 权重同步被完全隐藏在 rollout 背后。"))
    print(_T("     代价是策略 staleness: rollout 用的是 1~2 个 step 之前的权重,"))
    print(_T("     要靠重要性采样修正, 且 staleness 超过某个阈值后收敛会退化。"))
    print(_T("     这是算法和系统的交叉地带, 也是目前最值钱的工程方向。"))

    # ---------- 结论 ----------
    print("\n" + "=" * 74)
    print(_T("结论"))
    print("=" * 74)
    opts = [(_T("共置"), t_c), (_T("分离"), t_d), (_T("异步分离"), t_a)]
    opts.sort(key=lambda x: x[1])
    for i, (nm, t) in enumerate(opts):
        print(_T("  %d. %-10s %8s/step   %6.1f steps/h   相对最优 %.2fx")
              % (i + 1, nm, hms(t), 3600 / t, t / opts[0][1]))
    print()
    ratio = t_roll_c / (t_roll_c + t_train_c)
    print(_T("  rollout 占纯计算时间的 %.0f%%  —— 这个比例决定一切:") % (ratio * 100))
    if ratio > 0.7:
        print(_T("    rollout 绝对主导。优化顺序: ①rollout 引擎吞吐(前缀缓存/投机解码)"))
        print(_T("    ②长尾治理(partial rollout) ③才轮到放置策略。"))
    elif ratio < 0.4:
        print(_T("    training 主导, 说明生成长度偏短或采样数偏少。"))
        print(_T("    此时共置几乎总是更优 —— 分离省不下什么, 还多付一次跨机同步。"))
    else:
        print(_T("    两边均衡, 分离的重叠收益最大, 值得认真做。"))
    print()
    print(_T("  长尾代价: 当前 tail=%.2f, 吃掉了 %s/step。") % (args.tail, hms(t_tail_c)))
    print(_T("  若用 partial rollout (到点就截断, 下个 step 接着生成) 把 tail 压到 0.05:"))
    t_c2 = t_roll_c * 1.05 + t_train_c + t_sync_nv + args.switch
    print(_T("    共置单 step %s -> %s, 提速 %.0f%%") % (hms(t_c), hms(t_c2), (t_c / t_c2 - 1) * 100))
    print(_T("  >> 在长 CoT 的 RL 里, 1% 的样本能比中位数长 10 倍。同步 RL 下整批都要等它。"))
    print(_T("     治理长尾的收益, 常常比换一代卡还大。"))


if __name__ == "__main__":
    main()
