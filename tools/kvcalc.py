#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""kvcalc.py - 推理服务容量、延迟下限与 PD 分离盈亏计算器

零依赖。回答四个问题:
  1. 这张卡上最多能挂多少并发? 瓶颈是显存还是带宽?
  2. TTFT / TPOT 的物理下限是多少? 我现在离下限有多远?
  3. 前缀缓存能帮我省多少? 命中率多少才值得做缓存感知路由?
  4. PD 分离在我的负载下是正收益还是负收益?

用法:
    python3 kvcalc.py capacity --model llama3-70b --gpu h100 --tp 4 --seq 8192
    python3 kvcalc.py latency  --model llama3-70b --gpu h100 --tp 4 --prompt 4000 --bs 32
    python3 kvcalc.py prefix   --model llama3-70b --gpu h100 --tp 4 --prompt 8000 --hit 0.8
    python3 kvcalc.py pd       --model llama3-70b --gpu h100 --tp 4 --prompt 8000 --link 400
"""
import argparse

GiB = 2.0 ** 30
T = 1e12

# name -> (params, layers, hidden, q_heads, kv_heads, head_dim)
MODELS = {
    "llama3-8b":   (8.03e9,  32, 4096,  32,  8, 128),
    "llama3-70b":  (70.6e9,  80, 8192,  64,  8, 128),
    "llama3-405b": (405e9,  126, 16384, 128, 8, 128),
    "qwen2.5-32b": (32.8e9,  64, 5120,  40,  8, 128),
    "qwen2.5-72b": (72.7e9,  80, 8192,  64,  8, 128),
    "mha-70b-nogqa": (70.6e9, 80, 8192, 64, 64, 128),   # 对照组: 不用 GQA 会怎样
}

GPUS = {
    "a100":   ("A100 80GB",  312,  2.039, 80),
    "h100":   ("H100 80GB",  989,  3.350, 80),
    "h200":   ("H200 141GB", 989,  4.800, 141),
    "b200":   ("B200 192GB", 2250, 8.000, 192),
    "l40s":   ("L40S 48GB",  362,  0.864, 48),
}

BYTES = {"bf16": 2, "fp16": 2, "fp8": 1, "int8": 1, "fp4": 0.5}


def kv_bytes_per_token(layers, kv_heads, head_dim, dtype, tp):
    """K 和 V 各一份, 每层都有。TP 会把 KV head 切开。"""
    return 2.0 * layers * kv_heads * head_dim * BYTES[dtype] / tp


def load(args):
    if args.model not in MODELS:
        raise SystemExit("未知模型: %s" % args.model)
    if args.gpu not in GPUS:
        raise SystemExit("未知 GPU: %s" % args.gpu)
    return MODELS[args.model], GPUS[args.gpu]


def cmd_capacity(args):
    (n, layers, hidden, qh, kvh, hd), (gname, peak, bw, mem) = load(args)
    tp = args.tp
    wb = n * BYTES[args.wdtype] / tp
    kvt = kv_bytes_per_token(layers, kvh, hd, args.kvdtype, tp)
    total_mem = mem * 1e9 * tp
    avail = total_mem * args.util - wb * tp

    print("=" * 72)
    print("%s  x TP=%d  @ %s   权重 %s / KV %s" % (args.model, tp, gname, args.wdtype, args.kvdtype))
    print("=" * 72)
    print("参数量            : %.1f B" % (n / 1e9))
    print("权重(单卡)        : %.2f GiB" % (wb / GiB))
    print("权重(全组)        : %.2f GiB  / 显存总量 %.1f GiB" % (wb * tp / GiB, total_mem / GiB))
    if wb * tp >= total_mem * args.util:
        print("!! 权重就已经超预算了，加 TP 或量化权重")
        return
    print("KV 可用空间       : %.2f GiB  (利用率按 %.0f%% 计)" % (avail / GiB, args.util * 100))
    print()
    print("每 token 的 KV    : %.1f KiB (全组) / %.1f KiB (单卡)"
          % (kvt * tp / 1024, kvt / 1024))
    print("GQA 压缩比        : %.0fx   (q_heads %d : kv_heads %d)" % (qh / float(kvh), qh, kvh))
    print()
    seqs = [1024, 4096, 8192, 32768, 131072]
    print("%-12s %14s %14s" % ("序列长度", "单请求KV", "最大并发"))
    print("-" * 44)
    for s in seqs:
        per = kvt * tp * s
        print("%-12d %12.2f GiB %12d" % (s, per / GiB, int(avail / per)))
    print()
    # 带宽侧的并发上限
    bp = peak / bw
    print("显存侧并发上限如上; 但还有第二道闸门——")
    print("打满算力所需 batch ≈ %.0f (机器平衡点)。" % bp)
    s = args.seq
    per = kvt * tp * s
    cap = int(avail / per)
    print("在 seq=%d 时显存只允许 %d 并发。" % (s, cap))
    if cap < bp:
        print(">> 显存先触顶: 你永远到不了算力饱和点, 这台机器在为 KV 打工。")
        print("   对策排序: ①KV 量化到 FP8(并发翻倍) ②换大显存卡 ③前缀缓存复用 ④PD分离")
    else:
        print(">> 带宽先触顶: 继续加并发只会堆高延迟, 吞吐不再涨。")


def cmd_latency(args):
    (n, layers, hidden, qh, kvh, hd), (gname, peak, bw, mem) = load(args)
    tp = args.tp
    wb = n * BYTES[args.wdtype] / tp
    kvt = kv_bytes_per_token(layers, kvh, hd, args.kvdtype, tp)
    P, B = args.prompt, args.bs

    # Prefill: 2*N*tokens FLOPs, compute bound
    f = 2.0 * n * P
    ttft_floor = f / (tp * peak * T) * 1e3
    ttft_real = ttft_floor / args.eff

    # Decode: 每步读 权重 + 活跃KV
    kv_active = kvt * (P + args.gen / 2.0) * B
    step_bytes = wb + kv_active
    tpot_floor = step_bytes / (bw * T) * 1e3
    tpot_real = tpot_floor / args.eff

    print("=" * 72)
    print("%s x TP=%d @ %s   prompt=%d  batch=%d  gen=%d"
          % (args.model, tp, gname, P, B, args.gen))
    print("=" * 72)
    print("\n--- TTFT (首 token 延迟, 算力受限) ---")
    print("  Prefill FLOPs   : %.3e  (= 2 x %.1fB params x %d tokens)" % (f, n / 1e9, P))
    print("  物理下限        : %.1f ms   (TP=%d, 峰值 %.0f TFLOPS/卡)" % (ttft_floor, tp, peak))
    print("  按 %.0f%% 效率   : %.1f ms" % (args.eff * 100, ttft_real))
    print("  >> TTFT 随 prompt 长度【至少】线性增长; attention 的 O(n^2) 会让它更陡。")

    print("\n--- TPOT (每 token 间隔, 带宽受限) ---")
    print("  权重读取        : %.2f GiB" % (wb / GiB))
    print("  活跃 KV 读取    : %.2f GiB  (batch=%d, 平均上下文 %.0f)"
          % (kv_active / GiB, B, P + args.gen / 2.0))
    print("  单步总读取      : %.2f GiB" % (step_bytes / GiB))
    print("  物理下限        : %.2f ms/token  -> %.0f tok/s/流" % (tpot_floor, 1000 / tpot_floor))
    print("  按 %.0f%% 效率   : %.2f ms/token" % (args.eff * 100, tpot_real))
    print("  集群吞吐        : %.0f tok/s" % (B * 1000 / tpot_real))
    ratio = kv_active / step_bytes * 100
    print("  KV 占单步读取   : %.1f%%" % ratio)
    if ratio > 50:
        print("  >> KV 已经超过权重成为主要带宽消耗。此时量化【KV】比量化【权重】更划算,")
        print("     而且 KV 量化对精度的影响通常远小于权重量化。")
    else:
        print("  >> 权重仍是主要带宽消耗。优先考虑权重量化(FP8/INT4)。")

    print("\n--- 端到端 ---")
    e2e = ttft_real + tpot_real * args.gen
    print("  单请求总耗时    : %.0f ms  (TTFT %.0f + %d x %.2f)"
          % (e2e, ttft_real, args.gen, tpot_real))
    print("  Prefill 占比    : %.1f%%" % (ttft_real / e2e * 100))
    if ttft_real / e2e > 0.3:
        print("  >> Prefill 占比高, 典型的长输入短输出(RAG/总结)。")
        print("     此时 Chunked Prefill 或 PD 分离的收益最大。")
    else:
        print("  >> Decode 主导, 典型的对话/推理链负载。优化重心在 batch 和 KV。")


def cmd_prefix(args):
    (n, layers, hidden, qh, kvh, hd), (gname, peak, bw, mem) = load(args)
    tp = args.tp
    kvt = kv_bytes_per_token(layers, kvh, hd, args.kvdtype, tp)
    P = args.prompt
    hit = args.hit

    f_full = 2.0 * n * P
    t_full = f_full / (tp * peak * T) * 1e3 / args.eff
    f_miss = 2.0 * n * P * (1 - hit)
    t_miss = f_miss / (tp * peak * T) * 1e3 / args.eff
    kv_cached = kvt * tp * P * hit

    print("=" * 72)
    print("前缀缓存收益  %s x TP=%d @ %s  prompt=%d  命中率=%.0f%%"
          % (args.model, tp, gname, P, hit * 100))
    print("=" * 72)
    print("  无缓存 TTFT     : %.0f ms" % t_full)
    print("  有缓存 TTFT     : %.0f ms   (只需 prefill 剩下的 %d tokens)"
          % (t_miss, int(P * (1 - hit))))
    print("  TTFT 降低       : %.1f%%" % ((1 - t_miss / t_full) * 100))
    print("  需缓存的 KV     : %.2f GiB / 会话" % (kv_cached / GiB))
    print()
    print("  >> 关键推论: 命中率 %.0f%% 意味着 prefill 算力需求直接降到 %.0f%%。"
          % (hit * 100, (1 - hit) * 100))
    print("     在 Agent / 多轮对话场景, 前缀重合度常常超过 80%,")
    print("     此时决定吞吐的不再是 batch 大小, 而是【路由器能不能把同前缀的请求")
    print("     送到同一个实例】。负载均衡的目标函数从 '谁最闲' 变成 '谁手里有缓存',")
    print("     这是推理系统近两年最重要的一次范式转变。")
    print()
    # 换入换出的盈亏：先算盈亏平衡带宽，再对照各档介质
    recompute_s = 2.0 * n / (tp * peak * T)        # 重算 1 token 的秒数
    kv_per_token = kvt * tp                        # 全组每 token 的 KV 字节
    breakeven = kv_per_token / recompute_s
    print("  --- 缓存取回 vs 就地重算 ---")
    print("  全组每 token KV : %.0f B" % kv_per_token)
    print("  重算 1 token    : %.4f ms" % (recompute_s * 1e3))
    print("  盈亏平衡带宽    : %.1f GB/s  <- 聚合口径, 低于它就不如重算" % (breakeven / 1e9))
    print()
    print("  %-22s %10s %12s %s" % ("介质(聚合带宽)", "GB/s", "取回1token", "判定"))
    print("  " + "-" * 56)
    for lvl, bwt in (("HBM", bw * 1e12), ("DRAM PCIe5 x16", 55e9),
                     ("本地 NVMe 单盘", 7e9), ("本地 NVMe 4盘条带", 28e9),
                     ("远端 RDMA 单条400G", 50e9), ("远端 RDMA 4条多轨", 200e9)):
        t = kv_per_token / bwt * 1e3
        print("  %-22s %10.1f %10.4f ms %s"
              % (lvl, bwt / 1e9, t, "划算" if t < recompute_s * 1e3 else "不如重算"))
    print()
    print("  >> 这张表是 KV 分级存储(LMCache/Mooncake 这一类)的决策依据, 但要注意两点:")
    print("     ① 带宽必须按【聚合】算。TP=%d 时每张卡只取自己那 1/%d 片 KV," % (tp, tp))
    print("        可以并行走各自的盘和网卡。按单设备带宽算会低估一个数量级,")
    print("        从而错误地判定'不如重算'。")
    print("     ② 带宽只是必要条件。真正决定要不要做远端 KV 池的还有:")
    print("        延迟(小块随机读的 IOPS 和尾延迟)、容量单价、以及能否【跨节点共享】——")
    print("        本地盘的缓存只有本机能用, 远端池才能让整个集群复用同一份前缀。")
    print("        这一条才是 Mooncake 这类系统用 DRAM+RDMA 池而非本地 SSD 的主因,")
    print("        不是本地盘带宽不够。")


def cmd_pd(args):
    (n, layers, hidden, qh, kvh, hd), (gname, peak, bw, mem) = load(args)
    tp = args.tp
    kvt = kv_bytes_per_token(layers, kvh, hd, args.kvdtype, tp)
    P = args.prompt
    link = args.link * 1e9 / 8.0   # Gbps -> B/s

    kv_total = kvt * tp * P
    xfer_ms = kv_total / link * 1e3
    prefill_ms = 2.0 * n * P / (tp * peak * T) * 1e3 / args.eff

    print("=" * 72)
    print("PD 分离盈亏  %s x TP=%d @ %s  prompt=%d  互联 %dGbps"
          % (args.model, tp, gname, P, args.link))
    print("=" * 72)
    print("  需搬运的 KV     : %.2f GiB" % (kv_total / GiB))
    print("  搬运耗时        : %.1f ms" % xfer_ms)
    print("  Prefill 本身    : %.1f ms" % prefill_ms)
    print("  搬运/计算 比    : %.1f%%" % (xfer_ms / prefill_ms * 100))
    print()
    if xfer_ms / prefill_ms > 0.25:
        print("  >> 搬运开销已超过 Prefill 的 25%%, PD 分离大概率是负收益。")
        print("     短 prompt 场景尤其如此 —— 这是最常见的误用。")
        print("     先上 Chunked Prefill(同实例内错峰), 比分离简单得多也安全得多。")
    else:
        print("  >> 搬运开销可接受。PD 分离的收益来自:")
        print("     ① Prefill 池和 Decode 池可以用不同的并行度和不同型号的卡")
        print("     ② Decode 不再被长 prefill 打断, TPOT 抖动显著下降")
        print("     ③ 两池可独立扩缩容, 匹配真实的输入/输出长度比")
    print()
    print("  盈亏平衡 prompt 长度 (搬运 = 25% Prefill):")
    # xfer ∝ P, prefill ∝ P, 比值与 P 无关 —— 指出这一点本身就是洞察
    print("    注意: 两者都正比于 P, 所以这个比值【与 prompt 长度无关】,")
    print("    只取决于 (KV每token字节 / 互联带宽) vs (2N/算力)。")
    print("    即: 决定 PD 分离是否划算的是【模型结构和网络】, 不是负载长度。")
    print("    GQA 压缩比越高(KV 越小)、互联越快, PD 分离越划算。")
    print("    MHA 老模型 + 100G 网络 = 永远不要做 PD 分离。")
    print()
    print("  口径说明: 上面按【单条链路】算搬运时间, 是保守口径。")
    print("  若 TP=%d 的每张卡各走一张网卡并行搬运, 搬运时间除以 %d:" % (tp, tp))
    print("    %.1f ms -> %.1f ms, 搬运/计算比 %.1f%% -> %.1f%%"
          % (xfer_ms, xfer_ms / tp, xfer_ms / prefill_ms * 100,
             xfer_ms / tp / prefill_ms * 100))
    print("  所以判断 PD 分离之前, 先确认你的实例有几条可用的 rail ——")
    print("  这一个事实就能让结论从'不划算'翻成'划算'。")


def main():
    p = argparse.ArgumentParser(description="推理容量/延迟/缓存/PD分离计算器")
    sub = p.add_subparsers(dest="cmd")
    for nm in ("capacity", "latency", "prefix", "pd"):
        s = sub.add_parser(nm)
        s.add_argument("--model", default="llama3-70b")
        s.add_argument("--gpu", default="h100")
        s.add_argument("--tp", type=int, default=1)
        s.add_argument("--wdtype", default="bf16", choices=sorted(BYTES))
        s.add_argument("--kvdtype", default="bf16", choices=sorted(BYTES))
        s.add_argument("--util", type=float, default=0.90)
        s.add_argument("--eff", type=float, default=0.55, help="实测效率 / 理论上限")
        s.add_argument("--seq", type=int, default=8192)
        s.add_argument("--prompt", type=int, default=4096)
        s.add_argument("--gen", type=int, default=256)
        s.add_argument("--bs", type=int, default=32)
        s.add_argument("--hit", type=float, default=0.8)
        s.add_argument("--link", type=int, default=400, help="跨机互联 Gbps")
    args = p.parse_args()
    fn = {"capacity": cmd_capacity, "latency": cmd_latency,
          "prefix": cmd_prefix, "pd": cmd_pd}.get(args.cmd)
    if not fn:
        p.print_help()
        return
    fn(args)


if __name__ == "__main__":
    main()
