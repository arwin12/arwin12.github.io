#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""roofline.py - 机器平衡点与算子 Roofline 判定器

零依赖（纯标准库，Python 3.7+）。

用法:
    python3 roofline.py balance
    python3 roofline.py gemm -M 4096 -N 4096 -K 4096 --gpu h100
    python3 roofline.py gemm -M 1 -N 8192 -K 8192 --gpu h100      # Decode 里的 GEMV
    python3 roofline.py decode --params 70e9 --gpu h100 --tp 2 --bs 32
    python3 roofline.py attn --seq 4096 --batch 1 --heads 32 --dim 128 --gpu h100

所有算力均为【稠密】(dense) 值。厂商标称里带 * 的通常是 2:4 稀疏，要除以 2。
"""
import i18n
from i18n import T as _T
import argparse

T = 1e12

# name, dense TFLOPS by dtype, HBM TB/s, capacity GB
GPUS = {
    "v100":   ("V100 SXM2 32GB",   {"fp16": 125,  "fp32": 15.7},                          0.900,  32),
    "a100":   ("A100 SXM 80GB",    {"bf16": 312,  "fp16": 312,  "tf32": 156, "int8": 624}, 2.039,  80),
    "h100":   ("H100 SXM 80GB",    {"bf16": 989,  "fp16": 989,  "tf32": 495, "fp8": 1979}, 3.350,  80),
    "h200":   ("H200 SXM 141GB",   {"bf16": 989,  "fp16": 989,  "tf32": 495, "fp8": 1979}, 4.800, 141),
    "b200":   ("B200 SXM 192GB",   {"bf16": 2250, "fp8": 4500,  "fp4": 9000},              8.000, 192),
    # MI300X 的 1307 有口径争议: AMD 单卡数据表把它放在标着 "with sparsity" 的表里,
    # 而主题演讲脚注给 750W OAM 的 BF16 峰值是 980.6 TFLOPS。第三方(SemiAnalysis)
    # 按 1307 稠密列。拿它做性能预算前请按自己的卡实测, 不要直接引用。
    "mi300x": ("AMD MI300X 192GB", {"bf16": 1307, "fp16": 1307, "fp8": 2615},              5.300, 192),
}

DTYPE_BYTES = {"fp32": 4, "tf32": 4, "bf16": 2, "fp16": 2, "fp8": 1, "int8": 1, "fp4": 0.5}


def gpu(key):
    if key not in GPUS:
        raise SystemExit(_T("未知 GPU: %s，可选: %s") % (key, ", ".join(GPUS)))
    return GPUS[key]


def pick_dtype(flops, dtype):
    if dtype in flops:
        return dtype, flops[dtype]
    # 回退到该卡最高精度档
    d = sorted(flops, key=lambda k: -flops[k])[0]
    return d, flops[d]


def cmd_balance(args):
    print(_T("机器平衡点 = 稠密峰值算力 / HBM 带宽  (单位 FLOP/Byte)"))
    print(_T("含义: 每从显存搬 1 字节，至少要做这么多次浮点运算，才可能打满算力。"))
    print()
    print(_T("%-20s %-8s %10s %9s %10s %8s") % ("GPU", "dtype", "TFLOPS", "TB/s", _T("平衡点"), _T("显存GB")))
    print("-" * 70)
    for k in GPUS:
        name, flops, bw, mem = GPUS[k]
        for d in ("bf16", "fp16"):
            if d in flops:
                bp = flops[d] / bw
                print("%-20s %-8s %10.0f %9.3f %10.0f %8d" % (name, d, flops[d], bw, bp, mem))
                break
    print()
    print(_T("对照: Decode 阶段读 BF16 权重做 GEMV，算术强度恒为 1 FLOP/Byte"))
    print(_T("      (每个 2 字节的权重元素只参与 1 次乘加 = 2 FLOP)。"))
    print()
    print(_T("注: MI300X 的 1307 TFLOPS 存在口径争议(见源码注释), 其平衡点仅供参考。"))
    print(_T("      所以 batch=1 的 Decode 在 H100 上最多只能用到峰值算力的 1/295。"))
    print(_T("      把 batch 堆到平衡点附近，才是 Decode 唯一的提效途径。"))


def report(ai, peak_tflops, bw_tbs, flops_total, bytes_total, label):
    bp = peak_tflops / bw_tbs
    bound = "COMPUTE" if ai >= bp else "MEMORY"
    t_c = flops_total / (peak_tflops * T)
    t_m = bytes_total / (bw_tbs * T)
    t = max(t_c, t_m)
    achieved = flops_total / t / T
    print("  %s" % label)
    print("  FLOPs           : %.3e" % flops_total)
    print(_T("  显存读写        : %.3e B (%.2f GiB)") % (bytes_total, bytes_total / 2**30))
    print(_T("  算术强度        : %.2f FLOP/Byte") % ai)
    print(_T("  机器平衡点      : %.1f FLOP/Byte") % bp)
    print(_T("  判定            : %s-BOUND") % bound)
    print(_T("  理论下限耗时    : %.3f ms  (算力侧 %.3f ms / 带宽侧 %.3f ms)")
          % (t * 1e3, t_c * 1e3, t_m * 1e3))
    print(_T("  可达算力        : %.1f TFLOPS  = 峰值的 %.1f%%") % (achieved, achieved / peak_tflops * 100))
    if bound == "MEMORY":
        print(_T("  >> 优化方向: 提高复用(增大 batch/融合算子/量化权重)，而不是换更强的卡。"))
    else:
        print(_T("  >> 优化方向: Tensor Core 利用率、tile 尺寸、流水线深度。"))


def cmd_gemm(args):
    name, flops, bw, mem = gpu(args.gpu)
    d, peak = pick_dtype(flops, args.dtype)
    b = DTYPE_BYTES[d]
    M, N, K = args.M, args.N, args.K
    f = 2.0 * M * N * K
    byt = b * (M * K + K * N + M * N)
    ai = f / byt
    print(_T("\n[%s @ %s 稠密 %.0f TFLOPS / %.3f TB/s]") % (name, d, peak, bw))
    report(ai, peak, bw, f, byt, "GEMM  M=%d N=%d K=%d" % (M, N, K))
    print(_T("  注: 理想算术强度 ~ M*N*K/(MK+KN+MN)。三维都大才可能 compute-bound；"))
    print(_T("      M=1 (Decode 的 GEMV) 时算术强度趋近 1/b，必然 memory-bound。\n"))


def cmd_decode(args):
    name, flops, bw, mem = gpu(args.gpu)
    d, peak = pick_dtype(flops, args.dtype)
    b = DTYPE_BYTES[d]
    Nparam = args.params
    tp = args.tp
    bs = args.bs

    w_bytes = Nparam * b / tp
    # 每个 token 每步: 2 FLOP/param (一次乘加)
    f = 2.0 * Nparam * bs / tp
    byt = w_bytes  # 权重读取主导；KV 另算
    ai = f / byt
    peak_eff = peak * 1.0
    print("\n[%s x TP=%d @ %s]" % (name, tp, d))
    print(_T("  模型参数        : %.1f B") % (Nparam / 1e9))
    print(_T("  单卡权重        : %.2f GiB (显存 %d GB)") % (w_bytes / 2**30, mem))
    if w_bytes / 2**30 > mem * 0.93:
        print(_T("  !! 权重已超过单卡可用显存，需要更大的 TP 或更低精度"))
    report(ai, peak_eff, bw, f, byt, _T("Decode 单步  batch=%d") % bs)
    tpot = (w_bytes / (bw * T)) * 1e3
    print(_T("  TPOT 带宽下限   : %.2f ms/token  -> 单流上限 %.0f tok/s") % (tpot, 1000.0 / tpot))
    print(_T("  集群吞吐上限    : %.0f tok/s (batch=%d 全部受益于同一次权重读取)") % (bs * 1000.0 / tpot, bs))
    bp = peak / bw
    print(_T("  打满算力所需 batch ≈ %.0f  (= 机器平衡点)") % bp)
    print(_T("  注: batch 翻倍不增加权重读取量，这是 Continuous Batching 的全部经济学来源。\n"))


def cmd_attn(args):
    name, flops, bw, mem = gpu(args.gpu)
    d, peak = pick_dtype(flops, args.dtype)
    b = DTYPE_BYTES[d]
    s, bsz, h, dim = args.seq, args.batch, args.heads, args.dim
    # QK^T + PV: 各 2*b*h*s*s*dim
    f = 2 * 2.0 * bsz * h * s * s * dim
    qkv = 3.0 * bsz * h * s * dim * b
    out = 1.0 * bsz * h * s * dim * b
    naive_mat = 2.0 * bsz * h * s * s * b   # 朴素实现要把 S 矩阵写回再读
    print("\n[%s @ %s]  Attention seq=%d batch=%d heads=%d dim=%d" % (name, d, s, bsz, h, dim))
    print(_T("\n--- 朴素实现 (物化 attention 矩阵) ---"))
    report(f / (qkv + out + naive_mat), peak, bw, f, qkv + out + naive_mat, "naive")
    print(_T("\n--- FlashAttention (分块, 不物化 S) ---"))
    report(f / (qkv + out), peak, bw, f, qkv + out, "flash")
    print(_T("\n  这就是 FlashAttention 的全部秘密: FLOPs 一点没少, 甚至因为重算还多了;"))
    print(_T("  但 O(s^2) 的显存读写被消掉了, 算术强度从 ~%.1f 提到 ~%.1f。")
          % (f / (qkv + out + naive_mat), f / (qkv + out)))
    print(_T("  序列越长, 这个比值差距越大 —— 这是一次典型的 '用算力换带宽'。\n"))


def main():
    i18n.init_from_argv()
    p = argparse.ArgumentParser(description=_T("机器平衡点与 Roofline 判定器"))
    sub = p.add_subparsers(dest="cmd")

    sub.add_parser("balance", help=_T("打印各代 GPU 的机器平衡点"))

    g = sub.add_parser("gemm", help=_T("GEMM 的 roofline 判定"))
    g.add_argument("-M", type=int, required=True)
    g.add_argument("-N", type=int, required=True)
    g.add_argument("-K", type=int, required=True)
    g.add_argument("--gpu", default="h100")
    g.add_argument("--dtype", default="bf16")

    dc = sub.add_parser("decode", help=_T("Decode 阶段 roofline 与 TPOT 下限"))
    dc.add_argument("--params", type=float, required=True, help=_T("参数量, 如 70e9"))
    dc.add_argument("--gpu", default="h100")
    dc.add_argument("--dtype", default="bf16")
    dc.add_argument("--tp", type=int, default=1)
    dc.add_argument("--bs", type=int, default=1)

    a = sub.add_parser("attn", help=_T("Attention: 朴素 vs FlashAttention"))
    a.add_argument("--seq", type=int, default=4096)
    a.add_argument("--batch", type=int, default=1)
    a.add_argument("--heads", type=int, default=32)
    a.add_argument("--dim", type=int, default=128)
    a.add_argument("--gpu", default="h100")
    a.add_argument("--dtype", default="bf16")

    args = p.parse_args()
    if args.cmd == "balance":
        cmd_balance(args)
    elif args.cmd == "gemm":
        cmd_gemm(args)
    elif args.cmd == "decode":
        cmd_decode(args)
    elif args.cmd == "attn":
        cmd_attn(args)
    else:
        p.print_help()


if __name__ == "__main__":
    main()
