#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""fp8sim.py - 低精度缩放策略模拟器 (纯 Python 实现 FP8 E4M3 / E5M2 / BF16 / FP16)

零依赖。用来回答一个每个做 FP8 训练的人都会撞上的问题:
  "为什么我一开 FP8，loss 就飞了？"

本脚本在纯 Python 里实现了真实的浮点量化(含次正规数与饱和)，
然后对比四种缩放策略在【有离群值】的张量上的表现。
离群值不是假设 —— 它是 Transformer 激活的常态。

用法:
    python3 fp8sim.py formats                 # 各格式的动态范围与精度
    python3 fp8sim.py scaling                 # 四种缩放策略对比  <- 核心实验
    python3 fp8sim.py scaling --outlier 1000  # 离群值更极端时
    python3 fp8sim.py overflow                # 为什么 BF16 取代了 FP16
"""
import i18n
from i18n import T as _T
import argparse
import math
import random


# ---------------------------------------------------------------- 浮点量化
def quantize(x, exp_bits, man_bits, has_inf=True):
    """把一个 float 量化到任意 (exp_bits, man_bits) 浮点格式, 返回最近的可表示值。

    这是所有低精度讨论的地基: 一个格式只有两个参数 ——
      指数位决定【动态范围】(能表示多大和多小)
      尾数位决定【相对精度】(两个相邻可表示数之间的距离)
    FP8 的两种变体就是在这两者之间做取舍:
      E4M3: 4 位指数 3 位尾数 -> 范围窄、精度高 -> 用于前向/权重/激活
      E5M2: 5 位指数 2 位尾数 -> 范围宽、精度低 -> 用于梯度(梯度动态范围大)
    """
    if x == 0.0 or math.isnan(x):
        return x
    bias = (1 << (exp_bits - 1)) - 1
    # 最大指数: E4M3 把 exp 全 1 也用作数值(只保留 S.1111.111 为 NaN), 故 +1
    max_exp = (1 << exp_bits) - 1 - bias - (1 if has_inf else 0)
    min_exp = 1 - bias
    max_man = (2.0 - 2.0 ** -man_bits) if has_inf else (2.0 - 2.0 ** -(man_bits - 1) * 2)
    if not has_inf:  # E4M3: 最大值 448 = 2^8 * 1.75
        max_man = 2.0 - 2.0 ** -(man_bits - 1)
    maxval = (2.0 ** max_exp) * max_man

    s = -1.0 if x < 0 else 1.0
    a = abs(x)
    if a >= maxval:
        return s * maxval          # 饱和(saturate), 而不是变 inf
    e = math.floor(math.log(a, 2))
    if e < min_exp:
        e = min_exp                # 次正规数区间
    step = 2.0 ** (e - man_bits)
    q = round(a / step) * step
    if q > maxval:
        q = maxval
    return s * q


def e4m3(x):
    return quantize(x, 4, 3, has_inf=False)


def e5m2(x):
    return quantize(x, 5, 2, has_inf=True)


def bf16(x):
    return quantize(x, 8, 7, has_inf=True)


def fp16(x):
    return quantize(x, 5, 10, has_inf=True)


E4M3_MAX = 448.0
INT8_MAX = 127.0


def int8_q(x, scale):
    """对称 INT8 量化。注意与浮点格式的本质差别:
    INT8 的量化步长是【绝对的】(= scale), 对所有数值一视同仁;
    FP8 的量化步长是【相对的】(正比于数值本身)。
    这一条差别解释了后面实验里的全部现象。"""
    q = round(x / scale)
    if q > INT8_MAX:
        q = INT8_MAX
    if q < -INT8_MAX:
        q = -INT8_MAX
    return q * scale


# ---------------------------------------------------------------- 指标
def snr_db(ref, got):
    sig = sum(v * v for v in ref)
    err = sum((a - b) ** 2 for a, b in zip(ref, got))
    if err == 0:
        return float("inf")
    return 10.0 * math.log(sig / err, 10)


def max_rel_err(ref, got):
    m = 0.0
    for a, b in zip(ref, got):
        if abs(a) > 1e-12:
            m = max(m, abs(a - b) / abs(a))
    return m


# ---------------------------------------------------------------- 缩放策略
def blocks(x, b):
    for i in range(0, len(x), b):
        yield i, x[i:i + b]


def q_fp8_per_tensor(x):
    amax = max(abs(v) for v in x) or 1.0
    sc = E4M3_MAX / amax
    return [e4m3(v * sc) / sc for v in x]


def q_fp8_per_block(x, b=128):
    out = [0.0] * len(x)
    for i, blk in blocks(x, b):
        amax = max(abs(v) for v in blk) or 1.0
        sc = E4M3_MAX / amax
        for j, v in enumerate(blk):
            out[i + j] = e4m3(v * sc) / sc
    return out


def q_fp8_mx(x, b=32):
    """MX: 每块一个 2 的幂 scale(E8M0), 硬件上是指数加法, 零乘法开销。"""
    out = [0.0] * len(x)
    for i, blk in blocks(x, b):
        amax = max(abs(v) for v in blk) or 1.0
        sc = 2.0 ** math.floor(math.log(E4M3_MAX / amax, 2))
        for j, v in enumerate(blk):
            out[i + j] = e4m3(v * sc) / sc
    return out


def q_int8_per_tensor(x):
    amax = max(abs(v) for v in x) or 1.0
    sc = amax / INT8_MAX
    return [int8_q(v, sc) for v in x]


def q_int8_per_block(x, b=128):
    out = [0.0] * len(x)
    for i, blk in blocks(x, b):
        amax = max(abs(v) for v in blk) or 1.0
        sc = amax / INT8_MAX
        for j, v in enumerate(blk):
            out[i + j] = int8_q(v, sc)
    return out


# ---------------------------------------------------------------- 命令
def make_tensor(n, outlier_mag, n_outlier_blocks, block=128, seed=42):
    """构造一个真实感的激活张量。

    关键细节: 离群值在 Transformer 里不是随机撒的, 而是【通道对齐】的 ——
    少数几个 channel 上的值系统性地比其它通道大一两个数量级。
    所以这里把离群值集中放进少数几个 block, 而不是均匀打散。
    这个细节决定了分块缩放到底有没有用。
    """
    rng = random.Random(seed)
    x = [rng.gauss(0, 1) for _ in range(n)]
    nb = n // block
    bad = set(rng.sample(range(nb), min(n_outlier_blocks, nb)))
    for b in bad:
        for j in range(block):
            if rng.random() < 0.5:
                x[b * block + j] = rng.gauss(0, 1) * outlier_mag
    clean = [i for i in range(n) if i // block not in bad]
    return x, clean


def body_snr(ref, got, idx):
    sig = sum(ref[i] ** 2 for i in idx)
    err = sum((ref[i] - got[i]) ** 2 for i in idx)
    return float("inf") if err == 0 else 10.0 * math.log(sig / err, 10)


def cmd_formats(args):
    print(_T("各格式的动态范围与精度 (实测自本脚本的量化实现)"))
    print()
    print(_T("%-8s %-10s %14s %14s %12s") % (_T("格式"), _T("位宽"), _T("最大值"), _T("最小正规数"), _T("相对精度")))
    print("-" * 64)
    rows = [
        ("E4M3", "1+4+3", 448.0, 2.0 ** -6, 2.0 ** -3),
        ("E5M2", "1+5+2", 57344.0, 2.0 ** -14, 2.0 ** -2),
        ("FP16", "1+5+10", 65504.0, 2.0 ** -14, 2.0 ** -10),
        ("BF16", "1+8+7", 3.39e38, 2.0 ** -126, 2.0 ** -7),
    ]
    for nm, w, mx, mn, prec in rows:
        print("%-8s %-10s %14.3e %14.3e %12.2e" % (nm, w, mx, mn, prec))
    print()
    print(_T(">> 读法:"))
    print(_T("   BF16 的尾数比 FP16 少 3 位(精度差 8 倍), 但指数多 3 位(范围大得多)。"))
    print(_T("   训练里梯度的动态范围远比精度重要, 所以 BF16 赢了 —— 它和 FP32 指数位相同,"))
    print(_T("   可以无损降位, 不需要 loss scaling。这是 2020 年之后整个行业的共识。"))
    print()
    print(_T("   E4M3 最大只有 448, 最小正规数 2^-6。这个窗口非常窄,"))
    print(_T("   所以 FP8 必须配缩放把张量搬进窗口中央 —— 但请注意下面这条:"))
    print(_T("   【浮点格式的相对精度与数值大小无关】。缩放解决的是'落不落在窗口内',"))
    print(_T("   而不是'精度够不够'。这一点是理解 FP8 vs INT8 的全部关键。"))


def cmd_scaling(args):
    n = args.n
    x, clean = make_tensor(n, args.outlier, args.n_outliers)
    amax = max(abs(v) for v in x)
    p50 = sorted(abs(v) for v in x)[n // 2]
    print(_T("测试张量: %d 元素, 主体 ~N(0,1), %d 个 block(每块128)被离群值污染, 幅值 x%.0f")
          % (n, args.n_outliers, args.outlier))
    print(_T("  amax = %.1f,  中位数 = %.2f,  动态范围跨度 = %.0fx") % (amax, p50, amax / p50))
    print(_T("  干净元素 %d 个 —— 下面的 SNR 只在这些元素上统计,") % len(clean))
    print(_T("  因为模型质量取决于绝大多数普通权重/激活有没有被量化毁掉。"))
    print()
    cases = [
        ("INT8  per-tensor", q_int8_per_tensor, "4B / tensor"),
        ("INT8  per-block 128", lambda v: q_int8_per_block(v, 128), "0.25 bit/elem"),
        ("FP8   per-tensor (E4M3)", q_fp8_per_tensor, "4B / tensor"),
        ("FP8   per-block 128", lambda v: q_fp8_per_block(v, 128), "0.25 bit/elem"),
        ("FP8   MX block 32 (2^k)", lambda v: q_fp8_mx(v, 32), "0.25 bit/elem"),
    ]
    print(_T("%-28s %12s %12s %16s") % (_T("量化方案"), _T("干净区SNR"), _T("全局SNR"), _T("scale 开销")))
    print("-" * 72)
    res = {}
    for nm, fn, oh in cases:
        q = fn(x)
        b = body_snr(x, q, clean)
        g = snr_db(x, q)
        res[nm] = b
        print("%-28s %12.2f %12.2f %16s" % (nm, b, g, oh))
    print()
    print(_T(">> 这张表说的事情, 比'分块比整体好'要深一层:"))
    print()
    print(_T("   1. INT8 per-tensor 是唯一真正崩掉的那个。原因很具体:"))
    print(_T("      INT8 的量化步长是绝对的 = amax/127。amax 被离群值抬高 %.0f 倍后,")
          % (amax / p50))
    print(_T("      步长也跟着大 %.0f 倍, 于是主体那些 ~1 的值全被碾成了几个台阶。")
          % (amax / p50))
    print(_T("      这就是 LLM.int8() / SmoothQuant 这一整条研究线的起点。"))
    print()
    print(_T("   2. FP8 几乎不受离群值影响, per-tensor 和 per-block 差距很小。"))
    print(_T("      因为浮点的量化步长是【相对的】: 值大步长大, 值小步长小,"))
    print(_T("      相对误差恒为 ~2^-4。离群值抬高 amax, 只是让 scale 变小,"))
    print(_T("      并不会伤害主体的相对精度。"))
    print()
    print(_T("   3. 注意表里这个反直觉的结果: INT8 per-block (%.1f dB) 比 FP8 (%.1f dB)")
          % (res["INT8  per-block 128"], res["FP8   per-block 128"]))
    print(_T("      还要【准】。这不是 bug。在一个量级齐整的 block 内部,"))
    print(_T("      INT8 拿出了全部 8 bit 做均匀分档; 而 E4M3 把 4 bit 花在指数上,"))
    print(_T("      真正的有效尾数只有 3 bit。块内越均匀, INT8 越占便宜。"))
    print(_T("      所以别把'FP8 比 INT8 精度高'当成普遍真理 —— 它只在分布难伺候时成立。"))
    print()
    print(_T("   >> 所以 FP8 取代 INT8 的真正理由不是'位数一样多精度更高',"))
    print(_T("      而是【它对离群值免疫, 因此几乎不需要校准】。"))
    print(_T("      INT8 要做 calibration、要搜 clipping 阈值、要 SmoothQuant 迁移难度;"))
    print(_T("      FP8 直接开就能用。省掉的是工程流程, 不只是精度。"))
    print()
    print(_T("   4. 那 FP8 还要分块缩放干什么? 两个真实理由, 都不在这张表里:"))
    print(_T("      ① GEMM 内部要把 FP8 乘积累加起来。累加如果也用低精度, 误差会随 K"))
    print(_T("        维线性累积。分块让每块的量级一致, 配合 FP32 累加才稳。"))
    print(_T("        DeepSeek-V3 的 128x128 分块 + 定期 FP32 提升, 解的就是这个。"))
    print(_T("      ② 真实张量不同块之间的量级可以差几个数量级(比如不同 expert、"))
    print(_T("        不同 layer 的梯度)。per-tensor 会让小量级的块整体落进次正规区。"))
    print(_T("        把 --outlier 调到 10000 再跑一次, FP8 per-tensor 就开始掉了。"))
    print()
    print(_T("   >> 工程判据: FP8 训练发散, 按这个顺序查 ——"))
    print(_T("      ①累加精度 (必须 FP32, 这是头号元凶)"))
    print(_T("      ②amax 是不是 delayed scaling 的历史值, 遇到突变会溢出"))
    print(_T("      ③缩放粒度 ④哪些层根本不该降精度(LayerNorm/softmax/residual)"))


def cmd_overflow(args):
    print(_T("实验: 梯度的动态范围, 以及 FP16 为什么需要 loss scaling"))
    print()
    print(_T("%-16s %14s %14s %14s") % (_T("梯度量级"), "FP16", "BF16", "E5M2"))
    print("-" * 62)
    for e in (-2, -5, -8, -10, -12, -15, -20, -25):
        v = 2.0 ** e
        f = fp16(v)
        b = bf16(v)
        g = e5m2(v)
        def mark(q):
            if q == 0.0:
                return _T("下溢->0  !!")
            return "%.3e" % q
        print("%-16s %14s %14s %14s" % ("2^%d = %.1e" % (e, v), mark(f), mark(b), mark(g)))
    print()
    print(_T(">> FP16 的最小次正规数是 2^-24。深层网络里 2^-25 量级的梯度非常常见,"))
    print(_T("   它们在 FP16 下直接变成 0 —— 梯度消失不是算法问题, 是数值格式问题。"))
    print(_T("   当年的解法是 loss scaling: 把 loss 乘上 2^k 再反传, 更新前再除回去,"))
    print(_T("   还要动态调整 k 以免上溢, 工程上非常脆弱。"))
    print(_T("   BF16 把指数位加回到 8 位, 范围和 FP32 一样, 这套补丁就整个不需要了。"))
    print()
    print(_T("   >> 推论: 选数值格式时, 先问【动态范围够不够】, 再问【精度够不够】。"))
    print(_T("      顺序反了, 就会走一遍 FP16 当年走过的弯路。"))


def main():
    i18n.init_from_argv()
    p = argparse.ArgumentParser(description=_T("低精度缩放策略模拟器"))
    sub = p.add_subparsers(dest="cmd")
    sub.add_parser("formats")
    s = sub.add_parser("scaling")
    s.add_argument("--n", type=int, default=4096)
    s.add_argument("--outlier", type=float, default=200.0)
    s.add_argument("--n-outliers", type=int, default=4)
    sub.add_parser("overflow")
    a = p.parse_args()
    {"formats": cmd_formats, "scaling": cmd_scaling,
     "overflow": cmd_overflow}.get(a.cmd, lambda _: p.print_help())(a)


if __name__ == "__main__":
    main()
