#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""straggler.py - 慢节点(straggler)检测器

零依赖。同步训练里, 一个掉速 20% 的 rank 会把整个集群拖慢 20%,
但它在任何单卡指标上都可能完全正常 —— 温度正常、利用率 100%、没有 XID。
唯一能抓住它的, 是【逐 rank 的 step time 分布】。

输入格式 (CSV, 无表头或有表头都行):
    step,rank,ms
    0,0,812.3
    0,1,815.0
    ...

用法:
    python3 straggler.py --demo                  # 生成样例数据并分析
    python3 straggler.py steps.csv
    python3 straggler.py steps.csv --threshold 0.05
"""
import i18n
from i18n import T as _T
import argparse
import random
import sys


def median(v):
    v = sorted(v)
    n = len(v)
    if n == 0:
        return 0.0
    return v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2.0


def pct(v, q):
    v = sorted(v)
    if not v:
        return 0.0
    i = min(len(v) - 1, int(len(v) * q))
    return v[i]


def gen_demo(path, ranks=64, steps=200, seed=7):
    """生成一份带 3 种典型故障的样例数据:
       rank 17 - 持续慢 12% (常见: 时钟降频 / PCIe 掉到 x8)
       rank 40 - 偶发尖刺    (常见: ECC 纠错 / 邻居噪声 / 网络重传)
       rank 55 - 慢慢变差    (常见: 显存行重映射累积 / 散热劣化)
    """
    rng = random.Random(seed)
    with open(path, "w") as f:
        f.write("step,rank,ms\n")
        for s in range(steps):
            base = 800.0 + rng.gauss(0, 6)
            for r in range(ranks):
                t = base + rng.gauss(0, 4)
                if r == 17:
                    t *= 1.12
                if r == 40 and rng.random() < 0.06:
                    t *= 1.8
                if r == 55:
                    t *= 1.0 + 0.15 * (s / float(steps))
                f.write("%d,%d,%.2f\n" % (s, r, t))
    return path


def load(path):
    data = {}
    order = []
    with open(path) as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            parts = ln.split(",")
            if len(parts) < 3:
                continue
            try:
                step, rank, ms = int(parts[0]), int(parts[1]), float(parts[2])
            except ValueError:
                continue  # 表头
            if rank not in data:
                data[rank] = []
                order.append(rank)
            data[rank].append((step, ms))
    return data


def bar(frac, width=28):
    n = int(round(frac * width))
    n = max(0, min(width, n))
    return "#" * n + "." * (width - n)


def main():
    i18n.init_from_argv()
    p = argparse.ArgumentParser(description=_T("慢节点检测器"))
    p.add_argument("csv", nargs="?")
    p.add_argument("--demo", action="store_true")
    p.add_argument("--threshold", type=float, default=0.03,
                   help=_T("中位数超过集群中位数这个比例, 判为慢节点"))
    p.add_argument("--top", type=int, default=12)
    args = p.parse_args()

    path = args.csv
    if args.demo:
        path = "straggler_demo.csv"
        gen_demo(path)
        print(_T("已生成样例数据: %s\n") % path)
    if not path:
        p.print_help()
        return

    data = load(path)
    if not data:
        print(_T("没读到数据"))
        return

    stats = {}
    for r, rows in data.items():
        ms = [m for _, m in rows]
        stats[r] = (median(ms), pct(ms, 0.99), max(ms), len(ms))

    cluster_med = median([v[0] for v in stats.values()])
    # 每个 step 的实际耗时 = 该 step 最慢的 rank
    per_step = {}
    for r, rows in data.items():
        for s, m in rows:
            per_step[s] = max(per_step.get(s, 0.0), m)
    wall = sum(per_step.values())
    ideal = cluster_med * len(per_step)

    print("=" * 76)
    print(_T("rank 数 %d   step 数 %d   集群中位 step %.1f ms")
          % (len(stats), len(per_step), cluster_med))
    print("=" * 76)
    print(_T("\n实际墙钟 %.1f s   理想(全部按中位数) %.1f s   损失 %.1f%%")
          % (wall / 1000, ideal / 1000, (wall / ideal - 1) * 100))
    print(_T(">> 同步训练的 step 时间 = 最慢 rank 的时间。这 %.1f%% 就是你白付的钱。")
          % ((wall / ideal - 1) * 100))

    print(_T("\n%-6s %10s %10s %10s %10s  %s") % ("rank", _T("中位"), "p99", _T("最大"), _T("vs集群"), _T("分布")))
    print("-" * 76)
    ranked = sorted(stats.items(), key=lambda kv: -kv[1][0])

    # 先在【全部】rank 上判定, 再决定显示谁。
    # 偶发尖刺的 rank 中位数完全正常, 按中位数排序会把它排到看不见的地方 ——
    # 这正是尖刺型故障在生产里长期被漏掉的原因。
    slow = []
    for r, (med, p99, mx, n) in stats.items():
        dev = med / cluster_med - 1
        if dev > args.threshold:
            slow.append((r, dev, _T("持续")))
        elif p99 / med > 1.25:
            slow.append((r, p99 / med - 1, _T("尖刺")))
    slow.sort(key=lambda x: -x[1])
    slow_kind = dict((r, k) for r, _, k in slow)

    shown = ranked[:args.top]
    extra = [(r, stats[r]) for r, _, k in slow if k == _T("尖刺") and r not in dict(shown)]
    for r, st in shown + extra:
        med, p99, mx, n = st
        dev = med / cluster_med - 1
        k = slow_kind.get(r)
        flag = _T("  <== 持续慢") if k == _T("持续") else (_T("  <== 偶发尖刺") if k == _T("尖刺") else "")
        print("%-6d %10.1f %10.1f %10.1f %9.1f%%  %s%s"
              % (r, med, p99, mx, dev * 100, bar(min(1.0, med / cluster_med / 1.3)), flag))

    # 漂移检测: 前 1/4 和后 1/4 的中位数对比
    print(_T("\n--- 趋势漂移检测 (前 25% 窗口 vs 后 25% 窗口) ---"))
    drift = []
    for r, rows in data.items():
        rows = sorted(rows)
        k = max(1, len(rows) // 4)
        a = median([m for _, m in rows[:k]])
        b = median([m for _, m in rows[-k:]])
        if a > 0 and b / a - 1 > 0.05:
            drift.append((r, a, b, b / a - 1))
    if drift:
        drift.sort(key=lambda x: -x[3])
        for r, a, b, d in drift[:6]:
            print(_T("  rank %-4d  %.1f ms -> %.1f ms  (+%.1f%%)   <== 正在劣化") % (r, a, b, d * 100))
    else:
        print(_T("  未发现明显漂移"))

    print("\n" + "=" * 76)
    print(_T("判读指引"))
    print("=" * 76)
    if not slow and not drift:
        print(_T("  集群均匀, 没有慢节点。性能问题要去别处找(通信/数据/算子)。"))
    for r, d, kind in slow:
        print(_T("\n  rank %d (%s, 偏离 %.1f%%) 排查顺序:") % (r, kind, d * 100))
        if kind == _T("持续"):
            print(_T("    1. nvidia-smi -q -d PERFORMANCE  看 Clocks Throttle Reasons"))
            print(_T("       (SwPowerCap / HwThermalSlowdown 是最常见的两个)"))
            print(_T("    2. nvidia-smi -q | grep -A2 'Link Width'  比对 LnkCap vs LnkSta"))
            print(_T("       PCIe 协商到 x8 或 Gen3 会直接吃掉一半带宽"))
            print(_T("    3. nvidia-smi -q -d ROW_REMAPPER  看是否有行重映射"))
            print(_T("    4. 把这张卡单独拉出来跑 GEMM 微基准, 和同型号比"))
        else:
            print(_T("    1. dmesg -T | grep -i xid       看有没有可恢复的 ECC(XID 94)"))
            print(_T("    2. 检查该节点的网络重传: ethtool -S / ibstat 的 error counter"))
            print(_T("    3. 看是不是和别的任务共享了 NUMA 节点或 PCIe switch"))
    if drift:
        print(_T("\n  有 rank 在持续劣化 —— 这是最该重视的信号。"))
        print(_T("  它通常意味着硬件正在走向失效(散热、显存、供电)。"))
        print(_T("  在它彻底坏掉之前主动把它换下来, 比事后恢复 checkpoint 便宜得多。"))
    print(_T("\n  >> 建议把这个检测做成每 N 个 step 的在线闭环, 而不是事后分析:"))
    print(_T("     自动隔离 + 热备替换, 目标是把故障恢复压到分钟级。"))


if __name__ == "__main__":
    main()
