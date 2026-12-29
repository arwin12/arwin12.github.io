#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tco.py - GPU 集群的成本、电力与利用率计算器

零依赖。到了一定规模，约束条件不是"买不买得到卡"，而是"供不供得上电"。
这个脚本把三件事算清楚：
  1. 一张 GPU 一小时的真实成本是多少？（capex + 电 + 冷 + 网 + 人）
  2. 利用率/碎片率每差一个点，等于多少钱？
  3. 定价到多少才不亏？弹性抢占实例的保本价在哪？

用法:
    python3 tco.py --gpus 1024
    python3 tco.py --gpus 1024 --gpu-capex 30000 --kwh 0.08 --util 0.65
    python3 tco.py --gpus 1024 --compare     # 对比不同利用率/PUE 的影响
"""
import i18n
from i18n import T as _T
import argparse


def main():
    i18n.init_from_argv()
    p = argparse.ArgumentParser(description=_T("GPU 集群 TCO 计算器"))
    p.add_argument("--gpus", type=int, default=1024)
    p.add_argument("--gpu-capex", type=float, default=30000, help=_T("单卡采购价 $ (含整机摊销)"))
    p.add_argument("--gpu-tdp", type=float, default=700, help=_T("单卡 TDP W"))
    p.add_argument("--host-overhead", type=float, default=0.35,
                   help=_T("CPU/内存/网卡/风扇 等占 GPU 功耗的比例"))
    p.add_argument("--pue", type=float, default=1.25, help=_T("数据中心 PUE"))
    p.add_argument("--kwh", type=float, default=0.10, help=_T("电价 $/kWh"))
    p.add_argument("--years", type=float, default=4.0, help=_T("折旧年限"))
    p.add_argument("--net-capex-ratio", type=float, default=0.15,
                   help=_T("网络(IB/RoCE 交换机+光模块)占 GPU capex 的比例"))
    p.add_argument("--ops-per-gpu-year", type=float, default=600,
                   help=_T("运维人力+机位租金 $/GPU/年"))
    p.add_argument("--util", type=float, default=0.70, help=_T("有效利用率(实际跑任务的时间占比)"))
    p.add_argument("--frag", type=float, default=0.08, help=_T("碎片率(调度不出去的空闲卡占比)"))
    p.add_argument("--price", type=float, default=2.50, help=_T("对外售价 $/GPU/小时"))
    p.add_argument("--compare", action="store_true")
    args = p.parse_args()

    G = args.gpus
    HOURS = 8760.0

    # ---------- 功率 ----------
    gpu_w = G * args.gpu_tdp
    node_w = gpu_w * (1 + args.host_overhead)
    facility_w = node_w * args.pue
    print("=" * 72)
    print(_T("规模 %d 卡   TDP %.0fW   PUE %.2f   电价 $%.3f/kWh") % (G, args.gpu_tdp, args.pue, args.kwh))
    print("=" * 72)
    print(_T("\n【电力】"))
    print(_T("  GPU 自身        : %8.0f kW") % (gpu_w / 1000))
    print(_T("  整机(含主机侧)  : %8.0f kW   (+%.0f%%)") % (node_w / 1000, args.host_overhead * 100))
    print(_T("  机房总用电      : %8.0f kW   (x PUE %.2f)") % (facility_w / 1000, args.pue))
    print(_T("  年耗电          : %8.1f GWh") % (facility_w * HOURS / 1e9))
    racks = facility_w / 1000 / 130.0
    print(_T("  按 130kW/柜计    : %8.0f 个机柜  (这个密度必须上液冷)") % racks)
    print(_T("  >> 这是真正的硬约束。拿到卡但拉不来电、改不了散热，卡就只能躺在仓库。"))

    # ---------- 成本 ----------
    capex_gpu = G * args.gpu_capex
    capex_net = capex_gpu * args.net_capex_ratio
    capex = capex_gpu + capex_net
    dep_hr = capex / (args.years * HOURS)
    power_hr = facility_w / 1000 * args.kwh
    ops_hr = G * args.ops_per_gpu_year / HOURS
    total_hr = dep_hr + power_hr + ops_hr

    print(_T("\n【成本 / 小时（全集群）】"))
    print(_T("  折旧            : $%9.2f   (%.0f%%)") % (dep_hr, dep_hr / total_hr * 100))
    print(_T("  电费            : $%9.2f   (%.0f%%)") % (power_hr, power_hr / total_hr * 100))
    print(_T("  运维+机位       : $%9.2f   (%.0f%%)") % (ops_hr, ops_hr / total_hr * 100))
    print("  ---------------------------------")
    print(_T("  合计            : $%9.2f") % total_hr)

    cost_raw = total_hr / G
    print(_T("\n【单卡成本】"))
    print(_T("  裸成本          : $%.3f /GPU/h   (假设 100%% 时间可用)") % cost_raw)

    effective = args.util * (1 - args.frag)
    cost_eff = cost_raw / effective
    print(_T("  有效利用率      : %.1f%%  = 利用率 %.0f%% x (1 - 碎片 %.0f%%)")
          % (effective * 100, args.util * 100, args.frag * 100))
    print(_T("  摊到有效小时    : $%.3f /GPU/h   <- 这才是你真正的成本") % cost_eff)
    print(_T("  售价            : $%.3f /GPU/h") % args.price)
    margin = (args.price - cost_eff) / args.price * 100
    print(_T("  毛利率          : %.1f%%") % margin)
    if margin < 0:
        print(_T("  >> 亏损。不是价格定低了，多半是利用率太低。往下看第二段。"))

    # ---------- 利用率的杠杆 ----------
    print(_T("\n【利用率是最大的杠杆】"))
    print(_T("  %-14s %14s %14s") % (_T("有效利用率"), _T("单卡成本$/h"), _T("毛利率")))
    print("  " + "-" * 44)
    for u in (0.40, 0.50, 0.60, 0.70, 0.80, 0.90):
        c = cost_raw / u
        m = (args.price - c) / args.price * 100
        mark = _T("  <-- 当前") if abs(u - effective) < 0.05 else ""
        print("  %-14s %14.3f %13.1f%%%s" % ("%.0f%%" % (u * 100), c, m, mark))
    print()
    print(_T("  >> 利用率从 60% 提到 80%，单卡成本降 25% —— 这比等下一代卡快得多，"))
    print(_T("     也比压采购价现实得多。而利用率是【调度和产品设计】的问题，不是硬件问题。"))

    # ---------- 碎片 ----------
    print(_T("\n【碎片的代价】"))
    for f in (0.0, 0.05, 0.10, 0.20):
        eff = args.util * (1 - f)
        c = cost_raw / eff
        loss = (c - cost_raw / args.util) * G * HOURS * args.util
        print(_T("  碎片 %4.0f%%  ->  有效利用率 %.1f%%  成本 $%.3f/h  年损失 $%.2f M")
              % (f * 100, eff * 100, c, loss / 1e6))
    print(_T("  >> 碎片来自 gang scheduling：一个 8 卡任务要 8 张卡【同时】就位，"))
    print(_T("     散落在各机的空闲卡凑不成整组，就只能干等。"))
    print(_T("     解法是拓扑感知的装箱 + 定期整理（抢占小任务、迁移），"))
    print(_T("     而不是简单地加卡。"))

    # ---------- 抢占式实例 ----------
    print(_T("\n【弹性/抢占实例的保本价】"))
    marginal = (power_hr / G)  # 边际成本只有电费，折旧是沉没成本
    print(_T("  边际成本(只算电): $%.3f /GPU/h") % marginal)
    print(_T("  >> 对于【本来就要空着】的卡，折旧已经是沉没成本。"))
    print(_T("     任何高于 $%.3f 的价格都是净赚。") % marginal)
    print(_T("     这就是抢占式实例能卖到按需价 1/3 还赚钱的原因，"))
    print(_T("     也是把闲置算力变现的唯一正确定价逻辑。"))
    idle = G * (1 - effective)
    print(_T("  当前闲置 %.0f 卡，若以按需价 30%% 卖出，年增收 $%.2f M")
          % (idle, idle * args.price * 0.3 * HOURS / 1e6))

    if args.compare:
        print(_T("\n【PUE 与电价的敏感性】"))
        print(_T("  %-10s") % _T("PUE\\电价") + "".join("%12s" % ("$%.2f" % k) for k in (0.05, 0.08, 0.10, 0.15, 0.20)))
        print("  " + "-" * 70)
        for pue in (1.05, 1.15, 1.25, 1.40, 1.60):
            row = "  %-10.2f" % pue
            for k in (0.05, 0.08, 0.10, 0.15, 0.20):
                ph = node_w * pue / 1000 * k
                c = (dep_hr + ph + ops_hr) / G / effective
                row += "%12.3f" % c
            print(row)
        print(_T("  >> 单位: $/GPU/有效小时。"))
        print(_T("     PUE 1.6 -> 1.15（上液冷）在 $0.15 电价下每卡每小时省下的钱，"))
        print(_T("     乘以 %d 卡 x 8760 小时，就是液冷改造的投资回报。") % G)


if __name__ == "__main__":
    main()
