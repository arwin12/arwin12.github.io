#!/usr/bin/env bash
# gpuhealth.sh - 单机 GPU 巡检：10 分钟内定位 90% 的"这台机器不对劲"
#
# 只读，不改任何配置。在怀疑某台机器慢/不稳时第一个跑的东西。
# 用法: bash gpuhealth.sh [输出文件]
#
# 设计原则：每一项都要能回答"这个数不对会导致什么后果"，
# 而不是把 nvidia-smi 的输出原样倒出来。

set -uo pipefail
OUT="${1:-/dev/stdout}"

say() { printf '%s\n' "$*" >>"$OUT"; }
hdr() { say ""; say "=============================================================="; say "$*"; say "=============================================================="; }

[ "$OUT" != "/dev/stdout" ] && : >"$OUT"

hdr "0. 基本信息"
say "时间    : $(date -Is)"
say "主机    : $(hostname)"
say "内核    : $(uname -r)"
command -v nvidia-smi >/dev/null || { say "!! 没有 nvidia-smi，后面的检查无法进行"; exit 1; }
say "驱动    : $(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)"
say "CUDA    : $(nvidia-smi | grep -o 'CUDA Version: [0-9.]*' | head -1)"

hdr "1. 卡的基本状态"
nvidia-smi --query-gpu=index,name,pstate,temperature.gpu,power.draw,power.limit,utilization.gpu,memory.used,memory.total,ecc.errors.uncorrected.volatile.total \
  --format=csv >>"$OUT" 2>&1
say ""
say ">> 判读："
say "   pstate 长期不在 P0 = 没在满负荷跑，或被降频了"
say "   temperature 逼近 85C = 即将触发 HwThermalSlowdown，性能会掉 10~30%"
say "   power.draw 贴着 power.limit = 被功耗墙限制，这是最常见的隐性降速"
say "   ecc uncorrected 非 0 = 这张卡的数据已经不可信，立刻下线"

hdr "2. 降频原因（这是慢节点的头号根因）"
nvidia-smi -q -d PERFORMANCE 2>/dev/null | grep -E 'GPU [0-9]|Clocks (Event|Throttle) Reasons|Idle|Applications Clocks Setting|SW Power Cap|HW Slowdown|HW Thermal|HW Power Brake|Sync Boost|SW Thermal|Display Clock' >>"$OUT" 2>&1
say ""
say ">> 判读：除 Idle 外，任何一项为 Active 都说明这张卡没跑在该有的频率上。"
say "   SW Power Cap Active   -> 功耗墙，查 power.limit 设置和整机供电"
say "   HW Thermal Slowdown   -> 散热，查风道/液冷流量/进风温度"
say "   HW Power Brake        -> 供电保护，查 PSU 和 PDU，这个最严重"
say "   Sync Boost Active     -> 被同机其它卡拖着一起降频"

hdr "3. PCIe 链路协商（最隐蔽的一类性能损失）"
nvidia-smi --query-gpu=index,pcie.link.gen.max,pcie.link.gen.current,pcie.link.width.max,pcie.link.width.current \
  --format=csv >>"$OUT" 2>&1
say ""
say ">> 判读：current 必须等于 max。"
say "   协商成 x8 而不是 x16 = 主机到 GPU 的带宽直接减半，"
say "   影响数据加载、权重同步、checkpoint 写入，但 GPU 利用率看起来完全正常。"
say "   这是最容易漏、也最容易修（重插/换槽/查 riser）的一类问题。"
say "   注意：空闲时链路会自动降速省电，要在有负载时查才准。"

hdr "4. 显存行重映射（显存正在坏掉的早期信号）"
nvidia-smi -q -d ROW_REMAPPER 2>/dev/null | grep -E 'GPU [0-9]|Correctable Error|Uncorrectable Error|Pending|Remapping Failure|Histogram|None|Partial|Max|High|Low' >>"$OUT" 2>&1 || say "（该卡不支持 row remapper 查询）"
say ""
say ">> 判读：Pending=Yes 需要重启 GPU 才生效；Remapping Failure=Yes 说明备用行用完了，换卡。"
say "   Histogram 里 'Low/None' 的 bank 数量在增长 = 显存在持续劣化，提前换。"

hdr "5. XID 错误（内核日志里的硬件真相）"
if command -v dmesg >/dev/null 2>&1; then
  dmesg -T 2>/dev/null | grep -i xid | tail -40 >>"$OUT" 2>&1 || say "（无 XID 记录，或需要 root 权限）"
else
  say "（本机无 dmesg）"
fi
say ""
say ">> XID 分类速查（按处理方式分，不是按编号背）："
say "   13/31  : 应用层非法访存 —— 大概率是你的 kernel 的 bug，不是硬件问题"
say "   48     : 双比特 ECC，不可纠正 —— 换卡"
say "   63/64  : 行重映射事件 —— 记录并观察趋势"
say "   74     : NVLink 错误 —— 查 NVSwitch / 背板 / 重插"
say "   79     : GPU 掉出总线 —— 最严重，通常是供电或 PCIe 物理问题"
say "   94     : 可纠正的 ECC（contained）—— 可恢复，但要记账"
say "   95     : 不可纠正的 ECC（uncontained）—— 该进程数据已污染，必须重启任务"
say "   >> 关键习惯：把 XID 做成时间序列而不是告警开关。"
say "      同一张卡一周内 94 从 0 涨到 50，比突然来一次 48 更值得你提前换它。"

hdr "6. 拓扑与亲和性"
nvidia-smi topo -m >>"$OUT" 2>&1
say ""
say ">> 判读：GPU 之间应该是 NV# （NVLink）；出现 SYS 表示要穿过 CPU，带宽掉一个数量级。"
say "   最后几列的 NIC 亲和性决定了 GPUDirect RDMA 能不能走最短路径。"
say "   GPU 和它的 NIC 之间如果是 SYS 而不是 PIX/PXB，RDMA 流量要绕 CPU，"
say "   这会让 AllReduce 带宽腰斩，而且在任何单卡指标上都看不出来。"

hdr "7. 持久化模式与计算模式"
nvidia-smi --query-gpu=index,persistence_mode,compute_mode,mig.mode.current --format=csv >>"$OUT" 2>&1
say ""
say ">> 判读：persistence_mode 必须是 Enabled。"
say "   关闭时每次 CUDA 初始化要重新加载驱动状态，单次几百毫秒，"
say "   对短任务和频繁拉起的推理实例是明显的冷启动惩罚。"

hdr "8. NUMA 与 CPU 侧"
if [ -r /proc/cpuinfo ]; then
  say "CPU 核心数 : $(grep -c ^processor /proc/cpuinfo)"
fi
command -v numactl >/dev/null && numactl -H 2>/dev/null | head -20 >>"$OUT"
for g in /sys/class/drm/card*/device/numa_node; do
  [ -r "$g" ] && say "$g = $(cat "$g")"
done 2>/dev/null
say ""
if [ -r /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor ]; then
  say "CPU governor: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)"
  say ">> 应该是 performance。powersave 会让 CPU 侧的 kernel launch 变慢，"
  say "   在小 batch 推理里能吃掉两位数的吞吐。"
fi
say "透明大页   : $(cat /sys/kernel/mm/transparent_hugepage/enabled 2>/dev/null || echo '不可读')"

hdr "9. 一句话结论"
say "按下面顺序看上面的输出："
say "  第 2 节有 Active        -> 先解决降频，其它都是次要的"
say "  第 3 节 current != max  -> 先修链路"
say "  第 5 节有 48/79/95      -> 这台机器不该继续跑任务"
say "  第 6 节 GPU-NIC 是 SYS  -> 通信性能的天花板已经被拓扑锁死"
say "  都正常                  -> 问题不在这台机器，去查 straggler.py 和 NCCL"
