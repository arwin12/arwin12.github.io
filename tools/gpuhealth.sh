#!/usr/bin/env bash
# gpuhealth.sh - 单机 GPU 巡检：10 分钟内定位 90% 的"这台机器不对劲"
#
# 只读，不改任何配置。在怀疑某台机器慢/不稳时第一个跑的东西。
# 用法: bash gpuhealth.sh [输出文件]
#
# 设计原则：每一项都要能回答"这个数不对会导致什么后果"，
# 而不是把 nvidia-smi 的输出原样倒出来。

set -uo pipefail

# --- 语言选择 / language selection: --lang en 输出英文 ---
LANGOUT=zh
_rest=()
while [ $# -gt 0 ]; do
  case "$1" in
    --lang)   LANGOUT="${2:-zh}"; shift 2 ;;
    --lang=*) LANGOUT="${1#*=}";  shift ;;
    *)        _rest+=("$1");      shift ;;
  esac
done
set -- ${_rest+"${_rest[@]}"}

t() {
  if [ "$LANGOUT" = "en" ]; then
    case "$1" in
      1) printf '%s' "0. Basics" ;;
      2) printf '%s' "time    : " ;;
      3) printf '%s' "host    : " ;;
      4) printf '%s' "kernel  : " ;;
      5) printf '%s' "driver  : " ;;
      6) printf '%s' "1. Per-GPU state" ;;
      7) printf '%s' ">> How to read:" ;;
      8) printf '%s' "   pstate not at P0 for long = not running at full load, or throttled" ;;
      9) printf '%s' "   temperature nearing 85C = HwThermalSlowdown is imminent, costing 10-30%" ;;
      10) printf '%s' "   power.draw pinned to power.limit = power-capped, the most common hidden slowdown" ;;
      11) printf '%s' "   ecc uncorrected nonzero = this GPU's data is no longer trustworthy, pull it now" ;;
      12) printf '%s' "2. Throttle reasons (the number one root cause of stragglers)" ;;
      13) printf '%s' ">> How to read: apart from Idle, any Active line means this GPU is not running at the clock it should." ;;
      14) printf '%s' "   SW Power Cap Active   -> power wall; check power.limit and the system's power delivery" ;;
      15) printf '%s' "   HW Thermal Slowdown   -> cooling; check airflow, coolant flow, inlet temperature" ;;
      16) printf '%s' "   HW Power Brake        -> power protection; check PSU and PDU. This one is the most serious" ;;
      17) printf '%s' "   Sync Boost Active     -> dragged down by another GPU in the same box" ;;
      18) printf '%s' "3. PCIe link negotiation (the most hidden class of performance loss)" ;;
      19) printf '%s' ">> How to read: current must equal max." ;;
      20) printf '%s' "   Negotiated at x8 instead of x16 = host-to-GPU bandwidth is halved," ;;
      21) printf '%s' "   which hits data loading, weight sync and checkpoint writes, while GPU utilization still looks perfectly normal." ;;
      22) printf '%s' "   This is the easiest to miss and the easiest to fix (reseat, change slot, check the riser)." ;;
      23) printf '%s' "   Note: links downshift to save power when idle, so check this under load." ;;
      24) printf '%s' "4. Memory row remapping (the early signal that memory is dying)" ;;
      25) printf '%s' ">> How to read: Pending=Yes needs a GPU reset to take effect; Remapping Failure=Yes means the spare rows are exhausted, replace the card." ;;
      26) printf '%s' "   A growing count of 'Low/None' banks in the histogram = memory is degrading steadily, replace it early." ;;
      27) printf '%s' "5. XID errors (the hardware truth in the kernel log)" ;;
      28) printf '%s' "(no dmesg on this host)" ;;
      29) printf '%s' ">> XID quick reference (grouped by what you do about it, not by number):" ;;
      30) printf '%s' "   13/31  : illegal memory access in the application -- most likely a bug in your kernel, not hardware" ;;
      31) printf '%s' "   48     : double-bit ECC, uncorrectable -- replace the card" ;;
      32) printf '%s' "   63/64  : row remapping event -- record it and watch the trend" ;;
      33) printf '%s' "   74     : NVLink error -- check NVSwitch, backplane, reseat" ;;
      34) printf '%s' "   79     : GPU fell off the bus -- the most serious; usually power or a physical PCIe fault" ;;
      35) printf '%s' "   94     : correctable ECC (contained) -- recoverable, but keep a tally" ;;
      36) printf '%s' "   95     : uncorrectable ECC (uncontained) -- this process's data is corrupted, the job must restart" ;;
      37) printf '%s' "   >> The habit that matters: treat XID as a time series, not an alarm switch." ;;
      38) printf '%s' "      One card going from 0 to 50 XID 94s in a week earns a replacement sooner than a single surprise 48." ;;
      39) printf '%s' "6. Topology and affinity" ;;
      40) printf '%s' ">> How to read: GPU-to-GPU should be NV# (NVLink); SYS means it crosses the CPU and bandwidth drops an order of magnitude." ;;
      41) printf '%s' "   The NIC affinity in the last columns decides whether GPUDirect RDMA can take the short path." ;;
      42) printf '%s' "   If a GPU and its NIC are SYS rather than PIX/PXB, RDMA traffic detours through the CPU," ;;
      43) printf '%s' "   which halves AllReduce bandwidth and shows up in no single-GPU metric at all." ;;
      44) printf '%s' "7. Persistence mode and compute mode" ;;
      45) printf '%s' ">> How to read: persistence_mode must be Enabled." ;;
      46) printf '%s' "   With it off, every CUDA init reloads driver state -- a few hundred ms each time," ;;
      47) printf '%s' "   a clear cold-start penalty for short jobs and frequently respawned inference instances." ;;
      48) printf '%s' "8. NUMA and the CPU side" ;;
      49) printf '%s' "CPU cores  : " ;;
      50) printf '%s' ">> Should be performance. powersave slows CPU-side kernel launch," ;;
      51) printf '%s' "   which can cost double-digit throughput in small-batch inference." ;;
      52) printf '%s' "THP        : " ;;
      53) printf '%s' "9. The one-line verdict" ;;
      54) printf '%s' "Read the output above in this order:" ;;
      55) printf '%s' "  Section 2 has Active       -> fix throttling first, everything else is secondary" ;;
      56) printf '%s' "  Section 3 current != max   -> fix the link first" ;;
      57) printf '%s' "  Section 5 has 48/79/95     -> this machine should not keep running jobs" ;;
      58) printf '%s' "  Section 6 GPU-NIC is SYS   -> topology has already capped your communication performance" ;;
      59) printf '%s' "  all clean                  -> the problem is not this machine; go look at straggler.py and NCCL" ;;
      76) printf '%s' "nvidia-smi not found; the remaining checks cannot run" ;;
      77) printf '%s' "(this GPU does not support row remapper queries)" ;;
      78) printf '%s' "(no XID records, or root is required)" ;;
      79) printf '%s' "unreadable" ;;
    esac
  else
    case "$1" in
      1) printf '%s' "0. 基本信息" ;;
      2) printf '%s' "时间    : " ;;
      3) printf '%s' "主机    : " ;;
      4) printf '%s' "内核    : " ;;
      5) printf '%s' "驱动    : " ;;
      6) printf '%s' "1. 卡的基本状态" ;;
      7) printf '%s' ">> 判读：" ;;
      8) printf '%s' "   pstate 长期不在 P0 = 没在满负荷跑，或被降频了" ;;
      9) printf '%s' "   temperature 逼近 85C = 即将触发 HwThermalSlowdown，性能会掉 10~30%" ;;
      10) printf '%s' "   power.draw 贴着 power.limit = 被功耗墙限制，这是最常见的隐性降速" ;;
      11) printf '%s' "   ecc uncorrected 非 0 = 这张卡的数据已经不可信，立刻下线" ;;
      12) printf '%s' "2. 降频原因（这是慢节点的头号根因）" ;;
      13) printf '%s' ">> 判读：除 Idle 外，任何一项为 Active 都说明这张卡没跑在该有的频率上。" ;;
      14) printf '%s' "   SW Power Cap Active   -> 功耗墙，查 power.limit 设置和整机供电" ;;
      15) printf '%s' "   HW Thermal Slowdown   -> 散热，查风道/液冷流量/进风温度" ;;
      16) printf '%s' "   HW Power Brake        -> 供电保护，查 PSU 和 PDU，这个最严重" ;;
      17) printf '%s' "   Sync Boost Active     -> 被同机其它卡拖着一起降频" ;;
      18) printf '%s' "3. PCIe 链路协商（最隐蔽的一类性能损失）" ;;
      19) printf '%s' ">> 判读：current 必须等于 max。" ;;
      20) printf '%s' "   协商成 x8 而不是 x16 = 主机到 GPU 的带宽直接减半，" ;;
      21) printf '%s' "   影响数据加载、权重同步、checkpoint 写入，但 GPU 利用率看起来完全正常。" ;;
      22) printf '%s' "   这是最容易漏、也最容易修（重插/换槽/查 riser）的一类问题。" ;;
      23) printf '%s' "   注意：空闲时链路会自动降速省电，要在有负载时查才准。" ;;
      24) printf '%s' "4. 显存行重映射（显存正在坏掉的早期信号）" ;;
      25) printf '%s' ">> 判读：Pending=Yes 需要重启 GPU 才生效；Remapping Failure=Yes 说明备用行用完了，换卡。" ;;
      26) printf '%s' "   Histogram 里 'Low/None' 的 bank 数量在增长 = 显存在持续劣化，提前换。" ;;
      27) printf '%s' "5. XID 错误（内核日志里的硬件真相）" ;;
      28) printf '%s' "（本机无 dmesg）" ;;
      29) printf '%s' ">> XID 分类速查（按处理方式分，不是按编号背）：" ;;
      30) printf '%s' "   13/31  : 应用层非法访存 —— 大概率是你的 kernel 的 bug，不是硬件问题" ;;
      31) printf '%s' "   48     : 双比特 ECC，不可纠正 —— 换卡" ;;
      32) printf '%s' "   63/64  : 行重映射事件 —— 记录并观察趋势" ;;
      33) printf '%s' "   74     : NVLink 错误 —— 查 NVSwitch / 背板 / 重插" ;;
      34) printf '%s' "   79     : GPU 掉出总线 —— 最严重，通常是供电或 PCIe 物理问题" ;;
      35) printf '%s' "   94     : 可纠正的 ECC（contained）—— 可恢复，但要记账" ;;
      36) printf '%s' "   95     : 不可纠正的 ECC（uncontained）—— 该进程数据已污染，必须重启任务" ;;
      37) printf '%s' "   >> 关键习惯：把 XID 做成时间序列而不是告警开关。" ;;
      38) printf '%s' "      同一张卡一周内 94 从 0 涨到 50，比突然来一次 48 更值得你提前换它。" ;;
      39) printf '%s' "6. 拓扑与亲和性" ;;
      40) printf '%s' ">> 判读：GPU 之间应该是 NV# （NVLink）；出现 SYS 表示要穿过 CPU，带宽掉一个数量级。" ;;
      41) printf '%s' "   最后几列的 NIC 亲和性决定了 GPUDirect RDMA 能不能走最短路径。" ;;
      42) printf '%s' "   GPU 和它的 NIC 之间如果是 SYS 而不是 PIX/PXB，RDMA 流量要绕 CPU，" ;;
      43) printf '%s' "   这会让 AllReduce 带宽腰斩，而且在任何单卡指标上都看不出来。" ;;
      44) printf '%s' "7. 持久化模式与计算模式" ;;
      45) printf '%s' ">> 判读：persistence_mode 必须是 Enabled。" ;;
      46) printf '%s' "   关闭时每次 CUDA 初始化要重新加载驱动状态，单次几百毫秒，" ;;
      47) printf '%s' "   对短任务和频繁拉起的推理实例是明显的冷启动惩罚。" ;;
      48) printf '%s' "8. NUMA 与 CPU 侧" ;;
      49) printf '%s' "CPU 核心数 : " ;;
      50) printf '%s' ">> 应该是 performance。powersave 会让 CPU 侧的 kernel launch 变慢，" ;;
      51) printf '%s' "   在小 batch 推理里能吃掉两位数的吞吐。" ;;
      52) printf '%s' "透明大页   : " ;;
      53) printf '%s' "9. 一句话结论" ;;
      54) printf '%s' "按下面顺序看上面的输出：" ;;
      55) printf '%s' "  第 2 节有 Active        -> 先解决降频，其它都是次要的" ;;
      56) printf '%s' "  第 3 节 current != max  -> 先修链路" ;;
      57) printf '%s' "  第 5 节有 48/79/95      -> 这台机器不该继续跑任务" ;;
      58) printf '%s' "  第 6 节 GPU-NIC 是 SYS  -> 通信性能的天花板已经被拓扑锁死" ;;
      59) printf '%s' "  都正常                  -> 问题不在这台机器，去查 straggler.py 和 NCCL" ;;
      76) printf '%s' "没有 nvidia-smi，后面的检查无法进行" ;;
      77) printf '%s' "（该卡不支持 row remapper 查询）" ;;
      78) printf '%s' "（无 XID 记录，或需要 root 权限）" ;;
      79) printf '%s' "不可读" ;;
    esac
  fi
}
OUT="${1:-/dev/stdout}"

say() { printf '%s\n' "$*" >>"$OUT"; }
hdr() { say ""; say "=============================================================="; say "$*"; say "=============================================================="; }

[ "$OUT" != "/dev/stdout" ] && : >"$OUT"

hdr "$(t 1)"
say "$(t 2)$(date -Is)"
say "$(t 3)$(hostname)"
say "$(t 4)$(uname -r)"
command -v nvidia-smi >/dev/null || { say "!! $(t 76)"; exit 1; }
say "$(t 5)$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)"
say "CUDA    : $(nvidia-smi | grep -o 'CUDA Version: [0-9.]*' | head -1)"

hdr "$(t 6)"
nvidia-smi --query-gpu=index,name,pstate,temperature.gpu,power.draw,power.limit,utilization.gpu,memory.used,memory.total,ecc.errors.uncorrected.volatile.total \
  --format=csv >>"$OUT" 2>&1
say ""
say "$(t 7)"
say "$(t 8)"
say "$(t 9)"
say "$(t 10)"
say "$(t 11)"

hdr "$(t 12)"
nvidia-smi -q -d PERFORMANCE 2>/dev/null | grep -E 'GPU [0-9]|Clocks (Event|Throttle) Reasons|Idle|Applications Clocks Setting|SW Power Cap|HW Slowdown|HW Thermal|HW Power Brake|Sync Boost|SW Thermal|Display Clock' >>"$OUT" 2>&1
say ""
say "$(t 13)"
say "$(t 14)"
say "$(t 15)"
say "$(t 16)"
say "$(t 17)"

hdr "$(t 18)"
nvidia-smi --query-gpu=index,pcie.link.gen.max,pcie.link.gen.current,pcie.link.width.max,pcie.link.width.current \
  --format=csv >>"$OUT" 2>&1
say ""
say "$(t 19)"
say "$(t 20)"
say "$(t 21)"
say "$(t 22)"
say "$(t 23)"

hdr "$(t 24)"
nvidia-smi -q -d ROW_REMAPPER 2>/dev/null | grep -E 'GPU [0-9]|Correctable Error|Uncorrectable Error|Pending|Remapping Failure|Histogram|None|Partial|Max|High|Low' >>"$OUT" 2>&1 || say "$(t 77)"
say ""
say "$(t 25)"
say "$(t 26)"

hdr "$(t 27)"
if command -v dmesg >/dev/null 2>&1; then
  dmesg -T 2>/dev/null | grep -i xid | tail -40 >>"$OUT" 2>&1 || say "$(t 78)"
else
  say "$(t 28)"
fi
say ""
say "$(t 29)"
say "$(t 30)"
say "$(t 31)"
say "$(t 32)"
say "$(t 33)"
say "$(t 34)"
say "$(t 35)"
say "$(t 36)"
say "$(t 37)"
say "$(t 38)"

hdr "$(t 39)"
nvidia-smi topo -m >>"$OUT" 2>&1
say ""
say "$(t 40)"
say "$(t 41)"
say "$(t 42)"
say "$(t 43)"

hdr "$(t 44)"
nvidia-smi --query-gpu=index,persistence_mode,compute_mode,mig.mode.current --format=csv >>"$OUT" 2>&1
say ""
say "$(t 45)"
say "$(t 46)"
say "$(t 47)"

hdr "$(t 48)"
if [ -r /proc/cpuinfo ]; then
  say "$(t 49)$(grep -c ^processor /proc/cpuinfo)"
fi
command -v numactl >/dev/null && numactl -H 2>/dev/null | head -20 >>"$OUT"
for g in /sys/class/drm/card*/device/numa_node; do
  [ -r "$g" ] && say "$g = $(cat "$g")"
done 2>/dev/null
say ""
if [ -r /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor ]; then
  say "CPU governor: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)"
  say "$(t 50)"
  say "$(t 51)"
fi
say "$(t 52)$(cat /sys/kernel/mm/transparent_hugepage/enabled 2>/dev/null || echo "$(t 79)")"

hdr "$(t 53)"
say "$(t 54)"
say "$(t 55)"
say "$(t 56)"
say "$(t 57)"
say "$(t 58)"
say "$(t 59)"
