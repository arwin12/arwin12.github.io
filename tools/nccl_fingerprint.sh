#!/usr/bin/env bash
# nccl_fingerprint.sh - 给你的集群建立通信性能指纹
#
# 为什么需要它：
#   升级驱动、换 NCCL 版本、改拓扑、动一次交换机配置之后，
#   "感觉变慢了" 是没有说服力的。有基线才有对话。
#   能在故障会上拿出历史基线数据的人，说话分量完全不同。
#
# 依赖: nccl-tests (https://github.com/NVIDIA/nccl-tests)
# 用法:
#   bash nccl_fingerprint.sh baseline        # 建立基线
#   bash nccl_fingerprint.sh check           # 跑一次并和基线比对
#   NP=16 HOSTS=node1,node2 bash nccl_fingerprint.sh baseline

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
      60) printf '%s' "environment fingerprint recorded: $META" ;;
      61) printf '%s' "skipping $name: $exe not found" ;;
      62) printf '%s' "No data collected. Check NCCL_TESTS_DIR and mpirun." ;;
      63) printf '%s' "result: $CSV" ;;
      64) printf '%s' "baseline written: $BASE" ;;
      65) printf '%s' ">> From now on, run check after every change (driver, NCCL, firmware, topology, switch config)." ;;
      66) printf '%s' "no baseline file $BASE; run this first: bash $0 baseline" ;;
      67) printf '%s' "================ compared with baseline ================" ;;
      68) printf '%s' ">> How to read:" ;;
      69) printf '%s' "   Look only at busbw for large sizes (>=256MB) -- small sizes are latency-dominated, noisy, and make poor baselines." ;;
      70) printf '%s' "   all_reduce busbw should approach the unidirectional link bandwidth. If it is clearly below baseline, check these three first:" ;;
      71) printf '%s' "     1. a lost rail: NCCL_DEBUG=INFO shows how many channels it used and whether NVLS was taken" ;;
      72) printf '%s' "     2. a fallback to TCP: the log says 'via NET/Socket' instead of 'NET/IB'" ;;
      73) printf '%s' "     3. a topology change: compare topo_hash in the meta file" ;;
      74) printf '%s' "   alltoall degraded while all_reduce is fine = the classic switch-side problem (congestion control / AR config)," ;;
      75) printf '%s' "   because alltoall's traffic pattern is the one that produces incast. MoE training suffers first." ;;
      80) printf '%s' "  <== degraded" ;;
      81) printf '%s' "  (improved)" ;;
      82) printf '%s' "baseline" ;;
      83) printf '%s' "current" ;;
    esac
  else
    case "$1" in
      60) printf '%s' "环境指纹已记录: $META" ;;
      61) printf '%s' "跳过 $name：找不到 $exe" ;;
      62) printf '%s' "没有采到数据。检查 NCCL_TESTS_DIR 和 mpirun。" ;;
      63) printf '%s' "结果: $CSV" ;;
      64) printf '%s' "已写入基线: $BASE" ;;
      65) printf '%s' ">> 接下来每次变更（驱动/NCCL/固件/拓扑/交换机配置）之后跑一次 check。" ;;
      66) printf '%s' "没有基线文件 $BASE，先跑一次: bash $0 baseline" ;;
      67) printf '%s' "================= 与基线比对 =================" ;;
      68) printf '%s' ">> 判读指引：" ;;
      69) printf '%s' "   只看大 size（>=256MB）的 busbw —— 小 size 受延迟主导，波动大，不适合做基线。" ;;
      70) printf '%s' "   all_reduce busbw 应该接近 单向链路带宽；明显低于基线先查这三样：" ;;
      71) printf '%s' "     1. 是不是掉了 rail：NCCL_DEBUG=INFO 看它用了几个 channel、走没走 NVLS" ;;
      72) printf '%s' "     2. 是不是降级到了 TCP：日志里出现 'via NET/Socket' 而不是 'NET/IB'" ;;
      73) printf '%s' "     3. 拓扑有没有变：对比 meta 里的 topo_hash" ;;
      74) printf '%s' "   alltoall 退化而 all_reduce 正常 = 典型的交换机侧问题（拥塞控制/AR 配置），" ;;
      75) printf '%s' "   因为 alltoall 的流量模式最容易打出 incast。MoE 训练会第一个受害。" ;;
      80) printf '%s' "  <== 退化" ;;
      81) printf '%s' "  (改善)" ;;
      82) printf '%s' "基线" ;;
      83) printf '%s' "当前" ;;
    esac
  fi
}

NCCL_TESTS_DIR="${NCCL_TESTS_DIR:-/opt/nccl-tests/build}"
OUTDIR="${OUTDIR:-./nccl_fingerprint}"
NP="${NP:-8}"
HOSTS="${HOSTS:-}"
MODE="${1:-check}"
BEGIN="${BEGIN:-8}"
END="${END:-8G}"
FACTOR="${FACTOR:-2}"

mkdir -p "$OUTDIR"
STAMP="$(date +%Y%m%d-%H%M%S)"
CSV="$OUTDIR/run-$STAMP.csv"
BASE="$OUTDIR/baseline.csv"

# ---- 环境指纹：性能数字离开了环境就没有意义 ----
META="$OUTDIR/meta-$STAMP.txt"
{
  echo "date=$(date -Is)"
  echo "host=$(hostname)"
  echo "np=$NP"
  echo "driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1)"
  echo "gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)"
  echo "nccl_so=$(ldconfig -p 2>/dev/null | grep -m1 libnccl.so || echo unknown)"
  echo "ofed=$(ofed_info -s 2>/dev/null || echo none)"
  echo "topo_hash=$(nvidia-smi topo -m 2>/dev/null | md5sum | cut -c1-12)"
  echo "env_NCCL=$(env | grep ^NCCL_ | sort | tr '\n' ';')"
} > "$META"
echo "$(t 60)"

# ---- 跑测试 ----
run_one() {
  local bin="$1" name="$2"
  local exe="$NCCL_TESTS_DIR/$bin"
  if [ ! -x "$exe" ]; then
    echo "$(t 61)" >&2
    return
  fi
  local mpi=(mpirun -np "$NP" --allow-run-as-root)
  [ -n "$HOSTS" ] && mpi+=(-H "$HOSTS")
  echo "==> $name"
  "${mpi[@]}" "$exe" -b "$BEGIN" -e "$END" -f "$FACTOR" -g 1 2>/dev/null \
    | awk -v op="$name" '
        /^[ \t]*[0-9]/ {
          # nccl-tests 输出列: size count type redop root time algbw busbw error ...
          size=$1; algbw=$(NF-5); busbw=$(NF-4);
          if (size+0 > 0) printf "%s,%s,%s,%s\n", op, size, algbw, busbw;
        }' >> "$CSV"
}

echo "op,size_bytes,algbw_GBps,busbw_GBps" > "$CSV"
run_one all_reduce_perf   all_reduce
run_one all_gather_perf   all_gather
run_one reduce_scatter_perf reduce_scatter
run_one alltoall_perf     alltoall

if [ ! -s "$CSV" ] || [ "$(wc -l < "$CSV")" -le 1 ]; then
  echo "$(t 62)" >&2
  exit 1
fi
echo "$(t 63)"

# ---- 基线 or 比对 ----
if [ "$MODE" = "baseline" ]; then
  cp "$CSV" "$BASE"
  cp "$META" "$OUTDIR/baseline-meta.txt"
  echo "$(t 64)"
  echo ""
  echo "$(t 65)"
  exit 0
fi

if [ ! -f "$BASE" ]; then
  echo "$(t 66)" >&2
  exit 1
fi

echo ""
echo "$(t 67)"
awk -F, -v DEG="$(t 80)" -v IMP="$(t 81)" -v BASE_L="$(t 82)" -v NOW_L="$(t 83)" '
  NR==FNR { if (FNR>1) base[$1","$2]=$4; next }
  FNR>1 {
    k=$1","$2; b=base[k];
    if (b=="" || b+0==0) next;
    d=($4-b)/b*100;
    status = (d < -10) ? DEG : ((d > 10) ? IMP : "");
    if (d < -10 || d > 10 || $2+0 >= 268435456)
      printf "%-16s %12s  %s %8.2f -> %s %8.2f GB/s  %+7.1f%%%s\n", $1, $2, BASE_L, b, NOW_L, $4, d, status;
  }' "$BASE" "$CSV"

echo ""
echo "$(t 68)"
echo "$(t 69)"
echo "$(t 70)"
echo "$(t 71)"
echo "$(t 72)"
echo "$(t 73)"
echo "$(t 74)"
echo "$(t 75)"
