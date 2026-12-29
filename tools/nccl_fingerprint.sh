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
echo "环境指纹已记录: $META"

# ---- 跑测试 ----
run_one() {
  local bin="$1" name="$2"
  local exe="$NCCL_TESTS_DIR/$bin"
  if [ ! -x "$exe" ]; then
    echo "跳过 $name：找不到 $exe" >&2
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
  echo "没有采到数据。检查 NCCL_TESTS_DIR 和 mpirun。" >&2
  exit 1
fi
echo "结果: $CSV"

# ---- 基线 or 比对 ----
if [ "$MODE" = "baseline" ]; then
  cp "$CSV" "$BASE"
  cp "$META" "$OUTDIR/baseline-meta.txt"
  echo "已写入基线: $BASE"
  echo ""
  echo ">> 接下来每次变更（驱动/NCCL/固件/拓扑/交换机配置）之后跑一次 check。"
  exit 0
fi

if [ ! -f "$BASE" ]; then
  echo "没有基线文件 $BASE，先跑一次: bash $0 baseline" >&2
  exit 1
fi

echo ""
echo "================= 与基线比对 ================="
awk -F, '
  NR==FNR { if (FNR>1) base[$1","$2]=$4; next }
  FNR>1 {
    k=$1","$2; b=base[k];
    if (b=="" || b+0==0) next;
    d=($4-b)/b*100;
    status = (d < -10) ? "  <== 退化" : ((d > 10) ? "  (改善)" : "");
    if (d < -10 || d > 10 || $2+0 >= 268435456)
      printf "%-16s %12s  基线 %8.2f -> 当前 %8.2f GB/s  %+7.1f%%%s\n", $1, $2, b, $4, d, status;
  }' "$BASE" "$CSV"

echo ""
echo ">> 判读指引："
echo "   只看大 size（>=256MB）的 busbw —— 小 size 受延迟主导，波动大，不适合做基线。"
echo "   all_reduce busbw 应该接近 单向链路带宽；明显低于基线先查这三样："
echo "     1. 是不是掉了 rail：NCCL_DEBUG=INFO 看它用了几个 channel、走没走 NVLS"
echo "     2. 是不是降级到了 TCP：日志里出现 'via NET/Socket' 而不是 'NET/IB'"
echo "     3. 拓扑有没有变：对比 meta 里的 topo_hash"
echo "   alltoall 退化而 all_reduce 正常 = 典型的交换机侧问题（拥塞控制/AR 配置），"
echo "   因为 alltoall 的流量模式最容易打出 incast。MoE 训练会第一个受害。"
