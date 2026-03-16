#!/usr/bin/env bash
# run_riscv.sh — gem5 SE simulation for RISC-V RVV SIMD matrix multiply
#
# Prerequisites:
#   - gem5 built for RISCV: build/RISCV/gem5.opt
#   - Binary: ../bin/simd_matmul_rvv (compiled with -march=rv64gcv, -static)
#
# Usage:
#   ./run_riscv.sh [N]        (default N=256)

set -e

GEM5_ROOT="${GEM5_ROOT:-$HOME/gem5}"
N="${1:-256}"
BIN="$(dirname "$0")/../bin/simd_matmul_rvv"
OUTDIR="$(dirname "$0")/../results/gem5/riscv_N${N}"

if [ ! -f "$GEM5_ROOT/build/RISCV/gem5.opt" ]; then
    echo "ERROR: gem5 RISCV not found at $GEM5_ROOT/build/RISCV/gem5.opt"
    exit 1
fi

mkdir -p "$OUTDIR"

echo "=== gem5 RISC-V RVV | N=$N | MinorCPU ==="
"$GEM5_ROOT/build/RISCV/gem5.opt" \
    --outdir="$OUTDIR" \
    "$GEM5_ROOT/configs/deprecated/example/se.py" \
    --cpu-type=MinorCPU \
    --caches \
    --l2cache \
    --l1d_size=64kB \
    --l1i_size=32kB \
    --l2_size=512kB \
    --cmd="$BIN" \
    --options="$N"

echo ""
echo "--- Key stats ---"
grep -E "simSeconds|sim_insts|ipc|cpi|dcache.overall_miss_rate" \
    "$OUTDIR/stats.txt" | head -20 || true
echo "Full stats: $OUTDIR/stats.txt"
