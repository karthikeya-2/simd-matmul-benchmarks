#!/usr/bin/env bash
# run_arm.sh — gem5 SE simulation for ARM NEON SIMD matrix multiply
#
# Prerequisites:
#   - gem5 built for ARM: build/ARM/gem5.opt
#   - Binary: ../bin/simd_matmul_neon (AArch64, compiled with -static)
#
# Usage:
#   ./run_arm.sh [N]        (default N=256)

set -e

GEM5_ROOT="${GEM5_ROOT:-$HOME/gem5}"
N="${1:-256}"
BIN="$(dirname "$0")/../bin/simd_matmul_neon"
OUTDIR="$(dirname "$0")/../results/gem5/arm_N${N}"

if [ ! -f "$GEM5_ROOT/build/ARM/gem5.opt" ]; then
    echo "ERROR: gem5 ARM not found at $GEM5_ROOT/build/ARM/gem5.opt"
    exit 1
fi

mkdir -p "$OUTDIR"

echo "=== gem5 ARM NEON | N=$N | DerivO3CPU ==="
"$GEM5_ROOT/build/ARM/gem5.opt" \
    --outdir="$OUTDIR" \
    "$GEM5_ROOT/configs/deprecated/example/se.py" \
    --cpu-type=DerivO3CPU \
    --caches \
    --l2cache \
    --l1d_size=64kB \
    --l1i_size=32kB \
    --l2_size=512kB \
    --cmd="$BIN" \
    --options="$N"

echo ""
echo "--- Key stats ---"
grep -E "simSeconds|sim_insts|ipc|cpi|dcache.overall_miss_rate|icache.overall_miss_rate" \
    "$OUTDIR/stats.txt" | head -20 || true
echo "Full stats: $OUTDIR/stats.txt"
