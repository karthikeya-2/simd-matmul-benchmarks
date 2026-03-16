#!/usr/bin/env bash
# run_x86.sh — gem5 SE simulation for x86 AVX2 SIMD matrix multiply
#
# Prerequisites:
#   - gem5 built for X86: build/X86/gem5.opt
#   - Binary: ../bin/simd_matmul_avx2 (compiled with -static)
#   - Run from inside the gem5/ directory or adjust GEM5_ROOT
#
# Usage:
#   ./run_x86.sh [N]        (default N=256)

set -e

GEM5_ROOT="${GEM5_ROOT:-$HOME/gem5}"
N="${1:-256}"
BIN="$(dirname "$0")/../bin/simd_matmul_avx2"
OUTDIR="$(dirname "$0")/../results/gem5/x86_N${N}"

if [ ! -f "$GEM5_ROOT/build/X86/gem5.opt" ]; then
    echo "ERROR: gem5 X86 not found at $GEM5_ROOT/build/X86/gem5.opt"
    echo "       Set GEM5_ROOT env var or build gem5 first."
    exit 1
fi

mkdir -p "$OUTDIR"

echo "=== gem5 x86 AVX2 | N=$N | DerivO3CPU ==="
"$GEM5_ROOT/build/X86/gem5.opt" \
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
grep -E "simSeconds|sim_insts|ipc|cpi|dcache.overall_miss_rate|icache.overall_miss_rate|branchPred.condIncorrect" \
    "$OUTDIR/stats.txt" | head -20 || true
echo ""
echo "Full stats: $OUTDIR/stats.txt"
