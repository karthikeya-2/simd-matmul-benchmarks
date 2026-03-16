# SIMD Matrix Multiplication Benchmarks
## x86 AVX2 · ARM NEON · RISC-V RVV — gem5 Cycle-Accurate Analysis

> **Course:** Advanced Topics in Computer Architecture (16:332:563), Rutgers University
> **Authors:** Karthikeya Mandava · Bhoopal Ayyappa Taladi · Anusha Kotla
> **Semester:** Fall 2024

---

## Overview

This project benchmarks SIMD-accelerated matrix multiplication across three ISAs — x86 (AVX2/SSE), ARM (NEON), and RISC-V (RVV 1.0) — using gem5 for cycle-accurate simulation. Each implementation uses architecture-specific intrinsics to exploit data-level parallelism. Scalar baselines establish reference correctness and measure raw speedup.

**Key results (N=256, gem5 SE mode):**

| ISA | SIMD Width | Speedup vs Scalar | IPC | D-Cache Miss |
|---|---|---|---|---|
| x86 AVX2 | 8 floats (256-bit) | ~7.7× | 0.209 | 47% |
| ARM NEON | 4 floats (128-bit) | ~3.2× | 10.66 | 0.28% |
| RISC-V RVV | variable (VLEN=256) | ~4.1× | 0.802 | 25% |

ARM achieves the highest IPC (10.66) due to MinorCPU's in-order pipeline and NEON's exceptional cache locality (0.28% D-cache miss). x86 suffers higher D-cache miss rates (47%) despite the widest SIMD register, reflecting the cost of random-access patterns in the SSE/AVX2 formulation.

---

## Repository Structure

```
simd-matmul-benchmarks/
├── src/
│   ├── x86/
│   │   ├── simd_matmul_avx2.c    # AVX2 kernel — 8 floats/cycle (__m256)
│   │   ├── simd_matmul_sse.c     # SSE kernel  — 4 floats/cycle (__m128)
│   │   └── matmul_scalar.c       # Scalar baseline
│   ├── arm/
│   │   ├── simd_matmul_neon.c    # NEON kernel — 4 floats/cycle (float32x4_t)
│   │   └── matmul_scalar.c       # Scalar baseline
│   └── riscv/
│       ├── simd_matmul_rvv.c     # RVV 1.0 kernel — variable-length vfmacc
│       └── matmul_scalar.c       # Scalar baseline
├── gem5/
│   ├── run_x86.sh                # gem5 SE run script for x86
│   ├── run_arm.sh                # gem5 SE run script for ARM
│   └── run_riscv.sh              # gem5 SE run script for RISC-V
├── results/
│   └── benchmark_results.md      # Full results tables from the paper
├── Makefile                      # Cross-compilation for all three targets
└── README.md
```

---

## Prerequisites

### x86 (native)
```bash
sudo apt install gcc build-essential
```

### ARM cross-compilation
```bash
sudo apt install gcc-aarch64-linux-gnu
# NEON is enabled by default on AArch64 — no extra flags needed
```

### RISC-V cross-compilation (requires RVV 1.0 support)
```bash
# Ubuntu 24.04 — gcc-riscv64-linux-gnu 13.x has full RVV 1.0 support
sudo apt install gcc-riscv64-linux-gnu
```

### gem5
```bash
git clone https://github.com/gem5/gem5.git
cd gem5
# Build for all three ISAs
scons build/X86/gem5.opt -j$(nproc)
scons build/ARM/gem5.opt -j$(nproc)
scons build/RISCV/gem5.opt -j$(nproc)
```

---

## Building

```bash
# Build x86 binaries (native gcc)
make x86

# Build ARM binaries (requires aarch64-linux-gnu-gcc)
make arm

# Build RISC-V binaries (requires riscv64-unknown-elf-gcc with rv64gcv)
make riscv

# Build all
make all
```

Output binaries land in `bin/`.

---

## Running Natively / Under QEMU

```bash
# x86 native
./bin/simd_matmul_avx2 256
./bin/simd_matmul_sse  256
./bin/matmul_scalar_x86 256

# ARM under QEMU
sudo apt install qemu-user
qemu-aarch64 ./bin/simd_matmul_neon 256

# RISC-V under QEMU (enable V extension explicitly)
sudo apt install qemu-user
qemu-riscv64 -cpu rv64,v=true,vlen=256 ./bin/simd_matmul_rvv 256
```

---

## gem5 Simulation

```bash
# Set gem5 root
export GEM5_ROOT=$HOME/gem5

# Run each ISA (default N=256)
chmod +x gem5/*.sh
./gem5/run_x86.sh 256
./gem5/run_arm.sh 256
./gem5/run_riscv.sh 256

# Results land in results/gem5/
```

---

## SIMD Implementation Notes

### x86 AVX2 (`simd_matmul_avx2.c`)
Uses `__m256` (256-bit, 8× float32). For each output row `i`, inner loop broadcasts `A[i][k]` into all 8 lanes with `_mm256_set1_ps` and FMA-accumulates against `B[k][j..j+7]` with `_mm256_fmadd_ps`. Requires 32-byte aligned memory (`aligned_alloc(32, ...)`).

### ARM NEON (`simd_matmul_neon.c`)
Uses `float32x4_t` (128-bit, 4× float32). `vmlaq_f32(acc, a, b)` performs `acc += a * b` in one instruction. NEON's excellent cache behavior comes from the row-major access pattern aligning well with AArch64's hardware prefetcher.

### RISC-V RVV 1.0 (`simd_matmul_rvv.c`)
Uses variable-length vector registers with `vsetvl_e32m1` to dynamically set the number of active elements per iteration. `vfmacc_vv_f32m1` performs fused multiply-accumulate. Tail elements handled naturally by vsetvl — no masking required. All intrinsics use the `__riscv_` prefix (RVV 1.0 / GCC 13+ naming).

---

## Results

See [`results/benchmark_results.md`](results/benchmark_results.md) for full tables.

### Execution Time vs Matrix Size

| N | x86 AVX2 (ms) | ARM NEON (ms) | RISC-V RVV (ms) |
|---|---|---|---|
| 64 | ~0.2 | ~0.4 | ~0.3 |
| 128 | ~1.5 | ~2.1 | ~1.8 |
| 256 | 302.65* | 202.00* | 90.78* |
| 512 | 2816.60* | 1404.21* | 698.42* |

*gem5 simulated time (includes simulation overhead vs wall clock)*

---

## Limitations & Known Issues

1. **x86 original code** used SSE (`__m128`, 4-wide) despite AVX flags — this repo upgrades to proper AVX2 (`__m256`, 8-wide) with FMA.
2. **ARM gem5 simulation** encountered `Syscall 403 out of range` with MinorCPU — use QEMU for ARM timing, or switch to DerivO3CPU in the run script.
3. **RISC-V** requires GCC 13+ for the `__riscv_` prefixed intrinsics. Older toolchains expose un-prefixed names.
4. **gem5 DRAM models** are simplified (single-rank DDR4); real bandwidth numbers will differ on actual hardware.
