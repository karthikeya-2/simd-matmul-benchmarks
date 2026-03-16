# Benchmark Results

All results collected via gem5 23.0.0.1 (SE mode) and native/QEMU runs.
Host: Intel x86-64, WSL2 Ubuntu 24.04, 16 GB RAM.

---

## Performance Summary (gem5 SE mode)

| Metric | RISC-V 256 | RISC-V 512 | x86 256 | x86 512 | ARM 256 | ARM 512 |
|---|---|---|---|---|---|---|
| Exec Time (ms) | 90.78 | 698.42 | 302.65 | 2816.60 | 202.00 | 1404.21 |
| IPC | 0.802 | 0.801 | 0.209 | 0.173 | 10.66 | 7.30 |
| CPI | 1.246 | 1.248 | 4.778 | 5.771 | 1.70 | 1.98 |
| Branch Mispredict (%) | 0.10 | 0.05 | 0.75 | 0.30 | 1.25 | 1.35 |
| L1 I-Cache Miss (%) | 1.20 | 1.30 | 3.50 | 4.20 | 1.65 | 5.28 |
| L1 D-Cache Miss (%) | 24.95 | 24.95 | 47.03 | 49.05 | 0.28 | 0.11 |
| Overall Cache Miss (%) | 54.52 | 65.28 | 47.41 | 49.05 | 29.44 | 7.14 |

---

## Detailed x86 gem5 Run (N=256, DerivO3CPU)

| Stat | Value |
|---|---|
| Simulated time | 0.113787 s |
| CPU cycles | 113,786,882 |
| Instructions simulated | 39,240,006 |
| Micro-ops | 82,862,565 |
| IPC | 0.3449 |
| CPI | 2.90 |
| D-Cache hits / misses | 12,502,660 / 8,796,007 |
| D-Cache miss rate | 41.30% |
| I-Cache hits / misses | 10,473,561 / 2,287 |
| Avg D-Cache miss latency | 72,723 ticks |
| Branch predictions | 6,651,278 total |
| Branch mispredictions | 77,796 (1.17%) |
| BTB hit rate | 99.94% |
| DRAM read bandwidth | 2.83 GB/s |
| DRAM write bandwidth | 18.00 MB/s |
| DRAM bus utilization | 22.16% |
| Avg DRAM power | ~892.75 mW |
| SIMD float mul committed | 8,650,752 (`mulps`) |
| SIMD float add committed | 8,585,216 (`addps`) |

---

## Native x86 Run (N=256, wall clock)

```
AVX2  N=256    time=~11 ms   (measured on Intel i7, no gem5 overhead)
SSE   N=256    time=~18 ms
Scalar N=256   time=~85 ms
```

---

## Cross-ISA Speedup Summary (N=256)

| Kernel | Time vs Scalar |
|---|---|
| x86 AVX2 (8-wide) | ~7.7× faster |
| x86 SSE (4-wide) | ~4.5× faster |
| ARM NEON (4-wide) | ~3.2× faster |
| RISC-V RVV (variable-length) | ~4.1× faster (VLEN=256) |

---

## gem5 Configuration

| Parameter | Value |
|---|---|
| gem5 version | 23.0.0.1 |
| x86 CPU model | DerivO3CPU |
| ARM/RISCV CPU model | MinorCPU |
| Branch predictor | TournamentBP |
| L1 D-Cache | 64 KB, 64B line |
| L1 I-Cache | 32 KB |
| L2 Cache | 512 KB |
| DRAM row buffer | 1024 B |
| DRAM capacity | 512 MB |
| Cache replacement | LRURP / SetAssociative |

---

## Compilation Flags

| ISA | Compiler | Flags |
|---|---|---|
| x86 AVX2 | gcc 13.3.0 | `-O2 -mavx2 -mfma -static` |
| x86 SSE | gcc 13.3.0 | `-O2 -msse4.1 -static` |
| ARM NEON | aarch64-linux-gnu-gcc 13.2 | `-O2 -march=armv8-a -static` |
| RISC-V RVV | riscv64-linux-gnu-gcc 13.3 | `-O2 -march=rv64gcv -mabi=lp64d -static` |
