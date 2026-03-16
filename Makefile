# =============================================================================
# SIMD Matrix Multiplication Benchmarks — Makefile
#
# Targets:
#   make x86        — build all x86 binaries (requires gcc)
#   make arm        — build ARM NEON binary (requires aarch64-linux-gnu-gcc)
#   make riscv      — build RISC-V RVV binary (requires riscv64-unknown-elf-gcc)
#   make all        — build everything
#   make clean      — remove all binaries
# =============================================================================

CC_X86   := gcc
CC_ARM   := aarch64-linux-gnu-gcc
CC_RISCV := riscv64-linux-gnu-gcc

FLAGS_COMMON := -O2 -Wall -static

# x86: AVX2 + FMA requires Haswell or later (2013+); SSE4.1 is universal
FLAGS_X86_AVX2 := $(FLAGS_COMMON) -mavx2 -mfma
FLAGS_X86_SSE  := $(FLAGS_COMMON) -msse4.1
FLAGS_X86_BASE := $(FLAGS_COMMON)

# ARM AArch64: NEON is mandatory in AArch64 (ARMv8-A baseline)
FLAGS_ARM  := $(FLAGS_COMMON) -march=armv8-a

# RISC-V: rv64gcv enables base ISA + compressed + double-FP + vector
FLAGS_RISCV := $(FLAGS_COMMON) -march=rv64gcv -mabi=lp64d

SRC_X86   := src/x86
SRC_ARM   := src/arm
SRC_RISCV := src/riscv
BIN       := bin

.PHONY: all x86 arm riscv clean

all: x86 arm riscv

$(BIN):
	mkdir -p $(BIN)

# ── x86 ──────────────────────────────────────────────────────────────────────

x86: $(BIN) $(BIN)/simd_matmul_avx2 $(BIN)/simd_matmul_sse $(BIN)/matmul_scalar_x86

$(BIN)/simd_matmul_avx2: $(SRC_X86)/simd_matmul_avx2.c
	$(CC_X86) $(FLAGS_X86_AVX2) -o $@ $< -lm
	@echo "[OK] $@"

$(BIN)/simd_matmul_sse: $(SRC_X86)/simd_matmul_sse.c
	$(CC_X86) $(FLAGS_X86_SSE) -o $@ $< -lm
	@echo "[OK] $@"

$(BIN)/matmul_scalar_x86: $(SRC_X86)/matmul_scalar.c
	$(CC_X86) $(FLAGS_X86_BASE) -o $@ $< -lm
	@echo "[OK] $@"

# ── ARM ──────────────────────────────────────────────────────────────────────

arm: $(BIN) $(BIN)/simd_matmul_neon $(BIN)/matmul_scalar_arm

$(BIN)/simd_matmul_neon: $(SRC_ARM)/simd_matmul_neon.c
	$(CC_ARM) $(FLAGS_ARM) -o $@ $< -lm
	@echo "[OK] $@"

$(BIN)/matmul_scalar_arm: $(SRC_ARM)/matmul_scalar.c
	$(CC_ARM) $(FLAGS_ARM) -o $@ $< -lm
	@echo "[OK] $@"

# ── RISC-V ───────────────────────────────────────────────────────────────────

riscv: $(BIN) $(BIN)/simd_matmul_rvv $(BIN)/matmul_scalar_riscv

$(BIN)/simd_matmul_rvv: $(SRC_RISCV)/simd_matmul_rvv.c
	$(CC_RISCV) $(FLAGS_RISCV) -o $@ $< -lm
	@echo "[OK] $@"

$(BIN)/matmul_scalar_riscv: $(SRC_RISCV)/matmul_scalar.c
	$(CC_RISCV) -O2 -march=rv64gc -mabi=lp64d -static -o $@ $< -lm
	@echo "[OK] $@"

# ── Clean ────────────────────────────────────────────────────────────────────

clean:
	rm -rf $(BIN)
	@echo "[clean] binaries removed"
