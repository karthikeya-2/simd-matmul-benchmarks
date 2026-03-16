/*
 * simd_matmul_rvv.c — RISC-V RVV Vector Matrix Multiplication
 *
 * Uses RVV 1.0 intrinsics (LMUL=m1, SEW=32-bit float) for variable-length
 * vector processing. vsetvl dynamically sets vector length per iteration,
 * naturally handling tail elements without masking.
 *
 * Cross-compile (requires GCC ≥ 12 or LLVM ≥ 14 with rv64gcv support):
 *   riscv64-unknown-elf-gcc -O2 -march=rv64gcv -mabi=lp64d -static \
 *       -o simd_matmul_rvv simd_matmul_rvv.c -lm
 *
 * Simulate:
 *   qemu-riscv64 -cpu rv64,v=true,vlen=256 ./simd_matmul_rvv <N>
 *
 * gem5:
 *   build/RISCV/gem5.opt configs/example/se.py \
 *       --cpu-type=MinorCPU --caches --l2cache \
 *       --cmd=./simd_matmul_rvv --options="256"
 *
 * Note: RVV 1.0 intrinsics use the __riscv_ prefix (GCC 13+ / rvv-intrinsic-doc v1.0).
 *       Older toolchains may use the un-prefixed names (e.g. vle32_v_f32m1).
 */

#include <riscv_vector.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>

static void initialize_matrices(float *A, float *B, float *C, int N) {
    srand(42);
    for (int i = 0; i < N * N; i++) {
        A[i] = (float)(rand() % 10);
        B[i] = (float)(rand() % 10);
        C[i] = 0.0f;
    }
}

/*
 * RVV matrix multiply: C = A * B (NxN, row-major, float32)
 *
 * Outer loops: i (row of A/C), k (reduction index).
 * Inner loop: strip-mines over j with vsetvl, processing vl floats per
 * iteration. vfmacc accumulates: acc[j..j+vl-1] += A[i][k] * B[k][j..j+vl-1]
 */
static void matmul_rvv(const float * restrict A,
                        const float * restrict B,
                        float       * restrict C,
                        int N)
{
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; ) {
            /* Set vector length for remaining elements — handles tail automatically */
            size_t vl = __riscv_vsetvl_e32m1(N - j);

            /* Load C[i][j..j+vl-1] as accumulator */
            vfloat32m1_t acc = __riscv_vle32_v_f32m1(&C[i * N + j], vl);

            for (int k = 0; k < N; k++) {
                /* Broadcast scalar A[i][k] */
                vfloat32m1_t a_bcast = __riscv_vfmv_v_f_f32m1(A[i * N + k], vl);
                /* Load B[k][j..j+vl-1] */
                vfloat32m1_t b_row   = __riscv_vle32_v_f32m1(&B[k * N + j], vl);
                /* acc += a_bcast * b_row  (fused multiply-accumulate) */
                acc = __riscv_vfmacc_vv_f32m1(acc, a_bcast, b_row, vl);
            }

            /* Store result */
            __riscv_vse32_v_f32m1(&C[i * N + j], acc, vl);
            j += (int)vl;
        }
    }
}

static void matmul_scalar(const float *A, const float *B, float *C, int N) {
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++) {
            float s = 0.0f;
            for (int k = 0; k < N; k++)
                s += A[i * N + k] * B[k * N + j];
            C[i * N + j] = s;
        }
}

static int verify(const float *ref, const float *out, int N, float tol) {
    for (int i = 0; i < N * N; i++)
        if (fabsf(ref[i] - out[i]) > tol) {
            fprintf(stderr, "[FAIL] idx=%d ref=%.4f got=%.4f\n", i, ref[i], out[i]);
            return 0;
        }
    return 1;
}

int main(int argc, char *argv[]) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <N>\n", argv[0]);
        return 1;
    }

    int N = atoi(argv[1]);
    if (N <= 0) {
        fprintf(stderr, "N must be positive\n");
        return 1;
    }

    size_t bytes = (size_t)N * N * sizeof(float);
    float *A   = malloc(bytes);
    float *B   = malloc(bytes);
    float *C   = calloc(N * N, sizeof(float));
    float *ref = calloc(N * N, sizeof(float));

    if (!A || !B || !C || !ref) { fprintf(stderr, "Alloc failed\n"); return 1; }

    initialize_matrices(A, B, C, N);

    if (N <= 128) {
        matmul_scalar(A, B, ref, N);
        /* Reset C before RVV run (initialize set it to 0, but ref run above
         * doesn't touch C — safe to proceed) */
        memset(C, 0, bytes);
        matmul_rvv(A, B, C, N);
        printf("[%s] Correctness N=%d\n", verify(ref, C, N, 1e-3f) ? "PASS" : "FAIL", N);
        memset(C, 0, bytes);
    }

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    matmul_rvv(A, B, C, N);
    clock_gettime(CLOCK_MONOTONIC, &t1);

    double elapsed_ms = (t1.tv_sec - t0.tv_sec) * 1e3 +
                        (t1.tv_nsec - t0.tv_nsec) * 1e-6;
    long long flops = 2LL * N * N * N;
    printf("RVV   N=%-5d  time=%.3f ms  GFLOP/s=%.2f\n",
           N, elapsed_ms, (double)flops / (elapsed_ms * 1e6));

    free(A); free(B); free(C); free(ref);
    return 0;
}
