/*
 * simd_matmul_neon.c — ARM NEON SIMD Matrix Multiplication
 *
 * Uses 128-bit NEON registers (float32x4_t) to process 4 single-precision
 * floats per instruction via vmlaq_f32 (multiply-accumulate).
 *
 * Cross-compile (from x86 host):
 *   aarch64-linux-gnu-gcc -O2 -march=armv8-a -static \
 *       -o simd_matmul_neon simd_matmul_neon.c -lm
 *
 * Run natively or under QEMU:
 *   qemu-aarch64 ./simd_matmul_neon <N>    (N must be a multiple of 4)
 *
 * gem5:
 *   build/ARM/gem5.opt configs/example/se.py \
 *       --cpu-type=DerivO3CPU --caches --l2cache \
 *       --cmd=./simd_matmul_neon --options="256"
 */

#include <arm_neon.h>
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
 * NEON matrix multiply: C = A * B (NxN, row-major, float32)
 *
 * For each output element C[i][j], we accumulate over k using a
 * float32x4_t vector spanning 4 consecutive j-positions.
 * vmlaq_f32(acc, a_vec, b_row): acc += a_vec * b_row (element-wise)
 */
static void matmul_neon(const float * restrict A,
                         const float * restrict B,
                         float       * restrict C,
                         int N)
{
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j += 4) {
            float32x4_t acc = vdupq_n_f32(0.0f);   /* zero 4-lane accumulator */

            for (int k = 0; k < N; k++) {
                /* Broadcast A[i][k] into all 4 lanes */
                float32x4_t a_bcast = vdupq_n_f32(A[i * N + k]);
                /* Load B[k][j..j+3] */
                float32x4_t b_row   = vld1q_f32(&B[k * N + j]);
                /* acc += a_bcast * b_row */
                acc = vmlaq_f32(acc, a_bcast, b_row);
            }

            vst1q_f32(&C[i * N + j], acc);          /* store 4 results */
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
        fprintf(stderr, "Usage: %s <N>  (N = matrix dimension, multiple of 4)\n", argv[0]);
        return 1;
    }

    int N = atoi(argv[1]);
    if (N <= 0 || N % 4 != 0) {
        fprintf(stderr, "Error: N must be a positive multiple of 4 (got %d)\n", N);
        return 1;
    }

    size_t bytes = (size_t)N * N * sizeof(float);

    /* 16-byte alignment for NEON (vld1q_f32 works on any alignment,
     * but aligned pointers avoid potential penalties) */
    float *A   = aligned_alloc(16, bytes);
    float *B   = aligned_alloc(16, bytes);
    float *C   = aligned_alloc(16, bytes);
    float *ref = malloc(bytes);

    if (!A || !B || !C || !ref) {
        fprintf(stderr, "Allocation failed\n");
        return 1;
    }

    initialize_matrices(A, B, C, N);

    if (N <= 128) {
        memset(ref, 0, bytes);
        matmul_scalar(A, B, ref, N);
        matmul_neon(A, B, C, N);
        printf("[%s] Correctness N=%d\n", verify(ref, C, N, 1e-3f) ? "PASS" : "FAIL", N);
        memset(C, 0, bytes);
    }

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    matmul_neon(A, B, C, N);
    clock_gettime(CLOCK_MONOTONIC, &t1);

    double elapsed_ms = (t1.tv_sec - t0.tv_sec) * 1e3 +
                        (t1.tv_nsec - t0.tv_nsec) * 1e-6;
    long long flops = 2LL * N * N * N;
    printf("NEON  N=%-5d  time=%.3f ms  GFLOP/s=%.2f\n",
           N, elapsed_ms, (double)flops / (elapsed_ms * 1e6));

    free(A); free(B); free(C); free(ref);
    return 0;
}
