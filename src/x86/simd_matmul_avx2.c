/*
 * simd_matmul_avx2.c — AVX2 SIMD Matrix Multiplication (x86)
 *
 * Uses 256-bit AVX2 registers (__m256) to process 8 single-precision
 * floats per instruction. Aligned memory allocation (32-byte) ensures
 * optimal SIMD loads/stores.
 *
 * Compile:
 *   gcc -O2 -mavx2 -o simd_matmul_avx2 simd_matmul_avx2.c -lm
 *
 * Run:
 *   ./simd_matmul_avx2 <N>      (N must be a multiple of 8)
 */

#include <immintrin.h>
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
 * AVX2 matrix multiply: C = A * B (NxN, row-major, float32)
 *
 * Inner loop processes 8 floats of B per iteration using __m256.
 * For each (i, k) pair, broadcast A[i][k] into all 8 lanes and
 * fused-multiply-accumulate against B[k][j..j+7].
 */
static void matmul_avx2(const float * restrict A,
                         const float * restrict B,
                         float       * restrict C,
                         int N)
{
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j += 8) {
            __m256 acc = _mm256_setzero_ps();                   /* 8-lane accumulator */

            for (int k = 0; k < N; k++) {
                __m256 a_bcast = _mm256_set1_ps(A[i * N + k]); /* broadcast A[i][k] */
                __m256 b_row   = _mm256_load_ps(&B[k * N + j]);/* load B[k][j..j+7] */
                acc = _mm256_fmadd_ps(a_bcast, b_row, acc);    /* acc += A*B (FMA)  */
            }

            _mm256_store_ps(&C[i * N + j], acc);               /* store result row  */
        }
    }
}

/* Reference scalar implementation for correctness check */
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
    for (int i = 0; i < N * N; i++) {
        if (fabsf(ref[i] - out[i]) > tol) {
            fprintf(stderr, "[FAIL] Mismatch at index %d: ref=%.4f got=%.4f\n",
                    i, ref[i], out[i]);
            return 0;
        }
    }
    return 1;
}

int main(int argc, char *argv[]) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <N>  (N = matrix dimension, multiple of 8)\n", argv[0]);
        return 1;
    }

    int N = atoi(argv[1]);
    if (N <= 0 || N % 8 != 0) {
        fprintf(stderr, "Error: N must be a positive multiple of 8 (got %d)\n", N);
        return 1;
    }

    size_t bytes = (size_t)N * N * sizeof(float);

    /* 32-byte aligned allocation required for AVX2 aligned loads/stores */
    float *A   = aligned_alloc(32, bytes);
    float *B   = aligned_alloc(32, bytes);
    float *C   = aligned_alloc(32, bytes);
    float *ref = aligned_alloc(32, bytes);

    if (!A || !B || !C || !ref) {
        fprintf(stderr, "Error: memory allocation failed\n");
        return 1;
    }

    initialize_matrices(A, B, C, N);
    memcpy(ref, C, bytes); /* ref starts as zeroed C */

    /* Correctness check on small size */
    if (N <= 128) {
        matmul_scalar(A, B, ref, N);
        matmul_avx2(A, B, C, N);
        if (!verify(ref, C, N, 1e-3f)) {
            fprintf(stderr, "[FAIL] AVX2 result incorrect\n");
            free(A); free(B); free(C); free(ref);
            return 1;
        }
        printf("[PASS] Correctness verified for N=%d\n", N);
        /* Reset C for timing run */
        memset(C, 0, bytes);
    }

    /* Timing run */
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    matmul_avx2(A, B, C, N);
    clock_gettime(CLOCK_MONOTONIC, &t1);

    double elapsed_ms = (t1.tv_sec - t0.tv_sec) * 1e3 +
                        (t1.tv_nsec - t0.tv_nsec) * 1e-6;

    long long flops = 2LL * N * N * N;           /* 2*N^3 FLOPs for matmul */
    double gflops   = flops / (elapsed_ms * 1e6);

    printf("AVX2  N=%-5d  time=%.3f ms  GFLOP/s=%.2f\n", N, elapsed_ms, gflops);

    free(A); free(B); free(C); free(ref);
    return 0;
}
