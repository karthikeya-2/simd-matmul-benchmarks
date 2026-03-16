/*
 * simd_matmul_sse.c — SSE SIMD Matrix Multiplication (x86)
 *
 * Uses 128-bit SSE registers (__m128) to process 4 single-precision
 * floats per instruction. Kept as baseline comparison against AVX2.
 *
 * Compile:
 *   gcc -O2 -msse4.1 -o simd_matmul_sse simd_matmul_sse.c -lm
 *
 * Run:
 *   ./simd_matmul_sse <N>      (N must be a multiple of 4)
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
 * SSE matrix multiply: C = A * B (NxN, row-major, float32)
 *
 * Inner loop processes 4 floats per iteration using __m128.
 * For each (i, k) pair, broadcast A[i][k] into 4 lanes and
 * multiply-accumulate against B[k][j..j+3].
 */
static void matmul_sse(const float * restrict A,
                        const float * restrict B,
                        float       * restrict C,
                        int N)
{
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j += 4) {
            __m128 acc = _mm_setzero_ps();

            for (int k = 0; k < N; k++) {
                __m128 a_bcast = _mm_set1_ps(A[i * N + k]);
                __m128 b_row   = _mm_loadu_ps(&B[k * N + j]);
                acc = _mm_add_ps(acc, _mm_mul_ps(a_bcast, b_row));
            }

            _mm_storeu_ps(&C[i * N + j], acc);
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
        if (fabsf(ref[i] - out[i]) > tol) return 0;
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
    float *A   = aligned_alloc(16, bytes);
    float *B   = aligned_alloc(16, bytes);
    float *C   = aligned_alloc(16, bytes);
    float *ref = aligned_alloc(16, bytes);

    if (!A || !B || !C || !ref) { fprintf(stderr, "Alloc failed\n"); return 1; }

    initialize_matrices(A, B, C, N);

    if (N <= 128) {
        float *tmp = aligned_alloc(16, bytes);
        memset(tmp, 0, bytes);
        matmul_scalar(A, B, tmp, N);
        matmul_sse(A, B, C, N);
        printf("[%s] Correctness N=%d\n", verify(tmp, C, N, 1e-3f) ? "PASS" : "FAIL", N);
        free(tmp);
        memset(C, 0, bytes);
    }

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    matmul_sse(A, B, C, N);
    clock_gettime(CLOCK_MONOTONIC, &t1);

    double elapsed_ms = (t1.tv_sec - t0.tv_sec) * 1e3 +
                        (t1.tv_nsec - t0.tv_nsec) * 1e-6;
    long long flops = 2LL * N * N * N;
    printf("SSE   N=%-5d  time=%.3f ms  GFLOP/s=%.2f\n",
           N, elapsed_ms, (double)flops / (elapsed_ms * 1e6));

    free(A); free(B); free(C); free(ref);
    return 0;
}
