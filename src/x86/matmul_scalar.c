/*
 * matmul_scalar.c — Scalar (non-SIMD) baseline, x86
 *
 * Compile:
 *   gcc -O2 -o matmul_scalar_x86 matmul_scalar.c -lm
 */

#include <stdio.h>
#include <stdlib.h>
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

static void matmul(const float *A, const float *B, float *C, int N) {
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++) {
            float s = 0.0f;
            for (int k = 0; k < N; k++)
                s += A[i * N + k] * B[k * N + j];
            C[i * N + j] = s;
        }
}

int main(int argc, char *argv[]) {
    if (argc < 2) { fprintf(stderr, "Usage: %s <N>\n", argv[0]); return 1; }
    int N = atoi(argv[1]);
    if (N <= 0) { fprintf(stderr, "N must be positive\n"); return 1; }

    float *A = malloc((size_t)N * N * sizeof(float));
    float *B = malloc((size_t)N * N * sizeof(float));
    float *C = malloc((size_t)N * N * sizeof(float));
    if (!A || !B || !C) { fprintf(stderr, "Alloc failed\n"); return 1; }

    initialize_matrices(A, B, C, N);

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    matmul(A, B, C, N);
    clock_gettime(CLOCK_MONOTONIC, &t1);

    double ms = (t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) * 1e-6;
    long long flops = 2LL * N * N * N;
    printf("Scalar N=%-5d  time=%.3f ms  GFLOP/s=%.2f\n",
           N, ms, (double)flops / (ms * 1e6));

    free(A); free(B); free(C);
    return 0;
}
