# pragma once

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include <cuda_runtime.h>
#include <cublas_v2.h>

// wrap every CUDA API call, e.g. CUDA_CHECK(cudaMalloc(&p, bytes));
#define CUDA_CHECK(call)                                            \
    do {                                                            \
        cudaError_t err_ = (call);                                  \
        if (err_ != cudaSuccess) {                                  \
            std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n",    \
                        cudaGetErrorName(err_),                     \
                        __FILE__, __LINE__,                         \
                        cudaGetErrorString(err_));                  \
            std::exit(EXIT_FAILURE);                                \
        }                                                           \
    } while (0)                                                     

// kernel launches don't return an error, so check right after launch
// to catch bad launch configs
#define CUDA_CHECK_LAUNCH() CUDA_CHECK(cudaGetLastError())

// Like CUDA_CHECK, but for cuBLAS calls (they return cublasStatus_t)
#define CUBLAS_CHECK(call)                                                \
    do {                                                                  \
        cublasStatus_t st_ = (call);                                      \
        if (st_ != CUBLAS_STATUS_SUCCESS) {                               \
            std::fprintf(stderr, "cuBLAS error %d at %s:%d\n",            \
                         (int)st_, __FILE__, __LINE__);                   \
            std::exit(EXIT_FAILURE);                                      \
        }                                                                 \
    } while (0)

constexpr double TOLERANCE = 1e-3; // max relative error to count as PASS

// Reference: row-major C = A*B is column-major C^T = B^T * A^T,
// so swap the operands and swap M with N.
inline void launch_cublas(cublasHandle_t handle, int M, int N, int K,
                          const float* A, const float* B, float* C) {
    const float one = 1.0f, zero = 0.0f;
    CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                             N, M, K, &one, B, N, A, K, &zero, C, N));
}

// fill host array with uniform random values in [-1, 1]
// mt19937 behaves identically on every platform
inline void fill_random(std::vector<float>& v, unsigned seed) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (float& x : v) x = dist(gen);
}

// fill a device array with NaN (every byte 0xFF is a NaN float)
// any element the kernel doesn't write stays NaN and fails the check
inline void fill_nan_device(float* d, size_t n) {
    CUDA_CHECK(cudaMemset(d, 0xFF, n * sizeof(float)));
}

// max |out - ref| / max |ref|. Returns infinity if out contains NaN or inf.
inline double max_rel_error(const float* out, const float* ref, size_t n) {
    double max_diff = 0.0, max_ref = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(out[i])) return INFINITY;
        max_diff = std::fmax(max_diff, std::fabs((double)out[i] - ref[i]));
        max_ref  = std::fmax(max_ref, std::fabs((double)ref[i]));
    }
    // normalize: raw difference grows with larger matrices (larger
    // K dimension, in specific)
    return max_ref > 0.0 ? max_diff / max_ref : max_diff;
}

// average time of one launch in milliseconds
// `launch` is any callable that launches the work, e.g. a lambda
template <typename F>
float time_ms(F&& launch, int warmup = 3, int reps = 20) {
    for (int i = 0; i < warmup; ++i) launch();
    CUDA_CHECK_LAUNCH();
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < reps; ++i) launch();
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float total_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&total_ms, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return total_ms / reps;
}

// GEMM throughput: 2*M*N*K FLOPs (one multiply + one add each)
inline double gflops(int M, int N, int K, float ms) {
    return 2.0 * M * N * K / (ms * 1e6);
}