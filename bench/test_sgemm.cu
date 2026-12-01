// Correctness and speed check for SGEMM kernels against cuBLAS
// Build: nvcc -O3 -arch=sm_120 -lineinfo bench/test_sgemm.cu -o build/test_sgemm -lcublas

#include <cstdio>
#include <vector>

#include <cublas_v2.h>

#include "common.cuh"
#include "../kernels/sgemm_naive.cuh"
#include "../kernels/sgemm.cuh"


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

// label: the shape's expected bottleneck, printed with its results
struct Shape { int M, N, K; const char* label; };

// Reference: row-major C = A*B is column-major C^T = B^T * A^T,
// so swap the operands and swap M with N.
void launch_cublas(cublasHandle_t handle, int M, int N, int K,
                   const float* A, const float* B, float* C) {
    const float one = 1.0f, zero = 0.0f;
    CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                             N, M, K, &one, B, N, A, K, &zero, C, N));
}

void launch_naive(int M, int N, int K, const float* A, const float* B, float* C) {
    dim3 block(32, 8);
    dim3 grid((N + block.x - 1) / block.x, (M + block.y - 1) / block.y);
    sgemm_naive<<<grid, block>>>(M, N, K, A, B, C);
}

// One thread per TM x TN sub-tile; one block per BM x BN tile of C,
// times splitk slices of K (grid z).
template <int BM, int BN, int BK, int TM, int TN, int VEC, int PAD, int STAGES>
void launch_tiled(int M, int N, int K, int splitk,
                  const float* A, const float* B, float* C) {
    constexpr int threads = (BM / TM) * (BN / TN);
    constexpr int smem = sgemm_smem_bytes(BM, BN, BK, PAD, STAGES);
    auto kernel = sgemm_tiled<BM, BN, BK, TM, TN, VEC, PAD, STAGES>;

    // Over 48 KB of dynamic shared memory needs an opt-in. It sticks for the
    // whole program, so do it once per kernel (static = one flag per
    // template version), keeping the call out of the timed launches.
    static bool smem_set = false;
    if (!smem_set) {
        CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
        smem_set = true;
    }

    dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM, splitk);
    // Split-K adds partial sums into C, so C must start at zero.
    // Done here so the zeroing counts in the timing (it's part of the cost).
    if (splitk > 1) CUDA_CHECK(cudaMemset(C, 0, (size_t)M * N * sizeof(float)));
    kernel<<<grid, threads, smem>>>(M, N, K, splitk, A, B, C);
}

// Runs every kernel on one shape. Returns the number of kernels that failed.
int test_shape(cublasHandle_t handle, Shape s) {
    const int M = s.M, N = s.N, K = s.K;
    const size_t sizeA = (size_t)M * K, sizeB = (size_t)K * N, sizeC = (size_t)M * N;

    // Host inputs and outputs
    std::vector<float> hA(sizeA), hB(sizeB), hC(sizeC), hRef(sizeC);
    fill_random(hA, 1);
    fill_random(hB, 2);

    // Device buffers
    float *dA, *dB, *dC, *dRef;
    CUDA_CHECK(cudaMalloc(&dA, sizeA * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dB, sizeB * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dC, sizeC * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dRef, sizeC * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dA, hA.data(), sizeA * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, hB.data(), sizeB * sizeof(float), cudaMemcpyHostToDevice));

    // cuBLAS: compute the reference answer, then time it
    launch_cublas(handle, M, N, K, dA, dB, dRef);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(hRef.data(), dRef, sizeC * sizeof(float), cudaMemcpyDeviceToHost));
    const float cublas_ms = time_ms([&] { launch_cublas(handle, M, N, K, dA, dB, dRef); });

    std::printf("\nshape %d x %d x %d (%s)\n", M, N, K, s.label);
    std::printf("  %-32s %12s %10s %10s %9s\n", "kernel", "max_rel_err", "ms", "GFLOPS", "%cuBLAS");

    int failures = 0;

    // Check one kernel's output against the reference, then time it.
    auto run = [&](const char* name, auto launch) {
        fill_nan_device(dC, sizeC);
        launch();
        CUDA_CHECK_LAUNCH();
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(hC.data(), dC, sizeC * sizeof(float), cudaMemcpyDeviceToHost));

        const double err = max_rel_error(hC.data(), hRef.data(), sizeC);
        const bool pass = err < TOLERANCE;
        if (!pass) ++failures;

        const float ms = time_ms(launch);
        std::printf("  %-32s %12.2e %10.4f %10.1f %8.1f%%  %s\n", name, err, ms,
                    gflops(M, N, K, ms), 100.0 * cublas_ms / ms, pass ? "PASS" : "FAIL");
    };

    // ---- Kernels under test: add one line per kernel/config ----
    run("naive", [&] { launch_naive(M, N, K, dA, dB, dC); });
    run("tiled 32x32x32 1x1", [&] { launch_tiled<32, 32, 32, 1, 1, 0, 0, 1>(M, N, K, 1, dA, dB, dC); });
    run("tiled 64x64x8 4x4", [&] { launch_tiled<64, 64, 8, 4, 4, 0, 0, 1>(M, N, K, 1, dA, dB, dC); });
    run("tiled 128x128x8 8x8", [&] { launch_tiled<128, 128, 8, 8, 8, 0, 0, 1>(M, N, K, 1, dA, dB, dC); });
    run("tiled 64x64x8 4x4 s4", [&] { launch_tiled<64, 64, 8, 4, 4, 0, 0, 1>(M, N, K, 4, dA, dB, dC); });
    run("tiled 32x32x32 s8", [&] { launch_tiled<32, 32, 32, 1, 1, 0, 0, 1>(M, N, K, 8, dA, dB, dC); });
    run("tiled 64x64x8 4x4 vec", [&] { launch_tiled<64, 64, 8, 4, 4, 1, 0, 1>(M, N, K, 1, dA, dB, dC); });
    run("tiled 128x128x8 8x8 vec", [&] { launch_tiled<128, 128, 8, 8, 8, 1, 0, 1>(M, N, K, 1, dA, dB, dC); });
    run("tiled 64x64x8 4x4 vec s4", [&] { launch_tiled<64, 64, 8, 4, 4, 1, 0, 1>(M, N, K, 4, dA, dB, dC); });
    run("tiled 64x64x8 4x4 pad", [&] { launch_tiled<64, 64, 8, 4, 4, 0, 1, 1>(M, N, K, 1, dA, dB, dC); });
    run("tiled 64x64x8 4x4 vec pad", [&] { launch_tiled<64, 64, 8, 4, 4, 1, 1, 1>(M, N, K, 1, dA, dB, dC); });
    run("tiled 128x128x8 8x8 vec pad", [&] { launch_tiled<128, 128, 8, 8, 8, 1, 1, 1>(M, N, K, 1, dA, dB, dC); });
    run("tiled 64x64x8 4x4 vec pad s4", [&] { launch_tiled<64, 64, 8, 4, 4, 1, 1, 1>(M, N, K, 4, dA, dB, dC); });
    run("tiled 64x64x8 4x4 st2", [&] { launch_tiled<64, 64, 8, 4, 4, 0, 0, 2>(M, N, K, 1, dA, dB, dC); });
    run("tiled 64x64x8 4x4 vec st2", [&] { launch_tiled<64, 64, 8, 4, 4, 1, 0, 2>(M, N, K, 1, dA, dB, dC); });
    run("tiled 64x64x8 4x4 vec st3", [&] { launch_tiled<64, 64, 8, 4, 4, 1, 0, 3>(M, N, K, 1, dA, dB, dC); });
    run("tiled 128x128x8 8x8 vec st3", [&] { launch_tiled<128, 128, 8, 8, 8, 1, 0, 3>(M, N, K, 1, dA, dB, dC); });
    run("tiled 64x64x8 4x4 vec st3 s4", [&] { launch_tiled<64, 64, 8, 4, 4, 1, 0, 3>(M, N, K, 4, dA, dB, dC); });
    // 56 KB of shared memory: needs the opt-in
    run("tiled 128x128x16 8x8 vec pad st3", [&] { launch_tiled<128, 128, 16, 8, 8, 1, 1, 3>(M, N, K, 1, dA, dB, dC); });

    std::printf("  %-32s %12s %10.4f %10.1f %8.1f%%\n", "cuBLAS", "(reference)",
                cublas_ms, gflops(M, N, K, cublas_ms), 100.0);

    CUDA_CHECK(cudaFree(dA));
    CUDA_CHECK(cudaFree(dB));
    CUDA_CHECK(cudaFree(dC));
    CUDA_CHECK(cudaFree(dRef));
    return failures;
}

int main() {
    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));
    // Default math mode = true FP32 (no TF32), so cuBLAS is a fair reference.
    CUBLAS_CHECK(cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH));

    const std::vector<Shape> shapes = {
        // ragged: nothing divides evenly
        {127, 257, 129, "tiny: launch overhead dominates"},
        // GPT-2 LM head, decode (one token)
        {1, 50257, 768, "memory bound"},
        // GPT-2 FFN down projection, prefill
        {512, 768, 3072, "compute bound"},
        // large square
        {4096, 4096, 4096, "compute bound"},
    };

    int failures = 0;
    for (const Shape& s : shapes) failures += test_shape(handle, s);

    CUBLAS_CHECK(cublasDestroy(handle));
    std::printf("\n%s (%d failure%s)\n", failures ? "SOME TESTS FAILED" : "ALL PASSED",
                failures, failures == 1 ? "" : "s");
    return failures ? 1 : 0;
}