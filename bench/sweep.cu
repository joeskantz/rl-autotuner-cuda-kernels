// Times every variant at every SPLITK value on one shape. Run by scripts/measure/sweep.py.
//
//   sweep M N K [--every S]                        timing CSV to stdout
//   sweep M N K --profile [--every S] [--rows F]   one launch per row, for ncu
//
// --every S keeps every S-th variant (for test runs).
// --rows F profiles only the rows listed in file F (one row index per line),
// numbered in timing-CSV order. Used to split ncu runs and re-profile rows.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

#include "common.cuh"
#include "variants.cuh"

constexpr int WARMUP = 3;
constexpr int REPS = 10;
static_assert(REPS % 2 == 0, "median below assumes an even REPS");
constexpr int MAX_TRIES = 3;       // re-time a row whose 10 runs disagree...
constexpr double MAX_CV = 0.05;    // ...by more than this (std / mean)

// max |out - ref| into *max_bits. Non-negative floats sort like their bits,
// so atomicMax on the bits works. NaN/inf in out gives inf.
__global__ void max_abs_diff(const float* out, const float* ref, size_t n, unsigned* max_bits) {
    float m = 0.0f;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        const float d = fabsf(out[i] - ref[i]);
        m = isfinite(d) ? fmaxf(m, d) : INFINITY;
    }
    for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, off));
    if (threadIdx.x % 32 == 0) atomicMax(max_bits, __float_as_uint(m));
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: sweep M N K [--profile] [--every S]\n");
        return 2;
    }
    const int M = std::atoi(argv[1]), N = std::atoi(argv[2]), K = std::atoi(argv[3]);
    bool profile = false;
    int every = 1;
    const char* rows_file = nullptr;
    for (int i = 4; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--profile")) profile = true;
        else if (!std::strcmp(argv[i], "--every") && i + 1 < argc) every = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--rows") && i + 1 < argc) rows_file = argv[++i];
    }

    const std::vector<Variant> all = all_variants();
    std::vector<Variant> variants;
    for (size_t i = 0; i < all.size(); i += every) variants.push_back(all[i]);

    const size_t sizeA = (size_t)M * K, sizeB = (size_t)K * N, sizeC = (size_t)M * N;
    std::vector<float> hA(sizeA), hB(sizeB);
    fill_random(hA, 1);
    fill_random(hB, 2);
    float *dA, *dB, *dC, *dRef;
    CUDA_CHECK(cudaMalloc(&dA, sizeA * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dB, sizeB * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dC, sizeC * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dRef, sizeC * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dA, hA.data(), sizeA * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, hB.data(), sizeB * sizeof(float), cudaMemcpyHostToDevice));

    // ncu flushes caches and locks clocks itself, so just launch each row once.
    // Row r is variant r / 4 at SPLITK_VALUES[r % 4], the timing CSV's order.
    if (profile) {
        const int nsplit = (int)SPLITK_VALUES.size();
        std::vector<int> rows;
        if (rows_file) {
            std::ifstream f(rows_file);
            for (int r; f >> r;) rows.push_back(r);
        } else {
            for (int r = 0; r < (int)variants.size() * nsplit; ++r) rows.push_back(r);
        }
        for (int r : rows) variants[r / nsplit].launch(M, N, K, SPLITK_VALUES[r % nsplit], dA, dB, dC);
        CUDA_CHECK_LAUNCH();
        CUDA_CHECK(cudaDeviceSynchronize());
        return 0;
    }

    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));
    CUBLAS_CHECK(cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH));  // no TF32
    launch_cublas(handle, M, N, K, dA, dB, dRef);
    std::vector<float> hRef(sizeC);
    CUDA_CHECK(cudaMemcpy(hRef.data(), dRef, sizeC * sizeof(float), cudaMemcpyDeviceToHost));
    double max_ref = 0.0;
    for (float x : hRef) max_ref = std::fmax(max_ref, std::fabs(x));
    unsigned* dMaxBits;
    CUDA_CHECK(cudaMalloc(&dMaxBits, sizeof(unsigned)));

    // writing 2x the L2 size evicts whatever A, B, C left in it
    int l2_bytes;
    CUDA_CHECK(cudaDeviceGetAttribute(&l2_bytes, cudaDevAttrL2CacheSize, 0));
    const size_t flush_bytes = 2 * (size_t)l2_bytes;
    void* dFlush;
    CUDA_CHECK(cudaMalloc(&dFlush, flush_bytes));

    cudaEvent_t start[REPS], stop[REPS];
    for (int r = 0; r < REPS; ++r) {
        CUDA_CHECK(cudaEventCreate(&start[r]));
        CUDA_CHECK(cudaEventCreate(&stop[r]));
    }

    // ~2 s of work so clocks ramp up before the first row
    const auto t0 = std::chrono::steady_clock::now();
    while (std::chrono::steady_clock::now() - t0 < std::chrono::seconds(2)) {
        for (int i = 0; i < 20; ++i) launch_cublas(handle, M, N, K, dA, dB, dRef);
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    std::printf("M,N,K,BM,BN,BK,TM,TN,VEC,STAGES,SPLITK,PAD,ms_median,ms_mean,ms_std,n_reps,n_tries,gflops\n");
    int failures = 0;
    for (const Variant& v : variants) {
        for (int splitk : SPLITK_VALUES) {
            // Other GPU work (the Windows desktop shares the GPU) sometimes slows a
            // few launches. The median ignores up to 4 slow runs; a row whose runs
            // still disagree is timed again (the last try is kept).
            float ms[REPS];
            double median = 0.0, mean = 0.0, var = 0.0;
            int tries = 0;
            while (tries < MAX_TRIES) {
                ++tries;
                for (int w = 0; w < WARMUP; ++w) v.launch(M, N, K, splitk, dA, dB, dC);
                for (int r = 0; r < REPS; ++r) {
                    CUDA_CHECK(cudaMemsetAsync(dFlush, 0, flush_bytes));
                    CUDA_CHECK(cudaEventRecord(start[r]));
                    v.launch(M, N, K, splitk, dA, dB, dC);
                    CUDA_CHECK(cudaEventRecord(stop[r]));
                }
                CUDA_CHECK_LAUNCH();
                CUDA_CHECK(cudaEventSynchronize(stop[REPS - 1]));

                mean = var = 0.0;
                for (int r = 0; r < REPS; ++r) {
                    CUDA_CHECK(cudaEventElapsedTime(&ms[r], start[r], stop[r]));
                    mean += ms[r] / REPS;
                }
                for (float x : ms) var += (x - mean) * (x - mean) / (REPS - 1);
                std::sort(ms, ms + REPS);
                median = (ms[REPS / 2 - 1] + ms[REPS / 2]) / 2.0;
                if (std::sqrt(var) / mean <= MAX_CV) break;
            }

            // check the last timed launch's output against cuBLAS
            CUDA_CHECK(cudaMemset(dMaxBits, 0, sizeof(unsigned)));
            max_abs_diff<<<1024, 256>>>(dC, dRef, sizeC, dMaxBits);
            unsigned bits;
            CUDA_CHECK(cudaMemcpy(&bits, dMaxBits, sizeof(bits), cudaMemcpyDeviceToHost));
            float max_diff;
            std::memcpy(&max_diff, &bits, sizeof(max_diff));
            const double err = max_diff / max_ref;
            if (!(err < TOLERANCE)) {
                ++failures;
                std::fprintf(stderr, "FAIL %d %d %d %d %d vec=%d pad=%d stages=%d splitk=%d: max_rel_err %.2e\n",
                            v.BM, v.BN, v.BK, v.TM, v.TN, v.VEC, v.PAD, v.STAGES, splitk, err);
            }

            std::printf("%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%.6g,%.6g,%.6g,%d,%d,%.6g\n",
                        M, N, K, v.BM, v.BN, v.BK, v.TM, v.TN, v.VEC, v.STAGES, splitk, v.PAD,
                        median, mean, std::sqrt(var), REPS, tries, gflops(M, N, K, (float)median));
        }
    }
    return failures ? 1 : 0;
}
