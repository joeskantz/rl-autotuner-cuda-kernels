// Correctness check for every compiled variant at every SPLITK value against
// cuBLAS. Run before timing anything. Build and run: make check-variants

#include <cstdio>
#include <vector>

#include "common.cuh"
#include "variants.cuh"

struct Shape { int M, N, K; };

int main() {
    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));
    CUBLAS_CHECK(cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH));

    // Small shapes that hit the edge cases (a full check takes ~1 minute)
    const std::vector<Shape> shapes = {
        {127, 257, 129},  // ragged, scalar fallback (K, N not multiples of 4)
        {65, 132, 260},   // ragged, float4 path
        {33, 100, 50},    // A scalar (K % 4 != 0), B float4
        {3, 64, 8},       // one K tile: fewer tiles than STAGES
        {1, 768, 3072},   // decode-like: M = 1, long K
    };
    const std::vector<Variant> variants = all_variants();
    std::printf("%zu variants x %zu SPLITK values x %zu shapes\n",
                variants.size(), SPLITK_VALUES.size(), shapes.size());

    int checks = 0, failures = 0;
    for (const Shape& s : shapes) {
        const int M = s.M, N = s.N, K = s.K;
        const size_t sizeA = (size_t)M * K, sizeB = (size_t)K * N, sizeC = (size_t)M * N;

        std::vector<float> hA(sizeA), hB(sizeB), hC(sizeC), hRef(sizeC);
        fill_random(hA, 1);
        fill_random(hB, 2);

        float *dA, *dB, *dC;
        CUDA_CHECK(cudaMalloc(&dA, sizeA * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dB, sizeB * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dC, sizeC * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(dA, hA.data(), sizeA * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dB, hB.data(), sizeB * sizeof(float), cudaMemcpyHostToDevice));

        launch_cublas(handle, M, N, K, dA, dB, dC);
        CUDA_CHECK(cudaMemcpy(hRef.data(), dC, sizeC * sizeof(float), cudaMemcpyDeviceToHost));

        for (const Variant& v : variants) {
            for (int splitk : SPLITK_VALUES) {
                fill_nan_device(dC, sizeC);
                v.launch(M, N, K, splitk, dA, dB, dC);
                CUDA_CHECK_LAUNCH();
                CUDA_CHECK(cudaMemcpy(hC.data(), dC, sizeC * sizeof(float), cudaMemcpyDeviceToHost));

                const double err = max_rel_error(hC.data(), hRef.data(), sizeC);
                ++checks;
                if (!(err < TOLERANCE)) {  // also catches NaN
                    ++failures;
                    std::printf("FAIL BM=%d BN=%d BK=%d TM=%d TN=%d VEC=%d PAD=%d STAGES=%d "
                                "SPLITK=%d on %dx%dx%d: max_rel_err %.2e\n",
                                v.BM, v.BN, v.BK, v.TM, v.TN, v.VEC, v.PAD, v.STAGES,
                                splitk, M, N, K, err);
                }
            }
        }

        CUDA_CHECK(cudaFree(dA));
        CUDA_CHECK(cudaFree(dB));
        CUDA_CHECK(cudaFree(dC));
    }

    CUBLAS_CHECK(cublasDestroy(handle));
    std::printf("%s (%d checks, %d failure%s)\n", failures ? "SOME CHECKS FAILED" : "ALL PASSED",
                checks, failures, failures == 1 ? "" : "s");
    return failures ? 1 : 0;
}
