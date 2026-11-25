#pragma once

// Tiled SGEMM: C = A * B, all row-major (A: MxK, B: KxN, C: MxN).
// Each block computes a BM x BN tile of C, stepping along K in chunks of BK.
// Each thread computes a TM x TN sub-tile of that block tile.
template <int BM, int BN, int BK, int TM, int TN>
__global__ void __launch_bounds__((BM / TM) * (BN / TN))
sgemm_tiled(int M, int N, int K,
            const float* __restrict__ A,
            const float* __restrict__ B,
            float* __restrict__ C) {
    static_assert(BM % TM == 0 && BN % TN == 0, "sub-tiles must divide the tile");
    constexpr int NT = (BM / TM) * (BN / TN);  // threads per block
    static_assert(NT <= 1024, "too many threads per block");

    // Shared-memory tiles, reused by every thread in the block
    __shared__ float As[BM][BK];
    __shared__ float Bs[BK][BN];

    // Top-left corner of this block's tile in C
    const int row0 = blockIdx.y * BM;
    const int col0 = blockIdx.x * BN;

    // This thread's sub-tile position inside the block tile
    const int ty = threadIdx.x / (BN / TN);
    const int tx = threadIdx.x % (BN / TN);

    float acc[TM][TN] = {};  // running sums, kept in registers

    for (int k0 = 0; k0 < K; k0 += BK) {
        // Copy the A tile (BM x BK); write 0 past the matrix edges
        for (int i = threadIdx.x; i < BM * BK; i += NT) {
            const int r = i / BK;
            const int c = i % BK;
            const int gr = row0 + r;  // global row in A
            const int gc = k0 + c;    // global col in A
            As[r][c] = (gr < M && gc < K) ? A[gr * K + gc] : 0.0f;
        }
        // Copy the B tile (BK x BN), same pattern
        for (int i = threadIdx.x; i < BK * BN; i += NT) {
            const int r = i / BN;
            const int c = i % BN;
            const int gr = k0 + r;    // global row in B
            const int gc = col0 + c;  // global col in B
            Bs[r][c] = (gr < K && gc < N) ? B[gr * N + gc] : 0.0f;
        }

        __syncthreads();  // tiles fully loaded before anything reads them

        // Multiply: for each k, a TM column of A times a TN row of B
        #pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            float a[TM];
            float b[TN];
            #pragma unroll
            for (int i = 0; i < TM; ++i) a[i] = As[ty * TM + i][kk];
            #pragma unroll
            for (int j = 0; j < TN; ++j) b[j] = Bs[kk][tx * TN + j];

            #pragma unroll
            for (int i = 0; i < TM; ++i) {
                #pragma unroll
                for (int j = 0; j < TN; ++j) {
                    acc[i][j] += a[i] * b[j];
                }
            }
        }

        __syncthreads();  // everyone done reading before tiles are overwritten
    }

    // Write this thread's sub-tile to C, skipping out-of-bounds elements
    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int r = row0 + ty * TM + i;
        #pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int c = col0 + tx * TN + j;
            if (r < M && c < N) C[r * N + c] = acc[i][j];
        }
    }
}
