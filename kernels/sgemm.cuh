#pragma once

#include <cuda_pipeline_primitives.h>  // cp.async: __pipeline_memcpy_async etc.

// Shared memory per block in bytes (same formula as valid() in DATA_SPEC.md)
constexpr int sgemm_smem_bytes(int BM, int BN, int BK, int PAD, int STAGES) {
    const int P = PAD ? 4 : 0;
    return 4 * STAGES * (BM * (BK + P) + BK * (BN + P));
}

// Copy a ROWS x COLS tile of a row-major matrix (nrows x ncols) into shared
// memory, starting at global position (gr0, gc0). Writes 0 past the edges.
// VEC = 1: copy 4 floats at a time with one float4 load. Needs ncols % 4 == 0
// (rows stay 16-byte aligned); otherwise falls back to one float at a time.
// forceinline: inlined, the compiler knows dst is shared memory.
// P: padding floats at the end of each dst row (never written).
// ASYNC: copy with cp.async (returns before the data arrives; see
// __pipeline_wait_prior). Edges are zero-filled by copying 0 source bytes.
template <int ROWS, int COLS, int P, int NT, int VEC, bool ASYNC>
__device__ __forceinline__ void load_tile(float (*dst)[COLS + P],
                                          const float* __restrict__ src,
                                          int nrows, int ncols, int gr0, int gc0) {
    static_assert(!VEC || COLS % 4 == 0, "VEC needs tile rows of a multiple of 4 floats");
    if (VEC && ncols % 4 == 0) {
        for (int i = threadIdx.x; i < ROWS * COLS / 4; i += NT) {
            const int r = i / (COLS / 4);
            const int c = i % (COLS / 4) * 4;  // first of 4 columns
            const int gr = gr0 + r;
            const int gc = gc0 + c;
            // gc and ncols are multiples of 4, so all 4 are in bounds or none are
            const bool in = gr < nrows && gc < ncols;
            if (ASYNC) {
                __pipeline_memcpy_async(&dst[r][c], in ? &src[gr * ncols + gc] : src,
                                        16, in ? 0 : 16);
            } else {
                float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (in) v = *reinterpret_cast<const float4*>(&src[gr * ncols + gc]);
                *reinterpret_cast<float4*>(&dst[r][c]) = v;
            }
        }
    } else {
        for (int i = threadIdx.x; i < ROWS * COLS; i += NT) {
            const int r = i / COLS;
            const int c = i % COLS;
            const int gr = gr0 + r;
            const int gc = gc0 + c;
            const bool in = gr < nrows && gc < ncols;
            if (ASYNC) {
                __pipeline_memcpy_async(&dst[r][c], in ? &src[gr * ncols + gc] : src,
                                        4, in ? 0 : 4);
            } else {
                dst[r][c] = in ? src[gr * ncols + gc] : 0.0f;
            }
        }
    }
}

// Tiled SGEMM: C = A * B, all row-major (A: MxK, B: KxN, C: MxN).
// Each block computes a BM x BN tile of C, stepping along K in chunks of BK.
// Each thread computes a TM x TN sub-tile of that block tile.
// Split-K: with splitk > 1, blockIdx.z picks a slice of K, and each block
// adds its partial sum into C with atomicAdd (C must start at zero).
// PAD = 1: 4 extra floats per shared row to spread accesses across banks.
// STAGES: shared buffers per tile. 1 = load, then compute. 2-3 = cp.async
// loads the next tiles while the current one is computed.
// Launch with sgemm_smem_bytes(...) bytes of dynamic shared memory.
template <int BM, int BN, int BK, int TM, int TN, int VEC, int PAD, int STAGES>
__global__ void __launch_bounds__((BM / TM) * (BN / TN))
sgemm_tiled(int M, int N, int K, int splitk,
            const float* __restrict__ A,
            const float* __restrict__ B,
            float* __restrict__ C) {
    static_assert(BM % TM == 0 && BN % TN == 0, "sub-tiles must divide the tile");
    constexpr int NT = (BM / TM) * (BN / TN);  // threads per block
    static_assert(NT <= 1024, "too many threads per block");
    static_assert(STAGES >= 1 && STAGES <= 3, "STAGES must be 1, 2 or 3");

    // Shared-memory tiles: STAGES buffers each, carved out of the dynamic
    // allocation (static __shared__ is capped at 48 KB). As[s] is buffer s.
    // 16-byte aligned so float4 / cp.async writes are legal.
    // P = 4 (not 1) keeps padded rows 16-byte aligned too.
    constexpr int P = PAD ? 4 : 0;
    extern __shared__ __align__(16) float smem[];
    auto As = reinterpret_cast<float (*)[BM][BK + P]>(smem);
    auto Bs = reinterpret_cast<float (*)[BK][BN + P]>(smem + STAGES * BM * (BK + P));

    // Top-left corner of this block's tile in C
    const int row0 = blockIdx.y * BM;
    const int col0 = blockIdx.x * BN;

    // This thread's sub-tile position inside the block tile
    const int ty = threadIdx.x / (BN / TN);
    const int tx = threadIdx.x % (BN / TN);

    // This block's slice of K, rounded up to a multiple of BK so tiles
    // never straddle two slices. The last slice may be shorter or empty.
    const int k_per_split = ((K + splitk - 1) / splitk + BK - 1) / BK * BK;
    const int k_begin = blockIdx.z * k_per_split;
    const int k_end = min(K, k_begin + k_per_split);
    const int ntiles = (max(0, k_end - k_begin) + BK - 1) / BK;

    float acc[TM][TN] = {};  // running sums, kept in registers

    // Copy K-tile t of this slice into buffer t % STAGES
    auto load = [&](int t) {
        const int k0 = k_begin + t * BK;
        const int s = t % STAGES;
        load_tile<BM, BK, P, NT, VEC, (STAGES > 1)>(As[s], A, M, K, row0, k0);
        load_tile<BK, BN, P, NT, VEC, (STAGES > 1)>(Bs[s], B, K, N, k0, col0);
    };

    // Multiply buffer s: for each k, a TM column of A times a TN row of B
    auto compute = [&](int s) {
        #pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            float a[TM];
            float b[TN];
            #pragma unroll
            for (int i = 0; i < TM; ++i) a[i] = As[s][ty * TM + i][kk];
            #pragma unroll
            for (int j = 0; j < TN; ++j) b[j] = Bs[s][kk][tx * TN + j];

            #pragma unroll
            for (int i = 0; i < TM; ++i) {
                #pragma unroll
                for (int j = 0; j < TN; ++j) {
                    acc[i][j] += a[i] * b[j];
                }
            }
        }
    };

    if constexpr (STAGES == 1) {
        for (int t = 0; t < ntiles; ++t) {
            load(t);
            __syncthreads();  // tiles fully loaded before anything reads them
            compute(0);
            __syncthreads();  // everyone done reading before tiles are overwritten
        }
    } else {
        // Prologue: start loading the first STAGES - 1 tiles.
        // Commit even when there's nothing to load, so every iteration below
        // can count on exactly one commit group per tile.
        for (int t = 0; t < STAGES - 1; ++t) {
            if (t < ntiles) load(t);
            __pipeline_commit();
        }
        for (int t = 0; t < ntiles; ++t) {
            // Wait until tile t has landed (at most STAGES - 2 groups still
            // in flight), then sync so every thread's copies are visible.
            // The sync also means everyone finished computing tile t - 1,
            // so its buffer can be refilled.
            __pipeline_wait_prior(STAGES - 2);
            __syncthreads();
            // Refill that buffer with tile t + STAGES - 1, in the background
            if (t + STAGES - 1 < ntiles) load(t + STAGES - 1);
            __pipeline_commit();
            compute(t % STAGES);
        }
    }

    // Write this thread's sub-tile to C, skipping out-of-bounds elements.
    // One slice: plain store. Several slices: add into C atomically.
    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int r = row0 + ty * TM + i;
        #pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int c = col0 + tx * TN + j;
            if (r >= M || c >= N) continue;
            if (splitk == 1) C[r * N + c] = acc[i][j];
            else atomicAdd(&C[r * N + c], acc[i][j]);
        }
    }
}
