# pragma once 

// C = A * B, all row-major memory layout (A is MxK, B is KxN --> C is MxN)
// one thread computes one element of C
__global__ void sgemm_naive(int M, int N, int K, const float* __restrict__ A, 
                            const float* __restrict__ B, float* __restrict__ C) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= M || col >= N) {
        return;
    }
    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        sum += A[row * K + k] * B[k * N + col];
    }
    C[row * N + col] = sum;
}