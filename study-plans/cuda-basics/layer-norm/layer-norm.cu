#include <cuda_runtime.h>
#include <math.h>

// Sums `val` across all threads in the block. Every thread gets the total back.
__device__ float block_sum(float val, float* s) {
    int tid = threadIdx.x;
    s[tid] = val;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (tid < stride) s[tid] += s[tid + stride];
        __syncthreads();
    }
    float total = s[0];
    __syncthreads();          // everyone has read s[0] before s can be reused
    return total;
}

__global__ void layer_norm_kernel(const float* input, const float* gamma, const float* beta,
                                  float* output, int M, int N, float eps) {
    __shared__ float s[256];
    const float* x = input  + blockIdx.x * N;   // this block's row
    float*       y = output + blockIdx.x * N;
    int tid = threadIdx.x;

    // mean
    float local = 0.0f;
    for (int i = tid; i < N; i += blockDim.x) local += x[i];
    float mean = block_sum(local, s) / N;

    // variance
    local = 0.0f;
    for (int i = tid; i < N; i += blockDim.x) {
        float d = x[i] - mean;
        local += d * d;
    }
    float inv_std = rsqrtf(block_sum(local, s) / N + eps);

    // normalize + affine
    for (int i = tid; i < N; i += blockDim.x)
        y[i] = (x[i] - mean) * inv_std * gamma[i] + beta[i];
}

extern "C" void solve(const float* input, const float* gamma, const float* beta, float* output, int M, int N, float eps) {
    int threads = 256;
    dim3 blocks(M);
    layer_norm_kernel<<<blocks, threads>>>(input, gamma, beta, output, M, N, eps);
    cudaDeviceSynchronize();
}
