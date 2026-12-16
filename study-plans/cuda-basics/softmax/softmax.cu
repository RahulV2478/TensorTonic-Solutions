#include <cuda_runtime.h>
__global__ void softmax_kernel(const float* input, float* output, int N) {
    // Write the float32 results into output; this kernel returns no value.]
    int tid = threadIdx.x;
    if (blockIdx.x != 0) return;
    __shared__ float s[256];


    float local_max = -INFINITY;
    for (int i = tid; i < N; i += blockDim.x)
        local_max = fmaxf(local_max, input[i]);     // each thread's max over its elements
    
    s[tid] = local_max;
    __syncthreads();
    for (int stride = 128; stride > 0; stride /= 2) {
        if (tid < stride) s[tid] = fmaxf(s[tid], s[tid + stride]);
        __syncthreads();
    }
    float row_max = s[0];
    __syncthreads();
    
    float sum = 0;
    for(int i = threadIdx.x; i < N; i += blockDim.x){
        sum += expf(input[i] - row_max);
            }
    s[threadIdx.x] = sum;
    __syncthreads();

    for(int i = 128; i > 0; i /= 2){
        if(threadIdx.x < i) s[threadIdx.x] += s[threadIdx.x + i];
        __syncthreads();
    }

    float total_sum = s[0];

    for (int j = threadIdx.x; j < N; j += blockDim.x){
        output[j] = expf(input[j] - row_max) / total_sum;
    }
}

extern "C" void solve(const float* input, float* output, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    softmax_kernel<<<blocks, threads>>>(input, output, N);
    cudaDeviceSynchronize();
}