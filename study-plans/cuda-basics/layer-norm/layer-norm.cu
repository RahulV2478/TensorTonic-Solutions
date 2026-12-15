#include <cuda_runtime.h>
#include <math.h>

__global__ void layer_norm_kernel(const float* input, const float* gamma, const float* beta, float* output, int M, int N, float eps) {
    // Write code here
    int row = blockIdx.x;
    int tid = threadIdx.x;
    
    float sum = 0;
    
    for(int i = tid; i < N; i += blockDim.x){
        sum += input[row * N + i];     
    }
    __shared__ float s[256];
    s[tid] = sum;              // each thread writes its partial sum
    __syncthreads();

    for (int stride = 128; stride >= 1; stride /= 2){
        if (tid < stride) s[tid] += s[tid + stride];
        __syncthreads();
    }

    float mean = s[0] / N;
    __syncthreads();   
    sum = 0;
    for(int i = tid; i < N; i += blockDim.x){
        float d = (input[row * N + i] - mean) ;  
        sum += d * d;
    }
    
    s[tid] = sum;
    __syncthreads();
   for (int stride = 128; stride >= 1; stride /= 2){
        if (tid < stride) s[tid] += s[tid + stride];
        __syncthreads();
    }
    float var = s[0]/N;
    float inv_var = rsqrtf(var + eps);
    for (int i = tid; i < N; i += blockDim.x) {
            output[row * N + i] = (input[row * N + i] - mean) * inv_var * gamma[i] + beta[i];
        }
        
    }  


extern "C" void solve(const float* input, const float* gamma, const float* beta, float* output, int M, int N, float eps) {
    int threads = 256;
    dim3 blocks(M);
    layer_norm_kernel<<<blocks, threads>>>(input, gamma, beta, output, M, N, eps);
    cudaDeviceSynchronize();
}
