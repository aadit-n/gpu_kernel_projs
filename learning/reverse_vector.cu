#include <cuda_runtime.h>
#include <bits/stdc++.h>
using namespace std;

__global__ void rev_vec(
    const int* A,
    int* B,
    int N
){
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i<N){
        B[N-i-1] = A[i];
    }
}

int main(){
    const int N = 1000003;
    vector<int> h_A(N);
    vector<int> h_B(N);
    for (int i = 0; i<N; i++){
        h_A[i] = i%100;
    }
    size_t bytes = N*sizeof(float);

    int* d_A = nullptr;
    int* d_B = nullptr;
    cudaMalloc(&d_A, bytes);
    cudaMalloc(&d_B, bytes);

    cudaMemcpy(d_A, h_A.data(), bytes, cudaMemcpyHostToDevice);
    int threads = 256;
    int blocks = (N+threads-1)/threads;
    rev_vec<<<blocks, threads>>>(
        d_A, d_B, N
    );

    cudaMemcpy(h_B.data(), d_B, bytes, cudaMemcpyDeviceToHost);
    int errors = 0;
    for (int i = 0; i<N; i++){
        if (h_B[i]!=h_A[N-i-1]){
            errors++;
        }
    }
    cout << errors;
}