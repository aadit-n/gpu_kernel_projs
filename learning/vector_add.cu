#include <cuda_runtime.h>
#include <bits/stdc++.h>

__global__ void vectorAdd(
    const float* A,
    const float* B,
    float* C,
    int N
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < N) {
        C[i] = A[i] + B[i];
    }
}

__global__ void vectorMult(
    const float* A,
    const float* B,
    float* C,
    int N
){
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i<N){
        C[i] = A[i]*B[i];
    }
}

int main() {
    const int N = 1000003;
    const size_t bytes = N * sizeof(float);

    std::vector<float> h_A(N);
    std::vector<float> h_B(N);
    std::vector<float> h_C(N);

    for (int i = 0; i < N; i++) {
        h_A[i] = static_cast<float>(i % 100);
        h_B[i] = static_cast<float>(i % 50);
    }

    float* d_A = nullptr;
    float* d_B = nullptr;
    float* d_C = nullptr;

    cudaMalloc(&d_A, bytes);
    cudaMalloc(&d_B, bytes);
    cudaMalloc(&d_C, bytes);

    cudaMemcpy(
        d_A, h_A.data(), bytes,
        cudaMemcpyHostToDevice
    );

    cudaMemcpy(
        d_B, h_B.data(), bytes,
        cudaMemcpyHostToDevice
    );
    const int threads = 256;
    const int blocks = (N + threads - 1) / threads;
    vectorMult<<<blocks, threads>>>(
        d_A, d_B, d_C, N
    );
    cudaGetLastError();
    cudaDeviceSynchronize();

    cudaMemcpy(
        h_C.data(), d_C, bytes,
        cudaMemcpyDeviceToHost
    );

    int errors = 0;

    for (int i = 0; i < N; i++) {
        float expected = h_A[i] + h_B[i];

        if (h_C[i] != expected) {
            errors++;
        }
    }

    std::cout << "Errors: "
              << errors << '\n';

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
}