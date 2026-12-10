#include <cuda_runtime.h>
#include <bits/stdc++.h>
using namespace std;


__global__ void b_temp_scale(
    float* d_mat,
    float* scale,
    int rows,
    int cols
){
    int col = blockIdx.x*blockDim.x+threadIdx.x;
    int row = blockIdx.y*blockDim.y+threadIdx.y;
    if (row<rows&&col<cols){
        int i = static_cast<size_t>(row)*cols+col;
        d_mat[i]/=scale[row];
    }

}

int main(){
    size_t b = 8;
    size_t v = 128003;
    std::vector<float> logits(b * v);
    for (size_t i = 0; i < b; ++i) {
        for (size_t j = 0; j < v; ++j) {
            logits[i * v + j] = static_cast<float>((i + j) % 10000);
        }
    }
    vector<float> scales(v);
    for (int i = 0; i<b; i++){
        scales[i] = static_cast<float>((i % 10000) + 1);
    }
    int bytes1 = b*v*sizeof(float);
    int bytes2 = b*sizeof(float);
    float* d_mat = nullptr;
    float* scale = nullptr;
    cudaMalloc(&d_mat, bytes1);
    cudaMalloc(&scale, bytes2);
    cudaMemcpy(d_mat, logits.data(), bytes1, cudaMemcpyHostToDevice);
    cudaMemcpy(scale, scales.data(), bytes2, cudaMemcpyHostToDevice);
    dim3 threads(256, 1);
    dim3 blocks((v + threads.x - 1) / threads.x, b);
    b_temp_scale<<<blocks, threads>>>(
        d_mat,
        scale,
        b,
        v
    );
    vector<float> f_mat(b * v);
    cudaMemcpy(f_mat.data(), d_mat, bytes1, cudaMemcpyDeviceToHost);
    const float atol = 1e-5f;
    const float rtol = 1e-5f;
    size_t mismatches = 0;
    float max_abs_err = 0.0f;
    for (size_t i = 0; i < b; ++i) {
        for (size_t j = 0; j < v; ++j) {
            size_t idx = i * v + j;
            float expected = logits[idx] / scales[i];
            float got = f_mat[idx];
            float abs_err = std::fabs(got - expected);
            if (!std::isfinite(got) || abs_err > atol + rtol * std::fabs(expected)) {
                if (mismatches < 5) {
                    std::cerr << "Mismatch at (" << i << ", " << j << "): "
                            << "got " << got << ", expected " << expected << "\n";
                }
                ++mismatches;
            } else if (abs_err > max_abs_err) {
                max_abs_err = abs_err;
            }
        }
    }
    if (mismatches == 0) {
        std::cout << "PASS (max abs error: " << max_abs_err << ")\n";
    } else {
        std::cout << "FAIL (" << mismatches << " / " << (b * v) << " mismatches)\n";
    }
    cudaFree(d_mat);
    cudaFree(scale);

}