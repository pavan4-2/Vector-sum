#include <iostream>
#include <vector>
#include <random>
#include <chrono>
#include <omp.h>
#include <cuda.h>

using namespace std;

// ==============================
// OpenMP Dot Product
// ==============================
double dotProductOMP(const vector<double>& A, const vector<double>& B) {
    double sum = 0.0;

    #pragma omp parallel for reduction(+:sum)
    for (long long i = 0; i < A.size(); i++) {
        sum += A[i] * B[i];
    }

    return sum;
}

// ==============================
// CUDA Kernel (Block Reduction)
// ==============================
__global__ void dotProductKernel(double* A, double* B, double* partial, int N) {
    __shared__ double cache[256];

    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    int cacheIndex = threadIdx.x;

    double temp = 0;

    while (tid < N) {
        temp += A[tid] * B[tid];
        tid += blockDim.x * gridDim.x;
    }

    cache[cacheIndex] = temp;
    __syncthreads();

    // Reduction in shared memory
    int i = blockDim.x / 2;
    while (i != 0) {
        if (cacheIndex < i) {
            cache[cacheIndex] += cache[cacheIndex + i];
        }
        __syncthreads();
        i /= 2;
    }

    // write result for this block
    if (cacheIndex == 0) {
        partial[blockIdx.x] = cache[0];
    }
}

// ==============================
// CUDA Dot Product Wrapper
// ==============================
double dotProductCUDA(const vector<double>& A, const vector<double>& B, float &kernelTime) {
    int N = A.size();
    int bytes = N * sizeof(double);

    double *d_A, *d_B, *d_partial;

    int threads = 256;
    int blocks = 1024;

    cudaMalloc(&d_A, bytes);
    cudaMalloc(&d_B, bytes);
    cudaMalloc(&d_partial, blocks * sizeof(double));

    cudaMemcpy(d_A, A.data(), bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, B.data(), bytes, cudaMemcpyHostToDevice);

    // CUDA event timing
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);

    dotProductKernel<<<blocks, threads>>>(d_A, d_B, d_partial, N);

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    cudaEventElapsedTime(&kernelTime, start, stop);

    vector<double> partial(blocks);
    cudaMemcpy(partial.data(), d_partial, blocks * sizeof(double), cudaMemcpyDeviceToHost);

    double finalSum = 0;
    for (int i = 0; i < blocks; i++) {
        finalSum += partial[i];
    }

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_partial);

    return finalSum;
}

// ==============================
// MAIN FUNCTION
// ==============================
int main() {
    long long N = 100000000;  // 100M elements

    vector<double> A(N), B(N);

    // Random generator
    mt19937 rng(42);
    uniform_real_distribution<double> dist(0.0, 1.0);

    for (long long i = 0; i < N; i++) {
        A[i] = dist(rng);
        B[i] = dist(rng);
    }

    // ===== OpenMP Timing =====
    auto t0 = chrono::high_resolution_clock::now();
    double ompResult = dotProductOMP(A, B);
    auto t1 = chrono::high_resolution_clock::now();

    double ompTime = chrono::duration<double>(t1 - t0).count();

    // ===== CUDA Timing =====
    float kernelTime = 0;

    auto t2 = chrono::high_resolution_clock::now();
    double cudaResult = dotProductCUDA(A, B, kernelTime);
    auto t3 = chrono::high_resolution_clock::now();

    double cudaTotalTime = chrono::duration<double>(t3 - t2).count();

    // ===== Output =====
    cout << "OMP Result   : " << ompResult << endl;
    cout << "CUDA Result  : " << cudaResult << endl;

    cout << "\nOpenMP Time (CPU)         : " << ompTime << " sec";
    cout << "\nCUDA Total Time (GPU)     : " << cudaTotalTime << " sec";
    cout << "\nCUDA Kernel Time Only     : " << kernelTime / 1000.0 << " sec";

    cout << "\nSpeedup (OMP / CUDA Total): " << ompTime / cudaTotalTime << endl;

    return 0;
}
