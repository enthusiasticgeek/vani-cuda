// Starter kernel #3: naive (non-tiled) matrix multiply, C = A * B.
// A is m x k, B is k x n, C is m x n, all row-major, f64 elements.
// Deliberately the simplest correct implementation (one thread per
// output element, no shared-memory tiling) -- this is a starter
// kernel to prove the launch pipeline end-to-end, not a performance
// reference. A tiled/shared-memory version is real future work if
// this package sees real use.
//
// Compile: nvcc -c kernels/matmul_naive.cu -o matmul_naive.o

#include <cuda_runtime.h>
#include <stdint.h>

__global__ void vc_matmul_naive_kernel(const double *a, const double *b, double *c,
                                        int64_t m, int64_t k, int64_t n) {
  int64_t row = (int64_t)blockIdx.y * blockDim.y + threadIdx.y;
  int64_t col = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (row < m && col < n) {
    double acc = 0.0;
    for (int64_t i = 0; i < k; i++) {
      acc += a[row * k + i] * b[i * n + col];
    }
    c[row * n + col] = acc;
  }
}

extern "C" {

int64_t vc_matmul_naive_func_ptr(void) {
  return (int64_t)(intptr_t)vc_matmul_naive_kernel;
}

// `a`, `b`, `c` are device pointers (as i64 handles, f64 elements,
// row-major). `m`, `k`, `n` are the dimensions described above.
int32_t vc_launch_matmul_naive(int64_t a, int64_t b, int64_t c,
                                int64_t m, int64_t k, int64_t n) {
  if (m <= 0 || k <= 0 || n <= 0) {
    return (int32_t)cudaSuccess;
  }
  dim3 threads(16, 16);
  dim3 blocks((unsigned int)((n + threads.x - 1) / threads.x),
              (unsigned int)((m + threads.y - 1) / threads.y));
  vc_matmul_naive_kernel<<<blocks, threads>>>((const double *)(intptr_t)a,
                                               (const double *)(intptr_t)b,
                                               (double *)(intptr_t)c, m, k, n);
  return (int32_t)cudaGetLastError();
}

} // extern "C"
