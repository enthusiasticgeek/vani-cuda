// Starter kernel #2: SAXPY ("Single-precision A*X Plus Y"),
// y[i] = alpha * x[i] + y[i], the classic BLAS Level-1 operation.
// f32 elements deliberately -- SAXPY is single-precision by
// definition (the double-precision equivalent is DAXPY, not shipped
// here; f64 element transfer for it would reuse this package's
// existing cuda_memcpy_*_f64 bindings if added later).
//
// Compile: nvcc -c kernels/saxpy.cu -o saxpy.o

#include <cuda_runtime.h>
#include <stdint.h>

__global__ void vc_saxpy_kernel(float alpha, const float *x, float *y, int64_t n) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    y[i] = alpha * x[i] + y[i];
  }
}

extern "C" {

int64_t vc_saxpy_func_ptr(void) {
  return (int64_t)(intptr_t)vc_saxpy_kernel;
}

// `x`, `y` are device pointers (as i64 handles, f32 elements); `y` is
// updated in place, matching BLAS SAXPY's own convention.
int32_t vc_launch_saxpy(float alpha, int64_t x, int64_t y, int64_t n) {
  if (n <= 0) {
    return (int32_t)cudaSuccess;
  }
  int threads = 256;
  int blocks = (int)((n + threads - 1) / threads);
  vc_saxpy_kernel<<<blocks, threads>>>(alpha, (const float *)(intptr_t)x,
                                        (float *)(intptr_t)y, n);
  return (int32_t)cudaGetLastError();
}

} // extern "C"
