// Starter kernel #1: elementwise vector addition, c[i] = a[i] + b[i].
// f64 elements, matching this package's cuda_memcpy_*_f64 bindings.
//
// Compile: nvcc -c kernels/vector_add.cu -o vector_add.o

#include <cuda_runtime.h>
#include <stdint.h>

__global__ void vc_vector_add_kernel(const double *a, const double *b, double *c, int64_t n) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    c[i] = a[i] + b[i];
  }
}

extern "C" {

// Returns the kernel's device-function address as an opaque i64, for
// use with vani-cuda's generic cuda_launch_kernel binding.
int64_t vc_vector_add_func_ptr(void) {
  return (int64_t)(intptr_t)vc_vector_add_kernel;
}

// Convenience wrapper: builds the launch configuration and args array
// internally so a caller doesn't have to. `a`, `b`, `c` are device
// pointers (as i64 handles, already cuda_malloc'd and populated by
// the caller); `n` is the element count.
int32_t vc_launch_vector_add(int64_t a, int64_t b, int64_t c, int64_t n) {
  if (n <= 0) {
    return (int32_t)cudaSuccess;
  }
  int threads = 256;
  int blocks = (int)((n + threads - 1) / threads);
  vc_vector_add_kernel<<<blocks, threads>>>((const double *)(intptr_t)a,
                                             (const double *)(intptr_t)b,
                                             (double *)(intptr_t)c, n);
  return (int32_t)cudaGetLastError();
}

} // extern "C"
