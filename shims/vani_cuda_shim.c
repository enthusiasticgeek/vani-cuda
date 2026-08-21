// vani-cuda's C shim layer: thin, uniform wrappers around the CUDA
// Runtime API (cuda_runtime.h), translated to a plain C-ABI shape
// vāṇी's FFI boundary can call directly (see 09a_ffi_primer.md /
// docs/simd_ffi_shims.md in vani-compiler for the ABI rules this
// follows).
//
// Design choices, all deliberate:
//   - Every device pointer, stream handle, and event handle crosses
//     the vāṇī boundary as an opaque `i64` (int64_t here), never a
//     raw C pointer type. vāṇī v1's FFI ABI does not carry raw
//     pointer types (`*const T`/`*mut T`) across `extern "C" fn`
//     boundaries at all -- only scalars, Str, and ref T/mut ref T.
//     An `int64_t` is pointer-width on every platform this targets
//     (LP64 Linux/macOS, LLP64 Windows still uses 8-byte pointers),
//     so round-tripping a pointer through an i64 is bit-exact; this
//     is the same convention cast through every function below.
//   - Every wrapper returns cudaError_t translated to a plain
//     int32_t (cudaError_t's underlying representation is `int` in
//     every C ABI that matters here, so this is a lossless cast, not
//     a translation with error cases).
//   - Out-parameters (the pointer cudaMalloc etc. write their result
//     through) are `int64_t*`, matching vāṇī's `mut ref i64`.
//   - Every function is a THIN, uniform wrapper -- even the ones
//     that could theoretically bind directly against the real CUDA
//     symbol name via ABI-compatible parameter widths -- specifically
//     to keep exactly one place per operation doing the cudaError_t
//     cast and the pointer<->i64 conversion, rather than mixing
//     "direct extern" and "shim-wrapped" bindings inconsistently.
//
// UNTESTED ON REAL HARDWARE: written from CUDA's documented, stable
// Runtime API contract (unchanged in shape since CUDA 4/5) --
// confirmed to compile cleanly is the honest bar this can meet in
// this environment (no NVIDIA GPU, no CUDA Toolkit installed here).
// See README.md's "Hardware verification status" section.

#include <cuda_runtime.h>
#include <stdint.h>

// ---- Device management -----------------------------------------------

int32_t cuda_device_count(int64_t *out_count) {
  int count = 0;
  cudaError_t err = cudaGetDeviceCount(&count);
  *out_count = (int64_t)count;
  return (int32_t)err;
}

int32_t cuda_set_device(int32_t device) {
  return (int32_t)cudaSetDevice((int)device);
}

int32_t cuda_device_synchronize(void) {
  return (int32_t)cudaDeviceSynchronize();
}

int32_t cuda_get_last_error(void) {
  return (int32_t)cudaGetLastError();
}

const char *cuda_error_string(int32_t err) {
  return cudaGetErrorString((cudaError_t)err);
}

// ---- Memory management --------------------------------------------------

int32_t cuda_malloc(int64_t *out_ptr, int64_t size_bytes) {
  void *p = 0;
  cudaError_t err = cudaMalloc(&p, (size_t)size_bytes);
  *out_ptr = (int64_t)(intptr_t)p;
  return (int32_t)err;
}

int32_t cuda_free(int64_t ptr) {
  return (int32_t)cudaFree((void *)(intptr_t)ptr);
}

// Returns 1 if the CURRENT device (cudaGetDevice) supports the
// stream-ordered memory pool feature cuda_malloc_async/
// cuda_free_async need, 0 if not (or if the query itself failed --
// treated as "not supported" so callers default to the always-safe
// path). This is a genuine hardware/driver capability query
// (cudaDeviceGetAttribute), not a version guess -- it's what
// cuda_malloc_async/cuda_free_async themselves check internally to
// decide whether to actually use the pool allocator or transparently
// fall back to plain cudaMalloc/cudaFree. Exposed separately so a
// caller can make its own batching/performance decisions without
// needing to attempt an allocation first.
int32_t cuda_supports_async_alloc(void) {
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess) {
    return 0;
  }
  int supported = 0;
  if (cudaDeviceGetAttribute(&supported, cudaDevAttrMemoryPoolsSupported, device) != cudaSuccess) {
    return 0;
  }
  return supported ? 1 : 0;
}

// Stream-ordered allocation -- the current (CUDA 11.2+, standard by
// 2026) recommended pattern over plain cuda_malloc/cuda_free for any
// allocation inside a hot loop or pipeline: allocation/free become
// ordinary stream operations (like a kernel launch or memcpy),
// pooled and reused by the driver instead of round-tripping through
// the OS allocator on every call.
//
// AUTOMATIC HARDWARE FALLBACK: not every GPU/driver supports the
// stream-ordered memory pool feature this needs. Rather than failing
// outright on older hardware, these two functions check
// cuda_supports_async_alloc()'s same capability query at call time
// and transparently use plain cudaMalloc/cudaFree instead when
// unsupported -- the caller always gets a valid, correctly-freeable
// pointer either way, just without the pooling performance benefit on
// hardware that can't provide it. `stream` of 0 uses the default
// stream (ignored on the fallback path, since cudaMalloc/cudaFree
// aren't stream-ordered).
//
// Note this capability check happens on EVERY call (cheap -- a single
// driver query, no allocation work) rather than being cached, so it
// stays correct even if a program later calls cuda_set_device to
// switch to a device with different capabilities.
int32_t cuda_malloc_async(int64_t *out_ptr, int64_t size_bytes, int64_t stream) {
  void *p = 0;
  cudaError_t err;
  if (cuda_supports_async_alloc()) {
    err = cudaMallocAsync(&p, (size_t)size_bytes, (cudaStream_t)(intptr_t)stream);
  } else {
    err = cudaMalloc(&p, (size_t)size_bytes);
  }
  *out_ptr = (int64_t)(intptr_t)p;
  return (int32_t)err;
}

// See cuda_malloc_async's comment -- this must use the SAME
// capability-based dispatch as the allocation call, since
// cudaFreeAsync only accepts a pointer that actually came from
// cudaMallocAsync/the pool allocator (freeing a plain cudaMalloc
// pointer with cudaFreeAsync, or vice versa, is undefined behavior).
// This works because the capability being queried is a fixed
// property of the (device, driver) pair, not something that changes
// between the matching alloc/free call pair in practice.
int32_t cuda_free_async(int64_t ptr, int64_t stream) {
  if (cuda_supports_async_alloc()) {
    return (int32_t)cudaFreeAsync((void *)(intptr_t)ptr, (cudaStream_t)(intptr_t)stream);
  }
  return (int32_t)cudaFree((void *)(intptr_t)ptr);
}

int32_t cuda_memset(int64_t ptr, int32_t value, int64_t n_bytes) {
  return (int32_t)cudaMemset((void *)(intptr_t)ptr, (int)value, (size_t)n_bytes);
}

// Host -> Device, element type i64 (8 bytes/element).
int32_t cuda_memcpy_h2d_i64(int64_t dst_device, const int64_t *src_host, int64_t n_elements) {
  return (int32_t)cudaMemcpy((void *)(intptr_t)dst_device, src_host,
                              (size_t)n_elements * sizeof(int64_t),
                              cudaMemcpyHostToDevice);
}

// Device -> Host, element type i64.
int32_t cuda_memcpy_d2h_i64(int64_t *dst_host, int64_t src_device, int64_t n_elements) {
  return (int32_t)cudaMemcpy(dst_host, (const void *)(intptr_t)src_device,
                              (size_t)n_elements * sizeof(int64_t),
                              cudaMemcpyDeviceToHost);
}

// Device -> Device, element type i64.
int32_t cuda_memcpy_d2d_i64(int64_t dst_device, int64_t src_device, int64_t n_elements) {
  return (int32_t)cudaMemcpy((void *)(intptr_t)dst_device, (const void *)(intptr_t)src_device,
                              (size_t)n_elements * sizeof(int64_t),
                              cudaMemcpyDeviceToDevice);
}

// Host -> Device, element type f64 (double, 8 bytes/element).
int32_t cuda_memcpy_h2d_f64(int64_t dst_device, const double *src_host, int64_t n_elements) {
  return (int32_t)cudaMemcpy((void *)(intptr_t)dst_device, src_host,
                              (size_t)n_elements * sizeof(double),
                              cudaMemcpyHostToDevice);
}

// Device -> Host, element type f64.
int32_t cuda_memcpy_d2h_f64(double *dst_host, int64_t src_device, int64_t n_elements) {
  return (int32_t)cudaMemcpy(dst_host, (const void *)(intptr_t)src_device,
                              (size_t)n_elements * sizeof(double),
                              cudaMemcpyDeviceToHost);
}

// Device -> Device, element type f64.
int32_t cuda_memcpy_d2d_f64(int64_t dst_device, int64_t src_device, int64_t n_elements) {
  return (int32_t)cudaMemcpy((void *)(intptr_t)dst_device, (const void *)(intptr_t)src_device,
                              (size_t)n_elements * sizeof(double),
                              cudaMemcpyDeviceToDevice);
}

// Host -> Device, element type f32 (float, 4 bytes/element) -- the
// dtype most GPU-accelerated ML workloads actually use (TensorRT
// models very much included; see vani-tensorrt). Added 2026-08-20
// after the f64-only original release left no way to move real typed
// data for an f32 tensor across this boundary.
int32_t cuda_memcpy_h2d_f32(int64_t dst_device, const float *src_host, int64_t n_elements) {
  return (int32_t)cudaMemcpy((void *)(intptr_t)dst_device, src_host,
                              (size_t)n_elements * sizeof(float),
                              cudaMemcpyHostToDevice);
}

// Device -> Host, element type f32.
int32_t cuda_memcpy_d2h_f32(float *dst_host, int64_t src_device, int64_t n_elements) {
  return (int32_t)cudaMemcpy(dst_host, (const void *)(intptr_t)src_device,
                              (size_t)n_elements * sizeof(float),
                              cudaMemcpyDeviceToHost);
}

// Device -> Device, element type f32.
int32_t cuda_memcpy_d2d_f32(int64_t dst_device, int64_t src_device, int64_t n_elements) {
  return (int32_t)cudaMemcpy((void *)(intptr_t)dst_device, (const void *)(intptr_t)src_device,
                              (size_t)n_elements * sizeof(float),
                              cudaMemcpyDeviceToDevice);
}

// ---- Streams --------------------------------------------------------------

int32_t cuda_stream_create(int64_t *out_stream) {
  cudaStream_t s;
  cudaError_t err = cudaStreamCreate(&s);
  *out_stream = (int64_t)(intptr_t)s;
  return (int32_t)err;
}

int32_t cuda_stream_destroy(int64_t stream) {
  return (int32_t)cudaStreamDestroy((cudaStream_t)(intptr_t)stream);
}

int32_t cuda_stream_synchronize(int64_t stream) {
  return (int32_t)cudaStreamSynchronize((cudaStream_t)(intptr_t)stream);
}

// ---- Events -----------------------------------------------------------

int32_t cuda_event_create(int64_t *out_event) {
  cudaEvent_t e;
  cudaError_t err = cudaEventCreate(&e);
  *out_event = (int64_t)(intptr_t)e;
  return (int32_t)err;
}

int32_t cuda_event_destroy(int64_t event) {
  return (int32_t)cudaEventDestroy((cudaEvent_t)(intptr_t)event);
}

// stream == 0 means the default stream, matching CUDA's own convention.
int32_t cuda_event_record(int64_t event, int64_t stream) {
  return (int32_t)cudaEventRecord((cudaEvent_t)(intptr_t)event, (cudaStream_t)(intptr_t)stream);
}

int32_t cuda_event_synchronize(int64_t event) {
  return (int32_t)cudaEventSynchronize((cudaEvent_t)(intptr_t)event);
}

// CUDA reports elapsed time as a float (f32); widened to f64 here to
// match this ecosystem's dominant "prefer f64 on the vāṇī side"
// convention (see e.g. vani-probability/vani-ml).
int32_t cuda_event_elapsed_time(double *out_ms, int64_t start_event, int64_t end_event) {
  float ms = 0.0f;
  cudaError_t err = cudaEventElapsedTime(&ms, (cudaEvent_t)(intptr_t)start_event,
                                          (cudaEvent_t)(intptr_t)end_event);
  *out_ms = (double)ms;
  return (int32_t)err;
}

// ---- Kernel launch (generic) -----------------------------------------

// Wraps cudaLaunchKernel directly (the plain-C-ABI Runtime API entry
// point), NOT the `<<<...>>>` triple-chevron syntax -- the chevron
// form is a CUDA C++ language extension, not something a C-ABI
// `extern "C" fn` declaration can express or that a non-nvcc
// compiler could even parse.
//
// `func_ptr` is the target kernel's function pointer as an i64 (a
// `__global__` kernel function's address, taken on the C/C++ side --
// there is no way to obtain this from vāṇī source directly, since
// vāṇī cannot itself emit or address GPU device code; the caller
// gets it from a small per-kernel C helper, see kernels/*.cu +
// their launch wrappers below for the pattern this package ships).
//
// `args_ptr` is a `void**` (an array of pointers, one per kernel
// parameter, each pointing at that parameter's value) as an i64 --
// building this array correctly is the caller's responsibility; see
// README.md's "Building the args array" section. `shared_mem` is the
// dynamic shared-memory byte count (0 if the kernel doesn't use
// dynamic shared memory). `stream` is 0 for the default stream.
int32_t cuda_launch_kernel(int64_t func_ptr,
                            int32_t grid_x, int32_t grid_y, int32_t grid_z,
                            int32_t block_x, int32_t block_y, int32_t block_z,
                            int64_t args_ptr, int64_t shared_mem, int64_t stream) {
  // Aggregate-initialized, not the C++ constructor-call form (`dim3
  // grid(x, y, z)`) -- deliberately, so this whole file stays plain
  // ANSI C, compilable by vāṇी's existing `--link-with shim.c` + $CC
  // pipeline (a plain `cc`, not `nvcc`). `dim3` is `{unsigned int x,
  // y, z}` with no other members in C mode (vector_types.h only adds
  // the constructor under `#if defined(__cplusplus)`), so this is a
  // completely ordinary aggregate initializer, not relying on any
  // GNU/compiler extension.
  dim3 grid = {(unsigned int)grid_x, (unsigned int)grid_y, (unsigned int)grid_z};
  dim3 block = {(unsigned int)block_x, (unsigned int)block_y, (unsigned int)block_z};
  cudaError_t err = cudaLaunchKernel((const void *)(intptr_t)func_ptr, grid, block,
                                      (void **)(intptr_t)args_ptr,
                                      (size_t)shared_mem, (cudaStream_t)(intptr_t)stream);
  return (int32_t)err;
}
