# vani-cuda — TODO

> Scoped in [kosh-index/ROADMAP.md](https://github.com/enthusiasticgeek/kosh-index/blob/main/ROADMAP.md#planned-hardware-acceleration-tier-scoped-2026-08-17-not-started)
> 2026-08-17, implementation started 2026-08-20. First FFI-based Kosh
> package. Targets 2026-era CUDA/GPU generations only, no backward
> compatibility -- see README.md's "Target generation, no backward
> compatibility" and "Hardware verification status" sections before
> relying on anything here.

---

## v0.1.0 — Implemented, compile-verified, hardware-UNVERIFIED

### Device management (5 functions)
- [x] `cuda_device_count`, `cuda_set_device`
- [x] `cuda_device_synchronize`, `cuda_get_last_error`, `cuda_error_string`

### Memory management (12 functions)
- [x] `cuda_malloc`, `cuda_free`, `cuda_memset`
- [x] `cuda_malloc_async`, `cuda_free_async` — stream-ordered
      allocation, the current (CUDA 11.2+, standard by 2026)
      recommended pattern for hot-loop/pipeline allocation; added
      2026-08-20 per explicit "no backward compatibility, target
      2026+" direction
- [x] `cuda_supports_async_alloc` — added 2026-08-20: `cuda_malloc_async`/
      `cuda_free_async` now check this same capability internally and
      transparently fall back to `cuda_malloc`/`cuda_free` on hardware
      that doesn't support stream-ordered memory pools, rather than
      failing outright -- a real runtime hardware-capability check
      (`cudaDeviceGetAttribute`), not a version guess, and the one
      deliberate exception to this package's otherwise-strict "no
      compatibility layer" stance (see README's "Target generation"
      section)
- [x] `cuda_memcpy_{h2d,d2h,d2d}_i64` (3 functions)
- [x] `cuda_memcpy_{h2d,d2h,d2d}_f64` (3 functions)

### Streams (3 functions)
- [x] `cuda_stream_create`, `cuda_stream_destroy`, `cuda_stream_synchronize`

### Events (5 functions)
- [x] `cuda_event_create`, `cuda_event_destroy`, `cuda_event_record`,
      `cuda_event_synchronize`, `cuda_event_elapsed_time`

### Generic kernel launch (1 function)
- [x] `cuda_launch_kernel` — wraps `cudaLaunchKernel` directly, not
      the `<<<...>>>` CUDA C++ syntax (see README's "Why the shim is
      plain C" section for why that distinction matters here)

### Starter kernels (3 kernels, 6 functions)
- [x] `vector_add` — elementwise `c[i] = a[i] + b[i]`, f64
- [x] `saxpy` — `y[i] = alpha*x[i] + y[i]`, f32 (BLAS convention)
- [x] `matmul_naive` — `C = A*B`, f64, one thread per output element,
      no shared-memory tiling (a starter kernel proving the pipeline,
      not a performance reference)
- [x] each kernel ships both a `*_func_ptr()` getter (for the generic
      `cuda_launch_kernel` path) and a `vc_launch_*` convenience
      wrapper (builds the args array / launch config internally)

### Convenience (1 function)
- [x] `cuda_check` — turns an error code into `""` (success) or
      `cuda_error_string`'s message

**Total: 33 vāṇी-facing functions across 6 categories.**

### Validation performed
- [x] Every declaration in `src/lib.vani` passes `vanic check`
- [x] `tests/test_bindings_typecheck.vani` exercises every single
      binding and type-checks cleanly
- [x] `vanic build --backend=c` (no `--link-with`) confirms codegen
      references every shim symbol by the exact correct name
      (`undefined reference to 'cuda_malloc'` etc. for all 30, not a
      compile-time error)
- [x] `shims/vani_cuda_shim.c` reaches the system C compiler via
      `--link-with` and fails only on the absent `cuda_runtime.h` --
      confirmed the shim file itself has no syntax issues a plain
      ANSI C compiler would catch independent of the CUDA headers

### NOT validated (needs real hardware + CUDA Toolkit)
- [ ] Any actual `cudaMalloc`/`cudaMemcpy`/kernel-launch call
- [ ] The shim compiling against real `cuda_runtime.h` (written from
      documented API signatures, not compile-checked against the
      actual header in this environment -- no CUDA Toolkit installed)
- [ ] `nvcc` accepting `kernels/*.cu` as written
- [ ] Numerical correctness of any of the three starter kernels
- [ ] `cuda_launch_kernel`'s generic args-array path end-to-end (only
      the starter kernels' own convenience wrappers, which build the
      args array in C rather than vāṇī, have a concretely worked
      example)

## Compiler-side finding along the way

Publishing this package surfaced a real `vanic publish`/`vanic vendor`
gap: the tarball builder (`copy_dir_vani` in `vani-compiler/src/manifest.rs`)
only ever included `*.vani` + `vani.toml`, silently dropping any native
shim source -- which would have made an FFI-based package unshippable
through the registry. Fixed upstream in `vani-compiler` (extended the
filter to also carry `.c`/`.h`/`.cu`/`.cuh`, deliberately still
excluding compiled `.o`/`.a` since those are platform/arch-specific),
with a regression test (`copy_dir_vani_includes_native_ffi_shim_sources`
in `src/manifest.rs`). Requires a `vani-compiler` release that includes
this fix before `vanic publish` will actually ship this package's shim
correctly.

## Known tooling gap

`tools/gen_api_tutorial.py` (shared across every Kosh package) only
extracts functions that have a `{ ... }` body -- it doesn't recognize
body-less `extern "C" fn name(...);` FFI declarations, so the
auto-generated API-reference tutorial currently documents only 1 of
this package's 30 functions (`cuda_check`, the one with a body). The
README's function table is the actual complete reference until/unless
`gen_api_tutorial.py` is extended to handle `extern` declarations --
not done here since this is currently the only FFI-heavy Kosh package
and didn't seem to justify a generic-tool change yet.

## Future work (not started, no estimate)

- [ ] Real hardware validation once available (see README) -- the
      actual gate on calling v0.1.0 "confirmed correct" rather than
      "compiles clean"
- [ ] `vani-rocm` -- mirrors this package's pattern for AMD/HIP
- [ ] `vani-tensorrt` -- separate design, C++-object-shaped API needs
      its own shim architecture, not a reuse of this pattern
- [ ] A tiled/shared-memory `matmul` kernel, if real use shows the
      naive one is a bottleneck
- [ ] `cudaMemcpyAsync`/stream-attached memcpy variants, if a real
      workload needs overlap between transfer and compute
- [ ] **`f32` typed memcpy helpers** (`cuda_memcpy_{h2d,d2h,d2d}_f32`)
      -- found 2026-08-20 while writing the real-hardware testing
      guide (`~/vani_gpu_hardware_testing_guide.md`, private): this
      package only ships `i64`/`f64` typed copy helpers, but
      GPU-accelerated ML workloads (TensorRT models very much
      included) overwhelmingly use `f32` tensors, not `f64`. Right now
      there's no way to copy real typed `f32` data across the FFI
      boundary through this package's own helpers -- `cuda_malloc`/
      `cuda_memset` still work fine (byte-count based, dtype-agnostic),
      but populating a `Vec<f32>`'s worth of real data host<->device
      needs this gap closed first. Directly blocks a *numerically
      meaningful* combined vani-cuda + vani-tensorrt example; the
      current one can only test that the pipeline doesn't crash, not
      that inference produces correct output.
