# vani-cuda

> **Caveat: not yet validated on a real accelerator.** These bindings
> type-check, and the generated code references every shim symbol by its
> exact name, but none of them has been run on an actual NVIDIA GPU with the
> CUDA Toolkit runtime. Treat this package as unverified until it is. Before
> relying on it, run the examples and your own workload on real hardware and
> compare results against a reference (the vendor's samples, or the same
> computation on the CPU). Reports from real-hardware runs are welcome.

Host-side CUDA Runtime API bindings for the
[vāṇी compiler](https://github.com/enthusiasticgeek/vani-compiler), via
`extern "C"` FFI. Allocate device memory, copy data to/from the GPU,
launch kernels, and manage streams/events from vāṇी source.

## Target generation, no backward compatibility

This package targets **2026-era CUDA Toolkits and NVIDIA GPUs, full
stop** -- there is no attempt to support older CUDA releases or
compatibility shims for legacy behavior. Concretely:

- Memory management includes the stream-ordered async allocator
  (`cuda_malloc_async`/`cuda_free_async`, wrapping
  `cudaMallocAsync`/`cudaFreeAsync`), the current recommended pattern
  for any allocation inside a hot loop or pipeline -- not just the
  older synchronous `cuda_malloc`/`cuda_free`. **This one pair is the
  single exception to "no compatibility layer" below**: not every
  GPU/driver supports the stream-ordered memory pool feature it needs,
  so these two functions check that specific hardware capability at
  call time (`cuda_supports_async_alloc`, also exposed directly) and
  transparently fall back to plain `cuda_malloc`/`cuda_free` when
  unsupported, rather than failing outright -- you always get a valid
  pointer, just without the pooling benefit on hardware that can't
  provide it. This is a real runtime capability check against actual
  hardware, not a version guess.
- `deserializeCudaEngine`-style plugin-factory-era API shapes,
  `cudaLaunchKernel`'s pre-templated-argument forms, and other
  historical CUDA API wrinkles are not considered at all -- this
  binds today's stable surface as-is.

**Older GPUs may or may not work, except where noted above.** Nothing
here deliberately excludes older hardware, but nothing was written to
specifically support it either -- if a function in this package needs
a driver/hardware feature your GPU or CUDA installation predates, it
will fail at the call site with whatever error the CUDA Runtime itself
returns (check `cuda_error_string`), not a friendly "unsupported"
message from this package. There is no general compatibility layer
and none is planned -- `cuda_malloc_async`/`cuda_free_async`'s
automatic fallback (above) is a narrow, deliberate exception for one
specific, easily-detectable hardware capability, not a precedent for
handling every function this way.

## Hardware verification status — read this first

**This package was written from CUDA's documented, stable Runtime API
contract and has NOT been run on real NVIDIA hardware.** The
development environment it was built in has no NVIDIA GPU and no CUDA
Toolkit installed. What *has* been verified directly, without
guessing:

- Every `extern "C" fn` declaration in `src/lib.vani` type-checks
  cleanly (`vanic check`).
- `vanic build`/`vanic run --backend=c` generates C that references
  every shim symbol by the exact correct name -- confirmed by linking
  without `--link-with` and seeing `undefined reference to
  'cuda_malloc'` etc. for every single binding, not a codegen error.
- `shims/vani_cuda_shim.c` reaches the system C compiler and fails
  *only* on the absent `cuda_runtime.h` header (`fatal error:
  cuda_runtime.h: No such file or directory`) when built via
  `--link-with` -- i.e. every earlier stage (vāṇी parsing, type
  checking, codegen, symbol resolution against the shim) is confirmed
  correct; only "does this actually behave the way the CUDA
  documentation says it does" remains unverified.

If you have real GPU access: please run `tests/test_bindings_typecheck.vani`
for real (see "Building and testing" below) and file an issue with
whatever you find. This is exactly the kind of package that most
benefits from a first real test run.

## Add to your project

```toml
# vani.toml
[deps]
cuda = { registry = "kosh", version = "^0.1" }
```

```sh
vanic add cuda
```

Unlike every other Kosh package, adding this one is not enough by
itself -- see "Building and testing" below. There is no pure-vāṇी
build here: this package's whole purpose is bridging to a vendor SDK
vāṇी cannot emit code for itself.

## What's included

| Category | Functions |
|---|---|
| Device management | `cuda_device_count`, `cuda_set_device`, `cuda_device_synchronize`, `cuda_get_last_error`, `cuda_error_string` |
| Memory | `cuda_malloc`, `cuda_free`, `cuda_malloc_async`, `cuda_free_async`, `cuda_supports_async_alloc`, `cuda_memset`, `cuda_memcpy_{h2d,d2h,d2d}_{i64,f32,f64}` |
| Streams | `cuda_stream_create`, `cuda_stream_destroy`, `cuda_stream_synchronize` |
| Events | `cuda_event_create`, `cuda_event_destroy`, `cuda_event_record`, `cuda_event_synchronize`, `cuda_event_elapsed_time` |
| Generic kernel launch | `cuda_launch_kernel` (wraps `cudaLaunchKernel`, not the `<<<...>>>` CUDA C++ syntax) |
| Starter kernels | `vc_launch_vector_add`, `vc_launch_saxpy`, `vc_launch_matmul_naive` (+ each kernel's `*_func_ptr` getter, for use with the generic launch path) |
| Convenience | `cuda_check` (turns any error code above into an empty string on success or a message on failure) |

Every device pointer, stream, and event crosses the vāṇी boundary as
an opaque `i64` handle -- vāṇी v1's FFI ABI carries scalars, `Str`,
and `ref`/`mut ref` across `extern "C" fn` boundaries, but not raw
pointer types, so this is the binding-layer convention, not a
limitation of what CUDA itself can do. Treat these values as opaque:
don't do arithmetic on them, just pass them back to whichever function
consumes them.

## Why the shim is plain C, not `.cu`

`shims/vani_cuda_shim.c` is deliberately written in portable ANSI C
(including `dim3` via aggregate initialization, `{x, y, z}`, not the
C++ constructor-call form) rather than as a `.cu` file. This is not a
style preference -- **vāṇी's `--link-with` mechanism only ever invokes
`$CC`/`cc` (confirmed directly against `vani-compiler`'s source), never
`nvcc`.** A `.cu` file handed to a plain C compiler would fail outright
on CUDA-specific syntax. The CUDA Runtime API's lower-level header
(`cuda_runtime_api.h`, pulled in transitively by `cuda_runtime.h`) is
fully C-callable by design -- it's what every non-C++ CUDA binding
(Python ctypes, other languages' FFI) already builds on -- so a plain-C
shim linking against `libcudart` works without needing `nvcc` at all
for this file specifically.

**The kernels (`kernels/*.cu`) are different and DO need `nvcc`** --
`__global__` kernel definitions and the `<<<...>>>` launch syntax used
in their convenience wrappers are CUDA C++ language extensions with no
plain-C equivalent. This is inherent to CUDA, not something this
package's design could avoid; see "Building and testing" below for the
two-step compile (`nvcc` for kernels, `$CC` for everything else).

## Building and testing

vāṇी's CLI doesn't know how to invoke `nvcc`, so kernels are always a
separate, explicit build step:

```sh
# 1. Compile each kernel with nvcc (needs the CUDA Toolkit; produces
#    an object file per kernel).
nvcc -c kernels/vector_add.cu   -o vector_add.o
nvcc -c kernels/saxpy.cu        -o saxpy.o
nvcc -c kernels/matmul_naive.cu -o matmul_naive.o

# 2. Build your vāṇī program, linking the plain-C shim (compiled by
#    vāṇī's own $CC via --link-with) AND the pre-compiled kernel
#    objects AND the CUDA runtime library, together.
vanic build your_program.vani \
  --backend=c \
  --link-with shims/vani_cuda_shim.c \
  --link-with vector_add.o \
  --link-with saxpy.o \
  --link-with matmul_naive.o \
  -lcudart \
  -o your_program
```

If your CUDA Toolkit isn't installed to a path your system's `cc`
already searches by default (common with the NVIDIA-official installer,
which typically lands in `/usr/local/cuda-<version>/`), set two
standard environment variables before the build -- vāṇी's CLI has no
`-I`/`-L` flags of its own, but `cc`/`gcc`/`clang` all honor these:

```sh
export CPATH=/usr/local/cuda/include
export LIBRARY_PATH=/usr/local/cuda/lib64
```

Type-check the bindings alone, without any of the above (no GPU or
toolkit needed for this step):

```sh
vanic check tests/test_bindings_typecheck.vani
```

## Building the args array for `cuda_launch_kernel`

`cudaLaunchKernel`'s `args` parameter is a `void**` -- an array of
pointers, one per kernel parameter, each pointing at that parameter's
*value* (not the value itself). This is inherently a C-side concern:
build it in your kernel's own C/CUDA wrapper (exactly the pattern
`kernels/*.cu`'s `vc_launch_*` convenience functions already
demonstrate, hiding the args array entirely) rather than trying to
assemble a `void**` from vāṇī source, which has no way to take the
address of a local binding in the first place. **This is why every
starter kernel ships its own convenience wrapper** -- reach for
`cuda_launch_kernel` directly only when you're binding a kernel this
package doesn't already wrap, and even then, write a small C helper
alongside it that builds the args array, following `kernels/*.cu`'s
pattern, rather than attempting it from vāṇī.

## Scope

Inference/training kernels, cuDNN, cuBLAS, and Thrust are all out of
scope for this package -- it binds the CUDA *Runtime* API only (memory,
streams, events, generic launch) plus three starter kernels proving the
whole pipeline works end to end. Bring your own kernels for anything
beyond vector-add/SAXPY/naive-matmul; this package's job is getting
your data and your kernel onto the device and back, not providing a
kernel library.

See [`docs/missing_features.md`](https://github.com/enthusiasticgeek/vani-compiler/blob/main/docs/missing_features.md)'s
"GPU / hardware-accelerated math" entry for why vāṇी itself can never
emit GPU device code directly (no PTX/SPIR-V backend exists or is
planned) -- this package's entire reason to exist is bridging to code
that vāṇī can't generate on its own.

## Related packages

[`vani-rocm`](https://github.com/enthusiasticgeek/vani-rocm) (planned)
mirrors this package's binding pattern for AMD GPUs via HIP, which is
deliberately near-identical to the CUDA Runtime API.
[`vani-tensorrt`](https://github.com/enthusiasticgeek/vani-tensorrt)
(planned) covers inference via TensorRT, a separate, C++-object-shaped
API needing its own hand-written shim design, not a reuse of this
package's binding style.

## License

MIT
