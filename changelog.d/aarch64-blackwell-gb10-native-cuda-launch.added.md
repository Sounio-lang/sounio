Extended the `aarch64-unknown-linux-gnu` native `EM_AARCH64` ELF64 backend in
`self-hosted/native/codegen_x86_linux.sio` and `self-hosted/native/aarch64.sio`
with dynamic linking and direct CUDA Driver API GPU launch support (`libcuda.so.1`
via `/lib/ld-linux-aarch64.so.1`), enabling pure-Sounio ARM64 binaries to drive
NVIDIA Blackwell GB10 (`sm_121`) without any C or Python host wrapper:

- Added opt-in AArch64 dynamic ELF64 emission (`PT_PHDR`, `PT_INTERP`,
  `PT_DYNAMIC`, `.dynstr`, `.dynsym`, `.hash`, `.rela.dyn` with
  `R_AARCH64_GLOB_DAT`, `.got`, and section headers) while preserving the
  existing static `EM_AARCH64` ELF64 path unchanged for pure-CPU binaries.
- Lowered all six GPU Phase 3b/4 intrinsics (`__sounio_gpu_init`,
  `__sounio_gpu_alloc`, `__sounio_gpu_free`, `__sounio_gpu_htod_f64`,
  `__sounio_gpu_dtoh_f64`, `__sounio_gpu_launch_ptx_1d`) on AArch64 Linux via
  `dlopen("libcuda.so.1")` / `dlsym` (`cuInit`, `cuDeviceGet`, `cuCtxCreate_v2`,
  `cuModuleLoadData`, `cuModuleGetFunction`, `cuMemAlloc_v2`, `cuMemcpyHtoD_v2`,
  `cuMemcpyDtoH_v2`, `cuLaunchKernel`, `cuCtxSynchronize`, `cuMemFree_v2`),
  cached module/function handles, and `SOUNIO_GPU_FORCE_CPU=1` fallback via
  `getenv`.
- Added AArch64 runtime support for `arg_count`/`get_arg`, `str_concat`,
  `read_file`, separate `mmap`-backed `heap_alloc`/`heap_free`, `NC_BIG_RODATA`
  large `.rodata` backing, and `SliceView`/`Box`/stack/BSS host pointer
  resolution.
- Added `examples/aarch64_blackwell/chiral_pireus_ttt_quadarch_gb10.sio` and
  `tests/gpu/gate_aarch64_cuda_launch_codegen.sh` for quad-architecture
  bit-exact parity (`x86-64`, `ARM64 Grace CPU`, `Ada L4 sm_89`, `Blackwell GB10 sm_121`).
