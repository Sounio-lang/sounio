First silicon run of the `Det.Gfx1201` witness kernel on an AMD RDNA4 (gfx1201)
GPU, dispatched through `/dev/kfd` and the DRM render node only
(`tests/oracles/gfx1201/kfd_dispatch.cpp`: no HIP, ROCr, libhsakmt, comgr or
LLVM, and no ELF). The kernel words are the Madaros-compiled emitter's output.
On 106,992 adversarial rows the no-flush mode equals x86 IEEE, and the flush
mode equals x86 FTZ|DAZ and `Det.Binary32` with `Tininess.afterRounding`
(beforeRounding fails on 904 boundary rows): RDNA4's FP32 flush detects
tininess after rounding. The GLOBAL OP field at [21:14] is confirmed on silicon.
`scripts/silicon/gfx1201_kfd_witness.sh` reruns it (needs the GPU; not in CI).
