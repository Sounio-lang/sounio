# kir 0-draft oracles

| File | Role |
|---|---|
| `rmsnorm_target_r3.s` | Independent twin of the lowering: the gfx1201 program written by hand from the PTX `cuda_rmsnorm` before `kir0_gfx1201.sio` existed (r1: NaN canonicalisation; r2: the `requires dim < 0x40000000` exit; r3: workgroup id in ttmp9). |
| `rmsnorm_target_r3.words` | Its words as assembled by llvm-mc (LLVM 19.1.7 and 20.1.2 agree). `scripts/ci/kir0_gfx1201_gate.sh` holds the Sounio lowering + encoder to them. |
| `rmsnorm_cases.cpp` | Test-case generator and CPU reference (C++23, x86 FTZ\|DAZ) of the kir semantics of `rmsnorm.kir`, written from `self-hosted/gpu/kir/SPEC.md`. |
| `kfd_rmsnorm.cpp` | Runs the lowered words on a gfx1201 GPU through `/dev/kfd` alone (KFD layer of `../gfx1201/kfd_dispatch.cpp`), two passes per case, untouched elements reported as `U`. |
| `ptx_rmsnorm_dump.sio` | Prints, from Madaros-compiled Sounio, the CUDA runner PTX module the LLM runtime loads (sm_75 and sm_89, driver 12.0). |
| `receipts/2026-12-03-cuda-34083-34084.md` | Receipt of the NVIDIA runs: tested commit, full hashes, counters, component verdicts, normalised vs raw identity. |
| `cuda_rmsnorm_runner.cpp` | Runs that module's production `cuda_rmsnorm` over the same cases (libcuda by dlopen, two sentinel passes). Cases that violate the kir `requires` are not launched (the PTX kernel does not check them); written NaNs are canonicalised on the host and counted. |

`scripts/silicon/kir0_rmsnorm_gfx1201.sh <commit>` checks P0 on the login host and writes a
self-contained Slurm job (payload embedded, radeon gres, no `srun --overlap`) whose
prediction is in its header.

`scripts/silicon/kir0_rmsnorm_cuda.sh <commit> <sm> <gres>` writes the NVIDIA counterpart
(sm 75 = Quadro RTX 8000, sm 89 = L4). Both jobs exit 1 unless the dispatcher succeeds and
the output equals the reference.
