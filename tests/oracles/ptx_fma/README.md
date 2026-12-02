# PTX fma witness (NVIDIA twin of the gfx1201 witness)

| Role | Artifact |
|---|---|
| PTX emitter (Sounio, compiled by Madaros) | `ptx_fma_witness.sio` (`ftz` or `ieee`) |
| Reference PTX (hand-written spec) | `witness_ftz.ptx`, `witness_ieee.ptx` |
| Dispatcher (C++23, CUDA driver via dlopen; no toolkit) | `cuda_dispatch.cpp` |
| Comparator of two GPU result files | `cross_compare.cpp` |
| Script | `scripts/silicon/ptx_fma_witness.sh` |

The vectors are those of `tests/oracles/binary32_det/x86_ftz_daz_vectors.cpp`;
add/sub/mul run through the fma kernel by the same exact identities as
`tests/oracles/gfx1201/kfd_dispatch.cpp`, so a row of one vendor's file is
comparable bit for bit with the same row of the other's.

Result (2026-12-02, 106,992 rows, seed 20261202): Quadro RTX 8000 (sm_75) and
RTX A5000 (sm_86) byte-identical; `fma.rn.f32` = x86 IEEE = AMD R9700 no-flush,
and `fma.rn.ftz.f32` = x86 FTZ|DAZ = AMD R9700 flush, on every non-NaN row, with
no NaN-class difference. `det-binary32-check after` on the FTZ output: 0
mismatches. NVIDIA returns 0x7FFFFFFF for every NaN; the R9700 propagates
payloads, so bit identity holds only after the f32@Det contract's NaN
canonicalization.
