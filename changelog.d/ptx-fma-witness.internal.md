PTX twin of the gfx1201 fma witness (`tests/oracles/ptx_fma/`): a
Madaros-compiled emitter prints the PTX of `out = fma(a, b, c)` in FTZ and
IEEE mode, and a dlopen-only CUDA driver dispatcher runs it (no toolkit, no
nvcc). On 106,992 adversarial rows the Quadro RTX 8000 and RTX A5000 agree byte
for byte, and both equal the AMD R9700 (KFD-only) and x86 on every non-NaN row
in both modes; the FTZ output gives `Det.Binary32` afterRounding 0 mismatches.
NVIDIA's NaN results are all 0x7FFFFFFF. `scripts/silicon/ptx_fma_witness.sh`
reruns it (needs the GPUs; not in CI).
