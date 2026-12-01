gfx1201 (AMD RDNA4) instruction encoder for the ROCm leg, for the subset of the
one-kernel witness `out[i] = fma(a[i], b[i], c[i])` (SOPP, SMEM, VOP2, VOP3,
GLOBAL). `Det.Gfx1201` specifies it in Lean with the round trip
`decode (encode i ++ rest) = some (i, rest)` proved for every well-formed
instruction and the f32 opcodes tied to `Det.Binary32`. The production emitter is
Sounio (`self-hosted/gpu/amdgpu_gfx1201_encode.sio`); a C++23 twin and llvm-mc
hold it byte for byte on a 29-instruction corpus with 18 refusals
(`scripts/ci/gfx1201_encoder_gate.sh`). The AMD PDF's Table 117 places the GLOBAL
OP field at [20:13]; AMD's XML and llvm-mc place it at [21:14], which is used.
