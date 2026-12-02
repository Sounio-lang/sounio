# gfx1201 encoder oracle

The gfx1201 (AMD RDNA4) encoder has three implementations and two oracles.

| Role | Artifact |
|---|---|
| Specification (Lean 4, round trip proved) | `formal/lean4/det/Det/Gfx1201.lean` |
| Production emitter (Sounio, compiled by Madaros) | `self-hosted/gpu/amdgpu_gfx1201_encode.sio` |
| Independent twin (C++23) | `encode_twin.cpp` |
| Oracle 1 (measurement only) | LLVM 20.1.2 `llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -show-encoding` |
| Oracle 2 (measurement only) | AMD machine-readable ISA, `amdgpu_isa_rdna4.xml`, sha256 `f8a290c8471e26a1071b08b61a33e4d9efa46ec6cedcdb8e5ba57d7969b60692` |

The field layout is written by hand from the AMD "RDNA4" ISA Reference Guide
(7 April 2025, PDF sha256 `96dc97df3468a4e63a13095e2540ba13aaa75cf4635a29516b59760695e25e0c`),
Chapter 15. One erratum: Table 117 places the FLAT/GLOBAL/SCRATCH `OP` field at
[20:13]; both oracles place it at [21:14], and every implementation here follows
the oracles. Silicon agrees: the witness kernel, encoded this way, ran correctly
on a gfx1201 GPU (below).

## Silicon run (`scripts/silicon/gfx1201_kfd_witness.sh`)

`kfd_dispatch.cpp` runs the witness on a gfx1201 GPU through `/dev/kfd` and the
DRM render node only (open/ioctl/mmap: no HIP, ROCr, libhsakmt, comgr or LLVM,
and no ELF: a 64-byte AMDHSA kernel descriptor with the code at +256). The
kernel words are the Madaros-compiled emitter's output for `witness.tsv`,
checked first against `witness_words.txt` (= `Det.Gfx1201.witness_words`) and
the twin. add/sub/mul go through the same fma kernel by exact identities
(`mul = fma(a,b,-0)`, `add = fma(a,1,b)`, `sub = fma(a,1,-b)`).

Two FP32 denorm modes (`COMPUTE_PGM_RSRC1.FLOAT_DENORM_MODE_32`): 0 (flush, the
f32@Det contract) and 3 (no flush). `x86_ieee_compare.cpp` scores the no-flush
run against the x86 host and the flush run against x86 FTZ|DAZ; the flush run is
also the input of `det-binary32-check` (`Det.Binary32`, afterRounding and
beforeRounding). Results (2026-12-02, 106,992 rows, seed 20261202): no-flush =
x86 IEEE on every non-NaN row; flush = x86 FTZ|DAZ on every row and = the Lean
model under `Tininess.afterRounding` (0 mismatches), while `beforeRounding`
fails on 904 boundary rows. RDNA4's FP32 flush detects tininess after rounding.
A generated NaN is `0xFFC00000`; payloads propagate (the contract canonicalizes).

Two protocol facts measured on this card (KFD ioctl 1.22, kernel 7.0): the
queue's ring must be mapped EXECUTABLE or the CP never fetches it, and
`CREATE_QUEUE` wants a 4096-byte EOP buffer (2048 is refused).

Files:

- `corpus.tsv` — 93 instructions, `asm<TAB>format<TAB>opcode<TAB>fields`: the
  witness subset plus the rmsnorm slice of the N-15 decode (SOP1, SOP2, SOPC,
  branches, VOP1, VOPC, VOP3SD, the `v_div_*`/`v_rcp`/`v_rsq`/`v_sqrt` opcodes of the
  f32 division and square root, `ds_bpermute_b32`, `global_load_u16`). Every field
  the subset admits is nonzero in at least one line. Field order follows the Lean
  constructors; the formats that may carry a 32-bit literal constant (SOP1, SOP2,
  SOPC, VOP1, VOP2, VOPC, VOP3, VOP3SD) end with a `lit` field, which is the literal
  when a source is 255 and must be 0 otherwise. VOP3 `OPSEL` and GLOBAL `SVE` are
  not admitted (they must be 0): llvm-mc for gfx1201 accepts neither `op_sel` on
  these opcodes nor `sve` on GLOBAL, so no oracle could check a nonzero value.
- `expected_llvm20.txt` — the words llvm-mc emits for the asm column (one line
  per instruction, little-endian dwords as 8 hex digits).
- `negative.tsv` — 30 lines every implementation must refuse (exit 1): out-of-range
  fields (including scalar destinations ≥ 128, DS offsets ≥ 256 and a nonzero DS `DATA1`), malformed or
  oversized field tokens, extra tokens, unknown opcodes, wrong arity, a trailing
  tab, 64-bit literals (254), a literal set without a 255 source, a literal wider
  than 32 bits, DPP markers, reserved and aperture source codes, and nonzero
  `OPSEL` / `SVE`. An unreadable input (missing path,
  directory, empty file, or regular file without read permission) is exit 2 in
  both encoders, and the positive corpus must exit 0. Native `read_file` reports
  no errors, so the emitter compares the bytes read with `file_size`.

The emitter is compiled with `souc compile … -o …` and the gate checks the log
names Madaros: the positional `souc SRC OUT` form routes to the lean_single
bootstrap engine, which is not the production compiler.

`scripts/ci/gfx1201_encoder_gate.sh` holds the Sounio emitter and the twin to
`expected_llvm20.txt` and to the refusals; `--selftest` reverts the emitter's
GLOBAL `OP` to the PDF's [20:13] and requires the gate to fail.
`Det.Gfx1201.oracle_corpus_words` holds the Lean specification to the same words.
