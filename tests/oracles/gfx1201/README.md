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
the oracles. The silicon run of the witness kernel is the final arbiter.

Files:

- `corpus.tsv` — 30 instructions (including the witness kernel-argument load `s_load_b256`), `asm<TAB>format<TAB>opcode<TAB>fields`; every
  field the subset admits is nonzero in at least one line. VOP3 `OPSEL` and
  GLOBAL `SVE` are not admitted (they must be 0): llvm-mc for gfx1201 accepts
  neither `op_sel` on these f32 opcodes nor `sve` on GLOBAL, so no oracle could
  check a nonzero value.
- `expected_llvm20.txt` — the words llvm-mc emits for the asm column (one line
  per instruction, little-endian dwords as 8 hex digits).
- `negative.tsv` — 18 lines every implementation must refuse (exit 1): out-of-range
  fields, malformed or oversized field tokens, extra tokens, unknown opcodes,
  wrong arity, a trailing tab, literal constants, DPP markers, reserved and aperture source
  codes, and nonzero `OPSEL` / `SVE`. An unreadable input (missing path,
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
