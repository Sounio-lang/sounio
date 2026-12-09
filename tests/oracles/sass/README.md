# SASS encoder oracle (sm_75, sm_89, sm_90a) — first subset

Gate: `scripts/ci/sass_encoder_gate.sh` (Native Linux Regressions). The Sounio encoder
`self-hosted/gpu/sass_encode.sio` (compiled by Madaros) and the C++23 twin `encode_twin.cpp`
must both print `expected_words.txt` for `corpus.tsv` and refuse every line of `negative.tsv`.

| File | Role |
|---|---|
| `corpus.tsv` | 270 instructions, 29 forms across sm_75, sm_89 and sm_90a; legacy generated rows use `measure gen` |
| `expected_words.txt` | the words; accepted only after the nvdisasm round trip below |
| `nvdisasm_sm75.txt`, `nvdisasm_sm89.txt` | what NVIDIA nvdisasm 13.2.86 printed for those words, `-b SM75` / `-b SM89`, address and trailing `;` stripped |
| `nvdisasm_sm90a.txt` | nvdisasm 13.1.80 decoding of the eight HGMMA words from the Triton issue reproducer as `SM90a` |
| `negative.tsv` | 33 lines both encoders must refuse (arch-only forms, out-of-range fields, unknown form or arch, field count, malformed token, and 12 for the shared grammar: exact TAB columns, single-SPACE values, lowercase `0x` hex, no `+`, at most 15 digits) |
| `grammar_equiv.tsv` | Lines that spell one value differently and must encode alike in both encoders (010 == 10 and 09 == 9: decimal, never octal; 0x10 == 16; arch 089 == 0x59) |
| `encode_twin.cpp` | independent C++23 encoder |
| `samples.txt`, `derive.cpp`, `fields.hpp` | measurement: the template of each form = ptxas 12.9 words with the fields cleared |
| `measure.cpp`, `tobin.cpp` | measurement: corpus generator, renderer of the intended assembly, raw-stream writer |

## How the table was derived (measurement only; nvdisasm and ptxas never enter a build)

1. `ptxas 12.9.86 -arch=sm_75|sm_89 -O3 tests/oracles/kir0/rmsnorm_kir0.ptx`, disassembled with
   `nvdisasm -hex`: 312 instructions per arch, words beside the text.
2. `samples.txt` lists, per form and arch, observed words with the field values read off the
   assembly. `derive < samples.txt` clears the fields at the positions in `fields.hpp`; it fails if
   any field value in the words differs from the assembly, or if two samples of a form give
   different templates. Result: every sample consistent; the shared forms have the same template on
   sm_75 and sm_89; the memory forms differ (sm_89 `LDG.E`/`STG.E` through the descriptor in UR4,
   sm_75 `LDG.E.SYS`/`STG.E.SYS`).
3. `measure gen > corpus.tsv`; `encode_twin corpus.tsv` → words; `tobin` → raw stream;
   `nvdisasm -b SM75|SM89`; `measure render <arch>` prints the instruction each line's fields are
   meant to denote. Both arches: 126 of 126 lines identical (2026-12-04). The first run differed
   only in the renderer's spelling (MOV/SEL immediates printed unsigned; uniform-datapath guards
   are `UP`, not `P`), fixed in `measure.cpp`, not in the encoder; a first corpus with stall 0 on
   S2R/SHFL was rejected by nvdisasm (`undefined value 0x10 for table 'TABLES_opex_0'`), so the
   control field is not free: the corpus uses control values observed in ptxas output.

## What this does not establish

- That the silicon executes these words as nvdisasm prints them (no launch yet: that needs the
  ioctl runtime of the same milestone).
- Anything about forms outside the 23 listed, or about the control field beyond the values used.

## rmsnorm program (third kir0 backend, `self-hosted/gpu/kir/kir0_sass.sio`)

Gate: `scripts/ci/kir0_sass_gate.sh`.

| File | Role |
|---|---|
| `rmsnorm_sm75.tsv`, `rmsnorm_sm89.tsv` | the program `kir0_sass.sio` prints for `rmsnorm.kir` (732 instructions each), encoder input |
| `rmsnorm_sm75.words`, `rmsnorm_sm89.words` | its instruction words (Sounio encoder == C++23 encoder twin) |
| `rmsnorm_nvdisasm_sm75.txt`, `rmsnorm_nvdisasm_sm89.txt` | nvdisasm 13.2.86 `-b SM75/SM89` on those words; equal, line for line, to `measure render` of the program, except that nvdisasm spells one `IMAD.SHL.U32 R37, R37, 0x10000, RZ` as `IMAD.U32` (same opcode, display alias) |
| `rmsnorm_sass_twin.cpp` | independent C++23 program (hand-written, not a kir reader) and an interpreter of the div/sqrt routines |
| `ctrl_allowlist.txt` | the five control words a program may carry, each with the ptxas line where it was observed |

Measured 2026-12-04 (workspace): the twin's interpreter running the emitted div and sqrt
routines equals a transliteration of `Det/Binary32DivSqrt.lean` (`div`, `sqrt`, afterRounding)
on 3,000,000 pseudo-random and edge inputs each; that transliteration equals x86 `divss` on the
same 3,000,000 pairs and `sqrtss` on all 2^32 inputs, FTZ|DAZ, NaN compared after
canonicalisation (`rmsnorm_sass_twin check-full 3000000`). Not established: execution on the
silicon (no launch yet).

## Silicon before the runtime (measurement path)

`scripts/silicon/kir0_rmsnorm_sass.sh` writes the Slurm job. Until the Sounio ioctl runtime
exists, the words are loaded by libcuda from a carrier cubin: ptxas 12.9.86 of
`carrier_rmsnorm.ptx` (same entry and parameters, 80-89 registers, long `.text`, no attribute
naming instruction offsets other than EXIT), whose whole `.text` `cubin_splice.cpp` replaces
with our words and NOPs. Carrier sha256s: `carrier.sha256` (ptxas output is deterministic:
two runs, identical bytes). This isolates encoder/lowering defects from runtime defects; it is
not the no-libcuda claim.

## The ioctl runtime (no NVIDIA userspace)

`nv_ioctl_rmsnorm.cpp` (C++23) launches the words with no libcuda, no ptxas and no CUDA toolkit:
RM objects by ioctl on `/dev/nvidiactl` (root client, device, subdevice, VA space, channel group,
context share, GPFIFO channel, compute object), GPU mappings through `/dev/nvidia-uvm`, its own QMD
(V03_00 on sm_89, V02_03 on sm_75), push buffer, GPFIFO entry, USERD GPPut and usermode doorbell,
and a WFI semaphore release per launch. Case loop, sentinels, output and counters are those of
`tests/oracles/kir0/cuda_rmsnorm_runner.cpp`. `nv_rm_abi.hpp` is the hand-transcribed slice of the
driver ABI (open-gpu-kernel-modules 595.71.05, open-gpu-doc class headers), size-checked by
`static_assert`; `nv_rm_abi_check.cpp` (measurement only) compares every field offset with the NVIDIA
declarations. `scripts/ci/kir0_sass_gate.sh` builds the runtime, refuses an NVIDIA header include or a
CUDA dlopen in it, and checks that it refuses an unsupported arch. `scripts/silicon/kir0_rmsnorm_ioctl.sh`
writes the Slurm job; receipt `receipts/2026-12-04-kir0-ioctl-34144-34145.md` (gpu sha256 == reference
on the RTX 8000 and the L4, libcuda never mapped).

Constant bank 0 was measured first with `cbank_dump.cpp` (`cbank_dump_sm{75,89}.tsv`,
`scripts/silicon/cbank_dump.sh`, jobs 34139/34140): the descriptor at 0x118 that `ULDC.64 UR4` reads
on sm_89 is 0 as the CUDA driver writes it.

## div / sqrt sweep (measurement kernel)

| File | What |
|---|---|
| `divsqrt_sm75.tsv`, `divsqrt_sm89.tsv` | `kir0_sass --divsqrt <arch>`: one element per thread, `out_div[i] = div(a[i], b[i])`, `out_sqrt[i] = sqrt(a[i])` by the same `emit_div` / `emit_sqrt` sequences as the rmsnorm program (478 / 479 instructions) |
| `divsqrt_sm75.words`, `divsqrt_sm89.words` | its instruction words (Sounio encoder == C++23 encoder twin); `kir0_sass_gate.sh` holds program and words to these goldens and the control words to the allowlist |
| `divsqrt_nvdisasm_sm75.txt`, `divsqrt_nvdisasm_sm89.txt` | NVIDIA nvdisasm 13.5.37 (`-b SM75` / `-b SM89`, measurement only) on those words: every line equals what `measure render` says the fields denote; no MUFU, FCHK or CALL |
| `nv_ioctl_divsqrt.cpp` | the sweep runner: the RM / UVM / GPFIFO / QMD code of `nv_ioctl_rmsnorm.cpp` unchanged, 832 chunks of 2^24 elements (sqrt exhaustive, reciprocal exhaustive, random pairs, FTZ/overflow edges), each compared with x86 `divss` / `sqrtss` under FTZ\|DAZ, NaN canonicalised |

The kernel is not a kir program: its ABI is fixed (`a`, `b`, `out_div`, `out_sqrt`, `n` in slots 0..4)
and it exists only so the integer-recurrence routines can be measured element by element on silicon.
No C++23 twin of the sweep program: the independent check of what it computes is the x86 reference.
Job generator: `scripts/silicon/kir0_divsqrt_ioctl.sh`.

### SM90a scheduling forms

The literal architecture token `90a` selects two unpredicated forms.
`WARPGROUP_ARRIVE` and `WARPGROUP_DEPBAR_LE_GSB0_0` take one control word.
The two Hopper wait-form rows come from a Triton 3.9.0 PTXAS 12.9.86 compile
of m64n8k16 BF16 WGMMA with wait_group 0. Only the control values 2033 and
2034 respectively have been checked in that instruction stream.

The Hopper corpus also includes eight register-A HGMMA instructions from a Gluon PV loop. The form fixes accumulator/destination R24, transposed B and gsb0. Operands are A register base divided by four, descriptor UR base divided by four, and the instruction control field.

The two-tile loop in the Triton #13133 reproducer supplies eight additional
HGMMA.64x16x16.F32.BF16 words (PTXAS 13.3.73, Triton 3.9.0, target sm_90a).
The first instruction uses RZ and !UPT, six accumulate into R24, and the last
uses gsb0. The register-A and descriptor bases are encoded in groups of four.
The expected 128-bit words were read from the cubin's .text.kernel at the
nvdisasm instruction offsets. nvdisasm printed the corresponding HGMMA mnemonics
and operands from that same cubin. Repacking the Sounio-encoded words into a raw
instruction stream and decoding it with nvdisasm 13.1.80 `-b SM90a` produced
the same mnemonics and operands, recorded in `nvdisasm_sm90a.txt`. This
validates offline encoding and disassembly, not execution on Hopper silicon.
