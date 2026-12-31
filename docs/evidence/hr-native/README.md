<!-- docs:meta
topic_id: repo.docs.evidence.hr-native.readme
authority: repo_only
audience: users
last_validated: unvalidated
validated_by: none
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.evidence.hr-native.readme
-->

# Native U250 batch targets for reversible functions

[Acceptance plan](PLAN.md) · [Backend](../../../self-hosted/compiler/codegen/hardware/fpga_emit.sio) · [Build and test scripts](../../../scripts/ci/hr_local/)

From a clean Linux x86-64 checkout, run these commands at the repository
root. The bundled Madaros emits four complete Vitis translation units.
The source files can have any name. To test a rebuilt compiler, set
`MADAROS_RAW_BIN` to its absolute path before running the commands.

```bash
s16=examples/fpga/adr037_reversible_clinical_u250.sio
s32=examples/fpga/adr037_r5_pathion32_u250.sio
for dir in fwd inv; do
  ./bin/souc compile "$s16" -t "fpga-u250-resident-$dir" -o "hr16_$dir.cpp"
  ./bin/souc compile "$s32" -t "fpga-u250-resident-$dir" -o "hr32_$dir.cpp"
done
```

The [driver](../../../self-hosted/compiler/main.sio) runs the frontend
before dispatch. The backend takes one reversible procedure returning
void. Its first argument must be `&![i64; 16]` or `&![i64; 32]`.
The remaining arguments must be i64 values, with at most 34 total
input words per state. For example, a 16D procedure with a single
scalar has 17 input banks. The original `-t fpga-u250` continues to
select the single-state or spatial ABI. Persistent storage, mixed
spatial directives and Lean certificate emission are rejected for
the resident targets.

The selected top name is `hr16_fwd`, `hr16_inv`, `hr32_fwd` or
`hr32_inv`. Sounio emits both internal arithmetic functions, the
selected call, banked storage, issue loop, FIFO and observer. Each
translation unit is compiled independently. The backend reads no
C++ template or previous hardware receipt. Python is used for
reference vectors and audits only.

## Calling convention

All four tops take `(src, dst, rows, gap)`. Use separate buffers of
64-bit words. For a batch of N independent states of dimension D,
`src[j*N+i]` is word j of row i. The first D banks contain the
state. Parameters follow in declaration order. The inverse receives
the corresponding forward checkpoint and the same parameters.

The first D output banks use the same layout. Read `dst[D*N]` as
an unsigned word. The upper 32 bits count valid states, and the
lower 32 bits count clocks from the first valid state through the
last, inclusive. Use `gap=N` in normal operation. A smaller value
masks that index for the observer and retains the actual data.
Use an interior gap for testing. Only batches of 1 through 2048
rows are accepted. Otherwise the kernel leaves the output untouched.

The supported rate refers to independent states already loaded
into local banks. Transfer, pipeline fill and drain are separate.
A trajectory with feedback must wait for its previous result.

## Initial compiler validation

The [build receipt](compiler.json) pins the compiler at `089ee97a43`.
Job 53845 checked the tree, built Gen2 and verified IR parity on six
programs. Its two-hour allocation expired during Gen3. The first
resumption (54071) omitted the fixed-point gate's handle setting and
produced a different ELF load address. Job 54226 restored
`SOUNIO_NV2_HANDLE_LOG2=28`, compiled the same source tree using the
saved Gen2, and passed a full byte comparison of Gen2 and Gen3.
Both lowered 142 modules. Gen2 reproduced all four HLS sources,
including the inverse calls, and passed the target checks.
The canonical single-job reproduction is `fixed.sh` below. Allow
four hours for the full job on the reference CPU node.

The initial tests used a local Gen1. The [distributed compiler](#distributed-compiler)
now includes these targets. When explicitly
selecting the fixed-point Gen2 via the launcher, also set
`MADAROS_VMEM_LIMIT_KB=67108864` for that invocation. The default
32 GiB virtual address limit returned 184. A 64 GiB limit passed
all target checks and regenerated the complete input manifest.
No global launcher limit changed.

## Hardware validation on 2026-12-24

Job 53796 built the initial native emitter. The builder ran fresh
Vitis HLS synthesis on its four outputs. Job 53845 rebuilt the
compiler after adding diagnostics and deleting the external adapter.
Its four outputs, both through the launcher and the raw compiler,
matched the initial native build byte for byte. The dual ABI and the
two native vector files also matched the [input hashes](../hr-local/inputs.sha256).
The driver [checks](targets.txt) include ten refusals, a different
signature and a successful persistent compile.

The new synthesis matched the [HLS records](../hr-local/synthesis.json)
including all eight initiation intervals, pipeline depths and resource
counts. The new RTL matched 103 packaged Verilog files under the
[export comparison](../../../scripts/ci/hr_local/audit.py). The original
[XSIM traces](../hr-local/simulation.json) were checked again against
the new native vectors. The [routed image](../hr-local/route.json) and
its timing reports passed the implementation checks. We reused those
simulation and routing artifacts. The native validation did not rerun
XSIM or Vivado place and route.

[Physical job 53854](physical.json) ran on U250 `0000:d8:00.1`
with calibrated memory and DATA_CLK 150 MHz. For each CU the three
maximum batches used the first half of the input, then the second,
then the first again. All 24 accepted calls matched 694,656 signed
64-bit results plus 24 cadence words. All eight rejected calls left
the output untouched. The raw output file matched job 53691 exactly.

| CU | Issue II | Depth | Valid / cycles in each full batch | Host launch through wait in µs |
| --- | ---: | ---: | ---: | --- |
| hr16_fwd | 1 | 289 | 2048 / 2048 | 673, 667, 680 |
| hr16_inv | 1 | 147 | 2048 / 2048 | 626, 693, 628 |
| hr32_fwd | 1 | 424 | 2048 / 2048 | 1098, 1102, 1107 |
| hr32_inv | 1 | 352 | 2048 / 2048 | 1058, 1126, 1055 |

The four CUs ran separately. The masked slot produced 66 valid states
over 67 clocks on every CU. The clinical examples supply synthetic
arithmetic workloads. The advisory science-boundary parser returned
UNKNOWN on both the ordinary and resident FPGA emissions. No clinical claim follows.

Worker artifacts are under `/orangefs/training/hr-native-20261224`.
The fresh reports are in `hls.tgz`. The compiler runs are in `53845`
and `54226`. The XRT inputs, output and controller record are under
`device`. The [earlier archive](../hr-local/README.md) contains the
verified route reports and XSIM traces.

## Distributed compiler

[Slurm job 54785](../gen2-fixpoint/d08aaf0d0dc1e0b3276e5ebaaaaea206733e19e287a1eb9647e492d71480065f.md) rebuilt the distributed executable and verified the Gen2 and Gen3 fixed point.

With `SOUNIO_REQUIRE_COMMITTED_MADAROS=1`, the launcher reproduced the
[complete input manifest](../hr-local/inputs.sha256). CI checks both
directions, the original ABI, 4096 tuples per width, unsupported
signatures and synthetic trace mutations on the host.

[Slurm job 54502](physical-54502.json) exercised the same verified
image on the physical U250 using these vectors. All four kernels again
issued 2048 valid states in 2048 resident clocks in each of three full
batches. The 694,656 output words and all cadence words matched.
The raw capture matched job 53854 byte for byte. The run directory is
`/orangefs/training/hr-official-20261225/device`.

After review, the compiler learned to preserve statements on the same
line as the outer braces, ignore nested block comments and compare
output bytes on readback. [Job 54665](physical-54665.json) repeated
the physical checks with the corrected distribution. The full input
manifest and raw capture matched job 54502 byte for byte. Its run
directory is `/orangefs/training/hr-official-20261225/device-54662`.

The final distribution includes a PTX signature correction for Pireus.
[Job 54788](shipped-physical.json) replayed the four kernels from that
distribution on the U250. The input manifest and trace again matched.
The run directory is `/orangefs/training/hr-official-20261225/device-54785`.

## Reproduction and reuse

Run `bash scripts/ci/hr_local/targets.sh "$TEST"` and
`bash scripts/ci/hr_local/prepare.sh "$STAGE"` with fresh directories.
The first checks a different state name and width, diagnostic failures
and the persistent target. The second compares 4096 tuples per dimension
against the ordinary dual ABI. For self-hosting, run
`MADAROS_BIN="$GEN1" bash scripts/ci/hr_local/fixed.sh "$OUT"` in an
allocated build workspace with an existing empty output directory.

For a new implementation follow [the synthesis and link procedure](../hr-local/README.md#reproduction).
To validate an existing image, run the new stage's `synth.sh` for
all four tops on Vitis 2025.1. Place the original four XO files in
that build directory and run `python3 audit.py > fresh.json`.
The audit compares the packaged C++ and the new Verilog with each
XO, accounting for the Vitis simulation-only deadlock include.
Set RTL to the unpacked original co-simulation archive and BUILD
to the verified image and unpacked route reports. Place the rebuilt
XRT runner in a fresh RUN directory as `board`.

```bash
a=scripts/ci/hr_local
old=docs/evidence/hr-local
python3 -B "$a/reuse_controls.py" "$STAGE" "$FRESH" "$RTL" "$BUILD" "$old"
bash "$a/validate_native.sh" "$STAGE" "$FRESH" "$RTL" "$BUILD" "$old" "$RUN"
```

Any mismatch blocks reuse. The same physical job and replay commands
in the [hardware procedure](../hr-local/README.md#reproduction) apply
after staging. Skip its separate stage.sh call when using validate_native.sh.
