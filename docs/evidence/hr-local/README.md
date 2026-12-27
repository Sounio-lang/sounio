<!-- docs:meta
topic_id: repo.docs.evidence.hr-local.readme
authority: repo_only
audience: users
last_validated: unvalidated
validated_by: none
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.evidence.hr-local.readme
-->

# Reversible Sounio steps on the U250

[Design and acceptance criteria](PLAN.md) · [Build scripts](../../../scripts/ci/hr_local/) · [Previous single-state kernels](../hr-closure/README.md)

The four CUs share one image. Each executes a batch of independent
states and parameters loaded into local BRAM. A row occupies one slot
in the issue pipeline. The observer counts the inclusive interval
between the first and last valid packet. Each packet contains a full
state. The negative control masks row 31 of 67 while keeping its data.
Its expected count is 66 valid states over 67 clocks.

| CU | SLR and DDR index | Issue II | Issue depth | XSIM resident valid / clocks | XSIM total cycles, both calls |
| --- | ---: | ---: | ---: | ---: | ---: |
| hr16_fwd | 1 | 1 | 289 | 1024 / 1024 | 43926 |
| hr16_inv | 2 | 1 | 147 | 1024 / 1024 | 43642 |
| hr32_fwd | 0 | 1 | 424 | 1024 / 1024 | 74996 |
| hr32_inv | 3 | 1 | 352 | 1024 / 1024 | 74852 |

The [synthesis records](synthesis.json) report II 1 and depth 1 for all
four observers. In each synthesized observer the stage-zero stall
condition is constant false and the nonblocking read samples FIFO
availability. The [simulation records](simulation.json) cover 104,736
64-bit output words across the two calls per CU. The XSIM total includes
transport and pipeline fill and drain. A single trajectory with feedback
must wait for its next state. The four kernels are tested separately.

## Physical result on 2026-12-24

[Route and image](route.json) · [Slurm and XRT readbacks](physical.json)

A single hardware image, UUID `4b1f6d01-405c-9dd5-230a-767bbf6bb918`,
ran on U250 `0000:d8:00.1` in Slurm job 53691. The four CU clock pins
connect to `ss_ucs_aclk_kernel_00`, reported by XRT as DATA_CLK at
150 MHz. The separate 500 MHz clock is unused for these CU measurements.
Routed kernel setup and hold slacks were +0.115 and +0.010 ns.
Whole-design setup and hold slacks were +0.017 and +0.010 ns.

| CU | Full batches A, B, A (valid / clocks each) | Host launch through wait, µs (A, B, A) | Routed LUT / FF / BRAM / DSP |
| --- | --- | --- | --- |
| hr16_fwd | 2048 / 2048 | 706, 691, 694 | 43094 / 38388 / 153 / 223 |
| hr16_inv | 2048 / 2048 | 627, 626, 628 | 43406 / 37523 / 153 / 223 |
| hr32_fwd | 2048 / 2048 | 1124, 1094, 1058 | 222794 / 225228 / 263 / 2491 |
| hr32_inv | 2048 / 2048 | 1108, 1057, 1105 | 217216 / 225046 / 263 / 2491 |

Each CU also returned 1/1, 66/67 and 1024/1024. Both invalid sizes
(0 and 2049) preserved every output sentinel on all four CUs.
The 24 legal calls matched 694,656 64-bit words and 24 cadence words.
The inverse CU receives the native forward checkpoint. A full resident
window spans about 13.65 µs. The host column includes command overhead
and on-device memory traffic and excludes host buffer synchronization.

The Slurm accounting database was unavailable. The live controller
returned COMPLETED and exit 0:0 via `scontrol show job 53691 -o`.
The device report changed from uncalibrated before loading to calibrated
after execution. XRT listed zero DDR bytes in the platform summary even
after the run. The four bank assignments come from the linked image,
and the readbacks verify the transfers used here. No memory capacity
measurement is inferred from the platform summary.

The retained cluster directory is `/orangefs/training/hr-local-20261223`
on the worker. It includes the full xclbin, `rtl.tgz`, `route/route.tgz`,
the Slurm log and the raw `53691/board.bin` trace. SHA-256 for the RTL
archive is `22eda1fabc6488c9843703eb499360c1a6b2c3f8ea8419bf0222b5ba38d40ed1`
and for the routed reports it is
`19516a43c8db6e8524ae588a00056b4a5329e7e95406311e3317016e9b2bf676`.
Unpack the route archive alongside the bitstream to rerun the route check.

## Provenance

The input tree was `b89f29a003a49b747b2b910c059488a7b8e666df`. The
existing self-hosted Madaros Gen1 had SHA-256
`83dd4819ad17ca7439e496a08b535ec97440594d0005c3d33aa16c1e6be6e84b`.
Both raw emissions matched the [closure baseline](../hr-closure/rtl.json).
The [input manifest](inputs.sha256) pins the generated native drivers,
the two emissions, all four adapted sources, test bench and full vectors.
The historical adapter replaced interfaces and scheduling directives, retaining
Sounio's generated arithmetic and synthesized inverses. The initial experiment preserved the compiler
and its single-state ABI. The [native targets](../hr-native/README.md) now own the complete emission. Both source compilations
reported advisory E-SRB-000 with an unknown science-boundary verdict.
These synthetic vectors test numerical execution only.

The native driver produces 4,096 tuples per dimension with independent
forward checkpoints and recovered inputs. The original emitted C++
matched all tuples with floating-point contraction disabled. Vitis
2025.1 synthesized at 5 ns. The linker targeted 150 MHz at 6.666 ns.
Vivado logged `Ip 78-110 Invalid part string Project` during initialization
and continued. The routed report identifies xcu250-figd2104, speed -2L.
The VPL frequency advisory selected the requested 150 MHz over the
152.6 MHz estimate. The full hardware link took 25 h 51 min 7 s.

## Reproduction

For the current tree select a [rebuilt Madaros](../hr-native/README.md) as both `MADAROS_RAW_BIN`
and `SOUNIO_MADAROS_BIN`. The historical Gen1 predates these targets. Set `SRC` to a fresh absolute staging path.

```bash
a=scripts/ci/hr_local
bash "$a/prepare.sh" "$SRC"
python3 -B "$a/controls.py" "$SRC"
```

On the Vitis builder use the contents of the stage as the working
directory. Only the first 1,024 rows are read by the test bench.
The recorded run staged these prefixes for simulation. Keep all 4,096
rows for hardware. The following serial ordering also works without
the separate forward export copies used during the concurrent build.

```bash
tops=(hr16_fwd hr16_inv hr32_fwd hr32_inv)
bash synth.sh "${tops[@]}"
bash export.sh "${tops[@]}"
bash sim.sh "${tops[@]}"
python3 audit.py --sim > simulation.json
bash link.sh
```

For physical execution use full vectors and a host built against the
worker's XRT 2.23.0. Set `BUILD` to the link directory and `RUN` to a
fresh staging directory with both full vector files. Use matching
`simulation.json` and `inputs.sha256` from the same build. Make the
staged files visible under `SLURM_RUN` on the FPGA worker. The run
requires one Slurm U250 allocation and exclusive XRT access.

```bash
g++ -std=c++17 -O2 -I"$XRT/include" "$a/board.cpp" \
  "$XRT/lib/libxrt_coreutil.so.2" -luuid -pthread -o "$RUN/board"
bash "$a/stage.sh" "$BUILD" "$SRC/simulation.json" "$RUN" "$SRC/inputs.sha256"
job=$(sbatch --parsable --wait --output="$SLURM_RUN/u250-%j.log" \
  "$a/physical.sbatch" "$SLURM_RUN")
# Capture terminal status before the controller expires the job.
if result=$(scontrol show job "$job" -o); then
  echo "$result" > "$RUN/scontrol-$job.txt"
else
  sacct -X -j "$job" -P -o JobID,Partition,State,ExitCode,Elapsed,NodeList,AllocTRES%100 > "$RUN/slurm.psv"
fi
```

Sync the job directory and log back into `RUN` when the paths differ.
Replay the binary readbacks using `python3 -B "$a/verify.py" "$RUN" "$job"`.
To check the archived RTL independently, unpack `rtl.tgz` in `RTL`
and run `python3 -B "$a/recheck.py" "$RTL" "$RUN" docs/evidence/hr-local`.
