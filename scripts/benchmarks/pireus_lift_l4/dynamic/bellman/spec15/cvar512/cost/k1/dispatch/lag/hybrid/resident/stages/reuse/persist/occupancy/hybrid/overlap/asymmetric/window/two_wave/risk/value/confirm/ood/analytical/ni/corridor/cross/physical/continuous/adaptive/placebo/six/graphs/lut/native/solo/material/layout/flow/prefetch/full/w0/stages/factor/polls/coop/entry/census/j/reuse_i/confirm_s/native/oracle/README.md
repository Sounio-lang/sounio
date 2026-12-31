# Frozen GP2 seed replay and CPU oracle

This path reconstructs the five confirm_s panels on Linux LP64. Madaros
compiles all simulation, prediction, validation and lane routing. The
shell handles splitting files on record boundaries, launching workers,
concatenating their output in order and checking digests.

Use absolute paths. Set `here` to the parent native directory, `bin`
to a new empty directory and `panels` to the archived confirm_s receipt
containing 0 through 4. The original material directory `frozen` must
contain expected, policy and schedule.txt matching inputs.sha. The
seed manifests select the previously accepted cases. This is replay
of that selection, without rerunning the original candidate search.

```bash
(cd "$bin" && bash "$here/oracle/build.sh" x86_64)
(cd "$run" && bash "$bin/prepare.sh" "$frozen" "$panels")
(cd "$run/0" && bash "$bin/run.sh" "$bin")
```

For AArch64, replace the build command with
`(cd "$bin" && MADAROS_BIN="$arm/madaros" bash "$here/oracle/build.sh" aarch64)`
using the compiler rebuilt by ../build_arm.sh. Execute the generated
programs on the target. Prepare uses SLURM_CPUS_PER_TASK workers, default
one. Schedule preparation on CPU before reserving a GPU. Keep binaries
outside the panel directories. Each map needs about 2.9 GB plus 120 MB
for the bank. Allow twice that space for verification.

For a GPU run, use a fresh run directory with the cubins, confirm.sha and
the matching Sounio mirror named confirm from the parent instructions.
Run prepare.sh there and then execute the following from that directory.

```bash
sha256sum inputs expected policy schedule.txt confirm >frozen.sha
GP2_ORACLE_DIR="$bin" bash "$here/job.sh"
```

The GPU input stream remains size, groups, bank, ids, cohort. Failure of
any pinned hash aborts the run. Omitting GP2_ORACLE_DIR selects the legacy
procedure with its original frozen.sha, oracle and prebuilt panels.
Existing off-line PTX and cubin preparation is unchanged.

## Independent checks

With archived inputs and fresh files available, run
`bash "$here/oracle/smoke.sh" "$bin" "$frozen" "$data/0"` for prefix
and rejection tests. To check the full CPU oracle, replace run.sh with
`bash "$bin/verify.sh" "$bin" "$frozen/oracle"` inside each prepared
panel. The optional second pass requires the frozen x86-64 or AArch64
C++ executable. It builds an independent output directory and compares
the log, bank, groups and every packed lane ID with cmp.

* control.sio consumes only the seed at the start of each 320-byte score
  row. generate.sio takes panel,seed records. stimulus.sio recreates 288
  windows and packs 250 observations. Both streams are hash checked.
* common.sio implements the integer predictor and state transitions.
  bank.sio evaluates Guard, H16K1 and the control H16K8 check. Expected
  scores are checked after prediction. Rollback checks all 17 state
  words, the tail loss and the trace except the speculative sample.
* maps.sio reproduces the MT19937 shuffle, sequence pools, density and
  grouping schedule, four warp probes and route selection. The policy
  parser is specialized to the frozen dyadic grid.

## Package without the legacy oracle

To reproduce the E2E run, stage in a fresh directory. Use the matching
architecture for preparation and replay. The prepared inputs and numbered
directories can move between CPU and GPU nodes. Relative links created
by prepare.sh are recreated by job.sh. Keep the same confirm binary
and cubins as the corresponding frozen native run.

```bash
mkdir -p bin scripts/native
cp "$bin"/{bank,maps,run.sh,inputs.sha} bin/
cp "$here/job.sh" scripts/
cp "$here/oracle/e2e.sh" scripts/native/
grep -v '  oracle$' "$prior/frozen.sha" >frozen.sha
cp "$prior/confirm.sha" .
sha256sum bin/* scripts/job.sh scripts/native/e2e.sh >runtime.sha
bash scripts/native/e2e.sh >progress 2>errors
bash "$here/oracle/collect.sh" "$panels" "$device" "$out"
```

Here prior is the device-specific native receipt, device is NVIDIA L4
or NVIDIA GB10 and out is a separate output directory. The GB10 uses
the arm64/sounio prior. The collector runs offline. cpu_seconds includes
bank and lane generation with hash checks. host_seconds spans the input
pipe and full mirror program including initialization, verification and
all crossover slots. Neither is the per-decision throughput estimator.
