<!-- docs:meta
topic_id: repo.docs.evidence.hr-closure.readme
authority: repo_only
audience: users
last_validated: unvalidated
validated_by: none
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.evidence.hr-closure.readme
-->

# Reconciliation of the five historical ADR-037 branches

The integration point is [#4014](https://github.com/Sounio-lang/sounio/pull/4014)
at `15e629194906dca248a25d999ab1962d7e7eaf3a`. Preserve the [five heads](heads)
and their reviews. The four feature branches overlap, so merging their old
diffs separately would reintroduce superseded checker and diagnostic work.

## Accounting

The [inventory](paths.tsv) covers all paths changed from each common
ancestor with the integration point. An identical path has the same mode
and object ID. An evolved path has a newer version at the same location.
Six rejection tests moved with E351–E355 to E355–E359. Three old receipts
remain attached to the source versions they measured. Reproduce the
inventory with a full Git history from the repository root.

```bash
a=docs/evidence/hr-closure
while read -r n sha; do
  git fetch --no-tags origin "refs/pull/$n/head"
  test "$(git rev-parse FETCH_HEAD)" = "$sha" || exit 1
done < "$a/heads"
python3 "$a/reconcile.py" | cmp - "$a/paths.tsv"
```

| PR | Disposition and evidence |
| --- | --- |
| [3937](https://github.com/Sounio-lang/sounio/pull/3937) | Core patches `5ec3680489` and `432ad77a9e` cover the two variants of place extraction and inverse synthesis. The latter restores recursive extraction, validity checks and the Boolean default. The CI step is in `0d50fc2daa`. The single-module preflight ends its session before returning. B1 and B2 are covered by the [branch controls](../hr-c8/README.md) and diagnostic migration `d455151424`. |
| [3940](https://github.com/Sounio-lang/sounio/pull/3940) | Both R5 patches compare equal under Git range-diff to `03e0364431` and `0d50fc2daa`. B1 is covered by the [statistical controls](../../../tests/run-pass/hr_c8_statistical_admission.sio). For D1 the temporal ranking measures a change in a Cantelli bound at fixed sensitivities. Clinical utility and expected value of sample information require additional models. |
| [3942](https://github.com/Sounio-lang/sounio/pull/3942) | `21296b232b` changes the same lines as `3b2ca08cbb` with different workflow context. B1–B3 are addressed by direct word comparison, separate host and RTL measurements, rounding controls and inverse-guard refusal. |
| [3943](https://github.com/Sounio-lang/sounio/pull/3943) | For B1 the alternate core and R3 patches compare equal to `5ec3680489` and `432ad77a9e`. B2–B4 are covered by the full-grid oracle, CUDA traces and second-copy fault below. |
| [3950](https://github.com/Sounio-lang/sounio/pull/3950) | Merging `a57e35deef` into the integration point leaves tree `0401c4ee60d9f12c1a692f2b9ed5c2333e6a8b7f` unchanged. B1–B3 share the covariance, selective GLS and guard controls above. B4 uses the two hardware gates below. |

## Train 11 CI and regression controls

The Box payload repair `7ea3f3b4d2` and N-26 update `afe73dd88a` are both
ancestors of the integration point. The original Train 11 receipt was
accepted. Its merge-base failure is covered by the shallow-history recovery
in `1704b62a9d`. The SCO gate reserves additional stack in `dd268ca74c`.
With the [new compiler](bootstrap.sbatch), all three boundary cases compiled
and ran with status zero, including `retained`. The six current-source f64
checks passed. These reruns establish current behavior. The historical
CI log alone does not identify the exact case that crashed.

## Device and host contracts

The [R3 gate](../../../scripts/ci/adr037_r3_dual_ptx_gate.sh) checks
1,024 independent CPU references after 4,000 steps each, before undoing
the batch. The perturbation in chain 513 is removed before inversion.
The test then compares 16,384 restored words. The six-step replay has
96 words. Localization is confined to the 24 constructed candidates.

The portable run reports CPU only. With `--require-device`, the forwarding
driver requires a successful launch, synchronization and output copy for
each of the 18 calls in order. Forcing CPU execution must fail the trace
comparison even when the numerical witness passes. The separately emitted
PTX files are static checks. The device logs identify the actual ELF
containing the launched PTX. The R5 benchmark has its own explicit driver
path and compares 24,576 output words for 4,096 synthetic records.

The [fault injection](../../../tests/gpu/adr037_copy_failure.sh) publishes
one output and fails the second. The previous Gen1 returned 0. The
corrected binary exits 74 on Linux x86-64 and under AArch64 QEMU.
The failure ends the process because CPU replay may double-apply a change.
This design makes no rollback guarantee for host memory already written.

The [HLS host gate](../../../scripts/ci/adr037_fpga_u250_reversible_hls_gate.sh)
compares 1,600,000 signed 64-bit words after 100,000 forward steps and
262,144 words at the observed and intervention checkpoints for 4,096
synthetic records. It requires both high-bit mutations in slot 11 to
differ. The older digests remain regression markers. Rounding uses
nearest-even over finite scaled values in the signed 64-bit domain.
Host tests exercise six signed ties and reject a changed rounding mode,
NaN and positive overflow. The synthesized function assumes domain-valid
inputs.

## Replay

Set `MADAROS_RAW_BIN` and `SOUNIO_MADAROS_BIN` to the verified Gen1.
The [corpus job](corpus.sbatch) uses the [HR-C.8 list](../hr-c8/focus.list)
and the updated R3 witness. The [driver job](driver.sbatch) builds the
knowledge-runtime driver and runs the threshold matrix.

```bash
export MADAROS_STACK_KB=1048576 SOUNIO_STDLIB_PATH="$PWD/stdlib"
bash scripts/ci/adr037_formal_and_twin_gate.sh
for g in adr037_reversible_calculus adr037_r5_clinical_counterfactual adr037_fpga_u250_reversible_hls adr038_selective_inference adr039_anytime_rung3_num; do
  bash "scripts/ci/${g}_gate.sh" --require-pass || exit 1
done
bash scripts/ci/adr037_r3_dual_ptx_gate.sh --require-device
```

For the cross-architecture copy fault set `ADR037_ARM_SYSROOT` to the
AArch64 Linux sysroot with its loader and libc. This also requires
Clang, LLD and qemu-aarch64. For RTL, emit both kernels into an isolated
directory with the three [Vitis files](vitis/).

```bash
./bin/souc compile examples/fpga/adr037_reversible_clinical_u250.sio -t fpga-u250 -o "$out/k16.cpp"
./bin/souc compile examples/fpga/adr037_r5_pathion32_u250.sio -t fpga-u250 -o "$out/k32.cpp"
cp docs/evidence/hr-closure/vitis/* "$out/"
(cd "$out" && bash run.sh)
```

## Measurements on the composed inputs

Slurm 51472 produced Gen1 with SHA-256
`83dd4819ad17ca7439e496a08b535ec97440594d0005c3d33aa16c1e6be6e84b`.
Slurm 51503 built the native driver from the same inputs and passed
[18 threshold controls](driver.txt). The combined Lean report covered
1,219 theorems, including 16 SCRev theorems using only the permitted
`propext` and `Quot.sound` axioms. The four C++ oracle checks passed,
including the counterexample separating the core lint from semantic
bijectivity. ADR-038 and ADR-039 compiler and twin gates passed.

| CUDA device | R3 completed calls | R3 forced CPU | R5 compared words | R5 differences |
| --- | --- | --- | --- | --- |
| NVIDIA L4 | 18 (51476) | refused | 24,576 (51497) | 0 |
| NVIDIA RTX 4000 Ada | 18 (51479) | refused | 24,576 (51496) | 0 |
| NVIDIA RTX A5000 | 18 (51483) | refused | 24,576 (51495) | 0 |
| NVIDIA GB10 (AArch64) | 18 (51484) | refused | 24,576 (51737) | 0 |

The [device receipts](gpu.json) include SHA-256 digests for binaries and
logs. The first three workers used the same x86-64 ELF. The GB10 executed
an AArch64 build from the same R3 source. The standalone
sm_89 and sm_121 audit outputs had SHA-256
`55caff80dad7c6963a023e99570ea94beb1f3e3515e1123da85f7fce7c985421`
and `2f7f8c9e5dbd34e70af3cd486e12aed25ae8f8a1736167ef37b19a4f408d2793`.
The GB10 execution evidence comes from the driver trace in job 51484.

The [Vitis 2025.1 results](rtl.json) target xcu250-figd2104-2L-e at
4 ns. Each top passed C simulation and XSIM Verilog co-simulation for
four transactions. The opposite direction in each round trip runs in
the C++ testbench. C++17 failed in the bundled standard headers, so
these runs used GNU C++14. Identical emitted files went to both runs.
The original inverse names passed synthesis but co-simulation collapsed
a double underscore during wrapper lookup. The [Tcl script](vitis/check.tcl)
aliases the inverse top at preprocessing time for both translation
units. The forward runs used the original names.

| Top | Estimated period (ns) | Synthesis interval (cycles) | RTL interval (cycles) |
| --- | ---: | ---: | ---: |
| 16D forward | 3.148 | 637–919 | 1,033 |
| 16D inverse | 3.128 | 369–507 | 612 |
| 32D forward | 3.630 | 414–1,780 | 1,897 |
| 32D inverse | 3.552 | 541–1,907 | 2,037 |

All four reports give `PipelineType=no`. The requested II=1 was missed.
The 16D forward schedule reports carried dependencies on AXI reads
and requests. The measurements end at RTL. They give no physical U250
execution or post-route timing result for these four tops.

## Regression comparison

Slurm 51490 passed all 110 focused cases, with zero skips. The full
5,003-file run returned 1. Its comparison against the same recorded
control is byte-identical to [HR-C.8](../hr-c8/comparison.json),
including 16 ordinary failures and 325 skips. Reproduce with the
export directories as arguments.

```bash
python3 docs/evidence/hr-c8/compare.py "$control" "$candidate" | cmp - docs/evidence/hr-c8/comparison.json
```

The additional runs below leave that first result intact.

* The 12 dynamic linking and platform tests passed on the same Gen1
  with the KL14b/c probes, KL14d a/b/align/dl and stdlib platform shared
  libraries built from the fixture sources and on `LD_LIBRARY_PATH`.
* Slurm 51583 ran the two slow binaries separately with a 900-second
  bound. The steady-state endpoints passed in 112 seconds and S3
  ex-Gaussian in 151 seconds, including their expected stdout markers.
* The inherited negative fixtures `ir_max_instrs_wall.sio` and
  `use_nonexistent.sio` still compiled. Neither test was weakened,
  excluded from the full run or reclassified.
