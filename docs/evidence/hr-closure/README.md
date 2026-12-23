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
