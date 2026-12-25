<!-- docs:meta
topic_id: repo.docs.evidence.hr-c2.readme
authority: repo_only
audience: users
last_validated: unvalidated
validated_by: none
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.evidence.hr-c2.readme
-->

# HR-C.2 · Isolated integration trial

2026-12-21. The local branch `codex/hr-c2` holds the full combination for
comparison with future extraction. No upstream change, CI exemption,
hardware run or new gen2 receipt is part of this trial.

## Revisions

* [Freeze](../hr-c0/README.md) and [audit](../hr-c1/README.md) remain pinned.
  The observed origin/main was `ace9aa3014`. The unmodified HR12 tip was
  `932d54eded`. The full lane includes 43 inherited commits outside
  recovery. This trial retains them.
* `ba40e35253` is the exact two-parent merge. [Tree audit](tree.py)
  checks all Git paths including modes against the base and both sides.
  It recomputes the three shared files with git merge-file and compares
  their bytes. The result matches the simulated tree. The 435 paths
  changed from main include 432 unique to the lane and three shared.
* `8cc2dcd5c0` brings the existing C.0 and C.1 evidence alongside that
  reference. `e8a7bda185` is the separate compiler correction.
  The original merge reports E010 for two three-argument functions,
  the local swap in slice_fat_pointers and the imported quantum swap
  in test_linear. Their sources are unchanged. Both checker routes and
  the reversible write analysis now consult function signatures before
  selecting the ADR-037 intrinsic. IR lowering restricts the fallback
  to an unbound bare call. An additional test declares a two-argument
  swap with a deliberately different body. This last case also passed
  on the original merge and guards against a future lowering change.
* Input keys for the merge and correction are respectively
  `f6e096f901291936fdcf2dc32c83dac0d4bb2a11ea57ce27ab706d3a93a85c19`
  and `8327ef84506046135b796a189de1480169901c6372851db4d9c5c2ba73e7aa0b`.
  Both were pending under gen2_receipt_gate.sh --pending-ok. HR-C.3
  needs fresh bootstrap evidence for the selected sources.

## Reproduction

Use a separate clean detached worktree for each source revision. For
the commands below set D to the absolute location of this evidence
directory, LAB to the HR-C.0 lab root and OUT to an empty external
directory. Run from the detached source root. The Forge Linux account
was sounio (UID and GID 1000). The first submission failed to resolve
the workstation username. The integration job reused that snapshot.
The corrected source needed a longer snapshot timeout.

```sh
SOUNIO_FOUNDRY_SNAPSHOT_TIMEOUT=1800 sounio-forge submit full-compiler \
  --source wip --source-path "$PWD" --gpu off --cpu-cpus 4 \
  --cpu-memory-mib 57344 --cpu-time 02:00:00 --submit-user sounio \
  --expected-job-uid 1000 --expected-job-gid 1000
sounio-forge summarize "$RUN_ID"
export MADAROS_RAW_BIN="$RUN/madaros-rebuild/madaros" XRT_INCLUDE="$LAB/hr10.7/include"
bash "$D/archive.sh" "$LAB"
LOGS="$OUT/gates" bash "$D/replay.sh" > "$OUT/gates.txt"
cmp "$OUT/gates.txt" "$D/gates.txt"
LOGS="$OUT/arrays" bash "$D/fixtures.sh"
python3 -B "$D/../hr-c0/verify.py" --lab "$LAB"
```

The archive wrapper adapts only the checkout guard in temporary copies
of C.1. It compares the 182 Lean declarations, replays stored streams
and hardware reports, runs the frame mutation check and reproduces
E-SRB-000 on edge_capacity. Strict science-boundary still refuses
HR12. The C++ SHA-256 values for the persistent and HR12 outputs are
`e273ef224b32438c26d381c68130b434a19f0bff88121f53d4ef726beb187378` and
`b8b11ed55f9a0e42fcef1a35bed5fb143754e90ae80314ddee7c45d21287be76`.
Their matches establish emission parity with the archive. All PTX
and device-related checks here use local or archived evidence.

## Supplemental inputs

Forge excludes */data. In the audited source set this removed 89
stdlib/data files per snapshot. Test discovery also lost 86 cases.
The supplemental jobs restored both directories, identical across
all three revisions. They set SOUNIO_MADAROS_AVAILABLE=1 explicitly.
The default wrapper stack is 524288 KiB. The original merge ELF
returned 139 at this limit on adr037_r3_sol_forensic_dual_ptx. The
wrapper converted missing output to a generic typecheck failure.
The same raw command succeeded at 1048576 KiB. The high profile
uses 4194304 KiB as in the dedicated ADR-037 R3 gate.

```sh
mkdir "$OUT/extra"
git archive ba40e35253 tests/stdlib/data stdlib/data > "$OUT/extra/data.tar"
git ls-files 'tests/stdlib/data/test_*.sio' > "$OUT/extra/data.list"
git diff --name-only ace9aa3014 ba40e35253 -- tests |
  grep -E '^tests/(run-pass|compile-fail|ui/[^/]+|stdlib/[^/]+|gpu|self-hosted)/[^/]+[.]sio$' > "$OUT/extra/lane.list"
cp "$D/variants" "$D/inputs.sha256" "$OUT/extra/"
(cd "$OUT/extra" && sha256sum -c inputs.sha256)
```

Use a shared job-visible path for the inputs. Run extra.sbatch with
that path as the first argument and default or high as the second.
Check the suite totals inside the logs. The batch script collects
evidence even when an individual suite exits nonzero. The suite
exports individual JSON only for cases reaching its final write.
The comparison reconciles these with totals and skip counts in
the logs. It compares statuses by relative path, independent of
execution order, elapsed time and temporary filenames.

For the corrected run append tests/run-pass/adr037_declared_swap.sio,
tests/run-pass/slice_fat_pointers.sio and tests/stdlib/quantum/test_linear.sio
to lane.list and sort in the C locale. Use corrected.variants and
corrected.sha256 as variants and inputs.sha256. Only the corrected
variant runs in this second directory. The inputs bind the lab-specific
paths. New run IDs require adjusting the paths and regenerating the
input hashes. Keep the historical hashes separate.

## Observations

[Snapshot identities](trees.json) and [status comparison](comparison.json)
use the following CPU runs. The pass column follows the harness including
21 vxpas cases per run. Other comprises 9 known failures, 9 tolerated
vacuous annotations and one unexpected pass in lean_single_large_stack_frame_2820.
The unexpected pass flags a stale expectation.

| Source | Job | Total | Pass | Fail | Other | Skip |
|---|---:|---:|---:|---:|---:|---:|
| Frozen main | 47369 | 4808 | 2407 | 36 | 19 | 2346 |
| Full merge | 47361 | 4906 | 2406 | 38 | 19 | 2443 |
| Corrected | 47498 | 4907 | 2408 | 36 | 19 | 2444 |

All 2462 individually exported main statuses match the correction.
The only additional executed case in the standard profile is
hr104_session.sio. The dedicated profile exercises the new swap test.
The comparison makes no assertion about equality of failure messages
or skipped cases. The shared 36 failures remain open.

| Supplemental run | Job | Pass | Fail | Skip |
|---|---:|---:|---:|---:|
| Main data | 47371 | 18 | 0 | 68 |
| Merge data | 47371 | 18 | 0 | 68 |
| Corrected data | 47540 | 18 | 0 | 68 |
| Merge lane default | 47371 | 74 | 1 | 23 |
| Merge lane high | 47375 | 75 | 0 | 23 |
| Corrected lane + 3 default | 47540 | 77 | 1 | 23 |
| Corrected lane + 3 high | 47541 | 78 | 0 | 23 |

The only stack-sensitive status change in each pair was the R3 test.
The default-stack crash is open. The supplemental job collector returns
success after preserving results even on a failed test. Read the
individual counts. These tests overlap with the Forge corpus.

The [CI reference ratchet](ratchet.txt) passes on frozen main at 456
and refuses the merge at 481. All 517 forward script references resolve.
The 25 newly unnamed scripts include lab-only workflows. HR-C.4 needs
explicit CI coverage and an accounting of those lab-only paths.
No threshold was raised. The combined branch is not ready for upstream.

For historical verification set R, B and F to the merge, control and
corrected run directories in the Foundry runs root, and EXTRA to the
training directory hr-c2-20261221. The comparison reads the original
job subdirectories, with 47540 and 47541 under fixed/.

```sh
set -eo pipefail
python3 "$D/tree.py" "$R" "$B" "$F" | cmp - "$D/trees.json"
python3 "$D/compare.py" "$R" "$B" "$EXTRA" "$F" | cmp - "$D/comparison.json"
python3 "$D/phases.py" "$R" "$B" "$F" | cmp - "$D/phases.json"
```

The [34 focused checks](gates.txt) passed on both the merge and the
corrected gen1 using [replay.sh](replay.sh). The canonical resolver
and native wrapper were supplied each rebuilt ELF. This includes
the global-store barrier, ADR gates, FPGA target smoke tests, IR and
recovery gates, Lean, factor reference and forward workflow checks.
[Fixtures](fixtures.sh) additionally produced PASS for array record
capture and the two expected XFAILs for aggregate copy residual and
let-field source aliasing on both builds. The corrected checkout also
reproduced the same ratchet refusal. Legacy bootstraps and previous
receipts are unchanged.

All three [Forge summaries](phases.json) failed with the same phase
statuses. Eleven phases passed, six failed and one did not run.
One failure is the corpus above. The five other phases stop on the
native driver self-compile error in find_struct_idx_name, where name_eq
is unresolved. The Slurm environment lacked cc for bootstrap_fixed_point.
This leaves the broader native checks and bootstrap unverified.
The trial supports continued isolated work on the corrected revision.
