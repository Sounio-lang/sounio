<!-- docs:meta
topic_id: repo.docs.evidence.hr-c6.readme
authority: repo_only
audience: users
last_validated: unvalidated
validated_by: none
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.evidence.hr-c6.readme
-->

# HR-C.6 · Integration and differential validation

The [review map](review.tsv) covers the tested source at
`8dd83c049ba82e5ab65ad73443c1dba9607c3d5c` relative to
`07a9bedc4898ebb6fc426536206ba74401b98296`. Later evidence files are
outside that map. The [draft](PR.md) identifies review boundaries.

## Source and compiler identity

* The measured upstream control is `8f23004cee`, including SMDC v3.
  The first integration `4ec1ea8687` combines it with `47b9681aed`.
  [merge.py](merge.py) reconstructs both overlapping files using
  git merge-file and checks the path sets on both sides.
* Upstream advanced to `07a9bedc48` during the run. Its 197 changed
  paths are confined to documentation and SC grammar witnesses outside
  the Sio suite. Merge `2de27acbf6` carries those changes. The tested
  correction changes two paths in the harness and GPU test metadata.
  All three integrated revisions have the same compiler inputs.
* [main.sbatch](main.sbatch) rebuilt upstream gen1 byte-identically
  to the gen1 recorded by job 47966. The first shallow checkout, job
  49194, lacked that receipt's source object. Job 49198 restored the
  commit, tree metadata and input list for `5ba336909c` and passed
  receipt validation. [bootstrap.sbatch](bootstrap.sbatch) rebuilt the
  integrated compiler from the full tracked tree on Slurm.
* [cache.sh](cache.sh) compiled the imported arity fixture with both
  gen1 executables on identical source paths. In each order the second
  compiler missed all three typecheck entries and reused its own
  frontend on repetition. Its cold, cross-producer and warm ELF bytes
  matched. All six executables passed. ELF bytes differ between the
  two compiler versions. This check covers one fixture.

## Corpus results

The [comparison](comparison.json) uses the complete Git snapshots,
including stdlib/data and tests/data. Each job used the rebuilt gen1
through the explicit suite wrapper, four workers, JUnit classification
and SOUNIO_MADAROS_AVAILABLE=1. Job completion means collection
succeeded. All three full suites exited 1.

| Job | Revision | Total | Pass including vxpas | Fail | Skip | xfail + vxfail |
|---|---|---:|---:|---:|---:|---:|
| 49204 | upstream control | 4,895 | 4,525 | 16 | 325 | 29 |
| 49201 | first integration | 4,994 | 4,600 | 17 | 348 | 29 |
| 49639 | corrected | 4,994 | 4,601 | 16 | 348 | 29 |

The corrected run matches all shared path statuses and failure categories.
Among 99 additions, 76 passed and 23 were skipped. The focused run at
4 GiB included two shared swap controls, giving 78 passes and 23 skips.
The 16 shared failures include two timeouts, two unexpected compile
successes and 12 nonzero runtime exits. Both logs include a Bash warning
about an ignored null byte. The harness reports output summaries, so
equal failure categories do not establish identical causes.

### Why HR-C.2 had 36 failures

[legacy.sbatch](legacy.sbatch) exercised the [36 paths](legacy.list)
on both revisions, jobs 49683 and 49684. With an explicit Madaros ELF
and the availability flag unset, 35 failed and only heap_realloc_refusal
passed. With the committed [lean_single seed](lean-single.sha256) all
36 passed on each side. In the main comparison, 34 of these tests
declare lean_single and skip, heap_realloc_refusal passes, and
use_nonexistent fails. The old and current totals measure different
coverage. No native driver or whole Foundry green claim follows.

### One new failure isolated and corrected in the suite

The first run timed out on the ADR-037 dual PTX case. In [probe job
49637](probe.sbatch) the same test failed at 30 seconds. At 120 seconds
the compiler was observed dumping core with VmStk at 524288 KiB and the
wrapper reported failure after 95 seconds. With a 4 GiB stack it passed
in 11 seconds. [Direct controls](stack.tsv) disabled core dumps and
showed gen1 exit 139 at 512 MiB. At 1 GiB gen1 passed. Gen2 passed at
both settings. The raw gen1 limitation remains reproducible.

The new per-test .madaros-stack-kib file requests 1 GiB for that worker.
The original test, assertions, timeout and default stack remain intact.
[Controls](stack-control.sh) exercise isolation, caller overrides,
malformed limits and a hard OS cap. The corrected case passed in 11
seconds in the full run. It is the only changed test status between
the integrated runs.

## Recheck

Use a checkout with both parent histories. The lab root is
`/var/lib/cephfs-slurm/training/hr-c6-20261221`, exposed to Slurm as
`/orangefs/training/hr-c6-20261221`. The [transport and export hashes](inputs.sha256)
pin the retained files. [corpus.sbatch](corpus.sbatch) takes the variant
directory and its build directory name (49198, 49193 or input).
The corrected input reuses the measured compiler after checking its key.

```bash
set -eo pipefail
d=$PWD/docs/evidence/hr-c6
r=/var/lib/cephfs-slurm/training/hr-c6-20261221
python3 -B "$d/merge.py" | cmp - "$d/review.tsv"
bash "$d/stack-control.sh"
(cd "$r" && sha256sum -c "$d/inputs.sha256")
python3 -B "$d/compare.py" "$r/main/49204" "$r/integrated/49201" "$r/corrected/49639" \
    "$r/main/49683" "$r/corrected/49684" | cmp - "$d/comparison.json"
bash "$d/cache.sh" "$r/main/49198/gen1" "$r/integrated/49193/gen1" "$OUT/cache"
MADAROS_RAW_BIN="$r/integrated/49193/gen1" python3 -B "$d/workflow.py"
bash scripts/ci/gen2_receipt_gate.sh --strict-if-key-differs 07a9bedc4898ebb6fc426536206ba74401b98296
```

Use a fresh writable OUT. For the [full replay](replay.sh) run the
following from a separate clean checkout of `4ec1ea8687` with d still
pointing to this directory, LAB set to the HR-C.0 archive and JOB to
a local copy of the completed integrated/49193 directory.

```bash
bash "$d/replay.sh" "$JOB" "$LAB" "$r/../hr-c5-20261221" "$OUT/replay"
```

The seven post-build workflow steps ran locally. The [34 focused gates](gates.txt)
used CPU and archived evidence. The HR-C.5 measurements remain the most
recent physical replay. No GPU, FPGA or hosted GitHub workflow was
requested for this integration test.

## Final readback

The [selected output](checks.txt) includes the HR10.5 bootstrap replay,
the reproduced edge_capacity closure mismatch and the independent
HR-C.5 trace comparison. The 34 gen2 gate statuses matched gen1 byte
for byte. All three regenerated kernel sources and the archived board
outputs reproduced the [HR-C.5 record](../hr-c5/results.json).
The [new receipt](../gen2-fixpoint/150adc08e899da0262a351dd391eb11a7f011b79e5ecb8c222a606e19fbb772f.md)
passed the strict differential gate against upstream. The Lean inventory
counts explicit source declarations. Individual proofs can depend on
standard Lean axioms or native evaluation.

## HR-C.7 · Upstream integration scope

The [source draft](https://github.com/Sounio-lang/sounio/pull/4013)
was refused by the Gen2 merge lane because 47 compiler input paths
require a train branch. Use the train draft for promotion. Its baseline
is `07a9bedc48`. Keep the source draft for traceability.

Three open train tips were ancestors of the source draft on 2026-12-22 UTC.
Review their existing discussions before integrating the combined history.

| Train | Included tip |
|---|---|
| [ADR-040](https://github.com/Sounio-lang/sounio/pull/3952) | `f721ca41cf` |
| [ADR-041](https://github.com/Sounio-lang/sounio/pull/3960) | `cadfe1340a` |
| [ADR-042](https://github.com/Sounio-lang/sounio/pull/3962) | `b97fb99dec` |

The [ADR-037 train](https://github.com/Sounio-lang/sounio/pull/3950)
requires a separate comparison. All 73 file paths in its review appeared
in the measured integration delta and 54 had matching blob IDs in the
source draft. Do not infer that the remaining changes or the earlier
station PRs are superseded from path overlap alone. Avoid independently
landing overlapping changes without reconciling and retesting them.
The [promotion criteria](../../guide/information-recovery.md#reviewing-the-integration)
apply to the combined candidate.

### HR-C.7 focused rerun

The [promotion draft](https://github.com/Sounio-lang/sounio/pull/4014)
adds test annotations, diagnostic catalog entries and targeted gate fixes
after the measured comparison. Preserve the original counts above.

* The rebuilt Gen1 ran all 101 entries in [focus.list](focus.list) with
  `scripts/run_sio_test_suite.sh --test-list docs/evidence/hr-c6/focus.list --jobs 2`
  and `SOUNIO_MADAROS_AVAILABLE=1`. All passed, including the 23 previously
  skipped cases. This rerun covers only the focused list. E420 requires the
  separate Lean certificate gate to exercise its refusal.
* `scripts/ci/sco_exact_integral_center_gate.sh` passed from a 16 MiB
  initial stack with the gate raising its soft limit to 512 MiB. The
  retained fixture previously crashed with 64 and 128 MiB.
* `tests/gpu/gate_ptx_scalar_literals.sh` passed all 16 structural cases
  with both rebuilt stages through the repository launcher. Set
  `MADAROS_RAW_BIN` to the selected executable. Gen2 required
  `MADAROS_VMEM_LIMIT_KB=67108864` in this run. At the default 32 GiB
  virtual address limit it exited 184. The PTX records explicit
  `add.rn.f64` and a register writeback for the integer local.
  These checks do not run a GPU.
