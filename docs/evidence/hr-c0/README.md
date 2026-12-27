<!-- docs:meta
topic_id: repo.docs.evidence.hr-c0.readme
authority: repo_only
audience: users
last_validated: unvalidated
validated_by: none
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.evidence.hr-c0.readme
-->

# HR-C.0 · Information recovery freeze

Frozen on 2026-12-21. This inventory lives on a separate branch from
the experiment. All source paths below refer to the frozen lane unless
a different revision is specified. Use `git show hr-c0/hr120:<path>`.

| Local annotated tag | Commit | Purpose |
|---|---|---|
| hr-c0/main | ace9aa3014787f48cf45ad19a06ff613ff3eeaac | upstream observed at capture |
| hr-c0/train21 | 4300fd30f5a3310896ff81401d18c7ebfe8e7315 | inherited ADR-037 through ADR-049 cut |
| hr-c0/hr120 | 932d54eded455168c9eace41c572b67d9b1c0583 | final experimental tree and physical audit |

The merge base is `4f1ec0ea3a72af477a7791e9a9569c49264f910b`.
Upstream has 308 exclusive commits. The lane has 88 including four
merge commits. [History](history.tsv) records full parents and subjects.
[Paths](paths.tsv) pins modes and Git blob IDs for all 435 changes
(373 additions, 62 modifications). Each row identifies its range and
whether upstream touched the same path.

## Integration boundary

| Range | Commits | Paths | Fixed-point receipts |
|---|---:|---:|---:|
| Base through Train 21 | 43 | 277 | 11 |
| Train 21 through HR12.0 | 45 | 170 | 9 |

Twelve paths changed in both ranges. These include the parser, checker,
compiler entry point, FPGA dispatch, IR lowering, Lean reporting and
ADR-044 gates. The later series starts from a compiler that already
includes Train 21. Carrying just the last 45 commits requires dependency
review. Merging all 88 would also bring in inference, epistemic checks,
algebra, resource checking, TMR and other work beyond recovery.

A three-way `git merge-tree --write-tree hr-c0/main hr-c0/hr120`
returned zero with tree `70435999e17e6a9f337cf2c934c3f36dd3543812`.
No merge commit was made. The only common paths are
`.github/workflows/ci.yml`, `self-hosted/native/codegen_x86_linux.sio`
and `self-hosted/ir/lower.sio`. Only the last changed after Train 21 on
the lane. Recheck against the actual upstream tip before integration.
Textual compatibility does not establish bootstrap or runtime parity.

## Dependency and evidence map

The rows identify provenance, inputs and replay entry points. The
historical order alone does not establish a compiler dependency.

| Milestone | Inputs and delivered behavior | Evidence or replay path |
|---|---|---|
| ADR-037 and ADR-044 | Inverse translation and reproducible spatial reduction supply the two foundations | formal/SCRev.lean, formal/SCSpatialReproducibleFpga.lean, scripts/ci/adr037* and adr044* |
| Early CPU and HR4 | Train 16 removal proof and state oracle, then GPU and HLS experiments | lab/reversible including hr4 and its Vitis subdirectory. The fused local-state adapter was manual. Original inverse co-simulation failure retained |
| HR6.3 | Batch lowering on Train 16, subsequently integrated at d27755f21e on Train 21 | lab/hr63/hr63.patch and scripts/ci/hr63_reversible_batch_gate.sh. The old branch tip alone omits the working patch |
| HR7 and HR8 | HR6.3 batch on U250, then host, L4, RTX 4000 Ada and U250 comparisons | lab/hr7/verified.json and lab/hr8/four.json, FPGA jobs 39082 and 39623 |
| HR9 | External persistent C++ adaptation of the HR6.3 emission, one exclusive CU | lab/hr9/README.md, metrics.json, job 39653. Preserve as a comparator |
| HR10.0–10.1 | Reintegrated batch and explicit f32 state, removal and replay | lab/hr10-plan, stdlib/hardware/reversible_f32.sio, scripts/ci/hr101_explicit_state_gate.sh |
| HR10.2–10.5 | Checked persistent declarations, HLS emitter, XRT session and bootstrap | persistent.sio under self-hosted/compiler/codegen/hardware, tools/fpga/f32_session.hpp, formal/SCPersistentF32.lean, hr102 through hr105 gates |
| HR10.6–10.8 | HR10.5 gen2 emission through HLS, RTL and physical session | docs/evidence/hr106.md, hr107.md, hr108.json. Jobs 40797 and 40799 failed, 40800 and 40802 passed with device handle reuse |
| HR11.0–11.1 | Persistent trace observations and word-level information analysis | docs/evidence/hr110.md, formal/SCServiceInformation.lean, SCWordInformation.lean, tools/ir/hr111.py |
| HR11.2–11.4 | Word contracts, generated bitwise inverses and wrapping affine normalization | formal/SCInformation{Contract,Inverse,Affine}.lean and scripts/ci/hr11{2,3,4}* gates |
| HR11.5–11.7 | Minimum record width, composition and packed accessors | formal/SCInformation{Recovery,Pipeline,Packed}.lean, tools/ir/certify_inverse.py and tests/fixtures/hr11* |
| HR11.8–11.9 | Sequential storage, RAM selection and nine-bit holdout | docs/evidence/hr118.{md,json} and hr119.{md,json}, RTL and mapped storage. HR11.8 reuses the HR11.7 compiler |
| HR12.0 | Native affine forward and inverse on one CU using HR11.9 storage | records.sio in the hardware backend, formal/SCInformationFrame.lean, docs/evidence/hr120.{md,json}, tests/hardware/hr120.cpp, job 44815 |

## What was checked

[Receipts](receipts.tsv) binds each job to the compiler commit, reported
gen2/gen3 digest, original receipt and report. The verifier checks
ancestry, key naming, successful fixpoint records and equality of reported
hashes. It does not rebuild the twenty compilers. HR10.8 source hashes
are checked at its own milestone 71f7bcf21e.

[Lab groups](lab.tsv) covers 1,430 file paths including two internal
symlinks. For each directory, hash the UTF-8 lines consisting of the
file SHA-256, two spaces, relative path and newline in sorted Path order.
The historical count covers 1,121 manifest entries. Two absolute source
references are resolved from the Train 16 commit. Zero means the group
is pinned by this freeze without a legacy checksum list. The verifier
also checks the 32 HR10.8 archive references, matches HR11.8 results and
HR11.9 gen2-results to Git, and replays the pinned HR12 auditor on raw
HLS, routing and board data. HR11.9's earlier results omit mapped_order.

Keep the lab directory and the standalone Git bundle in private storage.
The bundle holds the three tagged histories. This inventory is separate.
From a full repository with the tags, use Python 3.11 or newer.

```bash
python3 docs/evidence/hr-c0/verify.py
python3 docs/evidence/hr-c0/verify.py --lab "$ARCHIVE/lab"
```

For a recovery drill, point VERIFY at an absolute copy of verify.py
alongside its TSVs and ARCHIVE at the private archive.

```bash
(cd "$ARCHIVE" && sha256sum -c SHA256SUMS)
target=$(mktemp -d)
git init --bare "$target"
git -C "$target" bundle verify "$ARCHIVE/standalone.bundle"
git -C "$target" fetch "$ARCHIVE/standalone.bundle" 'refs/tags/hr-c0/*:refs/tags/hr-c0/*'
(cd "$target" && python3 "$VERIFY" --lab "$ARCHIVE/lab")
```

HR-C.1 should review proof assumptions, failure records, the E-SRB-000
advisory UNKNOWN and side-input obligations. In particular, HR12 uses
one affine frame with caller-supplied x. Its evidence does not extend
to reversible physics, energy savings or arbitrary programs. No new
synthesis, board run or integration build was performed for this freeze.

## Recovery drill

The local standalone.bundle SHA-256 is
`3e8e5c2628737b91fce7bfba9a70ea01f5673dac36f9e04638412675510e14b6`.
A fresh bare repository with no alternates restored all three tags,
passed Git connectivity and the full inventory with lab replay, and
produced the same simulated merge tree. On temporary copies the verifier
rejected a changed receipt job ID and a single flipped board-trace bit.
The archive also contains index/ with this document, the TSVs and verifier.
This is a local recovery copy on the same host.
