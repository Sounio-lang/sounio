<!-- docs:meta
topic_id: repo.docs.evidence.hr-c6.pr
authority: repo_only
audience: users
last_validated: unvalidated
validated_by: none
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.evidence.hr-c6.pr
-->

# [fpga] Integrate reversible reductions and frame recovery with SMDC v3

## What changes for users

Sounio can emit an exact reproducible binary32 accumulator with
reversible updates, a persistent reduction service and an affine
frame recovery kernel. The [guide](../../guide/information-recovery.md)
describes the distinct contracts. Removing a supplied contribution
requires the correct history. Frame recovery requires the matching
side information. Neither operation recovers arbitrary discarded data.

## Review order

This draft carries the full Train 21 dependency history. The
[505-path source map](review.tsv) separates 265 inherited-only paths,
158 HR-only paths, 12 shared paths, 68 consolidation paths and two
test harness paths. Evidence added after the measured tree is separate.

1. Review the inherited compiler and formal changes against the
   [frozen ranges](../hr-c0/README.md). The shared checker, parser
   and lowering changes deserve joint review.
2. Check declared swap dispatch, persistent contracts, carrier lifetime
   and frame guards. The two files touched on both sides of the SMDC
   integration are the checker and the CI workflow. Both matched a
   three-way reconstruction.
3. Review the required CPU and Lean job and the CI Decision dependency.
   The legacy bootstrap stays available. The new resource sidecar
   affects one Madaros test. It preserves the 30-second timeout.
4. Verify the [new fixed-point receipt](../gen2-fixpoint/150adc08e899da0262a351dd391eb11a7f011b79e5ecb8c222a606e19fbb772f.md)
   and [differential evidence](README.md). Preserve the measured commit
   in history so the gate can recompute its compiler inputs.

## Validation and outstanding issues

* Slurm 49193 produced byte-identical gen2 and gen3 with six IR controls.
  Both directions of the SMDC fixture passed cold and warm checks.
* 4,895 common suite cases matched by path. Among 99 added cases, 76
  passed and 23 were skipped. Both full suites exit 1 with the same
  [16 failures](comparison.json). The historical 36-case list passed
  on both committed lean_single seeds.
* Seven post-build workflow steps ran locally. Lean reported on 1,219
  theorems. Hosted CI, Vitis and board execution are outside this run.
  [HR-C.5](../hr-c5/README.md) records the physical U250 results.
* Gen1 still crashes at 512 MiB on one dual PTX case. The per-test
  1 GiB reservation passed. Strict science-boundary validation still
  reports E-SRB-000 for the HR12 closure. Broader native driver issues
  from HR-C.2 remain outside this comparison.

Please review the inherited scope and the common failures before
promotion. This draft requests no CI waiver.
