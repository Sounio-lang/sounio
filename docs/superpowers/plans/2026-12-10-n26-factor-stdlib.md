<!-- docs:meta
topic_id: repo.docs.superpowers.plans.2026-12-10-n26-factor-stdlib
authority: repo_only
audience: users
last_validated: unvalidated
validated_by: none
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.superpowers.plans.2026-12-10-n26-factor-stdlib
-->

# N-26 unified stdlib factor type Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Add an uncapped `Factored` uncertainty representation, refuse lossy
`CorrelatedValue` overflow, bridge the dense `Affine` form, and qualify the
whole change with exact Sounio witnesses and an independent C++23 twin.

**Architecture:** Keep `CorrelatedValue` as the existing bounded compatibility
type but replace its fifth-source residual fold with a named panic. Add
`stdlib/epistemic/factor.sio` using parallel arrays and explicit private,
group, and sorted sparse levels so Madaros never sees arrays of structs. Use
the same first-order delta formulas as `Affine`; use a shell gate and a C++23
oracle for bit-identical witness outputs.

**Tech Stack:** Sounio/Madaros, existing stdlib epistemic modules, C++23,
shell CI gate, GitHub Actions, Slurm.

**Spec:** `/var/lib/cephfs-slurm/training/claude/n26-s1-stdlib/BRIEF.md`

## Global Constraints

- `git fetch origin && git reset --hard origin/main` is the required baseline.
- Do not merge; push only `feat/n26-factor-stdlib` and open a `[train-queue]` PR.
- All commits use `git commit -s` with author and signer
  `Demetrios Chiuratto Agourakis <demetrios@agourakis.med.br>`.
- Run the affected Madaros set through Slurm only, with the exact exclusion,
  partition, qos, output, prediction/model header, CA-bundle and `exit 0`
  requirements in the brief.
- No GitHub issues and no AI attribution.

## Review Focus

- Fifth surviving bounded source: panic names operation and count; test in the
  refusal witness.
- Exact cancellation and shared-source covariance: `x - x` is zero and shared
  covariance is the coefficient-product sum; test in the factor witness.
- Group close with one versus two live carriers: fold versus move-up and exact
  variance/covariance; test in the tacrolimus witness.
- Loewner compression: reject unless `D >= R R^T`; test the refusal path.
- Affine bridge: conversion preserves value, variance, and covariance; test on
  shared inputs and compare output to the C++23 twin bit-for-bit.

### Task 1: Add the uncapped Factored module and run-pass witnesses

**Files:**
- Create: `stdlib/epistemic/factor.sio`
- Create: `tests/run-pass/factor_stdlib.sio`

**Interfaces:**
- Produce `Factored`, constructors/accessors, `fz_add`, `fz_sub`, `fz_scale`,
  `fz_shift`, `fz_mul`, `fz_div`, `fz_sqrt`, `fz_var`, `fz_cov`,
  `fz_close_group`, `fz_compress_dominated`, `af_to_factored`, and
  `factored_to_af` with the exact semantics from the brief.
- Use parallel arrays or existing collections; do not use arrays of structs.

- [ ] Define the representation and deterministic source ordering.
- [ ] Implement exact linear operations and delta-method nonlinear operations.
- [ ] Implement group close fold-or-move-up and explicit Loewner-dominance
      refusal.
- [ ] Add witnesses for cancellation, covariance, five-source bounded refusal,
      tacrolimus group fold/move-up, and affine parity.
- [ ] Check each edited Sounio file with `./bin/souc check`.

### Task 2: Change CorrelatedValue overflow to refusal and migrate callers

**Files:**
- Modify: `stdlib/epistemic/correlation.sio`
- Modify: `tests/run-pass/correlated_identity_complete.sio`
- Modify: `tests/run-pass/fusion_identity_refusals.sio`
- Modify any affected caller discovered by the Slurm qualification.

**Interfaces:**
- Preserve public APIs and exact results for <=4 surviving sources.
- Refuse the fifth surviving source in `combine_correlated` with a panic that
  includes the operation and source count; remove `dropped` only if no caller
  needs it after migration.

- [ ] Add/update the failing refusal witness before changing implementation.
- [ ] Replace silent residual folding with the named refusal.
- [ ] Update identity-completeness assertions and caller expectations.
- [ ] Check every edited Sounio file.

### Task 3: Add the independent C++23 twin and gate

**Files:**
- Create: `tests/oracles/factor/factor_twin.cpp`
- Create: `scripts/ci/factor_reference_gate.sh`
- Modify: the narrow existing workflow that owns reference/oracle gates.

**Interfaces:**
- The twin recomputes the same witness values, variance, and covariance and
  fails on any bit difference; it must be independently implemented in C++23.
- The named gate compiles/runs the twin and the Sounio witness, compares the
  machine-readable outputs, and emits a stable `FACTOR_REFERENCE_GATE_OK`.

- [ ] Write the twin and its exact output contract.
- [ ] Write the gate and run its self-contained local structural checks only as
      allowed by the brief; qualification remains Slurm-only.
- [ ] Register the gate in a workflow as a gate-reference ratchet.

### Task 4: Slurm qualification, receipt, commit, and PR

**Files:**
- Create: a committed-under-test Slurm script derived from
  `scripts/slurm/checks.sbatch.in`.
- Create: `changelog.d/n26-factor-stdlib.refusal.md` (or the applicable
  user-visible fragment kind).
- Create: `/var/lib/cephfs-slurm/training/claude/n26-s1-stdlib/RECEIPT.md`
  outside the repository.

- [ ] Put prediction and model in the job header; run `sbatch --test-only`.
- [ ] Submit with `cat job.sbatch /etc/ssl/certs/ca-certificates.crt | sbatch -`.
- [ ] Record Slurm IDs, `sacct` lines, outputs, twin agreement, and final head
      SHA in the receipt.
- [ ] Run the exact affected set on Madaros via Slurm only.
- [ ] Commit every change with `git commit -s`, push the named branch, open a
      `[train-queue]` PR, and read back its URL/body/head SHA.
- [ ] Do not merge; finish with exactly one required receipt sentinel.
