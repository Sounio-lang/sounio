<!-- docs:meta
topic_id: repo.docs.superpowers.plans.2026-12-09-n26-factor-model
authority: repo_only
audience: users
last_validated: 2026-12-09
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.superpowers.plans.2026-12-09-n26-factor-model
validated_by: Slurm job 36669 with Lean 4.33.0
-->

# N-26 Factor Model Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Add a self-contained Lean 4.33 exact-rational correlation-factor model with proved N-26 theorems, witnesses, and CI axiom reporting.

**Architecture:** One core-only module defines sources, finite-support coefficients, values, scoped collapse, and boundary decisions. The existing `formal` Lake package and axiom-report path are extended by name; a short docs note records the scoped-independence decision and references.

**Tech Stack:** Lean 4.33.0, core `Rat` and `List`, Lake, GitHub Actions, constrained Slurm validation.

**Spec:** `docs/n26-factor-model.md`

## Global Constraints

- Exact `Rat` arithmetic throughout; no `sorry`, no custom `axiom`, and only `[propext, Classical.choice, Quot.sound]` in reports.
- Touch only `formal/`, `docs/`, and Lean CI/report wiring; do not touch gen2 inputs or other lanes' jobs.
- Build/report beyond the single-module iteration through the requested Slurm resource contract.
- Commit with DCO sign-off as Demetrios Chiuratto Agourakis and publish without AI attribution.

## Review Focus

- Same-value subtraction must cancel both coefficients and private variance: W1 in the Lean module.
- Shared program versus instance factors must survive cross-patient covariance and scope collapse: W2.
- Boundary inputs must refuse without a declared assertion and accept with one: W3.
- The collapse proof must distinguish diagonal variance from off-diagonal covariance: T2 theorem rows.
- The axiom report must name every N-26 theorem and reject `sorryAx`: report script and CI step.

### Task 1: Core model and theorem witnesses

**Files:**
- Create: `formal/N26FactorModel.lean`

- [ ] Define `Source`, scoped finite-support `Finsupp`, exact `FactoredValue`, model variance/covariance, add/sub/scale/linearized operations, and finite source-set helpers.
- [ ] Prove T1, T2, T3, and the W1-W3 executable theorem examples without axioms.
- [ ] Run `elan run leanprover/lean4:v4.33.0 lake build N26FactorModel` and inspect `#print axioms`.

### Task 2: Package and CI integration

**Files:**
- Modify: `formal/lakefile.lean`
- Modify: `formal/AxiomReport.lean`
- Modify: `scripts/ci/lean_axiom_report.sh`
- Modify: `.github/workflows/ci.yml`
- Modify: `formal/AXIOM_INVENTORY.md`

- [ ] Register the module as a formal library root and named build target.
- [ ] Add theorem print rows to the authoritative report and build target list.
- [ ] Add an explicit Lean Proofs build step and keep the existing inventory gate current.
- [ ] Regenerate/check the axiom inventory.

### Task 3: Slurm validation, receipt, commit, PR, and merge gate

**Files:**
- Create: `/var/lib/cephfs-slurm/training/claude/n26-lean/RECEIPT.md` (outside the repository)

- [ ] Write predictions before the full job; submit only after `sbatch --test-only`, with the required partition, exclusions, limits, staged toolchain, `/orangefs/training` paths, and appended CA bundle.
- [ ] Record theorem names, literal `#print axioms` output, build job id, and W1-W3 outcomes.
- [ ] Set author/signing identity, commit `-s`, open one PR, wait for CI Decision green and `behind_by=0`, then merge with the signed-off body.
