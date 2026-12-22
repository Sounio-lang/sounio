<!-- docs:meta
topic_id: repo.docs.evidence.hr-c4.readme
authority: repo_only
audience: users
last_validated: unvalidated
validated_by: none
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.evidence.hr-c4.readme
-->

# HR-C.4 · Required information recovery checks

Start with the [recovery guide](../../guide/information-recovery.md)
for the guarantees of each operation. This page describes the CI policy
and the local verification on 2026-12-21.

## What a green decision requires

[CI](../../../.github/workflows/ci.yml) calls the
[ADR-044 workflow](../../../.github/workflows/adr044-spatial-reproducible-fpga.yml)
once per run. The workflow also supports manual dispatch. Its job
`information-recovery` is a dependency of CI Decision on all CI events.
The [evaluator](../../../scripts/ci/evaluate_ci_decision.py) requires
success even for documentation-only changes. The
[impact self-test](../../../scripts/ci/impact_ci_selftest.sh) checks
the rejection message for failure, cancellation and skip.

| Checks | Work on a hosted CPU runner |
|---|---|
| ADR-044, HR6.3 | Spatial diagnostics, host C++ simulation and reversible batch parity |
| HR10.1–10.4, HR11.0 | Explicit state, persistent services, session recovery and Lean laws |
| HR10.5–10.8 | Carrier lifetime, host mutations, two compiler routes and leave-one-out |
| HR11.1–11.6 | IR observations, contract failures, inverses, affine and pipeline certificates |
| HR11.7–11.9 | Packed records, storage boundary tests, holdout input preparation |
| HR12 | Both emission routes, ten rejected invocations, 65 widths and 260 frames, plus the extra valid-frame witness |
| Declared and intrinsic swap | Require four individual passing results, including the two HR-C.2 regressions |

[Lake](../../../formal/lakefile.lean) now includes all eight SCInformation
modules. The [axiom report](../../../formal/AxiomReport.lean) queries their
41 public theorems, including reject, roundtrip and join. The full
two-package report produced 1,219 theorem results. HR11.1 requires at
least 238 generated obligations before checking the fixed-seed corpus
with Lean, so a truncated file cannot pass on elaboration alone. The separate
HR12 gate checks the exact five outputs of the generated certificate and
frame audit against the standard Lean axiom allowlist. The historical
[182-declaration audit](../hr-c1/lean.tsv) has a different scope and
includes private declarations.

## Lab boundary

The 25 previously [unnamed scripts](../hr-c2/ratchet.txt) divide into
15 executed directly, including limited modes, and 10 checked with
`bash -n`. Those ten cover the multi-generation HR10.5 gate, the HR10.6
Vitis driver and its three helpers, HR10.7 link, HR11.8 synthesis and
mapping, and HR12 synthesis and link. A syntax check provides no
evidence of successful synthesis, timing closure or board execution.
Eight helpers acquired executable mode for the workflow path check.
Their contents and the archived Vitis testbench remain unchanged.

* The hosted job runs the HR10.5 carrier tests. Use the
  [bootstrap replay](../hr-c3/README.md) with three measured ELFs for
  the differential check.
* HR10.6 `--host-only` checks clean, automatic-state, destructive-query
  and missing-reset variants. The default mode also requires the RTL
  archive and detects a changed snapshot.
* HR10.8 `--source-only` exercises a fresh compiler against the pinned
  kernel hash. The default and archive modes still require the historical
  HR10.5 compiler. HR11.9 prepares the holdout without claiming a mapping.
* For hardware results see [HR10.7](../hr107.md) and
  [HR12](../hr120.json). The [HR-C.3 receipt](../hr-c3/README.md)
  remains separate. The `E-SRB-000` science-boundary issue and the
  earlier general Forge failures remain open.

## Local verification

The workflow shell checks were exercised on Linux with Lean 4.33.0
and the source-built HR-C.3 gen1, SHA-256
`97caae23e331a3b96c93e7935881dfc0ebb8d5e20d3ecac145f2756a90c5e258`.
This reused the unchanged compiler inputs. The runner setup, compiler
rebuild and GitHub-hosted orchestration were not re-executed locally.
The [selected outputs](checks.txt) are from the local commands.
The workflow reference count returned from 481 to 456 unnamed scripts
at the unchanged threshold. All 544 forward references resolved.

The [additional witness](../../../tests/hardware/hr120_frame_witness.cpp)
checks all 512 tags at every starting bit offset, both extreme side
words and rejected command guards. Injecting the HR-C.1 low-bit fault
only at side zero left the three-frame Vitis testbench green. The
additional witness failed on the round trip. It does not require a
future kernel to accept invalid frame associations. Its source lives
outside the directory hashed by the HR12 archive auditor.

Run the control checks from the repository root with a freshly built
raw Madaros executable in MADAROS_RAW_BIN. The full CPU sequence is in
the reusable workflow.

```bash
set -eo pipefail
bash scripts/ci/hr120_gate.sh
bash scripts/ci/impact_ci_selftest.sh
node scripts/ci/ci_decision_contract.mjs . --selftest
bash scripts/dev/check_workflow_script_refs.sh
bash scripts/ci/gate_workflow_reference_ratchet.sh
bash scripts/ci/workflow_job_timeout_gate.sh
bash scripts/ci/lean_axiom_report.sh
bash scripts/dev/gen_axiom_inventory.sh --check
bash scripts/ci/gen2_receipt_gate.sh
```
