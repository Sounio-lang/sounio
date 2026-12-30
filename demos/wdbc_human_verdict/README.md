# Wisconsin Diagnostic Breast Cancer (`WDBC`) & Multi-Specialty Real Human Clinical Federation (`N = 872`)

Pre-registered, SHA-256-frozen vertical closure (`1 ∘ 2 ∘ 3`) spanning two real public human clinical cohorts across cardiology and oncology:
- **Cardiology:** Cleveland Clinic Coronary Angiography (`N = 303`, Detrano et al. 1989; `Study 101` discovery, `Study 202` held-out) — see [`demos/cleveland_human_verdict/`](../cleveland_human_verdict/README.md).
- **Oncology:** Wisconsin Diagnostic Breast Cancer FNA biopsies (`N = 569`, Wolberg, Street & Mangasarian 1995; `Study 303` discovery, `Study 404` held-out).

## Files

- [`PREREGISTRATION_2026-12-30.md`](PREREGISTRATION_2026-12-30.md) & [`protocol.sha256`](protocol.sha256) — frozen protocol and SHA-256 digest sealed before inspecting/evaluating `Study 404`.
- [`VERDICT_RECEIPT_2026-12-30.md`](VERDICT_RECEIPT_2026-12-30.md) — measured verdict receipt across `P1`–`P6`, `#4092` `discover_study`, `#4093` `route_study`, C++23 twin parity, multi-module 4-way `--emit-scg`, and Layer-3 `Sporos`/`ptrace`/`TMR`.
- [`wdbc_human_verdict.sio`](wdbc_human_verdict.sio) — Sounio oncology evaluator using 4-channel `SoundEnclosure`, empirical per-biopsy nuclear SEs, 4-sig-fig quantization half-ULP, and V4 atomic study records (`FValidation`, `FFairnessGap`, `FAcquisitionPolicy`).
- [`federated_clinical_router.sio`](federated_clinical_router.sio) — independently compiled blind auditor with zero hardcoded study IDs using `#4092` `discover_study` and `#4093` single-buffer multi-family `route_study`.
- [`gates/fna_stain_calibrator.sio`](gates/fna_stain_calibrator.sio), [`gates/fna_differential_release_gate.sio`](gates/fna_differential_release_gate.sio), and [`gates/fna_uncalibrated_raw_gate.sio`](gates/fna_uncalibrated_raw_gate.sio) — multi-module epistemic gates lowered by current-source Madaros `--emit-scg` and checked 4-way (`typed num` vs `refused E230`).
- [`sporos_fna_cert_gen.cpp`](sporos_fna_cert_gen.cpp) & [`fna_cert_verify.spb`](fna_cert_verify.spb) — checker-valid `SPR1` `Sporos` verifier for 36-integer oncology FNA linear risk enclosures.

## Reproduce

```bash
SC_LINT_REQUIRE_4WAY=1 bash scripts/ci/madaros_emit_scg_4way_gate.sh
SC_LINT_REQUIRE_4WAY=1 bash scripts/ci/wdbc_federated_verdict_gate.sh
```
