# Cleveland Clinic Real Human Cohort Verdict (`Ousadia A ∘ C`)

Pre-registered, SHA-256-frozen vertical closure (`1 ∘ 2 ∘ 3`) over the real public Cleveland Clinic Coronary Artery Disease cohort (`N = 303`, Detrano et al. 1989, `datasets/san_real_patient/processed.cleveland.data`).

## Files

- [`PREREGISTRATION_2026-12-30.md`](PREREGISTRATION_2026-12-30.md) & [`protocol.sha256`](protocol.sha256) — frozen protocol and SHA-256 digest sealed before inspecting/fitting `Study 202`.
- [`VERDICT_RECEIPT_2026-12-30.md`](VERDICT_RECEIPT_2026-12-30.md) — measured verdict receipt across `P1`–`P6`, `#4091` V4 `.evd`, C++23 twin parity, 4-way `--emit-scg`, and Layer-3 `Sporos`/`ptrace`/`TMR`.
- [`cleveland_human_verdict.sio`](cleveland_human_verdict.sio) — Sounio cohort evaluator using 4-channel `SoundEnclosure` and `#4091` runtime study identities (`try_record_study`, `replay_study`, `resolve_study`, `study_id`, `try_study`).
- [`v4_tamper_replay.sio`](v4_tamper_replay.sio) — byte-tampered V4 `.evd` replay negative control.
- [`gates/observed_calibrator_gate.sio`](gates/observed_calibrator_gate.sio) & [`gates/censored_ca_unreleased_gate.sio`](gates/censored_ca_unreleased_gate.sio) — live Sounio clinical epistemic gates lowered by current-source Madaros `--emit-scg` and checked 4-way (`typed num` vs `refused E314`).
- [`sporos_cad_cert_gen.cpp`](sporos_cad_cert_gen.cpp) & [`cad_cert_verify.spb`](cad_cert_verify.spb) — checker-valid `SPR1` `Sporos` verifier for 45-integer linear CAD risk enclosures.

## Reproduce

```bash
SC_LINT_REQUIRE_4WAY=1 bash scripts/ci/madaros_emit_scg_4way_gate.sh
SC_LINT_REQUIRE_4WAY=1 bash scripts/ci/cleveland_human_verdict_gate.sh
```
