# Pediatric Intractable Epilepsy Continuous Scalp-EEG Verdict (`Studies 1717 / 1818`)

Pre-registered evaluation of the 11 CHB-MIT pediatric continuous scalp-EEG clinical summaries (`chb01..chb05` Discovery, `chb06..chb11` Locked Blind Held-Out; `333` EDF summaries, `58` annotated seizures).

- `PREREGISTRATION_2027-01-01.md` + `protocol.sha256` — frozen before reading `chb06..chb11`.
- `VERDICT_RECEIPT_2027-01-01.md` — full measured results (`H1` and `H3` confirmed, `H2` burstiness honestly falsified).
- `chbmit_epilepsy_verdict.sio` — native Sounio evaluator (`Dd64` drift audit, fail-closed seizure interval checks, V4 `.evd` emission).
- `year2_wave2_federation_router.sio` — blind **18-cohort / 8-domain / 20-record** V4 federation auditor.
- `gates/` — two `# G1 SCG` compile-time epistemic safety gates.
- Oracle twin: `tests/oracles/chbmit_epilepsy_verdict_twin.cpp`.
