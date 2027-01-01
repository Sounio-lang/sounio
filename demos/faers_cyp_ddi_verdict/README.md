# Real Human FDA `FAERS` + `DrugBank` CYP450 & Tacrolimus/Sirolimus DDI Verdict (`Studies 1515 / 1616`)

- `PREREGISTRATION_2027-01-01.md` + `protocol.sha256` — frozen before touching held-out DrugBank/Expanded/Concomitants/Demographics tables.
- `VERDICT_RECEIPT_2027-01-01.md` — full honest results (H1 Fano labelling mismatch caught, H2a/H2b null/falsified across 85,042 DrugBank cases, H3 outward-rounded `Tacrolimus+Sirolimus` PBox & Layer-3 `Sporos` bedside guardrail).
- `faers_cyp_ddi_verdict.sio` — native Sounio evaluator (`Dd64` drift audit, fail-closed `-1` sentinel refusal, V4 `.evd` emission).
- `sporos_ddi_gen.cpp` -> `cyp_ddi_guardrail_verify.spb` — Layer-3 `Sporos` bytecode guardrail.
- `gates/` — two `# G1 SCG` compile-time epistemic gates.
- Lean 4 proofs: `formal/TacrolimusDDIExact.lean` (zero `sorry`, zero custom axioms).
- Oracle twin: `tests/oracles/faers_cyp_ddi_verdict_twin.cpp`.
