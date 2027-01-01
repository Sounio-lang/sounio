# Cross-Lingual 4-Language Human Semantic Network Verdict (`Studies 1111 / 1212`)

Pre-registered evaluation of Forman-Ricci curvature, Gromov 4-point `delta`-hyperbolicity, and Maslov-Sneppen degree-preserving null models across four real human semantic association networks (`english`, `spanish`, `dutch`, `chinese` UTF-8) spanning Indo-European and Sino-Tibetan language families.

- `PREREGISTRATION_2027-01-01.md` + `protocol.sha256` — frozen before touching held-out Dutch or Mandarin Chinese.
- `VERDICT_RECEIPT_2027-01-01.md` — full measured results including **confirmed H1/H2/H3a** and **falsified H3b**.
- `cross_lingual_hyperbolic_verdict.sio` — native Sounio UTF-8 byte-exact evaluator (`Dd64` + `SoundEnclosure` + V4 `.evd` emission).
- `sporos_gromov_gen.cpp` -> `gromov_delta_verify.spb` — Layer-3 `Sporos` Gromov 4-point certificate verifier (12 triangle inequalities, exact `two_delta`, `2 * two_delta <= diam`).
- `gates/` — two `# G1 SCG` compile-time epistemic safety gates (`semantic_bilingual_anchor_calibrated_gate.sio`, `semantic_cross_corpus_weight_clash_gate.sio`).
- Oracle twin: `tests/oracles/cross_lingual_hyperbolic_verdict_twin.cpp`.
- Lean 4 proofs: `formal/GromovHyperbolicity.lean`.
- CI gate: `bash scripts/ci/year2_cross_lingual_openesm_verdict_gate.sh --require-4way`.
