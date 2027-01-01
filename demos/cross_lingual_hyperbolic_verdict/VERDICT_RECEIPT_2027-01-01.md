# Verdict Receipt — Cross-Lingual 4-Language Human Semantic Network Verdict (`2027-01-01`)

- **Pre-registration:** `PREREGISTRATION_2027-01-01.md` (FROZEN before held-out execution)
- **Frozen SHA-256 (`protocol.sha256`):** `feaba6b2cb4b2e1b687f28ef646c20de83e7a5413eed899dae57a3bcb61935a8`
- **Oracle Twin:** `tests/oracles/cross_lingual_hyperbolic_verdict_twin.cpp` (`CROSS_LINGUAL_TWIN_PASS max_diff=4.88654e-07`, exact integer agreement on all 4 languages)
- **V4 Atomic Study Records:** `study1111_sem_disc.evd` (`1,244` discovery edges), `study1212_sem_heldout.evd` (`1,593` held-out edges)

## 1. Measured Results Across All 4 Languages (`2,837` Undirected Edges)

| Language | Split | `V` | `E` | `LCC` | `diam` | `mean_F1` | `neg_F1` | `mean_Faug` | `mean_Fw` | `mean_2delta` | `max_2delta` | `delta/diam` | `frac(2d<=2)` | `ms_F1` | `ms_Faug` | `ms_mean_2d` | `dd64_drift` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| English | Disc (`1111`) | 467 | 661 | 438 | 20 | -4.015129 | 0.874433 | -2.857791 | -4.579725 | 1.155400 | 6 | 0.1500 | 0.889400 | -4.015129 | -3.957943 | 0.977485 | 0.0000000000 |
| Spanish | Disc (`1111`) | 443 | 583 | 422 | 21 | -3.536878 | 0.835334 | -2.409949 | -3.973660 | 1.047500 | 6 | 0.1429 | 0.904700 | -3.536878 | -3.475129 | 1.001195 | 0.0000000000 |
| Dutch | Held-Out (`1212`) | 469 | 825 | 469 | 12 | -7.493333 | 0.949091 | -5.715152 | -7.924875 | 0.845500 | 5 | 0.2083 | 0.964500 | -7.493333 | -7.306242 | 0.731355 | 0.0000000000 |
| Mandarin Chinese | Held-Out (`1212`) | 476 | 768 | 465 | 15 | -5.010417 | 0.916667 | -3.194010 | -5.488646 | 1.100700 | 6 | 0.2000 | 0.908300 | -5.010417 | -4.923698 | 0.897135 | 0.0000000000 |

## 2. Locked Hypothesis Verdicts (Held-Out `Study 1212`: Dutch & Mandarin Chinese)

| Hypothesis | Criterion | Dutch | Mandarin | Status |
| --- | --- | --- | --- | --- |
| **H1** | `mean_F1 < -1.50`, `neg_F1 > 0.60`, `mean_Faug < -1.00`, `mean_Fw < -1.50` | PASS | PASS | **CONFIRMED** |
| **H2** | `2*max_2delta <= diam`, `mean_2delta < 2.00`, `frac(2d<=2) >= 0.75` | PASS | PASS | **CONFIRMED** |
| **H3a** | `|mean_F1 - ms_F1| < 1e-12` AND `mean_Faug > ms_Faug + 0.50` | PASS (`+1.591`) | PASS (`+1.730`) | **CONFIRMED** |
| **H3b** | `mean_2delta_real <= 0.95 * ms_mean_2delta` | FAIL (`0.846 > 0.695`) | FAIL (`1.101 > 0.852`) | **FALSIFIED** |

## 3. Interpretation of the Falsified Sub-Hypothesis (`H3b`)

Degree-preserving Maslov-Sneppen rewirings preserve `mean_F1` identically (`0.000000` drift) while destroying local conceptual triangles (`mean_Faug` drops by `1.07` to `1.73` across all four languages). Contrary to H3b, destroying those local conceptual clusters slightly **lowers** mean Gromov 4-point defect (`ms_mean_2d < mean_2d` in all four languages: English `0.977 < 1.155`, Spanish `1.001 < 1.048`, Dutch `0.731 < 0.846`, Mandarin `0.897 < 1.101`).

Thus, **what IS established** across Indo-European and Sino-Tibetan languages is that real human semantic association networks exhibit strong negative Forman-Ricci curvature, excess local conceptual triangle curvature far above degree-matched random graphs, and low raw `delta/diam` (`0.143–0.208`). What is **NOT established** (and directly falsified by H3b) is excess Gromov 4-point tree-likeness *beyond* the heavy-tailed hub degree sequence.

## 4. Machine-Checked & Layer-3 `Sporos` Witness Certificates

- **Held-Out Mandarin Chinese (`chinese_edges_FINAL.csv`) witness quadruple:** `('农民', '老师', '歌手', '味道')`, certificate `quad_study1212_mandarin.cert`:
  `5 5 7 3 8 8 6 15 1212` (`S1=10`, `S2=10`, `S3=16`, `two_delta=6`, `2*6=12 <= 15`).
  Certified in Lean 4 by `Sounio.GromovHyperbolicity.mandarin_semantic_quad_verified` (zero custom axioms, `by decide`) and verified across `spr1_check`, `sporos_vm`, `sporos_fast`, `sporos_step_audit`, Lean 4 `SporosProvLen.lrun`, and Root-A `x86run` (`sporos-stage1.hex`).
- **Held-Out Dutch (`dutch_edges_thresholded_recon.csv`) witness quadruple:** `('probleem', 'stout', 'voorzichtig', 'interessant')`, `5 6 6 5 8 8`, `two_delta=5`, `diam=12` (`2*5=10 <= 12`).
  Certified in Lean 4 by `Sounio.GromovHyperbolicity.dutch_semantic_quad_verified` (zero custom axioms, `by decide`).
