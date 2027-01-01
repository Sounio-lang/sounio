# Verdict Receipt — Multi-Patient `OpenESM` Psychiatric Cohort Verdict (`2027-01-01`)

- **Pre-registration:** `PREREGISTRATION_2027-01-01.md` (FROZEN before running the evaluator)
- **Frozen SHA-256 (`protocol.sha256`):** `f9663a6b4f2232ba38c943a16e0f7d3166569f57977f763e36a0cf4e7f597a15`
- **Oracle Twin:** `tests/oracles/openesm_population_verdict_twin.cpp` (`OPENESM_TWIN_PASS max_diff=4.54864e-07`, exact integer match across all 3 cohorts)
- **V4 Atomic Study Records:** `study1313_openesm_disc.evd` (`128` units, `geschwind`), `study1414_openesm_heldout.evd` (`471` units, `fisher` + `kuczynski`)

## 1. Per-Cohort Measured Results (`599` Fixture Units, `594` Active Subjects)

| Cohort | Split | `U` (`active`) | `K` | `pF` (Forman) | `f_one` (`pF_one`) | `pO` (ORC) | `o_one` (`pO_one`) | `pD` (Gromov `delta_4`) | `d_ge` (`pD_two`) | `disc/total quads` (`zero_q_units`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `geschwind` | Disc (`1313`) | 128 (126) | 4 | -0.003778 | 483 (0.483516) | +0.106142 | 878 (0.878122) | N/A (`K<6`) | N/A | N/A |
| `fisher` | Held-Out (`1414`) | 40 (40) | 16 | -0.236364 | 93 (0.093906) | +0.133642 | 819 (0.819181) | +0.189932 | 254 (0.254745) | 10,102 / 72,800 (0) |
| `kuczynski` | Held-Out (`1414`) | 431 (428) | 6 | -0.108597 | 15 (0.015984) | -0.055027 | 111 (0.111888) | +0.068951 | 163 (0.163836) | 3,504 / 6,465 (104) |

## 2. Tiered Hypothesis Verdicts

- **Tier 1 (Confirmatory Reproducibility — NOT blind discovery; prior exposure disclosed in `PREREGISTRATION_2027-01-01.md`):**
  - Exact 6-decimal reproduction of `examples/hyperbolic_semantic_networks/openesm_stouffer.sio` Forman-Ricci permutation p-values (`0.483516`, `0.093906`, `0.015984`), 3-cohort Stouffer `Z = 2.022586`, `p_comb = 0.021558`.
- **Tier 2 — H2a (Unseen Exact Log-Sinkhorn Ollivier-Ricci `PARTIAL_ORC < 0`):** **`FALSIFIED`**
  - `kuczynski` one-sided `p = 0.111888` (`>= 0.05`), 3-cohort Stouffer `Z = -0.497300`, `p_comb = 0.690511` (`>= 0.05`).
- **Tier 2 — H2b (Unseen Exhaustive `C(K,4)` Weighted Gromov 4-Point `delta_4`):** **`FALSIFIED`**
  - `fisher` two-sided `p = 0.254745` (`>= 0.05`), `kuczynski` two-sided `p = 0.163836` (`>= 0.05`).

## 3. Numerical Tie-Sensitivity Finding Caught by the C++23 Oracle Twin

During the first twin comparison, `geschwind pO` (`0.098290` vs `0.094678`), `kuczynski pO` (`-0.054061` vs `-0.057213`), and `kuczynski pD` (`0.081922` vs `0.085931`) diverged by `~0.003–0.004` despite exact agreement on `fisher` and on all Forman-Ricci statistics. Investigation found **14+ mathematically exact `0.0` motif ties** in `geschwind` and `104` zero-quadruple units in `kuczynski` where `~1e-15` IEEE-754 ULP differences between native Sounio `oe_ln`/`oe_exp` and C++ `libm` broke Spearman rank ties arbitrarily. Adding an explicit `tie_eps = 1.0e-9` tolerance in `rank_into` / `rank_vec` (5 orders of magnitude above ULP noise and 6 orders below real variation) eliminated all tie-flipping and achieved exact integer match on every permutation count with `max_diff = 4.54864e-07` (note: H2a and H2b remain `FALSIFIED` both with and without `tie_eps`).
