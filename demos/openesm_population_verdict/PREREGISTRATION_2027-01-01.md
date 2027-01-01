# Pre-Registration — Multi-Patient `OpenESM` Psychiatric Cohort Verdict (`2027-01-01`)

- **Author:** Demetrios Chiuratto Agourakis (`<demetrios@agourakis.med.br>`)
- **Studies:** `Study 1313` (`Geschwind` boundary/discovery cohort) & `Study 1414` (`Fisher` + `Kuczynski` multi-patient symptom-network evaluation cohorts)
- **Protocol Status:** FROZEN and hashed into `protocol.sha256` **before** running the new multi-patient evaluator or computing any Tier 2 Ollivier-Ricci / Gromov `delta`-hyperbolicity statistic.

## 1. Explicit Prior-Exposure Disclosure (`FOUNDER_INTENT.md`)

This repository already contains `examples/hyperbolic_semantic_networks/openesm_stouffer.sio`, which recorded one-sided Forman-Ricci permutation p-values from an earlier run (`B = 1000`):

- `geschwind`: `p_one_sided_Forman_negative = 0.483516` (null)
- `fisher`: `p_one_sided_Forman_negative = 0.093906`
- `kuczynski`: `p_one_sided_Forman_negative = 0.015984`

Accordingly, we strictly separate **two epistemic tiers**:

- **Tier 1 (Confirmatory Reproducibility & Twin Audit — NOT blind discovery):** Exact re-computation of per-subject Forman-Ricci curvature and partial Spearman controlling for density across all three cohorts in native Sounio (`Dd64` drift check) and a clean-room C++23 oracle twin, plus 3-cohort Stouffer combination.
- **Tier 2 (Genuinely Unseen Blind Pre-Registered Tests):** Neither the per-cohort Ollivier-Ricci partial Spearman permutation test nor the subject-level weighted symptom-network Gromov 4-point `delta`-hyperbolicity test has been previously recorded in this repository.

## 2. Locked Datasets & SHA-256 Digests

| Split | Study ID | Cohort | Nodes `K` | Manifest Path | Data Path | Data SHA-256 |
| --- | --- | --- | --- | --- | --- | --- |
| Discovery | `1313` | `geschwind` | 4 | `examples/hyperbolic_semantic_networks/openesm_geschwind_manifest.json` | `examples/hyperbolic_semantic_networks/openesm_geschwind_data.sio` | `258b56fa119a41218ac2352b534d19db1041535f91a2d96c99cd52e9f7a59e7f` |
| Held-Out | `1414` | `fisher` | 16 | `examples/hyperbolic_semantic_networks/openesm_fisher_manifest.json` | `examples/hyperbolic_semantic_networks/openesm_fisher_data.sio` | `f01a1a32bbf2ab25c5c5ed418f83b20e39cfe32c1956bf9fd9623660664c12ea` |
| Held-Out | `1414` | `kuczynski` | 6 | `examples/hyperbolic_semantic_networks/openesm_kuczynski_manifest.json` | `examples/hyperbolic_semantic_networks/openesm_kuczynski_data.sio` | `affbb1da05777c5f25cbfd77d9ce2b80c493383d6d569d716b319376a365d8e5` |

## 3. Tier 1 — Reproducibility & Cross-Language Twin Audit

1. Recompute weighted Forman-Ricci curvature per subject `u`:
   `kappa_F(e) = 2 - sum_{x != b, A[a,x]>0} sqrt(w_e / A[a,x]) - sum_{x != a, A[b,x]>0} sqrt(w_e / A[b,x])`,
   averaged over the subject's `ne` edges (`0.0` if `ne == 0`).
2. Recompute partial Spearman `r_partial(Forman, depression | density)` and `B = 1,000` permutation test (`seed = 20260527`, LCG `(seed * 1103515245 + 12345) & 2147483647`).
3. Verify native Sounio agrees with the clean-room C++23 twin (`max_diff < 1e-6` on correlations, exact match on integer permutation counts).

## 4. Tier 2 — Unseen Multi-Patient Hypotheses (`CONFIRMED` or `FALSIFIED` Reported Honestly)

### H2a — Exact Log-Sinkhorn Ollivier-Ricci Curvature Controlling for Density
Using hop-distance cost `D` (Floyd-Warshall, unreachable `1e6`), degree-normalized neighbor marginals `mu, mv`, and log-domain Sinkhorn (`eps = 0.05`, `iters = 150`):
1. Compute `PARTIAL_ORC_dep_given_density` per cohort and one-sided permutation p-value (`H1: partial_ORC < 0`, `B = 1,000`, `seed = 20270101`).
2. Combine the three one-sided permutation p-values using Stouffer Z (`Z = sum probit(1 - p_i) / sqrt(3)`).
3. **Pass criterion:** `p_one_sided_kuczynski < 0.05` AND combined 3-cohort Stouffer `p_comb < 0.05`.

### H2b — Exhaustive Subject-Level Symptom-Graph Gromov 4-Point `delta`-Hyperbolicity (`K >= 6` Cohorts)
For every subject in `fisher` (`K = 16`, all `C(16,4) = 1,820` 4-tuples) and `kuczynski` (`K = 6`, all `C(6,4) = 15` 4-tuples):
1. Define edge length `l_ij = -ln(max(|r_ij|, 1e-6))` on present edges (`A[i,j] > 0`), and run Floyd-Warshall to obtain all-pairs shortest-path distances `d(i, j)` (if any pair in a 4-tuple is unreachable `d >= 1e5`, skip that disconnected 4-tuple; if a subject has 0 connected 4-tuples, mark subject's `delta_4 = 0.0` and record the disconnected-quad count explicitly).
2. For each connected 4-tuple `(a, b, c, d)`, compute exact Gromov defect `delta_4 = 0.5 * (S1 - S2)` where `S1 >= S2 >= S3` are the sorted pairing sums.
3. Compute each subject's mean `mean_delta4(u)` and evaluate `partial Spearman(mean_delta4, depression | density)` with a two-sided `B = 1,000` permutation test (`seed = 20270102`).
4. **Pass criterion:** `two_sided_perm_p < 0.05` in **both** `fisher` and `kuczynski`. (Report honestly if `FALSIFIED`!)

## 5. Scientific Honesty & Non-Claims

- Breaking `n = 1` (Kossakowski 2017) with three multi-patient EMA cohorts (`geschwind`, `fisher`, `kuczynski`) establishes cross-cohort variance and explicitly exposes null results (such as `geschwind`, `K = 4`).
- **NOT ESTABLISHED:** Clinical diagnostic efficacy, causal mechanism of depressive episode onset, or generalization beyond the three included OpenESM cohorts.
