# Pre-Registration — Cross-Lingual 4-Language Human Semantic Network Hyperbolic Verdict (`2027-01-01`)

- **Author:** Demetrios Chiuratto Agourakis (`<demetrios@agourakis.med.br>`)
- **Studies:** `Study 1111` (Discovery — Indo-European Calibration) & `Study 1212` (Locked Blind Held-Out — Germanic + Sino-Tibetan UTF-8 Replication)
- **Protocol Status:** FROZEN and hashed into `protocol.sha256` **before** reading, parsing, or evaluating curvature or hyperbolicity on held-out `dutch_edges_thresholded_recon.csv` or `chinese_edges_FINAL.csv`.

## 1. Datasets & Locked SHA-256 Digests

| Split | Study ID | Language (Family) | Path | Lines | SHA-256 |
| --- | --- | --- | --- | --- | --- |
| Discovery | `1111` | English (Indo-European / Germanic) | `data/processed/english_edges_FINAL.csv` | 848 | `c0c1240648b903476a48ad3d0d782eed206b8982895fe20a4726ab9b0a8e41e2` |
| Discovery | `1111` | Spanish (Indo-European / Romance) | `data/processed/spanish_edges_FINAL.csv` | 750 | `61680ffbbcbea51f6f70800b7a1bdc02131e30da5b6f08146b4eff9702338e11` |
| Held-Out | `1212` | Dutch (Indo-European / Germanic) | `data/processed/dutch_edges_thresholded_recon.csv` | 1000 | `b8f5b1e03cc271eb8b73bcdd90bde0c0683c64c4da9b81a3778963fa75af790e` |
| Held-Out | `1212` | Mandarin Chinese (Sino-Tibetan / Sinitic, UTF-8) | `data/processed/chinese_edges_FINAL.csv` | 945 | `86504bcb118fabc54b30e45033c9951d05a0598e6e353d943303cbbaacc6c310` |

Note: Only header schema and line counts were inspected for the held-out files during planning (`dutch_edges_thresholded_recon.csv` uses CRLF endings and raw count weights; `chinese_edges_FINAL.csv` uses 3-byte UTF-8 hanzi). Zero geometric statistics (curvature, degree distribution, diameter, triangles, or Gromov defect) were computed on Dutch or Mandarin Chinese prior to hashing this file into `protocol.sha256`.

## 2. Deterministic Graph Intake & Fail-Closed Contract

1. Strip optional trailing `\r` (`0x0D`) byte on every line.
2. Require exact header line `source,target,weight` and non-empty edge set; refuse empty, truncated, header-corrupted, malformed, or non-positive/unparseable weight rows fail-closed (`SEM_REFUSED_BAD_INPUT`, non-zero exit).
3. Intern node labels by exact raw UTF-8 byte sequence (`u8` bytes, never lossy ASCII folding).
4. Sort distinct node labels lexicographically by unsigned byte sequence (`u8`) to assign canonical vertex IDs `0 .. V-1`.
5. Ignore self-loops (`u == v`). Deduplicate undirected edges `{u, v}` keeping `max(w_uv, w_vu)`.
6. Extract the largest connected component (LCC) by BFS over canonical vertex IDs (tie-broken by smallest vertex ID).

## 3. Discovery Calibration Values (`Study 1111` — Observed Before Freezing)

Computed strictly on English and Spanish prior to locking this protocol:

- **English:** `V=467`, `E=661`, `LCC=438`, `comps=11`, `diam=20`, `mean_F1=-4.015`, `neg_F1=0.874`, `mean_Faug=-2.858`, `neg_Faug=0.744`, `mean_Fw=-4.580`, `neg_Fw=0.906`, `mean_2delta=1.1725`, `max_2delta=6`, `delta/diam=0.1500`, `frac_2delta_le2=0.8832`.
- **Spanish:** `V=443`, `E=583`, `LCC=422`, `comps=10`, `diam=21`, `mean_F1=-3.537`, `neg_F1=0.835`, `mean_Faug=-2.410`, `neg_Faug=0.686`, `mean_Fw=-3.974`, `neg_Fw=0.882`, `mean_2delta=1.0385`, `max_2delta=6`, `delta/diam=0.1429`, `frac_2delta_le2=0.9047`.

## 4. Locked Hypotheses on Held-Out `Study 1212` (Dutch & Mandarin Chinese)

Every hypothesis below is evaluated identically on **both** held-out languages; any failed sub-hypothesis is reported honestly as `FALSIFIED` in `VERDICT_RECEIPT_2027-01-01.md` without altering this file.

### H1 — Cross-Lingual Negative Forman-Ricci Curvature
1. **H1a (1D Unweighted):** `mean(4 - deg(u) - deg(v)) < -1.50` AND fraction of edges with `F1 < 0` exceeds `0.60`.
2. **H1b (2D Triangle-Augmented):** `mean(4 - deg(u) - deg(v) + 3 * |triangles(u, v)|) < -1.00`.
3. **H1c (Weighted Forman-Ricci):** `mean(2 - sum_{x in N(u)\{v}} sqrt(w_e / w_ux) - sum_{y in N(v)\{u}} sqrt(w_e / w_vy)) < -1.50`, evaluated in both `Dd64` and IEEE-754 `f64` with `SoundEnclosure` and `max_dd64_drift` reported. Note: raw count weights in Dutch cancel identically under the homogeneous ratio `w_e / w_ux`.

### H2 — Gromov 4-Point `delta`-Hyperbolicity on LCC
Over `Q = 10,000` deterministic distinct 4-tuples `(a, b, c, d)` on the LCC, drawn by partial Fisher-Yates shuffle over indices `0 .. LCC-1` with LCG `seed = (seed * 1103515245 + 12345) & 2147483647` starting from `seed = 20270101` (exact integer doubled defect `two_delta = S1 - S2` where `S1 >= S2 >= S3` are the sorted pairing sums `d(a,b)+d(c,d)`, `d(a,c)+d(b,d)`, `d(a,d)+d(b,c)`):
1. **H2a (Normalized Worst-Case Defect):** `delta_max / diam <= 0.25` (exact integer `2 * max_2delta <= diam`).
2. **H2b (Mean Defect):** `mean_2delta < 2.00` (i.e., `mean_delta < 1.00` hop).
3. **H2c (Tree-Proximity Rate):** `frac(two_delta <= 2) >= 0.75`.

### H3 — Degree-Preserving Null-Model Separation (Maslov-Sneppen)
Against `B = 20` deterministic Maslov-Sneppen degree-preserving rewirings (`10 * E` attempted edge swaps per realization, rejecting self-loops and multi-edges, LCG `seed = 20270102`):
1. **H3a (Exact Degree Invariance & Conceptual Triangles):** `|mean_F1_real - mean_F1_MS| < 1e-12` AND `mean_Faug_real > mean_Faug_MS + 0.50` in both Dutch and Mandarin Chinese.
2. **H3b (High-Risk Non-Hub Hyperbolicity Test):** `mean_2delta_real <= 0.95 * mean_2delta_MS` on the LCC in both Dutch and Mandarin Chinese (testing whether real human semantic hyperbolicity is at least 5% tighter than degree-matched random graphs, or whether the hub/degree sequence itself explains `delta_4`).

## 5. Independent Verification Stack

1. **Native Sounio Evaluator:** `cross_lingual_hyperbolic_verdict.sio` (`Dd64` + `SoundEnclosure` + V4 `.evd` emission for `Study 1111` and `Study 1212`).
2. **Clean-Room C++23 Oracle Twin:** `tests/oracles/cross_lingual_hyperbolic_verdict_twin.cpp` verifying exact integer match on `V, E, LCC, diam, max_2delta, sum_2delta, count_2delta_le2` and tight numerical agreement on Forman-Ricci means.
3. **Lean 4 Proofs:** `formal/GromovHyperbolicity.lean` (zero custom axioms, zero `sorry`) proving non-negativity, permutation invariance, additive tree-metric exactness (`two_delta == 0`), triangle upper bound, and zero-axiom `by decide` certification of the held-out Mandarin Chinese witness quadruple.
4. **Layer-3 `Sporos` Bytecode Verifier:** `gromov_delta_verify.spb` verifying all 12 triangle inequalities, exact `two_delta`, non-degeneracy (`two_delta > 0`), and `2 * two_delta <= diam` across `spr1_check`, `sporos_vm`, `sporos_fast`, `sporos_step_audit`, Lean 4 `SporosProvLen.lrun`, and Root-A `x86run` (`sporos-stage1.hex`).

## 6. Scientific Scope & Explicit Non-Claims

- **ESTABLISHED by design:** Exact algebraic/graph-theoretic evaluation on the four fixed static CSV edge lists, with UTF-8 byte-exact identity and fail-closed corruption handling.
- **NOT ESTABLISHED:** Universal cognitive hyperbolicity across all human languages, dynamic semantic drift, or causal superiority of hyperbolic geometry over arbitrary scale-free generative models beyond the specific Maslov-Sneppen null tested in H3b.
