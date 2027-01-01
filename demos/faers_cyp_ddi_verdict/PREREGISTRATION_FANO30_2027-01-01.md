# Pre-Registration — Exhaustive All-30 Fano-Plane Labelling Orbits (`S_7 / PSL(2,7)`) `FAERS` + `DrugBank` Audit (`2027-01-01`)

- **Author:** Demetrios Chiuratto Agourakis (`<demetrios@agourakis.med.br>`)
- **Studies:** `Study 1919` (Algebraic Orbit Enumeration & Baseline Verification — `S_7 / PSL(2,7)` + `faers_168_results.csv` + `cyp_drug_mapping.csv`) & `Study 2020` (Locked Multi-Orbit Family-Wise Audit — `faers_drugbank.csv` & `faers_expanded.csv`)
- **Protocol Status:** FROZEN and hashed into `protocol_fano30.sha256` **before** implementing, compiling, or executing `faers_fano30_orbits_verdict.sio`.

## 1. Explicit Prior-Exposure Disclosure (`FOUNDER_INTENT.md`)

Prior to freezing this protocol:

- `demos/faers_cyp_ddi_verdict/PREREGISTRATION_2027-01-01.md` (`3acd8bcc...`) tested **1** Fano labelling (the Cayley-Dickson XOR labelling `{(1,2,3),(1,4,5),(1,6,7),(2,4,6),(2,5,7),(3,4,7),(3,5,6)}`) and discovered `H1 mismatch = 42` (`14/35` per table vs the cyclic `PG(2,2)` `fano` column `{(1,2,4),(1,3,7),(1,5,6),(2,3,5),(2,6,7),(3,4,6),(4,5,7)}`), plus `H2a` (`perm_p = 0.289671`) and `H2b` (`perm_p = 0.601540`) **FALSIFIED** on `data/faers_drugbank.csv` (`85,042` cases).
- `formal/FanoLabellingOrbits.lean` proves there are exactly **`30`** inequivalent Fano-plane labellings on `{1..7}` (`|S_7| / |Aut(Fano)| = 5040 / 168 = 30`).
- **None of the other `29` Fano labellings** — including the CSV's own cyclic labelling AND the 30-orbit multiple-testing Westfall-Young max-T statistic controlling for researcher degrees of freedom in CYP-to-octonion basis assignment — have been evaluated on `data/faers_drugbank.csv` or `data/faers_expanded.csv`.

## 2. Locked Datasets & SHA-256 Digests

| Split | Study ID | Path | Lines | SHA-256 |
| --- | --- | --- | ---: | --- |
| Baseline | `1919` | `data/cyp_drug_mapping.csv` | 40 | `38dccf744557df669beb005e3f80a42c84a3ad15cf37ffdace54efdba613f1f6` |
| Baseline | `1919` | `data/faers_168_results.csv` | 36 | `42f5024241850bae62bab7470ae68e89e1a869d4b9ab87b2bb7b8e49cb8a423d` |
| Held-Out | `2020` | `data/faers_drugbank.csv` | 36 | `de19bb8538b1cac82ab78a5aac11f07a5aabda4c7740240a7fcb16f7aade7c95` |
| Held-Out | `2020` | `data/faers_expanded.csv` | 36 | `94bc1c5bb172529e553acec6904a44a938e47c4289e2b97d23a309a06649a131` |

## 3. Deterministic Intake & Fail-Closed Contract

1. Strip optional trailing `\r` (`0x0D`) byte on every CRLF line.
2. Require exact expected CSV headers and exactly `35` distinct unordered CYP450 triple rows covering all 35 canonical 3-subsets of `{1..7}` per FAERS table; refuse malformed/missing/corrupted headers or duplicate/unknown CYP triples fail-closed (`FAERS_FANO30_REFUSED_BAD_INPUT`, exit code `1`).
3. Canonical triple indexing: enumerate `(a, b, c)` with `1 <= a < b < c <= 7` in strict lexicographic order `0..34`. Every 7-line Fano plane is represented as a 35-bit mask `mask: i64` with popcount `7`.
4. Permutation algorithm: iterate all `7! = 5,040` permutations of `[1,2,3,4,5,6,7]` in strict lexicographic order (`next_permutation`). Orbit `0` is the Cayley-Dickson XOR labelling (`rep = [1,2,3,4,5,6,7]`). Subsequent distinct 35-bit masks are indexed `1..29` in first-discovery order.
5. Permutation LCG & Fisher-Yates shuffle:
   `seed = (seed * 1103515245 + 12345) & 2147483647`;
   for `k` from `n - 1` down to `1`: `j = seed % (k + 1)`, swap `perm[k]` and `perm[j]`.
   P-value formula: `p = (ge + 1) / (B + 1)` with `B = 10,000` and tie tolerance `1.0e-12` (`stat >= obs - 1.0e-12`).

## 4. Locked Hypotheses

### H1-30 — Exhaustive `S_7 / PSL(2,7)` Algebraic Partition
1. Enumerating all `5,040` permutations of `{1..7}` inside native Sounio produces `|Aut(Fano)| = 168`, exactly `30` distinct 7-line `PG(2,2)` Steiner triple systems (every pair `{u, v}` covered by exactly `1` line, every orbit has multiplicity `168`).
2. Orbit `o_cd = 0` matches `oct_basis_assoc_sq == 0` with `0` mismatches.
3. Exactly one distinct orbit `o_csv` (`!= o_cd`) matches the `fano` column across all `105` rows (`35 x 3` tables) with `0` mismatches and `0` shared lines with `o_cd`.

### H2a-30 — `faers_drugbank.csv` Temporal Ordering Asymmetry (`N = 35` valid rows)
Test statistic for orbit `o`: `diff_asym[o] = mean(asymmetry | non-Fano under o) - mean(asymmetry | Fano under o)`.
- **H2a-30-csv:** Under the CSV's cyclic orbit `o_csv`, `diff_asym[o_csv] > 0` and one-sided `perm_p_csv < 0.05` (`B = 10,000`, `seed = 20270103`).
- **H2a-30-fwer:** Westfall-Young max-T over all 30 orbits `T_max = max_{o=0..29} diff_asym[o]` achieves family-wise `fwer_p < 0.05` (`B = 10,000`, `seed = 20270103`).

### H2b-30 — `faers_drugbank.csv` Adverse-Event Case Burden (`85,042` cases, `N = 35`)
Test statistic for orbit `o`: `diff_cases[o] = mean(cases | non-Fano under o) - mean(cases | Fano under o)`.
- **H2b-30-csv:** Under `o_csv`, `diff_cases[o_csv] > 0` and one-sided `perm_p_csv < 0.05` (`B = 10,000`, `seed = 20270104`).
- **H2b-30-fwer:** `T_max = max_{o=0..29} diff_cases[o]` achieves family-wise `fwer_p < 0.05` (`B = 10,000`, `seed = 20270104`).

### H2c-30 — `faers_expanded.csv` Replication (Secondary Multi-Orbit Audit)
Using identical Westfall-Young max-T over all 30 orbits on `data/faers_expanded.csv`:
- **Asymmetry** (`temporal > 0 && asymmetry >= 0.0`, `seed = 20270105`, `B = 10,000`).
- **Cases** (`N = 35`, `seed = 20270106`, `B = 10,000`).
All sub-hypotheses will be reported honestly (`CONFIRMED` or `FALSIFIED`) without modifying this protocol.
