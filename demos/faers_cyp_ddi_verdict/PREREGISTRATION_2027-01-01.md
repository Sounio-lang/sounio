# Pre-Registration — Real Human FDA `FAERS` + `DrugBank` CYP450 Polypharmacy & Tacrolimus/CYP3A4 DDI Verdict (`2027-01-01`)

- **Author:** Demetrios Chiuratto Agourakis (`<demetrios@agourakis.med.br>`)
- **Studies:** `Study 1515` (Discovery / Baseline — `faers_168_results.csv` + `cyp_drug_mapping.csv`) & `Study 1616` (Locked Blind Held-Out — `faers_drugbank.csv`, `faers_expanded.csv`, `faers_concomitants.csv`, `faers_demographics.csv`)
- **Protocol Status:** FROZEN and hashed into `protocol.sha256` **before** reading, parsing, or evaluating any held-out file (`faers_drugbank.csv`, `faers_expanded.csv`, `faers_concomitants.csv`, `faers_demographics.csv`).

## 1. Explicit Prior-Exposure Disclosure (`FOUNDER_INTENT.md`)

`examples/oct_associator_ddi.sio` and commit `7f43863fcd` previously evaluated `data/faers_168_results.csv` alone (`35` single-cocktail CYP triples), recording a **null result (`p = 0.61, N = 23`)** on temporal ordering asymmetry. Accordingly:

- `data/faers_168_results.csv` (`Study 1515`) is explicitly classified as **Discovery / Baseline** (NOT blind).
- `data/faers_drugbank.csv`, `data/faers_expanded.csv`, `data/faers_concomitants.csv`, and `data/faers_demographics.csv` (`Study 1616`) were **not opened or queried beyond their header line and row 1–2 schema** prior to freezing this file into `protocol.sha256`.

## 2. Locked Datasets & SHA-256 Digests

| Split | Study ID | Path | Lines | SHA-256 |
| --- | --- | --- | ---: | --- |
| Baseline | `1515` | `data/cyp_drug_mapping.csv` | 40 | `38dccf744557df669beb005e3f80a42c84a3ad15cf37ffdace54efdba613f1f6` |
| Baseline | `1515` | `data/faers_168_results.csv` | 36 | `42f5024241850bae62bab7470ae68e89e1a869d4b9ab87b2bb7b8e49cb8a423d` |
| Held-Out | `1616` | `data/faers_drugbank.csv` | 36 | `de19bb8538b1cac82ab78a5aac11f07a5aabda4c7740240a7fcb16f7aade7c95` |
| Held-Out | `1616` | `data/faers_expanded.csv` | 36 | `94bc1c5bb172529e553acec6904a44a938e47c4289e2b97d23a309a06649a131` |
| Held-Out | `1616` | `data/faers_concomitants.csv` | 36 | `7293e3f2e3ac1ce02ebd6116512305b8c98df4d6190e420f351f4b307489faba` |
| Held-Out | `1616` | `data/faers_demographics.csv` | 36 | `459ee6f2d2870f3d4c107f5df97e8fe4df93ce3917347a6128d23ce4102ac44d` |

## 3. Deterministic Intake & Fail-Closed Contract

1. Strip optional trailing `\r` (`0x0D`) byte on every CRLF line.
2. Require exact expected CSV headers and exactly `35` unordered CYP450 triple rows per FAERS table; refuse missing/empty/truncated/corrupted headers or unknown CYP names fail-closed (`FAERS_REFUSED_BAD_INPUT`, non-zero exit).
3. In `faers_demographics.csv`, refuse `-1` missing-age/sex/qualifier sentinels explicitly as missing (counted in `demog_missing_refused`, never averaged as `-1`).

## 4. Locked Hypotheses (`Study 1616`)

### H1 — Exact Fano-Plane `PG(2,2)` Octonion Associator Partition
Mapping `primary_cyp -> cyp_basis (1..7)` strictly from `data/cyp_drug_mapping.csv` (`CYP1A2=1, CYP2C9=2, CYP2C8=3, CYP2B6=4, CYP2C19=5, CYP2D6=6, CYP3A4=7`), every `{cyp_a, cyp_b, cyp_c}` triple across `faers_168_results.csv`, `faers_drugbank.csv`, and `faers_expanded.csv` (`105` rows total) satisfies exact integer Cayley-Dickson octonion associator norm squared:
- `||[e_a, e_b, e_c]||^2 == 0` iff `fano == True` (`7` triples per table).
- `||[e_a, e_b, e_c]||^2 == 4` iff `fano == False` (`28` triples per table).
- Zero mismatches (`fano_mismatch == 0`).

### H2 — Blind Multi-Drug Polypharmacy Test on `data/faers_drugbank.csv`
1. **H2a (Temporal Ordering Asymmetry):** Across all `faers_drugbank.csv` rows with `temporal > 0` and `asymmetry >= 0.0`, non-Fano CYP triads (`||assoc|| = 2`) have strictly greater mean `asymmetry` than Fano-line CYP triads (`||assoc|| = 0`), with one-sided permutation `perm_p < 0.05` (`B = 10,000` label shuffles, LCG `(seed * 1103515245 + 12345) & 2147483647`, initial `seed = 20270101`).
2. **H2b (Adverse-Event Case Burden):** Across all `35` `faers_drugbank.csv` rows, non-Fano CYP triads have strictly greater mean `cases` than Fano-line CYP triads, with one-sided permutation `perm_p < 0.05` (`B = 10,000`, LCG initial `seed = 20270102`).
3. Both sub-hypotheses will be reported with 100% honesty (`CONFIRMED` or `FALSIFIED`) without altering this protocol.

### H3 — Outward-Rounded Tacrolimus–Sirolimus CYP3A4 DDI PBox & Layer-3 `Sporos` Guardrail
Using literature parameters from `stdlib/darwin_pbpk/ddi/tacrolimus_sirolimus_ddi.sio` (exact integer ppm / ng/L):
- `F_base ∈ [200000, 300000]` ppm (`20%–30%`), `R_max ∈ [150000, 450000]` ppm (`15%–45%`), `K_i ∈ [2000, 8000]` ng/L (`2–8 ng/mL`).
- Supratherapeutic upper bioavailability cap: `cap_ppm = 410000` ppm (`41%`).
- Outward-rounded integer Fréchet composition (`d_lo = floor(r_lo * c / (k_hi + c))`, `d_hi = ceil(r_hi * c / (k_lo + c))`, `combo_lo = floor(f_lo * (1e6 + d_lo) / 1e6)`, `combo_hi = min(1e6, ceil(f_hi * (1e6 + d_hi) / 1e6))`) must:
  1. Strictly preserve/widen width (`combo_hi - combo_lo >= f_hi - f_lo`) when unclamped.
  2. Decay confidence (`(min(c1, c2) * 99) / 100 <= min(c1, c2)`).
  3. Authorize therapeutic Sirolimus `[S] = 12000` ng/L (`12 ng/mL`: `combo_hi = 407143 <= 410000` -> `AUTHORIZED`, `rc = 0`).
  4. Alert on high-inhibition `[S] = 40000` ng/L (`40 ng/mL`: `combo_hi = 428572 > 410000` -> `DDI_SUPRATHERAPEUTIC_ALERT`, `rc = 2`).
  5. Refuse forged under-estimated `claimed_combo_hi` (`rc = 1`).
