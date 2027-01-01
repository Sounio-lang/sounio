# Verdict Receipt — Real Human FDA `FAERS` + `DrugBank` CYP450 & Tacrolimus/Sirolimus DDI (`2027-01-01`)

- **Pre-registration:** `PREREGISTRATION_2027-01-01.md` (FROZEN before held-out execution)
- **Frozen SHA-256 (`protocol.sha256`):** `3acd8bcc314285b5aeaabb77aa03d8537ccb7090891ff0c1a0c71a05a942b295`
- **Oracle Twin:** `tests/oracles/faers_cyp_ddi_verdict_twin.cpp` (`FAERS_TWIN_PASS cases_db=85042 ge_a=2896 ge_c=6015 max_diff=2.85714e-07`)
- **V4 Atomic Study Records:** `study1515_faers_disc.evd` (`35` baseline triples), `study1616_faers_heldout.evd` (`70` held-out DrugBank + Expanded triples)

## 1. Measured Results

| Check | Result | Verdict |
| --- | --- | --- |
| **H1 (Fano Partition vs Cayley-Dickson)** | `rows=105`, `fano_per_table=7,7,7`, **`mismatch=42`** (`14/35` per table) | **FALSIFIED** |
| **H2a (DrugBank Asymmetry, `N=35`)** | `mean_nf=0.171025`, `mean_f=0.147357`, `diff=+0.023668`, `ge=2896/10000`, `perm_p=0.289671` | **FALSIFIED** |
| **H2b (DrugBank Cases, `85,042` total)** | `mean_nf=2398.68`, `mean_f=2554.14`, `diff=-155.46`, `ge=6015/10000`, `perm_p=0.601540` | **FALSIFIED** |
| **Demographics Missingness Audit** | `demog_rep=4611`, `conc_rep=4611`, `demog_miss_refused=3` (`-1` sentinels refused) | **VERIFIED** |
| **H3 (`Tacrolimus + Sirolimus` PBox)** | `[S]=6 ng/mL`: `212,857..401,250 <= 410,000` (`AUTHORIZED`, `rc=0`); `[S]=12 ng/mL`: `218,000..415,715 > 410,000` (`ALERT`, `rc=2`); `[S]=40 ng/mL`: `225,000..428,572 > 410,000` (`ALERT`, `rc=2`) | **PROVED** (width/decay/alert sound; note `[S]=12` exceeded `410,000` under worst-case `K_i=2 ng/mL`, correcting the pre-reg arithmetic estimate of `407,143` openly) |

## 2. Scientific Discovery From `H1` (`mismatch=42`)

`data/faers_*.csv` labels the **cyclic** $\text{PG}(2,2)$ Fano lines `{(1,2,4), (1,3,7), (1,5,6), (2,3,5), (2,6,7), (3,4,6), (4,5,7)}`, which are a valid isomorphic projective plane **completely disjoint** from the standard Cayley-Dickson XOR Fano lines `{(1,2,3), (1,4,5), (1,6,7), (2,4,6), (2,5,7), (3,4,7), (3,5,6)}` (`i ^ j ^ k == 0`) implemented in `stdlib/algebra/octonion.sio`. Neither labelling yielded a statistically significant non-associative effect on DrugBank ordering asymmetry or adverse-event case burden — consistent with the previously disclosed `faers_168_results.csv` null (`p = 0.61`).
