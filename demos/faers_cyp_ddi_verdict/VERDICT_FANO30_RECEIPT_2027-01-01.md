# Verdict Receipt — Exhaustive All-30 Fano-Plane Labelling Orbits (`S_7 / PSL(2,7)`) `FAERS` + `DrugBank` Audit (`2027-01-01`)

- **Pre-registration:** `PREREGISTRATION_FANO30_2027-01-01.md` (FROZEN before implementation and execution)
- **Frozen SHA-256 (`protocol_fano30.sha256`):** `a9350e20b6225a7a8bee86c240a3baac4adba2c505e9949ea2046fc0b350bdf5`
- **Oracle Twin:** `tests/oracles/faers_fano30_orbits_twin.cpp` (`FAERS_FANO30_TWIN_PASS orbits=30 o_csv=10 shared=0 ge_dba=9926 ge_dbc=10000 ge_expa=2982 ge_expc=9999 max_diff=4.7619e-07`)
- **Lean 4 Proof:** `formal/TacrolimusDDIExact.lean::faers_cyclic_vs_cd_fano_isomorphic_disjoint` (`[propext]` only, zero `sorry`, zero custom axioms)
- **V4 Atomic Study Records:** `study1919_fano30_disc.evd` (`30` verified `S_7 / PSL(2,7)` Fano orbits), `study2020_fano30_heldout.evd` (`70` held-out triples audited across all 30 orbits)

## 1. Measured Results

| Hypothesis / Metric | Measured Result | Verdict |
| --- | --- | --- |
| **H1-30 (`S_7 / PSL(2,7)` Partition)** | `perms=5040`, `aut=168`, `orbits=30`, `steiner_ok=30` (every orbit has multiplicity `168`), `o_cd=0`, `o_csv=10` (`csv_rep=1,2,4,3,7,5,6`), `shared_lines=0`, `0` mismatches across all `105` rows | **CONFIRMED** |
| **H2a-30 (`faers_drugbank.csv` Asymmetry, `N=35`)** | `o_cd`: `diff=0.011650`, `p=0.477952`; `o_csv`: `diff=0.023668`, `p=0.352165`; best orbit `o=11`: `max_diff=0.062293`, `ge_max30=9926/10000`, **`fwer_p=0.992601`** | **FALSIFIED** |
| **H2b-30 (`faers_drugbank.csv` Cases, `85,042` total, `N=35`)** | `o_cd`: `diff=-150.107143`, `p=0.595640`; `o_csv`: `diff=-155.464286`, `p=0.614039`; best orbit `o=13`: `max_diff=392.928571`, `ge_max30=10000/10000`, **`fwer_p=1.000000`** | **FALSIFIED** |
| **H2c-30 (`faers_expanded.csv` Asymmetry, `N=27`)** | `o_cd`: `diff=0.296490`, `p=0.087991`; `o_csv`: `diff=-0.177724`, `p=0.783622`; best orbit `o=29`: `max_diff=0.435318`, `ge_max30=2982/10000`, **`fwer_p=0.298270`** | **FALSIFIED** |
| **H2c-30 (`faers_expanded.csv` Cases, `4,611` total, `N=35`)** | `o_cd`: `diff=-32.821429`, `p=0.675332`; `o_csv`: `diff=-19.071429`, `p=0.613039`; best orbit `o=12`: `max_diff=80.928571`, `ge_max30=9999/10000`, **`fwer_p=0.999900`** | **FALSIFIED** |

## 2. Scientific Conclusion

Exhaustively testing **every one of the 30 inequivalent Fano-plane labellings** (`|S_7| / |PSL(2,7)| = 5040 / 168 = 30`) eliminates CYP-to-octonion basis-assignment researcher degrees of freedom completely:

1. **Exact geometric reconciliation:** `data/faers_*.csv` uses orbit `o_csv = 10` (`rep = [1,2,4,3,7,5,6]`), an isomorphic `PG(2,2)` Steiner triple system sharing **0 of 7 lines** with `stdlib/algebra/octonion.sio`'s Cayley-Dickson XOR orbit `o_cd = 0` (`14` symmetric differences per `35`-triple table, explaining Wave 2's `mismatch = 42`).
2. **Definitive null across all 30 orbits:** Neither the Cayley-Dickson labelling, nor the CSV's own cyclic labelling, nor the best-fitting orbit among all 30 survives Westfall-Young max-T family-wise error control on `faers_drugbank.csv` (`85,042` cases) or `faers_expanded.csv` (`4,611` cases). Notice also that `faers_expanded.csv` (`n_valid=27`) gives `o_cd` `p=0.087991` unadjusted vs `fwer_p=0.298270` adjusted — confirming why pre-registered 30-orbit FWER control is essential to prevent basis-assignment cherry-picking.
