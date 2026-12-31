# Verdict Receipt: Haberman 5-Year Breast Cancer Survival (`N = 306`, Studies `707/808`)

Full metrics and `ESTABLISHED` / `NOT ESTABLISHED` scope are recorded in [`README.md`](README.md).

- **Pre-registration:** [`PREREGISTRATION_2026-12-31.md`](PREREGISTRATION_2026-12-31.md) (`protocol.sha256`: `0559550d14ef8543bf44733f193a895a93a2ae7f49267b57c483a35ece773f26`)
- **`H1` (`Err_decided < Err_naive` on locked `Study 808`):** **CONFIRMED** — `29/122 (23.77%) < 43/153 (28.10%)`, `31` abstentions catching `14/43` naive errors, `0` straddles, `V4_707=222 V4_808=238 V4_808P=20`.
- **`H2` (C++23 twin):** `HABERMAN_TWIN_PASS rows=153 max_diff=4.957e-11 tol=1.000e-09`.
- **`H3` (5-way SCG gates):** `haberman_receptor_cal` == `'typed num'`, `haberman_unmeasured_her2` == Madaros `E314` / SCG `'refused E230'` (`30/30` in `madaros_emit_scg_4way_gate.sh`).
- **`H4` (4-specialty federation):** `GRAND_FEDERATION_OK cohorts=8 specialties=4 total_humans=1208`.
