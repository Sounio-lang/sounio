# Verdict Receipt: 239-Day Double-Blind Antidepressant Tapering & Relapse (`Studies 909 / 1010`)

Full phase table and `ESTABLISHED` / `NOT ESTABLISHED` boundaries are recorded in [`README.md`](README.md).

- **Pre-registration:** [`PREREGISTRATION_2026-12-31.md`](PREREGISTRATION_2026-12-31.md) (`protocol.sha256`: `f6686314e844c5a34f2fc02c860bb0049c01cba7f3791300e39eb896bf1bbdc1`)
- **Dataset:** `data/external/ESMdata.zip` (`465ae9862f6d8a1d10ff322dfc1a88a87b422988501555d9cbedd85fdb535c5f`), `ESMdata/ESMdata.csv` (`351,002` B, `8e9e6f46330859d20a13f8a58542de483f5766c75001a99066ac8ce5e114f6cd`)
- **Measured `E1`:** `ar2_nz=0/1454` (exact `0`, **CONFIRMED**), `rev_ok=1454/1454` (exact oddness, **CONFIRMED**), `eval_nz=757/897 (84.39%)` (`> 90%` threshold **DISCONFIRMED**)
- **Measured `E2a_amp` (locked `Study 1010`):** **CONFIRMED** — `Phase 2` `2744.02` -> `Phase 4` `4870.95` (`+77.5%`) -> `Phase 5` `5583.06` (`+103.5%`)
- **Measured `E2a_rho` / `E2b`:** `mean_rho`: `0.5042 -> 0.4398 -> 0.4694`; `chirality`: `239.83 -> 346.78 -> 411.64 -> 428.84`; `orc_kappa` dip during active taper `Phase 3: 0.8597 ± 0.0465`
- **Measured `E3` (C++23 twin & `Dd64`):** `ESM_TWIN_PASS rows=1476 na_refused=4 phases=5 cert_exact=1/1 max_diff=4.957e-11 tol=1.000e-09`, `DD64_MAX_DRIFT=0.0000000000`, `box_clamped=0`
- **Measured `E4`:** `34/34` 5-way SCG cases in `scripts/ci/madaros_emit_scg_4way_gate.sh`
- **Measured `E5` (`CERT_ESM_RELAPSE` + Federation):** `row=1010 ph=5` `assoc_sq=8120160000` (`noise_sq=126877500`), `V4_909=557`, `V4_1010=897`, `GRAND_FEDERATION_OK cohorts=10 specialties=5 total_humans=1209`.
