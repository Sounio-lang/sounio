Fixed four pharmacometric/biomaterials defects across `stdlib/darwin_pbpk` and
`stdlib/pbpk`:

1. **Exact `rb_ratio` mass conservation in `tsit5_pbpk14.sio`**: `pbpk_ode` now uses
   the identical whole-blood mass flux `Q_i * (C_blood - C_tissue * rb_ratio / Kp_i)`
   in both `d_tissue` (`+flux / V_tissue`) and `d_blood` (`-flux / V_blood`),
   eliminating the +64.76% spurious mass drift observed at `t=168h, CL=0, rb_ratio=0.58`
   (`8.238195 mg` -> `5.000000 mg`, relative error `< 1e-11`). Also aligned
   `solve_pbpk14`'s rejection guard (`nreject > 10000`) with sibling tight-tolerance
   integrators and added `tests/stdlib/darwin_pbpk/test_rb_ratio_mass_conservation.sio`.
2. **Cypher stent dose 1000x unit fix in `stdlib/pbpk/rapamycin_params.sio` and
   `stdlib/pbpk/stent_release.sio`**: corrected `rap_stent_dose_mg()` from
   `0.000392` (`0.392 ug`) to `0.392 ± 0.020 mg` (`392 ug`), removed the
   compensating 1000x factor in `c_wall_ug_per_g` (`1.5 ± 0.3 g` tissue mass),
   normalized the 30-day cumulative AUC in `rapamycin_stent_clinical.sio` to daily
   24h AUC for `assess_auc`, and updated `rapamycin_sprint1_gate.sio` /
   `rapamycin_sprint2_gate.sio`.
3. **`des_sirolimus.sio` summary alignment**: replaced the stale bottom summary
   claim (`CL_hepatic` dominates) so it matches `TEST 4`'s GUM variance shares
   (`K_H` release rate dominates `CL_hepatic`).
4. **`pbpk28_rapamycin_clinical.sio` syntax fix**: changed `[str; 8]` to
   `[string; 8]` for `bar_lbls` so `souc check` and execution pass on both
   Madaros and `lean_single`.
