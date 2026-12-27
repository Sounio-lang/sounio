Fixed compilation, import, solver-tolerance, and cross-engine issues uncovered during the full silicon audit of `stdlib/darwin_pbpk/validation/*.sio`:

1. **`pbpk28_sobol_pce.sio` + `epistemic::sobol` + `epistemic::pce`**:
   - Added `saltelli_run_eff` (with `with Mut, Div, Panic` callback support) in `stdlib/epistemic/sobol.sio` and wired `pbpk28_sobol_pce.sio` to it, resolving Madaros `error[E009]` effect-row mismatch on `sobol_model_pbpk28` / `sobol_model_semaglutide`.
   - Replaced 8-tuple returns in `gauss_hermite_nodes()` and `gauss_legendre_nodes()` in `stdlib/epistemic/pce.sio` with `[f64; 8]` arrays, fixing `lean_single` `tuple index out of bounds` errors while preserving bit-exact results on Madaros.
2. **`haloperidol_pgx_gate.sio`**: moved `haloperidol_d2_params` import from `darwin_pbpk::drugs::haloperidol` to its defining module `darwin_pbpk::pd::d2_occupancy`, resolving Madaros `error[E-NOT-IMPORTED]`.
3. **`tacrolimus_oral_pbpk.sio`**: switched `tco_simulate` from `default_ode_config()` (`atol=1e-4`) to `tight_ode_config()` (`rtol=1e-6, atol=1e-10`) for stiff `rb_ratio=15.0` tail-phase brain/blood accuracy (`-3.448775` -> `0.006442`, `GMFE=4.01 -> 2.97 <= 3.0`, 8/8 tests passing) and returned non-zero exit code when any test fails.
4. **`metrics.sio`**: changed mutated loop counters (`n_f64`, `count_f64`, `total_f64`, `final_count_2fold`, `final_count_1_5fold`) from `let` to `var`, resolving all 9 Madaros `error[E003]` errors and fixing the shadowed-binding bug in `update_validation_stats`.
