<!-- docs:meta
topic_id: repo.docs.compiler.known-limitations
authority: repo_only
audience: contributors
last_validated: 2026-10-06
validated_by: claude
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.compiler.known-limitations
-->

# Known Limitations — open-item ledger

This file is a **ledger of open defects** in the Sounio language
implementation. One entry per open item; each entry names the engine it
applies to, a reproduction, the gate or ratchet that pins the current
behaviour, and the rung of the closure program (`KL-N`) that owns it. When a
rung closes an item its row is deleted here and its reproduction moves to
`tests/run-pass/` or `tests/compile-fail/` under a named gate.

Rewritten as a ledger on 2026-09-11 (KL-0) against `origin/main` `3868c1805`.
What was here before — the closed-item narrative, D1–D6, G1, A8/A14, the
Hessian and zero-event histories, the f128 ladder log — is archived verbatim
in `docs/audit/KNOWN_LIMITATIONS_HISTORY_2026-09.md`. Maturity tiers moved to
`docs/compiler/MATURITY.md` (registry-reconciled; the token gates read that
file now). The bootstrap-seed policy and the #1494 record moved to
`docs/compiler/BOOTSTRAP_SEED.md`.

Conventions. **Engine** is `madaros` (default, `bin/madaros-linux-x86_64`
built from `self-hosted/compiler/main.sio`), `lean_single` (seed,
`self-hosted/compiler/lean_single.sio`, `SOUNIO_SOUC_ENGINE=lean_single`) or
`both`. An unqualified claim anywhere in the tree must hold for both. A row
whose pin is `none` has no executable pin yet; the owning rung adds one before
it fixes anything. Line numbers are as measured at `3868c1805`.

## Rung map

| Rung | Scope | Engine |
|---|---|---|
| KL-9 | seed: #1494 imported-module typecheck errors non-fatal | lean_single |
| KL-11 | #1792 first-order / variance across user calls (pow FO closed; f64-returning helpers with any body closed by tangent clones, first and second order, also through function-typed parameters, 2026-11-15) | madaros |
| KL-14 | FFI: 14a–14d3 CLOSED | madaros |
| KL-15 | `f256` surface (15a softfloat add/sub partial), `Knowledge<f128>`/GUM | madaros |
| KL-16 | Hessian Tier-4 (16a–16f CLOSED; residual H-multi/non-H00 if/a64 atan2) | lean_single |
| KL-20 | enum variants with payloads: Madaros CLOSED for non-generic enums (tagged cells, 2026-10-30); generic enums do not parse; lean_single unchanged | lean_single (+ generic enums) |
| KL-21 | user fns named like compiler builtins: `pub` residual on Madaros; seed hijacks or rejects | both |
| KL-22 | Madaros x86-64 `tan(x)` for `|x| >= 2^50` returns NaN (no Payne-Hanek reduction); atan, atan2, asin, acos, tanh, ln are total | madaros |
| KL-18 | `Hyper<…>` CPU values: Madaros fail-closed; lean_single prints a wrong value (seed) | both |
| KL-17 | #2773 same-named items across modules: fns resolved per module on both engines; differing same-named structs refused instead of kept apart | both (types) |

## Ledger



### KL-9 — seed: #1494 imported-module typecheck errors

- **`f128` greenwash on lean_single — CLOSED (KL-9 partial, 2026-09-12; #2387).**
  `f128` lowers as real binary128 (kind 13, libgcc `__*tf*`); the probe
  `examples/numerics/f128_is_f64_probe.sio` reports 113 halvings. `f256` has no
  lowering and is refused fail-closed (`tc_wide_float_refused`) instead of being
  lowered as f64 via the lowercase-unknown-type rule.
  Pins: `scripts/ci/language_gap_ratchet_gate.sh` (`f128 halvings on lean_single`,
  `f256 refused by lean_single`);
  witness: `tests/compile-fail/f256_refused_on_lean_single.sio`.
- **Imported-module typecheck errors are non-fatal (#1494).** Engine:
  `lean_single`. `CONVERGENCE FIX` block stubs an imported fn only above 10
  errors; below that the partial codegen ships. The current build tolerates
  three such errors (`lower.sio`, `imports.sio`, `opt_cleanup.sio`). Record and
  options: `docs/compiler/BOOTSTRAP_SEED.md`. Pin: none (the build log carries
  the errors inline). Closing this needs an explicit policy choice among the
  three options in that doc — not a silent threshold tweak.
- Any further seed change re-runs the 2-stage bootstrap,
  `canonical_compiler_gate.sh`, `verify_lean_seed.sh` + `SeedReceipt.json`,
  `engine_parity_gate.sh`, and rebuilds Madaros from the new seed.


### KL-11 — #1792: first-order channels do not cross user calls

- **Closed for `f64`-returning helpers with any body (tangent clones,
  2026-11-15).** A function with an `f64` return and `f64`, `Knowledge`,
  integer or bool parameters (at most 15, no receiver, no epistemic query in
  its body) is called from an `Epistemic` function through a clone,
  `<name>__fotan`. The clone writes the run-time Jacobian row `∂f/∂p_k`, plus
  the variance of measurements made inside the call, to a hidden caller-owned
  out-array. The caller applies the chain rule on its own channels
  (`TgNode`, `tg_lower_call`, `tg_call_variance` in `self-hosted/ir/lower.sio`).
  `var` reassignment, loops, early `return`, recursion, nested helper calls,
  measurements inside the call and imported callees all carry the channel,
  and correlation with the caller's other uses of the same input is kept.
  Pin: `tests/run-pass/gum_fo_tangent_clone_calls.sio`, which checks nine
  values against `tests/oracles/gum_fo_tangent_clone_calls.cpp` at 1e-12.
  Struct parameters (by value or by reference) and methods (`self`,
  `self: &T`) carry one tangent per scalar `f64` field. The argument has to
  name a local (`p`, `&p`); pin:
  `tests/run-pass/gum_fo_tangent_clone_structs.sio`.
  Struct returns (`fn f(..) -> S`, scalar `f64` fields of `S` read after a
  `let r = f(..)`: the clone writes one Jacobian row per field, the caller
  chain-rules each) and nested struct fields (`p.pos.x`, `self.pos.x`, depth
  up to 3, at most 32 tangents) are covered too; pin:
  `tests/run-pass/gum_fo_tangent_clone_struct_returns.sio`. A struct return
  needs every return to be a struct literal or a local and no field
  assignment or `var` struct in the body.
  Second order is closed the same way (2026-11-15, hyper-dual clones). A
  function that calls `hessian_of` or `second_order_mean` calls such a helper
  through `<name>__fotan2`: the helper lowered with second order on, writing
  the Hessian of its result over its tangents after the gradient row. The
  caller applies `H = sum_k J_k H(a_k) + sum_kl Hf_kl g_k g_l^T`. Loops,
  reassigned `var`s, early returns, recursion, mixed partials between two
  measured inputs, composed arguments, struct and `self` tangents and
  correlation with the caller's other uses of the input are exact (pins:
  `tests/run-pass/gum_fo_tangent_clone_second_order_on.sio`,
  `tests/run-pass/gum_so_hyperdual_clones.sio`, oracle
  `tests/oracles/gum_so_hyperdual_clones.cpp`, 1e-10 relative).
  Wide second order (2026-11-15). The second-order tables cover all 32
  channels (528 Hessian slots, column-major upper triangle, so a row of
  `n` channels is the prefix of a wider one), 128 bound locals carry Hessian
  rows, and the declared correlation matrix is 32 x 32 (it was 8 x 8, so a
  `correlate` between channels above 7 was dropped). `hessian_of(r, j, k)`
  accepts `j`, `k` below 32. A call with nine and with twelve tangents
  returns its exact Hessian (`nine_h*`, `twelve_h*` in
  `tests/run-pass/gum_so_hyperdual_clones.sio`, replacing the NaN that
  `nine_tangents_nan` pinned), and 32 measured quantities in one expression
  carry exactly (`tests/run-pass/gum_so_32_channels.sio`, oracle
  `tests/oracles/gum_so_32_channels.cpp`). A callee takes up to 32 tangents
  (it was 24).
  A measurement made inside a second-order callee is exact. Its channels sit
  above the tangents, so the Hessian over the tangents is unchanged; the clone
  also writes the internal curvature term `sum_m H_mm sigma_m^2` in one extra
  out slot, and the caller adds it as a curvature-only channel (no
  sensitivity, sigma^2 = 1, `H_dd` = the term). `second_order_mean` reads
  `1/2 H_dd`, and a later call's chain rule carries it on, including where the
  callee is stationary in its measurement (internal variance 0, all of the
  contribution curvature) and where the callee calls a drawing callee (pins
  `draw1_*`, `draw2_*`, `draw3_*` in `gum_so_hyperdual_clones.sio`).
  `hessian_of(f(x), j, k)` and `second_order_mean(f(x))` whose call occurs
  only inside the query emit the clone call inside the query lowering, for an
  IO callee as well: a query argument is evaluated once, like any call
  argument, and `second_order_mean` now lowers its value before the walk so
  the walk reuses that call (the side effect happens exactly once and the
  value is exact; pin `io_query_only_*`).
  A `var` declared before the first `measure` (#3547) gets its private
  sensitivity, Hessian and variance slots as soon as a channel exists in the
  block it was declared in, so a loop-carried update, a nested loop and a
  branch through it are exact (pins `late_loop_*`, `late_nested_*`,
  `late_branch_*` in `gum_so_hyperdual_clones.sio`). Before, variance_of read
  19.71 where the value is 59.13 and the Hessian read 0.
  A `correlate` between two quantities measured inside a callee is carried
  exactly, at first and second order (2026-11-15). A callee containing
  `correlate` is no longer kept out of the clone registry; `tg_store_row`
  adds the cross terms `2 J_i J_j rho_ij sigma_i sigma_j` to the internal
  variance and `2 H_ij rho_ij sigma_i sigma_j` to the curvature term (whose
  half is the mean term), for each internal pair with a declared correlation,
  so the clone is no longer skipped and the callee's own uncertainty no longer
  reads 0 or short when the argument is certain. Pins `corr_*` in
  `tests/run-pass/gum_so_hyperdual_clones.sio` (oracle
  `tests/oracles/gum_so_hyperdual_clones.cpp`, 1e-10 relative): uncertain and
  certain argument, first-order-only and second-order queries, positive and
  negative rho, and a callee that calls the correlating callee. A
  `correlate` with an operand that is not `<measure local>.value` (a
  parameter, a value derived from one), here or in a cloned callee, is refused
  with the same diagnostic (pin
  `tests/compile-fail/gum_refuse_correlate_param_in_callee.sio`); before it was
  dropped without a diagnostic.
  A call with no tangent clone to a function that can draw a measurement,
  directly or through what it calls, is refused when its result reaches a
  query, whatever its arguments (`tg_unreg_draws_call`, and `tg_unreg_reach`
  for a cloned callee that calls such a function; pin
  `tests/compile-fail/gum_refuse_unregistered_drawing_callee.sio`). The scan
  follows method calls (a call site resolves the impl method through the
  receiver type; inside a body, by the method's short name, over every impl
  method of that name) and `Type::f` paths, and treats a call through a
  parameter, a non-closure local or a computed callee as able to draw unless
  the function is a HOF the specialisation resolves (pins
  `gum_refuse_unregistered_drawing_{method,fnptr,closure}.sio`;
  `tests/run-pass/gum_method_no_measure_exact.sio` keeps a method without a
  measure exact). Before,
  a callee that asks for an uncertainty and measures inside itself, called with
  certain arguments, read variance 0.
  Struct returns that hold a struct field (`Site { pos: Vec3, e: f64 }`, read
  as `r.pos.x`), and struct results used without a `let` (`f(x).energy`,
  `f(x).pos.x`, `g(f(x))` with `g` taking the struct by value), are exact too:
  the call is recorded in the value path and each field row is chain-ruled
  where the field-access walk reads it. With second order on, a struct return
  goes through a hyper-dual clone with one Hessian block and one internal
  curvature term per output field (up to 32 tangents; a measurement inside
  the call adds its curvature as a curvature-only channel per field, and a
  `correlate` between two such measurements is exported with them), so
  `hessian_of(r.energy, j, k)` and `second_order_mean(r.energy)` are exact. Pin:
  `tests/run-pass/gum_fo_tangent_clone_struct_returns2.sio`, oracle
  `tests/oracles/gum_fo_tangent_clone_struct_returns2.cpp` (1e-12 first order,
  1e-10 second order).
  A measurement made inside a struct-returning call that feeds two output
  fields keeps their covariance: the clone exports each internal measurement
  once (its sigma^2 and one sensitivity per field) and the caller makes one
  shared channel for it (`Var(p.u - p.w)` for `u = eps*m`, `w = m` reads
  `m^2 ue^2 + (eps-1)^2 um^2`). A struct return with more than four such
  measurements is refused at compile time
  (`tests/compile-fail/gum_refuse_struct_return_internal_cap.sio`).
  The struct rows are second-order exact with up to 32 tangents and 32
  channels (a row is `nf + 1` slots, then at second order the Hessian over the
  tangents in the 528-slot layout and the row's internal curvature term), also
  when the callee measures inside itself: each internal measurement is one
  shared channel across the fields, each field's internal curvature a
  curvature-only channel, and a `correlate` between two internal measurements
  is exported with them (pin `tests/run-pass/gum_so_struct_return_internal.sio`,
  oracle `tests/oracles/gum_so_struct_return_internal.cpp`, 1e-10 relative).
  A call to a higher-order helper whose function argument the specialisation
  resolves carries the callee's own measurements (pin
  `tests/run-pass/gum_fo_hof_drawing_fnptr_exact.sio`); one it cannot resolve
  (a function chosen at run time, a closure) and that can draw is refused (pins
  `tests/compile-fail/gum_refuse_unregistered_drawing_{fnptr,closure}.sio`).
  Higher-order calls are closed the same way (2026-11-15). A function with
  function-typed parameters (`fn apply1(f: fn(f64) -> f64 with Mut, Div, x:
  f64) -> f64`) is cloned once per tuple of function arguments,
  `apply1__fotan_dbl_s<n>` (and `__fotan2_..` with second order on): inside
  the clone `f(x)` is a direct call to `dbl`, which goes through its own
  clone, so the chain rule nests. The argument is resolved at compile time: a
  named function, a `let` alias of one, or a function parameter of an
  enclosing specialised clone (forwarding through any depth). Two function
  parameters, a loop calling the parameter, one HOF at several call sites
  with different functions, binary function arguments, the product and
  quotient rules over such a call, `variance_of`, `covariance_of` and
  `hessian_of` with the call written inside the query, and correlation with
  the caller's other uses of the input are exact (pin:
  `tests/run-pass/gum_fo_tangent_clone_hof.sio`, oracle
  `tests/oracles/gum_fo_tangent_clone_hof.cpp`, 1e-12 first order, 1e-10
  second order). A function argument that is only known at run time (chosen
  by an `if`) cannot be specialised and the query is refused at compile time
  (pin: `tests/compile-fail/gum_refuse_uncovered_call_zero.sio`).
  A query whose answer depends on a call the compiler cannot differentiate is
  refused at compile time rather than answered 0 (see the refusal entry
  below).
  A query is refused at compile time, never answered 0 or short, when it reads
  a measured quantity beyond the 32-slot channel table (pin
  `tests/compile-fail/gum_refuse_uncovered_hessian.sio`; before, the 33rd
  quantity's variance and curvature were silently left out), when it reads a
  `var` declared before the first `measure` whose loop-carried update could
  not be given slots because the first `measure` sat in a nested block (pin
  `tests/compile-fail/gum_refuse_late_var_nested_measure.sio`), and, as
  before, when it reaches a call the compiler cannot differentiate (pin
  `tests/compile-fail/gum_refuse_uncovered_call_zero.sio`).
- **Narrowed (#1706, 2026-10-13).** A call to a *pure helper* (an `f64`
  return, or a struct return when a field of the call is read; `f64`, integer
  or bool parameters, struct parameters by value or by reference whose
  argument names a struct local (`p`, `&p`), plus an optional `self`; no effect beyond
  Div/Panic/Epistemic/Mut; body = `let`s with re-lower-safe right-hand sides
  plus a tail; no loop/match/closure) carries first-order channels: the
  variance lowering re-lowers the helper's body inline in the caller with each
  parameter bound to its argument's value, variance and sensitivities
  (`fo_inline_call_variance_ex` in `self-hosted/ir/lower.sio`). Methods of a
  struct local bind `self` to the receiver (`pk.clearance(eta)` reads `pk.cl0`'s
  field variance); `make(x).cl0` is projected out of the helper's tail struct
  literal. An `if` whose condition is decided at run time merges the two arms'
  variance and sensitivities on that condition (`lower_if_variance_runtime_ref`):
  the result follows the arm actually taken, where the rule it replaces picked
  the then-arm at compile time -- also outside helpers
  (`let y = if n < 0.5 { x } else { 2.0 * x }`). Recursion is unrolled through
  that merge, up to 8 nested inline levels and 96 inlines per outermost call
  site. A struct parameter is bound, like `self`, to the caller's local, so
  its fields keep their variance (`twice(p)`, `twice_ref(&p)`, `p.prod()` with
  no f64 parameter at all). With second order on (a function that calls
  `hessian_of`), the re-lowering carries each argument's Hessian row too, so
  `sensitivity_of(sq(x), 0)` = 2x and `hessian_of(sq(x), 0, 0)` = 2 across the
  call (`kl16c_fo_across_user_fn` now runs on both engines; Madaros read 0.0).
  Witnesses passing on Madaros: every
  `madaros_gum_fo_*` in tests/run-pass (madaros_gum_fo_knowledge_ops, in
  tests/known_failures/, is refused by E245 -- Knowledge (x) Knowledge has no
  Madaros lowering),
  `gum_fo_across_call`, `fo_call_boundary_arity3`, `gum_fo_arity3_boundary`,
  `gum_fo_inline_helper_1706`, `gum_fo_runtime_if_1706` and
  `gum_fo_struct_helpers_1706` (values against C++ oracles). A linear recurrence `if n < 1 { x } else { self(x, n - 1) + x }` carries the channel without unrolling (pin `tests/run-pass/gum_fo_recur_linear.sio`, measured n0 0.090000, n3 1.440000, n12 15.210000, nneg 0.090000). a geometric recurrence `if n < 1 { x } else { 2.0 * self(x, n - 1) }` carries 2^n without unrolling (pin `tests/run-pass/gum_fo_recur_scale.sio`, measured s0 0.090000, s3 5.760000, s12 1509949.440000, sneg 0.090000). a two-channel recurrence `if n < 1 { x } else { self(x, y, n - 1) + y }` carries x + n*y without unrolling (pin `tests/run-pass/gum_fo_recur_mix.sio`, measured m0 0.090000, m3 0.180000, m12 1.530000, mneg 0.090000). the same 2^n written as `self(x, n - 1) + self(x, n - 1)` carries the channel without unrolling (pin `tests/run-pass/gum_fo_recur_twin.sio`, measured t0 0.090000, t1 0.360000, t2 1.440000, t3 5.760000, t12 1509949.440000). the factor is the literal in the body, not only 2 (pin `tests/run-pass/gum_fo_recur_coef.sio`, measured g0 0.090000, g2 7.290000, g12 25418658283.290001). a product recurrence `if n < 1 { x } else { y * self(x, y, n - 1) }` carries x*y^n and both derivatives without unrolling (pin `tests/run-pass/gum_fo_recur_ymul.sio`, measured y0 0.090000, y1 0.610000, y2 5.440000, y12 152504893.440000). a same-channel product `if n < 1 { x } else { x * self(x, n - 1) }` carries (n+1) x^n without unrolling (pin `tests/run-pass/gum_fo_recur_xmul.sio`, measured p0 0.090000, p1 9.000000, p2 506.250000, p12 906586647033691392.000000). an affine recurrence `if n < 1 { x } else { c * self(x, n - 1) + x }` carries the factor (c^(n+1)-1)/(c-1) without unrolling, and n+1 when c is 1 (pin `tests/run-pass/gum_fo_recur_affine.sio`, measured a0 0.090000, a1 0.810000, a2 4.410000, a12 6038323.290000, and c=3 at n=2 is 15.210000). a sum of k identical calls carries k^n (pin `tests/run-pass/gum_fo_recur_ksum.sio`, measured k1 0.810000, k2 7.290000, k12 25418658283.290001, and four calls at n=1 is 1.440000). `if n < 1 { x } else { c * self(x, y, n - 1) + y }` carries both channels (pin `tests/run-pass/gum_fo_recur_affy.sio`, measured y1 0.370000, y12 1677639.690000, and c=3 at n=2 is 7.450000). `if n < 1 { x } else { y * self(x, y, n - 1) + x }` carries the product rule on y (pin `tests/run-pass/gum_fo_recur_chcoef.sio`, measured c1 1.060000, c2 10.660000, c12 513571635.540000). a power whose base is a numeric literal carries b*n*x^(n-1) (pin `tests/run-pass/gum_fo_recur_powbase.sio`, measured b0 0.000000, b2 9.000000, b12 30899047851562496.000000, and base 2 at n=2 is 36.000000). `n <= 0` is the same stop as `n < 1` (pin `tests/run-pass/gum_fo_recur_guard.sio`, measured g8 7.290000, g12 15.210000, and a factor of 2 at n=12 is 1509949.440000). division by a numeric literal is the geometric step 1/c (pin `tests/run-pass/gum_fo_recur_div.sio`, measured d2 0.005625; n=12 is 0.09/4096^2, which print_f64 renders as 0.000000). an else-expression in the recursive value and the parameters is differentiated and repeated n times (pin `tests/run-pass/gum_fo_recur_step.sio`, measured rw12 25418658283.290001, sb12 10.890000, sq2 22500.000000, dv1 0.038125, dv2 0.021250). a block of lets whose recursive call is the previous step is lowered by the ordinary let lowerer inside the loop (pin `tests/run-pass/gum_fo_recur_let.sio`, measured l3 1.440000, l12 15.210000, two lets at n=12 is 6038323.290000, and t*t at n=2 is 22500.000000). the loop carries the Hessian the lowerer already computed (pin `tests/run-pass/gum_fo_recur_hess.sio`, measured h1 2.000000, h2 300.000000, and the same square through a let). exp(L/2)*exp(L/2) keeps the value 12.180705 and the Taylor centre 14.122522, which is p*(1 + s/2); the one-shot exp keeps the lognormal centre 14.285865 and variance 76.639194, while the product keeps the linear variance 47.305391 (pin `tests/run-pass/gum_fo_exp_square_mean.sio`). Four steps of exp(ln P / 4) land on that same Taylor centre, inside the one-shot interval (pin `tests/run-pass/gum_fo_recur_vanthoff.sio`). A step with two delays, past the unroll cap, still drops the missing steps;
  an `if` whose condition calls a function carries the arm taken (the condition is lowered once; pin `tests/run-pass/gum_fo_if_call_cond.sio`, measured zero 0.090000, other 0.360000, direct 0.090000); a `while` carries the loop-carried channel across the call (pin `tests/run-pass/gum_fo_while_call.sio`, measured three 0.810000 and four 1.440000); `for` and `loop`/`break` carry the same channel across the call, and a `let`-bound closure inside the callee is re-lowered at its call (pin `tests/run-pass/gum_fo_for_loop_call.sio`, measured for3 0.810000, loop3 0.810000, closure 0.360000); a `match` on integer, bool or wildcard arms carries the arm taken
  (pin `tests/run-pass/gum_fo_match_call.sio`, measured arm0 0.090000, arm1 0.360000, arm2 9.000000); a `let`-bound closure carries the body's variance (`let f = |y: f64| 2.0 * y; variance_of(f(a))`; pin `tests/run-pass/gum_fo_closure_call.sio`, measured scale 0.360000, square 9.000000, capture 0.090000); a struct reached through a reference local carries the borrowed field (`let r = &p; variance_of(r.cl0)`, `let s = r`, `(*r).cl0`; pin `tests/run-pass/gum_fo_ref_local_field.sio`).
- #1792 (filed 2026-08-17) named two distinct witnesses. **F1**:
  `tests/run-pass/rapamycin_epistemic_adaptive.sio` — `madaros` originally
  printed `var(blood)=0.000000` where `lean_single` shows ~1e-5. **F2**:
  `stdlib/darwin_pbpk/epistemic_pbpk28.sio` TEST 6 — Madaros printed an IEEE
  bit-pattern (~4.6e18) as the AUC confidence, not a variance collapse.
  **F2 is CLOSED**, fixed by PR #1882
  (`d33cf5856b57f3341db9392d263045d090d88ae7`, merged 2026-08-18):
  `Knowledge.confidence` was tagged `is_float: 3` at IR layout instead of `1`,
  so `sitofp` on the raw bits produced the huge value;
  `ir_register_knowledge_layout` now tags it `1`. The two call-boundary pins pass on Madaros (measured 2026-10-15):
  `tests/run-pass/gum_fo_across_call.sio` prints `CALL_var 0.002117` against
  its oracle, and `tests/run-pass/fo_call_boundary_arity3.sio` prints
  `id3_var 1.000000`. Neither file carries `//@ known-failure`. Re-measured 2026-09-22: the specific
  `rapamycin_epistemic_adaptive` witness (F1) now reports non-zero variance
  too, and the accompanying test change is `b2df0727` (2026-09-18) — but that
  commit touches only the test fixture and its recorded gate/dataset
  artefacts (`git show --stat b2df0727`: no `self-hosted/` file), relaxing
  `ok_mech` from requiring `epist_active > 0` to `epist_active > 0 ||
  ok_var`. It documents that the lookbehind mechanism no longer needs to
  fire for the test to pass; it does **not** touch variance computation, so
  it cannot be the cause of the witness's variance moving off zero. That
  compiler-side cause is **unidentified**. Do not read the healthy witness,
  or `b2df0727`, as KL-11 closing.
- Pin: `scripts/ci/epistemic_fabrication_detect_gate.sh` (detect-only; as of
  2026-09-22 both its F1 and F2 checks take the "engine healthy" branch on
  the two named witnesses, which is expected given the above and is not by
  itself evidence this rung is closed).
- Locus: `ir/lower.sio` Knowledge layout / `variance_*_regs` / `pending_variance_reg`.
  Audit: `docs/audit/EPISTEMIC_FABRICATION_DETECT_2026-08-17.md`,
  `docs/audit/MADAROS_FO_CALL_BOUNDARY_DISPATCH_2026-08-18.md`.
- **`pow` FO / Hessian transfer — CLOSED (KL-11 partial, 2026-09-12; mixed exponent 2026-10-31).**
  `fo_xfer_seed_transcendentals` registers `pow` as kind 9; `fo_apply_transfer_kind`
  emits `∂/∂x`, `∂²/∂x²`, first-order `∂/∂y`, `∂²/∂y²`, and the mixed `∂²/∂x∂y`.
  Witnesses: `tests/run-pass/kl11_pow_fo_hessian.sio`
  (`hessian_of(pow(x, 3.0), 0, 0)` at `x=0.5` → `3.0`) and
  `tests/run-pass/kl11_pow_mixed_hessian.sio` (at `x=2`, `y=3`:
  `Hxx=12`, `Hxy=x^(y-1)*(1+y*ln x)`, `Hyy=x^y*(ln x)^2`). Pin:
  `scripts/ci/madaros_kl11_pow_fo_gate.sh`. 


### KL-13 — derived units and unit loss (#2388) — CLOSED

- **Call-boundary loss — CLOSED.** Unit-typed args no longer enter bare
  `f64` parameters unchecked. Pins:
  `tests/compile-fail/unit_lost_at_call_boundary.sio`,
  `tests/run-pass/unit_call_cast_strips_brand.sio`.
- **Derived declarations — CLOSED.** `unit velocity = m / s` registers the
  composed dimension on Madaros (`collect_unit_decl` honours
  `type_alias_ty`; ItemUnit is collected on the `*mut` spine). lean_single
  already had the Pass-0a path.
- **Derived annotations — CLOSED (KL-13b).** Bare `mol/cm3` / `cal/mol`
  parse as unit type expressions (TypeReference=/ TypeRefMut=* encoding,
  same as `parse_unit_item`). `f64<m/s>` accepts the same chain inside
  generics. Pins:
  `tests/run-pass/unit_derived_annotation_mol_per_cm3.sio`,
  `tests/compile-fail/unit_derived_annotation_refuse_add.sio`,
  `scripts/ci/language_gap_ratchet_gate.sh`.
- Audit: `docs/audit/DIMENSIONAL_TYPING_GAP_2026-09-02.md`.

### KL-14 — FFI

- **Aggregate-reference arguments through the signatureless `ffi_` path —
  CLOSED (KL-14a).** Engine: `madaros`. `extern "C"` names are rewritten to
  `ffi_<name>` builtins (`parser/items.sio`, allowlist
  `extern_name_has_ffi_intrinsic`). A `&[i8; N]` argument used to forward a
  GC-handle / empty pointer; the call site now packs via `str_from_bytes`
  (Madaros arrays are 8-byte boxed slots, not contiguous C bytes) and passes
  the resulting `char*` to `ffi_system`. The `string` binding is unchanged.
  Pin: `tests/run-pass/ffi_system_array_arg.sio`. Doc:
  `docs/audit/MADAROS_EXTERN_C_BUILTIN_PORT_DISPATCH_2026-08-16.md`.
- **Dynamic linking MVP — CLOSED (KL-14b).** Engine: `madaros`. One
  non-builtin extern (`kl14b_add`) resolves via `PT_INTERP` + `PT_DYNAMIC` +
  `DT_NEEDED` (`libkl14b_probe.so`) + GOT/`R_X86_64_GLOB_DAT`, plus a
  `PT_LOAD` (R) of the ELF header page at `base_addr` so `ld.so` can see
  phdrs. Empty-stub body is `call [rip+got]; ret`. Dyn metadata is appended
  after the runtime-context data payload. Pin:
  `tests/run-pass/kl14b_dynlink_one_symbol.sio`,
  `scripts/ci/madaros_kl14b_dynlink_gate.sh`.
- **N-symbol dynlink — CLOSED (KL-14c).** Engine: `madaros`. Unique symbols
  from `extern_relocs` (cap 8) each get a dynsym + GOT slot +
  `R_X86_64_GLOB_DAT`; SysV hash chains them under `nbucket=1`. Pin:
  `tests/run-pass/kl14c_dynlink_n_symbols.sio` (`kl14c_add`/`mul`/`neg` via
  `libkl14c_probe.so`), `scripts/ci/madaros_kl14c_dynlink_gate.sh`.
- **Multi-`DT_NEEDED` — CLOSED (KL-14d1).** Engine: `madaros`. Symbol→soname
  allowlist emits one `DT_NEEDED` per unique library (cap 4). Pin:
  `tests/run-pass/kl14d_multi_needed.sio` (`kl14d_a`/`kl14d_b` via
  `libkl14d_a.so` + `libkl14d_b.so`),
  `scripts/ci/madaros_kl14d_multi_needed_gate.sh`.
- **libzstd e2e — CLOSED (KL-14d2).** Engine: `madaros`. `ZSTD_compress` /
  `ZSTD_decompress` / `ZSTD_isError` resolve via `DT_NEEDED libzstd.so.1`.
  `stdlib/compress/zstd.sio` wrappers fill `ZstdResult`. Pin:
  `tests/run-pass/kl14d_zstd_e2e.sio`,
  `scripts/ci/madaros_kl14d_zstd_gate.sh`. Dynlink GOT stubs tail-`jmp` (not
  `call; ret`) so SysV stack alignment holds for SIMD callees.
- **dlopen + call-through — CLOSED (KL-14d3).** Engine: `madaros`.
  `dlopen` / `dlsym` / `dlclose` / `dlerror` via `DT_NEEDED libdl.so.2`.
  Pin: open + `dlsym` → `as fn(i64) -> i64` → `f(35) == 42` + close
  (`tests/run-pass/kl14d_dlopen.sio`,
  `scripts/ci/madaros_kl14d_dlopen_gate.sh`).

### KL-15 — `f256` surface and epistemic `f128`

- Engine: `madaros`. **KL-15a partial CLOSED**: IEEE binary256 add/sub over
  `F256Bits` in `stdlib/math/softfloat_f256.sio` (ladder `--stage v0f5`).
  Residual: language `f256` arithmetic stays V0-E.4.1 fail-closed; fields,
  params, arrays, printing, `Knowledge<f128>`, GUM over `f128`, and
  `MeasuredF256` are not implemented. Consequence:
  `benchmarks/chemistry/RESULTS.md` §7.7 stays blocked on a genuine reference
  integration path.
- Pin: `scripts/ci/madaros_f128_f256_ladder_gate.sh --stage v0f5` (add/sub);
  `--stage v0e57` pins the `[f256; N]` refusal; `--stage v0e41` pins the
  no-greenwash rule.

### KL-16 — Hessian Tier-4 on the seed

- Engine: `lean_single`. `hessian_of(expr, j, k)` works for 8-channel
  arithmetic; unary transcendentals and `atan2`/`pow` on channels 0–7
  (x86 seed). a64 unary already loops 8 channels; a64 `atan2`/`pow`
  remain value-only (no AD shadow).
- **KL-16a — CLOSED (pin only).** Gate + Tier 1–3 pins without seed edit.
- **KL-16b — CLOSED (seed).** Fixes `VAR_HSHADOW` leak across Knowledge
  locals (H[4,5] of a product was `1+f`, observed as `7.0`); extends
  x86 unary/`atan2`/`pow` FO+Hessian to channels 4–7; pins
  `epistemic_hessian_8inputs.sio` at analytic `1.0` and
  `epistemic_hessian_ch47.sio`. Seed refresh + SeedReceipt required.
- **KL-16c — CLOSED (seed).** Inter-procedural FO ch0 (`EXPR_SSHADOW`)
  + `H[0,0]` (`EXPR_HSHADOW_00`) across user `f64 → f64` fns via BSS
  ARG/RET slots mirroring β⁵ variance. Pin:
  `tests/run-pass/kl16c_fo_across_user_fn.sio`,
  `scripts/ci/lean_single_kl16c_interproc_shadow_gate.sh`.
- **KL-16d — CLOSED (seed).** Extends inter-procedural FO to channels
  1–7 (`EXPR_SSHADOW_1..7` / `VAR_SSHADOW_1..7`) across user
  `f64 → f64` fns; HSHADOW multi-pair across calls remains OPEN.
  Pin: `tests/run-pass/kl16d_fo_multich_across_user_fn.sio`,
  `scripts/ci/lean_single_kl16d_interproc_multich_gate.sh`.
- **KL-16e — CLOSED (seed).** If/else join merges FO `EXPR_SSHADOW(_1..7)`
  and `EXPR_HSHADOW_00` via path-local spill into shared join slots
  (phi-like select by execution). Pin:
  `tests/run-pass/kl16e_ifelse_shadow_merge.sio`,
  `scripts/ci/lean_single_kl16e_ifelse_shadow_merge_gate.sh`.
- **KL-16f — CLOSED (seed).** Loop accumulation of FO
  `VAR_SSHADOW(_1..7)` and `VAR_HSHADOW_00` on mutable `f64`. Declaration
  allocates nine fixed slots and spills the RHS; reassignment spills into
  those slots and does not retarget the metadata pointers (ephemeral
  `EXPR_*` no longer alias the variable). Pin:
  `tests/run-pass/kl16f_loop_accum.sio`,
  `scripts/ci/lean_single_kl16f_loop_accum_gate.sh`.
- **KL-16g — CLOSED (seed, x86, #2776 part 2).** First-order variance
  through struct fields (literal, nested, rebind, alias), struct-returning
  calls, by-value and by-reference struct parameters, methods, constructor
  lets and a returned `Knowledge` value: a field-shadow table keyed by the
  struct's region carries each f64 field's variance and sensitivities and
  crosses calls in tagged BSS blocks. Channels 8..31 give the 9th..32nd
  measured input of a function its own first-order channel; when the
  program asks for an uncertainty and has nine or more `measure(` sites
  (`SX_XCALL`) they also cross direct calls, method calls and struct fields.
  A call nested in a later argument no longer overwrites the earlier
  arguments' shadows, and a closure literal no longer wipes the shadows of
  the locals declared before it. Pin: `tests/run-pass/gum_fo_struct_fields_channels_2776.sio`
  (analytic values: `tests/oracles/gum_fo_struct_fields_channels_2776.cpp`).
- **Residual (OPEN).** HSHADOW multi-pair interproc and a64 `atan2`/`pow` AD. Calls through a
  function value or a closure carry shadows like direct calls (since #2776
  part 2; they used to keep the LAST ARGUMENT's), and a closure's env carries
  each captured f64's variance and channels 0-7 (not channels 8..31).
  Calls with more than 16
  arguments carry shadows for the first 16. The #2776 part 2 work is x86
  only; the a64 mirror is unchanged.
- **If/else Hessian propagation (#2549).** If/else join merges the full Hessian upper
  triangle (`EXPR_HSHADOW_jk`, 36 pairs, j≤k) into consecutive join slots.
  H[0,0] is index 0 of that base, so it agrees with the KL-16e H00 spill.
  Pin: `tests/run-pass/kl16g_ifelse_h_triangle.sio`,
  `scripts/ci/lean_single_kl16g_ifelse_h_triangle_gate.sh`.
- Channel-at-`.value` semantics (`MEAS_KNOW_IDX`,
  `formal/ChannelAssignmentSemantics.lean`) are a model, not a defect —
  see the history snapshot for the KAS-1 rationale.

### KL-22 — `tan` for huge arguments

- Engine: `madaros`, x86-64. `tan`, `atan`, `atan2`, `asin`, `acos`, `tanh` and
  `ln` are emitted by `native::math_trans` (`ln` is `log`). `tan` reduces its
  argument by n * (pi/2 as four doubles), exact for `|x| < 2^50`. Beyond that
  the four-part pi/2 no longer covers the quotient and the kernel returns NaN
  instead of a wrong finite value. A Payne-Hanek reduction (about 1100 bits of
  2/pi) removes the limit; it is not implemented. Measured maxima over 40000-point
  grids against a `__float128` reference: atan 0.83 ulp, atan2 1.15, asin 2.02,
  acos 1.63, tan 2.38, tanh 2.16, ln 2.75; special values are exact
  (`scripts/dev/gen_math_trans_tests.cpp`, `tests/run-pass/math_trans_values.sio`).

### KL-20 — enum payload variants (P1.3)

- **Madaros: CLOSED for non-generic enums (2026-10-30, `fix/kl20-20261030`).**
  A payload enum value is a tagged cell `[tag, payload words..]` sized for the
  largest variant; layout and the alternatives not taken are in
  [ENUM_PAYLOAD_LAYOUT.md](ENUM_PAYLOAD_LAYOUT.md). Construction (call and
  struct-literal form), unit variants, `match` with payload binding (by value
  and through `&`), nested variant / literal / `Some(..)` sub-patterns,
  or-patterns, guards, struct and array and `Box<Self>` payloads, passing,
  returning and methods all lower. The checker types each payload binding with
  its declared field type, checks constructor arity (E277) and argument types
  (E009), pattern arity (E278), refuses `==` on a payload enum (E279) and a
  match that misses a variant (E280). E264 now only refuses a payload field that
  is not one word (tuple, f128/f256, Knowledge<T>). Pins:
  `tests/run-pass/enum_payload_{scalar,aggregate,nested}.sio`,
  `tests/compile-fail/enum_payload_*.sio`. The repro below prints `12`.
- **Madaros D-17 slice (2026-12-06):** single-parameter generic payload enums of
  the minimal shape `enum E<T> { Empty, Value(T) }` (one unbounded type param,
  one unit variant, one single-value tuple variant) work when instantiated at a
  concrete 1-word scalar type (`i8`/`i32`/`i64`, `u8`/`u32`/`u64`, `bool`,
  `f32`/`f64`, `string`) via explicit type context or turbofish (`E<i64>`,
  `E::<i64>::Value(42)`). Wrong concrete payload arguments report **E009**,
  uninferred generic construction reports **E317**, wrong/missing type-arg
  arity reports **E318**, and out-of-slice generic shapes/nested payloads/impls
  report **E264**. Pins: `tests/run-pass/enum_generic_payload_basic.sio`,
  `tests/compile-fail/enum_generic_payload_*.sio`,
  `scripts/ci/madaros_d17_generic_enum_payload_gate.sh`.
- **Still open:** broader multi-parameter / multi-variant / nested generic
  enums and generic enum `impl`s (explicitly refused with E264/E317/E318);
  unconstrained constructor type inference; builtin `Result<T, E>`
  (`Ok(..)`/`Err(..)` are untyped in the checker and lower to a trapping stub);
  lean_single (seed) has no payload representation. History of the refusal
  follows.

- Engine: `both`. Repro (measured 2026-10-06, `origin/main` `fa695abaa`):

  ```sounio
  enum Shape { Circle(f64), Rect(f64, f64) }
  fn area(s: Shape) -> f64 {
      match s { Shape::Circle(r) => 3.0 * r * r, Shape::Rect(w, h) => w * h }
  }
  fn main() with IO { println(area(Shape::Circle(2.0))) }
  ```

  | engine | before | after (this branch) |
  |---|---|---|
  | Madaros (shipped ELF and built from `main`) | `parse error: expected token at line 1:20 expected=132 actual=-8894744987059046268` (raw token ids) | **E264** at each construction and each payload pattern |
  | lean_single (seed, unchanged) | declaration accepted; ``error[E200]: undefined identifier `r` `` in the arm; constructing `Shape::Rect(3, 4)` is `E006 arity mismatch ... expected 1 got 2` | same |

- **Struct variants were a silent miscompile on Madaros.** `enum Shape {
  Circle { r: i64 }, Rect { w: i64, h: i64 }, Empty }` built and ran:
  `area(Shape::Rect { w: 3, h: 4 })` returned `0`, and a tag-only match put
  both `Circle` and `Rect` values on no arm (result `0`); only the unit
  variant `Empty` was right. Cause: `ir/lower.sio` represents every enum
  value as a bare discriminant (`lower_match_arm_ref` compares the scrutinee
  to the variant index, binds no sub-pattern, and skips `PatStruct` arms
  outright, "Unsupported pattern — skip"). This branch refuses it with
  **E264** (construction in struct-literal or call form, payload
  sub-patterns, struct patterns over a user enum). Declaring a payload
  variant is still accepted (`tests/selfhost/native_runtime/
  enum_payload_then_plain_match_42.sio` declares one and matches only unit
  variants), and tuple variants now parse (fields `_0`.._7) so the refusal
  can name the construction site.
- Not done here, and why: closing this needs a heap representation for
  payload-bearing enums (tag word + fields), lowering at every construction
  site and every match arm, per-binding float/struct metadata in the lowerer
  (`LowerLocalStack.scalar_kind` etc.), payload field typing in the checker
  (sub-patterns are bound to the enum type itself today, `checker_bind_
  pattern_inplace`), a refusal of `==` on such enums, and the same on
  lean_single. That is a feature across parser, checker and the 28k-line
  lowerer, not a focused change.
- Workaround: a payload-free tag enum plus a struct (`struct Shape { kind:
  ShapeKind, a: f64, b: f64 }`), or `Option<T>` for one optional value.
- Pins: `tests/compile-fail/enum_payload_tuple_variant_refused.sio`,
  `enum_payload_struct_variant_refused.sio`, `enum_payload_pattern_refused.sio`.
- `if let` (`tests/run-pass/if_let_pattern.sio`, previously E006/E137 on
  Madaros because the parser dropped the pattern) is **CLOSED** on this
  branch: it desugars to `match`, like `while let`. Pin:
  `tests/run-pass/if_let_desugar_forms.sio`. Found on the way: a bare `None`
  pattern parsed as a *binding*, so `match v { None => a, Some(x) => b }`
  took the `None` arm for `Some(42)`; fixed in the same branch. `Some(0)` is not `None` (#2787; pin
  `tests/run-pass/option_scalar_match_issue2787.sio`, measured
  `ISSUE_2787_OK`).

### KL-21 — user functions named like compiler builtins (P1.4)

- Engine: `both`. The checker (`checker_check_call_expr_inplace`) and the
  lowerer (`lower_call_expr_ref` → `call_expr_uses_special_a_ref` / `_b_ref`)
  recognise builtins by the bare identifier before any user signature.
  Measured 2026-10-06 with `fn NAME(x: i64) -> i64 { x + 1000 }` and
  `NAME(5)` for 65 names (one program per name):
  - **Madaros, shipped and built from `main`: 43 of 65 wrong.** Rejected at
    the call site: `measure`, `acknowledge`, `uncertainty_of`,
    `require_confidence` (E008); `Knowledge`, `print_int`, `print_char`,
    `seq_len`, `seq_set`, `second_order_mean`, `gpu_barrier` (E001);
    `variance_of`-family, `correlate`, `seq_new`/`seq_push`/`seq_get` (E010);
    `assert` (E174); the decision/transition builtins (E058–E133). Silently
    wrong: user `print` and `println` were replaced by the builtin. The
    reported `fn measure(...) -> i32` gives `E001 expected i32, found
    Knowledge<i64>` at the binding (E008 when returned).
  - **After this branch: 64 of 65 call the user function.** A module's own
    private fn shadows the builtin in that module: after parsing,
    `builtin_shadow_apply_items` (`compiler/private_fn_identity.sio`) renames
    it and every reference in the module to `<name>__user`. When the rewrite
    cannot be proven (a local, parameter or pattern spelled the same; a bare
    value use in a match-arm body or struct-literal field) the compile stops
    with ``error[builtin_shadow]: ... `measure` is a builtin; rename your
    function.`` Off switch: `SOUNIO_DISABLE_BUILTIN_SHADOW=1`.
  - **`pub fn` fixed for Madaros (2026-10-23), single definer.**
    `builtin_shadow_apply_items` now collects `visibility.kind == 0 || 1` and
    renames an intercepted `pub fn` to `<name>__user` like a private one;
    `private_fn_identity_apply` records each (base name, definer) pair and the
    #2773 pub phase rebinds every importer that spells the base name in a
    `use` item -- by name or through a glob -- through the same table
    (`PFI_T_USER` marks the entries that spell `__user` instead of
    `__m<idx>`). Witness: leaf `pub fn measure(x: i64) -> i64 { x + 1000 }`,
    main `use ...::{measure}` + `measure(5) == 1005` → before: `check` rc=1
    with `expected Knowledge<i64>` (E004/E036); after: `check` rc=0 and `run`
    exit 0. Glob form (`use ...::*`) also exit 0. Single module `pub fn
    measure` + own call: before rc=1 `use of undeclared variable
    measure__user`, after rc=0.
  - **Two defects found while doing that, both fixed here.**
    (1) **#2773 broke the private half it landed beside.** Its guards
    (`PFI_T_DEF == 1`, `PFI_T_TGT == PFI_CUR_MOD`) in `pfi_rename_item_def`
    were never matched by the shadow's table entries, so only the
    *references* were renamed and the definition kept the builtin spelling:
    every module with a private builtin-named fn failed with `use of
    undeclared variable <name>__user`. Measured on the pristine `3ef3dbaa6e`
    binary: `user_fn_shadows_builtin_measure.sio` rc=1 with that message;
    after this change rc=0 with both PASS lines. The shadow now marks its
    entries as definitions of module 0 carrying the `__user` spelling.
    (2) **`run_check_mode` never ran the identity pass** (`compiler/main.sio`):
    it loaded the modules, ran only `module_struct_identity_check`, and
    checked -- so the checker saw the un-rebound `measure` and intercepted the
    builtin before compilation could rewrite it. It now calls
    `module_frontend_identity_pass` (use map + struct check + identity), the
    same order the compile path uses.
  - **Residual (OPEN), Madaros:** two *loaded* modules that each export a
    `pub fn` with the same builtin name, plus a module that imports it -- the
    rename cannot pick a target at a bare call site, so the compile stops with
    ``error[builtin_shadow]`` naming the cause (it used to type the call as
    `Knowledge`). Merely loading both modules is fine: the pub phase renames
    the second `<name>__user` apart. `f128_from_limbs` / `f128_to_lo` /
    `f128_to_hi` stay deliberately excluded because
    `stdlib/math/softfloat_f128.sio` defines them as the implementation the
    intercept stands for (a user one fails to build). The renamed spelling
    `<name>__user` appears in diagnostics. Trace:
    `SOUNIO_TRACE_BUILTIN_SHADOW=1` prints the census and the rebind
    decisions.
  - **Residual (OPEN), lean_single (seed, not changed — a fix needs a seed
    refresh):** 26 of 65 wrong. Silently wrong value (builtin ran, printed
    the argument `5` or `0`): `abs`, `f64_to_bits`, `lift_knowledge`,
    `prove_robust`, `validate_manifest`, `gpu_thread_id_x`, `slice_len`.
    Rejected: `print_int`, `print_char`, `print_f64`, `get_arg`, `str_eq`,
    `seq_new`, `seq_push`, `variance_of`, `sensitivity_of`, `gpu_barrier`
    (E001), `hessian_of`, `seq_set` (E200), `seq_len` (P0003); no output:
    `seq_count`, `seq_get`, `str_len`; failed to compile: `acknowledge`,
    `require_confidence`, `f128_to_lo`.
  - **Runtime callees named by the lowerer (2026-10-30).** The lowerer also
    reaches runtime functions by bare name for operators, not only calls:
    `println(f64)` -> `print_f64`, and `string == string` / `!=` / a string
    literal `match` arm -> `str_eq`. A user fn of that name was bound instead
    (`stdlib/str/lib.sio`'s `pub fn str_eq(a: &Str, b: &Str)` received two
    string handles). Both names are on the shadow list now, so the user fn is
    `<name>__user` and the operator keeps the runtime.
  - **Native float builtins (2026-11-16).** `sqrt`, `exp`, `log`, `sin`,
    `cos` and `pow` are not intercepted by the checker or the lowerer; the
    native backend binds a call to whichever IR function of that name has a
    body, and the merged IR is keyed by bare name. So a `fn sqrt` anywhere in
    the module closure (56 private and 2 pub ones exist in the tree) became
    THE sqrt of the program: modules that never imported it, and the
    lowerer's own GUM / meet arithmetic, ran its body; `use pb::m::{fb}`
    printed `sqrt(4.0) = 104` for a `pb::m` with `pub fn sqrt(x) { x + 100 }`,
    and `use math::pure::{exp}` alone made a bare `sqrt` require Panic (E035).
    The six names are on the shadow list now. Pin:
    `scripts/ci/madaros_builtin_math_shadow_gate.sh`
    (`tests/multimodule/builtin_math_shadow/`).
- Pins: `tests/run-pass/user_fn_shadows_builtin_measure.sio`,
  `tests/run-pass/user_print_f64_does_not_capture_println.sio`,
  `tests/run-pass/user_str_eq_does_not_capture_string_eq.sio`,
  `tests/run-pass/user_fn_shadows_builtin_names.sio`,
  `tests/run-pass/user_fn_shadows_builtin_pub_measure.sio`,
  `tests/multimodule/user_fn_shadows_builtin_pub_main.sio` (+ `_leaf`),
  `tests/multimodule/user_fn_shadows_builtin_pub_glob_main.sio` (+ `_leaf`),
  `tests/compile-fail/builtin_shadow_local_binding_refused.sio`.
  A `requires: madaros` pin is skipped unless `SOUNIO_MADAROS_AVAILABLE` is
  set, and the Madaros CI job runs only the tests a diff touches -- which is
  why the #2773 regression above went unseen. The four `run` cases are
  therefore also listed in `tests/madaros/multimodule_witness/manifest.tsv`,
  run unconditionally by `scripts/ci/madaros_multimodule_witness.sh`
  (16/16 witnesses, measured 2026-10-23).
### KL-18 — `Hyper<Algebra, T>` values on the CPU path (P0.8.2)

- Engine: both. There is no CPU value lowering for `Hyper<Octonion, f64>`
  (or any `Hyper<…>`); the only implemented CPU octonion product is
  `algebra::octonion::oct_mul` over `[f64; 8]` (Fano convention, e1·e2 = e3).
  Reference: `(2 + e1)(3 + e2) = [6, 3, 2, 1, 0, 0, 0, 0]`, which `oct_mul`
  returns on both engines.
- **Madaros — fail-closed.** `[..] as Hyper<…>` is refused in CPU lowering
  ("Hyper<...> values ... are not implemented on the native CPU path"). Before
  the refusal (measured 2026-10-06 on the shipped ELF): `.e1` of the cast
  printed `0.000000`, `a + b` segfaulted, `a * b` failed in the backend with
  rc 12. Pin: `tests/compile-fail/hyper_octonion_mul_cpu_refused.sio`.
  The `--backend gpu` path lowers `Hyper<…>` through HLIR and is unaffected.
- **lean_single — OPEN, silent wrong value.** The engine does not know the
  type: `println(([2.0, 1.0, 0.0, ..] as Hyper<Octonion, f64>) * ..)` prints
  `8843176242182119936` and exits 0; routing the product back through
  `as [f64; 8]` segfaults (rc 139). Closing it requires a lean_single source
  change and a seed refresh (`scripts/dev/refresh_lean_seed.sh`), which is a
  founder-run step. Until then: do not use `Hyper<…>` values under
  `SOUNIO_SOUC_ENGINE=lean_single`.

### KL-22 — `--backend gpu` lowers scalars, slots and branches, not calls or aggregates

- Engine: Madaros (`lean_single` has no GPU CLI and rejects the invocation).
  Measured 2026-10-30; `var` locals closed 2026-12-27; `bool` closed 2026-12-29.
  `souc build SRC -o OUT.ptx --backend gpu` is an emission skeleton, not a
  backend. It writes PTX for a `kernel fn` whose body is empty and refuses
  fail-closed on every shape it cannot lower faithfully.
- **What lowers today.** Scalar parameters and locals of `i64`/`f64`/`f32`/
  `i32`/`bool`, arithmetic and comparisons over them, `if`/`while` and their
  branches, `gpu_thread_id_*`/`gpu_block_id_*`/`gpu_block_dim_*`/`gpu_grid_dim_*`,
  and global load/store through a slice parameter. Every one of those is pinned
  by a golden in `tests/gpu/gate_ptx_scalar_literals.sh` or
  `tests/gpu/gate_ptx_codegen.sh`.
- **Effect handlers — CLOSED for tail-resumptive clauses (2026-12-30).**
  `handle<E> { body } with { on op() -> <expr> }` records its clauses and a
  matching `perform` is substituted by the clause body, with `resume(x)` treated
  as the identity. This is static substitution, not a handler stack. Bounds:
  clauses must be a bare expression with no parameters, no `return` clause and
  no catch-all; a handler that resumes more than once, or a `perform` with no
  clause in scope, still refuses. Pins: `handle_resume` and `handle_plain` in
  `tests/gpu/gate_ptx_scalar_literals.sh`.
- **`perform` with no clause in scope still refuses.** It lowers to a call to
  the operation, so the diagnostic names the operation instead of the op kind —
  but an effect declaration is a signature with no body. Pin: `perform_op` in
  the same gate. Codegen refusals name the construct; the
  aggregate and `select` shapes are refused earlier, at HLIR lowering, as
  `HLIR_LOWERING_REFUSED`. Either way no PTX is written.
- **Array literals — CLOSED (2026-12-29).** An array literal lives in a
  per-thread `.local` frame: the frame is declared once per kernel, the elements
  are stored into it, and an index reads back through the same space. The
  address space is tracked per value, so a GEP keeps it and a load or store
  through it emits `ld.local`/`st.local` instead of the global forms. Bounds:
  constant-size literals of at most 64 elements, one frame per kernel, and the
  frame is per thread (it is not shared memory). Pins: `array_local` and
  `array_local_f64` in `tests/gpu/gate_ptx_scalar_literals.sh`.
- **Struct literals — CLOSED (2026-12-29).** A struct literal is 16 eight-byte
  slots in the same per-thread local frame, and a field lives at
  `(name hash % 16) * 8` — the same index the field-access lowering already
  used. A field read is typed by the field, so an `f64` field loads as `f64`
  rather than through a blanket `i64`, and a `var` struct keeps the local space
  through its slot. Bounds: the 16-slot hash layout means two field names that
  collide share a slot, and a field read through anything but a literal or a
  `var` slot falls back to `i64`. Pins: `struct_local` and
  `struct_local_assign` in `tests/gpu/gate_ptx_scalar_literals.sh`.
- **`if`-expression with two bare arms — CLOSED as a select (2026-12-29).**
  When both arms are a single bare expression, the value is a `selp` instead of
  a branch pair and a phi. **Both arms are then evaluated unconditionally**, so
  an arm containing a call runs on both paths — that is the cost of the shape,
  and the phi path is still used whenever an arm has more than one statement.
  Pins: `if_value` and `if_value_nested` in
  `tests/gpu/gate_ptx_scalar_literals.sh`. `HLIR_OP_SELECT` is also lowered in
  the emitter now, which it was not before.
- **Tuple literals — CLOSED (2026-12-29).** A tuple is lowered as a struct whose
  field names are the element indices, so `t.0` hashes to the slot the literal
  wrote and the struct path carries it. It inherits that path's bounds: the
  16-slot hash layout, and a read through anything but a literal or a `var` slot
  falls back to `i64`. Pin: `tuple_local` in
  `tests/gpu/gate_ptx_scalar_literals.sh`.
- **Calls to a user function — CLOSED by inlining (2026-12-29).** A call used
  to vanish from the kernel. The callee's blocks are now appended to the
  caller's op stream under a register and block-id offset, its arguments are
  copied into its parameter registers, and each return copies into the call's
  result. Registers are global in this emitter, so the offset is the whole
  renaming — there is no PTX call ABI. The GPU lowering also lowers non-kernel
  functions now, and calls are typed by the callee's declared return type
  instead of a blanket `i64`. Bounds: same module only, inline depth 8, and a
  callee whose terminator is a switch refuses. Pins: `call_inline`,
  `call_inline_nested`, `unknown_call` and `thread_id_bad_axis` in
  `tests/gpu/gate_ptx_scalar_literals.sh`.
- **`match` — CLOSED for literal patterns (2026-12-29).** `match` used to lower
  only its first arm, unconditionally, for every thread. It is now a comparison
  chain: one `setp.eq` plus a predicated branch per case, then a branch to the
  wildcard, and a value match merges through a phi. A predicate scrutinee is
  widened with `selp` first, because `setp.eq` has no predicate form. Guards,
  bindings and compound patterns (enum, struct, tuple, or, string) still
  refuse. Pins: `match_stmt`, `match_value`, `match_bool` in
  `tests/gpu/gate_ptx_scalar_literals.sh`; all three refused before.
- **`if`-expression values — CLOSED (2026-12-29).** A value merged at a
  control-flow join is a phi, and a phi is eliminated by copy insertion: the
  merged register is written at the end of each predecessor, before its branch,
  and read in the merge block. Registers are global in this emitter, so no
  renaming and no predicate is involved. The HLIR side had been dropping the
  then-branch's tail value and typing the merge `void`, so the phi was never
  even built. Pins: `if_value` and `if_value_nested` in
  `tests/gpu/gate_ptx_scalar_literals.sh`; both refused before.
- **Empty body — emits.** `kernel fn step(n: i64) with GPU { }` writes 159
  bytes of PTX. Every `kernel fn` in `examples/` has an empty body, including
  the epistemically named ones in `examples/gpu_epistemic_showcase.sio`
  (`pharmacokinetic_dilution`, `pharmacokinetic_clearance`,
  `sensor_fusion_weighted`), so nothing in `examples/` exercises more.
- **`var` locals — CLOSED for `i64`/`f64`/`f32`/`i32` (2026-12-27).** A `var`
  local is a register slot in the slot's own class; a value of another class is
  converted into it (`cvt`) instead of being moved across register files. This
  used to refuse:

  ```sounio
  kernel fn step(n: i64, k: f64) with GPU, Div, Panic {
      var acc: f64 = 0.0
      var i: i64 = 0
      while i < n { acc = acc + k * 1.5; i = i + 1 }
  }
  fn main() -> i32 with IO { 0 }
  ```

  The refusal it replaced was not the whole defect. The slot's class was
  tagged from the *pointer* type of the slot (`hlir_type_ptr(-1)`) rather than
  the allocated type, and the read site passed a blanket `hlir_type_i64()` for
  every identifier, so an f64 `var` was stored to `%fd` and loaded from `%rd`:
  the arithmetic and the global store then read registers nothing ever wrote,
  and the kernel still assembled. Fixed in `self-hosted/gpu/hlir_to_gpu.sio`
  (alloca/load/store class) and `self-hosted/hlir/{builder,lower}.sio` (the
  binding carries its declared type; reads use it).
- **Operands of another class — CLOSED (2026-12-27).** A binary or comparison
  operand whose class differs from the operation's is converted into it before
  the opcode reads it. Integer arithmetic is typed `i64` by the checker
  whatever the operand widths, so `acc + 2` on an `i32` local read the unwritten
  `%rd` half of the pair; a compound `acc *= 2.0` on an `f32` local read an
  unwritten `%fd`. The operand classes travel to the emitter in
  `cast_source`/`cast_target`, which a binary op does not otherwise use.
- **An omitted annotation takes the initializer's type.** `var acc = 0.5` used
  to reach the slot as `void`, the alloca fell back to the slot's pointer type,
  and the store truncated `0.5` to an integer slot: the kernel stored 0.
- Pins for all of the above: `tests/gpu/gate_ptx_scalar_literals.sh` —
  `var_local_f64`, `var_local_f32`, `var_local_i32`, `var_local_compound_i32`,
  `var_local_compound_f64` and `var_local_inferred` goldens, with the `var_local`
  i64 golden unchanged. Each fails on the compiler before the fix.
- **`i32` operand positions — CLOSED (2026-12-30).** An `i32` used as an index,
  a `%` operand or a shift count was read out of an unwritten 64-bit register:
  the address multiply, the division and the shift-amount conversion all assumed
  a 64-bit operand. Each converts from the operand's own class now. Signed and
  unsigned of the same width also compare equal, since they are the same
  register. Pin: `i32_index_rem_shift` in
  `tests/gpu/gate_ptx_scalar_literals.sh`.
- **`acc *= 2.0` on an `f32` local — CLOSED (2026-12-29).** The checker refused
  it (`expected f32, found f64`) because the literal defaults to `f64`. A bare
  float literal on the right of a compound assignment now takes the target's
  width, which is the same contextual rule the binary expression path already
  applies to literals; a non-literal `f64` operand is still a mismatch. Pin:
  `var_local_compound_f32` in `tests/gpu/gate_ptx_scalar_literals.sh`.
- **`bool` `var` — CLOSED (2026-12-29).** A predicate slot: the literal
  materialises with `mov.pred %pN, 1|0`, the slot moves with `mov.pred`, and a
  bool cast goes through `selp` between materialised 1 and 0 because `cvt` has
  no predicate form. A bool stored to global memory is widened to a word first
  (`st.global.pred` does not exist). Pins: `bool_lit`, `var_local_bool` and
  `bool_to_int` in the same gate; all three refused before this.
- **Target divergence.** The dispatch line announces `target=cuda-sm80`
  while the emitted PTX carries `.target sm_50`. Relevant on its own to any
  parity claim that compares a GPU artifact against a CPU reference.
- **This is the `kernel fn` frontend only, not every GPU route.** The
  limitation above is scoped to `build --backend gpu` over a `kernel fn`
  declaration. Production GPU work goes through **K-AXI**, a separate
  lowering with its own IR and golden PTX tests
  (`self-hosted/gpu/kaxi_to_ptx.sio`, `kaxi_backend.sio`,
  `tests/golden/kaxi_ptx/`). K-AXI kernels do compute, and the PBPK-28 GUM
  and Monte-Carlo kernels written against it
  (`self-hosted/gpu/pbpk28_{gum,mc}_kernel.sio`, branch
  `pbpk-28-gpu-parity`) verify bitwise on an RTX A5000. Do not read this
  entry as "the compiler cannot emit a working GPU kernel"; read it as "the
  `kernel fn` surface cannot, so use K-AXI".
- **Consequence for PBPK-28.** The Crank–Nicolson solver as written is
  arrays and accumulators throughout, so it cannot reach PTX through
  `kernel fn`. Reaching the GPU means writing the kernel against K-AXI.
  Do not read a green `--backend gpu` on an empty kernel as evidence that a
  numerical kernel compiles.
- **Device testing is not optional on this route.** Measured on
  `pbpk-28-gpu-parity`, golden PTX and simulation both passed while two
  K-AXI miscompiles were live: integer `div`/`setp` lowered unsigned where
  the CPU reference is signed `i64`, and `i32`-bank address math in the GUM
  kernel. Goldens had enshrined both. They were found only by running on
  the device and fixed in `5e9551c2f8`, which regenerated 14 goldens. A
  golden test pins what the emitter does, not what is correct.
- **A working GPU kernel is still not a faster parameter sweep.** Measured
  on one node, RTX A5000 against Xeon Gold 6148: per launch the GUM kernel
  takes 6.7 µs on the GPU against a 6.2 µs/combine slope on the CPU — a
  tie, because the GPU path is launch-bound. End to end the Monte-Carlo
  path costs ~9.4 s per draw, almost all of it re-emitting a cubin, because
  each draw bakes its seed into a fresh one. For comparison, one PBPK-28
  steady-state solve on the CPU costs 9.51 ms, so a 101 × 41 grid (4141
  solves) finishes in 39 s on one core. Choose the GPU here for bitwise
  cross-checking of the kernel, not for sweep throughput, until the
  memory-fed MC advance kernel lands.
- **Parameter lowering is no longer part of this limit.** As of the
  signature-derived parameter plan (`self-hosted/gpu/gpu_param_plan.sio`),
  kernel parameters are classified from type and use instead of a fixed arity
  and the literal names `n`/`a`/`b`/`c`, and shapes outside the plan fail
  closed with a diagnostic code (`no_extent`, `extent_not_first`,
  `arity_over_cap`, `no_output_slice`, `unsupported_param_type`,
  `multiple_extents`). Gate: `tests/gpu/param_plan/gate_param_plan.sh`. The
  CPU lowering of `perform GPU.launch` is still open.

### KL-17 — #2773: same-named items in different modules

- **Madaros, functions — CLOSED for plain `pub` and private fns (#2773).** A
  module's unqualified call to its own function used to bind to a same-named
  `pub fn` of another, first-loaded module (the merged IR keys functions by
  bare name): measured `-14.5` expected, `3.0` printed, on both engines.
  `self-hosted/compiler/private_fn_identity.sio` (pub phase) now renames
  every non-first plain-`pub` definer to `N__m<idx>` and rebinds each
  importer's unqualified, module-qualified and import-list references through
  that importer's own `use` items (explicit import beats glob; own definition
  beats both). Two explicit imports of different definers, or two globs of
  different definers neither of which is the first-loaded one, are refused
  with `error[module_name_resolution]`. Pins:
  `tests/run-pass/madaros_module_local_name_resolution.sio`,
  `tests/run-pass/madaros_module_local_name_import_rebind.sio`,
  `tests/run-pass/madaros_module_local_name_glob.sio`,
  `tests/compile-fail/madaros_module_name_ambiguous_import.sio`.
- **Madaros, structs — refused, not resolved.** Two loaded modules that
  define one struct name with *different* definitions are refused with
  `error[module_struct_identity]` (struct layouts and the checker's struct
  table are bare-name keyed, so they would be one type). Identical copies are
  accepted. Pins: `tests/compile-fail/madaros_module_same_struct_differs.sio`,
  `tests/run-pass/madaros_module_same_struct_identical_copies.sio`. Residual:
  keeping two different same-named structs apart (module-qualified type
  identity) is not implemented; same-named enums, type aliases and globals are
  not checked at all.
- **Madaros, residual fn shapes.** A name referenced by a module that does not
  import it from any definer keeps the first-loaded binding (unchanged); a
  re-export (`pub use`) is not followed; restricted-public (`pub(crate)` …)
  collisions are refused as before.
- **lean_single — CLOSED for the same shapes (#2773).** `lmr_resolve` in
  `self-hosted/compiler/lean_single.sio` runs on the token stream right after
  lexing and applies the same rules: a free fn defined at top level in two or
  more modules keeps its name in the first-loaded definer and is renamed
  `N__m<k>` in every other definer k; each module's references bind through
  its own definition, then its explicit `use` imports, then its globs (only
  `pub` definers count as import sources); two explicit imports of different
  definers, or globs of two non-first definers, are refused with
  `error[module_name_resolution]`; `q::N(..)` resolves through the `use` whose
  last segment is `q`. `lmr_struct_identity` refuses same-named structs with
  different definitions (`error[module_struct_identity]`). The pins above now
  run on both engines. Same residuals as Madaros (no import from any definer
  keeps the first-loaded binding; `pub use` is not followed); a bare fn value
  is rebound only in a module that declares no local of that name.

### KL-23 — generic instance names (ADR-034 decision 10)

- **Madaros — one injective name per struct instance.** The checker
  (`mangle_generic_name`, `self-hosted/check/check.sio`) and the specializer
  (`spec_mangle_name`, `self-hosted/check/specializer.sio`) name the instance
  of `B<a1..an>` `_Mg` L(B) L(N(a1)) … L(N(an)), where L(s) is the decimal
  length of s, `_`, then s. Type names beginning with `_M` are refused by the
  parser (E331). Pins: `tests/run-pass/mangle_injective_peano_turbofish.sio`,
  `tests/run-pass/mangle_injective_delimiter_pairs_distinct.sio`,
  `tests/compile-fail/mangle_injective_user_struct_alias.sio`,
  `tests/compile-fail/mangle_injective_delimiter_pairs.sio`,
  `tests/compile-fail/mangle_reserved_type_name.sio`.
- **Bound — refused, not truncated.** Past 380 bytes (`Name.buf` is 384) the
  instance is refused with E330. Pins: `tests/run-pass/mangle_name_at_limit.sio`
  (exactly 380), `tests/compile-fail/mangle_name_over_limit.sio` (381).
- **Domain.** A type argument is named when it is a primitive, a nominal type
  (an instance included), `()`, `&T`, `&!T`, a slice, an array, a tuple, a type
  parameter or `!`. Every other form (fn types, `Knowledge<T>`, the epistemic
  and causal wrappers) is refused with E330
  (`tests/compile-fail/mangle_unsupported_type_argument.sio`). An error type is
  named `_Mx`; it occurs only in a program that has already failed.
  An unresolved type (`TyUnknown`: the checker has no type for the argument,
  e.g. the result of a cross-module turbofish call `identity::<i64>(5)`) is
  named `_Mq`. All unresolved arguments share that one spelling, as all error
  types share `_Mx`; the specializer reads only written types and never sees
  one. So injectivity holds over the types the checker knows; an instance made
  from an argument it cannot type is one instance, as it was before (`T`).
  Refusing it instead (the first version of this PR) rejected a valid program
  and stacked E330 on the E176 gate fixture. Pins:
  `tests/multimodule/mangle_unresolved_arg_main.sio` (via
  `scripts/ci/madaros_visibility_context_gate.sh`, case
  `unresolved-arg-instance`) and the exactly-one-diagnostic case
  `private-struct-specialized-generic` in the same gate.
- **Residual — a type alias as a turbofish argument.** `mk::<Num>()` with
  `type Num = i64` names the instance from the alias spelling in the
  specializer (`_Mg1_W3_Num`) and from the resolved type in the checker
  (`_Mg1_W3_i64`), so the result is not accepted where a `W<i64>` is required
  (E009). Two names for one type: a false refusal, never two types under one
  name. Measured on the bracket spelling as well; not introduced here.
- **Not covered.** Function instances made by the specializer (`__sp_…`) use
  their own length-prefixed key and their own refusal ("generic
  specialization cannot be represented safely").

## Registry-governed, not rungs

These are maturity statements, owned by
`docs/serious-language/public-claim-registry.v1.tsv` and mirrored in
`docs/compiler/MATURITY.md`; a rung does not close them.

- `closures.lambdas = stale_conflicting`: captured closures as first-class
  values and native cross-engine parity unresolved; `closure_linear.sio`
  ignored.
- `generics.* = prototype`: trait bounds parsed, not enforced at call sites;
  no trait objects.
- LSP pure-Sounio rebuild (`self-hosted/lsp/server.sio`) does not rebuild
  under current Madaros; the checked route is `tools/lsp/sounio-lsp.sh`.
- Compact imported IR (`SOUNIO_ENABLE_COMPACT_IMPORTED_IR=1`) still reports
  `imported_simple_ir_emit_failed` and falls back to full IR; not default.
- Multi-module exclusive-ref shapes outside the gated corpus may still be
  fragile; the gated ones (`madaros_d3_exclref_shipped_gate.sh`,
  `madaros_trait_i64_cd_exact_gate.sh`) are green.

## Reading a rejection: E035 and E137 are not language limitations

Measured 2026-09-03 over `stdlib/`, `examples/` and `tests/run-pass/` — 4539
files, 78.4% accepted by `souc check`
(`scripts/dev/language_limitation_sweep.sh`,
`artifacts/audit/language_limitation_sweep_20260903.tsv`).

- **E035** (`effect not declared in function signature`): 199 files, 140 in
  `stdlib/`; 57 shared one cause (`Epistemic::measured` over-declared `with
  Mut, Div, Panic`, removed in `35b92be4d1`, stdlib 140 → 36 files). The
  effect checker was correct throughout; read the callee named by `required
  by` before blaming the caller.
- **E137** (`use of undeclared variable`, also fires on unresolved function
  names): 323 files, 3623 occurrences. 191 files import nothing at all; of
  the 676 occurrences in files that do import, 529 name a function defined
  nowhere, 147 name one that exists but is not imported, and **0** name one
  that exists and is imported. That zero is the number that clears name
  resolution.
- Measure with the compiler and stdlib pinned together (`SOUNIO_MADAROS_BIN`
  inside one tree; `SOUNIO_STDLIB_PATH` changes verdicts on its own). Full
  numbers and caveats: history snapshot, section "Reading a rejection".
