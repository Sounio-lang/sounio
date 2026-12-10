Fixed three compiler soundness and check-vs-lowering discrepancies in Madaros:

- **`correlate(a, b, rho)` domain and self-correlation (`E332`, `E333`)**:
  `correlate_rho_literal` now parses integer literals, unary `-x`, and `0 - x`
  forms; the checker rejects literal `rho` outside `[-1.0, 1.0]` (including
  `NaN`) with `E332` and identical-binding self-correlation with `E333`. The IR
  lowerer refuses compile-time self-correlation (`i == j`) and out-of-domain
  `rho` in `fo_cov_rho_set` / `lower_correlate_call_ref`, and emits a runtime
  fail-closed `panic` guard when dynamic `rho` falls outside `[-1.0, 1.0]`.
- **Nested `&!s.inner.val` mutability and `&!T` reborrow aliasing (`E003`, `E038`)**:
  `checker_check_unary_expr_inplace` and `checker_check_assign_mutability_inplace`
  now enforce mutability on field/index chains rooted in immutable by-value `let`
  bindings while preserving mutability through `&!T`, `*mut T`, and `Box<T>`.
  `checker_borrow_place_name` now tracks field paths on `&!T` bindings so
  overlapping reborrows (`alias_mut(&!r.inner.val, &!r.inner.val)`) are
  rejected with `E038`, while disjoint field reborrows and sequential loop
  calls pass and lower scalar field addresses directly via `owned_scalar_field_slot`
  and `__ptr_of_ref`.
- **`sensitivity_of` / `hessian_of` non-literal channel index (`E242`)**:
  both the checker and the IR lowerer now reject non-literal or out-of-range
  channel indices with `E242` instead of passing `check` and silently returning
  `0.0`.
