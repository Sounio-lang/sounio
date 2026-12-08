# E230 call-site obligation scaffold: Step 0 findings

Baseline: `origin/main` at `c0e382393` on `feat/e230-call-site-obligation`.
This is a source audit only; no compiler was run in the workspace.

## Parameter binding

The active Madaros body path is `checker_check_fn_item_inplace`:

1. It pushes the function's type and borrow scopes.
2. It calls `checker_bind_fn_params_inplace` before checking `fd.body` (`self-hosted/check/check.sio:9019-9044` in the baseline).
3. `checker_bind_fn_param_inplace` lowers `p.ty` and calls `type_env_bind_mut`; it does not allocate or attach a noise source to a parameter (`:8922-8940`).

Therefore a `Knowledge` parameter in the ordinary body `TypeEnv` binding inherits the lowered type's default `noise_set_id` (top/unknown, `-1`). The existing direct `measure()` path intentionally allocates a singleton at the expression site (`:15155-15201`), so changing the generic parameter binder would conflate parameter identity with a fresh measurement.

## Existing summary path

The interprocedural summary is demand-driven and already has signed parameter bitmasks (`ns_pos`/`ns_neg`) plus fresh-source markers (`ns_fresh`) in `NsSumVal` and the per-signature arrays (`:1741-1780`). At summary evaluation time, `checker_ensure_fn_summary_inplace` seeds every `Knowledge` parameter as a singleton symbolic bit (`ns_pos = bit`, `ns_neg = 0`, `ns_fresh = 0`) independently of the ordinary body binder (`:16013-16069`). This is the correct identity representation for E230 obligations.

The summary evaluator currently:

- treats `measure()` as a fresh symbolic source (`ns_fresh = 1`) (`:15670-15695`);
- computes binary result signed masks but has no stored binary-operation obligation (`:15587-15623`);
- computes user-call substitutions from the callee's summary, but has no call-site obligation discharge (`:15696-15884`);
- widens unsupported/recursive/indirect/overflow cases to top, consistent with the fail-closed contract (`:1747-1749`, `:16018-16032`).

The normal active checker rejects the same operation immediately in
`checker_finish_binary_knowledge_result_inplace` via
`checker_ns_should_refuse` (`:11521-11547`, predicate at `:19147-19168`). Direct named calls already have the argument noise-set stack and summary propagation boundary needed for substitution (`:17231-17265`, `:18899-19067`).

## Consequence for E230 scaffold

The implementation boundary is:

- keep ordinary `TypeEnv` binding unchanged;
- extend the summary representation with obligations whose operands are parameter-symbol expressions, and record them while evaluating the callee body;
- allow the body gate only for those parameter-only obligations; concrete/local shared sources and top remain refusals;
- at a direct call, substitute each obligation's argument noise sets, accept only a proven disjoint (or existing same-sign subtraction) result, otherwise emit E230 at the caller with argument positions and the callee operator span;
- carry obligations whose caller operands are caller parameters into the caller summary;
- preserve all existing fail-closed widening paths.

No runtime check is part of this design.
