Under Madaros, a value read from a `var` now keeps the uncertainty it had when it
was read. After `let a = v.value`, reassigning `v` changed `uncertainty_of(a)` to
the new measurement's (0.5 instead of 0.01, and `a + b` gave 0.5 instead of
0.500100), and `let z = x` on an uncertain `var x` followed it the same way. This
happened once a `measure()` had run earlier in the function; in that setting
`var v = src()` over a call returning `Knowledge` also reported 0 for
`v.value`. Release class: `numerical-correction`.

Exact oracle: `tests/oracles/knowledge_var_reassign_keeps_uncertainty.cpp`,
matched by `tests/run-pass/knowledge_var_reassign_keeps_uncertainty.sio`.
