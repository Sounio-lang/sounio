Under Madaros, a value read from a `var` now keeps the uncertainty it had when it
was read. After `let a = v.value`, reassigning `v` changed `uncertainty_of(a)` to
the new measurement's (0.5 instead of 0.01, and `a + b` gave 0.5 instead of
0.500100), and `let z = x` on an uncertain `var x` followed it the same way. This
happened once a `measure()` had run earlier in the function; in that setting
`var v = src()` over a call returning `Knowledge` also reported 0 for
`v.value`.

Assigning to a `var` now also replaces its uncertainty. It used to keep the old
one when the right side was `measure(..).value` or a call (`v = make()` kept the
previous 0.01 instead of 0.5, and `x = f()` for a plain `f` kept it instead of 0).
With no `measure()` before the declaration, a `var` updated inside an `if` or a
loop body read an undefined register, printing 0 or an unrelated number.
`measure(..).value` in an assignment now carries the measurement's uncertainty.
A value computed from a `var` also keeps its curvature: after reassigning `acc`,
`second_order_mean` of an earlier `acc * acc` dropped from 4.08 to 4.0.
Release class: `numerical-correction`.

Exact oracle: `tests/oracles/knowledge_var_reassign_keeps_uncertainty.cpp`,
matched by `tests/run-pass/knowledge_var_reassign_keeps_uncertainty.sio`.
