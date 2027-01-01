Fusion now propagates the signed contributions of the original readings
through transformations. For independent unit-variance readings `a` and
`b`, `project_doob_innovation(a, b, 0.5)` now reports variance 1.25
(previously 1) and requires the `Div` effect. Reusing the same reading in
`mean_across_groups(a, a, 0.0)` gives variance 1 (previously 0.5).
`map_groups_nonlinear_inv` takes the larger of the propagated variance
and the squared half-spread. At scale 16, two independent unit-variance
readings both equal to 2 now give variance 8 (previously 0). Readings
at 2 and 8 still give variance 9.
Madaros now permits `certify_blue_sufficient` on the explicit overlap correction of two plain sequential pairs with a single common raw reading and distinct literal IDs. For independent readings, subtracting the common precision once gives the joint estimate. Runtime consistency and independence checks still apply. An unproved separator, a sequential fallback or an inherited insufficient reduction still gives E364.
Sequential fusion now keeps a named error shared by both readings when the weighted contributions nearly cancel. Zero-residual readings with solver amplitudes 1.1 and 1.0 give variance 6.2e-61 (previously 0), the same as `fuse_joint2`.
