# L5 joint difference-tree prediction

Status: preregistered before the resumed Slurm measurement of the changed
algorithm. This is a second prediction; the original PREDICTION.md is
unchanged.

Model: the solver now uses a deterministic minimum-spanning tree of pairwise
source/residual difference norms. The GLS system is solved in edge contrasts,
so a close pair that does not contain the selected root is represented by its
own small edge. Exact zero-edge components are assigned equal total weight.

Expected baseline result: zero joint2/joint3/joint4 cases above 1% of exact
fused u in all eight near-identical e cells; worst mean ratios should be at
binary64 roundoff scale, not hundreds of u. Relative fused-u error should be
below 1e-12 in the ordinary cells and may be larger only in the most
ill-conditioned 1e-9 cell, while remaining below 1e-6.

Expected hard holdout result: zero cases above 1% for the four-reading family,
because its second tight pair is deliberately outside the root pair and is
represented by a nearest-neighbour edge. If failures occur, they should be
localized to a rank-deficient or non-finite system and reported rather than
classified as solved.

Expected order result: with distinct observation IDs, the tree tie rule is
deterministic by IDs; permutations should agree to a few binary64 ulps. For
exactly non-unique weights with differing values, equal-weight zero-edge
components are the declared deterministic mean rule; the variance remains
unique.

Expected validation result: the existing covariance validation gate should
remain status 0 for valid near-identical and hard inputs and preserve all
existing R4 PSD/Cauchy-Schwarz refusals.

correct_overlap is not changed by this prediction: its solve_joint call is
validate-only, so its refusal-boundary measurement remains a separate result.
