# L5 joint near-identical prediction

Status: preregistered before compilation, generator execution, or Slurm measurement.

Model: the sequential path uses the explicit near-zero difference calculation in
`difference_weight`, so I expect no `|m-M| > 0.01 u` cases. The joint path
diagonalizes an increasingly ill-conditioned covariance and then reconstructs a
weighted mean. I expect the first material disagreements at `e=1e-6`, a sharp
increase at `e=1e-7` and below, and the largest rate for four joint operands.
The exact reference uses source amplitudes and residual variances, not the
stored `total_u`; an alternate diagonal using stored `total_u^2` should not
change the qualitative conclusion.

Expected share above 1% of exact fused `u` (200 random problems per cell):

| e | fuse_seq | fuse_joint2 | fuse_joint3 | fuse_joint4 |
|---:|---:|---:|---:|---:|
| 1e-2 | 0.00 | 0.00 | 0.00 | 0.00 |
| 1e-3 | 0.00 | 0.00 | 0.00 | 0.00 |
| 1e-4 | 0.00 | 0.00 | 0.00 | 0.00 |
| 1e-5 | 0.00 | 0.01 | 0.03 | 0.05 |
| 1e-6 | 0.00 | 0.02 | 0.15 | 0.35 |
| 1e-7 | 0.00 | 0.45 | 0.75 | 0.90 |
| 1e-8 | 0.00 | 0.70 | 0.90 | 0.98 |
| 1e-9 | 0.00 | 0.90 | 0.98 | 1.00 |

Expected status refusals and exact singular systems: zero for generated cells;
the hand-made decimal cases should be status 0 and nonsingular. These are
expectations only; refusals, singularity, and worst ratios will be reported
separately from disagreements.

Expected diagnosis: inferred numerical loss in the Jacobi/eigenvector path or
the subsequent weighted-mean reconstruction, localized by comparing the
recorded Sounio mean and uncertainty with the exact GLS result. No source file
will be modified by this measurement.
