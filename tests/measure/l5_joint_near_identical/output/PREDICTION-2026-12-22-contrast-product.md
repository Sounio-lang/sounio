# L5 joint contrast-product prediction

Status: preregistered before the next solver measurement. The original
`PREDICTION.md` and the dated difference-tree prediction remain unchanged.

Model: source contrasts will use primary sensitivities before multiplication
when the source uncertainty is shared exactly: `(sens_child - sens_parent) * u`.
This removes the remaining cancellation in `sens*u` followed by subtraction;
the covariance validation gate and the deterministic nearest-edge tree remain
unchanged.

Expected baseline result: the already passing eight-cell near-identical panel
will remain at zero joint fusions above 1% of exact fused u. Mean worst ratios
may move by a few ulps and fused-u relative errors should remain at or below
the previously observed 1.6e-6 maximum in the e=1e-9 cell.

Expected hard holdout result: the four hard cells will have zero cases above
1% for joint2/joint3/joint4, with no new R4 refusals. The tight pair outside
axis 0 will retain its private direction because its edge contrast is formed
from the primary sensitivities.

Expected limits: if source uncertainties differ between the two readings,
the fallback product difference remains subject to ordinary binary64
conditioning; any residual failures will be reported by cell and condition,
not hidden by a threshold.
