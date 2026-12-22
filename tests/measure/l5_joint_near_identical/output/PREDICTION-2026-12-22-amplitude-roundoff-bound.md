# L5 amplitude reconstruction prediction

Status: preregistered before the next solver measurement. Earlier prediction
files remain unchanged.

Model: after reconstructing each fused source amplitude from the reference and
tree edge contrasts, classify a result whose magnitude is no larger than the
forward-error bound for the finite binary64 sum as zero. The bound is derived
from the standard `gamma_m` bound for at most five multiplication/addition
terms (using binary64 unit roundoff), not fitted to a test input. This removes
spurious surviving source slots in exact cancellations such as P+R while
retaining a private component larger than its representational error.

Expected result: the existing eight-cell baseline remains at zero above 1%
and the capacity and numeric ADR witnesses return to their base statuses. The
hard family remains unchanged in its genuinely ill-conditioned joint3/joint4
cells; joint2 remains at zero above 1%.
