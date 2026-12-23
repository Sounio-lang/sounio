# L5 exact-axis reconstruction prediction

Status: preregistered before the next corpus run. Earlier prediction files
remain unchanged.

Model: if the solved axis weights are exactly one for one axis and zero for
all other axes, the fused value is copied from that axis rather than evaluated
as `value_0 + sum(weight*(value_i-value_0))`. This is the canonical identity
case and removes only an avoidable floating-point subtraction/addition.

Expected result: the existing exact-observation numeric witness returns its
bit-exact mean and the full run-pass corpus has no new failure; the measured
near-identical and hard tables remain unchanged.
