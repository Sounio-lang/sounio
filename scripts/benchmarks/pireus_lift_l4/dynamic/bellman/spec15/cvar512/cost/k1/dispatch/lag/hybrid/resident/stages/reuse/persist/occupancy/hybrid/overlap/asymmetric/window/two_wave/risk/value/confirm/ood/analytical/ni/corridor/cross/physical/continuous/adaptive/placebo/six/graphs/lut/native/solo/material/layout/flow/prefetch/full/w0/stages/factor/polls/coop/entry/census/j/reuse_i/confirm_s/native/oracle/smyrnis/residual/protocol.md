# AR(2) residual ablation

Retrospective replay of the same 26 S4 bilateral insula pairs, Run 1
mean and sample SD, signal quantized in 1/128 SD. Reuse expanding
affine AR(2) exactly. Generate prequential calibration errors starting
at zero-based TR 32 of Run 1. Fit only on observations strictly before
each forecast. Round innovations to nearest integer, ties to even, for
the controllers. Add issued corrections to the unrounded AR forecast.

Four arms use no correction, scalar EWMA (1/8, signed nearest with ties
toward positive infinity), GP2 Fixed16 on innovations, and the same GP2
with causal gate and selective rollback. Fixed16 avoids introducing a
second speculative policy. Warm both GP2 arms identically on two windows
of 57 Run 1 innovations. Carry the scalar warm state too.

Initialize gate evidence at zero at the Run 2 boundary. Issue GP2
correction c only if previous evidence is positive. After observing
innovation r, compute g = r^2 - (r-c)^2 even when closed. Update evidence
as floor(7*evidence/8)+g. On open steps with g<0 restore the pre-update
fast correction, velocity and error EMA bitwise, retaining the issued
loss. Observation history, evidence, AR and scheduled GP2 profile
selection advance. Audit before any scheduled profile reset.
Score the 146 Run 2 samples including losses preceding rollback.
Primary contrasts are both GP2 arms versus AR(2). Bootstrap pooled RMSE
and paired differences by subject, 50000 draws, seed 59273, percentile
95% intervals, nominal. No tuning or model selection from Run 2.
