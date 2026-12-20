# Prerecorded Value-only B → B cost · NVIDIA L4 job 45371

The 232-tile intervention cost 110.289 µs [108.363, 112.706] over
the unsplit path on 2,939 selected batches. On the 803 ramp cases
the cost was 114.285 µs [113.039, 115.561]. Positive means slower.
Selection used the two historical panels and their realized routes.
This measures the conditional cost when B remains B, excluding the
benefit when B switches to D.

[Frozen design](../../../../../../../../../../../../../../../../../../../../../../../../../../../../scripts/benchmarks/pireus_lift_l4/dynamic/bellman/spec15/cvar512/cost/k1/dispatch/lag/hybrid/resident/stages/reuse/persist/occupancy/hybrid/overlap/asymmetric/window/two_wave/risk/value/confirm/ood/analytical/ni/corridor/cross/physical/design.md) · [Reproduce](../../../../../../../../../../../../../../../../../../../../../../../../../../../../scripts/benchmarks/pireus_lift_l4/dynamic/bellman/spec15/cvar512/cost/k1/dispatch/lag/hybrid/resident/stages/reuse/persist/occupancy/hybrid/overlap/asymmetric/window/two_wave/risk/value/confirm/ood/analytical/ni/corridor/cross/physical/README.md) ·
[Cell estimates](cells.csv) · [Effects](effects.csv) ·
[Paired observations](observations.csv) · [Raw hashes](logs.sha) ·
[Sensor trace](sensors.csv.gz)

![Stage costs and factorial effects](physical.png)

| High minus low | Mean cost change µs | Paired 95% interval |
|---|---:|---:|
| 10 vs 4 arms | 3.174 | 2.910 to 3.461 |
| 10 vs 8 repetitions | 0.393 | 0.138 to 0.655 |
| Actual vs shuffled background | 0.014 | −0.265 to 0.334 |
| Arms × repetitions | −0.529 | −1.075 to 0.062 |
| Arms × load | −0.186 | −0.617 to 0.292 |
| Repetitions × load | −0.163 | −0.652 to 0.334 |
| Three-way | −0.069 | −1.036 to 1.078 |

The same worker cubins ran in every condition. The additional arms
replayed Corridor and Union, which agree on these cases. A fixed
permutation controls the association of these decisions with current
inputs while preserving width counts within panel. Decision traces were
computed before timing. We replayed the two focal widths from VRAM
with identical zero score metadata. Eight conditions per batch were
ordered by a cyclic Williams design. Intervals are marginal paired
percentiles from 20,000 within-family resamples of whole sequence IDs.
The two panels share the resampling index. Each selected batch has equal
weight. This is one run and estimates do not capture run-to-run variance.

Instrumented first wave time fell by 588.191 µs while resume time rose
by 698.656 µs. Separate stage passes gave a total difference of 110.919 µs.
Probe timing from the fork overlaps worker execution and includes
scheduling delays. It is excluded from the stage sum. The instrumented
arm-count contrast was 1.402 µs versus 3.174 µs in the primary passes.
Instrumentation and order can affect the measured stages.

All 23,512 windows contained telemetry. The logger collected 121,010
samples at a median interval of 20 ms. The 10-arm windows had mean
SM clocks 9.731 MHz lower [−12.857, −6.803], power 0.021 W higher
[−0.024, 0.070] and temperature 0.009 °C higher [−0.005, 0.022].
Memory clock stayed at 6251 MHz. These are shared window measurements.
They cannot identify a causal effect of clocks or per-kernel energy.

As an exploratory scale comparison, the high versus low corner cost
change on ramps was +3.869 µs per selected batch. Spreading it over
all 9,600 original ramp batches gives +0.324 µs [0.247, 0.403] in
Value minus Distance units. This is far below the +2.648 µs contribution
in job 44733 after reversing its sign convention. The selected-only
replay changes the neighbors and removes online prediction. It cannot
reproduce or partition the full historical protocol effect.

Job 45371 completed in 40 min 30 s. All eight blocks passed SHA-256
verification against the worker. The two focal paths passed separate
state, decision and trace audits on each selected batch. The original
250-step harness ran 1,952 controls with 357 historical and 216 or 246
panel rollback cases, repeated across blocks. Restored state and the
Fixed16 suffix agreed bit for bit with the already charged observation
retained.
