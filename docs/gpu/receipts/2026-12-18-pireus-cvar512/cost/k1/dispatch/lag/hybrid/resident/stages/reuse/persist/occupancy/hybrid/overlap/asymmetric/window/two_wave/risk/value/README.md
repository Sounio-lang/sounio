# L4 counterfactual intervention value

[Implementation](../../../../../../../../../../../../../../../../../../../../../scripts/benchmarks/pireus_lift_l4/dynamic/bellman/spec15/cvar512/cost/k1/dispatch/lag/hybrid/resident/stages/reuse/persist/occupancy/hybrid/overlap/asymmetric/window/two_wave/risk/value/README.md) · [Development](development/summary.csv) ·
[Frozen primary tree](model.json) · [Primary summary](summary.csv) ·
[Primary log](value.log) · [Exploratory tree](slack/model.json) ·
[Exploratory summary](slack/summary.csv) · [Paired savings](effects.csv)

## Counterfactuals and prospective decision

Job 43607 ran 1,872 matched 65,536-lane synthetic batches on NVIDIA L4
using the prior 647-case risk cohort for development. Lagged, Masked
and the five fixed widths shared input, future samples, S4 observations
and the same initial device snapshot. The additional B, D and Serial
arms provide timing references. Each arm occupied every launch
position once per batch. Counterfactual labels are paired timing
differences from the same batch, subject to timing noise. Widths
change scheduling only. This evidence does not establish causal effects
on an external scientific outcome.

The 1,059 noninitial B hints included 25 B misses. W32 saved 391.59 µs
versus Masked on those misses but cost 101.67 µs more per batch across
the full schedule. Commit e3fa6a4407 recorded the fitting rule. The
tree predicts savings for each of five actions versus both references.
The minimum across controls after deducting 10 µs and one empirical
standard error was negative for every action in every leaf. Even the
best leaf's best guarded value was −50.39 µs. Consequently the deployed
primary mapping is constant zero, and the assembler may simplify it.
The runner still charges a prediction launch every batch.

## Primary validation

Commit a593779e9d froze the model before CPU jobs 43615–43618 generated
panels 1920–1935 with 694 unique cases. Job 43619 alternated six arms
for twelve timings per batch after two warmups, each arm occupying
each position twice. The 144 ramps cover ages −3 through 0 of each
noninitial gradual transition. The paired totals include all dispatch
and prediction work, excluding initial restore and separate audits.
Throughput divides total decisions by summed batch medians.

| Policy | M decisions/s | µs per batch | Ramp total regret µs |
|---|---:|---:|---:|
| Lagged | 97.53 | 671.99 | 85.91 |
| Masked | 97.84 | 669.84 | 87.12 |
| Value | 97.78 | 670.24 | 86.96 |

There were zero interventions. Masked and Value took the same actions
on the same kernels, so their timing differences cannot be credited
to learned decisions. Ramp selection regret was 17.36 µs for all arms.

## Exploratory fixed margin

After observing universal abstention on the training leaves, commit
ed6fc8b142 froze the same leaf means with just the 10 µs guard.
Two leaves selected actions (W232 and W464). CPU jobs 43620–43623
generated independent seed IDs in panels 1986–2001. The 673 cases
were checked against the primary IDs and eight preceding cohorts.
Job 43625 used the same balanced schedule on these new inputs.
Compare policies within each job. Neither the schedule structure nor
the regime family was held out, and lanes reuse synthetic records.

| Policy | M decisions/s | µs per batch | Ramp total regret µs |
|---|---:|---:|---:|
| Lagged | 97.32 | 673.40 | 102.79 |
| Masked | 97.67 | 671.01 | 85.26 |
| Value | 97.72 | 670.64 | 81.02 |

The selection component was 19.09 µs for all policies. Value saved
4.25 µs per ramp batch against Masked and 21.78 µs against Lagged.
Against Masked, the six dwell-specific ramp savings were +22.09,
+7.02, +24.65, −17.89, −20.43 and +10.07 µs (ascending dwell).
Averaged across the entire experiment the difference against Masked
was only 0.37 µs per batch. All 24 interventions together saved
1.413 ms, offset by 0.720 ms slower execution across the 1,848
unflagged batches. Timing differences persist even for identical actions.

| Intervention | Count | Mean guarded score µs | Mean savings vs Masked µs | Wins |
|---|---:|---:|---:|---:|
| W232 | 15 | 28.53 | +116.50 | 11 |
| W464 | 9 | 4.65 | −37.19 | 1 |
| Both | 24 | 19.58 | +58.87 | 12 |

Value acted on 12 of 28 noninitial B misses and 12 B hits. The former
saved 212.48 µs on average and the latter cost 94.75 µs against Masked.
The width breakdown is post hoc. The small sample and differences
between inactive arms do not establish a throughput advantage.

## Integrity

Jobs 43607, 43619 and 43625 passed 200, 80 and 80 full 250-step
controls respectively. The original 357 rollbacks and 9 development,
12 primary and 11 exploratory rollbacks matched Fixed16 state and
suffix bit for bit. The already emitted prediction at observation 16
remains charged. Each job passed separate poisoned-buffer 16-step audits
on all 1,872 batches, including CPU/PTX state, decision fields, risk,
trace, score, width, queue and history checks. Offline replay confirmed
decision chronology and both trees' common development hash.
