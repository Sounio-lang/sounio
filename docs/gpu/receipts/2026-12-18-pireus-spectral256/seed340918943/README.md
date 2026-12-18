# Forced controller response in synthetic C, seed 340918943

Panel 318, noise 8×, window 288, 4,000 observations. Score the first
250 as in the parent receipt. Jobs 41862 and 41871 ran on NVIDIA L4.
The latter includes the branch control. All three policies passed CPU
vs PTX comparison across 250 lanes each, including state after 16,
forecasts through 250 and final state. See [log](l4.log).

| Arm | (k,j)/16 | fast, velocity after 16 | SSE 17–250 | RMSE250 |
|---|---|---|---:|---:|
| Fixed16 | (12,0)/16 | 0, 0 | 117549280 | 713.73018 |
| Spec | (13,0)/16 | −142, −142 | 125447704 | 735.27812 |
| Veto | (12,0)/16 | 0, 0 | 117549280 | 713.47054 |

Both radii are below one. Lags are observations. To measure forced
response we keep the starting controller and switch the rounded AR
input to the opposite predictor for h samples starting at 17. Then
we restore the original AR input. Gain is the L2 norm of the prediction
change over 17–250 divided by the norm of the imposed input difference.
It is specific to the trajectory and forcing. [All durations](response.csv)
include the energy remaining after the forcing ends.

For h=234, starting from Fixed16 and Spec respectively, gains were
1.8674 and 1.8656. Holding each baseline's inner/outer branch sequence
fixed reduced these to 1.0232 and 1.0308. Peak changes fell from 315 to
124 and 127. Sixteen branch decisions differed, first at 45. This
offline control uses future information only on lane 237. The cumulative
Spec disadvantage began at sample 19, before those branch changes.
Even removing the correction leaves a 4,059,926 SSE gap. The native
gap after 16 was 7,898,424. Swapping only starting controller state
changed each native suffix SSE by less than 494,000.

## Causal scenario selected after seeing the seed

The native Sounio predicate reads the two fits, y15, y16 and shadow
squared error at 16. For distinct strictly contracting first-order fits
with both modeled controller errors above the upper threshold of 128,
assume Fixed16 would receive zero innovations for two observations.
Compare squared disagreement with the actual SSE saving at 16.
The projected gaps −198 and −373 give 178,333 versus 92,640 saved.
The alarm restored Fixed16 bit for bit while charging the prediction
already delivered. Actual gaps were −198 and −370. Spec still led by
335,200 cumulative SSE through 18. The scenario measures exposure,
without predicting the sign of the realized two-step loss.

The [retrospective host audit](audit.csv) replays the predicate on all
263 C acceptances remaining after the spectral veto. Only the focal
seed fired. Relative to accepting, rollback would have helped in 90,
tied in 5 and hurt in 168. Thus 89 beneficial rollbacks were missed.
This result needs fresh panels. The compiler and frozen policies are
unchanged.

## Reproduction

From the repository root with MADAROS and SPEC_BUILD as in the parent
benchmark, use an empty build directory. The frozen parent inputs are
verified by hash. The PTX and CPU intervention hooks are seed-specific.

```bash
p=$PWD/scripts/benchmarks/pireus_lift_l4/dynamic/bellman/spec15/forced
r=$PWD/docs/gpu/receipts/2026-12-18-pireus-spectral256
d=$(mktemp -d)
MADAROS="$MADAROS" bash "$p/build.sh" "$SPEC_BUILD" "$d"
cd "$d"
bash "$p/submit.sh"
python3 "$p/report.py" "$r/crossings.gz"
```

Lane 0 is the baseline, lanes 1–234 switch AR inputs, 235 exchanges
initial corrections, 236 disables correction, 237 switches AR with
the baseline schedule encoded in the input and removed before use,
and 241 zeroes the suffix to check prefix invariance.
