# Can a longer causal horizon catch seed 748815263?

Synthetic C window 288, panel 707, length 250, noise 8×. The original
two-veto policy retained the age-15 fit (14/16). Fixed16 used 11/16.
At sample 16 the speculative and conservative errors squared were
1,520,289 and 2,893,401. The saving S was 1,373,112.

## Design

L4 job 42220 replayed both predictors on the same synthetic paths before
running the real suffix. Lane 0 generates 16 observations recursively
from the conservative fit with zero innovation. Lanes 1–16 replay the
16 cyclic shifts of the observed prefix. Other lanes are padding.
Both controllers run their integer update on each hypothetical input.
The rebuilt Madaros host scores only hypothetical observations and
forecasts plus the paid losses. The PTX forecasts are checked bit for
bit against the C++ forecast buffers used by the host. The projection
uses no observations after 16. The shadow paths simulate the alternatives
before committing. This harness does not implement a production gate.

| Horizon | Zero-innovation energy | Share of S | Real energy | Real excess SSE after 16 | Real net excess including 16 |
|---:|---:|---:|---:|---:|---:|
| 2 | 210809 | 15.35% | 332489 | 753955 | −619157 |
| 4 | 477074 | 34.74% | 492995 | 1215877 | −157235 |
| 8 | 508697 | 37.05% | 601669 | 822967 | −550145 |
| 16 | 511204 | 37.23% | 923989 | 1992795 | 619683 |

No tested energy exceeded S, even taking the worst prefix rotation.
For speculative forecast s, conservative f and target y, excess SSE
is the sum of (s−f)² plus 2(s−f)(f−y). The cross term is 1,068,806 at
horizon 16 on the actual suffix. Net disadvantage first appeared at
sample 19, reversed at 20 and stayed positive from 28. Real disagreement
energy alone first exceeded S at 61.

The maximum signed excess loss among rotations exceeded S at horizons
8 and 16 (one and three votes of sixteen). These scenarios are correlated
stress tests, without a probability interpretation. Their mean did not
trigger. An unconditional rollback control retained the forecast at 16
and matched Fixed16 boundary state, forecasts 17–250 and final state.
RMSE250 was 728.14367 for acceptance, 688.37954 for Fixed16 and 684.37851
for the control. No policy was changed.

## Retrospective audit

CPU job 42222 regenerated all 514 C acceptances that survived both
previous vetoes and verified the original scores. For each hypothetical
rollback, the change equals Fixed16 SSE minus S minus accepted SSE.
Positive change counts as a false veto. The 8-step worst-loss rule
would have helped 107, hurt 61 and tied once. At 16 steps those counts
were 116, 63 and 1. The 16-step mean-loss rule helped 36 and hurt 5,
missing this seed. These exploratory results reuse the discovery cohort.
The raw projections and all tested rules are in [horizons](horizons.csv)
and [tradeoffs](tradeoffs.csv). The smooth-energy audit compares the
energy threshold alone without the earlier outer-branch restriction.

## Reproduction

From the repo root with the spec15 build and rebuilt MADAROS:

```bash
p=$PWD/scripts/benchmarks/pireus_lift_l4/dynamic/bellman/spec15/horizons
r=$PWD/docs/gpu/receipts/2026-12-18-pireus-factor512
d=$(mktemp -d)
MADAROS="$MADAROS" bash "$p/build.sh" "$SPEC_BUILD" "$d"
cd "$d"
bash "$p/submit.sh"
bash "$p/cohort.sh" "$r/crossings.gz"
python3 "$p/report.py" "$r/crossings.gz"
```

The last command also works in a copy of this receipt. Forecast CSV rows
contain 250 observations, 24 boundary words and 250 predictions. Alert
columns are lane, horizon, saving, energy, excess SSE and the corresponding
two threshold bits. Cohort columns are seed, horizon, saving, rollback
SSE change, smooth energy, maximum rotation energy, sum of 16 rotation
excess losses and number exceeding S.
