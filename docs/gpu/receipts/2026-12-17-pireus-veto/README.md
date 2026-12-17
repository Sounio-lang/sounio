# Testing a recalled AR(2) predictor on eight further observations

[Protocol and implementation](../../../../scripts/benchmarks/pireus_lift_l4/dynamic/veto/README.md)
frozen at bdf8c7dae. Synthetic panel 4 has 1,012 streams disjoint from
previous panels, 20 strata, ABABC and two spikes. The comparison uses
the original N8 kernel (identical PTX hash to the prior receipt).
On a recognized switch at 8 the new kernel checks the frozen slot on
samples 9–16. If MSE exceeds four times stored variance it abstains,
refits targets 3–16 and resets fast adaptation for sample 17. All
delivered predictions count, including those preceding a veto.

## Pooled RMSE on the first 250 samples

Positive gain favors V4 retrieval over V3 refitting. V3 starts from a
copy of the V4 state immediately before each event. Both use the same
frozen-slot test. Pointwise paired 95% percentile intervals use 10,000
common bootstrap draws within shape, noise and amplitude strata.

| Event | Policy | V3 | V4 | Gain % [95% CI] |
|---|---|---:|---:|---:|
| B return | N8 | 113.550 | 113.175 | +0.3308 [0.1934, 0.4700] |
| B return | Veto | 113.496 | 113.073 | +0.3726 [0.2770, 0.4891] |
| New C | N8 | 389.029 | 389.440 | −0.1057 [−0.3917, 0.0807] |
| New C | Veto | 388.106 | 388.151 | −0.0117 [−0.0363, 0.0099] |

B retains a positive gain. Comparing continuous V4 runs directly, the
veto reduces RMSE by 0.0897% [0.0000, 0.2297] in B and by 0.3309%
[0.0449, 0.7586] in C. In B only two streams improve and 1,010 tie.
Neither triggers a veto in the return window. Previous windows can
change the starting state. In C, 42 improve, 968 tie and two worsen.
Among the 41 late vetoes in C, 39 improve and two worsen relative to
N8 (exploratory, selected after treatment). Another 810 abstain at 8.

Both policies clear the −1% practical margin against V3 in C. Both
intervals include zero. The change in the matched retrieval gain is
+0.0941 percentage points [−0.0831, 0.3632]. Evidence supports better
absolute C performance against N8. It does not establish elimination
of negative transfer. See paired.csv for the separate continuous V3
comparison and changes.csv for gain differences. Timing repeats and
tiled lanes do not add independent statistical observations.

## Reproduction

Madaros was rebuilt on CPU Slurm 40606 with focused CMS checks including
E344 and E354. L4 control 40608 passed the nonzero canary and detected
all 13 single-bit perturbations. The CPU oracle checks strict threshold
behavior, post-decision suffix changes and the 98-candidate bank.

From the repository root, replay the archived scores and timing logs:

```bash
set -eu
b=$PWD/scripts/benchmarks/pireus_lift_l4/dynamic/veto
d=$(mktemp -d)
tar -C "$d" -xf docs/gpu/receipts/2026-12-17-pireus-veto/evidence.tar.xz
(cd "$d" && python3 "$b/report.py")
```

## L4 measurements

Jobs 40609, 40613 and 40615 reproduced all score hashes and matched
2,407,200,000 CPU/PTX i64 audit words across 48 cases. All 408,000
rollback executions restored the 16 learning words with cursor advance.
These counts include tiled lanes and replays. The archive reproduces
all tables using the first score panel and the three timing logs.

Median V4 throughput in Gsamples/s across three job medians, each based
on 42 resident wall times per shape and method after warmup. Setup,
transfers and audits excluded. The L4 reported 962 MiB free at startup.

| Chains × steps | N8 replay | Veto replay | N8 async | Veto async |
|---|---:|---:|---:|---:|
| 4000 × 250 | 9.6894 | 8.6697 | 9.6259 | 8.6172 |
| 250 × 4000 | 0.79634 | 0.69060 | 0.79594 | 0.69029 |
