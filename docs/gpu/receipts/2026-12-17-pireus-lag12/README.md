# Early AR(2) rejection versus early refitting on NVIDIA L4

[Protocol and build](../../../../scripts/benchmarks/pireus_lift_l4/dynamic/lag12/README.md)
frozen at 4bb58826d. Panel 6 has 1,012 fresh synthetic ABABC streams in
20 strata. Predictions 1–250 include the initial eight observations and
any temporary predictor. The first two targets stay out of AR moments.

* A checks the recalled slot after observation 16.
* B checks after 10, 12 and 16.
* C checks after 12 and 16.
* D uses B's checks. After a rejection at 10, it predicts observation
  11 from 10, then 12 from 11, with the fast correction disabled.
  It fits the protected prefix at 12 and uses that fit starting at 13.

All other rejections trigger immediate refitting. The same cumulative
squared-error threshold applies at all checks. Starting from identical
state, observations and slot, earlier detection cannot change whether
the threshold is crossed by 16. The CPU reference checks this at the
two events. Continuous runs can differ due to earlier windows.

All intervals are pointwise 95% paired bootstrap intervals based on
10,000 common stratified seed draws. Positive gain is a reduction in
pooled RMSE. Tables distinguish continuous V4 comparisons from V3
refits cloned from each V4 state immediately before B and C.

## Paired accuracy

At B return every policy has the same first-250 SSE for each stream.
V4 RMSE is 111.83357 against 112.18079 for the corresponding V3 fork,
a gain of 0.30952% [0.24852, 0.38138]. One rejection at 16 is shared
by all four policies.

| Policy | Novel C V3 fork | Novel C V4 | V4 gain vs A in % [95% CI] |
|---|---:|---:|---:|
| A | 395.02003 | 394.92551 | Reference |
| B | 395.36598 | 395.25965 | −0.08461 [−0.21385, −0.00119] |
| C | 395.07840 | 394.97584 | −0.01274 [−0.04426, 0.01040] |
| D | 395.07686 | 394.97045 | −0.01138 [−0.04148, 0.01104] |

D improves over B by 0.07317% [0.00339, 0.18961]. C improves over B by
0.07180% [0.00327, 0.18719]. D improves over C by only 0.00137%
[0.00010, 0.00312]. Thus most of the observed improvement over B is
also available by simply waiting until 12. D versus B bundles a delayed
fit and a temporary predictor. D versus C holds fit timing at 12 for
the early cases and changes the two interim predictions.

At novel C, 803 streams initially abstain and 36 reject later. A rejects
all 36 at 16. B and D reject 9, 9 and 18 at 10, 12 and 16. C rejects
18 each at 12 and 16. Exactly nine streams differ between B and D.
D improves seven, worsens two and ties 1,003. The same counts hold
against C. The exploratory leave-one-stream-out range for D's gain
against B is 0.02205% to 0.07540%. Against A the sign can change.
The sparse differences, multiple pointwise comparisons and synthetic
design limit generalization. A has lowest observed RMSE. The D vs A
interval includes zero. The sign of B vs A reversed from panel 5.

## Reproduction

CPU Slurm 41014 rebuilt Madaros and passed focused CMS checks including
E344 and E354. A and B PTX matched the prior binaries byte for byte.
L4 control 41023 passed a nonzero canary and caught all 13 one-bit
faults. The original 8 GiB control request 41017 was cancelled while
pending. The jobs used 4 GiB instead, without affecting panel sizes.
The reference checks 2,800 prefix cases plus targeted threshold and
suffix tests.

Extract the first panel and all timing logs from the repository root:

```bash
set -eu
b=$PWD/scripts/benchmarks/pireus_lift_l4/dynamic/lag12
d=$(mktemp -d)
tar -C "$d" -xf docs/gpu/receipts/2026-12-17-pireus-lag12/evidence.tar.xz
(cd "$d" && python3 "$b/report.py")
```

## L4 measurements

Jobs 41025, 41028 and 41030 reproduced the per-stream scores across
96 cases. All 4,814,400,000 audited CPU/PTX i64 words matched.
816,000 rollback executions restored all 16 learning words bit for bit
with cursor advance. Counts include tiled lanes and repetitions. All
CSV tables reproduced from the archived evidence.

Median V4 throughput in Gsamples/s across three job medians (42 groups
per method and shape per job, resident wall time excluding setup,
transfers and audits). The L4 reported 962 MiB free at startup.

| Policy | Replay 4000 × 250 | Replay 250 × 4000 | Async 4000 × 250 | Async 250 × 4000 |
|---|---:|---:|---:|---:|
| A | 8.62121 | 0.690358 | 8.55347 | 0.690014 |
| B | 8.59983 | 0.690361 | 8.55407 | 0.689858 |
| C | 8.51427 | 0.687299 | 8.42843 | 0.687122 |
| D | 8.13371 | 0.645837 | 8.07177 | 0.645419 |

For this panel A remains a reasonable baseline. D costs 5.65–6.45%
in replay throughput versus A with no established accuracy advantage.
