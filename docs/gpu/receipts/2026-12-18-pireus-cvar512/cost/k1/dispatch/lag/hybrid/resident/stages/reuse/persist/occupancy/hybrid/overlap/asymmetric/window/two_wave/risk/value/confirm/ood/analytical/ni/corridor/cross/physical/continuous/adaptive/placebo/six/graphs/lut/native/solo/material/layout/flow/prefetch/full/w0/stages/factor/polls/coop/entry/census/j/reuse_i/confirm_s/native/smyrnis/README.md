# Native GP2 transfer · 2027-01-01 UTC

The frozen dispatch experiment was repeated as a control using the same
native Sounio hosts, cubins, policy, schedule and five panel manifests.
The original C++ oracle is absent. The synthetic transfer set contains
20,480 new, unfiltered seeds in five disjoint panels. The second transfer
uses the pre-fMRIPrep S4 bilateral insula signals from OpenNeuro ds000102.
The 52 run files and two metadata files passed the local provenance
checks. No participant series are included in this receipt.

Protocol SHA-256 recorded before execution at 04:21:32 UTC
`48b962accd4b190fb83264a65e77458c20702ff12a72452eb816ee79e32526ad`.
See the smyrnis directory under the native benchmark oracle for the
protocol, build, staging, score and replay scripts.

## Error and rollback

[Paired results](accuracy.csv) use pooled sample RMSE with 50,000 paired
bootstrap draws, stratified by synthetic panel or resampled over 26
participants. Negative deltas favor H16K1. Fixed16 is the GP2 reference
with the decision deferred until observation 16. Last predicts the last
observed sample. All three use identical observations and starting lags.
The synthetic units and real-signal SD units are not interchangeable.

|Input|H16K1|Fixed16|Last|H16K1 minus Fixed16 [95% CI]|H16K1 minus Last [95% CI]|
|---|---:|---:|---:|---:|---:|
|Frozen|215.6233|215.7036|200.8694|−0.08033 [−0.11236, −0.05673]|+14.754 [14.220, 15.295]|
|New|387.7043|387.7045|328.1604|−0.000228 [−0.000578, +0.000007]|+59.544 [57.165, 61.977]|
|Insula|0.93666|0.93666|1.02066|0 [0, 0]|−0.08400 [−0.11555, −0.04971]|

The frozen selection enriches for refits. The new set produced 12 rollbacks
and six accepted speculations, versus 1,151 and 986 on the frozen panels.
The small improvement over Fixed16 did not replicate on unfiltered cases.
Persistence won on both synthetic sets. For the real series both GP2
predictors improved over persistence in 22 of 26 participants, with
identical errors to each other and no eligible speculative decisions.
No natural fMRI rollback was observed. Each panel additionally tests the
same 357 positive control rollbacks in 21,835 cases. Count them only once.

Run 1 supplies the mean, sample SD, two 73-TR warmup windows and starting
lags. The score uses all 146 Run 2 samples per participant quantized to
1/128 of a Run 1 SD, including the prediction actually issued on a veto.
The 104 trailing zeros required by the 250-step audit are excluded from
RMSE. No terminal padded state is reused. These are technical predictions
on one ROI, without a clinical endpoint or an independent biological
replication. The GP2 controller differs from the chiral SSM evaluation.

The first L4 insula attempt failed before timing. The frozen PTX selects
the output ring slot with w modulo 16, but the mirror audits slot zero.
Rebasing the warm epoch from 2 to 16 changed only the epoch labels in
the bank, preserving all predictions, scores and eligibility. See the
[regression check and initial failure](epoch.txt). No cubin was changed.
The first queued GB10 insula package was withdrawn before execution.

## Timing

[Throughput and paired contrasts](throughput.csv) use measured wall times
for ISSI and SIIS with the four-slot controls retained. Resample the same
panel and sequence-family indices across devices and conditions in 50,000
draws. I and S differ only in dispatch. Timing covers 16-step decisions
with 65,536 lanes. Each workload has five schedules of 22,016 batches,
plus two audit batches per panel. The frozen control targets eligibility
densities. Transfer panels cycle their own cases with randomized offsets
and warp permutations. Only 26 real cases are replayed for timing, with a
small cache footprint and no eligible lanes. Differences in dispatch cost
are therefore conditional on the workload and do not measure new subjects
processed per second. Each observation contributes once to the RMSE.

The L4 ran in pods gp2-0101-control, gp2-0101-novel and gp2-0101-bold2.
The [initial Slurm records](initial.psv) include the GB10 control,
synthetic generation and CPU bank/map references. The preflight CPU
request 64528 was cancelled before allocation. The data preparation
uses verified input files and native x86-64 fixture generation. Both
devices independently run native CPU bank and map generation. The
transfer score programs check SSE digests before CUDA Graph execution.
The frozen CPU bank was independently rescored with the same bank hash.
All checks include 17 state words and the full issued prediction trace.
The separate rollback comparison against Fixed16 excludes the speculative
prediction itself. Recompute throughput by running timing.py in this
directory. Regenerating accuracy requires the local dataset and manifests.

## Final device comparisons

All 30 successful panels passed the five audit stages. Decompressed
groups and CPU oracle logs were byte-identical between architectures
for every corresponding panel. H16K1 and Fixed16 scores were computed
from the native bank and matched the reference score digests on both
transfer workloads. There were no observed CPU/PTX differences in the
checked states, result rows or predictions. The L4 launch rejected an
unaligned preliminary fixture as documented above.

|Condition|L4 I / S M decisions/s|GB10 I / S M decisions/s|GB10 vs L4, I [paired 95% CI]|
|---|---:|---:|---:|
|Frozen|87.602 / 87.637|99.373 / 99.354|+13.44% [13.05, 13.93]|
|New synthetic|123.206 / 123.186|116.347 / 116.355|−5.57% [−5.89, −5.28]|
|Insula replay|151.891 / 151.902|134.622 / 134.577|−11.37% [−11.62, −11.14]|

Every S vs I throughput interval spans zero. The change in device order
is descriptive. The GB10 control used Spark 3c59 (64527), while the
two transfer conditions ran on Spark 8e54 in [job 64770](transfer.psv).
Queued copies 64559 and 64623 were cancelled before allocation. The
transfer job took 02:05:56 and the paused inference service returned
HTTP 200 after restoration. Different boards, service loads and run
times are not resampled by the paired schedule bootstrap. It measures
variation across the tested schedules, not a population of devices.

The architecture build manifests describe the final aligned version.
The new synthetic run used the earlier epoch-2 allowance in the transfer
bank and score programs. Its records all use epoch 288. The alignment
change applies only to the insula records. The frozen control packages
are unchanged. Device-specific runtime manifests identify executed
binaries. Run timing.py followed by `sha256sum -c replay.sha` here.
