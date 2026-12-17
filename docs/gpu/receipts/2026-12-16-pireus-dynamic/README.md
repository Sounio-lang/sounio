# PIREUS temporal recall on NVIDIA L4

Synthetic validation of the [December 16 plan](../../PIREUS_DYNAMIC_MEMORY_PLAN.md).
[Protocol, layouts and reproduction](../../../../scripts/benchmarks/pireus_lift_l4/dynamic/README.md).
Generator, estimator, native Madaros PTX, fixtures and CPU oracle frozen
at cd907c3eb. The measured native host includes the transfer barrier from
b901749f0. The fourth layer remains the default.

## Primary endpoint

On 1012 held-out seeds, replaying V3 from the exact pre-return V4 state
gave **203.708916** RMSE over the first 250 samples of B. V4 gave
**202.300708**. The reduction was **0.6913%** (paired percentile 95% CI
**0.5730–0.8199%**), or 1.4082 units (1.1624–1.6765). Online V3 and
forked V3 had identical first-250 SSE for every stream. V4 improved
557 streams, tied 405 and worsened 50. The stored alternative was selected
on 914 streams. The remaining 98 are included. The same comparison on
return to A gave a 0.3423% gain. On novel C, online V4 **increased**
RMSE by 2.0712% (361.8005 → 369.2941).

The primary paired bootstrap resampled seed IDs 10000 times with seed
39574 within 20 fixed shape × amplitude × noise strata. Each resample
recomputed both pooled RMSEs and their ratio. No timing replica or GPU
lane replica entered the sample count. Secondary cuts are exploratory.

| Arm | RMSE on B, samples 1–250 | Replay 250 × 4000 | Replay 4000 × 250 |
|---|---:|---:|---:|
| V0 provisional scalar | 481.380 | 0.940 | 12.916 |
| V1 scalar dual | 481.380 | 0.940 | 12.915 |
| V2 one dynamic slot | 205.190 | 0.796 | 9.755 |
| V3 refit on switch | 203.709 | 0.796 | 9.758 |
| V4 recall on switch | 202.301 | 0.796 | 9.757 |
| V5 labelled reference | 63.813 | 0.805 | 11.272 |

V5 knows the regime label and uses a model from its last occurrence
from sample 1. It is a noncausal reference for recognition. V0 and V1
have the same delivered error here because the histories differ in
order and preserve the clean means. Most of the gain over V1 was already
present in V2. Comparing V4 to V1 cannot identify the effect of recall.

### Why 5% was unreachable on this panel

The first 32 errors are shared. Their pooled SSE accounts for 94.2787%
of V3 first-250 SSE. If P is this shared SSE and T is V3 total SSE,
the gain of any policy changing only the suffix is at most
`1 − sqrt(P/T)`, or **2.9028%** here. Even perfect suffix prediction
would miss the predeclared 5% screen. On samples 33–250 alone RMSE
fell from 52.1795 to 45.4646 (12.87%). This decomposition was made
after seeing the primary result. It does not change the endpoint.
A future test could vary probe length on a new panel.

## Verification and cost

* CPU job 40214 rebuilt Madaros from the repository Linux seed and
  passed the CMS example and E344/E354 negatives. All 28 prior PTX
  and 14 oracle binaries matched the retained provisional and dual
  fixtures. No repository-wide CI was run.
* Development job 40222 found that inherited gating rejected 209314
  off-spike V4 windows out of 370392 eligible windows. The common
  range gate from the protocol was used for all primary arms. It sees
  the known synthetic range and cannot establish real-world detection.
* First large fork job 40224 failed. Job 40226 reproduced mismatches in
  different lanes. The native host now completes pageable uploads before
  submitting to the nonblocking queue. Job 40227 passed the same input
  three times after that change. The failed timings are excluded.
* Job 40228 passed the nonzero-state canary and caught 12 one-bit
  mutations at their expected word on rejection or promotion. The
  intentional DIFF lines belong to that negative control.
* Timed jobs 40229, 40232 and 40236 on L4 driver 595.71.05 each passed
  48 executions. Across all three, 7210176000 i64 audit words including
  cloned forks matched CPU. All **1224000** rejected lane-windows
  preserved the previous 16 learning words exactly. The cursor advanced.
  Final live VRAM was compared separately. There were 2024 unique
  rejections per method in the 1012 streams. The larger count includes
  repeated lanes, launch paths, orders and allocations.
* Rates are Gsteps/s, medians of three job medians. Each job used 84
  synchronized host measurements per arm, method and shape after warmup
  across both orders and noise scales. Each group reads device inputs,
  runs 16 million steps and writes full audit records. Setup, capture,
  table upload, readback, CPU scoring and fork launches are excluded.
  V4 achieved 84.70% and 75.55% of paired V1 throughput. The same
  runtime-dispatched kernel reported 124 registers and zero local bytes
  per thread for the timed runs. Local memory is a driver attribute,
  not a separate hardware spill-counter measurement.

## Promotion and ablations

On clean V4 the controller swapped 851 times during first B, 918 on
return to A, 910 on return to B and 769 on C. The phase counts measure
when a swap happened. They do not prove the new model was correct.
The probe selected a known alternative on 914 returns to B. Equal fits
can yield the same prediction even when a switch occurs.

| False substitution in A | V4 false swaps in first / second exposure | Affected streams | B gain over forked V3 |
|---|---:|---:|---:|
| Shuffled, 16 windows | 0 / 0 | 0 | 0.594% |
| Shuffled, 64 windows | 640 / 822 | 903 | 0.347% |
| Genuine B prefix, 16 windows | 0 / 0 | 0 | 0.691% |
| Genuine B prefix, 64 windows | 858 / 0 | 858 | 0.691% |

Each row has 1012 streams and 2024 exposures in job 40240. V1 had
zero false swaps because these oscillations have equal means. The
32-win policy can promote a better relative fit even when neither
model is useful. In the 64-window B copies V4 scored 45.92 against
the corrupted observation and 532.23 against the hidden clean target.
An absence of a new swap during the second exposure is compatible
with a session still containing B.

Job 40239 disabled the fast correction in both dynamic variants.
V3 / V4 B RMSE became 164.890 / 163.622 (gain 0.769%). The fast filter
increased the transition error in this experiment. With session writes
disabled after the initial fit the paired B gain was 0.386%. This
prevented all later session promotions, including legitimate C.
Temporary selection was still allowed. These diagnostics were excluded
from the throughput estimates.

Job 40242 tested the two false B lengths at each of the two onsets.
Across 4 × 5 causal methods × 1012 seeds, all 20240 rolling audit
fingerprints through the final identical observation matched the
permanent-B twins. No learner received a future-duration flag. Hash
agreement is a test on these paths, not a general proof of isolation.

Job 40246 shifted boundaries by up to four windows. The extra CPU fork
at the shifted return gave a 0.7245% gain (0.6023–0.8510%). Device
validation of the continuous path covered the entire shifted trajectory.
On shuffled histories the paired loss was equal for every seed. Removing
both spikes left the primary estimate unchanged. On untransformed AR(1)
C, continuous V3 / V4 RMSE was 100.506 / 102.645.

## Decision

The positive primary effect fell below 5%. Harm on C exceeded 1%.
False swaps increased on long shuffled plateaus, and neither shape
retained 90% of the scalar throughput. Keep this an opt-in experiment.
The measurements concern these synthetic trajectories and this
coefficient bank. They do not establish a general memory advantage.

## Recheck the receipt

The archive includes raw host logs, intentional error controls, per-seed
SSE and events, and historical fixture hashes. The three timed score
files matched byte for byte, so the archive stores one copy. The
verifier checks each original job log against its score hashes. From
the repository root, with NumPy installed, run

```bash
set -eu
receipt=$PWD/docs/gpu/receipts/2026-12-16-pireus-dynamic
report=$PWD/scripts/benchmarks/pireus_lift_l4/dynamic/report.py
cd "$(mktemp -d)"
tar -xf "$receipt/evidence.tar.xz"
cp time1.csv time2.csv
cp time1.csv time3.csv
python3 "$report"
for table in validation throughput errors profile actions setup paired promotion decomposition; do
    cmp "$table.csv" "$receipt/$table.csv"
done
```
