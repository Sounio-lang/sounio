# GP2 fast state 3 × 2 · 2027-01-01 UTC

Six separate Kubernetes Jobs on one L4 and six Slurm tasks on one
GB10 (65511_0–5). The earlier array 65505 failed to stage the module
before measurement. The L4 build pilot is also excluded. See audit.csv
for identities and digests. Sources and reproduction are under
confirm_s/native/oracle/smyrnis/factor32. Protocol SHA-256 before runs
`5873b07d9725e8d8dc7e950a40bde6098804c582b7734bc905f205b963c88e1e`.

A independent, B contiguous linear sum and difference, C PIREUS signed
dyads. Suffixes denote storage width. All compute in i64 and check i32
stores. Throughput includes a full checkpoint and eight updates, excluding
recovery. Measurements are CUDA events on resident data. Windows are
replayed from the four-region dataset with repetitions for scaling.

## Paired C32 vs B32 protected throughput

| State and checkpoint regime | L4 gain [95% CI] | GB10 gain [95% CI] |
|---|---:|---:|
| matched, 18 MiB, same work and 16-word stride | −0.17% [−0.37, +0.03] | −0.02% [−0.35, +0.30] |
| budget, 18 MiB, natural stride | −6.77% [−6.90, −6.65] | −5.54% [−6.37, −4.69] |
| fixed, 4096 banks, natural stride | −6.22% [−6.38, −6.05] | −21.61% [−23.60, −19.56] |

No aggregate C32 speed advantage emerged. Natural B32 requires 24
bytes per channel with checkpoint versus 32 for C32. With the same
budget B32 fits a third more streams. Matching strides instead fixes
the total channel count within a width as bank width changes. At 64
channels the matched GB10 estimate was +1.27% [0.45, 2.10], but
the natural budget comparison was −5.34% [−6.42, −4.24]. Treat
individual sizes as exploratory. The matched comparison of i32 with
i64 changes the number of concurrent banks as well as storage width.

Every job passed 432 CPU buffer digest checks on 108 configurations,
with 677376 selective restores, 50047488 protected channel states and
zero narrowing failures. These are repeated correctness tests.
No hardware counters or end-to-end model throughput are inferred.

The 12 post-warmup rounds are reduced to one median per cell in each
job. Compute a paired log throughput ratio per job and average over
sizes within jobs for pooled estimates. Back-transform a Student t
interval over six jobs, df 5. Intervals describe run variability on
each device and are nominal. No equivalence margin was specified.

- rounds.csv contains the event samples and jobs.csv the job medians.
- summary.csv gives geometric mean Gchannel-steps/s and job intervals,
  bare throughput and median batch recovery time in microseconds.
- ratios.csv gives paired percentage changes and intervals.
- reference.sha, input.sha and audit.csv identify the frozen inputs
  and CPU and GPU verification digests.
