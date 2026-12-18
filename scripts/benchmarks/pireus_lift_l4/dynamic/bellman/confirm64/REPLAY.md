# Replaying the frozen confirmation

Run from the repository root. Use the existing Bellman build directory
from 7052b5f99 as the first argument. The original build was /tmp/bell9.
The weights and kernels are frozen. No training input is required.
Only the CPU snapshot reader is rebuilt to accept an eight-panel offset.
stage.sh checks all eleven hashes before execution. The Slurm jobs verify
them again on the allocated node. Any mismatch stops execution.

```bash
p=$PWD/scripts/benchmarks/pireus_lift_l4/dynamic/bellman/confirm64
d=$(mktemp -d)/replay
bash "$p/stage.sh" /tmp/bell9 "$d"
cd "$d"
bash src/submit.sh held
bash src/submit.sh speed
OPENBLAS_NUM_THREADS=1 python3 "$p/report.py"
```

Use the archived logs and CSVs in the receipt to repeat the analysis
without the previous executables. The reporter uses the frozen trees in
../models.json for an independent check of the realized decision ages.
The binary format, predictor and frozen error budget follow the parent
benchmark. The matched evaluation regenerates the 17-word snapshot in
the Fixed16 CPU reference. Every branch receives the identical snapshot
and samples on the L4. The host checks all 32 audit fields and the
17 updated state words against the corresponding CPU branch.

For each batch, held.csv contains its crossing records in the parent
development CSV format, then ten blocks of 16,192 rows in order Fixed16,
Gram, 8RB and forced ages 10 to 16. Each row contains the seed, event
window, decision and first-250 SSE. held.log records each block's hash.
speed.csv contains the native continuous-run score rows in speed.log
order. A throughput observation consists of 16 resident launches or
the equivalent graph replay. Only attempted samples enter the rate.
Short windows repeat 256 inputs across 4,000 lanes. Repeated lanes do
not enter the accuracy estimates. Both shapes use the same 368-window
stimulus schedule.

Bootstrap draws keep all arms and potential outcomes for a stream
together. Panel resampling uses the sums and counts of all 64 panels
so the estimator remains event weighted. The contrast is 8RB minus
reference. Gains use 100 times one minus the ratio of mean regrets.
A relative gain is undefined for an exactly zero reference mean.
The usable column counts finite replicates. No estimates are pooled
with the exploratory study.
