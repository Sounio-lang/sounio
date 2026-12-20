# Repeating the panel by protocol crossover

Use an empty submission directory. Set x to this source directory,
b and w to the original four-arm and ten-arm builds, q to the original
four-arm NI receipt, and NVIDIA to the CUDA toolchain root. Requirements
include g++, GNU sed, slurm-live, Python, NumPy and Matplotlib.

```bash
bash "$x/build.sh" "$b" "$w" "$q"
bash "$x/submit.sh"
slurm-live sacct -X -j "$(cat jobid)" -o state,elapsed,exitcode
bash "$x/collect.sh"
```

The wrappers check both source and build hashes. Only the host drivers
are recompiled to accept the panel and block. Sampling and launch logic
remain unchanged. Collection uses a new directory on the same worker for
each job. Collect into the matching local submission directory.

To audit the published data, run the following commands in the crossover
receipt directory in the checked-out repository. The original receipts
supply seed membership, all probe observations and both online widths.

```bash
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 python3 "$x/report.py"
python3 "$x/plot.py"
```

Each compressed log holds a quarter of one cell. logs.sha applies to
uncompressed bytes. The first four timing slots are Value, standalone
B, Distance, standalone D in both protocols. The ten-arm logs include
Corridor, Union and four prerecorded controls. The number of timings per
slot is eight or ten. The parser verifies each repeated cohort control,
action and schedule entry before estimating the contrasts. Cell metrics
are computed from sums over the sampled sequences, not the mean of
sequence-level ratios. Matched and unmatched refer to equal and unequal
first-wave widths and divide by all ramp batches. They sum to the
Distance minus Value ramp excess.
