# Prerecorded intervention cost on L4

Run from an isolated directory with the previous crossover build (z),
the original corridor build (w), the four-arm NI receipt directory (q)
and this source directory (f). Export NVIDIA pointing to the toolkit.
Dependencies include g++, Python, NumPy, gzip and the Slurm live client.

```bash
set -e
bash "$f/build.sh" "$z" "$w" "$q"
(cd "$f"; sha256sum base.sha build.sh design.md job.sh select.inc setup.inc submit.sh tapes.py timing.inc) >protocol.sha
bash "$f/submit.sh"
slurm-live sacct -j"$(cat jobid)" -X -o State,Elapsed,ExitCode
```

After completion run `bash "$f/collect.sh"` to fetch logs and verify
each uncompressed digest. Audit the published dataset from its receipt
directory in the checkout with the following command.

```bash
OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python3 "$f/report.py"
```

The host inserts a replay path in the original ten-arm runner. The
250-step controls continue to use the original verification path.
The CPU records the full decision trajectory, recreates lane order
and filters batches after observing their route. Selection is retrospective.
Both focal decisions use the same workers and differ only by width.
Both widths receive separate poisoned-buffer prefix audits after the
eight measurement conditions. The matched control uses the same CUDA
kernels and a permuted background width tape. There is one intervention
and one no-intervention arm per condition. The other two or eight
slots repeat the auxiliary decision. Thus the load contrast is specific
to width alignment and does not measure the cost of removing replay.

The cell log records sequence, batch index, order, condition, auxiliary
width, votes, hits, start and stop in UTC epoch microseconds. The rest
is two vectors, first W232 then W0. Each contains all raw primary times
followed by eight diagnostic times in microseconds. These are setup,
first wave including queue initialization, StartD and join, resume,
RetryD, FinishD, overlapping probe from the fork and total. The last
two are excluded from the additive stage sum. Diagnostic events can
change scheduling. Total cost is computed on separate uninstrumented
rotations with only start and end events. Timing excludes input restore.

Conditions use bits 4, 2 and 1 for ten arms, ten repetitions and real
load respectively. Estimates average batches equally. Main effects
are high minus low averaged over the remaining factors. Interactions
are full differences of differences. Sensor values are within-window
means with equal weight per sampled window. A missing window stays
missing. Power and clocks can be device-averaged and are shared by all
arms in a window. The sensor polling interval is requested at 20 ms.
