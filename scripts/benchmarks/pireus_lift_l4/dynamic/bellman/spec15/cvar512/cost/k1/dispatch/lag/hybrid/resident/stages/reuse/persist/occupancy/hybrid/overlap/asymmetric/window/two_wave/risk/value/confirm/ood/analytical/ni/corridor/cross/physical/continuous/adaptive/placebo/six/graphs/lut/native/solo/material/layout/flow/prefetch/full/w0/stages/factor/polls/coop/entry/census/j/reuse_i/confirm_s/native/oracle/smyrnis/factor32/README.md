# GP2 fast state, three representations by two storage widths

Use a private empty directory and absolute paths. Set d to this directory
and multi to the earlier [multiregion](../multi/README.md) working set.
Use NumPy, SciPy and nvcc (CUDA 13.0.88 here). The source uses the prior
CUDA Driver API helpers. No GPU generator or Python packages are needed
on the replay worker beyond Python 3 and libcuda.

```bash
set -euo pipefail
umask 077
python3 "$d/../scale/prepare.py" "$multi"
python3 "$d/reference.py"
nvcc -std=c++17 -arch=compute_89 -ptx "$d/factor.cu" -o factor.ptx
bash "$d/assemble.sh"
```

On each device run six sequential jobs in separate directories. Each job
gets the same private bundle. For job index i from 0 through 5:

```bash
tar xzf bundle.tgz
sha256sum -c input.sha
python3 run.py "$i"
cmp expected.json observed.json
```

Return timings.csv and observed.json into l4/0 through l4/5 and gb10/0
through gb10/5. Run `python3 "$d/report.py"` in the original directory.
Keep the underlying trajectories and pool private. Reported summaries
can also be regenerated from the receipt by running report.py in a
writable copy. It checks the archived digest list against reference.sha
and reads the per-job samples in rounds.csv.

## Controls

A stores fast correction, velocity and error EMA directly. B uses
contiguous linear sum and difference pairs for correction and velocity.
C uses the PIREUS signed dyads in 16-word banks. Width applies to all
state and checkpoint words. All arms compute in i64. i32 arms check
each write including intermediate pair updates. The drive and cap fit
in signed 16-bit words. The microbenchmark replays the fast recurrence
only. Each bank is independent and a thread processes a quartet. It
uses the same CPU window pool as the preceding [scale study](../scale/README.md).
Groups cycle people modulo 26 and windows modulo 16. The 256 channels
are repeated test streams, not 256 distinct anatomical regions.

- matched uses a 16-word stride for all quartets and budgets 9 MiB of
  active state and 9 MiB of snapshots. The copy includes the padding.
  Equal width means identical work, input stream and physical footprint.
  i32 processes twice as many banks as i64.
- budget keeps those 18 MiB but uses 12-word A/B and 16-word C. A/B
  process 4/3 as many banks as C at a given width.
- fixed uses 4096 banks at natural stride regardless of width. This
  fixes work and input data and allows memory consumption to vary.

Sizes concern the state and its protection. The harness allocates
maximum-sized buffers and accesses only the selected prefix. The
initialization image, drive and audit workspace are outside the budget.

## Timing and verification

One protected launch pair copies the entire state and advances eight
steps, excluding undo. Bare advance and single-channel-per-bank undo
are timed separately. CUDA events exclude host transfer, JIT, input
generation and reference checks. A lead kernel queues each interval.
The order rotates across jobs and alternates direction. Twelve samples
per cell follow three warmups. The per-job rate is banks times channels
times eight divided by median protected time. Within each GPU the six
job log ratios provide a paired Student t interval (df 5). Pooled ratios
use equal-weight mean log ratios over sizes within each job. Intervals
are nominal and estimate run-to-run variation on one device per model.

The CPU constructs the expected full serialized buffers, including
padding. Each job compares SHA-256 of the final bare state, checkpoint,
perturbed state and selective restore in every cell. A +512 pulse targets
channel bank_index modulo channel_count in the first update. The CPU
checks target responsiveness and builds the rollback oracle by replacing
that channel alone in the clean advanced state with its starting value.
All other channels must retain their clean advances, including dyad mates.
