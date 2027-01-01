# Four to 64 fast channels

Use a private empty directory. Set d to this source directory and multi
to the private [four-region replay](../multi/README.md) with its verified
L4 traces. Requires NumPy and nvcc (CUDA 13.0.88 in the original run).
The initial run used the same build commands split between the host
and the L4 worker.

```bash
set -euo pipefail
umask 077
bash "$d/build.sh" "$multi"
mkdir reverse
cp scale.ptx drive init? expected.json reverse/
(cd reverse && python3 "$d/reverse.py" ../run.py)
for run in . reverse; do
  (cd "$run"
   sha256sum scale.ptx run.py drive init? >input.sha
   tar czf bundle.tgz scale.ptx run.py drive init? input.sha)
done
```

In each private device directory extract the corresponding bundle.
Run `sha256sum -c input.sha && python3 run.py` with the CUDA Driver API.
Retrieve observed.json and timings.csv to l4/ and gb10/ under each run.
Execute `python3 "$d/report.py"` from each run directory. Do not publish
the packed trajectories or initial states.

## Input and state

Reconstruct the unscaled GP2 fast controller's input (quantized AR
innovation less selected profile prediction) from the previous run.
Check the profile against the independent reference coefficients on
indices 16–143. Each bank starts from an actual eight-step window. A
channel group is the quartet of regions from one participant. Group g
in bank b uses person (b+7g) mod 26 and window (floor(b/26)+3g) mod 16.
Groups in one bank use different people. This is a scale fixture with
repeated windows, not a 64-region dataset.

A stores independent i64 fast, velocity and EMA. B uses a contiguous
sum/difference pair and two EMA words per pair of channels. C uses
the same signed dyads as the four-region benchmark. D uses that layout
with checked i32 stores and widened i64 calculations. E uses C and
logs two checked i32 words per channel step (old velocity and EMA
increment). Given the new state and record, subtract both velocities
from fast, restore old velocity and subtract the EMA increment. The
fixed log covers the current eight-step window. No cross-window undo.
A–D snapshot the entire fast state. All layouts restore one selected
channel per bank and keep updates to every other channel.

## Measurement

Each launch advances 4096 banks of N channels by eight steps. One thread
handles one quartet. Buffers remain resident. Time CUDA events on
one stream after an untimed lead kernel to queue work. Three warmups
and 15 rotated repetitions per cell. The second pass reverses layout
order and measures the recovery-ready region before isolated timings.
It is a sensitivity check. The two passes are not independent samples
of different cohorts or devices.

Report Gchannel-steps/s (4096 × N × 8 divided by median microseconds
and 1000). bare_Gs excludes protection. ready_Gs includes snapshot and
advance for A–D, or logged advance for E. It excludes recovery itself.
cp_or_log_us is the standalone copy for A–D and median paired difference
between logged and unlogged step for E. Independently timed intervals
need not add due to launch overhead and cache state. batch_us restores
one channel in each of 4096 banks and single_us restores one channel
in bank zero, each in one launch. At small sizes event granularity
and kernel launch dominate. No host transfer or JIT is timed.

The CPU generates expected full physical byte strings including
unused slots. Check SHA-256 digests for clean, perturbed, restored
and snapshot or inverse-log buffers. All lanes undergo real updates.
The +512 impulse is applied at step zero to channel b mod N. Every
source must respond and every other final state must match the clean
one exactly. The rollback must change the source again. Check narrow
stores for overflow, including intermediate dyad writes.
