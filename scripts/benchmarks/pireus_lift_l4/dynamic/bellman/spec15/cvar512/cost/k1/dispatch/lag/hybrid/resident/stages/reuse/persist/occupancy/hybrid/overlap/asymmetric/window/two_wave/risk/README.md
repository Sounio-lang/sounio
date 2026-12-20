# Causal B miss prediction on L4

Train a shallow decision tree on the three preceding development
receipts (two_wave, window and asymmetric, primary logs only).
At batch t the current probe has finished. Only when it confirms B,
estimate how likely the next decision is D. Use the probe's vote count,
active warp count, both first differences, consecutive route length
and a margin derived from the frozen S4 table. The margin is the
difference between nearest D and nearest B squared distances in
normalized probe coordinates, scaled by 10,000. A lookup table covers
all 129 × 5 combinations. Age is available for training but no split
in the frozen tree uses it. No dwell, schedule position, current batch
label or future sample enters the decision for that batch.

The tree uses Gini gain, depth at most five, at least ten records
per leaf and Laplace smoothing. Freeze leaf scores in units of 1/100000.
Minimize expected time using measured B hit and miss differences
relative to Lagged in job 43552 (real transitions only). Risk32 and
Risk232 each compare one size against zero. Adaptive compares all
three. Zero means keep persistent B. A D hint always uses packed D.
Reset history at each schedule start and use initial B with no alert.

Predict.ptx runs on one thread after each online risk replay, inside
the CUDA event pair. This includes even the last prediction of each
schedule. Six words of device history contain route, width, score,
votes, active warps and run length. Only the independent audit advances
history between batches. The CPU evaluates the tree for verification
only. The current S4 probe always confirms or corrects the hint.

The GPU chooses the width without host readback. A 464-block first
grid gates excess CTAs on entry and takes one tile per active block
when flagged. The second grid resumes from the cursor after the join.
Zero-width uses a persistent loop and only corrects a D miss on B.
This differs from physically launching W blocks in the development
sweep. Lagged runs its original kernels without a predictor.

## Replay

Set r to this directory, dev to the two_wave receipt and NVIDIA to
the toolkit root. Use a clean copy of the parent build inputs in
base.sha including waves.cpp and wavespanel. Rebuild the former with
the parent freeze script if needed. Requires GNU patch, g++, Python,
ptxas and slurm-live access to the cluster L4.

```bash
set -eo pipefail
bash "$r/freeze.sh" "$dev"
bash "$r/panels.sh" 2>&1 | tee panels.log
bash "$r/run.sh"
python3 "$r/report.py"
```

The last command also works inside the receipt. Logs keep the parent
batch schema with nine timings per arm in Risk32, B, Serial, Risk232,
D, Adaptive, Lagged order. Risk lines carry mode, hint, confirmed path,
incoming score and width, first and final cursors, outgoing score and
width and the full-control flag. Full controls override widths for
path coverage. The report replays the frozen tree and cost comparison
independently from recorded probes. Throughput uses summed batch
medians. Capture the entire online interval including stream waits,
routing and predictor state handling, excluding setup, restore,
instrumentation and readback. The 144 ramp batches use ages −3 to
0 of noninitial gradual phases. Total regret is online elapsed time
minus the faster standalone path. Selection regret substitutes the
confirmed standalone time. BD_real and BB_real omit initial hints.

## Exploratory masked control

After the primary run, execute bash "$r/ablate.sh" from its build
directory. Run the primary report first, then run
`(cd ablation && python3 "$r/report.py" --ablation)`.
The report checks schedule, seed payload, probe sequence, model
outputs and hashes against the primary experiment. Only the runner
and predictor binaries change. Every risk arm uses the same predictor
in this replay. Masked computes the same score but stores zero for
the action. Eight timed rotations of a seeded shuffled permutation
give every arm each launch position once per batch. This balances
position without guaranteeing equal clocks or cache state.
The effects file uses Lagged as reference in the primary run and
Masked in the exploratory run. A negative difference saves time.
The latter comparison measures enabling actions with the same risk
machinery. Masked versus Lagged includes kernel and history changes
in addition to scoring, so it cannot isolate the predictor kernel.
