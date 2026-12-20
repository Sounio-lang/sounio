# Direct causal value of speculative GPU dispatch

This experiment reuses the [risk runner](../README.md) and its compiled
RiskB and ContinueB kernels. Apply value.patch to the parent risk.cpp in
a separate build directory. No current probe feature chooses its own
action. The predictor observes a completed batch and sets the width for
the next batch. Initial hints use persistent B. D hints use the packed
path. The current probe remains authoritative and triggers corrections.

## Development and freezing

Use the previous riskpanel as development input. Each batch replays the
same immutable device snapshot, samples and prior probe state. Each
policy has its own history buffer and only advances on the audit. Check
equality of the observed state across width policies. The intervention
field differs by construction. For every noninitial B hint measure
Masked, Lagged and W32/W58/W116/W232/W464. The fixed-width arms use
the GPU-selected grid implementation from the previous experiment.
The first grid launches 464 CTAs and gates unneeded blocks. Separate
standalone B and D and the serial hybrid supply timing references.

Train a multi-output regression tree on all ten paired time savings
(control minus intervention, in µs). Split to depth four minimizing
joint within-leaf squared error, with at least eight observations per
leaf. Inputs use lagged S4 votes, active warps, their changes, route run
length and a frozen lookup margin from the previous risk experiment.
The split index never sees phase, dwell, age, future probes or the
outcome of the target batch. For each action subtract 10 µs and one
empirical standard error from each control-specific mean. Maximize
the smaller of these guarded estimates, using width zero unless positive.
The margin is a heuristic on dependent batches. The score in the log
is the positive part in rounded ns. No model update occurs in validation.

Masked computes the same score as Value but commits width zero.
Lagged uses the unmodified dispatcher without a scoring launch.
Device timing includes dispatch, scoring, correction, stream waits and
history handling, excluding setup, state restore, readback and audits.
Each batch starts with a shuffled order and cycles positions across
ten development or twelve evaluation timings after two warmups.
Every arm occupies each position once during development and twice
during evaluation, checked by the executable. Throughput divides total
lanes by summed batch medians. Selection regret compares the confirmed
standalone path to the faster of standalone B and D in that batch.
Total regret uses the elapsed online time instead. Ramps cover ages
−3 through 0 of the six noninitial gradual phases at each dwell.

## Reproduction

Set v to this directory and NVIDIA to the toolkit root. Populate two
independent directories with inputs listed by base.sha. prior.json
is the model from the parent receipt. Only its S4 margin LUT is reused.
The other inputs come from the parent build. Use GNU patch, g++,
Python, ptxas and slurm-live on the cluster.

```bash
set -eo pipefail
bash "$v/build.sh" dev
bash "$v/run.sh" dev
python3 "$v/report.py" --dev
cd validation
bash "$v/build.sh" ../batches.csv
bash "$v/panels.sh" 2>&1 | tee panels.log
bash "$v/run.sh"
python3 "$v/report.py"
```

The two report commands also work in the development and validation
receipt directories, respectively. The runner retains the parent risk
log format. Mode 0 is Masked, 1 through 5 are fixed widths in ascending
order and 6 is Value. The batch time order is Masked, B, Serial, Lagged,
D, then five widths (development) or Value (validation). Frozen model
SHA-256 binds the development CSV. Full 250-step controls override each
width and path for coverage. The 16-step workload uses separate
poisoned-buffer replays to audit state, traces and predictor history.

## Exploratory fixed-slack run

In another clean build directory, copy the primary validation valuepanel
to firstpanel. Run the following after the primary model is frozen.
Use a new set of panels. The source tree, leaf estimates and the
10 µs margin are unchanged. Only the empirical error discount is removed.

```bash
bash "$v/slack.sh"
bash protocol/build.sh ../batches.csv
bash protocol/panels.sh 2>&1 | tee panels.log
bash protocol/run.sh
python3 protocol/report.py
```

Run the primary and development reports from their respective receipt
directories. For the secondary receipt, generate the protocol with
slack.sh in a temporary directory, then run that protocol's report.py
from the slack receipt directory. From the primary receipt, run
`python3 "$v/compare.py"` to check tree identity, development provenance,
seed disjointness and paired savings (positive favors Value).
