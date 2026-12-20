# Seven frozen dispatch policies on L4

See [pre-registered design](design.md) and [parent build](../README.md).
Use the parent build inputs in base.sha, including the primary value.cpp,
the original risk model (prior.json), the fixed-margin value model
(model.json), and both previous valuepanel files (oldguard, oldslack).
The two trees are loaded directly. The build never calls a fitter.
Export NVIDIA pointing to the toolkit. Set c to this source directory.

```bash
set -eo pipefail
bash "$c/build.sh"
bash "$c/panels.sh" 2>&1 | tee panels.log
bash "$c/run.sh"
OPENBLAS_NUM_THREADS=1 python3 "$c/report.py"
python3 "$c/plot.py"
```

Run in an isolated build directory with GNU patch, g++, ptxas,
slurm-live, Python, NumPy and Matplotlib. The final two commands can
run directly from the receipt. Use the parent C++ CUDA Driver runner
with the PTX predictor and previously compiled sm_89 worker kernels.
The same predictor kernel handles both trees, with a mode branch for
Risk-W232. Value scores are the positive saving above 10 µs in ns,
before the other policy gates. Risk scores retain the original
probability scale. Masked computes Value and suppresses its action.
Lagged skips the predictor. All arms confirm the current S4 route.

The sequence line records a sequence ID, hot and cold record counts
and their indices into the seed file, hot first. Each sequence has
separate records and RNG seeds, a fresh B hint and a reset history.
Each batch starts from the same snapshot across arms. The timing
order in the log is Masked, standalone B, Serial, Lagged, standalone D,
Risk232, Value10, Value20, Value30, ValueW232. The executable shuffles
the actual order per batch and rotates it across ten timed replays
following two warmups. Times include prediction, history, routing and
correction, excluding snapshot restore, setup and audit readback.
Independent poisoned-buffer replays check the state, trace, queue
and next prediction. The six predictor modes in risk lines follow
the order above excluding B, Serial, Lagged and D.

Each row of sequences.csv contains accumulated times in µs within
a sequence (all batches or just ramps). Rates divide total decisions
by total time, using per-batch medians. Bootstrap entire sequences
within fixed dwell and shape strata. This preserves batch weights and
the mix of sequence lengths. Only 24 gradual sequences contribute
ramp measurements. Regret subtracts the time of the faster standalone
worker in each batch. The oracle cancels in paired differences, so
ramp saved_us is also paired regret reduction. Actions.csv shows the
conditional savings without confidence claims. The equivalent variants
are separate measurements and must not be pooled as independent data.
