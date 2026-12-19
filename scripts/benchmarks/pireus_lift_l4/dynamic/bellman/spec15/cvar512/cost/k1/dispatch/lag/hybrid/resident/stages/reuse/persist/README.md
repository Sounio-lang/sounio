# Persistent H16K1 dispatch in registers

This specialization of the [prefix experiment](../README.md) uses the
frozen GateMax PTX as input. It keeps the owner thread and its live
prefix across the H16K1 validation. No 30-word checkpoint crosses
global memory. The prefix covers all 65,536 lanes once. Only a tile
of 256 lanes must be simultaneously resident per CTA. A shared
counter and an atomic global work index distribute 256 tiles across
one persistent CTA per SM. The GPU chooses the path **per tile**.
The original whole-batch frozen table would target different costs.

At observation 16, warp ballots and CTA reductions compute E eligible
lanes and W warps containing them. The policy selects D when
W − ceil(E/32) reaches the calibrated threshold. This is the number
of risk warps eliminated by perfect packing within a tile. Threshold
0 forces D and 8 forces B. Direct B computes the risk in the owner.
Packed D exchanges 13 risk inputs per eligible lane via shared memory,
evaluates risk in lanes 0 through E−1 and returns the signed maximum
through the first shared slot. The owner applies the original budget
check, rollback and suffix. The 26,628 shared bytes include the
counter. The per-thread register count and spill evidence are in
assembly.txt. The specialized PTX targets sm_89 and configuration 5124.

## Protocol

Use the parent build directory with its PTX, cubins, spec.cpp, CPU
headers, inputs, expected scores, policy and development fixture fresh.
Set z to this source directory and NVIDIA to the toolkit root.
The source of the CPU check is the existing sweep.cpp plus reference
and oracle headers. Reproduce in a separate directory to preserve logs.

```bash
set -eo pipefail
bash "$z/holdout.sh"
bash "$z/run.sh" fit
python3 "$z/calibrate.py"
bash "$z/run.sh" test
python3 "$z/report.py"
python3 "$z/plot.py"
```

The fit run sweeps thresholds 0 through 8 on the 688 previous cases,
dwell lengths 2, 4 and 8, both change modes, with five timed trials
per batch after two warmups. Freeze the smallest mean batch median,
breaking ties toward the lower threshold, and hash the fit evidence
and executables. The fit job receives no holdout file. The test
run checks the frozen hashes and reuses the same executable and cubins.
The new panels 1810 through 1825 use the same synthetic generator.
The report verifies disjoint seed IDs and records the held-out IDs.
The permutations use 734118 in fit and 19071331 in test.

The held-out run includes all six dwell lengths from 2 through 64
and the same gradual and abrupt transitions. The resident arms are
RegB, RegD and Reg. B, D and Fused are the original unmodified
controls. Each batch line lists gradual, dwell, phase, age, quarter
percent, quarter grouping, eligible, active warps, Fused path, votes,
sampled active warps and number of packed tiles at the last threshold.
Timings follow in threshold order during fit, and B, D, Fused, RegB,
RegD, Reg order during test. CUDA events include counter clears and
execution, excluding fixture loading, snapshot restore and verification.
Test uses two warmups and nine rotated timings. Throughput divides
65,536 by mean batch latency in microseconds.

Every batch receives an extra replay with poisoned output and queue
buffers. The CPU checks all tile decisions, counts, packed queue
membership for the original D, state, delivered forecasts, actions,
costs, risk maxima and budgets. The 250-sample controls also compare
the full output row and trace, and the CPU checks Fixed16 after
rollback except for the forecast already emitted at observation 16.
The persistent counter log is enabled only for the audit replay.

The ramp subset comprises ages −3 through 0 in noninitial gradual
phases. Compare end-to-end time against the faster original fixed
median in each batch. Separately compare Reg against the better of
RegB and RegD. A mixed policy can beat both uniform choices. Neither
difference estimates per-tile oracle regret. Fused selection regret
uses its chosen original arm before dispatch overhead.
