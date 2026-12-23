# Full Value-W232 confirmation

Freeze the 51082 RP worker and all other workers. Use the 192 existing
schedule templates with fresh offset 1015808 on panels 1160 through 1479,
partition seed 187451470 and lane seed 218514700 + sequence. Retain every
batch. Start each sequence with B and zero width. Predict on GPU from
each completed four-warp probe, including the last, with policy 5. Check
all six state fields against the CPU. Decisions carry over between
batches, while lane records are independent snapshots.

Primary estimator is 65536 times 22016 divided by the sum of each
sequence's median wall time in microseconds across eight replays.
Use 50000 percentile bootstrap draws of complete sequences stratified by
six families (seed 51470). Divide each rate by the fixed historical
70.866319 M/s for descriptive retention. The baseline used a selected
subset on different inputs. Use a separate CUDA event pass for transition
times. Count first batches separately from observed transitions.
Exclude startup, per-sequence uploads, warmups and separate audits.
Include map copy, history reset, prediction, speculative execution,
correction and one fence per sequence. Require exact CPU outputs and
rollback controls before accepting timings.
