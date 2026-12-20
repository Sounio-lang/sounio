# Prospective paired noninferiority on L4

Freeze Distance mode 2 (threshold 2048 Q16, width 232) and Value-W232
mode 5 from job 44138. Keep its cubins and policy unchanged. Only the
host runner and generator change. Use the six families and eight schedule
templates four times with independent stream partitions, lane and order
seeds. Panels 1160 through 1479 use seed offset 65536, outside offsets
0 through 1023 in all earlier cohorts. Use all selected records. Require
at least one hot and one cold record per sequence. If short, append blocks
of four panels starting at 1480 before any timing. No optional stopping.

Time four arms (Value, B, Distance, D), two warmups, eight balanced
rotations per batch. Include online prediction and corrections. Restore
input outside timing. Verify separately with poisoned buffers and run
full 250-step controls with both legacy and new fixtures. Require exact
CPU agreement including rollback. Synthetic lanes reuse records within
sequences. No record crosses sequences.

Use the median time per batch per arm. Global throughput is total
decisions divided by summed times. Report 100 times (Distance throughput
divided by Value throughput minus one). Ramp regret is mean time above
the faster standalone B or D per ramp batch. Count age zero at nonzero
span as ramp, following 44138. Report Distance minus Value regret.
Resample paired whole sequences 20000 times within family (32 draws
each, NumPy default_rng seed 44138192). Use two-sided percentile
95% intervals. Both gates must pass on unrounded bounds. Require lower
throughput bound strictly above −0.5% and upper ramp excess bound strictly
below 5 microseconds. A failed gate leaves noninferiority unestablished.
