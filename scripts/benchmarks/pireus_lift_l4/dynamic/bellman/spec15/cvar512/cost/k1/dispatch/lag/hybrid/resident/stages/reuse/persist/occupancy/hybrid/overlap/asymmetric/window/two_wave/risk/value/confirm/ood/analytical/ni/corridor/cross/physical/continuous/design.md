# Persistent W232 and continuous queue

Use both original panels, seed partitions and complete CPU decision
histories. Select every Value-only width 232 after B, including both
B→B and B→D. This subset is retrospective. Retain the original
probe and D recovery from the snapshot. Feed replayed widths with
zero score. Compare W0, original W232, Resident and Flow. Use 464
blocks of 64 threads. Resident waits up to 240000 SM cycles after
the first 232 queue tickets for the probe, then works speculatively
if still pending. Flow checks the probe after ticket 231 without
waiting and adds a cooperative cancellation check at sample 7 on
later tickets. Both retain sample 15 cancellation. Neither launches
ContinueB. Check both forced routes and natural decisions at 250
steps, and separately audit each variant after the timed prefix.

Use two warmups and eight balanced rotations. The paired estimate
is the mean of per-batch median differences. Target B→B excess below
30 µs versus W0. Report B→D savings versus W0 and extra cost versus
original W232 without assuming a noninferiority margin. Report the
overall mixture and the ramp subset separately. Pair all variants
and both panels by sequence ID using 20000 bootstrap samples with
32 whole sequences drawn within each of six families, NumPy
default_rng(45371), marginal percentile 95% intervals.
