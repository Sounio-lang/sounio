# Adaptive-22 prospective conditional replay

Freeze before L4 submission. Fit only the selected 3963 historical cases
from 44277 and 44507. Use the prior probe votes, hits, streak and two
first differences. A depth-four squared-error tree with minimum leaf
80 estimates switch probability with Laplace smoothing in ppm. Choose
original W232 above 217200 ppm and Flow otherwise. W0, W232 and Flow
are fixed comparators. No updates or threshold search on validation.

Use 320 panels 1160 through 1479 with fresh offset 458752 and fresh
partition, lane and rotation seeds. Repeat the same 192 schedule templates.
Replay every Value-only W232 versus Distance zero after B. The common
selection and history creation are outside timing. The predictor reads
only completed probe frames. Include GPU prediction, synchronization,
four-byte host readback and branch selection before ordinary worker
launch. Report ready to forecast event and ready to selected event within
the total. GPU event boundaries include instrumentation. Workers and
probe match job 47145. Use separate parity replays and 250-step controls.

Average per-batch medians after two warmups and eight rotations.
Throughput is 65536 divided by mean latency in microseconds. Regret is
latency minus the smallest of three fixed medians in each batch. Ramps
are span positive and age at most zero. Pair by sequence across arms in
20000 bootstrap draws within six template families, 32 sequences per
family, default_rng(47145), marginal percentile 95% intervals. Report
Adaptive minus each fixed policy for throughput and ramp regret.
