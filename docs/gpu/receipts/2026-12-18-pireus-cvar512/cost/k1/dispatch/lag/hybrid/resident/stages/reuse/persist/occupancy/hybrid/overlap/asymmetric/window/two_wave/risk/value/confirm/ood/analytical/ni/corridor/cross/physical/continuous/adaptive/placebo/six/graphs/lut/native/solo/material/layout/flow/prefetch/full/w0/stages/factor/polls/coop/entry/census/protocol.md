# W32-A poll census on five frozen W0 panels

Replay four uninstrumented paths N (16), A (original warp entry
plus adaptive 4/8/16), I (warp entry and conditional 16 only) and R
(adaptive 4/8/16 without entry). All retain fused B. Attribute A minus
N by both paired paths through I and R, report interaction and test
the D to B tradeoff. Capture rotates with sequence plus panel, execute
offsets 0 1 3 2 rotated by floor(sequence/4) plus panel and reverse each
second pass. Pool two graph event passes and two separate plain wall
passes. Bootstrap 50,000 paired draws (seed 56662) over five job-panel
pairs then sequences within six families per copy. Pointwise intervals.

In one separate diagnostic pass trace every prior-D launch of A.
Count the first confirmed poll per warp and per lane, right censor
pending at 16. Entry is a single lane acquire, all subsequent active
lanes each perform an acquire. Use first detection per batch and
mean first detection per warp relative to both publisher timestamps.
Report perturbation vs A. Never pool diagnostic times with primary
timings. No production policy change or equivalence threshold.
