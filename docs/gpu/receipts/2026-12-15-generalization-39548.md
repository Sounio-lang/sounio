# PIREUS generalization on NVIDIA L4

Source c6fdee364f46e685baca1d3d46a2fe673bcd6d76. Slurm 39547 rebuilt
Madaros and ran CMS tests including E344 and E354 negatives. Job 39548
completed both orders on driver 595.71.05. [Protocol and commands](../../../scripts/benchmarks/pireus_lift_l4/README.md#six-model-generalization-grid),
[raw run](2026-12-15-generalization-39548.txt), [hashes](2026-12-15-generalization-39548.sha256),
[grid scores](2026-12-15-generalization-39548.csv) and
[timing medians](2026-12-15-generalization-39548-timing.csv).

The 16-cell synthetic grid uses 1012 distinct stream IDs across two panels
and two batch shapes. All variants share draws. The larger batch repeats
256 streams. Changing order tests timing sensitivity only. Scores pool
pre-update squared errors by physical sample. Clean includes jumps and
steady windows and excludes rejected windows. The CSV retains reject SSE.

|Model|1× steady|1× jump|1× clean|4× steady|4× jump|4× clean|
|---|---:|---:|---:|---:|---:|---:|
|A scalar|4.874|18.792|7.212|19.174|26.401|19.897|
|B fixed|5.538|14.516|6.791|21.464|25.313|21.821|
|C threshold 12|4.743|13.900|6.095|20.601|24.493|20.963|
|D direct fixed|5.538|14.516|6.791|21.464|25.313|21.821|
|E direct threshold 12|4.743|13.900|6.095|20.601|24.493|20.963|
|F adaptive scale|4.743|13.962|6.107|19.204|23.255|19.585|

B/D and C/E match exactly under the output coordinate map at candidate
and committed boundaries, including window SSE and pending evidence.
Clean RMSE minima over 16 combinations per noise level (two shapes,
two amplitudes, two dwell lengths and two periods, pooling panels) split
10 C/E ties and 6 F at 1×, then 11 F and 5 A at 4×. F improves the noisy
transitions while A keeps the lowest noisy steady error. Tiny differences
are descriptive. The fixed noise scales and scheduled spikes limit inference.

At 4×, clean RMSE for A/C/F was 19.355/20.690/19.307 at amplitude 48
and 20.430/21.234/19.861 at 128. Dwell 8 gave 20.316/21.176/19.808
versus 19.466/20.746/19.357 at 32. Period 8 gave 19.925/20.975/19.598
versus 19.872/20.951/19.572 at 32. These are marginal scores with differing
proportions of jump windows.

Timings include synchronization and audit writes, excluding readback
and preparation. Each rate uses 16 million steps divided by median host
time over 84 groups after warmup. The grid runs concurrently in each batch.

The 12 passes checked 75,072,000 records of 19 words plus final resident
states. There were 5,920,896 restores and 5,917,632 transfers with no
CPU/PTX discrepancy. Rejected windows preserved core, session, pending
evidence and the previous fast state including F's Q8 scale. Four deliberate
faults in F failed at window 3 lane 0 (words 6, 8, 10 and 18).
