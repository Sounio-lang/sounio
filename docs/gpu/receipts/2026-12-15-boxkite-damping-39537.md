# Four predictive filters on L4

Source af8883c7aea65c3908689dd54459208dfe4e9ef5. Slurm 39536 rebuilt
Madaros and passed the CMS positive and E344/E354 rejection fixtures.
Job 39537 completed on NVIDIA L4, driver 595.71.05, in ABCD then DCBA
order. [Method](../../../scripts/benchmarks/pireus_lift_l4/README.md#four-way-damping-comparison),
[window SSE and RMSE](2026-12-15-boxkite-damping-39537.csv),
[raw timings and controls](2026-12-15-boxkite-damping-39537.txt).

Synthetic pre-update RMSE pooled by physical lane. Six jumps at windows
32, 80, 128, 144, 192 and 240. Steady covers 329 clean windows without
a level change. Clean combines both groups. Exclude the 33 anomalous
windows from both quality measures but include them in timing and audit.
250 lanes use 250 streams, 4000 lanes repeat 256. No independent-seed
replication is implied by changing launch order.

|Lanes × steps|Mode|Steady|Jumps|Clean|Async G/s|Graph G/s|Graph reversed G/s|
|---|---|---:|---:|---:|---:|---:|---:|
|250 × 4000|A scalar|4.87340|5.25381|4.88047|2.09357|2.09629|2.09624|
|250 × 4000|B fixed|5.53750|5.72417|5.54090|1.98768|1.99025|1.99018|
|250 × 4000|C adaptive|4.74258|4.95102|4.74639|1.87092|1.87330|1.87330|
|250 × 4000|D direct|5.53750|5.72417|5.54090|2.04356|2.04610|2.04625|
|4000 × 250|A scalar|4.87249|9.23671|4.98437|26.71921|27.23247|27.24902|
|4000 × 250|B fixed|5.53673|8.01320|5.59074|25.87456|26.34300|26.34348|
|4000 × 250|C adaptive|4.74183|7.39820|4.80235|24.60274|25.05936|25.05771|
|4000 × 250|D direct|5.53673|8.01320|5.59074|26.48700|26.94383|26.94374|

Normal panel. Median synchronized host time over 21 groups of 16 windows
after two warmups. Includes audit writes, excludes setup and readback.
C won each individual jump window on both shapes. The threshold and gain
are fixed for this synthetic noise scale. D matches B under the coordinate
map in both panels. These results support the feedback rule on this signal
and do not isolate a predictive benefit of the algebra.

Each mode including both orders, panels and launch paths passed 12,512,000
lane-window checks (18 i64 words each plus final resident state), 68,000
consolidations and 1,122,000 selective rollbacks. No mismatch with CPU.
The gate at 147 retained the previous session and pending evidence, and
148 completed the transfer. Three intentional faults in B failed on the
first rejected window at lane zero, words 6, 8 and 10. The check compares
boundary states and accumulated squared errors, not individual GPU samples.
