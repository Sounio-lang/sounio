# Three-way causal recall on a held-out synthetic panel

Freeze before measurement. Use panel 3 (1,012 streams, seed offset
3,145,728) with the original ABABC schedule, both noise levels and shapes,
five amplitudes and spikes at windows 95 and 245. Use the range gate.
For all windows, policy = config >> 6, arm = config & 7.

* 63 F8 reproduces the fixed eight-sample probe with relative novelty.
* 64 G8 excludes the first two targets in each window from all AR(2)
  statistics, including the prefix fit, full fit and relative novelty
  sample count. Their predictors contain lags from the previous window.
  Keep both targets in delivered error and fast adaptation.
* 65 N8 also replaces relative novelty with an absolute gate. Each valid
  slot passes if its unrounded prefix MSE is at most four times its
  stored integer residual variance (floor 1). Pick the lower-loss passing
  slot (ties to H0). With neither passing, choose H-empty and fit the
  98-candidate bank on this prefix in both arms. This is an abstention
  from recall, with the existing fresh-slot update on window acceptance.
* 66 NS uses N8 at 8, 16 and 32 samples. Wait only when both pass and
  the larger loss is at most twice the smaller, stopping by sample 32.
  Selection affects the next sample. Thresholds are heuristics.

Primary comparison N8 vs F8. Measure pooled RMSE on samples 1–250 at
windows 224 (return B) and 288 (new C), including the probe. V4 recalls
on known switches and V3 refits. Clone V4 into V3 before the window to
isolate recall. Compare continuous runs separately. Positive paired gain
means 100 × (1 − V4 RMSE / V3 RMSE). Check for positive B gain and report
its change from F8 and the direct V4 vs F8 contrast. For C report strict
harm and test practical noninferiority (lower endpoint above −1%).
Use 10,000 paired seed draws stratified by length, noise and amplitude,
RNG 39574, pointwise percentile 95% intervals. Timing replicas and tiled
lanes are not independent seeds. No retuning on this panel.

Use the dynamic benchmark build with --emit-pireus-rejector, oracle.cpp
and fixtures.py --panel 3. Stage the resulting host, dyn.ptx and oracle
with this directory's run.sh, controls.sh and ../submit.sh. Run bash
submit.sh controls then bash submit.sh for each of 1, 2 and 3. Audit word
25 codes proposed H0, H1, H-empty as 0, 1, 2. The score suffix adds C fork
SSE and B/C choices. Run python3 report.py from the results directory.
