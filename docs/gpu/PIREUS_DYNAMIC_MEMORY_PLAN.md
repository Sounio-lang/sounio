# Does recalling a temporal model improve predictions on return?

Experimental plan, 2026-12-16. Baseline 704195a64. No dynamic results yet.

[Job 39574](receipts/2026-12-15-dual-39574.md) selected B after one
window instead of four, yet both policies scored 32.322322 in its first
window. Admission and selection changed together. A false 64-window B
also won permanent promotion in every stream on first exposure. These
are separate questions about prediction, recognition and durable writes.

## Decision to make

Keep the current fourth layer as default until a causal experiment shows
that retrieving **previously learned coefficients** reduces delivered
prediction error beyond relearning with the same detector, estimator,
history and fast correction. Test protection against false writes separately.
A faster internal switch alone does not qualify. This is a synthetic test
of memory policy, with no claim of clinical validation or algebraic necessity.

## 1. Freeze the data and counterfactuals before timing

Reuse the 368-window schedule, with A, B, A, B, C starting at zero-based
windows 0, 80, 144, 224 and 288. Retain the 250 × 4000 and 4000 × 250
lane × sample shapes, five amplitudes, 1× and 8× noise, and last-sample
+4096 spikes at 95 and 245. Keep the core at 5. Use the old 1012 streams
for development. For confirmation add 1048576 to each original seed,
check disjoint IDs and underlying sample counter ranges, and freeze the
manifest and source hash before opening those results. Repeated lanes,
timing orders and noise replays do not create extra subjects.

* Precompute a 50-entry integer sine cycle for each amplitude with exact
  opposite pairs. A traverses it at stride 1 and B at stride 9. Both are
  coprime to 50 and both window lengths contain whole cycles. Draw a fresh
  phase per segment and stream, including on return. Carry phase between
  windows. Reuse the exact observation noise across paired methods.
* Generate C by ranking a damped AR(1) trace (coefficient 3/4, independent
  bounded innovations, stable ties by sample index) in each 50-sample
  block and assigning the sorted cycle by rank. This is a correlated
  surrogate with matched histogram. Also run untransformed AR(1) as a
  separate stress test without claiming exact marginal equality.
* Check clean counts, mean, second moment, lag correlations and phase
  distribution. Verify empirical noisy moments separately. Shape labels,
  phase, onset, latent targets and future samples stay outside the learner.
  Use one integer input table per distinct stream for every arm. Include
  input reads in timing and publish table hashes. Preserve the original
  generated-input benchmark as a separate regression.
* Pair a clean sequence with substitutions of 16 or 64 windows starting
  at 8 and 152 in the two A segments. One family independently shuffles
  each 50-sample cycle. Another copies a genuine B trajectory, noise and
  all. Create a permanent-B twin at each substitution with identical
  history and prefix. Before divergence, all causal decisions and states
  must coincide across twins. Score each exposure including the second
  when B may already occupy the session. Preserve the uncorrupted A for
  latent scoring. Never reward a policy for detecting an identical prefix.
* Add a shuffled-history negative control and a no-spike twin. Include
  C as a novel regime to measure harm from reusing stale coefficients.
  Repeat the clean return test with seed-jittered transitions, shifting
  each internal boundary independently by up to four windows.

## 2. Minimal causal model and controls

Use two slots. Each stores a learned Q12 AR(2) coefficient pair, fit count,
validity and residual scale. Share the last two accepted core-centered
samples across slots, so recall cannot replay an obsolete phase. Start
with zero history and a neutral predictor. At sample t predict from
t−1 and t−2, then reveal the observation. Evaluate both frozen models
on that same history. Deliver only the previously selected prediction
plus the existing fast residual correction. Log delivered SSE separately
from both model losses. Keep scoring the entire rejected window.

Prototype a common finite bank with coefficients (k/16, −1) for k from
−32 through 32 and (k/16, 0) for k from −16 through 16. Fit by minimum
one-step squared loss over the latest accepted window, with fixed
lexicographic ties. CPU first evaluates the bank by enumeration. For
PTX reduce sums of squares and lag products once and evaluate the same
quadratic loss per candidate at the boundary, before rounding predictions.
Use exact scaled losses for both paths. All Q12 coefficients here are
multiples of 256. Divide coefficients by 256 before computing loss
numerators at scale 16. With absolute centered inputs bounded by 5184,
the squared numerator sum is at most 4000 × (64 × 5184)² per window.
Reset accumulators each window and widen host aggregates. Round delivered predictions
symmetrically, ties away from zero. Derive accumulator bounds including
the spikes, use wider CPU assertions and fail on any overflow. These
are teacher-forced one-step predictors, not autonomous AR rollouts.

Use the first 32 samples of every window as a causal probe. Keep their
errors in the primary metric. On a valid stored alternative with lower
probe loss, activate it at sample 33. If both slots are empty or the
best stored loss exceeds twice the best fresh probe fit plus the previous
accepted noise variance per sample, use a tentative fresh fit. Define
the comparison on mean losses in common units. Initialize the variance
from the first accepted fit, with a one-unit floor. For the rest of the
window update only the fast correction. Clear fast state on a switch.
On first acceptance initialize the session from the full-window fit.
On later acceptance install a novel full-window fit in the alternative or
refresh the selected fit. Keep the unselected session intact. Reject
atomically, restoring history, coefficients, active index, scale, fast
state and evidence. Cursor and audit still advance.

First test the inherited robust gate on clean oscillations. If ordinary
motion is rejected, report rejection rates and stop the inherited-gate
claim. For the controlled comparison also run a common causal range gate
that rejects any core-centered sample above 2048 in absolute value.
This bound is specific to this synthetic generator. It tests rollback
independently of temporal recognition. Never compare different gates
as evidence of recall.

| Arm | Purpose |
|---|---|
| Fourth layer and scalar H0/H1 | Replay both historical algorithms on the new observations |
| Dynamic, one slot | Estimate gains from the model class alone |
| Dynamic, two slots, refit | Keep the identical dual probe, decision and stored metadata. On switching to a known alternative, deliver its fresh 32-sample fit instead of its saved coefficients |
| Dynamic, two slots, recall | Same path, deliver the saved fit after selection |
| Offline labelled reference | Select regime-specific models fitted only to earlier occurrences. Report separately from causal arms |

For the primary paired ablation also fork the exact pre-return state
offline at A and B. Share the probe, decision and correction reset across
branches. Substitute only the coefficients used from sample 33 through
the end of that window. Score all streams, including misses and ties.
This estimates the immediate effect of retrieval. Whole-trajectory
differences can also reflect feedback into later decisions. Repeat with
fast correction disabled in both arms to diagnose masking, never as a
substitute for the primary test.

Retain the 32 consecutive accepted wins policy for compatibility. Count
wins on held-out suffix losses with the two pre-update slots, ties to
the session. A new fit cannot win its fitting window. Rejection freezes
the count. Swap full slots on promotion. Cross that policy with a
write-disabled version that allows temporary selection and replacement
of the challenger while keeping the session fixed after first fit.
Report how often this blocks legitimate C learning. A swap is reversible
until overwrite. Do not infer immutable retention from successful rollback.

## 3. Predeclared analysis

* Primary endpoint is delivered RMSE over the first 250 samples of the
  second B on clean confirmation streams, including the 32-sample probe.
  Pool SSE divided by sample count before taking square roots. Compute
  relative gain 1 − RMSE(recall)/RMSE(refit) for the matched fork and
  report the continuous online pair alongside it. Equal horizons prevent
  4000-sample windows from dominating the transient.
* Report A and B separately at samples 1–32, 33–64, 65–250, first full
  window and first four windows. Include steady state, C, noise strata,
  phase jitter, recognition latency, misses, rejected clean windows and
  cost of switching. Check prefix equality for the fork. A reduction
  confined to the diagnostic without fast correction is a negative
  result for delivered prediction.
* Count promotions per eligible transition, false promotions per exposure,
  streams ever affected, time spent with a wrong session, first active
  selection and restoration after removal. Report observed and latent
  RMSE separately. A session already wrong is still wrong with zero swaps.
* Use 10000 paired bootstrap resamples of distinct seed IDs stratified
  by shape, noise and amplitude, preserving all paired exposures and
  returns. Fix resampling seed 39574. Recompute pooled RMSE ratios inside
  each resample. Report 95% percentile intervals. Treat secondary cuts
  as exploratory. Publish null, adverse and inconclusive results.
* Proposed engineering screen, fixed before confirmation. Require at
  least 5% primary gain with lower interval above zero, improvement on
  the continuous B endpoint, and at most 1% relative harm on clean A
  and novel C over 250 samples. Require no increase in false promotion
  rate on shuffled plateaus against scalar dual and at least 90% of
  paired scalar throughput in each batch shape before recommending a
  default change. Exact-prefix twins constrain what can be claimed about
  detection. A throughput miss does not invalidate a predictive result.

## 4. Execution order and stop conditions

1. **CPU and fixtures.** Extend [the benchmark directory](../../scripts/benchmarks/pireus_lift_l4)
   with a separate dynamic generator, oracle, fork scorer and manifest.
   Verify bank enumeration against sufficient statistics on exhaustive
   short inputs, negatives, ties and maximum amplitudes. Check identical
   prefixes, zeroed and +37 priors, histogram equality and spike handling.
   If a 32-sample refit already matches recall, record the negative result
   and keep that control. Never shorten the probe after seeing confirmation.
2. **Native path.** Add an opt-in mode in [Madaros](../../self-hosted/compiler/main.sio)
   and [PTX emission](../../self-hosted/gpu/pireus_d_ptx.sio).
   Version the dynamic record layout in [the native host](../../benchmarks/gpu/pireus_d_persistent_l4.sio).
   Document byte offsets, allocated bytes per lane, candidate and committed
   fields, input indexing and final readback. Keep legacy 88-byte state
   and 19-word audit unchanged for old modes. Implement the fork on a
   separate validation path outside timed launches. Regenerate historical
   PTX and oracle hashes and run CMS positive and E344/E354 negative tests.
3. **L4 correctness.** Compare every integer record, both losses, prefix
   and suffix SSE, promotions, rejected state and final VRAM against CPU.
   Inject one-bit faults independently in coefficients, lag history,
   active selector, evidence, scale and previous session at rejection
   and swap. Require each fault to fail at its first affected field.
   Stop on one unexplained mismatch, missing panel or unexercised rollback.
4. **L4 timing.** Use Slurm and the rebuilt native host. Run async and
   CUDA Graph replay in both orders on identical device inputs. Retain
   two warmups and 21 measured groups of 16 million steps per series.
   Repeat in three independent allocations. Separate setup, upload,
   capture, synchronized host time, device time and readback. Publish
   medians and per-job ranges, state bytes, registers and spills.
5. **Receipt.** Save commands, source and compiler hashes, Slurm IDs,
   driver, GPU, panel manifests, per-seed losses, decision traces, fault
   logs, timings and intervals under [receipts](receipts/). Decide
   independently whether retrieval helped, whether promotion was safe
   and whether the cost warrants changing the default.
