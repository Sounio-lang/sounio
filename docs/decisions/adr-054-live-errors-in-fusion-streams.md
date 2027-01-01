<!-- docs:meta
topic_id: repo.docs.decisions.adr-054-live-errors-in-fusion-streams
authority: repo_only
audience: users
last_validated: unvalidated
validated_by: none
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.decisions.adr-054-live-errors-in-fusion-streams
-->

# ADR-054: Live shared errors in fusion streams

- Status: **Proposed**
- Decider: Demetrios Chiuratto Agourakis
- Refines [ADR-034](adr-034-knowledge-fusion-with-identity.md) for a declared stream of raw observations of one constant quantity.

## Context

A laboratory calibration can affect hundreds of samples. After the last sample
from that laboratory we can marginalise the calibration. We must still recognise
its identity if another sample arrives. Drift poses a different problem. A new
measurement can tell us about an earlier error through the current drift.
Keeping only a running mean and its variance can lose that information.

## Founder decision and open questions

On 2026-12-26 the founder decided that capacity limits the shared errors
alive at the same time. Reading count does not consume that capacity.
For grouped data the error closes at the end of its block. For mixed data
the program explicitly declares the close. Late use of a closed error
is refused. This change supplies the runtime operations only.

Three choices in the runtime implementation await the founder's approval.

1. Require strictly increasing reading IDs across the whole stream.
2. Remember at most 64 distinct error identities over the stream's lifetime.
3. Allow one closed group to await fusion at a time.

## Proposed runtime

The explicit [stream API](../../stdlib/epistemic/fusion_stream.sio) requests
the minimum-variance linear unbiased estimate under the following model.
Existing sequential and joint expressions keep their meanings.

A group has a unique nonzero source ID g. For a reading at tick t,

    y_i = μ + a_i z_g(t) + e_i
    Cov(z_g(t), z_g(s)) = D φ^|t-s|
    Var(e_i) = r_i > 0

Errors have zero mean. Different processes and all private errors are mutually
uncorrelated. The caller declares these assumptions. The input is a raw
`CorrelatedValue` with residual variance r and at most one source, matching g.
Its signed sensitivity times source uncertainty supplies a, or zero when
source-free. For drift this is the coefficient of the declared process.
Use a unit coefficient for a drift already scaled by D. The stream computes
the marginal variance from r, a and D, ignoring cached total uncertainty and
confidence. The result carries no confidence or reusable observation axes.

### Lifetime and proposed block lowering

For grouped data a future block over g lowers to the following state operations.
Evaluate g once and thread the returned state through every call. Check status
before consuming the final result. No compiler syntax changes here.

```sio
var s = fusion_stream()
s = stream_open(s, g)
s = stream_add(s, g, first_id, 0, first_cv)
s = stream_add(s, g, next_id, 0, next_cv)
s = stream_close(s, g)
s = stream_fuse(s, g)
let result = stream_result(s)
```

For mixed input, open several groups, interleave adds and explicitly close each
after its last use. Closing releases its live slot and puts the marginal
mean and private variance into one pending slot. Fuse that slot before another
close. Only the matching ID consumes it. A second fuse fails. There is no
operation to merge detached results or forked histories. Identity checks apply
within a single threaded stream. Relabelling old data or hiding a source in r
violates the input contract.

- Four processes can be live. Each open reserves one of 64 lifetime ID entries.
  Entries never expire. A full ledger refuses new identities, even after close.
- Reading IDs are immutable signed integers in strictly increasing order
  **across the whole stream**. The high-water mark rejects duplicates, even
  after close or at zero weight. It conservatively rejects unseen older IDs too.
  This gives constant storage without retaining the readings.
- Status 0 alone permits use. Operations preserve the first refusal and its
  offending ID. R2 means an old reading ID. R3 covers a reused, missing or
  mismatched source, a second source or an invalid consume. R4 covers invalid
  domain, empty close or a request for an empty or unfinished result. R5 covers
  capacity and R6 an unusable numerical state. A result query leaves the stream
  intact. A refused result can contain fields of a previous aggregate.

### Drift and uncertainty

`stream_open(s,g)` is a static unit source. For drift use
`stream_open_drift(s,g,phi,D)` with explicit finite |φ| ≤ 1 and finite
stationary variance D ≥ 0. Ticks are nonnegative integers, nondecreasing per
group. Equal ticks share the same drift, even at φ = 0. Over a gap Δ, the
transition is ρ = φ^Δ with innovation variance Q = D(1−ρ)(1+ρ).
At φ = 1 the original random offset persists indefinitely.

**Underestimating persistence is dangerous** for positive common loadings.
For two equally noisy unit loadings one tick apart the mean variance is
(r + D(1+φ))/2. Choosing φ too low understates it. Choosing φ too high
overstates it in this example. Opposite loadings reverse the ordering.
There is no general conservative choice independent of the model.

### Calculation

Keep the mean and current drift estimates (m,z) and their error covariance
P = [[v+b²d, −bd], [−bd, d]]. The diffuse first observation gives
(m,z,v,b,d) = (y,0,r,a,D). Prediction multiplies z by ρ and replaces d by
p = ρ²d + Q, b by bρd/p and v by v + b²dQ/p. This preserves the marginal
mean variance. For a deterministic zero process the drift contributes zero.

Using predicted quantities, set h = a−b, T = v+r and S = T+h²d.
The innovation y−m−az has variance S. Projecting both errors on it gives
gains (v−bhd)/S and hd/S. The updated factors are vr/T, (rb+va)/T and dT/S.
The middle factor uses interpolation from the nearer endpoint so identical
loadings stay identical even at a large common scale. This is the scalar
Kalman update in factored coordinates. By orthogonality
the innovations span the new contrasts with previous readings, so projection
retains the joint linear optimum in exact arithmetic. Positive private
variances make the observation covariance positive definite.

On close the group variance is V = v+b²d. For independent blocks the joint
covariance is block diagonal, so the contributions to 1ᵀΣ⁻¹1 and 1ᵀΣ⁻¹y
are 1/V and m/V per block. Inverse-variance fusion therefore gives the same
mean and minimum variance as the full joint solve.

`solver.value` is an absolute rounding **estimate** in mean units.
The update propagates previous mean and drift estimates of arithmetic error
through the absolute entries of I−KH and adds local binary64 rounding scales
for residual and state arithmetic. Group fusion weights the inherited errors.
It holds gains fixed, omits input and covariance sensitivity and can miss
ill-conditioning or underflow. `is_bound` is always false. Report it separately
from standard uncertainty √V. No long-stream enclosure is claimed.

## Prior art

- [Kalman filtering by elimination](https://borglab.github.io/gtsam/kalmanfilteringandsmoothing/)
  gives the prediction and conditioning used here. The [information filter](https://www.cds.caltech.edu/~murray/books/AM05/pdf/obc-obc-author_19Feb15.pdf#page=145)
  stores precision and information vector. Closed groups contribute scalar
  information in exactly that sense.
- [Fixed-lag smoothing](https://borglab.github.io/gtsam/fixedlagsmoother/)
  marginalises states as they leave a time window. Here the program declares
  the end of each group and the Markov transition retains only current drift.
  There is no retrospective correction window.
- [Schmidt-Kalman](https://arxiv.org/abs/1903.08636) keeps cross-correlations
  while freezing selected nuisance estimates. Here each observation can update
  both the mean and the drift. Closed errors retain only their identities and
  their contribution to the marginal variance.

No novelty claim.

## Witnesses and reproduction

Run `./bin/souc run tests/run-pass/fusion_stream.sio` for lifetime, refusal
and analytic variance cases. In a build allocation from the repository root:

```sh
./bin/souc run tests/measure/l5_stream/instrument.sio > stream.data
c++ -std=c++23 -O2 -ffp-contract=off tests/measure/l5_stream/twin.cpp -o stream-twin
./stream-twin < stream.data
```

The seeded instrument emits inputs and replays every basis vector for 96
short cases and two 400-reading cases. The C++ twin repeats the streaming
calculation. A separate long-double Cholesky solve uses the full covariance.
For each implementation the checks compare weight sum, individual weights
and mean (absolute), reported variance against wᵀΣw and against
1/(1ᵀΣ⁻¹1) (relative), all below 1e−9. This samples finite arithmetic.
The scalar-only and misspecified-φ controls are separate. The late-reuse
control constructs equal marginal variances to illustrate the 0.858 versus
1.096 warning. It does not recover the original dataset.
