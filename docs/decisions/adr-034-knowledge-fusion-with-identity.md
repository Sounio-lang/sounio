<!-- docs:meta
topic_id: repo.docs.decisions.adr-034-knowledge-fusion-with-identity
authority: repo_only
audience: users
last_validated: unvalidated
validated_by: none
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.decisions.adr-034-knowledge-fusion-with-identity
-->

# ADR-034: Fusion of Knowledge with identity — `fuse_seq`, `fuse_joint`, and partial overlap

- Status: **Accepted** (2026-12-21; proposed 2026-12-05, revised 2026-12-21)
- Deciders: Demetrios Chiuratto Agourakis
- Refines: ADR-032 (epistemic typed core: source sets travel with values); ADR-016 (epistemic merge).

## Revision of 2026-12-21

The first text proposed an automatic Chong–Mori rewrite for eligible partially overlapping `fuse_seq` nodes. Witness 3 showed that the literal value is honest: the binary rule, with tracked covariance, reports the true variance of the combination it computes; it is only worse than the joint optimum. The automatic rewrite was then the same kind of act that §5 forbids (replacing an honest written value by a better one). §4, §6 and witness 3 are rewritten; §7 is new. The stdlib already behaved as decided here (`fuse_seq` refuses a partial overlap; `fuse_seq_overlap` is the explicit opt-in).

## Context

Two estimates of the same quantity often share evidence: a common error source (the same calibration, the same instrument) or the same observation used twice. Ignoring positive covariance can understate uncertainty. Today the fusion library tracks shared errors in `CorrelatedValue` and repeated observations in `Fused`.

### What the code has today

Read on main `ace9aa30`, 2026-12-21.

- `stdlib/epistemic/fusion_identity.sio` (S4 batch #3842–#3846, train #3853; capacity refusal `877b483f`):
  - `fuse_seq(x, y)`: binary GLS with tracked observation and source identity. **Refuses with status R2 on a partial overlap of valid operands** (children share some observation without one containing the other).
  - `fuse_seq_overlap(x, y, common)` / `fuse_seq_overlap_at(node, …)`: on successful partial overlap, the explicit Chong–Mori correction, recorded as a `FusionCorrection` in the result.
  - `fuse_joint2..4`: the n-ary joint GLS.
  - Sticky refusal statuses R1–R6 (lost incoming source identity, uncorrected partial overlap or a missing or inconsistent common reading, source dependence at a correction, invalid covariance or domain, unrepresentable identity or capacity, unusable numerical solution). Only status 0 denotes a valid result. Refusal can retain operand fields. R1 is reserved in practice because `correlated_identity_complete` currently returns true.
- `stdlib/epistemic/correlation.sio`: `CorrelatedValue` with up to four error sources. **A fifth surviving source is refused**, no longer absorbed into `residual_u2`.
- C++23 twin `tests/oracles/fusion/fuse_identity_twin.cpp` (defaults to correction and models truncated input as R1). The stdlib run-pass tests are `tests/run-pass/fusion_identity_*.sio`.
- Lean: `formal/lean4/fusion/{Binary,GLS,Reassociation,Witness}.lean` (lib `Fusion` of `formal/lean4`) and `formal/lean4/fusion/joint/` (separate Mathlib project, see "Owed").
- Madaros diagnoses proven overlap (E446, E447). The stdlib checks dynamic identities at run time.

### Measurements

The earlier ADR reports experiments with `fz.cpp` through `fz4.cpp`. Those instruments are absent from the reviewed revision. The following results use the indicated witnesses.

| Measurement | Instrument | Result |
|---|---|---|
| Pairwise BLUE fusion with tracked sensitivities (F_id) | `fusion_moufang.cpp` at `8316c0991` | Reassociation failed for some shared-source inputs. The median gap scaled approximately as share² over shares 0.001, 0.01 and 0.1. Sharing alone does not imply disagreement (witness 1). |
| A lazy n-ary node observed by the joint GLS | `fuse_identity_twin.cpp` | Exact agreement under the tested permutations and regroupings. For positive definite covariance, joint GLS minimises variance over linear unbiased combinations of the same operands. |
| Moufang identities | C++23 at `8316c0991` (the commit reports agreement with Madaros at shares 0 and 0.1) | M3 and M4 fail even for independent operands. In this sweep M1 and M2 failed only at nonzero shares. |
| Laminarity | `fuse_identity_twin.cpp`, `laminar_joint` | With independent observations of positive variance, a binary fusion tree equals the joint GLS of its distinct observations if every node's children are disjoint or nested (laminar). A partially overlapping node can lose information (next row). |
| Honesty of the literal value on a partially overlapping node, (z·x)·(y·z), independent x, y, z of variances 1, 2, 0.5 | C++23 `overlap.cpp` (2026-12-21) | Reported variance 0.3111111111 = exact variance of the literal combination 0.3111111111 ≈ Monte Carlo 0.310972 (2·10⁷ draws). Joint optimum 0.2857142857. The literal is honest and suboptimal. |
| Chong–Mori correction on that node | `fuse_identity_twin.cpp` | Adding the children’s information and subtracting the information of z recovers the joint optimum exactly: variance 0.2857 against 0.3111 for the binary step. |

For literal F_id the sweep was consistent with commutativity and alternativity, and exhibited failures of associativity and the Moufang identities. Fusing an observation with itself preserves it. Flexibility follows from commutativity and adds nothing.

## Decision

### 1. Two identity levels

A fused value records:
- **error sources:** ε_s with sensitivity c_s and u_s, plus the residual variance of each distinct reading;
- **observations:** which readings entered, and with what total weight w_obs.

### 2. Two operators

The choice between them is a scientific act the program states.

- **`fuse_seq(x, y)` is binary GLS.**
  - Weight for D = Var x + Var y − 2·Cov > 0: w = (Var y − Cov) / (Var x + Var y − 2·Cov).
  - Result: w·x + (1 − w)·y. The stdlib uses `try_combine_correlated` and recomputes residual variance from total observation weights. The weights are committed at each node.
- **`fuse_joint(x1, …, xn)` is an n-ary node observed by the joint GLS.**
  - Weights for positive definite Σ: w = Σ⁻¹1 / 1ᵀΣ⁻¹1.
  - With operand axes retained, regrouping and permutation preserve the exact optimum among linear unbiased estimators. It is the direct, unmarked way to ask for the optimum.

### 3. Tie-break

Among minimum-variance unbiased linear combinations of the two children, `fuse_seq` returns the one that minimises Σ_obs w_obs², where w_obs is the summed weight of each observation. This keeps `fuse_seq` commutative on per-observation state, and keeps (AB)A = AB when Var(B − A) = 0. The prototype rule "D = 0 returns the left operand" is not adopted: it is not commutative.

### 4. Partial overlap: refuse by default; correct only on request

Founder decision, 2026-12-21 (replaces the 2026-12-05 "correct and declare").

A **partially overlapping node** is a `fuse_seq` node whose children share some observation identities without one containing the other.

- **Default refusal.** E446 points to the call and suggests `fuse_joint2` or explicit correction. R2 carries the offending IDs at run time.
- **Opt-in: the Chong–Mori correction.** The program asks for it explicitly at the node (using `fuse_seq_overlap` or `fuse_seq_overlap_at`). The node is then computed as I = I_a + I_b − I_c, so that the common information is counted once, and the rewrite is recorded in the provenance of the resulting `Knowledge`: the node, the common observations subtracted, and the use of a correction in place of literal binary evaluation. Today `Fused` records the node and subtracted IDs, without comparing numerical values.
- **What the opt-in asserts.** For Gaussian likelihoods, conditional independence of the private parts given the common readings and the unknown mean suffices for exact information subtraction. Today the run time conservatively rejects any shared nonzero source ID between distinct readings in the union (R3). It cannot see undeclared sources. Writing the opt-in is therefore a declared assertion of conditional independence. It is to use the mechanism modelled for declared independence assertions in N-26 (scoped, listed in the `used` set of a `decide` certificate, removal refuses the verdict). Wiring it into that certificate is owed by N-26 (§7) and does not block this ADR.
- **Where the refusal happens.** Observation identity is a run-time value. Madaros tracks local creation sites through immutable bindings.
  - Certain partial overlap (e.g. witness 3 with z bound once): compile error.
  - Possible partial overlap (e.g. readings created at one site inside a loop): compiles; the run time refuses (status R2 today) if partial overlap occurs.
  - Must-disjoint: accepted.
  - Invariant: no value leaves a partially overlapping node without the opt-in. This ADR does not claim the check is purely static.

#### Certifying a corrected pair

For `certify_blue_sufficient`, Madaros recognizes two immutable plain
`fuse_seq` pairs {z,x} and {z,y} in either order, with z supplied as the
separator to either overlap operator. Each leaf must be an immutable
`fusion_observation` or `fusion_observation_external` with a nonnegative
literal ID. The three IDs must be distinct. This proves proper partial
overlap. Success at run time additionally requires equal readings for
repeated IDs and independent source sets across IDs.

In that model, write p for precision. The pair precisions are p_z + p_x
and p_z + p_y. Subtracting p_z leaves the joint precision, and the same
identity holds for the precision-weighted observations. A private reading
of zero variance gives the exact-reading limit on success. The common
variance must be positive. This argument concerns the estimator in exact
arithmetic, subject to §8 for floating point. E364 remains for an inherited
nonlaminar result, a fallback to ordinary fusion, or an unproved separator.

#### What counts as certain

The checker assigns a fresh singleton to a `reading` evaluation outside
a loop. Copies retain the set. These sets use a separate instance of the
noise-set table. Two readings from the same noise source still have distinct
identities. At a fusion or derivation, take the union of operand origins.
At a branch, intersect the guaranteed origins and union the possible ones.
Track guaranteed nonlinear paths separately, intersecting them at branches
too. A literal nonlinear derivative flag or a reciprocal operation marks
its input origins, including origins with zero derivative.

For valid operands L and R, E446 on `fuse_seq` requires **all three** sets
below to be nonempty.

* `must(L) ∩ must(R)`
* `must(L) ∖ may(R)`
* `must(R) ∖ may(L)`

E447 requires an origin guaranteed nonlinear on one side and guaranteed
present on the other, including pairs in joint fusion. Linear containment
is legal. The explicit correction and first-order calls have their own
runtime checks. Their operands still have to meet selection, sealed-group,
sampling and hardware requirements. Counted joint calls with literal arity
ignore unused padding.

For external IDs, loop-created readings, mutable bindings, parameters,
unsupported expressions or exhausted capacity, use an empty lower bound
and an unknown upper bound. In particular a possible origin can never
prove absence. The analysis handles single-expression branch blocks and
nonbinding match arms. Dynamic cases retain the runtime check.

### 5. What the compiler may rewrite

Principle: **the compiler never changes the value of an honest written fusion without an explicit request.**

- **`fuse_joint`:** a reassociation or permutation is allowed only when it preserves every observable of the result: the value and variance, the status (including intermediate refusals), representability within capacity, and the provenance. Invariance of the exact GLS value is not sufficient: the current stdlib `fuse_joint` is eager and bounded, so regrouping can remove an intermediate R5 refusal (witness 7). A lazy n-ary joint node, whose regrouping preserves every observable by construction, is future work.
- **`fuse_seq` reassociation (AB)C ↔ A(BC):** only where the reassociation predicate holds, decided at compile time when Σ is static (for regular trees with positive definite covariance and nonzero determinant and normaliser, see `tree_agreement`, `left_eq_joint`, `right_eq_joint` in `Reassociation.lean`). There is no run-time-guarded rewrite in v1.
- **(AB)A → AB:** when both A are the same observation identity, not merely equal values (Lean, for the positive-semidefinite D = 0 tie: `repeated_observation_tie_break`).
- **Moufang-style rewrites of `fuse_seq`:** forbidden, because they are unsound.
- **A `fuse_seq` tree → `fuse_joint`:** never, outside an inference block (§7), because it can change the value. A lint may point to the joint form and state the variance lost.

### 6. Refusals

Under this decision the compiler (where it can know) and the run time (otherwise) refuse, naming the offending identities:
- a partially overlapping node without the opt-in (R2, §4);
- an opted-in node whose common part is unavailable or inconsistent (R2);
- an opted-in node whose observations share a nonzero error-source ID across distinct readings, as a conservative guard (R3);
- lost incoming source identity (R1, reserved today) or an unrepresentable identity or capacity overflow (R5);
- invalid covariance or domain, including a non-positive-semidefinite Σ, two zero variances, or zero common variance or nonpositive combined information in a correction (R4);
- a numerical solution that cannot be used (R6).

### 7. Meaning of a fusion program: estimator or inference

Founder decision, 2026-12-21.

- **Estimator (B):** the program is an estimator; its meaning is the written combination with the weights committed at each node. This is the reading of a pre-registered protocol, a fixed-effect meta-analysis or a GUM budget.
- **Inference (A):** the program declares what is known; its meaning is the optimum, and the compiler may restructure `fuse_seq` code toward the joint GLS.
- The proposed distinction is by type. **An unmarked block is B.** Reasons: the A→B error can cost variance and is reported honestly, the B→A error silently replaces a declared estimator; `Knowledge` refuses rather than guesses; `fuse_joint` already gives the optimum without a mark.
- **An A mark is a declared assertion** ("any minimum-variance unbiased estimator is acceptable here"), and the rewrite the compiler performs is its witness. A `decide` that consumes an A-value lists the mark in its certificate.
- **The declared assertions of N-26 become typed**, so that different logical kinds are not mixed: at least independence, conditional independence given a common reading (§4 opt-in), and estimator authorisation (A mark). The N-26 Lean model (pairwise over sources today) must be extended per kind, with T4c (removing any used assertion refuses) holding for each.
- §7 is owed by N-26 and its line; it does not block this ADR. Until it lands, there is no A mark and every block is B.

### 8. Floating-point contract of the weights

Under binary64 round-to-nearest-even arithmetic with correctly rounded square root and no contraction, `fuse_joint` works with differences of source amplitudes and private error components. It chooses an anchor and solves for the coefficients of the contrasts by column-pivoted Householder QR. The affine constraint determines the remaining weight. This keeps small differences visible when subtracting rounded covariance entries would erase them. The Jacobi iteration in `solve_joint` checks the covariance matrix for admissibility. It does not determine the joint weights.

The rule of 2026-12-24 applies when the uncertainty vectors cannot resolve a contrast. The solver compares the corresponding value difference with the combination predicted by the retained directions, allowing for rounding in the reconstruction. If the values agree within that allowance, it computes the fusion in the resolved directions. Identical uncertainty vectors share weight equally whether or not the readings agree. For other unresolved contrasts, a contradiction beyond the rounding allowance returns R6 (status 6). A failed covariance validation or a numerical failure can also prevent a result.

Each successful fusion reports two absolute rounding numbers in the units of the mean.

- `solver` covers numerical error in the computed mean for the supplied binary64 inputs, including error carried by earlier fusions.
- `input` covers movement of the mean under rounding of the inputs, including the effect of changing weights on previously computed means.

Read each `value` together with its `is_bound` flag. When the enclosure checks succeed, the flag marks a bound under the arithmetic assumptions above. The bound has no Lean proof yet. When a certificate is unavailable, the flag is false and the number is a sensitivity estimate with no enclosure guarantee. Neither number changes the reported standard uncertainty. The Sounio instrument and C++ twin in `tests/measure/l5_section8` and `tests/measure/l5_section8_twin` provide reproducible numerical comparisons over sampled inputs.

#### Resolution near cancellation

The reported joint uncertainty uses the returned observation weights. For each ordinary source, sum weight × sensitivity × unit over the original readings, retaining the sign. For a named addition, sum its signed loading times the corresponding operand weight at the level where the addition was committed. Count each reading's private variance once, multiplied by the square of its total weight. Neither a reverse QR projection nor the QR tail norm supplies private variance.

The products are split into high and low parts and accumulated with error-free sums, dropping only zero words. An empty expansion denotes cancellation. Every nonempty component keeps its ID and sign, even when it is smaller than a rounding allowance for the original terms. This rule assumes the product splitting and intermediate operations stay in range. In particular the splitter can overflow for extreme factors and products can underflow. A joint with more than four surviving IDs returns R5. An anonymous remainder cannot supply the covariance with a repeated reading. Even two nominally equal thirds can differ in storage, leaving five surviving sources in the capacity regression.

A later weight solve uses the same affine contrasts and numerical residual as before. They are private solver state. This preserves the estimator even when its fitted QR residual is a poor approximation to the uncertainty at the rounded weights. In particular, a weight computed this way need not minimize the variance reconstructed at stored precision. The solver can still use reverse projections and a tail norm for weighting. The public source list, private reading variance and reported uncertainty come from the signed replay. Repeated readings, purely shared sequential pairs and sequential descendants of a joint also reconstruct ordinary loadings from the pedigree. Named additions travel with the summary that received them.

In `tests/measure/l5_fusion_variance`, the binary128 replay requires absolute variance error at most 64 × 2⁻⁵³ times the direct variance, including exact zero for a zero reference. This is an empirical criterion at the returned weights. For (1, 1) and (−1 + 2⁻⁵⁰, −1), the minimum over real affine weights is about 9.86 × 10⁻³². The returned binary64 weights give about 1.54 × 10⁻³¹ both before and after sequentially repeating the first reading. The sweep of 24,576 operations had no R5 refusals and uses at most four IDs. A separate enumeration over six IDs with positive loadings and private variance 16 gave 1,340 R5 refusals among 3,136 ordered pairs. These rates depend on the support distribution.

#### Additions to a computed uncertainty

A subsequent fusion must see the added uncertainty even when it encounters the same reading again. `fusion_add_error` leaves a zero addition unchanged. A nonzero addition attaches a unit-scale named source to the summary and commits its weights. A later joint fusion uses this summary as one operand. Reopening the earlier axes would discard the addition. Original observations keep their identities and private variances. A fifth surviving source returns R5.

At a partial overlap, if both summaries carry a nonzero loading for a tagged addition, the common operand must carry that ID with nonzero loading too. Otherwise the correction returns R3. For example, when both children include a common unit-variance reading widened by 0.5, the unmodified reading cannot stand in for the widened one. Matching IDs are necessary but cannot establish that the entire common calculation matches. The stored net loadings do not record each contribution before aggregation.

`numerical_source` uses one solver source across trajectories, as required by ADR-039. At a partial overlap, a solver source present on both sides triggers R3 because its contribution cannot be attributed to the common readings alone. An explicit second addition combines the magnitudes in quadrature. `fuse_trajectory_numerical` supplies the floor only to operands that lack it. For two independent unit-variance readings with a common floor of 0.25, the variance is 0.5 + 0.25² = 0.5625.

Ville widening, polyhedral inflation, conditional covariance adjustment, and nonfatal hardware syndrome conditioning each have a distinct operation tag. The tag and sorted observation IDs determine the source ID. Two copies widened by the same operation share their added error. The label cannot distinguish different computations over the same observations. Hash collision is also possible within a tag. `correlated_from_source` raises a panic on an external source ID in the inclusive range 6000000000000000000 through 6288230376151711744.

### 9. Derived values (founder decision of 2026-12-26)

A transformation commits one axis. Its nonzero `derived_id` comes from the
same allocator as `reading`. Copies retain it. Zero in this field means no
transformation label, including on ordinary fusion nodes. The observation
slots still name **origins**. Use `fusion_observation_id` to enumerate them
and `fusion_weight` for their signed coefficients. A transformation label
does not grant an extra independent measurement.

For a function of X and Y with slopes a and b, store a·wᵢ(X) + b·wᵢ(Y)
once per immutable origin i. Keep zero coefficients for overlap checks.
An origin's private variance vᵢ contributes wᵢ²vᵢ to the variance and
wᵢ(X)wᵢ(Y)vᵢ to a later covariance. Shared source amplitudes combine
with the same slopes. Thus the mean of independent unit-error readings
has covariance 1/2 with either parent. Fusing it with either parent
returns the mean with u = √(1/2). The old mean reused the first ID,
so pairing it with the second reading reported √(1/3) for an estimate
whose actual uncertainty was √(5/9).

| Case | Rule |
|---|---|
| `mean_across_groups` | Coefficients (1/2, 1/2) propagate the input variances and covariance into the uncertainty of the mean, including any heterogeneity already in the inputs. The result neither adds nor stores `var_het_preserved` and does not estimate individual spread. ADR-041 flags the collapse through E376 and E377. |
| Doob innovation | Exact linear coefficients (1, −persist_weight). Ordinary partial overlap still requires joint fusion or refusal. |
| Reciprocal or mean of reciprocals | Propagate signed derivatives. A shared origin on a nonlinear path gives R2 by default, even if the coefficient cancels. For `map_groups_nonlinear_inv`, the squared half-spread of the two mapped values sets a floor on the propagated variance. |
| Explicit `fuse_seq_first_order` or `fuse_joint_first_order` | Use the derivative covariance for that shared path. The sequential operation commits the literal pair even for partial overlap. The result carries `approximate = true`, inherited downstream. |
| Group unit with a supplied marginal | Retain the source reading as provenance. No slope was supplied, so refuse reuse of that origin even with first-order consent. |
| Jensen midpoint and stratified wild-type constant | Fixed shifts have slope one. The supplied constant has slope zero on both target and mediator. |
| Conditional widening | Keep the same reading. The unchanged value and residual plus a named `ERROR_CONDITIONAL` amplitude √max(0, shift) give the specified diagonal variance increment. |

ADR-041 marks a group mean as `HET_COLLAPSED` and `POP_MEAN_ESTIMAND`.
E376 refuses direct reciprocal exposure on that mean. E377 refuses
individual safety and Gaussian-tail decisions on it. These checks preserve
the distinction statically. Callers must carry the numeric heterogeneity
separately for later use.

Ordinary derivations retain the union of both operands’ group IDs for E378.
`seal_fold_group` discharges only its named group on the returned value.
The population mean retains its separate ADR-041 collapse rule. The checker
tracks nonnegative literal IDs within a function. After 62 distinct IDs,
additional groups share a conservative bit that a single fold cannot clear.

`project_doob_innovation(sampled, history_obs, persist_weight)` discharges
the endogenous clock on `sampled` alone. The checker then joins the
history’s provenance, including selection, hardware and group obligations.
It retains history even for a literal zero weight, so a zero contribution
can still cause a conservative refusal.

Field projections and numeric casts can carry a Q scale or an obligation
time through a derived value. A join of two different known scales, current
times or seal times retains the conflict. A subsequent scale check (E379)
or prescription check (E384) rejects the conflicting metadata in either
operand order.

At the stored coefficients, replay each ordinary source from the original
readings by the signed rule in §8. For a named error added to an input
summary, use its two signed amplitudes with the transformation slopes.
The resulting loadings and private variance define the next solver axis.
Discard both parents’ open axes and private QR coordinates. A later joint
can reopen that single axis with its committed coefficients intact.

Each origin retains the strongest path used to reach it (raw, linear,
nonlinear, unspecified). A subsequent joint solve can reopen joint axes,
but cannot reopen a transformation. A partial Chong–Mori subtraction
involving a transformed axis returns R2 because its origin list alone
does not establish the likelihood being subtracted. The approximation
flag records consent used at fusion. Reciprocal marginal uncertainties
themselves are first-order. Transformation rounding numbers are estimates.
Reopening keeps the strongest path per origin. A refusal retains inherited
approximation flags and the paths that fit in the four observation slots.

For two mapped groups, squared half-spread is the squared standard error
of their mean estimated from the two values. With scale 16 and independent
unit errors at 2 and 8, the slopes −2 and −0.125 propagate variance
4.015625. The half-spread is 3, so the excess 4.984375 brings the
variance to 9. Equal mapped values retain all propagated uncertainty.

A supplied group variance and any positive excess of the squared mapped
half-spread or squared Jensen half-width over propagated variance are
modelled as independent private errors keyed by
the fresh ID. Each positive term consumes one observation slot. A fifth
origin, fifth surviving named source, or exhausted allocator returns R5.
The label and coefficients describe library constructors. Hand edits to
`cv` can still disagree with the pedigree.

The run-pass witness is `tests/run-pass/fusion_identity_derived.sio`.
For the invariant check, feed the compiled `tests/oracles/fusion/derived.sio`
program's stdout to the C++23 executable built from the sibling
`derived.cpp`. It reconstructs the original error components from the seed
and checks the variance of the returned weights independently of optimality.
Run `derived_cross.sio` and `derived_cross.cpp` the same way. For 256
seeded triples they check transformed joints, repeated origins, reopened
axes, and additions on both readings and summaries. The binary128
comparison uses the relative criterion in §8, including exact zero.

## Witnesses

These are the expected outcomes under the decision. Compiler diagnostics and rewrite permissions are prospective.

1. Σ = [[1,1,0],[1,3,1],[0,1,1]]:
   - both binary trees give weights (1/2, 0, 1/2) and variance 1/2;
   - `fuse_joint` gives (2/3, −1/3, 2/3) and variance 1/3;
   - binary reassociation is accepted; replacement by the joint node is rejected as a rewrite.
2. D = 0 and positive marginal variances with distinct observations A, B: (AB)A, A(BA) and AB all give (1/2, 1/2) per observation.
3. (z·x)·(y·z) with independent x, y, z, of variances 1, 2, 0.5 and means 1, 2, 3:
   - written with `fuse_seq` and z as one binding: refused at compile time, naming z (run time today: status R2);
   - with the opt-in: mean 2.2857142857, variance 0.2857142857, and the provenance names z as subtracted.
4. The same tree with z sharing an error source with x, with the opt-in: refused (R3).
5. A fusion that would retain a fifth surviving source: refused (R5).
6. Two readings created at one site in a loop, fused so that a node's children may partially overlap: compiles and is refused at run time (R2) on partial overlap. Disjoint or nested children pass the overlap check.
7. **Regrouping removes an intermediate R5 refusal.** Distinct readings A, B, C (IDs 100, 200, 300) have values 3, 6, 9 and independent residual variances 1, 0, 1 respectively. Their signed amplitudes on independent unit sources s1 through s5 are A = (1,1,0,0,0), B = (0,0,1,1,1), C = (−1,1,0,0,0).
   - **Prediction.** Covariance 3I gives equal weights of 1/3, mean (3 + 6 + 9)/3 = 6 and variance (3 + 3 + 3)/9 = 1. The direct joint cancels s1 and fits four sources (status 0). The A,B prefix needs five slots and refuses (R5). The outer joint propagates R5 before C can cancel s1.
   - **Observed.** All three predictions held with `./bin/souc run` on tree `fa3b9217`, with the same stdlib as main `ace9aa30`. Engine banner: `Madaros v0.80.0 -- the Sounio self-hosted compiler`.
     - `fuse_joint3(A,B,C)` returned status 0, four sources (s2, s3, s4, s5), value 6 and variance 1. Both numeric equality checks passed.
     - `fuse_joint2(A,B)` returned status 5, zero sources, value 0 and variance 0.
     - `fuse_joint2(fuse_joint2(A,B),C)` returned status 5, zero sources, value 0 and variance 0. In both refusals the zero fields carry no estimate.

## Prior art

Prior art does not block building.

- **The split into a binary and an n-ary operator** for non-associative binary rules: Jøsang, *Subjective Logic*, ch. 12; van der Heijden, Kopp & Kargl, arXiv 1805.01388 (2018).
- **Subtracting the common information:** Chong & Mori's information graph, under conditional independence of private data given x and the common data, p(x|Z1∪Z2) ∝ p(x|Z1)·p(x|Z2)/p(x|Z1∩Z2). DARPA Distributed Sensor Networks reports: Chong, Mori, Tse & Wishner, *Distributed Hypothesis Formation in Distributed Sensor Networks*, final report AI&DS TR-1015-02, May 1983 (DTIC ADA133849); Chong, Chang, Mori & Spain, *Distributed Tracking in Distributed Sensor Networks*, final report ADS TR-1128-02, May 1988 (DTIC ADA237125); later formalised by Mori (DTIC ADA399141); survey in Liggins, Chong, Kadar, Alford et al., *Distributed fusion architectures and algorithms for target tracking*, Proc. IEEE 85(1), 1997.
- **Topology-restricted exact decentralised fusion:** the channel filter (Grime & Durrant-Whyte; Ridley et al., FUSION 2002); junction-tree DDF (Makarenko et al., FUSION 2009).
- **Automatic exact inference in a language:** Birch and delayed sampling (Murray et al., AISTATS 2018, arXiv:1708.07787; Murray & Schön, Annual Reviews in Control 46, 2018). The program means a posterior (reading A of §7); a type (`Random<Real>`) marks what may be marginalised analytically, which changes variance but not meaning. Their forest restriction is the analogue of laminarity, with the opposite policy: outside a tree they fall back silently, while this ADR refuses a partially overlapping node unless an opt-in is declared.
- **What Sounio adds** (not yet searched as a novelty claim): under this proposal the common observation set is known from observation identity; the written estimator is the meaning by default, and any move toward the optimum is either the explicit `fuse_joint`, or an explicit opt-in that is itself a declared, certifiable assertion.

## Acceptance and open items

Accepted by the founder on 2026-12-21. The items owed before acceptance are met: the Lean results (item 1), the floating-point contract (§8) and the Birch read. What stays open does not block the decision and is tracked on line 5 of the project map.

1. **Lean.**
   - On `main` in lib `Fusion` of `formal/lean4`: binary weights and minimum, the degenerate and repeated-observation tie-break (`Binary.lean`); the reassociation predicate and tree agreement (`Reassociation.lean`).
   - In `formal/lean4/fusion/joint/` (Mathlib, rev `db584cd6`): for positive definite Σ, `fuse_joint` optimality and regrouping with axes retained (`FuseJoint.lean`); laminar trees equal the joint GLS (`laminar_joint`, the "if" direction only, for covariances with a common term k plus strictly positive private variances, k = 0 being the independent case); the Chong–Mori-corrected node equals the joint GLS under the scalar separator or block innovation precision factorisation for Gaussian conditional independence (`chong_mori`, `chong_mori_blocks`). Built from source and axiom-audited at commit `ace9aa3014787f48cf45ad19a06ff613ff3eeaac` (DARWIN Slurm job 47531, Lean v4.33.0, Mathlib `db584cd6`): 39 theorem reports, 38 with exactly `[propext, Classical.choice, Quot.sound]` and `weight_equation` with none. No CI job builds `formal/lean4/fusion/joint`, so this holds for that commit only; a CI gate is a follow-up, not a condition of acceptance.
2. **Numerics:** §8. Open: a Madaros run of the §8 cases under the diversity rule, cross-backend identity, and a designed Type B rounding component (§8.4).
3. **Novelty, which does not block:** Birch and delayed sampling were read on 2026-12-21. They treat the program as a posterior (reading A), mark by type (`Random<Real>`) which variables may be treated analytically, restrict analytic treatment to forests (one parent per node) and fall back silently to sampling otherwise; they do not treat shared evidence or provenance. A five-angle search is still owed before any novelty claim about §4 or §7.
4. Madaros implements the local compile-time check in §4. The runtime guard remains necessary for uncertain identities.
