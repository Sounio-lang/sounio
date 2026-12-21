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
- The stdlib checks overlap at run time. The compiler checks and diagnostics described below are proposed.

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

- **Default: refused.** Today R2 carries offending IDs. The proposed diagnostic names the shared reading(s) and suggests `fuse_joint` or a laminar rewrite of the tree.
- **Opt-in: the Chong–Mori correction.** The program asks for it explicitly at the node (`fuse_seq_overlap` in the stdlib today; the surface form is fixed when the compiler check lands). The node is then computed as I = I_a + I_b − I_c, so that the common information is counted once, and the rewrite is recorded in the provenance of the resulting `Knowledge`: the node, the common observations subtracted, and the use of a correction in place of literal binary evaluation. Today `Fused` records the node and subtracted IDs, without comparing numerical values.
- **What the opt-in asserts.** For Gaussian likelihoods, conditional independence of the private parts given the common readings and the unknown mean suffices for exact information subtraction. Today the run time conservatively rejects any shared nonzero source ID between distinct readings in the union (R3). It cannot see undeclared sources. Writing the opt-in is therefore a declared assertion of conditional independence. It is to use the mechanism modelled for declared independence assertions in N-26 (scoped, listed in the `used` set of a `decide` certificate, removal refuses the verdict). Wiring it into that certificate is owed by N-26 (§7) and does not block this ADR.
- **Where the refusal happens.** Observation identity is a run-time value; the proposed type carries creation-site may-sets and scope.
  - Certain partial overlap (e.g. witness 3 with z bound once): compile error.
  - Possible partial overlap (e.g. readings created at one site inside a loop): compiles; the run time refuses (status R2 today) if partial overlap occurs.
  - Must-disjoint: accepted.
  - Invariant: no value leaves a partially overlapping node without the opt-in. This ADR does not claim the check is purely static.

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

Measured on 2026-12-21 with a C++23 model of the stdlib formulas at `ace9aa30` and a `__float128` reference (seed 20261221; the predictions were written before the run; one did not hold and one held in part). The numbers below are **observed maxima over the sampled domains**, not proved uniform bounds. A Madaros run of the same cases is owed.

1. Arithmetic is binary64, round-to-nearest-even, no contraction to FMA, correctly rounded `sqrt`. Every branch (guards, small-D switch, Jacobi stop and cap) is then a deterministic function of the inputs on any backend that honours the numeric-contract floor. Cross-backend bit identity of fusion is not yet measured.
2. The correlation guard `s*s <= u*v*(1 + 4e-15)` (and `|h| <= 1 + 4e-15` after equilibration in `solve_joint`) admits rounding. Sampled domain: exactly proportional amplitude vectors with one to five terms, amplitudes spanning about e^±3, ratio λ in [0.1, 10]; 10⁷ pairs gave no refusal and a largest observed excess of 1.33·10⁻¹⁵. Within that domain an R4 from the guard means the correlation exceeds 1 by more than the rounding observed there. Outside it (more terms, wider dynamic range) no bound is claimed. (The prediction of rare false refusals, from a worst-case bound of about 6·10⁻¹⁵, did not hold.)
3. Weight accuracy, relative to max(1, |w|), observed maxima: about 1·10⁻⁸ for D/scale > 10⁻⁷, where `fuse_seq` uses the direct formula (observed error about 8·10⁻¹⁶/(D/scale)), and about 3·10⁻¹¹ for D/scale ≤ 10⁻⁷, where it uses amplitude differences. The amplitude-difference formula used everywhere showed at most 2·10⁻¹³ above the switch; adopting it is a stdlib change for a train, not decided here. Where |w| is large (e.g. a = 1, b = 1 + 3·2⁻⁵² on one shared source gives w ≈ 1.5·10¹⁵), the relative bound still holds but the absolute weight error can be of order 0.1.
4. Rounding is not yet part of the reported uncertainty. The numeric contract makes kernel rounding a GUM Type B component of `Knowledge`. The weight error alone contributes |Δw|·|x − y|; with item 3 that is about 1·10⁻⁸·max(1, |w|)·|x − y| above the small-D switch (3·10⁻¹¹ below), as an observed deterministic magnitude, not a standard uncertainty. A Type B component must also cover the rounding of the rest of the arithmetic and state its distribution; designing it belongs with the compiler station.
5. Jacobi in `solve_joint` (n ≤ 4): at most 25 rotations observed in 1.2·10⁶ random equilibrated SPD/PSD matrices with condition numbers up to 10¹⁶, against a cap of 128. R6 at the cap means the stopping criterion (largest off-diagonal ≤ 2.3·10⁻¹⁶) was not met within 128 rotations; it does not by itself establish intrinsic non-convergence.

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
4. The compile-time half of §4 (must-overlap error) is the compiler station of line 5; open.
