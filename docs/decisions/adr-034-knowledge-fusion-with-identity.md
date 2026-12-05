<!-- docs:meta
topic_id: repo.docs.decisions.adr-034-knowledge-fusion-with-identity
authority: repo_only
audience: users
last_validated: unvalidated
validated_by: none
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.decisions.adr-034-knowledge-fusion-with-identity
-->

# ADR-034: Fusion of Knowledge with identity — `fuse_seq`, `fuse_joint`, and corrected partial overlap

- Status: **Proposed** (2026-12-05)
- Deciders: Demetrios Chiuratto Agourakis
- Refines: ADR-032 (epistemic typed core: source sets travel with values); ADR-016 (epistemic merge).

## Context

Two estimates of the same quantity often share evidence: a common error source (the same calibration, the same instrument) or the same observation used twice. Fusing them as if they were independent double-counts that evidence and reports an uncertainty that is too small. That is a lie the type system can see, because `Knowledge` already carries source identity.

### What the code has today

Read on main `ab9d68a`, 2026-12-05.

- `stdlib/epistemic/correlation.sio` holds `CorrelatedValue`: a value, up to four error sources (id, sensitivity, u) and `residual_u2`.
  - `covariance(a, b)` sums the contributions of shared sources.
  - `combine_correlated` forms ca·a + cb·b and merges sensitivities by source id.
  - This is the substrate generalised least squares (GLS) fusion needs.
- Two defects matter for fusion:
  - No operator fuses two estimates of the same quantity. `fusion.sio` is Dempster–Shafer and `combine.sio` holds Beta / DS / interval rules; none of them tracks identity.
  - **A fifth error source is silently absorbed into `residual_u2`.** It loses the identity covariance needs, so a correlated pair would be fused as independent.

### Measurements

The prediction for each was written before the run.

| Measurement | Instrument | Result |
|---|---|---|
| Pairwise BLUE fusion with tracked sensitivities (F_id) | `fz.cpp` | Non-associative exactly when sources are shared. The associator scales as share². Dropping identity restores associativity. |
| A lazy n-ary node observed by the joint GLS | `fz2.cpp` | Associative, with gap exactly 0. Never worse in variance than any binary tree over the same operands. |
| Moufang identities | Madaros-compiled `.sio` plus a C++23 twin, which agree to every printed digit (commit `8316c0991`) | M3 and M4 fail even for independent operands. M1 and M2 fail only with shared sources. |
| Laminarity | `fz4.cpp` | With independent observations, a binary fusion tree equals the joint GLS of its distinct observations iff every node's children are disjoint or nested (laminar). Every partially overlapping node loses information. |
| Chong–Mori correction on the failing M3 node, (z·x)·(y·z) | C++23 | Adding the children and subtracting the common observation z recovers the joint optimum exactly: variance 0.2857 against 0.3111 for the binary step. |

The law profile of F_id is commutative, idempotent, alternative, non-associative and not Moufang. Flexibility follows from commutativity and adds nothing.

## Decision

### 1. Two identity levels

A fused value records:
- **error sources:** ε_s with sensitivity c_s and u_s, from which covariance derives;
- **observations:** which readings entered, and with what total weight w_obs.

### 2. Two operators

The choice between them is a scientific act the program states. Neither is the default.

- **`fuse_seq(x, y)` is binary GLS.**
  - Weight: w = (Var y − Cov) / (Var x + Var y − 2·Cov).
  - Result: `combine_correlated(x, y, w, 1 − w)`. The weights are committed at each node.
- **`fuse_joint(x1, …, xn)` is an n-ary node observed by the joint GLS.**
  - Weights: w = Σ⁻¹1 / 1ᵀΣ⁻¹1.
  - Associative and commutative by construction, and optimal.

### 3. Tie-break

Among minimum-variance unbiased combinations, `fuse_seq` returns the one that minimises Σ_obs w_obs², where w_obs is the summed weight of each observation. This keeps `fuse_seq` commutative on per-observation state, and keeps (AB)A = AB when Var(B − A) = 0. The prototype rule "D = 0 returns the left operand" is not adopted: it is not commutative.

### 4. Partial overlap: correct and declare

Founder decision, 2026-12-05.

When a `fuse_seq` tree has a node whose children share some observations without one containing the other:
- **if** the common observations are available as values and share no error source with the rest, the compiler compiles that node in the Chong–Mori form, I = I_a + I_b − I_c, so that the common information is counted once;
- it **records the rewrite in the provenance of the resulting `Knowledge`**: the node, the common observations subtracted, and the fact that the value differs from the literal binary evaluation;
- the correction is never silent.

### 5. What the compiler may rewrite

- **`fuse_joint`:** any reassociation or permutation.
- **`fuse_seq` reassociation (AB)C ↔ A(BC):** only where the reassociation predicate holds (fz3: 0 mismatches over 2·10⁵ exact instances), decided at compile time when Σ is static. There is no run-time-guarded rewrite in v1.
- **(AB)A → AB:** when both A are the same observation identity, not merely equal values.
- **Moufang-style rewrites of `fuse_seq`:** forbidden, because they are unsound.
- **A `fuse_seq` tree → `fuse_joint`:** never an optimisation, because it changes the value. A lint may suggest it when information is lost, since the joint result is never worse.

### 6. Refusals

The compiler refuses, naming the offending identities:
- fusion of a value whose identity set was truncated (the fifth-source defect), until that defect is fixed;
- a partially overlapping node whose common part is not available as a value;
- a partially overlapping node whose observations share an error source (conditional independence fails, so the Chong–Mori form is not exact);
- a Σ that is not positive semi-definite, or two zero variances.

## Witnesses

Each witness has a prediction stated before running.

1. Σ = [[1,1,0],[1,3,1],[0,1,1]]:
   - both binary trees give weights (1/2, 0, 1/2) and variance 1/2;
   - `fuse_joint` gives (2/3, −1/3, 2/3) and variance 1/3;
   - binary reassociation is accepted; replacement by the joint node is rejected as a rewrite.
2. D = 0 with distinct observations A, B: (AB)A, A(BA) and AB all give (1/2, 1/2) per observation.
3. (z·x)·(y·z) with independent x, y, z, of variances 1, 2, 0.5 and means 1, 2, 3:
   - it compiles to mean 2.2857142857 and variance 0.2857142857;
   - the provenance names z as subtracted.
4. The same tree with z sharing an error source with x: refused.
5. The fifth-source value fused: refused until the substrate is fixed.

## Prior art

Prior art does not block building.

- **The split into a binary and an n-ary operator** because the binary one does not associate: Jøsang, *Subjective Logic*, ch. 12; van der Heijden, Kopp & Kargl, arXiv 1805.01388 (2018).
- **Subtracting the common information:** Chong & Mori's information graph, p(x|Z1∪Z2) ∝ p(x|Z1)·p(x|Z2)/p(x|Z1∩Z2) (DARPA DSN reports 1983 and 1988; Mori, DTIC ADA399141).
- **Topology-restricted exact decentralised fusion:** the channel filter (Grime & Durrant-Whyte; Ridley et al., FUSION 2002); junction-tree DDF (Makarenko et al., FUSION 2009).
- **Order dependence of sequential track fusion:** Bar-Shalom; Julier & Uhlmann.
- **What Sounio adds.** The common part of every fusion node is known statically from observation identity, so exactness does not need a topology restriction or run-time pedigree tracking, and the correction is declared in the value's provenance.

## Owed before Accepted

1. **Lean**, with `#print axioms` for each theorem:
   - the reassociation predicate;
   - the tie-break preserving (AB)A → AB;
   - `fuse_joint` associativity and optimality;
   - laminar trees equal the joint GLS;
   - the Chong–Mori-corrected tree equals the joint GLS under conditional independence.
2. **Substrate:** fix the silent fifth-source absorption in `correlation.sio`, by refusing with a diagnostic or by widening the collection.
3. **Implementation** in `stdlib/epistemic/` (Sounio), with the C++23 instruments as twins (the diversity rule applies).
4. **Numerics:** singular Σ beyond D = 0, and the floating-point contract for the weights.
5. **Novelty, which does not block:** read Birch / delayed sampling (Murray et al.) before any claim that the compile-time correction is new.
