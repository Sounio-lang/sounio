<!-- docs:meta
topic_id: repo.docs.decisions.adr-045-certified-structure-constant-algebras-and-fano-decidability
authority: repo_only
audience: users
last_validated: 2026-12-15
validated_by: adr045_structure_constant_algebra_cert_gate
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.decisions.adr-045-certified-structure-constant-algebras-and-fano-decidability
-->

# ADR-045: Certified Algebraic Laws from Structure Constants, Constructive Fano Decidability, and IEEE-754 Zero-Divisor Safety

- Status: accepted
- Date: 2026-12-15
- Deciders: Demetrios Chiuratto Agourakis
- Supersedes: —
- Superseded by: —

## Context

Prior to ADR-045, algebraic law declarations (`algebra Name over T { add: ...; mul: ...; reassociate: ... }`) trusted user-written law keywords (`commutative`, `associative`, `alternative`) verbatim unless checked against a small name-derived tag (`Octonion` vs `Sedenion`), and `formal/NonAssocHessian.lean` carried an unproved axiom `decidable_fano` whose predicate `(i + j + k) % 2 = 1` misclassified Fano lines (`(1, 2, 3)` has sum parity `0` while non-Fano `(1, 2, 4)` has sum parity `1`). In addition:

1. **The Sedenion Basis-Square Trap**: checking alternativity on basis pairs alone (`[e_i, e_i, e_k] = 0`) passes all `256` pairs in Sedenions (`S16`), whereas vector-level `(x * x) * y = x * (x * y)` fails (e.g. `x = e_1 + e_10`, `y = e_4`), caught cleanly by polarized trilinear alternativity `[e_i, e_j, e_k] + [e_j, e_i, e_k] = 0` (`672` failing triples in `S16`).
2. **Opaque Reassociation vs Certified Subalgebras**: custom algebras named outside `Octonion`/`Sedenion` or subsets of `S16` (such as quaternionic `{e_0, e_3, e_9, e_10}`) lacked a general structure-constant checker and e-graph reassociation oracle.
3. **IEEE-754 Zero-Divisor Collapse**: rewriting an annihilating two-blade product `(u * v)` over `f32`/`f64` unconditionally to `0.0` silently erases `NaN` and `Inf - Inf` hazards when scalar coefficients overflow or are non-finite.

## Decision

1. **Constructive Fano Decidability (Lean 4 Core `formal/NonAssocHessian.lean`)**:
   - Remove `axiom decidable_fano` and replace it with the constructive XOR collinearity predicate `isFanoCollinear(i, j, k)` (`1 <= i,j,k <= 7`, pairwise distinct, `i xor j xor k = 0`), lowering the repository Lean axiom total from `59` (10 files) to `58` (9 files).
   - Mechanize `sum_parity_misclassifies_fano_123_and_nonfano_124` showing `(1, 2, 3)` and `(1, 2, 4)` fail under index-sum parity.

2. **Certified Structure-Constant Law Verification (`formal/SCStructureConstantCert.lean`)**:
   - Prove `certComm_sound`, `certAssoc_sound`, `polarized_left_alt_sound`, `polarized_flex_sound`, and `support_mask_reassoc_sound` for arbitrary structure-constant tensors `T : Fin n -> Fin n -> Fin n -> Int` in pure Lean 4 core (no Mathlib, no `sorryAx`, no custom axioms).
   - Certify complete finite Cayley-Dickson censuses (`H4`: `0`, `O8`: `168`, `S16`: `1848` non-associative triples; `S16` basis-square trap `0` diagonal vs `672` polarized alternativity failures; `0` polarized flexibility failures; `84` primitive ZD elements / `42` assessors / `7` box-kites × `12` vertices / `336` ordered annihilating pairs) and exact integer vs IEEE-754 extended float ZD safety (`exact_int_zd_pair_annihilates`, `ieee754_zd_collapse_sound_iff_finite_product`).

3. **Compiler, Error Codes (`E252`, `E395..E398`), and E-Graph Saturation (`reassoc_strategy == 3`)**:
   - Extend `algebra` declarations with optional `cayley_dickson: <k>`, `rule(i, j, coeff, k)`, `mul: ..., flexible | non_flexible`, `zd_collapse: finite_guarded | float_zero`, and `reassociate: certified_selective`.
   - Harden `E252` (`fano_selective` rejected for `dim > 8`, `cd_level >= 4`, or non-alternative structure-constant tables) and enforce:
     * `E395`: declared `commutative` / `associative` refuted by structure constants;
     * `E396`: declared `alternative` refuted by polarized trilinear associators;
     * `E397`: declared `flexible` or `certified_selective` lacks certified flexible structure constants;
     * `E398`: `zd_collapse: float_zero` refused on zero-divisor algebras over `f32`/`f64` (requiring `finite_guarded` or an integer carrier).
   - Add `reassoc_strategy == 3` (`certified_selective`) to `self-hosted/ir/egraph.sio` so sub-support reassociation checks the structure-constant tensor directly across unioned/multiplied e-classes (`T91..T93`).

4. **Cross-Silicon Physical Verification**:
   - Ship `stdlib/algebra/structure_cert.sio` and `benchmarks/gpu/adr045_cayley_dickson_structure_cert_gpu.py` (`clang-19` NVPTX PTX + CUDA driver API) verifying `H4..P32` (`32,768` Pathion triples: `15,960` non-associative / `10,080` polarized alternativity failures, `0` diagonal basis-square or flexibility failures), 7-box-kite/84-ZD census, and `65,536`-element IEEE-754 ZD `NaN`/overflow parity across CPU, NVIDIA L4, and NVIDIA RTX 4000 Ada (`bit_diffs = 0`).

## Consequences

- `formal/AXIOM_INVENTORY.md` tracks `58` axioms across `9` files (`0` in `NonAssocHessian.lean`, `0` in `SCStructureConstantCert.lean`), all verified with `0 sorryAx`.
- All legacy algebra tests (`antigarbling_third_axis_gate.sh`) remain backward compatible when no structure-constant table is declared.
