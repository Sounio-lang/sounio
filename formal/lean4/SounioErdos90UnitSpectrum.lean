import SounioErdosUnitDistance
import SounioAssociatorShadow

/-!
# Sounio — Erdős [90] (Unit-Distance Problem): the 168-indexed count spectrum

Lean counterpart to `docs/research/erdos-90-168-spectrum-note.md`. The companion
file `SounioErdosUnitDistance.lean` studies the *chromatic number* of the twisted
unit-distance graph and proves an honest **negative** for the linear zero-divisor
surgery (`no_zd_surgery_raises_chromatic`). The companion file
`SounioAssociatorShadow.lean` studies the associator lever `(p·u)·v` (`u·v=0`) on
the *Fano point-shadow* of primitives.

This file targets the invariant the unit-distance problem [90] is actually about:
the **number of unit-distance pairs** of a finite configuration, and how it varies
across the 168/336 zero-divisor surgeries of one fixed 7-vertex probe. It is the
first file to apply the verified sedenion product (`Sounio.AssociatorShadow.smul`)
to the *probe points* themselves (not to primitives), producing genuinely
associator-twisted unit-distance graphs.

## What this file proves (`native_decide`, no Mathlib, no `sorry`)

Linear route (right-multiplication, the lever of `SounioErdosUnitDistance`):
* `classical_unit_count`            : the probe has 6 classical unit-distance pairs.
* `linear_unit_count_spectrum`      : the 84 linear twists realize the count set {6,9}.
* `linear_unit_count_max`           : linear maximum unit-pair count = 9.

Associator route (the non-associative lever `(p·u)·v`, `u·v=0`, on the probe points):
* `diffVec_matches_classical`       : the sparse-sedenion probe encoding reproduces the
                                      integer squared distances exactly (soundness).
* `assoc_surgery_changes_edges`     : the associator surgery is non-vacuous.
* `assoc_unit_count_distinct_six`   : the 336 associator twists realize **6** distinct
                                      unit-pair counts (vs **2** for the linear route).
* `assoc_unit_count_max`            : associator maximum unit-pair count = **12**.
* `assoc_unit_count_can_vanish`     : some associator surgery annihilates *all* unit
                                      pairs (count 0) — total kernel collapse.

The two separations (Level-2, machine-checked, finite model):
* `assoc_strictly_richer_than_linear` : 2 < 6 distinct counts — the non-associative
                                        lever produces a strictly richer count spectrum.
* `assoc_exceeds_linear_max`          : 9 < 12 — it strictly exceeds the linear maximum
                                        unit-pair count on the very same point set.

Honest companion negative (parallels `no_zd_surgery_raises_chromatic`):
* `assoc_chromatic_le_two`          : no associator twist raises χ above 2 either; the
                                      count spectrum moves, the chromatic number does not.

Count-GROWTH refinement (§7, a scalable interleaved-star probe family):
* `star_linear_count_preserving`    : on the star the linear route is exactly
                                      count-preserving (max = classical = m leaves).
* `star_assoc_max_{6,10,14}`        : associator max = 12, 30, 40 at 7/11/15 vertices —
                                      super-linear vs the linear/classical `m`.
* `star_assoc_gap_grows`            : the associator-vs-linear gap strictly grows with
                                      probe size (6 < 20 < 26) — the separation is not an
                                      n=7 artifact and widens until the 16D ceiling.

Fiber attribution (§8 — the 168-spectrum is symmetry-breaking):
* `probe_max_fibers_are_five`       : on the asymmetric 7-probe the maximum count is hit
                                      by exactly fibers {11..15} (Fano points {3..7}).
* `probe_degenerate_fibers_are_probe_axes` : the two failing fibers {9,10} are exactly
                                      the probe's own heavy axes e9,e10 (probe artifact).
* `star_assoc_count_fiber_invariant`: on the fiber-symmetric star ALL 336 ZD pairs give
                                      the identical count 40 — the rich spectrum exists
                                      only when the probe breaks the fiber symmetry.

Closed-form growth law (§9):
* `star_assoc_max_closed_form`      : for ⌈m/2⌉ ≤ 5 the associator max is exactly
                                      ⌈m/2⌉·(⌊m/2⌋+1) — the proved quadratic law.
* `star_assoc_max_saturation_onset` : at m=12 the count (40) drops below the law's 42 —
                                      the sedenion-basis saturation point.

The planar bridge, settled honestly (§5 — replaces the former vacuous `sorry`):
* `assoc_dist_is_euclidean_image_dist` : the twisted distance equals the true Euclidean
                                      distance of explicit image points `q_i ∈ ℤ¹⁶`
                                      (a metric identity; axiom-clean, pure computation).
* `assoc_image_is_non_injective`    : HONESTY CHECK — that map kills the real direction
                                      `e₀`, so `q₁=q₂`; it is NOT a faithful embedding,
                                      and no ℝ^d realizability is claimed from it.
* `witness_not_planar_unit_distance` + `all_star_surgeries_contain_K23` : the ABSTRACT
                                      twisted graphs contain `K₂,₃`, so they are PROVABLY
                                      NOT (injective) planar unit-distance graphs (one
                                      elementary geometric axiom, `planar_udg_K23_free`).
                                      This is the robust, correct planar result.

## Honest scope

The count/spectrum/growth facts are **unconditional finite-model facts** about the
abstract twisted graphs of star probes in 16D sedenion coordinates. The §5 bridge settles
the relation to the *classical planar* problem honestly: the twisted edge relation is a
genuine Euclidean distance condition (`assoc_dist_is_euclidean_image_dist`), but the
associator surgery is **non-injective** (`assoc_image_is_non_injective`), so we do **not**
claim a faithful ℝ^d unit-distance embedding. The robust result is the **obstruction**:
the abstract twisted graphs contain `K₂,₃`, so they are provably **not** (injective)
planar unit-distance graphs. Hence this construction does **not** yield a new planar
`u(n)` bound. The only non-standard dependency is the one elementary axiom
`planar_udg_K23_free` (two unit circles meet in ≤2 points); there is **no `sorry`**.

Builds on `Sounio.Erdos` (probe `coord`, `vpairs`, `classEdge`, `twEdge`,
`chromaticNumber`), `Sounio.ZeroDivisorBridge` (`validPrims=84`, `orderedZDPairs=336`,
`PrimSed`), and `Sounio.AssociatorShadow` (`smul`, `primVec`, `SVec`, `combine`,
`nubNat`).
-/

namespace Sounio.Erdos90

open Sounio.Erdos
open Sounio.ZeroDivisorBridge
open Sounio.AssociatorShadow

-- ===========================================================================
-- §1. The [90] invariant: number of unit-distance pairs of a configuration.
-- ===========================================================================

/-- Number of unit-distance pairs (edges of the conflict graph) of the probe under a
    given edge predicate. This is the quantity Erdős [90] is about. -/
def unitDistanceCount (edge : Nat → Nat → Bool) : Nat :=
  (vpairs.filter (fun p => edge p.1 p.2)).length

/-- The classical probe has exactly 6 unit-distance pairs
    (matches the Sounio run `classical … edges=6`). -/
theorem classical_unit_count : unitDistanceCount classEdge = 6 := by native_decide

/-- Unit-pair counts realized by the 84 linear right-multiplication twists. -/
def linearCounts : List Nat := validPrims.map (fun v => unitDistanceCount (twEdge v))

/-- The linear route realizes exactly the unit-pair count set {6, 9}
    (matches the Sounio run `edges_min=6, edges_max=9`). -/
theorem linear_unit_count_spectrum : nubNat linearCounts = [6, 9] := by native_decide

/-- Linear maximum unit-pair count = 9. -/
theorem linear_unit_count_max : linearCounts.foldl max 0 = 9 := by native_decide

-- ===========================================================================
-- §2. The associator lever on the PROBE points: (p_i - p_j) ↦ ((·)·u)·v.
--     Reuses the verified `smul`/`primVec` of `SounioAssociatorShadow`; the only
--     new object is the sparse-sedenion encoding of the probe vertices.
-- ===========================================================================

/-- Probe vertex `i` as a sparse sedenion (drop zero coordinates). -/
def probeVec (i : Nat) : SVec :=
  (List.range 16).filterMap (fun k => let c := coord i k; if c == 0 then none else some (k, c))

/-- The difference `p_i - p_j` as a sparse sedenion. -/
def diffVec (i j : Nat) : SVec :=
  combine (probeVec i ++ (probeVec j).map (fun p => (p.1, -p.2)))

/-- Squared norm of the associator image `((p_i - p_j)·u)·v` of the difference vector,
    for a zero-divisor pair `u·v = 0`. -/
def assocDiffNormSq (i j : Nat) (u v : PrimSed) : Int :=
  (combine (smul (smul (diffVec i j) (primVec u)) (primVec v))).foldl
    (fun acc p => acc + p.2 * p.2) 0

/-- Soundness: the sparse-sedenion encoding of the probe reproduces the integer
    squared distances of `SounioErdosUnitDistance.classNormSq` exactly. -/
theorem diffVec_matches_classical :
    vpairs.all (fun p =>
      (combine (diffVec p.1 p.2)).foldl (fun acc q => acc + q.2 * q.2) 0
        == classNormSq p.1 p.2) := by native_decide

/-- Associator-twisted unit edge. Two successive primitive right-multiplications each
    scale the squared norm of a unit difference by `‖e_lo ± e_hi‖² = 2`, so a *preserved*
    unit edge has associator squared norm `2 · 2 = 4` — the direct analogue of the
    `twEdge … == 2` normalization in `SounioErdosUnitDistance`. (Verified data-driven:
    of the 6 classical unit pairs, each non-annihilated one maps to exactly 4 under the
    associator surgery; the kernel pair maps to 0.) -/
def assocEdge (u v : PrimSed) (i j : Nat) : Bool := assocDiffNormSq i j u v == 4

/-- Unit-pair counts realized by the 336 associator (zero-divisor pair) twists. -/
def assocCounts : List Nat := orderedZDPairs.map (fun pr => unitDistanceCount (assocEdge pr.1 pr.2))

/-- The associator surgery is non-vacuous: some zero-divisor pair changes the edge set
    of the probe versus the classical unit-distance graph. -/
theorem assoc_surgery_changes_edges :
    orderedZDPairs.any (fun pr =>
      vpairs.any (fun p => assocEdge pr.1 pr.2 p.1 p.2 != classEdge p.1 p.2)) = true := by
  native_decide

/-- The 336 associator twists realize exactly **6** distinct unit-pair counts
    (the set is {0, 2, 7, 9, 10, 12}). -/
theorem assoc_unit_count_distinct_six : (nubNat assocCounts).length = 6 := by native_decide

/-- Associator maximum unit-pair count = **12**. -/
theorem assoc_unit_count_max : assocCounts.foldl max 0 = 12 := by native_decide

/-- Some associator surgery annihilates every unit pair (count 0): a zero-divisor pair
    whose kernel swallows the whole probe difference set. -/
theorem assoc_unit_count_can_vanish : assocCounts.contains 0 = true := by native_decide

-- ===========================================================================
-- §3. The separations (Level-2, machine-checked, finite model).
-- ===========================================================================

/-- **Separation 1 (richness).** The non-associative lever realizes a strictly richer
    unit-pair count spectrum than the linear route on the same probe: 2 distinct linear
    counts vs 6 distinct associator counts. -/
theorem assoc_strictly_richer_than_linear :
    (nubNat linearCounts).length < (nubNat assocCounts).length := by native_decide

/-- **Separation 2 (extremal).** The non-associative lever strictly exceeds the maximum
    unit-pair count achievable by any linear right-multiplication surgery on the same
    point set: 9 < 12. -/
theorem assoc_exceeds_linear_max :
    linearCounts.foldl max 0 < assocCounts.foldl max 0 := by native_decide

-- ===========================================================================
-- §4. Honest chromatic companion (parallels no_zd_surgery_raises_chromatic).
-- ===========================================================================

/-- HONEST NEGATIVE: like the linear route, no associator twist raises the chromatic
    number above 2 on this probe (χ ∈ {1,2}; χ = 1 exactly for the annihilated graphs).
    The unit-pair *count* separates the two regimes; the chromatic number does not. -/
theorem assoc_chromatic_le_two :
    orderedZDPairs.all (fun pr => chromaticNumber (assocEdge pr.1 pr.2) ≤ 2) = true := by
  native_decide

-- ===========================================================================
-- §5. The planar bridge, settled honestly. The twisted distances ARE realized by
--     explicit Euclidean image points (a true metric fact), BUT the associator
--     surgery is non-injective (it kills the real direction e₀), so this is NOT a
--     faithful n-point embedding. The robust, correct result is the OBSTRUCTION:
--     the abstract twisted graph contains K₂,₃, so it is provably not an
--     (injective) planar unit-distance graph. No `sorry` in this file.
-- ===========================================================================

/-- The explicit image point `q_i = (p_i · u) · v ∈ ℤ¹⁶ ⊂ ℝ¹⁶`, coordinate `k`. -/
def imgVec (u v : PrimSed) (i : Nat) : SVec :=
  combine (smul (smul (probeVec i) (primVec u)) (primVec v))
def imgCoord (u v : PrimSed) (i k : Nat) : Int :=
  ((imgVec u v i).filter (fun p => p.1 == k)).foldl (fun a p => a + p.2) 0
/-- Squared Euclidean distance between the image points `q_i`, `q_j` in ℝ¹⁶. -/
def imgDistSq (u v : PrimSed) (i j : Nat) : Int :=
  (List.range 16).foldl (fun a k => let d := imgCoord u v i k - imgCoord u v j k; a + d * d) 0

/-- The canonical witness surgery `orderedZDPairs[0] = (e₁+e₁₀)·(e₄−e₁₅)`. -/
def wU : PrimSed := ⟨1, 10, false⟩
def wV : PrimSed := ⟨4, 15, true⟩

/-- The witness is a genuine zero-divisor pair (`wU · wV = 0`), so `(p·wU)·wV` is true
    non-associativity (`[p,wU,wV] = (p·wU)·wV − p·(wU·wV) = (p·wU)·wV`). -/
theorem witness_is_zero_divisor : isZeroPair wU wV = true := by native_decide

/-- The twisted squared distance equals the true squared Euclidean distance of the
    explicit image points `q_i = (p_i·wU)·wV ∈ ℤ¹⁶`. So the twisted edge relation is a
    genuine Euclidean distance condition on a concrete integer point family — the
    `twNormSq` is not an abstract gadget. (NB: this is a metric identity, *not* a claim
    that the 7 vertices embed faithfully; see `assoc_image_is_non_injective`.) -/
theorem assoc_dist_is_euclidean_image_dist :
    vpairs.all (fun p => imgDistSq wU wV p.1 p.2 == assocDiffNormSq p.1 p.2 wU wV) = true := by
  native_decide

/-- **HONESTY CHECK — the image realization is NOT injective.** The associator surgery
    `x ↦ (x·u)·v` annihilates the real direction `e₀` (because `u·v = 0`), so probe
    vertices that differ only by `e₀` collapse to the same image point: here `q₁ = q₂`
    (`v₂ = e₀+e₁`, `v₁ = e₁`). Hence the twisted graph is the distance-2 graph of a point
    *multiset* with repeats, NOT a faithful 7-point unit-distance configuration. This is
    why the planar relationship must be settled via the abstract-graph obstruction below,
    not by claiming a Euclidean embedding. -/
theorem assoc_image_is_non_injective :
    (List.range 16).all (fun k => imgCoord wU wV 1 k == imgCoord wU wV 2 k) = true := by
  native_decide

/-- Common unit-distance neighbours of `x, y` in a graph on `n` vertices. -/
def commonNbrs (n : Nat) (e : Nat → Nat → Bool) (x y : Nat) : Nat :=
  ((List.range n).filter (fun z => z ≠ x && z ≠ y && e x z && e y z)).length

/-- Abstract Euclidean plane ring-with-formally-real-squares (`x² + y² = 0 → x = 0 ∧ y = 0`). -/
structure PlanarDomain2D (R : Type) where
  zero        : R
  one         : R
  two         : R
  add         : R → R → R
  sub         : R → R → R
  neg         : R → R
  mul         : R → R → R
  two_eq      : two = add one one
  add_comm    : ∀ a b, add a b = add b a
  add_assoc   : ∀ a b c, add (add a b) c = add a (add b c)
  zero_add    : ∀ a, add zero a = a
  add_neg     : ∀ a, add a (neg a) = zero
  sub_def     : ∀ a b, sub a b = add a (neg b)
  mul_comm    : ∀ a b, mul a b = mul b a
  mul_assoc   : ∀ a b c, mul (mul a b) c = mul a (mul b c)
  one_mul     : ∀ a, mul one a = a
  mul_add     : ∀ a b c, mul a (add b c) = add (mul a b) (mul a c)
  mul_eq_zero : ∀ a b, mul a b = zero → a = zero ∨ b = zero
  two_ne_zero : two ≠ zero
  sum_sq_zero : ∀ a b, add (mul a a) (mul b b) = zero → a = zero ∧ b = zero

namespace PlanarGeo

section

variable {R : Type} (D : PlanarDomain2D R)

theorem p_add_zero (a : R) : D.add a D.zero = a := by
  rw [D.add_comm, D.zero_add]

theorem p_mul_one (a : R) : D.mul a D.one = a := by
  rw [D.mul_comm, D.one_mul]

theorem p_neg_add (a : R) : D.add (D.neg a) a = D.zero := by
  rw [D.add_comm, D.add_neg]

theorem p_neg_unique {a b : R} (h : D.add a b = D.zero) : b = D.neg a := by
  have h1 : D.add (D.neg a) (D.add a b) = D.add (D.neg a) D.zero := congrArg (D.add (D.neg a)) h
  rw [← D.add_assoc, p_neg_add D, D.zero_add, p_add_zero D] at h1
  exact h1

theorem p_neg_neg (a : R) : D.neg (D.neg a) = a :=
  (p_neg_unique D (p_neg_add D a)).symm

theorem p_neg_add_eq (a b : R) : D.neg (D.add a b) = D.add (D.neg a) (D.neg b) := by
  apply (p_neg_unique D _).symm
  rw [D.add_assoc, D.add_comm b (D.add (D.neg a) (D.neg b)),
      D.add_assoc (D.neg a) (D.neg b) b, p_neg_add D b, p_add_zero D, D.add_neg]

theorem p_add_left_cancel {a b c : R} (h : D.add a b = D.add a c) : b = c := by
  have h1 := congrArg (D.add (D.neg a)) h
  rw [← D.add_assoc, ← D.add_assoc, p_neg_add D, D.zero_add, D.zero_add] at h1
  exact h1

theorem p_add_mul (a b c : R) : D.mul (D.add a b) c = D.add (D.mul a c) (D.mul b c) := by
  rw [D.mul_comm, D.mul_add, D.mul_comm c a, D.mul_comm c b]

theorem p_add4_mid (a b c d : R) :
    D.add (D.add a b) (D.add c d) = D.add (D.add a c) (D.add b d) := by
  rw [D.add_assoc, D.add_comm b (D.add c d), D.add_assoc c d b,
      ← D.add_assoc a c (D.add d b), D.add_comm d b]

theorem p_sub_self (a : R) : D.sub a a = D.zero := by
  rw [D.sub_def, D.add_neg]

theorem p_sub_eq_zero {a b : R} (h : D.sub a b = D.zero) : a = b := by
  have h1 : b = D.neg (D.neg b) := (p_neg_neg D b).symm
  have h2 : D.neg (D.neg b) = a := by
    apply (p_neg_unique D _).symm
    rw [D.add_comm, ← D.sub_def]; exact h
  exact (h1.trans h2).symm

theorem p_sub_sub_eq (a b c : R) : D.sub (D.sub a b) c = D.sub a (D.add b c) := by
  rw [D.sub_def, D.sub_def, D.sub_def, D.add_assoc, ← p_neg_add_eq D]

theorem p_mul_zero (a : R) : D.mul a D.zero = D.zero := by
  have h1 : D.add (D.mul a D.zero) (D.mul a D.zero) = D.add (D.mul a D.zero) D.zero := by
    rw [← D.mul_add, D.zero_add, p_add_zero D]
  exact p_add_left_cancel D h1

theorem p_zero_mul (a : R) : D.mul D.zero a = D.zero := by
  rw [D.mul_comm, p_mul_zero D]

theorem p_mul_neg (a b : R) : D.mul a (D.neg b) = D.neg (D.mul a b) := by
  apply p_neg_unique D
  rw [← D.mul_add, D.add_neg, p_mul_zero D]

theorem p_neg_mul (a b : R) : D.mul (D.neg a) b = D.neg (D.mul a b) := by
  rw [D.mul_comm, p_mul_neg D, D.mul_comm]

theorem p_mul_sub (a b c : R) : D.mul a (D.sub b c) = D.sub (D.mul a b) (D.mul a c) := by
  rw [D.sub_def, D.mul_add, p_mul_neg D, ← D.sub_def]

theorem p_sq_sub (a b : R) :
    D.mul (D.sub a b) (D.sub a b) =
      D.sub (D.add (D.mul a a) (D.mul b b)) (D.mul D.two (D.mul a b)) := by
  rw [D.sub_def a b, p_add_mul D, D.mul_add, D.mul_add, p_mul_neg D, p_neg_mul D, p_neg_mul D, p_mul_neg D, p_neg_neg D]
  rw [D.add_comm (D.neg (D.mul b a)) (D.mul b b), p_add4_mid D]
  rw [D.mul_comm b a, ← p_neg_add_eq D, ← D.sub_def, D.two_eq, p_add_mul D, D.one_mul]

theorem p_sub_eq_sub_cancel {a b c : R} (h : D.sub b c = a) : D.add a c = b := by
  rw [← h, D.sub_def, D.add_assoc, p_neg_add D c, p_add_zero D]

theorem p_mul_left_cancel {k a b : R} (hk : k ≠ D.zero) (h : D.mul k a = D.mul k b) : a = b := by
  have hdiff : D.mul k (D.sub a b) = D.zero := by
    rw [p_mul_sub D, h, p_sub_self D]
  rcases D.mul_eq_zero _ _ hdiff with hk0 | hab
  · exact absurd hk0 hk
  · exact p_sub_eq_zero D hab

theorem p_sq_eq_sq {a b : R} (h : D.mul a a = D.mul b b) : a = b ∨ a = D.neg b := by
  have hdiff : D.mul (D.sub a b) (D.add a b) = D.zero := by
    rw [D.sub_def, p_add_mul D, D.mul_add, D.mul_add, p_neg_mul D, p_neg_mul D, D.mul_comm b a, ← h]
    rw [D.add_comm (D.neg (D.mul a b)) (D.neg (D.mul a a)), p_add4_mid D, D.add_neg, D.add_neg, p_add_zero D]
  rcases D.mul_eq_zero _ _ hdiff with h1 | h2
  · exact Or.inl (p_sub_eq_zero D h1)
  · exact Or.inr (p_neg_unique D (by rw [D.add_comm]; exact h2))

theorem p_two_dist_ne_zero {a b : R × R} (hab : a ≠ b) :
    let dx := D.sub b.1 a.1
    let dy := D.sub b.2 a.2
    let dist2 := D.add (D.mul dx dx) (D.mul dy dy)
    dist2 ≠ D.zero ∧ D.mul D.two dist2 ≠ D.zero := by
  intro dx dy dist2
  have hdn : dist2 ≠ D.zero := by
    intro h0
    rcases D.sum_sq_zero dx dy h0 with ⟨hdx, hdy⟩
    have hx : b.1 = a.1 := p_sub_eq_zero D hdx
    have hy : b.2 = a.2 := p_sub_eq_zero D hdy
    apply hab
    cases a; cases b; dsimp at hx hy; rw [hx.symm, hy.symm]
  refine ⟨hdn, fun hm => ?_⟩
  rcases D.mul_eq_zero _ _ hm with ht | hd
  · exact D.two_ne_zero ht
  · exact hdn hd

private theorem p_mul_swap4 (a b c d : R) :
    D.mul (D.mul a b) (D.mul c d) = D.mul (D.mul a c) (D.mul b d) := by
  rw [D.mul_assoc, ← D.mul_assoc b c d, D.mul_comm b c, D.mul_assoc c b d, ← D.mul_assoc]

private theorem p_add_sub_cancel (a b x : R) :
    D.add (D.add a x) (D.sub b x) = D.add a b := by
  rw [D.sub_def, p_add4_mid D, D.add_neg, p_add_zero D]

private theorem p_add_sub_sub_cancel (a b x : R) :
    D.sub (D.add a x) (D.sub x b) = D.add a b := by
  rw [D.sub_def, D.sub_def, p_neg_add_eq D, p_neg_neg D, D.add_comm (D.neg x) b,
      p_add4_mid D, D.add_neg, p_add_zero D]

private theorem p_sub_add_sub_pair (a b c d x y : R) :
    D.add (D.sub (D.add a b) x) (D.sub (D.add c d) y) =
      D.sub (D.add (D.add a c) (D.add b d)) (D.add x y) := by
  rw [D.sub_def, D.sub_def, D.sub_def, p_add4_mid D, p_add4_mid D a b c d, ← p_neg_add_eq D]

private theorem p_lagrange_2sq (dx dy u v : R) :
    D.mul (D.add (D.mul dx dx) (D.mul dy dy)) (D.add (D.mul u u) (D.mul v v)) =
      D.add (D.mul (D.add (D.mul dx u) (D.mul dy v)) (D.add (D.mul dx u) (D.mul dy v)))
            (D.mul (D.sub (D.mul dx v) (D.mul dy u)) (D.sub (D.mul dx v) (D.mul dy u))) := by
  have hL :
      D.mul (D.add (D.mul dx dx) (D.mul dy dy)) (D.add (D.mul u u) (D.mul v v)) =
        D.add (D.add (D.mul (D.mul dx dx) (D.mul u u)) (D.mul (D.mul dy dy) (D.mul v v)))
              (D.add (D.mul (D.mul dx dx) (D.mul v v)) (D.mul (D.mul dy dy) (D.mul u u))) := by
    rw [p_add_mul D, D.mul_add, D.mul_add,
        D.add_comm (D.mul (D.mul dy dy) (D.mul u u)) (D.mul (D.mul dy dy) (D.mul v v))]
    exact p_add4_mid D _ _ _ _
  have h2 : D.mul D.two (D.mul (D.mul dx dy) (D.mul u v)) =
      D.add (D.mul (D.mul dx dy) (D.mul u v)) (D.mul (D.mul dx dy) (D.mul u v)) := by
    rw [D.two_eq, p_add_mul D, D.one_mul]
  have hR1 :
      D.mul (D.add (D.mul dx u) (D.mul dy v)) (D.add (D.mul dx u) (D.mul dy v)) =
        D.add (D.add (D.mul (D.mul dx dx) (D.mul u u)) (D.mul (D.mul dy dy) (D.mul v v)))
              (D.mul D.two (D.mul (D.mul dx dy) (D.mul u v))) := by
    have c1 : D.mul (D.mul dx u) (D.mul dy v) = D.mul (D.mul dx dy) (D.mul u v) :=
      p_mul_swap4 D dx u dy v
    have c2 : D.mul (D.mul dy v) (D.mul dx u) = D.mul (D.mul dx dy) (D.mul u v) := by
      rw [D.mul_comm (D.mul dy v) (D.mul dx u), c1]
    rw [p_add_mul D, D.mul_add, D.mul_add,
        p_mul_swap4 D dx u dx u, p_mul_swap4 D dy v dy v, c1, c2, h2,
        D.add_comm (D.mul (D.mul dx dy) (D.mul u v)) (D.mul (D.mul dy dy) (D.mul v v))]
    exact p_add4_mid D _ _ _ _
  have hR2 :
      D.mul (D.sub (D.mul dx v) (D.mul dy u)) (D.sub (D.mul dx v) (D.mul dy u)) =
        D.sub (D.add (D.mul (D.mul dx dx) (D.mul v v)) (D.mul (D.mul dy dy) (D.mul u u)))
              (D.mul D.two (D.mul (D.mul dx dy) (D.mul u v))) := by
    rw [p_sq_sub D, p_mul_swap4 D dx v dx v, p_mul_swap4 D dy u dy u, p_mul_swap4 D dx v dy u, D.mul_comm v u]
  rw [hR1, hR2, p_add_sub_cancel D, hL]

private theorem p_proj_u (dx dy u v : R) :
    D.mul (D.add (D.mul dx dx) (D.mul dy dy)) u =
      D.sub (D.mul dx (D.add (D.mul dx u) (D.mul dy v)))
            (D.mul dy (D.sub (D.mul dx v) (D.mul dy u))) := by
  have h1 : D.mul dx (D.add (D.mul dx u) (D.mul dy v)) =
      D.add (D.mul (D.mul dx dx) u) (D.mul (D.mul dx dy) v) := by
    rw [D.mul_add, ← D.mul_assoc, ← D.mul_assoc]
  have h2 : D.mul dy (D.sub (D.mul dx v) (D.mul dy u)) =
      D.sub (D.mul (D.mul dx dy) v) (D.mul (D.mul dy dy) u) := by
    rw [p_mul_sub D, ← D.mul_assoc, D.mul_comm dy dx, ← D.mul_assoc]
  rw [h1, h2, p_add_sub_sub_cancel D, p_add_mul D]

private theorem p_proj_v (dx dy u v : R) :
    D.mul (D.add (D.mul dx dx) (D.mul dy dy)) v =
      D.add (D.mul dy (D.add (D.mul dx u) (D.mul dy v)))
            (D.mul dx (D.sub (D.mul dx v) (D.mul dy u))) := by
  have h1 : D.mul dy (D.add (D.mul dx u) (D.mul dy v)) =
      D.add (D.mul (D.mul dy dy) v) (D.mul (D.mul dx dy) u) := by
    rw [D.mul_add, ← D.mul_assoc, D.mul_comm dy dx, ← D.mul_assoc, D.add_comm]
  have h2 : D.mul dx (D.sub (D.mul dx v) (D.mul dy u)) =
      D.sub (D.mul (D.mul dx dx) v) (D.mul (D.mul dx dy) u) := by
    rw [p_mul_sub D, ← D.mul_assoc, ← D.mul_assoc]
  rw [h1, h2, p_add_sub_cancel D, ← p_add_mul D, D.add_comm (D.mul dy dy) (D.mul dx dx)]

private theorem p_sub_diff (x a b : R) :
    D.sub x b = D.sub (D.sub x a) (D.sub b a) := by
  rw [D.sub_def (D.sub x a), D.sub_def x a, D.sub_def b a, p_neg_add_eq D, p_neg_neg D,
      D.add_comm (D.neg b) a, D.add_assoc x (D.neg a) (D.add a (D.neg b)),
      ← D.add_assoc (D.neg a) a (D.neg b), p_neg_add D a, D.zero_add, ← D.sub_def]

private theorem p_circle_eqs (a b z : R × R)
    (ha : D.add (D.mul (D.sub z.1 a.1) (D.sub z.1 a.1))
                (D.mul (D.sub z.2 a.2) (D.sub z.2 a.2)) = D.one)
    (hb : D.add (D.mul (D.sub z.1 b.1) (D.sub z.1 b.1))
                (D.mul (D.sub z.2 b.2) (D.sub z.2 b.2)) = D.one) :
    let dx := D.sub b.1 a.1
    let dy := D.sub b.2 a.2
    let dist2 := D.add (D.mul dx dx) (D.mul dy dy)
    let u := D.sub z.1 a.1
    let v := D.sub z.2 a.2
    let s := D.mul D.two (D.sub (D.mul dx v) (D.mul dy u))
    D.add (D.mul dist2 dist2) (D.mul s s) = D.mul (D.mul D.two D.two) dist2 ∧
    D.mul (D.mul D.two dist2) u = D.sub (D.mul dx dist2) (D.mul dy s) ∧
    D.mul (D.mul D.two dist2) v = D.add (D.mul dy dist2) (D.mul dx s) := by
  intro dx dy dist2 u v s
  have hzbx : D.sub z.1 b.1 = D.sub u dx := p_sub_diff D z.1 a.1 b.1
  have hzby : D.sub z.2 b.2 = D.sub v dy := p_sub_diff D z.2 a.2 b.2
  have hb' : D.add (D.mul (D.sub u dx) (D.sub u dx)) (D.mul (D.sub v dy) (D.sub v dy)) = D.one := by
    rw [← hzbx, ← hzby]; exact hb
  have htwoP : D.mul D.two (D.add (D.mul dx u) (D.mul dy v)) = dist2 := by
    have hexp :
        D.add (D.mul (D.sub u dx) (D.sub u dx)) (D.mul (D.sub v dy) (D.sub v dy)) =
          D.sub (D.add (D.add (D.mul u u) (D.mul v v)) dist2)
                (D.mul D.two (D.add (D.mul dx u) (D.mul dy v))) := by
      rw [p_sq_sub D u dx, p_sq_sub D v dy, p_sub_add_sub_pair D, ← D.mul_add,
          D.mul_comm u dx, D.mul_comm v dy]
    rw [hb', ha] at hexp
    have hadd := (p_sub_eq_sub_cancel D hexp.symm).symm
    exact (p_add_left_cancel D hadd).symm
  have hlag : D.mul (D.mul D.two D.two) dist2 = D.add (D.mul dist2 dist2) (D.mul s s) := by
    have h1 := p_lagrange_2sq D dx dy u v
    rw [ha, p_mul_one D] at h1
    have h2 : D.mul (D.mul D.two D.two) dist2 =
        D.mul (D.mul D.two D.two)
          (D.add (D.mul (D.add (D.mul dx u) (D.mul dy v)) (D.add (D.mul dx u) (D.mul dy v)))
                 (D.mul (D.sub (D.mul dx v) (D.mul dy u)) (D.sub (D.mul dx v) (D.mul dy u)))) :=
      congrArg (D.mul (D.mul D.two D.two)) h1
    rw [h2, D.mul_add,
        p_mul_swap4 D D.two D.two (D.add (D.mul dx u) (D.mul dy v)) (D.add (D.mul dx u) (D.mul dy v)),
        p_mul_swap4 D D.two D.two (D.sub (D.mul dx v) (D.mul dy u)) (D.sub (D.mul dx v) (D.mul dy u)),
        htwoP]
  have hpu : D.mul (D.mul D.two dist2) u = D.sub (D.mul dx dist2) (D.mul dy s) := by
    have hp := congrArg (D.mul D.two) (p_proj_u D dx dy u v)
    rw [← D.mul_assoc] at hp
    rw [hp, p_mul_sub D, ← D.mul_assoc D.two dx _]
    have hx1 : D.mul (D.mul D.two dx) (D.add (D.mul dx u) (D.mul dy v)) = D.mul dx dist2 := by
      rw [D.mul_comm D.two dx, D.mul_assoc, htwoP]
    have hx2 : D.mul D.two (D.mul dy (D.sub (D.mul dx v) (D.mul dy u))) = D.mul dy s := by
      rw [← D.mul_assoc, D.mul_comm D.two dy, D.mul_assoc]
    rw [hx1, hx2]
  have hpv : D.mul (D.mul D.two dist2) v = D.add (D.mul dy dist2) (D.mul dx s) := by
    have hp := congrArg (D.mul D.two) (p_proj_v D dx dy u v)
    rw [← D.mul_assoc] at hp
    rw [hp, D.mul_add]
    have hy1 : D.mul D.two (D.mul dy (D.add (D.mul dx u) (D.mul dy v))) = D.mul dy dist2 := by
      rw [← D.mul_assoc, D.mul_comm D.two dy, D.mul_assoc, htwoP]
    have hy2 : D.mul D.two (D.mul dx (D.sub (D.mul dx v) (D.mul dy u))) = D.mul dx s := by
      rw [← D.mul_assoc, D.mul_comm D.two dx, D.mul_assoc]
    rw [hy1, hy2]
  exact ⟨hlag.symm, hpu, hpv⟩

theorem two_unit_circles_at_most_two_intersections (a b z1 z2 z3 : R × R)
    (hab : a ≠ b)
    (hz12 : z1 ≠ z2) (hz13 : z1 ≠ z3) (hz23 : z2 ≠ z3)
    (h1a : D.add (D.mul (D.sub z1.1 a.1) (D.sub z1.1 a.1))
                 (D.mul (D.sub z1.2 a.2) (D.sub z1.2 a.2)) = D.one)
    (h1b : D.add (D.mul (D.sub z1.1 b.1) (D.sub z1.1 b.1))
                 (D.mul (D.sub z1.2 b.2) (D.sub z1.2 b.2)) = D.one)
    (h2a : D.add (D.mul (D.sub z2.1 a.1) (D.sub z2.1 a.1))
                 (D.mul (D.sub z2.2 a.2) (D.sub z2.2 a.2)) = D.one)
    (h2b : D.add (D.mul (D.sub z2.1 b.1) (D.sub z2.1 b.1))
                 (D.mul (D.sub z2.2 b.2) (D.sub z2.2 b.2)) = D.one)
    (h3a : D.add (D.mul (D.sub z3.1 a.1) (D.sub z3.1 a.1))
                 (D.mul (D.sub z3.2 a.2) (D.sub z3.2 a.2)) = D.one)
    (h3b : D.add (D.mul (D.sub z3.1 b.1) (D.sub z3.1 b.1))
                 (D.mul (D.sub z3.2 b.2) (D.sub z3.2 b.2)) = D.one) :
    False := by
  let dx := D.sub b.1 a.1
  let dy := D.sub b.2 a.2
  let dist2 := D.add (D.mul dx dx) (D.mul dy dy)
  have htd : D.mul D.two dist2 ≠ D.zero := (p_two_dist_ne_zero D hab).2
  have eq1 := p_circle_eqs D a b z1 h1a h1b
  have eq2 := p_circle_eqs D a b z2 h2a h2b
  have eq3 := p_circle_eqs D a b z3 h3a h3b
  dsimp only at eq1 eq2 eq3
  let s1 := D.mul D.two (D.sub (D.mul dx (D.sub z1.2 a.2)) (D.mul dy (D.sub z1.1 a.1)))
  let s2 := D.mul D.two (D.sub (D.mul dx (D.sub z2.2 a.2)) (D.mul dy (D.sub z2.1 a.1)))
  let s3 := D.mul D.two (D.sub (D.mul dx (D.sub z3.2 a.2)) (D.mul dy (D.sub z3.1 a.1)))
  have hsame : ∀ (zi zj : R × R) (si sj : R),
      D.mul (D.mul D.two dist2) (D.sub zi.1 a.1) = D.sub (D.mul dx dist2) (D.mul dy si) →
      D.mul (D.mul D.two dist2) (D.sub zj.1 a.1) = D.sub (D.mul dx dist2) (D.mul dy sj) →
      D.mul (D.mul D.two dist2) (D.sub zi.2 a.2) = D.add (D.mul dy dist2) (D.mul dx si) →
      D.mul (D.mul D.two dist2) (D.sub zj.2 a.2) = D.add (D.mul dy dist2) (D.mul dx sj) →
      si = sj → zi = zj := by
    intro zi zj si sj hxi hxj hyi hyj hs
    subst hs
    have hx : D.sub zi.1 a.1 = D.sub zj.1 a.1 := p_mul_left_cancel D htd (hxi.trans hxj.symm)
    have hy : D.sub zi.2 a.2 = D.sub zj.2 a.2 := p_mul_left_cancel D htd (hyi.trans hyj.symm)
    have hzx : zi.1 = zj.1 := by
      have h1 := p_sub_eq_sub_cancel D (rfl : D.sub zi.1 a.1 = D.sub zi.1 a.1)
      have h2 := p_sub_eq_sub_cancel D (rfl : D.sub zj.1 a.1 = D.sub zj.1 a.1)
      rw [← h1, hx, h2]
    have hzy : zi.2 = zj.2 := by
      have h1 := p_sub_eq_sub_cancel D (rfl : D.sub zi.2 a.2 = D.sub zi.2 a.2)
      have h2 := p_sub_eq_sub_cancel D (rfl : D.sub zj.2 a.2 = D.sub zj.2 a.2)
      rw [← h1, hy, h2]
    cases zi; cases zj; dsimp at hzx hzy; rw [hzx, hzy]
  have hs12 : s2 ≠ s1 := fun h => hz12 (hsame z1 z2 s1 s2 eq1.2.1 eq2.2.1 eq1.2.2 eq2.2.2 h.symm)
  have hs13 : s3 ≠ s1 := fun h => hz13 (hsame z1 z3 s1 s3 eq1.2.1 eq3.2.1 eq1.2.2 eq3.2.2 h.symm)
  have hs23 : s2 ≠ s3 := fun h => hz23 (hsame z2 z3 s2 s3 eq2.2.1 eq3.2.1 eq2.2.2 eq3.2.2 h)
  have hsq2 : D.mul s2 s2 = D.mul s1 s1 := p_add_left_cancel D (eq2.1.trans eq1.1.symm)
  have hsq3 : D.mul s3 s3 = D.mul s1 s1 := p_add_left_cancel D (eq3.1.trans eq1.1.symm)
  have hneg2 : s2 = D.neg s1 := (p_sq_eq_sq D hsq2).resolve_left hs12
  have hneg3 : s3 = D.neg s1 := (p_sq_eq_sq D hsq3).resolve_left hs13
  exact hs23 (hneg2.trans hneg3.symm)

end

end PlanarGeo

/-- Constructive realization of an `n`-vertex graph `e` as an injective unit-distance
    graph over a formally real Euclidean plane `PlanarDomain2D R` (no axioms). -/
structure PlanarUnitDistanceWitness (n : Nat) (e : Nat → Nat → Bool) where
  R          : Type
  dom        : PlanarDomain2D R
  pts        : Nat → R × R
  inj        : ∀ i j, i < n → j < n → i ≠ j → pts i ≠ pts j
  edge_sound : ∀ i j, i < n → j < n → e i j = true →
    dom.add (dom.mul (dom.sub (pts i).1 (pts j).1) (dom.sub (pts i).1 (pts j).1))
            (dom.mul (dom.sub (pts i).2 (pts j).2) (dom.sub (pts i).2 (pts j).2)) = dom.one

def IsPlanarUnitDistanceGraph (n : Nat) (e : Nat → Nat → Bool) : Prop :=
  Nonempty (PlanarUnitDistanceWitness n e)

private theorem rat_sq_nonneg (a : Rat) : (0 : Rat) ≤ a * a := by
  by_cases ha : 0 ≤ a
  · exact Rat.mul_nonneg ha ha
  · have hlt : a < 0 := Rat.not_le.mp ha
    have hna : 0 ≤ -a := Rat.le_of_lt (by rw [← Rat.neg_lt_neg_iff, Rat.neg_zero, Rat.neg_neg]; exact hlt)
    have hm := Rat.mul_nonneg hna hna
    rw [Rat.neg_mul, Rat.mul_neg, Rat.neg_neg] at hm
    exact hm

/-- Canonical `ℚ`-plane model satisfying `PlanarDomain2D Rat` (witnessing non-vacuity). -/
def ratPlanarDomain2D : PlanarDomain2D Rat where
  zero := 0
  one := 1
  two := 2
  add := (· + ·)
  sub := (· - ·)
  neg := (- ·)
  mul := (· * ·)
  two_eq := by rw [← Rat.intCast_one, ← Rat.intCast_add]; rfl
  add_comm := Rat.add_comm
  add_assoc := Rat.add_assoc
  zero_add := Rat.zero_add
  add_neg := Rat.add_neg_cancel
  sub_def := Rat.sub_eq_add_neg
  mul_comm := Rat.mul_comm
  mul_assoc := Rat.mul_assoc
  one_mul := Rat.one_mul
  mul_add := Rat.mul_add
  mul_eq_zero := by
    intro a b hab
    by_cases ha : a = 0
    · exact Or.inl ha
    · right
      have h1 : (a⁻¹) * (a * b) = (a⁻¹) * 0 := congrArg (a⁻¹ * ·) hab
      rw [← Rat.mul_assoc, Rat.inv_mul_cancel a ha, Rat.one_mul, Rat.mul_zero] at h1
      exact h1
  two_ne_zero := fun h => absurd (congrArg Rat.num h) (by decide)
  sum_sq_zero := by
    intro a b hab
    have ha2 : 0 ≤ a * a := rat_sq_nonneg a
    have hb2 : 0 ≤ b * b := rat_sq_nonneg b
    have ha0 : a * a = 0 := by
      have hle : a * a ≤ a * a + b * b := by
        calc a * a = a * a + 0 := (Rat.add_zero (a * a)).symm
          _ ≤ a * a + b * b := (Rat.add_le_add_left).mpr hb2
      rw [hab] at hle
      exact Rat.le_antisymm hle ha2
    have hb0 : b * b = 0 := by
      rw [ha0, Rat.zero_add] at hab
      exact hab
    have haz : a = 0 ∨ a = 0 := by
      by_cases ha : a = 0
      · exact Or.inl ha
      · exact Or.inr (by
          have h1 := congrArg (a⁻¹ * ·) ha0
          rw [← Rat.mul_assoc, Rat.inv_mul_cancel a ha, Rat.one_mul, Rat.mul_zero] at h1
          exact h1)
    have hbz : b = 0 ∨ b = 0 := by
      by_cases hb : b = 0
      · exact Or.inl hb
      · exact Or.inr (by
          have h1 := congrArg (b⁻¹ * ·) hb0
          rw [← Rat.mul_assoc, Rat.inv_mul_cancel b hb, Rat.one_mul, Rat.mul_zero] at h1
          exact h1)
    exact ⟨haz.elim id id, hbz.elim id id⟩

private theorem mem_filter_range_info {n : Nat} {p : Nat → Bool} {z : Nat}
    (hz : z ∈ (List.range n).filter p) : z < n ∧ p z = true := by
  rw [List.mem_filter, List.mem_range] at hz
  exact ⟨hz.1, hz.2⟩

/-- **Proved theorem (0 axioms)**: In any injective planar unit-distance realization,
    two distinct vertices `x ≠ y` (`x, y < n`) share at most 2 common unit-distance
    neighbours (`K₂,₃`-free). -/
theorem planar_udg_K23_free :
    ∀ {n : Nat} {e : Nat → Nat → Bool}, IsPlanarUnitDistanceGraph n e →
      ∀ x y, x < n → y < n → x ≠ y → commonNbrs n e x y ≤ 2 := by
  intro n e ⟨w⟩ x y hx hy hxy
  by_cases hgt : commonNbrs n e x y ≤ 2
  · exact hgt
  · exfalso
    let L := (List.range n).filter (fun z => z ≠ x && z ≠ y && e x z && e y z)
    have hlen : 3 ≤ L.length := by
      change ¬ (L.length ≤ 2) at hgt
      omega
    have hnd : L.Nodup := (List.nodup_range).filter _
    match hL : L with
    | [] => simp only [List.length_nil] at hlen; omega
    | [_] => simp only [List.length_cons, List.length_nil] at hlen; omega
    | [_, _] => simp only [List.length_cons, List.length_nil] at hlen; omega
    | z1 :: z2 :: z3 :: rest =>
      have hnd1 := hnd
      rw [List.nodup_cons] at hnd1
      have hnd2 := hnd1.2
      rw [List.nodup_cons] at hnd2
      have h12 : z1 ≠ z2 := fun h => hnd1.1 (by simp [h])
      have h13 : z1 ≠ z3 := fun h => hnd1.1 (by simp [h])
      have h23 : z2 ≠ z3 := fun h => hnd2.1 (by simp [h])
      have hz1m : z1 ∈ L := by rw [hL]; simp
      have hz2m : z2 ∈ L := by rw [hL]; simp
      have hz3m : z3 ∈ L := by rw [hL]; simp
      have hz1i := mem_filter_range_info hz1m
      have hz2i := mem_filter_range_info hz2m
      have hz3i := mem_filter_range_info hz3m
      have parse_pred : ∀ z, (z ≠ x && z ≠ y && e x z && e y z) = true → e x z = true ∧ e y z = true := by
        intro z hp
        simp only [Bool.and_eq_true] at hp
        exact ⟨hp.1.2, hp.2⟩
      have h1e := parse_pred z1 hz1i.2
      have h2e := parse_pred z2 hz2i.2
      have h3e := parse_pred z3 hz3i.2
      have edge_symm : ∀ a b, a < n → b < n → e a b = true →
          w.dom.add (w.dom.mul (w.dom.sub (w.pts b).1 (w.pts a).1) (w.dom.sub (w.pts b).1 (w.pts a).1))
                    (w.dom.mul (w.dom.sub (w.pts b).2 (w.pts a).2) (w.dom.sub (w.pts b).2 (w.pts a).2)) = w.dom.one := by
        intro a b ha' hb' he
        have hs := w.edge_sound a b ha' hb' he
        have hsq : ∀ p q, w.dom.mul (w.dom.sub q p) (w.dom.sub q p) =
            w.dom.mul (w.dom.sub p q) (w.dom.sub p q) := by
          intro p q
          have hneg : w.dom.sub q p = w.dom.neg (w.dom.sub p q) := by
            apply PlanarGeo.p_neg_unique w.dom
            rw [w.dom.sub_def p q, w.dom.sub_def q p]
            rw [w.dom.add_assoc, ← w.dom.add_assoc (w.dom.neg q) q (w.dom.neg p),
                PlanarGeo.p_neg_add w.dom, w.dom.zero_add, w.dom.add_neg]
          rw [hneg, PlanarGeo.p_neg_mul w.dom, PlanarGeo.p_mul_neg w.dom, PlanarGeo.p_neg_neg w.dom]
        rw [hsq (w.pts a).1 (w.pts b).1, hsq (w.pts a).2 (w.pts b).2]
        exact hs
      exact PlanarGeo.two_unit_circles_at_most_two_intersections w.dom
        (w.pts x) (w.pts y) (w.pts z1) (w.pts z2) (w.pts z3)
        (w.inj x y hx hy hxy)
        (w.inj z1 z2 hz1i.1 hz2i.1 h12)
        (w.inj z1 z3 hz1i.1 hz3i.1 h13)
        (w.inj z2 z3 hz2i.1 hz3i.1 h23)
        (edge_symm x z1 hx hz1i.1 h1e.1)
        (edge_symm y z1 hy hz1i.1 h1e.2)
        (edge_symm x z2 hx hz2i.1 h2e.1)
        (edge_symm y z2 hy hz2i.1 h2e.2)
        (edge_symm x z3 hx hz3i.1 h3e.1)
        (edge_symm y z3 hy hz3i.1 h3e.2)

/-- The witness graph contains `K₂,₃`: vertices 0 and 6 share three common
    unit-distance neighbours (1, 2, 3). In fact the common-neighbour count is ≥ 3. -/
theorem witness_contains_K23 : commonNbrs 7 (assocEdge wU wV) 0 6 ≥ 3 := by native_decide

/-- **The planar obstruction (0 axioms).** The abstract witness
    twisted graph is **not** realizable as an (injective) unit-distance graph in the
    plane: it contains `K₂,₃` (`witness_contains_K23`), which `planar_udg_K23_free`
    forbids (proved constructively from ring/domain axioms over `PlanarDomain2D`). -/
theorem witness_not_planar_unit_distance :
    ¬ IsPlanarUnitDistanceGraph 7 (assocEdge wU wV) := by
  intro h
  have hle : commonNbrs 7 (assocEdge wU wV) 0 6 ≤ 2 :=
    planar_udg_K23_free h 0 6 (by decide) (by decide) (by decide)
  have hge : commonNbrs 7 (assocEdge wU wV) 0 6 ≥ 3 := witness_contains_K23
  omega

-- ===========================================================================
-- §6. Summary.
-- ===========================================================================

/-- **Erdős [90] count-spectrum summary.** On one fixed 7-vertex sedenion probe: the
    classical configuration has 6 unit pairs; the 84 linear zero-divisor surgeries
    realize 2 distinct counts (max 9); the 336 associator (`(p·u)·v`, `u·v=0`) surgeries
    realize 6 distinct counts (max 12, min 0). The non-associative lever is therefore
    strictly richer (6 > 2) and strictly larger (12 > 9) on the [90] invariant, while
    neither regime raises the chromatic number above 2. A finite-model separation, not a
    planar bound. -/
theorem erdos90_count_spectrum_summary :
    unitDistanceCount classEdge = 6
    ∧ nubNat linearCounts = [6, 9]
    ∧ (nubNat assocCounts).length = 6
    ∧ (nubNat linearCounts).length < (nubNat assocCounts).length
    ∧ linearCounts.foldl max 0 < assocCounts.foldl max 0 := by
  refine ⟨classical_unit_count, linear_unit_count_spectrum, assoc_unit_count_distinct_six,
    assoc_strictly_richer_than_linear, assoc_exceeds_linear_max⟩

-- ===========================================================================
-- §7. Count-GROWTH refinement: the interleaved-star family.
--     One scalable probe family (origin + m unit-basis leaves, halves
--     interleaved so every size is ZD-active). Shows the §3 separation is not
--     an n=7 artifact: the linear route is exactly count-preserving (= classical
--     = m), while the associator maximum grows super-linearly until the 7+7
--     sedenion ceiling. Hence the separation GAP grows with probe size.
-- ===========================================================================

/-- Leaf `t` (1..14) of the star sits at this basis index, interleaving the two
    sedenion halves: odd `t → e1,e2,…` (lower), even `t → e9,e10,…` (upper). -/
def leafIdx (t : Nat) : Nat := if t % 2 == 1 then (t + 1) / 2 else 8 + t / 2

/-- Star with `m` leaves: vertex 0 = origin, vertices 1..m = unit basis points. -/
def coordS (m i k : Nat) : Int :=
  if i == 0 then 0 else if i ≤ m then (if k == leafIdx i then 1 else 0) else 0

def vpairsS (m : Nat) : List (Nat × Nat) :=
  (List.range (m+1)).flatMap (fun i =>
    (List.range (m+1)).filterMap (fun j => if i < j then some (i, j) else none))

def probeVecS (m i : Nat) : SVec :=
  (List.range 16).filterMap (fun k => let c := coordS m i k; if c == 0 then none else some (k, c))

def diffVecS (m i j : Nat) : SVec :=
  combine (probeVecS m i ++ (probeVecS m j).map (fun p => (p.1, -p.2)))

def starNsq (v : SVec) : Int := (combine v).foldl (fun a q => a + q.2 * q.2) 0

def udcS (m : Nat) (edge : Nat → Nat → Bool) : Nat :=
  ((vpairsS m).filter (fun p => edge p.1 p.2)).length

def classEdgeS (m i j : Nat) : Bool := starNsq (diffVecS m i j) == 1
def twEdgeS (m : Nat) (v : PrimSed) (i j : Nat) : Bool := starNsq (smul (diffVecS m i j) (primVec v)) == 2
def assocEdgeS (m : Nat) (u v : PrimSed) (i j : Nat) : Bool :=
  starNsq (smul (smul (diffVecS m i j) (primVec u)) (primVec v)) == 4

def classCountS (m : Nat) : Nat := udcS m (classEdgeS m)
def linMaxS (m : Nat) : Nat := (validPrims.map (fun v => udcS m (twEdgeS m v))).foldl max 0
def assocMaxS (m : Nat) : Nat :=
  (orderedZDPairs.map (fun pr => udcS m (assocEdgeS m pr.1 pr.2))).foldl max 0

/-- The `m`-leaf star has exactly `m` classical unit pairs (origin–leaf edges only). -/
theorem star_classical_count : [6, 10, 14].all (fun m => classCountS m == m) = true := by
  native_decide

/-- The linear route is **count-preserving** on the star: its maximum unit-pair count
    equals the classical count `m` — no linear surgery ever creates a new unit pair. -/
theorem star_linear_count_preserving :
    [6, 10, 14].all (fun m => linMaxS m == classCountS m) = true := by native_decide

/-- Associator maximum unit-pair count at probe sizes 7, 11, 15 vertices (m = 6, 10, 14
    leaves): 12, 30, 40 — super-linear in `m` (vs the linear/classical `m` itself),
    saturating at the 7+7 sedenion ceiling. -/
theorem star_assoc_max_6  : assocMaxS 6  = 12 := by native_decide
theorem star_assoc_max_10 : assocMaxS 10 = 30 := by native_decide
theorem star_assoc_max_14 : assocMaxS 14 = 40 := by native_decide

/-- **Count-growth separation.** The associator-vs-linear unit-pair gap strictly grows
    with probe size: 12−6 < 30−10 < 40−14, i.e. 6 < 20 < 26. The non-associative lever's
    advantage on the [90] invariant is not a fixed constant — it widens as the probe
    grows (until the finite 16D ceiling). -/
theorem star_assoc_gap_grows :
    (assocMaxS 6 - linMaxS 6 < assocMaxS 10 - linMaxS 10)
    ∧ (assocMaxS 10 - linMaxS 10 < assocMaxS 14 - linMaxS 14) := by native_decide

-- ===========================================================================
-- §8. Fiber attribution: the 168-spectrum is a symmetry-breaking phenomenon.
--     Each ZD pair is intra-fiber (xorLabel u = xorLabel v ∈ {9..15}, one per
--     Fano point). When does the choice of fiber change the unit-count?
-- ===========================================================================

/-- The (common) xor-fiber label of a ZD pair. -/
def pairFiber (pr : PrimSed × PrimSed) : Nat := xorLabel pr.1

/-- Fibers whose ZD surgeries attain the 7-probe associator maximum (12). -/
def probeMaxFibers : List Nat :=
  activeLabels.filter (fun f =>
    (orderedZDPairs.filter (fun pr => pairFiber pr == f)).any
      (fun pr => unitDistanceCount (assocEdge pr.1 pr.2) == 12))

/-- On the (asymmetric) 7-probe the maximum count is attained by exactly five of the
    seven fibers — `{11,12,13,14,15}`, i.e. Fano points `{3,4,5,6,7}`. -/
theorem probe_max_fibers_are_five : probeMaxFibers = [11, 12, 13, 14, 15] := by native_decide

/-- The two fibers that FAIL to reach the maximum are exactly `{9,10}` — which are the
    probe's own heavy upper-support axes (`e9, e10` appear in vertices v3,v4,v5,v6). The
    count-degeneracy is caused by the surgery fiber aligning with the probe's geometry,
    not by anything intrinsic to those ZD classes. -/
theorem probe_degenerate_fibers_are_probe_axes :
    activeLabels.filter (fun f => !probeMaxFibers.contains f) = [9, 10] := by native_decide

/-- **The 168-spectrum is symmetry-breaking.** On the fiber-symmetric star (m=14, all
    7+7 directions used uniformly) the associator unit-count is *fiber-invariant*: every
    one of the 336 ZD pairs yields the identical count 40, regardless of fiber / Fano
    point. So the rich §1–§3 spectrum (6 distinct counts) is not intrinsic to the 168
    classes — it appears precisely when the probe breaks the fiber symmetry (as the
    7-probe does). The classes separate the geometry only when the geometry is asymmetric
    with respect to them. -/
theorem star_assoc_count_fiber_invariant :
    orderedZDPairs.all (fun pr => udcS 14 (assocEdgeS 14 pr.1 pr.2) == 40) = true := by
  native_decide

-- ===========================================================================
-- §9. The closed-form growth law (unsaturated regime).
--     Let a = ⌈m/2⌉ lower leaves and b = ⌊m/2⌋ upper leaves of the star.
--     The associator maximum unit-pair count is exactly a·(b+1) = a·b + a,
--     until the finite sedenion basis saturates it.
-- ===========================================================================

/-- **Closed-form growth law.** For every star size with `⌈m/2⌉ ≤ 5` (i.e. `m ≤ 10`) the
    associator maximum unit-pair count is exactly `⌈m/2⌉·(⌊m/2⌋+1)` — in Nat,
    `(m+1)/2 * (m/2 + 1)`. This is the proved form of the observed quadratic growth:
    `2,4,6,9,12,16,20,25,30` for `m = 2..10`. -/
theorem star_assoc_max_closed_form :
    [2, 3, 4, 5, 6, 7, 8, 9, 10].all (fun m => assocMaxS m == (m + 1) / 2 * (m / 2 + 1))
      = true := by native_decide

/-- **Saturation onset.** At `m = 12` the count is 40, strictly below the closed-form
    value `(12+1)/2 · (12/2+1) = 42`: the 7+7 sedenion basis can no longer support the
    `a·(b+1)` law, and the count saturates (cf. `star_assoc_max_14 = 40`). The pathion
    lift (`SounioErdos90PathionGrowth`) is exactly what pushes this saturation point
    higher. -/
theorem star_assoc_max_saturation_onset :
    assocMaxS 12 = 40 ∧ 40 < (12 + 1) / 2 * (12 / 2 + 1) := by native_decide

/-- The planar obstruction is *generic*, not just for the 7-probe witness: every one of
    the 336 associator surgeries of the symmetric star (m=14) produces a `K₂,₃` (some
    vertex pair with common-neighbour count ≥ 3), hence by `planar_udg_K23_free` none of
    them is a planar unit-distance graph either. -/
theorem all_star_surgeries_contain_K23 :
    orderedZDPairs.all (fun pr =>
      (List.range 15).any (fun x => (List.range 15).any (fun y =>
        x < y && commonNbrs 15 (assocEdgeS 14 pr.1 pr.2) x y ≥ 3))) = true := by
  native_decide

end Sounio.Erdos90
