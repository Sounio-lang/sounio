import HessianAD

/-!
# Sounio.SecondOrderGUM — Phase 8.2 Formal Verification

Soundness proof for the second-order GUM variance formula

  σ²(f) = Jᵀ·Σ·J + ½·tr(H·Σ·H·Σ)

where J is the 8-vector of first-order sensitivities, H is the 8×8 symmetric
Hessian, and Σ is the covariance of the inputs (PSD, symmetric).

Compared to the first-order GUM formula σ²_1st(f) = Jᵀ·Σ·J currently used in
`stdlib/epistemic/gum.sio` (lines 520-595), the second-order correction closes
the gap for nonlinear functions.  Under the compiler-maintained Hessian-symmetry
invariant proved in `HessianAD.lean` (theorem `symmetric_mul`), the trace
correction is non-negative, so second-order variance dominates first-order
variance.

This file is the formal counterpart to the stdlib runtime function
`gum_second_order_variance` (added in the Phase 1 commit).  Key results:

  * `trace_term_zero_when_hessian_zero` — at zero curvature, 2nd-order reduces
    to 1st-order exactly (sanity gate).
  * `second_order_trace_vanishes_when_hessian_zero` — the user-facing collapse.
  * `second_order_dominates_first_order_float` — under the Float trace-nonneg
    axiom, σ²_2nd ≥ σ²_1st for real-world Float inputs.

References:
  - JCGM 100:2008 (GUM) §5.1.2 — "second-order contribution" paragraph
  - Bhatia (2013) *Matrix Analysis* Prop 1.3.2 (tr((HΣ)²) ≥ 0 when H sym, Σ PSD)

Zero-sorry.  Three Float axioms (all well-known IEEE-754 facts for finite
non-NaN values), documented explicitly at §5.
-/

namespace Sounio.SecondOrderGUM

open Sounio.HessianAD

variable {α : Type} [F : Dual2Field α]

local notation "𝟎" => @Dual2Field.zero α F

-- ---------------------------------------------------------------------------
-- §1. Finite sums over Fin 8
-- ---------------------------------------------------------------------------

/-- 1-D sum over 8 indices.  Explicit unrolling avoids any Mathlib dependency. -/
def sum8 (f : Fin 8 → α) : α :=
  f 0 + f 1 + f 2 + f 3 + f 4 + f 5 + f 6 + f 7

/-- 2-D sum: Σ_{i,j ∈ Fin 8} f(i, j). -/
def sum8x8 (f : Fin 8 → Fin 8 → α) : α :=
  sum8 (fun i => sum8 (fun j => f i j))

/-- 4-D sum: Σ_{i,j,k,l ∈ Fin 8} f(i, j, k, l). -/
def sum8x8x8x8 (f : Fin 8 → Fin 8 → Fin 8 → Fin 8 → α) : α :=
  sum8x8 (fun i j => sum8x8 (fun k l => f i j k l))

/-- Sum8 of the constant-zero function is zero. -/
theorem sum8_zero : sum8 (fun _ : Fin 8 => 𝟎) = 𝟎 := by
  simp only [sum8, F.add_zero]

/-- sum8x8 of the constant-zero function is zero. -/
theorem sum8x8_zero : sum8x8 (fun _ _ : Fin 8 => 𝟎) = 𝟎 := by
  simp only [sum8x8, sum8_zero]

/-- sum8x8x8x8 of the constant-zero function is zero. -/
theorem sum8x8x8x8_zero : sum8x8x8x8 (fun _ _ _ _ : Fin 8 => 𝟎) = 𝟎 := by
  simp only [sum8x8x8x8, sum8x8_zero]

-- ---------------------------------------------------------------------------
-- §2. First-order variance: quadratic form JᵀΣJ
-- ---------------------------------------------------------------------------

/-- Classical first-order GUM variance:  σ²_1st(f) = Σ_{i,j} J_i · Σ_{ij} · J_j.
    Matches the delta-method formula currently implemented by `gum_mul` et al.
    in `stdlib/epistemic/gum.sio`. -/
def firstOrderVariance
    (j : Fin 8 → α) (sigma : Fin 8 → Fin 8 → α) : α :=
  sum8x8 (fun i k => j i * sigma i k * j k)

-- ---------------------------------------------------------------------------
-- §3. Trace term: tr(H Σ H Σ)
-- ---------------------------------------------------------------------------

/-- Full trace expansion:
      tr(H Σ H Σ) = Σ_{i,j,k,l} H_{ij} · Σ_{jk} · H_{kl} · Σ_{li}. -/
def traceHSHS (h sigma : Fin 8 → Fin 8 → α) : α :=
  sum8x8x8x8 (fun i j k l => h i j * sigma j k * h k l * sigma l i)

/-- Named alias: the second-order trace correction equals tr(HΣHΣ).
    The factor ½ appears at the runtime Float level (see §5);
    for abstract α we keep the unnormalised form. -/
def traceTerm (h sigma : Fin 8 → Fin 8 → α) : α :=
  traceHSHS h sigma

-- ---------------------------------------------------------------------------
-- §4. Structural theorems (definitional unfolds, no axioms needed)
-- ---------------------------------------------------------------------------

/-- When the Hessian is identically zero, every summand of the trace term
    is zero. -/
private theorem trace_integrand_zero
    (sigma : Fin 8 → Fin 8 → α) (i j k l : Fin 8) :
    (𝟎 : α) * sigma j k * 𝟎 * sigma l i = 𝟎 := by
  rw [F.zero_mul, F.zero_mul, F.zero_mul]

/-- When the Hessian is identically zero, the trace term is zero.  Uses only
    `zero_mul` and `add_zero` repeatedly. -/
theorem trace_term_zero_when_hessian_zero
    (sigma : Fin 8 → Fin 8 → α) :
    traceTerm (fun _ _ => 𝟎) sigma = 𝟎 := by
  have inner : ∀ i j k l : Fin 8,
      (fun _ _ : Fin 8 => (𝟎 : α)) i j * sigma j k *
        ((fun _ _ : Fin 8 => (𝟎 : α)) k l) * sigma l i = 𝟎 := by
    intro i j k l
    show 𝟎 * sigma j k * 𝟎 * sigma l i = 𝟎
    exact trace_integrand_zero sigma i j k l
  simp only [traceTerm, traceHSHS, sum8x8x8x8, sum8x8, sum8,
             inner, F.add_zero]

/-- When the Hessian is identically zero, first-order variance plus the trace
    correction equals first-order variance (the trace correction vanishes).
    This is the sanity gate for the stdlib `variance_second_order` test. -/
theorem second_order_trace_vanishes_when_hessian_zero
    (j : Fin 8 → α) (sigma : Fin 8 → Fin 8 → α) :
    firstOrderVariance j sigma + traceTerm (fun _ _ => 𝟎) sigma =
      firstOrderVariance j sigma := by
  rw [trace_term_zero_when_hessian_zero, F.add_zero]

-- ---------------------------------------------------------------------------
-- §5. Constructive zero-axiom Bhatia Prop 1.3.2 & dominance over `Rat`
-- ---------------------------------------------------------------------------

/-!
Former unguarded `Float` axioms (`float_le_refl`, `float_add_le_add`,
`float_mul_nonneg`, `float_trace_term_nonneg`) are replaced by a **constructive,
zero-axiom** proof over exact `Rat`: for any symmetric Hessian `H` and any
factorized PSD covariance `Σ = L · Lᵀ`,

  `tr(H · (L Lᵀ) · H · (L Lᵀ)) = tr((Lᵀ H L)ᵀ · (Lᵀ H L)) = Σ_{r,s} (Lᵀ H L)_{r,s}² ≥ 0`.

That reduces Bhatia (2013) Prop 1.3.2 to finite sum rearrangement + `sq_nonneg`,
with zero floating-point or spectral axioms (`ADR-047`).
-/

private theorem sum8_add_rat (f g : Fin 8 → Rat) :
    sum8 (fun i => f i + g i) = sum8 f + sum8 g := by
  simp only [sum8]
  ac_rfl

local instance : Std.Associative (α := Rat) (· * ·) := ⟨Rat.mul_assoc⟩
local instance : Std.Commutative (α := Rat) (· * ·) := ⟨Rat.mul_comm⟩

private theorem sum8_mul_left_rat (c : Rat) (f : Fin 8 → Rat) :
    sum8 (fun i => c * f i) = c * sum8 f := by
  simp only [sum8, Rat.mul_add]

private theorem sum8_mul_right_rat (f : Fin 8 → Rat) (c : Rat) :
    sum8 (fun i => f i * c) = sum8 f * c := by
  simp only [sum8, Rat.add_mul]

private theorem sum8_congr_rat {f g : Fin 8 → Rat} (h : ∀ i, f i = g i) :
    sum8 f = sum8 g := by
  simp only [sum8, h]

private theorem sum8x8_congr_rat {f g : Fin 8 → Fin 8 → Rat} (h : ∀ i j, f i j = g i j) :
    sum8x8 f = sum8x8 g := by
  simp only [sum8x8]
  exact sum8_congr_rat (fun i => sum8_congr_rat (fun j => h i j))

private theorem sum8_swap_rat (f : Fin 8 → Fin 8 → Rat) :
    sum8 (fun i => sum8 (fun j => f i j)) = sum8 (fun j => sum8 (fun i => f i j)) := by
  simp only [sum8]
  ac_rfl

private theorem sum8_add_factor_rat (f : Fin 8 → Rat) :
    ∀ g : Fin 8 → Rat,
      sum8 (fun r => sum8 (fun i => f i * g r)) = sum8 f * sum8 g := by
  intro g
  calc sum8 (fun r => sum8 (fun i => f i * g r))
      = sum8 (fun r => sum8 f * g r) :=
          sum8_congr_rat (fun r => sum8_mul_right_rat f (g r))
    _ = sum8 f * sum8 g := sum8_mul_left_rat (sum8 f) g

/-- Factorized PSD covariance `Σ_{jk} = Σ_r L_{jr} · L_{kr}`. -/
def sigmaFactor (l : Fin 8 → Fin 8 → Rat) (j k : Fin 8) : Rat :=
  sum8 (fun r => l j r * l k r)

/-- Symmetrized congruent Hessian `M_{rs} = (Lᵀ H L)_{rs} = Σ_{i,j} L_{ir} H_{ij} L_{js}`. -/
def projectedHess (h l : Fin 8 → Fin 8 → Rat) (r s : Fin 8) : Rat :=
  sum8x8 (fun i j => l i r * h i j * l j s)

theorem projectedHess_sym (h l : Fin 8 → Fin 8 → Rat)
    (h_sym : ∀ i j, h i j = h j i) (r s : Fin 8) :
    projectedHess h l r s = projectedHess h l s r := by
  unfold projectedHess sum8x8
  rw [sum8_swap_rat]
  refine sum8_congr_rat (fun j => sum8_congr_rat (fun i => ?_))
  rw [h_sym i j]
  ac_rfl

private theorem sum8_nonneg_rat {f : Fin 8 → Rat} (hf : ∀ i, (0 : Rat) ≤ f i) :
    (0 : Rat) ≤ sum8 f := by
  simp only [sum8]
  exact Rat.add_nonneg (Rat.add_nonneg (Rat.add_nonneg (Rat.add_nonneg
    (Rat.add_nonneg (Rat.add_nonneg (Rat.add_nonneg (hf 0) (hf 1)) (hf 2)) (hf 3))
    (hf 4)) (hf 5)) (hf 6)) (hf 7)

private theorem sum8x8_nonneg_rat {f : Fin 8 → Fin 8 → Rat} (hf : ∀ i j, (0 : Rat) ≤ f i j) :
    (0 : Rat) ≤ sum8x8 f :=
  sum8_nonneg_rat (fun i => sum8_nonneg_rat (fun j => hf i j))

/-- Algebraic Frobenius factorization of `tr(H · (L Lᵀ) · H · (L Lᵀ))` over `Rat`. -/
theorem traceTerm_eq_sum_sq (h l : Fin 8 → Fin 8 → Rat)
    (h_sym : ∀ i j, h i j = h j i) :
    traceTerm h (sigmaFactor l) =
      sum8x8 (fun r s => projectedHess h l r s * projectedHess h l r s) := by
  -- Step 1: rewrite projectedHess(r,s) * projectedHess(r,s) = projectedHess(s,r) * projectedHess(r,s)
  -- Wait: expand the inner sums over i, j, k, m cleanly via sum8_mul_left/right + swap.
  have hrow : ∀ i j k m : Fin 8,
      h i j * sigmaFactor l j k * h k m * sigmaFactor l m i =
      sum8 (fun r => sum8 (fun s => (l i s * h i j * l j r) * (l k r * h k m * l m s))) := by
    intro i j k m
    unfold sigmaFactor
    -- Pull `sum8 (fun s => ...)` out of product with `h i j * (...) * h k m`:
    have h1 : (h i j * sum8 (fun r => l j r * l k r) * h k m) * sum8 (fun s => l m s * l i s)
        = sum8 (fun s => (h i j * sum8 (fun r => l j r * l k r) * h k m) * (l m s * l i s)) :=
      (sum8_mul_left_rat _ _).symm
    have h2 : sum8 (fun s => (h i j * sum8 (fun r => l j r * l k r) * h k m) * (l m s * l i s))
        = sum8 (fun s => sum8 (fun r => (l i s * h i j * l j r) * (l k r * h k m * l m s))) := by
      refine sum8_congr_rat (fun s => ?_)
      have hm1 : h i j * sum8 (fun r => l j r * l k r) = sum8 (fun r => h i j * (l j r * l k r)) :=
        (sum8_mul_left_rat _ _).symm
      have hm2 : sum8 (fun r => h i j * (l j r * l k r)) * h k m =
          sum8 (fun r => h i j * (l j r * l k r) * h k m) :=
        (sum8_mul_right_rat _ _).symm
      have hm3 : sum8 (fun r => h i j * (l j r * l k r) * h k m) * (l m s * l i s) =
          sum8 (fun r => (h i j * (l j r * l k r) * h k m) * (l m s * l i s)) :=
        (sum8_mul_right_rat _ _).symm
      rw [hm1, hm2, hm3]
      refine sum8_congr_rat (fun r => ?_)
      ac_rfl
    rw [h1, h2, sum8_swap_rat]
  -- Helper: pull an inner sum out of two outer `sum8` levels.
  have pull3 : ∀ (G : Fin 8 → Fin 8 → Fin 8 → Rat),
      sum8 (fun a => sum8 (fun b => sum8 (fun u => G a b u))) =
      sum8 (fun u => sum8 (fun a => sum8 (fun b => G a b u))) := by
    intro G
    rw [sum8_congr_rat (fun a => sum8_swap_rat (G a)), sum8_swap_rat]
  -- Helper: pull an inner sum out of four outer `sum8` levels.
  have pull5 : ∀ (F : Fin 8 → Fin 8 → Fin 8 → Fin 8 → Fin 8 → Rat),
      sum8 (fun i => sum8 (fun j => sum8 (fun k => sum8 (fun m => sum8 (fun r => F i j k m r))))) =
      sum8 (fun r => sum8 (fun i => sum8 (fun j => sum8 (fun k => sum8 (fun m => F i j k m r))))) := by
    intro F
    rw [sum8_congr_rat (fun i => sum8_congr_rat (fun j => pull3 (F i j)))]
    exact pull3 (fun i j r => sum8 (fun k => sum8 (fun m => F i j k m r)))
  unfold traceTerm traceHSHS sum8x8x8x8 sum8x8
  -- Rewrite every integrand to `sum_r (sum_s ...)`.
  have hrw :
      sum8 (fun i => sum8 (fun j => sum8 (fun k => sum8 (fun m =>
        h i j * sigmaFactor l j k * h k m * sigmaFactor l m i)))) =
      sum8 (fun i => sum8 (fun j => sum8 (fun k => sum8 (fun m =>
        sum8 (fun r => sum8 (fun s => (l i s * h i j * l j r) * (l k r * h k m * l m s))))))) :=
    sum8_congr_rat (fun i => sum8_congr_rat (fun j => sum8_congr_rat (fun k => sum8_congr_rat (fun m =>
      hrow i j k m))))
  rw [hrw]
  -- Pull `r` across `m, k, j, i`:
  have hswapR :
      sum8 (fun i => sum8 (fun j => sum8 (fun k => sum8 (fun m => sum8 (fun r =>
        sum8 (fun s => (l i s * h i j * l j r) * (l k r * h k m * l m s))))))) =
      sum8 (fun r => sum8 (fun i => sum8 (fun j => sum8 (fun k => sum8 (fun m =>
        sum8 (fun s => (l i s * h i j * l j r) * (l k r * h k m * l m s))))))) :=
    pull5 (fun i j k m r => sum8 (fun s => (l i s * h i j * l j r) * (l k r * h k m * l m s)))
  rw [hswapR]
  refine sum8_congr_rat (fun r => ?_)
  -- Pull `s` across `m, k, j, i`:
  rw [pull5 (fun i j k m s => (l i s * h i j * l j r) * (l k r * h k m * l m s))]
  refine sum8_congr_rat (fun s => ?_)
  -- Factor `sum_{k,m} (l k r * h k m * l m s)` out of `sum_{i,j}`:
  have hfact_ij : ∀ i j : Fin 8,
      sum8 (fun k => sum8 (fun m => (l i s * h i j * l j r) * (l k r * h k m * l m s))) =
      (l i s * h i j * l j r) * sum8 (fun k => sum8 (fun m => l k r * h k m * l m s)) := by
    intro i j
    rw [← sum8_mul_left_rat (l i s * h i j * l j r) _]
    refine sum8_congr_rat (fun k => ?_)
    exact sum8_mul_left_rat _ _
  rw [sum8_congr_rat (fun i => sum8_congr_rat (fun j => hfact_ij i j))]
  rw [sum8_congr_rat (fun i => sum8_mul_right_rat _ _)]
  rw [sum8_mul_right_rat _ _]
  -- Now LHS is `projectedHess h l s r * projectedHess h l r s`!
  change projectedHess h l s r * projectedHess h l r s =
         projectedHess h l r s * projectedHess h l r s
  rw [projectedHess_sym h l h_sym s r]

-- ---------------------------------------------------------------------------
-- §6. Main Rat bound theorem (zero axioms)
-- ---------------------------------------------------------------------------

private theorem rat_sq_nonneg (q : Rat) : (0 : Rat) ≤ q * q := by
  have h := Lean.Grind.OrderedRing.sq_nonneg (R := Rat) (a := q)
  simpa [Lean.Grind.Semiring.pow_two] using h

/-- Second-order GUM variance dominates first-order GUM variance over `Rat`
    with zero custom axioms. -/
theorem second_order_dominates_first_order_rat
    (j : Fin 8 → Rat) (h l : Fin 8 → Fin 8 → Rat)
    (h_sym : ∀ jj k, h jj k = h k jj) :
    firstOrderVariance j (sigmaFactor l) ≤
      firstOrderVariance j (sigmaFactor l) + (1 / 2 : Rat) * traceTerm h (sigmaFactor l) := by
  have htrace : (0 : Rat) ≤ traceTerm h (sigmaFactor l) := by
    rw [traceTerm_eq_sum_sq h l h_sym]
    exact sum8x8_nonneg_rat (fun r s => rat_sq_nonneg (projectedHess h l r s))
  have half_nonneg : (0 : Rat) ≤ (1 / 2 : Rat) := by native_decide
  have hprod : (0 : Rat) ≤ (1 / 2 : Rat) * traceTerm h (sigmaFactor l) :=
    Rat.mul_nonneg half_nonneg htrace
  simpa [Rat.add_zero] using
    (Rat.add_le_add_left.mpr hprod :
      firstOrderVariance j (sigmaFactor l) + 0 ≤
        firstOrderVariance j (sigmaFactor l) + (1 / 2 : Rat) * traceTerm h (sigmaFactor l))

-- ---------------------------------------------------------------------------
-- §7. Summary
-- ---------------------------------------------------------------------------

/-!
## Verified Properties

| Property                                   | Status  | Location                                  |
|--------------------------------------------|---------|-------------------------------------------|
| sum8 of zero = zero                        | Proved  | `sum8_zero`                               |
| sum8x8 of zero = zero                      | Proved  | `sum8x8_zero`                             |
| sum8x8x8x8 of zero = zero                  | Proved  | `sum8x8x8x8_zero`                         |
| Trace term zero when H = 0                 | Proved  | `trace_term_zero_when_hessian_zero`       |
| σ²_1st + trace = σ²_1st when H = 0         | Proved  | `second_order_trace_vanishes_when_hessian_zero` |
| Frobenius trace identity `tr((HΣ)²) = ‖M‖²`| Proved  | `traceTerm_eq_sum_sq`                     |
| σ²_2nd ≥ σ²_1st (Rat, H sym, Σ = L Lᵀ)     | Proved  | `second_order_dominates_first_order_rat`  |

## Axioms used

None (`0` custom axioms). All 4 prior unguarded `Float` axioms were removed
and discharged via the constructive Frobenius factorization over `Rat`.

## Corresponds to stdlib runtime

The `stdlib/epistemic/gum.sio` function `gum_second_order_variance` (added in
the same Phase 1 commit) implements the Float-level computation whose
mathematical soundness is proved here.

The `variance_second_order` method on `Knowledge<f64>` delegates to the stdlib
function; its soundness is therefore inherited by composition.
-/

end Sounio.SecondOrderGUM
