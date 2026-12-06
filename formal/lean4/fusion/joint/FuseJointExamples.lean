import FuseJointTree

/-! Counterexamples over ℝ, using the same matrix, weights and tree operator
as the general theorems. The rational companion checks source sensitivities
and both parenthesizations independently by kernel reduction. -/
namespace Fusion.Joint
open Matrix
open scoped Matrix

private theorem third {T : Type*} (a : T) (f : Fin 2 → T) :
    vecCons a f (2 : Fin 3) = f 1 := rfl

def adrCov : Matrix (Fin 3) (Fin 3) ℝ :=
  fun i => ![![1,1,0], ![1,3,1], ![0,1,1]] i

theorem adr_spd : adrCov.PosDef := by
  apply PosDef.of_dotProduct_mulVec_pos
  · ext i j; fin_cases i <;> fin_cases j <;> rfl
  · intro x hx
    have form : x ⬝ᵥ (adrCov *ᵥ x) =
        (x 0+x 1)^2 + (x 1+x 2)^2 + (x 1)^2 := by
      simp [adrCov, mulVec, dotProduct, Fin.sum_univ_three]; ring
    rw [star_trivial, form]
    by_contra! hn
    have hb : x 1 = 0 := by nlinarith [sq_nonneg (x 0+x 1), sq_nonneg (x 1+x 2), sq_nonneg (x 1)]
    rw [hb] at hn
    have ha : x 0 = 0 := by nlinarith [sq_nonneg (x 2)]
    have hc : x 2 = 0 := by nlinarith [sq_nonneg (x 0)]
    apply hx; funext i; fin_cases i <;> assumption

theorem adr_flat_and_scalar :
    let a : Fin 3 → ℝ := ![1,0,0]
    let b : Fin 3 → ℝ := ![0,1,0]
    let c : Fin 3 → ℝ := ![0,0,1]
    let w := weights adrCov
    let l := seq adrCov (seq adrCov a b) c
    let r := seq adrCov a (seq adrCov b c)
    w = ![2/3,-1/3,2/3] ∧ l = ![1/2,0,1/2] ∧ r = l ∧
      variance adrCov w = 1/3 ∧ variance adrCov l = 1/2 := by
  have hw : (![2/3,-1/3,2/3] : Fin 3 → ℝ) = weights adrCov := by
    apply eq_weights_of_normal adr_spd (v := 1/3)
    · norm_num [third, unbiased, dotProduct, Fin.sum_univ_three]
    · funext i; fin_cases i <;> norm_num [third, adrCov, mulVec, dotProduct, Fin.sum_univ_three]
  dsimp only
  rw [← hw]
  have hab : seq adrCov ![1,0,0] ![0,1,0] = ![1,0,0] := by
    funext i; fin_cases i <;> norm_num [third, seq, variance, adrCov, mulVec, dotProduct, Fin.sum_univ_three]
  have hbc : seq adrCov ![0,1,0] ![0,0,1] = ![0,0,1] := by
    funext i; fin_cases i <;> norm_num [third, seq, variance, adrCov, mulVec, dotProduct, Fin.sum_univ_three]
  have hac : seq adrCov ![1,0,0] ![0,0,1] = ![1/2,0,1/2] := by
    funext i; fin_cases i <;> norm_num [third, seq, variance, adrCov, mulVec, dotProduct, Fin.sum_univ_three]
  rw [hab, hbc, hac]
  norm_num [third, variance, adrCov, mulVec, dotProduct, Fin.sum_univ_three]

/-- Unit-variance common error 0 plus a different private error per reading. -/
def sharedSources (i : Fin 3) : Finset (Fin 4) := {0, i.succ}
private def loading (i : Fin 3) (j : Fin 4) : ℝ := if j ∈ sharedSources i then 1 else 0
def sharedCov : Matrix (Fin 3) (Fin 3) ℝ := fun i j => loading i ⬝ᵥ loading j

theorem nonlaminar_exact :
    ¬ Disjoint (sharedSources 0) (sharedSources 1) ∧ ¬ sharedSources 0 ⊆ sharedSources 1 ∧ ¬ sharedSources 1 ⊆ sharedSources 0 ∧
    ∀ x, LaminarTree sharedCov Finset.univ x → x = weights sharedCov := by
  refine ⟨by decide +kernel, by decide +kernel, by decide +kernel, ?_⟩
  have entries (i j : Fin 3) : sharedCov i j = 1 + if i=j then 1 else 0 := by
    fin_cases i <;> fin_cases j <;> simp (config := { decide := true }) [sharedCov, dotProduct, Fin.sum_univ_four, loading, sharedSources]
  have hs : sharedCov.PosDef := by
    apply PosDef.of_dotProduct_mulVec_pos
    · ext i j; simp [conjTranspose_apply, entries, eq_comm]
    · intro x hx
      rw [star_trivial]
      have form : x ⬝ᵥ (sharedCov *ᵥ x) =
          (x 0+x 1+x 2)^2 + (x 0)^2 + (x 1)^2 + (x 2)^2 := by
        simp (config := { decide := true }) [mulVec, dotProduct, Fin.sum_univ_three, entries]; ring
      rw [form]
      by_contra! ht
      have h0 : x 0 ^ 2 ≤ 0 := by linarith [sq_nonneg (x 0+x 1+x 2), sq_nonneg (x 1), sq_nonneg (x 2)]
      have h1 : x 1 ^ 2 ≤ 0 := by linarith [sq_nonneg (x 0+x 1+x 2), sq_nonneg (x 0), sq_nonneg (x 2)]
      have h2 : x 2 ^ 2 ≤ 0 := by linarith [sq_nonneg (x 0+x 1+x 2), sq_nonneg (x 0), sq_nonneg (x 1)]
      apply hx; funext i; fin_cases i
      · exact not_ne_iff.mp (fun h => (sq_pos_of_ne_zero h).not_ge h0)
      · exact not_ne_iff.mp (fun h => (sq_pos_of_ne_zero h).not_ge h1)
      · exact not_ne_iff.mp (fun h => (sq_pos_of_ne_zero h).not_ge h2)
  exact fun _ tree => laminar_joint (d := fun _ => 1) hs (fun _ => one_pos) entries tree

#print axioms adr_spd
#print axioms adr_flat_and_scalar
#print axioms nonlaminar_exact
end Fusion.Joint
