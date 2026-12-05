import FuseJoint

/-! A sufficient covariance model for sequential fusion on laminar observation
subsets: distinct readings share a common covariance k and each has strictly
positive private variance. k = 0 gives the independent-reading case of ADR-034.
Leaves can repeat; a nested child contributes no new information. -/
namespace Fusion.Joint
open Matrix
open scoped Matrix
variable {ι : Type*} [Fintype ι] [DecidableEq ι]
variable {S : Matrix ι ι ℝ} {k : ℝ}

noncomputable def seq (S : Matrix ι ι ℝ) (x y : ι → ℝ) : ι → ℝ :=
  let c := x ⬝ᵥ (S *ᵥ y)
  let D := variance S x + variance S y - 2*c
  let t := (variance S y - c) / D
  if D = 0 then x else t • x + (1-t) • y

/-- Membership tracks observation identity. In the singular binary tie in
this SPD setting both children have identical observation weights. -/
inductive LaminarTree (S : Matrix ι ι ℝ) : Finset ι → (ι → ℝ) → Prop
  | leaf (i : ι) : LaminarTree S {i} (Pi.single i 1)
  | join {a b x y} : LaminarTree S a x → LaminarTree S b y →
      (Disjoint a b ∨ a ⊆ b ∨ b ⊆ a) → LaminarTree S (a ∪ b) (seq S x y)

private structure Block (S : Matrix ι ι ℝ) (k : ℝ) (a : Finset ι) (x : ι → ℝ) : Prop where
  mass : unbiased x
  supp : ∀ i ∉ a, x i = 0
  normal : ∃ p : ℝ, 0 < p ∧ ∀ i, (S *ᵥ x) i = k + if i ∈ a then p else 0

private theorem integrate {a : Finset ι} {x f : ι → ℝ} {t : ℝ}
    (hx : Block S k a x) (hf : ∀ i ∈ a, f i = t) : x ⬝ᵥ f = t := by
  calc
    x ⬝ᵥ f = x ⬝ᵥ (t • (1 : ι → ℝ)) := by
      apply Finset.sum_congr rfl
      intro i _
      by_cases hi : i ∈ a
      · simp [hf i hi]
      · simp [hx.supp i hi]
    _ = t := by rw [dotProduct_smul, dotProduct_comm x, hx.mass, smul_eq_mul, mul_one]

omit [DecidableEq ι] in
private theorem cross_symm (hs : S.PosDef) (x y : ι → ℝ) :
    x ⬝ᵥ (S *ᵥ y) = y ⬝ᵥ (S *ᵥ x) := by
  have ht : Sᵀ = S := by simpa only [Matrix.IsHermitian, conjTranspose_eq_transpose_of_trivial] using hs.isHermitian
  simpa only [ht] using dotProduct_transpose_mulVec S x y

omit [DecidableEq ι] in
private theorem tie_eq (hs : S.PosDef) {x y : ι → ℝ}
    (ht : variance S x + variance S y - 2 * (x ⬝ᵥ (S *ᵥ y)) = 0) : x = y := by
  by_contra hn
  have hp := hs.dotProduct_mulVec_pos (sub_ne_zero.mpr hn)
  simp only [star_trivial, mulVec_sub, sub_dotProduct, dotProduct_sub, ← cross_symm hs x y] at hp
  unfold variance at ht
  linarith

private theorem nested {a b : Finset ι} {x y : ι → ℝ} (hs : S.PosDef)
    (hx : Block S k a x) (hy : Block S k b y) (hab : a ⊆ b) :
    seq S x y = y ∧ seq S y x = y := by
  obtain ⟨q, _, hq⟩ := hy.normal
  have vc : variance S y = k+q := integrate hy (fun i hi => by simp [hq, hi])
  have hc : x ⬝ᵥ (S *ᵥ y) = variance S y := (integrate hx (fun i hi => by simp [hq, hab hi])).trans vc.symm
  by_cases ht : variance S x + variance S y - 2 * (x ⬝ᵥ (S *ᵥ y)) = 0
  · have he := tie_eq hs ht
    subst x
    simp [seq, variance, show ∀ z : ℝ, z+z-2*z=0 by intro z; ring]
  · have hn : variance S x - variance S y ≠ 0 := by rw [hc] at ht; exact fun he => ht (by linarith)
    have hD : variance S x + variance S y - 2*variance S y = variance S x-variance S y := by ring
    have hD' : variance S y + variance S x - 2*variance S y = variance S x-variance S y := by ring
    simp [seq, hc, cross_symm hs y x, hD, hD', hn]

private theorem disjoint_block {a b : Finset ι} {x y : ι → ℝ}
    (hx : Block S k a x) (hy : Block S k b y) (hd : Disjoint a b) :
    Block S k (a ∪ b) (seq S x y) := by
  obtain ⟨p, hp, hxN⟩ := hx.normal
  obtain ⟨q, hq, hyN⟩ := hy.normal
  have vx : variance S x = k+p := integrate hx (fun i hi => by simp [hxN, hi])
  have vy : variance S y = k+q := integrate hy (fun i hi => by simp [hyN, hi])
  have hc : x ⬝ᵥ (S *ᵥ y) = k :=
    integrate hx (fun i hi => by simp [hyN, Finset.disjoint_left.mp hd hi])
  have hn : p+q ≠ 0 := (add_pos hp hq).ne'
  have step : seq S x y = (q/(p+q)) • x + (p/(p+q)) • y := by
    simp only [seq, vx, vy, hc, show k+p+(k+q)-2*k=p+q by ring, if_neg hn,
      show k+q-k=q by ring, show 1-q/(p+q)=p/(p+q) by field_simp; ring]
  rw [step]
  refine ⟨?_, ?_, p*q/(p+q), div_pos (mul_pos hp hq) (add_pos hp hq), ?_⟩
  · unfold unbiased
    rw [dotProduct_add, dotProduct_smul, dotProduct_smul, hx.mass, hy.mass]
    simp only [smul_eq_mul, mul_one]
    field_simp
    ring
  · intro i hi
    have hi' := Finset.notMem_union.mp hi
    simp [hx.supp i hi'.1, hy.supp i hi'.2]
  · intro i
    simp only [mulVec_add, mulVec_smul, Pi.add_apply, Pi.smul_apply, smul_eq_mul, hxN, hyN]
    by_cases ha : i ∈ a
    · have hb := Finset.disjoint_left.mp hd ha
      simp [ha, hb]; field_simp; ring
    · by_cases hb : i ∈ b <;> simp [ha, hb] <;> field_simp <;> ring

private theorem tree_block {d : ι → ℝ} (hs : S.PosDef) (hp : ∀ i, 0 < d i)
    (hS : ∀ i j, S i j = k + if i=j then d i else 0) {a x}
    (tree : LaminarTree S a x) : Block S k a x := by
  induction tree with
  | leaf j =>
    refine ⟨by simp [unbiased], ?_, d j, hp j, ?_⟩
    · intro i hi
      exact Pi.single_eq_of_ne (by simpa using hi) _
    · intro i
      by_cases hi : i = j <;> simp [hS, hi]
  | @join a b x y _ _ lam hx hy =>
    rcases lam with hd | hab | hba
    · exact disjoint_block hx hy hd
    · simpa only [Finset.union_eq_right.mpr hab, (nested hs hx hy hab).1] using hy
    · simpa only [Finset.union_eq_left.mpr hba, (nested hs hy hx hba).2] using hx

/-- All tree shapes and all leaf orders, including repeated readings, provided
every split is disjoint or nested in observation identities. -/
theorem laminar_joint [Nonempty ι] {d : ι → ℝ} (hs : S.PosDef) (hp : ∀ i, 0 < d i)
    (hS : ∀ i j, S i j = k + if i=j then d i else 0) {x}
    (tree : LaminarTree S Finset.univ x) : x = weights S := by
  have hb := tree_block hs hp hS tree
  obtain ⟨p, _, hn⟩ := hb.normal
  apply eq_weights_of_normal hs hb.mass (v := k+p)
  funext i
  simp [hn]

#print axioms laminar_joint
end Fusion.Joint
