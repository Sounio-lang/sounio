import Std
import Init.Grind.Ordered.Ring

/-!
# N-26: exact correlation factors, scoped collapse, and refusal

This is a small core-only model.  The local `Finsupp` keeps a finite,
duplicate-free support list beside its coefficient function; no floating-point
or real arithmetic occurs anywhere in the model.
-/

namespace Sounio.N26

inductive Scope where
  | instance
  | window
  | program
deriving DecidableEq

structure Source where
  id : Nat
  site : Nat
  scope : Scope
deriving DecidableEq

def dedup {α : Type} [DecidableEq α] : List α → List α
  | [] => []
  | x :: xs => if x ∈ dedup xs then dedup xs else x :: dedup xs

theorem mem_dedup {α : Type} [DecidableEq α] :
    ∀ (a : α) (xs : List α), a ∈ dedup xs ↔ a ∈ xs := by
  intro a xs
  revert a
  induction xs with
  | nil => simp [dedup]
  | cons x xs ih =>
    intro a
    by_cases h : x ∈ dedup xs
    · have hx : x ∈ xs := (ih x).mp h
      simp only [dedup, if_pos h]
      constructor
      · intro ha
        exact List.mem_cons_of_mem x ((ih a).mp ha)
      · intro ha
        have ha' : a = x ∨ a ∈ xs := by simpa only [List.mem_cons] using ha
        rcases ha' with hax | ha
        · exact hax ▸ h
        · exact (ih a).mpr ha
    · simp [dedup, h, ih]

theorem nodup_dedup {α : Type} [DecidableEq α] :
    ∀ xs : List α, (dedup xs).Nodup := by
  intro xs
  induction xs with
  | nil => simp [dedup]
  | cons x xs ih =>
    by_cases h : x ∈ dedup xs
    · simp [dedup, h, ih]
    · simp [dedup, h, ih]

structure Finsupp (α β : Type) [Zero β] [DecidableEq α] where
  support : List α
  nodup : support.Nodup
  toFun : α → β
  support_complete : ∀ a, toFun a ≠ 0 → a ∈ support

instance {α β : Type} [Zero β] [DecidableEq α] : CoeFun (Finsupp α β) (fun _ => α → β) :=
  ⟨Finsupp.toFun⟩

namespace Finsupp

def zero {α β : Type} [Zero β] [DecidableEq α] : Finsupp α β :=
  { support := []
    nodup := by simp
    toFun := fun _ => 0
    support_complete := by simp }

theorem ext {α β : Type} [Zero β] [DecidableEq α]
    {f g : Finsupp α β} (hs : f.support = g.support)
    (h : ∀ a, f a = g a) : f = g := by
  cases f with
  | mk sf hf tf hsf =>
    cases g with
    | mk sg hg tg hsg =>
      dsimp at hs h
      subst sg
      have ht : tf = tg := funext h
      subst tg
      rfl

end Finsupp

def sq (q : Rat) : Rat := q * q

theorem sq_nonneg (q : Rat) : 0 ≤ sq q := by
  have h := Lean.Grind.OrderedRing.sq_nonneg (R := Rat) (a := q)
  simpa [sq, Lean.Grind.Semiring.pow_two] using h

def rsum (f : Source → Rat) : List Source → Rat
  | [] => 0
  | s :: ss => f s + rsum f ss

theorem rsum_zero : ∀ (ss : List Source), rsum (fun _ => 0) ss = 0 := by
  intro ss
  induction ss with
  | nil => rfl
  | cons s ss ih => simp [rsum, ih, Rat.zero_add]

theorem rsum_congr {f g : Source → Rat} :
    ∀ {ss : List Source}, (∀ s ∈ ss, f s = g s) → rsum f ss = rsum g ss := by
  intro ss h
  induction ss with
  | nil => rfl
  | cons s ss ih =>
    simp only [rsum]
    rw [h s (by simp), ih]
    intro t ht
    exact h t (by simp [ht])

theorem rsum_add (f g : Source → Rat) :
    ∀ ss, rsum (fun s => f s + g s) ss = rsum f ss + rsum g ss := by
  intro ss
  induction ss with
  | nil => ac_rfl
  | cons s ss ih =>
    simp only [rsum]
    rw [ih]
    ac_rfl

theorem rsum_scale (q : Rat) (f : Source → Rat) :
    ∀ ss, rsum (fun s => q * f s) ss = q * rsum f ss := by
  intro ss
  induction ss with
  | nil => simp [rsum]
  | cons s ss ih =>
    simp only [rsum]
    rw [ih, Rat.mul_add]

theorem rsum_nonneg {f : Source → Rat} :
    ∀ ss, (∀ s ∈ ss, 0 ≤ f s) → 0 ≤ rsum f ss := by
  intro ss h
  induction ss with
  | nil => simp [rsum]
  | cons s ss ih =>
    simp only [rsum]
    exact Rat.add_nonneg (h s (by simp)) (ih (by intro t ht; exact h t (by simp [ht])))

def single (s : Source) (q : Rat) : Finsupp Source Rat :=
  { support := if q = 0 then [] else [s]
    nodup := by split <;> simp
    toFun := fun t => if t = s then q else 0
    support_complete := by
      intro t ht
      by_cases hq : q = 0
      · simp [hq] at ht
      · by_cases hts : t = s
        · simp [hts, hq]
        · simp [hts] at ht }

def addF (f g : Finsupp Source Rat) : Finsupp Source Rat :=
  { support := dedup (f.support ++ g.support)
    nodup := nodup_dedup _
    toFun := fun s => f s + g s
    support_complete := by
      intro s hs
      exact Classical.byContradiction (fun hmem =>
        let hf : f s = 0 := Classical.byContradiction (fun hne =>
          hmem ((mem_dedup s _).mpr (List.mem_append.mpr (Or.inl (f.support_complete s hne)))))
        let hg : g s = 0 := Classical.byContradiction (fun hne =>
          hmem ((mem_dedup s _).mpr (List.mem_append.mpr (Or.inr (g.support_complete s hne)))))
        have hz : f s + g s = 0 := by rw [hf, hg, Rat.zero_add]
        hs hz) }

def subF (f g : Finsupp Source Rat) : Finsupp Source Rat :=
  { support := dedup (f.support ++ g.support)
    nodup := nodup_dedup _
    toFun := fun s => f s - g s
    support_complete := by
      intro s hs
      exact Classical.byContradiction (fun hmem =>
        let hf : f s = 0 := Classical.byContradiction (fun hne =>
          hmem ((mem_dedup s _).mpr (List.mem_append.mpr (Or.inl (f.support_complete s hne)))))
        let hg : g s = 0 := Classical.byContradiction (fun hne =>
          hmem ((mem_dedup s _).mpr (List.mem_append.mpr (Or.inr (g.support_complete s hne)))))
        have hz : f s - g s = 0 := by
          rw [hf, hg]
          exact Rat.sub_self
        hs hz) }

def scaleF (q : Rat) (f : Finsupp Source Rat) : Finsupp Source Rat :=
  { support := f.support
    nodup := f.nodup
    toFun := fun s => q * f s
    support_complete := by
      intro s hs
      exact Classical.byContradiction (fun hmem =>
        let hf : f s = 0 := Classical.byContradiction (fun hne => hmem (f.support_complete s hne))
        hs (by simp [hf])) }

structure FactoredValue where
  label : Nat
  center : Rat
  coef : Finsupp Source Rat
  priv : Rat
  priv_nonneg : 0 ≤ priv

structure Model where
  sources : List Source
  sources_nodup : sources.Nodup

def supportedOn (M : Model) (x : FactoredValue) : Prop :=
  ∀ s, x.coef s ≠ 0 → s ∈ M.sources

def Model.var (M : Model) (x : FactoredValue) : Rat :=
  rsum (fun s => sq (x.coef s)) M.sources + x.priv

def Model.cov (M : Model) (x y : FactoredValue) : Rat :=
  rsum (fun s => x.coef s * y.coef s) M.sources + if x.label = y.label then x.priv else 0

theorem cov_self (M : Model) (x : FactoredValue) : M.cov x x = M.var x := by
  simp [Model.cov, Model.var, sq]

def add (x y : FactoredValue) : FactoredValue :=
  { center := x.center + y.center
    label := x.label + y.label + 1
    coef := addF x.coef y.coef
    priv := x.priv + y.priv
    priv_nonneg := Rat.add_nonneg x.priv_nonneg y.priv_nonneg }

def sub (x y : FactoredValue) : FactoredValue :=
  { center := x.center - y.center
    label := x.label + y.label + 1
    coef := subF x.coef y.coef
    priv := if x.label = y.label then 0 else x.priv + y.priv
    priv_nonneg := by split <;> simp_all [Rat.add_nonneg x.priv_nonneg y.priv_nonneg] }

def scale (q : Rat) (x : FactoredValue) : FactoredValue :=
  { center := q * x.center
    label := x.label + 1
    coef := scaleF q x.coef
    priv := sq q * x.priv
    priv_nonneg := Rat.mul_nonneg (sq_nonneg q) x.priv_nonneg }

def linearized (pa : Rat) (x : FactoredValue) (pb : Rat) (y : FactoredValue) : FactoredValue :=
  { center := pa * x.center + pb * y.center
    label := x.label + y.label + 1
    coef := addF (scaleF pa x.coef) (scaleF pb y.coef)
    priv := sq pa * x.priv + sq pb * y.priv
    priv_nonneg := Rat.add_nonneg
      (Rat.mul_nonneg (sq_nonneg pa) x.priv_nonneg)
      (Rat.mul_nonneg (sq_nonneg pb) y.priv_nonneg) }

theorem sq_add (a b : Rat) :
    sq (a + b) = sq a + a * b + b * a + sq b := by
  unfold sq
  rw [Rat.mul_add, Rat.add_mul, Rat.add_mul]
  ac_rfl

theorem mul_mul_mul_mul (a p b q : Rat) :
    (a * p) * (b * q) = a * b * (p * q) := by
  calc
    (a * p) * (b * q) = a * (p * (b * q)) := Rat.mul_assoc _ _ _
    _ = a * (b * (p * q)) := by
      congr 1
      rw [← Rat.mul_assoc p b q, Rat.mul_comm p b, Rat.mul_assoc]
    _ = a * b * (p * q) := (Rat.mul_assoc _ _ _).symm

theorem sq_linear (a b p q : Rat) :
    sq (a * p + b * q) = sq a * sq p + a * b * (p * q) + b * a * (q * p) + sq b * sq q := by
  rw [sq_add]
  unfold sq
  rw [mul_mul_mul_mul a p a p, mul_mul_mul_mul a p b q,
    mul_mul_mul_mul b q a p, mul_mul_mul_mul b q b q]

theorem rsum_sq_linear (M : Model) (a b : Rat) (f g : Source → Rat) :
    rsum (fun s => sq (a * f s + b * g s)) M.sources =
      sq a * rsum (fun s => sq (f s)) M.sources +
      a * b * rsum (fun s => f s * g s) M.sources +
      b * a * rsum (fun s => g s * f s) M.sources +
      sq b * rsum (fun s => sq (g s)) M.sources := by
  induction M.sources with
  | nil => simp only [rsum, Rat.mul_zero, Rat.zero_mul, Rat.zero_add, Rat.add_zero]
  | cons s ss ih =>
    simp only [rsum]
    rw [sq_linear, ih, Rat.mul_add, Rat.mul_add, Rat.mul_add, Rat.mul_add]
    ac_rfl

/-- T1 for the finite two-input linear combination `[x,y]`; the four terms are
    the ordered `(i,j)` sum, with diagonal private variance included by `cov`. -/
theorem t1_linear_propagation (M : Model) (a b : Rat)
    (x y : FactoredValue) (hxy : x.label ≠ y.label) :
    M.var (linearized a x b y) =
      sq a * M.cov x x + a * b * M.cov x y +
      b * a * M.cov y x + sq b * M.cov y y := by
  simp only [Model.var, Model.cov, linearized, addF, scaleF, hxy, if_false]
  rw [rsum_sq_linear]
  have hyx : y.label ≠ x.label := Ne.symm hxy
  simp [Model.cov, Model.var, sq, hxy, hyx, Rat.mul_add]
  ac_rfl

theorem sub_self_coef (x : FactoredValue) (s : Source) : (sub x x).coef s = 0 := by
  simp [sub, subF, Rat.sub_self]

theorem t1_sub_self (M : Model) (x : FactoredValue) :
    M.var (sub x x) = 0 ∧ ∀ s, (sub x x).coef s = 0 := by
  constructor
  · simp [Model.var, sub, subF, Rat.sub_self, sq, rsum]
    rw [rsum_zero]
    exact Rat.zero_add 0
  · exact sub_self_coef x

structure SourceSet where
  mem : Source → Bool
  elems : List Source
  elems_nodup : elems.Nodup
  complete : ∀ s, mem s = true → s ∈ elems

def inSet (P : SourceSet) (s : Source) : Prop := P.mem s = true

def collapse (M : Model) (P : SourceSet) (x : FactoredValue) : FactoredValue :=
  { label := x.label
    center := x.center
    coef :=
      { support := x.coef.support
        nodup := x.coef.nodup
        toFun := fun s => if P.mem s then 0 else x.coef s
        support_complete := by
          intro s hs
          exact Classical.byContradiction (fun hmem =>
            let hx : x.coef s = 0 := Classical.byContradiction (fun hne =>
              hmem (x.coef.support_complete s hne))
            hs (by simp [hx])) }
    priv := x.priv + rsum (fun s => if P.mem s then sq (x.coef s) else 0) M.sources
    priv_nonneg := by
      apply Rat.add_nonneg x.priv_nonneg
      apply rsum_nonneg
      intro s hs
      by_cases h : P.mem s
      · simp [h, sq_nonneg]
      · simp [h] }

theorem rsum_partition (P : SourceSet) (f : Source → Rat) :
    ∀ ss, rsum (fun s => if P.mem s then 0 else f s) ss +
      rsum (fun s => if P.mem s then f s else 0) ss = rsum f ss := by
  intro ss
  induction ss with
  | nil => simp only [rsum, Rat.zero_add, Rat.add_zero]
  | cons s ss ih =>
    by_cases h : P.mem s
    · simp only [rsum, h, ↓reduceIte, Rat.zero_add]
      calc
        rsum (fun s => if P.mem s then 0 else f s) ss +
            (f s + rsum (fun s => if P.mem s then f s else 0) ss) =
            f s + (rsum (fun s => if P.mem s then 0 else f s) ss +
              rsum (fun s => if P.mem s then f s else 0) ss) := by ac_rfl
        _ = f s + rsum f ss := by rw [ih]
    · simp only [rsum, h, Bool.false_eq_true, ↓reduceIte, Rat.zero_add, Rat.add_zero]
      calc
        f s + rsum (fun s => if P.mem s then 0 else f s) ss +
            rsum (fun s => if P.mem s then f s else 0) ss =
            f s + (rsum (fun s => if P.mem s then 0 else f s) ss +
              rsum (fun s => if P.mem s then f s else 0) ss) := by ac_rfl
        _ = f s + rsum f ss := by rw [ih]

theorem collapse_var (M : Model) (P : SourceSet) (x : FactoredValue) :
    M.var (collapse M P x) = M.var x := by
  simp only [Model.var, collapse]
  have hc : rsum (fun s => sq (if P.mem s then 0 else x.coef s)) M.sources =
      rsum (fun s => if P.mem s then 0 else x.coef s * x.coef s) M.sources := by
    apply rsum_congr
    intro s hs
    by_cases h : P.mem s
    · simp [h, sq]
    · simp [h, sq]
  rw [hc]
  have hp : rsum (fun s => if P.mem s then sq (x.coef s) else 0) M.sources =
      rsum (fun s => if P.mem s then x.coef s * x.coef s else 0) M.sources := by
    apply rsum_congr
    intro s hs
    simp [sq]
  rw [hp]
  simp only [sq]
  have hpart := rsum_partition P (fun s => x.coef s * x.coef s) M.sources
  calc
    rsum (fun s => if P.mem s then 0 else x.coef s * x.coef s) M.sources +
        (x.priv + rsum (fun s => if P.mem s then x.coef s * x.coef s else 0) M.sources) =
        x.priv + (rsum (fun s => if P.mem s then 0 else x.coef s * x.coef s) M.sources +
          rsum (fun s => if P.mem s then x.coef s * x.coef s else 0) M.sources) := by ac_rfl
    _ = x.priv + rsum (fun s => x.coef s * x.coef s) M.sources := by rw [hpart]
    _ = rsum (fun s => x.coef s * x.coef s) M.sources + x.priv := by ac_rfl

theorem collapse_cov_of_zero (M : Model) (P : SourceSet)
    (x y : FactoredValue) (hxy : x.label ≠ y.label)
    (hy : ∀ s, inSet P s → y.coef s = 0) :
    M.cov (collapse M P x) y = M.cov x y := by
  simp only [Model.cov, hxy, if_false]
  have hd : rsum (fun s => (collapse M P x).coef s * y.coef s) M.sources =
      rsum (fun s => x.coef s * y.coef s) M.sources := by
    apply rsum_congr
    intro s hs
    by_cases h : P.mem s
    · simp [collapse, h, hy s h]
    · simp [collapse, h]
  rw [hd]
  simp [collapse, rsum_partition, hxy]

theorem t2_exact_collapse (M : Model) (P : SourceSet)
    (L : List FactoredValue) (x : FactoredValue)
    (hx : x ∈ L)
    (unique : ∀ y, y ∈ L → y.label ≠ x.label → ∀ s, inSet P s → y.coef s = 0) :
    M.var (collapse M P x) = M.var x ∧
      (∀ y ∈ L, y.label ≠ x.label → M.cov (collapse M P x) y = M.cov x y) ∧
      (∀ y ∈ L, y.label ≠ x.label → M.cov y (collapse M P x) = M.cov y x) := by
  refine ⟨collapse_var M P x, ?_, ?_⟩
  · intro y hy hne
    exact collapse_cov_of_zero M P x y (Ne.symm hne) (unique y hy hne)
  · intro y hy hne
    simp only [Model.cov]
    have hd : rsum (fun s => y.coef s * (collapse M P x).coef s) M.sources =
        rsum (fun s => y.coef s * x.coef s) M.sources := by
      apply rsum_congr
      intro s hs
      by_cases h : P.mem s
      · simp [collapse, h, unique y hy hne s h]
      · simp [collapse, h]
    rw [hd]
    simp [collapse, hne]

def createdIn (closing : Nat) (y : FactoredValue) : Prop :=
  ∃ s, y.coef s ≠ 0 ∧ s.scope = .instance ∧ s.site = closing

theorem typed_scope_uniqueness (closing : Nat) (P : SourceSet)
    (L : List FactoredValue) (x : FactoredValue)
    (hP : ∀ s, inSet P s → s.scope = .instance ∧ s.site = closing)
    (hnew : ∀ y, y ∈ L → y.label ≠ x.label → ¬ createdIn closing y) :
    ∀ y, y ∈ L → y.label ≠ x.label → ∀ s, inSet P s → y.coef s = 0 := by
  intro y hy hne s hPs
  exact Classical.byContradiction (fun hcoef =>
    hnew y hy hne ⟨s, hcoef, (hP s hPs).1, (hP s hPs).2⟩)

def sitesDisjoint (a b : List Nat) : Prop := ∀ n, n ∈ a → n ∉ b
def siteSupported (x : FactoredValue) (may : List Nat) : Prop :=
  ∀ s, x.coef s ≠ 0 → s.site ∈ may

theorem t3a_may_disjoint (M : Model) (x y : FactoredValue)
    (mayX mayY : List Nat) (hx : siteSupported x mayX)
    (hy : siteSupported y mayY) (hd : sitesDisjoint mayX mayY)
    (hxy : x.label ≠ y.label) :
    M.cov x y = if x.label = y.label then x.priv else 0 := by
  simp only [Model.cov, hxy, if_false]
  have hz : rsum (fun s => x.coef s * y.coef s) M.sources =
      rsum (fun _ => 0) M.sources := by
    apply rsum_congr
    intro s hs
    by_cases hxs : x.coef s = 0
    · simp [hxs]
    · have hsx := hx s hxs
      by_cases hys : y.coef s = 0
      · simp [hys]
      · have hsy := hy s hys
        exact False.elim (hd s.site hsx hsy)
  rw [hz, rsum_zero]
  exact Rat.zero_add 0

def instSupported (x : FactoredValue) (insts : List Nat) : Prop :=
  ∀ s, x.coef s ≠ 0 → s.site ∈ insts

theorem t3b_runtime_disjoint (M : Model) (x y : FactoredValue)
    (instX instY : List Nat) (hx : instSupported x instX)
    (hy : instSupported y instY) (hd : sitesDisjoint instX instY)
    (hxy : x.label ≠ y.label) :
    M.cov x y = if x.label = y.label then x.priv else 0 := by
  simp only [Model.cov, hxy, if_false]
  have hz : rsum (fun s => x.coef s * y.coef s) M.sources =
      rsum (fun _ => 0) M.sources := by
    apply rsum_congr
    intro s hs
    by_cases hxs : x.coef s = 0
    · simp [hxs]
    · have hsx := hx s hxs
      by_cases hys : y.coef s = 0
      · simp [hys]
      · have hsy := hy s hys
        exact False.elim (hd s.site hsx hsy)
  rw [hz, rsum_zero]
  exact Rat.zero_add 0

structure BoundaryInput where
  name : Nat
  value : FactoredValue
  may : List Nat
  insts : List Nat
  may_sound : siteSupported value may
  insts_sound : instSupported value insts

def declared (A : List (Nat × Nat)) (x y : BoundaryInput) : Prop :=
  (x.name, y.name) ∈ A ∨ (y.name, x.name) ∈ A

noncomputable def boundaryCombine (A : List (Nat × Nat)) (x y : BoundaryInput) : Option FactoredValue :=
  letI := Classical.propDecidable
  if sitesDisjoint x.may y.may ∨ sitesDisjoint x.insts y.insts ∨ declared A x y then
    some (linearized 1 x.value 1 y.value)
  else none

theorem t3c_refuses_without_reason (A : List (Nat × Nat))
    (x y : BoundaryInput)
    (hnm : ¬ sitesDisjoint x.may y.may)
    (hnr : ¬ sitesDisjoint x.insts y.insts)
    (hna : ¬ declared A x y) :
    boundaryCombine A x y = none := by
  simp [boundaryCombine, hnm, hnr, hna]

theorem t3c_accepts_declared (A : List (Nat × Nat))
    (x y : BoundaryInput) (ha : declared A x y) :
    boundaryCombine A x y = some (linearized 1 x.value 1 y.value) := by
  simp [boundaryCombine, ha]

theorem t3c_accepts_may_disjoint (A : List (Nat × Nat))
    (x y : BoundaryInput) (hm : sitesDisjoint x.may y.may) :
    boundaryCombine A x y = some (linearized 1 x.value 1 y.value) := by
  simp [boundaryCombine, hm]

theorem t3c_accepts_runtime_disjoint (A : List (Nat × Nat))
    (x y : BoundaryInput) (hi : sitesDisjoint x.insts y.insts) :
    boundaryCombine A x y = some (linearized 1 x.value 1 y.value) := by
  simp [boundaryCombine, hi]

theorem t3c_none_iff (A : List (Nat × Nat)) (x y : BoundaryInput) :
    boundaryCombine A x y = none ↔
      (¬ sitesDisjoint x.may y.may ∧
        ¬ sitesDisjoint x.insts y.insts ∧ ¬ declared A x y) := by
  simp [boundaryCombine]

def programSource : Source := ⟨0, 0, .program⟩
def etaOneSource : Source := ⟨1, 1, .instance⟩
def etaTwoSource : Source := ⟨2, 2, .instance⟩

def tacModel : Model :=
  { sources := [programSource, etaOneSource, etaTwoSource]
    sources_nodup := by decide }

def fPop : FactoredValue :=
  { label := 10, center := 10, coef := single programSource 1, priv := 0, priv_nonneg := by decide }

def etaOne : FactoredValue :=
  { label := 11, center := 0, coef := single etaOneSource 1, priv := 1, priv_nonneg := by decide }

def etaTwo : FactoredValue :=
  { label := 12, center := 0, coef := single etaTwoSource 1, priv := 1, priv_nonneg := by decide }

def tacPatientOne : FactoredValue := add fPop etaOne
def tacPatientTwo : FactoredValue := add fPop etaTwo

def etaOneSet : SourceSet :=
  { mem := fun s => if s = etaOneSource then true else false
    elems := [etaOneSource]
    elems_nodup := by simp
    complete := by intro s h; simp_all }

def etaTwoSet : SourceSet :=
  { mem := fun s => if s = etaTwoSource then true else false
    elems := [etaTwoSource]
    elems_nodup := by simp
    complete := by intro s h; simp_all }

theorem W1 : ∀ (x : FactoredValue),
    tacModel.var (sub x x) = 0 := by
  intro x
  exact (t1_sub_self tacModel x).1

theorem W2_cross_patient :
    tacModel.cov tacPatientOne tacPatientTwo = 1 := by
  simp [Model.cov, tacModel, tacPatientOne, tacPatientTwo, fPop, etaOne, etaTwo,
    programSource, etaOneSource, etaTwoSource, add, addF, scaleF, single, rsum,
    Rat.add_zero, Rat.zero_add, Rat.mul_zero, Rat.zero_mul]

theorem W2_collapse_one :
    tacModel.cov (collapse tacModel etaOneSet tacPatientOne) tacPatientTwo =
      tacModel.cov tacPatientOne tacPatientTwo := by
  simp [Model.cov, collapse, tacModel, etaOneSet, tacPatientOne, tacPatientTwo,
    fPop, etaOne, etaTwo, programSource, etaOneSource, etaTwoSource,
    add, addF, scaleF, single, rsum, Rat.add_zero, Rat.zero_add, Rat.mul_zero, Rat.zero_mul]

theorem W2_collapse_two :
    tacModel.cov tacPatientOne (collapse tacModel etaTwoSet tacPatientTwo) =
      tacModel.cov tacPatientOne tacPatientTwo := by
  simp [Model.cov, collapse, tacModel, etaTwoSet, tacPatientOne, tacPatientTwo,
    fPop, etaOne, etaTwo, programSource, etaOneSource, etaTwoSource,
    add, addF, scaleF, single, rsum, Rat.add_zero, Rat.zero_add, Rat.mul_zero, Rat.zero_mul]

def boundaryModel : Model :=
  { sources := [⟨10, 1, .program⟩, ⟨11, 2, .program⟩]
    sources_nodup := by decide }

def boundaryOne : BoundaryInput :=
  { name := 1
    value := { label := 21, center := 1, coef := single ⟨10, 1, .program⟩ 1, priv := 0, priv_nonneg := by decide }
    may := [1, 2]
    insts := [1, 2]
    may_sound := by intro s hs; simp [single] at hs; subst s; simp
    insts_sound := by intro s hs; simp [single] at hs; subst s; simp }

def boundaryTwo : BoundaryInput :=
  { name := 2
    value := { label := 22, center := 2, coef := single ⟨11, 2, .program⟩ 1, priv := 0, priv_nonneg := by decide }
    may := [1, 2]
    insts := [1, 2]
    may_sound := by intro s hs; simp [single] at hs; subst s; simp
    insts_sound := by intro s hs; simp [single] at hs; subst s; simp }

theorem W3_refused : boundaryCombine [] boundaryOne boundaryTwo = none := by
  apply t3c_refuses_without_reason
  · intro h
    change sitesDisjoint [1, 2] [1, 2] at h
    exact (h 1 (by simp)) (by simp)
  · intro h
    change sitesDisjoint [1, 2] [1, 2] at h
    exact (h 1 (by simp)) (by simp)
  · simp [declared]

theorem W3_asserted :
    boundaryCombine [(1, 2)] boundaryOne boundaryTwo =
      some (linearized 1 boundaryOne.value 1 boundaryTwo.value) := by
  apply t3c_accepts_declared
  left
  simp [boundaryOne, boundaryTwo]

end Sounio.N26
