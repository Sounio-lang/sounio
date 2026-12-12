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

def sitesDisjoint (a b : List Nat) : Prop := ∀ n ∈ a, n ∉ b

def siteSupported (x : FactoredValue) (may : List Nat) : Prop :=
  ∀ s, x.coef s ≠ 0 → s.site ∈ may

def instSupported (x : FactoredValue) (insts : List Nat) : Prop :=
  ∀ s, x.coef s ≠ 0 → s.id ∈ insts

theorem cov_zero_of_no_shared_source (M : Model) (x y : FactoredValue)
    (hxy : x.label ≠ y.label) (h : ∀ s, x.coef s ≠ 0 → y.coef s = 0) :
    M.cov x y = 0 := by
  have hz : rsum (fun s => x.coef s * y.coef s) M.sources =
      rsum (fun _ => 0) M.sources := by
    apply rsum_congr
    intro s _
    by_cases hx : x.coef s = 0
    · simp [hx]
    · simp [h s hx]
  simp [Model.cov, hxy, hz, rsum_zero, Rat.zero_add]

theorem t3a_may_disjoint (M : Model) (x y : FactoredValue)
    (mayX mayY : List Nat) (hx : siteSupported x mayX)
    (hy : siteSupported y mayY) (hd : sitesDisjoint mayX mayY)
    (hxy : x.label ≠ y.label) : M.cov x y = 0 := by
  apply cov_zero_of_no_shared_source M x y hxy
  intro s hs
  exact Classical.byContradiction (fun hys => hd s.site (hx s hs) (hy s hys))

theorem t3b_runtime_disjoint (M : Model) (x y : FactoredValue)
    (instX instY : List Nat) (hx : instSupported x instX)
    (hy : instSupported y instY) (hd : sitesDisjoint instX instY)
    (hxy : x.label ≠ y.label) : M.cov x y = 0 := by
  apply cov_zero_of_no_shared_source M x y hxy
  intro s hs
  exact Classical.byContradiction (fun hys => hd s.id (hx s hs) (hy s hys))

-- All operands in one run share the same binding from IDs to sources.
abbrev SourceRegistry := Nat → Option Source

structure BoundaryInput (registry : SourceRegistry) where
  value : FactoredValue
  may : List Nat
  insts : List Nat
  may_sound : siteSupported value may
  insts_sound : instSupported value insts
  source_sound : ∀ s, value.coef s ≠ 0 → registry s.id = some s

variable {registry : SourceRegistry}

theorem BoundaryInput.same_source_of_id (x y : BoundaryInput registry) (s t : Source)
    (hx : x.value.coef s ≠ 0) (hy : y.value.coef t ≠ 0) (h : s.id = t.id) : s = t := by
  have ht := y.source_sound t hy
  rw [← h] at ht
  exact Option.some.inj ((x.source_sound s hx).symm.trans ht)

inductive AssertionScope where
  | program
  | closing (id : Nat)
deriving DecidableEq

inductive ScopeEvent where
  | enter (id : Nat)
  | close (id : Nat)
deriving DecidableEq

-- The trusted program supplies events in execution order. Closing IDs are
-- single-use, so re-entering a region needs a fresh ID.
def ScopeOpen (history : List ScopeEvent) : AssertionScope → Prop
  | .program => True
  | .closing id => .enter id ∈ history ∧ .close id ∉ history

structure SourcePair where
  lo : Nat
  hi : Nat
  ordered : lo ≤ hi
deriving DecidableEq

def SourcePair.ofIds (a b : Nat) : SourcePair :=
  ⟨min a b, max a b, Nat.le_trans (Nat.min_le_left a b) (Nat.le_max_left a b)⟩

theorem SourcePair.ofIds_comm (a b : Nat) : ofIds a b = ofIds b a := by
  unfold ofIds
  simp [Nat.min_comm a b, Nat.max_comm a b]

structure Assertion where
  pair : SourcePair
  scope : AssertionScope
deriving DecidableEq

-- Each unordered pair has at most one binding in the authority. A scoped
-- assertion with that pair and a different lifetime is a different binding.
abbrev Authority := SourcePair → Option AssertionScope

def authorised (A : Authority) (a : Assertion) : Prop :=
  A a.pair = some a.scope

def Assertion.usable (A : Authority) (history : List ScopeEvent) (a : Assertion) : Prop :=
  authorised A a ∧ ScopeOpen history a.scope ∧ a.pair.lo < a.pair.hi

theorem assertion_outside_scope (A : Authority) (history : List ScopeEvent)
    (a : Assertion) (h : ¬ ScopeOpen history a.scope) : ¬ a.usable A history :=
  fun hu => h hu.2.1

theorem assertion_after_close (A : Authority) (history later : List ScopeEvent)
    (a : Assertion) (id : Nat) (ha : a.scope = .closing id)
    (hc : .close id ∈ history) : ¬ a.usable A (history ++ later) := by
  apply assertion_outside_scope
  rw [ha]
  exact fun h => h.2 (List.mem_append_left later hc)

def BoundaryInput.activeSources (x : BoundaryInput registry) : List Source :=
  x.value.coef.support.filter fun s => x.value.coef s ≠ 0

-- Once both disjointness checks fail, cover the entire cross product of
-- nonzero source candidates. A diagonal pair cannot be asserted independent.
def candidatePairs (x y : BoundaryInput registry) : List SourcePair :=
  dedup (x.activeSources.flatMap fun s =>
    y.activeSources.map fun t => SourcePair.ofIds s.id t.id)

theorem candidate_mem (x y : BoundaryInput registry) (s t : Source)
    (hx : x.value.coef s ≠ 0) (hy : y.value.coef t ≠ 0) :
    SourcePair.ofIds s.id t.id ∈ candidatePairs x y := by
  apply (mem_dedup _ _).2
  apply List.mem_flatMap.mpr
  refine ⟨s, List.mem_filter.mpr ⟨x.value.coef.support_complete s hx, by simpa using hx⟩, ?_⟩
  exact List.mem_map.mpr
    ⟨t, List.mem_filter.mpr ⟨y.value.coef.support_complete t hy, by simpa using hy⟩, rfl⟩

def bindAssertion (A : Authority) (p : SourcePair) : Assertion :=
  ⟨p, (A p).getD .program⟩

def requiredAssertions (A : Authority) (x y : BoundaryInput registry) : List Assertion :=
  (candidatePairs x y).map (bindAssertion A)

def declared (A : Authority) (history : List ScopeEvent) (x y : BoundaryInput registry) : Prop :=
  ∀ a ∈ requiredAssertions A x y, a.usable A history

def InferredDisjoint (x y : BoundaryInput registry) : Prop :=
  sitesDisjoint x.may y.may ∨ sitesDisjoint x.insts y.insts

def Admission (A : Authority) (history : List ScopeEvent) (x y : BoundaryInput registry) : Prop :=
  x.value.label ≠ y.value.label ∧ (InferredDisjoint x y ∨ declared A history x y)

noncomputable def boundaryCombine (A : Authority) (history : List ScopeEvent)
    (x y : BoundaryInput registry) : Option FactoredValue :=
  letI := Classical.propDecidable
  if Admission A history x y then some (linearized 1 x.value 1 y.value) else none

theorem t3c_none_iff (A : Authority) (history : List ScopeEvent) (x y : BoundaryInput registry) :
    boundaryCombine A history x y = none ↔ ¬ Admission A history x y := by
  simp [boundaryCombine]

theorem t3c_accepts (A : Authority) (history : List ScopeEvent) (x y : BoundaryInput registry)
    (h : Admission A history x y) :
    boundaryCombine A history x y = some (linearized 1 x.value 1 y.value) := by
  simp [boundaryCombine, h]

theorem t3c_acceptance (A : Authority) (history : List ScopeEvent) (x y : BoundaryInput registry)
    (v : FactoredValue) :
    boundaryCombine A history x y = some v ↔
      Admission A history x y ∧ v = linearized 1 x.value 1 y.value := by
  classical
  by_cases h : Admission A history x y <;> simp [boundaryCombine, h, eq_comm]

theorem declaration_separates_ids (A : Authority) (history : List ScopeEvent)
    (x y : BoundaryInput registry) (h : declared A history x y)
    (s t : Source) (hx : x.value.coef s ≠ 0) (hy : y.value.coef t ≠ 0) :
    s.id ≠ t.id := by
  intro he
  have hp := h _ (List.mem_map_of_mem (f := bindAssertion A) (candidate_mem x y s t hx hy))
  have hl := hp.2.2
  simpa [bindAssertion, SourcePair.ofIds, he] using hl

theorem admission_separates_ids (A : Authority) (history : List ScopeEvent)
    (x y : BoundaryInput registry) (h : Admission A history x y)
    (s t : Source) (hx : x.value.coef s ≠ 0) (hy : y.value.coef t ≠ 0) : s.id ≠ t.id := by
  rcases h.2 with (hm | hi) | hd
  · intro he
    have hst := x.same_source_of_id y s t hx hy he
    exact hm s.site (x.may_sound s hx) (hst ▸ y.may_sound t hy)
  · intro he
    exact hi s.id (x.insts_sound s hx) (he ▸ y.insts_sound t hy)
  · exact declaration_separates_ids A history x y hd s t hx hy

theorem boundary_model_cov_zero (A : Authority) (history : List ScopeEvent) (M : Model)
    (x y : BoundaryInput registry) (h : Admission A history x y) : M.cov x.value y.value = 0 := by
  apply cov_zero_of_no_shared_source M _ _ h.1
  intro s hs
  exact Classical.byContradiction (fun ht => admission_separates_ids A history x y h s s hs ht rfl)

-- Rational second moments give an independent specification of the cross
-- term. The declared independence of two source noises entails zero cross
-- moments in both orders. Distinct private labels exclude the private term.
abbrev SourceMoments := Nat → Nat → Rat

def Assertion.holds (C : SourceMoments) (a : Assertion) : Prop :=
  C a.pair.lo a.pair.hi = 0 ∧ C a.pair.hi a.pair.lo = 0

def trueCrossCov (C : SourceMoments) (M : Model) (x y : FactoredValue) : Rat :=
  rsum (fun s => rsum (fun t => x.coef s * y.coef t * C s.id t.id) M.sources) M.sources +
    if x.label = y.label then x.priv else 0

-- Disjointness witnesses come from the provenance model. If they do not
-- establish independence, its only additional premises are the assertions
-- covering the candidate source pairs.
theorem boundary_cov_sound (A : Authority) (history : List ScopeEvent) (M : Model)
    (x y : BoundaryInput registry) (v : FactoredValue) (C : SourceMoments)
    (h : boundaryCombine A history x y = some v)
    (hinfer : InferredDisjoint x y → ∀ s t : Source,
      x.value.coef s ≠ 0 → y.value.coef t ≠ 0 → C s.id t.id = 0)
    (hassert : ¬ InferredDisjoint x y →
      ∀ a ∈ requiredAssertions A x y, a.usable A history → a.holds C) :
    M.cov x.value y.value = trueCrossCov C M x.value y.value := by
  have ha := ((t3c_acceptance A history x y v).mp h).1
  rw [boundary_model_cov_zero A history M x y ha]
  have hz : ∀ s t : Source, x.value.coef s ≠ 0 → y.value.coef t ≠ 0 → C s.id t.id = 0 := by
    intro s t hs ht
    by_cases hd : InferredDisjoint x y
    · exact hinfer hd s t hs ht
    · have hdecl := ha.2.resolve_left hd
      have hm := List.mem_map_of_mem (f := bindAssertion A) (candidate_mem x y s t hs ht)
      have hh := hassert hd _ hm (hdecl _ hm)
      by_cases hle : s.id ≤ t.id
      · simpa [Assertion.holds, bindAssertion, SourcePair.ofIds, Nat.min_eq_left hle,
          Nat.max_eq_right hle] using hh.1
      · have hge := Nat.le_of_lt (Nat.lt_of_not_ge hle)
        simpa [Assertion.holds, bindAssertion, SourcePair.ofIds, Nat.min_eq_right hge,
          Nat.max_eq_left hge] using hh.2
  simp only [trueCrossCov, ha.1, if_false, Rat.add_zero]
  symm
  rw [← rsum_zero M.sources]
  apply rsum_congr
  intro s _
  rw [← rsum_zero M.sources]
  apply rsum_congr
  intro t _
  by_cases hs : x.value.coef s = 0
  · simp [hs]
  by_cases ht : y.value.coef t = 0
  · simp [ht]
  simp [hz s t hs ht]

theorem boundary_var_sound (A : Authority) (history : List ScopeEvent) (M : Model)
    (x y : BoundaryInput registry) (v : FactoredValue) (h : boundaryCombine A history x y = some v) :
    M.var v = M.var x.value + M.var y.value := by
  obtain ⟨ha, rfl⟩ := (t3c_acceptance A history x y v).mp h
  have hz := boundary_model_cov_zero A history M x y ha
  have hz' : M.cov y.value x.value = 0 := by
    have he : M.cov y.value x.value = M.cov x.value y.value := by
      simp only [Model.cov, ha.1, Ne.symm ha.1, if_false, Rat.add_zero]
      exact rsum_congr (fun s _ => Rat.mul_comm _ _)
    rw [he, hz]
  simpa [hz, hz', cov_self, sq, Rat.one_mul, Rat.mul_one, Rat.add_zero, Rat.zero_add] using
    t1_linear_propagation M 1 1 x.value y.value ha.1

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

def boundarySourceOne : Source := ⟨10, 1, .instance⟩
def boundarySourceTwo : Source := ⟨11, 1, .instance⟩
def boundarySourceThree : Source := ⟨12, 1, .instance⟩

def boundaryRegistry : SourceRegistry
  | 10 => some boundarySourceOne
  | 11 => some boundarySourceTwo
  | 12 => some boundarySourceThree
  | _ => none

def singletonInput (s : Source) (label : Nat) (insts : List Nat) (hi : s.id ∈ insts)
    (hs : boundaryRegistry s.id = some s) : BoundaryInput boundaryRegistry :=
  { value := ⟨label, 0, single s 1, 0, by decide⟩
    may := [s.site]
    insts := insts
    may_sound := by
      intro t ht
      simp [single] at ht
      simp [ht]
    insts_sound := by
      intro t ht
      simp [single] at ht
      simpa [ht] using hi
    source_sound := by
      intro t ht
      simp [single] at ht
      simpa [ht] using hs }

def boundaryOne : BoundaryInput boundaryRegistry := singletonInput boundarySourceOne 21 [10, 11] (by decide) (by decide)
def boundaryTwo : BoundaryInput boundaryRegistry := singletonInput boundarySourceTwo 22 [10, 11] (by decide) (by decide)
def exactOne : BoundaryInput boundaryRegistry := singletonInput boundarySourceOne 21 [10] (by decide) (by decide)
def exactTwo : BoundaryInput boundaryRegistry := singletonInput boundarySourceTwo 22 [11] (by decide) (by decide)
def W3Pair : SourcePair := SourcePair.ofIds 10 11
def W3Assertion : Assertion := ⟨W3Pair, .closing 7⟩

def singletonAuthority (a : Assertion) : Authority :=
  fun p => if p = a.pair then some a.scope else none

def W3Authority : Authority := singletonAuthority W3Assertion
def W3Output : FactoredValue := linearized 1 boundaryOne.value 1 boundaryTwo.value

theorem W3_candidates : candidatePairs boundaryOne boundaryTwo = [W3Pair] := by decide

theorem W3_not_inferred : ¬ InferredDisjoint boundaryOne boundaryTwo := by
  simp [InferredDisjoint, boundaryOne, boundaryTwo, singletonInput, boundarySourceOne,
    boundarySourceTwo, sitesDisjoint]

theorem W3_refused : boundaryCombine (fun _ => none) [.enter 7] boundaryOne boundaryTwo = none := by
  apply (t3c_none_iff ..).2
  simp [Admission, W3_not_inferred, declared, requiredAssertions, W3_candidates,
    bindAssertion, Assertion.usable, authorised]

theorem W3_asserted :
    boundaryCombine W3Authority [.enter 7] boundaryOne boundaryTwo = some W3Output := by
  apply t3c_accepts
  refine ⟨by decide, Or.inr ?_⟩
  simp [declared, requiredAssertions, W3_candidates, bindAssertion, W3Authority, singletonAuthority,
    W3Assertion, Assertion.usable, authorised, ScopeOpen, W3Pair, SourcePair.ofIds]

theorem W3_outside_scope :
    boundaryCombine W3Authority [.enter 8] boundaryOne boundaryTwo = none := by
  apply (t3c_none_iff ..).2
  simp [Admission, W3_not_inferred, declared, requiredAssertions, W3_candidates, bindAssertion,
    W3Authority, singletonAuthority, W3Assertion, Assertion.usable, ScopeOpen]

theorem W3_after_close :
    boundaryCombine W3Authority [.enter 7, .close 7, .enter 7] boundaryOne boundaryTwo = none := by
  apply (t3c_none_iff ..).2
  simp [Admission, W3_not_inferred, declared, requiredAssertions, W3_candidates, bindAssertion,
    W3Authority, singletonAuthority, W3Assertion, Assertion.usable, ScopeOpen]

theorem W3_runtime_ids :
    boundaryCombine (fun _ => none) [] exactOne exactTwo =
      some (linearized 1 exactOne.value 1 exactTwo.value) := by
  apply t3c_accepts
  refine ⟨by decide, Or.inl (Or.inr ?_)⟩
  simp [exactOne, exactTwo, singletonInput, sitesDisjoint]

theorem W3_equal_labels : boundaryCombine W3Authority [.enter 7] exactOne
    (singletonInput boundarySourceTwo 21 [11] (by decide) (by decide)) = none := by
  apply (t3c_none_iff ..).2
  exact fun h => h.1 rfl

def sharedInput : BoundaryInput boundaryRegistry := singletonInput boundarySourceOne 23 [10, 11] (by decide) (by decide)

theorem W3_shared_source :
    boundaryCombine (singletonAuthority ⟨SourcePair.ofIds 10 10, .program⟩) []
      boundaryOne sharedInput = none := by
  apply (t3c_none_iff ..).2
  intro h
  rcases h.2 with (hm | hi) | hd
  · exact hm 1 (by decide) (by decide)
  · exact hi 10 (by decide) (by decide)
  · exact declaration_separates_ids _ _ _ _ hd boundarySourceOne boundarySourceOne
      (by decide) (by decide) rfl

def twoSourceInput : BoundaryInput boundaryRegistry :=
  { value := add boundaryTwo.value (singletonInput boundarySourceThree 23 [12] (by decide) (by decide)).value
    may := [1]
    insts := [10, 11, 12]
    may_sound := by
      intro s hs
      by_cases h₁ : s = boundarySourceTwo
      · simp [h₁, boundarySourceTwo]
      by_cases h₂ : s = boundarySourceThree
      · simp [h₂, boundarySourceThree]
      simp [boundaryTwo, singletonInput, add, addF, single, h₁, h₂, Rat.zero_add] at hs
    insts_sound := by
      intro s hs
      by_cases h₁ : s = boundarySourceTwo
      · simp [h₁, boundarySourceTwo]
      by_cases h₂ : s = boundarySourceThree
      · simp [h₂, boundarySourceThree]
      simp [boundaryTwo, singletonInput, add, addF, single, h₁, h₂, Rat.zero_add] at hs
    source_sound := by
      intro s hs
      by_cases h₁ : s = boundarySourceTwo
      · subst s
        decide
      by_cases h₂ : s = boundarySourceThree
      · subst s
        decide
      simp [boundaryTwo, singletonInput, add, addF, single, h₁, h₂, Rat.zero_add] at hs }

theorem W3_incomplete_coverage :
    boundaryCombine W3Authority [.enter 7] boundaryOne twoSourceInput = none := by
  apply (t3c_none_iff ..).2
  intro h
  rcases h.2 with (hm | hi) | hd
  · exact hm 1 (by decide) (by decide)
  · exact hi 10 (by decide) (by decide)
  · have hp := candidate_mem boundaryOne twoSourceInput boundarySourceOne boundarySourceThree
      (by decide) (by
        simp [twoSourceInput, boundaryTwo, singletonInput, add, addF, single,
          boundarySourceTwo, boundarySourceThree, Rat.zero_add])
    have hu := hd _ (List.mem_map_of_mem (f := bindAssertion W3Authority) hp)
    have hn : W3Authority (SourcePair.ofIds 10 12) = none := by decide
    have ha := hu.1
    change W3Authority (SourcePair.ofIds 10 12) = some _ at ha
    rw [hn] at ha
    contradiction

end Sounio.N26
