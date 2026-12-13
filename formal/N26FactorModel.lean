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
  -- Closing a column may hide it from the sparse view. Its coefficient
  -- and registered identity still participate in every uncertainty operation.
  hidden : Source → Bool := fun _ => false

structure Model where
  sources : List Source
  sources_nodup : sources.Nodup

def supportedOn (M : Model) (x : FactoredValue) : Prop :=
  ∀ s, x.coef s ≠ 0 → s ∈ M.sources

def Model.var (M : Model) (x : FactoredValue) : Rat :=
  rsum (fun s => sq (x.coef s)) M.sources

def Model.cov (M : Model) (x y : FactoredValue) : Rat :=
  rsum (fun s => x.coef s * y.coef s) M.sources

theorem cov_comm (M : Model) (x y : FactoredValue) : M.cov x y = M.cov y x :=
  rsum_congr (fun _ _ => Rat.mul_comm _ _)

theorem cov_self (M : Model) (x : FactoredValue) : M.cov x x = M.var x := by
  simp [Model.cov, Model.var, sq]

def add (x y : FactoredValue) : FactoredValue :=
  { center := x.center + y.center
    label := x.label + y.label + 1
    coef := addF x.coef y.coef }

def sub (x y : FactoredValue) : FactoredValue :=
  { center := x.center - y.center
    label := x.label + y.label + 1
    coef := subF x.coef y.coef }

def scale (q : Rat) (x : FactoredValue) : FactoredValue :=
  { center := q * x.center
    label := x.label + 1
    coef := scaleF q x.coef }

def linearized (pa : Rat) (x : FactoredValue) (pb : Rat) (y : FactoredValue) : FactoredValue :=
  { center := pa * x.center + pb * y.center
    label := x.label + y.label + 1
    coef := addF (scaleF pa x.coef) (scaleF pb y.coef) }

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
    the ordered `(i,j)` sum over registered noise identities. -/
theorem t1_linear_propagation (M : Model) (a b : Rat)
    (x y : FactoredValue) :
    M.var (linearized a x b y) =
      sq a * M.cov x x + a * b * M.cov x y +
      b * a * M.cov y x + sq b * M.cov y y := by
  exact rsum_sq_linear M a b x.coef y.coef

theorem sub_self_coef (x : FactoredValue) (s : Source) : (sub x x).coef s = 0 := by
  simp [sub, subF, Rat.sub_self]

theorem t1_sub_self (M : Model) (x : FactoredValue) :
    M.var (sub x x) = 0 ∧ ∀ s, (sub x x).coef s = 0 := by
  constructor
  · simp only [Model.var, sub_self_coef, sq, Rat.zero_mul, rsum_zero]
  · exact sub_self_coef x

structure SourceSet where
  mem : Source → Bool
  elems : List Source
  elems_nodup : elems.Nodup
  complete : ∀ s, mem s = true → s ∈ elems

def inSet (P : SourceSet) (s : Source) : Prop := P.mem s = true

def collapse (_M : Model) (P : SourceSet) (x : FactoredValue) : FactoredValue :=
  { x with hidden := fun s => x.hidden s || P.mem s }

def FactoredValue.visibleCoeff (x : FactoredValue) (s : Source) : Rat :=
  if x.hidden s then 0 else x.coef s

theorem collapse_lineage (M : Model) (P : SourceSet) (x : FactoredValue) :
    (collapse M P x).coef = x.coef := rfl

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
    M.var (collapse M P x) = M.var x := rfl

theorem collapse_cov (M : Model) (P : SourceSet) (x y : FactoredValue) :
    M.cov (collapse M P x) y = M.cov x y ∧
    M.cov y (collapse M P x) = M.cov y x := ⟨rfl, rfl⟩

theorem t2_exact_collapse (M : Model) (P : SourceSet)
    (L : List FactoredValue) (x : FactoredValue) :
    M.var (collapse M P x) = M.var x ∧
      (∀ y ∈ L, M.cov (collapse M P x) y = M.cov x y) ∧
      (∀ y ∈ L, M.cov y (collapse M P x) = M.cov y x) :=
  ⟨rfl, fun _ _ => rfl, fun _ _ => rfl⟩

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

instance (a b : List Nat) : Decidable (sitesDisjoint a b) :=
  inferInstanceAs (Decidable (∀ n ∈ a, n ∉ b))

def siteSupported (x : FactoredValue) (may : List Nat) : Prop :=
  ∀ s, x.coef s ≠ 0 → s.site ∈ may

def instSupported (x : FactoredValue) (insts : List Nat) : Prop :=
  ∀ s, x.coef s ≠ 0 → s.id ∈ insts

theorem cov_zero_of_no_shared_source (M : Model) (x y : FactoredValue)
    (h : ∀ s, x.coef s ≠ 0 → y.coef s = 0) : M.cov x y = 0 := by
  unfold Model.cov
  rw [← rsum_zero M.sources]
  apply rsum_congr
  intro s _
  by_cases hx : x.coef s = 0
  · simp [hx]
  · simp [h s hx]

theorem t3a_may_disjoint (x y : FactoredValue)
    (mayX mayY : List Nat) (hx : siteSupported x mayX)
    (hy : siteSupported y mayY) (hd : sitesDisjoint mayX mayY) :
    ∀ s, x.coef s ≠ 0 → y.coef s = 0 := by
  intro s hs
  exact Classical.byContradiction (fun hys => hd s.site (hx s hs) (hy s hys))

theorem t3b_runtime_disjoint (x y : FactoredValue)
    (instX instY : List Nat) (hx : instSupported x instX)
    (hy : instSupported y instY) (hd : sitesDisjoint instX instY) :
    ∀ s t, x.coef s ≠ 0 → y.coef t ≠ 0 → s.id ≠ t.id := by
  intro s t hs ht e
  exact hd s.id (hx s hs) (e ▸ hy t ht)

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
deriving DecidableEq, Repr

inductive ScopeEvent where
  | enter (id : Nat)
  | close (id : Nat)
deriving DecidableEq, Repr

-- Histories put the most recent event first. Source.scope describes storage
-- and collapse. AssertionScope describes the lifetime of evidence about
-- source IDs. The same registered source may be used with different evidence
-- lifetimes. Program scope applies within the trusted program being checked.
def ScopeOpen (history : List ScopeEvent) : AssertionScope → Prop
  | .program => True
  | .closing id => .enter id ∈ history ∧ .close id ∉ history

instance (history : List ScopeEvent) (scope : AssertionScope) : Decidable (ScopeOpen history scope) :=
  match scope with
  | .program => inferInstanceAs (Decidable True)
  | .closing id => inferInstanceAs (Decidable (.enter id ∈ history ∧ .close id ∉ history))

def EventAllowed (past : List ScopeEvent) : ScopeEvent → Prop
  | .enter id => .enter id ∉ past
  | .close id => ScopeOpen past (.closing id)

instance (past : List ScopeEvent) (e : ScopeEvent) : Decidable (EventAllowed past e) :=
  match e with
  | .enter id => inferInstanceAs (Decidable (.enter id ∉ past))
  | .close id => inferInstanceAs (Decidable (ScopeOpen past (.closing id)))

def HistoryWF : List ScopeEvent → Prop
  | [] => True
  | e :: past => HistoryWF past ∧ EventAllowed past e

instance historyDecidable (history : List ScopeEvent) : Decidable (HistoryWF history) :=
  match history with
  | [] => inferInstanceAs (Decidable True)
  | e :: past =>
    letI := historyDecidable past
    inferInstanceAs (Decidable (HistoryWF past ∧ EventAllowed past e))

theorem history_cons_wf (e : ScopeEvent) (past : List ScopeEvent) :
    HistoryWF (e :: past) ↔ HistoryWF past ∧ EventAllowed past e := Iff.rfl

theorem history_close_requires_enter (past : List ScopeEvent) (id : Nat)
    (h : HistoryWF (.close id :: past)) : .enter id ∈ past := h.2.1

theorem history_enter_is_fresh (past : List ScopeEvent) (id : Nat)
    (h : HistoryWF (.enter id :: past)) : .enter id ∉ past := h.2

structure SourcePair where
  lo : Nat
  hi : Nat
  ordered : lo ≤ hi
deriving DecidableEq, Repr

def SourcePair.ofIds (a b : Nat) : SourcePair :=
  ⟨min a b, max a b, Nat.le_trans (Nat.min_le_left a b) (Nat.le_max_left a b)⟩

theorem history_closed_was_entered (past : List ScopeEvent) (id : Nat)
    (h : HistoryWF past) (hc : .close id ∈ past) : .enter id ∈ past := by
  induction past with
  | nil => simp at hc
  | cons e past ih =>
    rcases List.mem_cons.mp hc with rfl | hp
    · exact List.mem_cons_of_mem _ h.2.1
    · exact List.mem_cons_of_mem _ (ih h.1 hp)

theorem history_reentry_refused (past : List ScopeEvent) (id : Nat)
    (hc : .close id ∈ past) : ¬ HistoryWF (.enter id :: past) :=
  fun h => h.2 (history_closed_was_entered past id h.1 hc)

theorem SourcePair.ofIds_comm (a b : Nat) : ofIds a b = ofIds b a := by
  unfold ofIds
  simp [Nat.min_comm a b, Nat.max_comm a b]

theorem SourcePair.ofIds_strict (a b : Nat) :
    (ofIds a b).lo < (ofIds a b).hi ↔ a ≠ b := by
  by_cases h : a ≤ b
  · simp only [ofIds, Nat.min_eq_left h, Nat.max_eq_right h]
    omega
  · have h' : b ≤ a := by omega
    simp only [ofIds, Nat.min_eq_right h', Nat.max_eq_left h']
    omega

structure Assertion where
  pair : SourcePair
  scope : AssertionScope
deriving DecidableEq, Repr

abbrev Authority := List Assertion
abbrev ScopeBindings := SourcePair → AssertionScope

def authorised (A : Authority) (a : Assertion) : Prop := a ∈ A

instance (A : Authority) (a : Assertion) : Decidable (authorised A a) :=
  inferInstanceAs (Decidable (a ∈ A))

def Assertion.usable (A : Authority) (history : List ScopeEvent) (a : Assertion) : Prop :=
  authorised A a ∧ ScopeOpen history a.scope

instance (A : Authority) (history : List ScopeEvent) (a : Assertion) :
    Decidable (a.usable A history) :=
  inferInstanceAs (Decidable (authorised A a ∧ ScopeOpen history a.scope))

theorem assertion_outside_scope (A : Authority) (history : List ScopeEvent)
    (a : Assertion) (h : ¬ ScopeOpen history a.scope) : ¬ a.usable A history :=
  fun hu => h hu.2

theorem assertion_after_close (A : Authority) (history later : List ScopeEvent)
    (a : Assertion) (id : Nat) (ha : a.scope = .closing id)
    (hc : .close id ∈ history) : ¬ a.usable A (later ++ history) := by
  apply assertion_outside_scope
  rw [ha]
  exact fun h => h.2 (List.mem_append_right later hc)

def BoundaryInput.activeSources (x : BoundaryInput registry) : List Source :=
  x.value.coef.support.filter fun s => x.value.coef s ≠ 0

theorem BoundaryInput.mem_activeSources (x : BoundaryInput registry) (s : Source) :
    s ∈ x.activeSources ↔ x.value.coef s ≠ 0 := by
  simp only [BoundaryInput.activeSources, List.mem_filter, decide_eq_true_eq]
  exact ⟨And.right, fun h => ⟨x.value.coef.support_complete s h, h⟩⟩

def candidatePairs (x y : BoundaryInput registry) : List SourcePair :=
  dedup (x.activeSources.flatMap fun s =>
    y.activeSources.map fun t => SourcePair.ofIds s.id t.id)

theorem candidate_mem (x y : BoundaryInput registry) (s t : Source)
    (hx : x.value.coef s ≠ 0) (hy : y.value.coef t ≠ 0) :
    SourcePair.ofIds s.id t.id ∈ candidatePairs x y :=
  (mem_dedup _ _).2 (List.mem_flatMap.mpr ⟨s, (x.mem_activeSources s).2 hx,
    List.mem_map.mpr ⟨t, (y.mem_activeSources t).2 hy, rfl⟩⟩)

theorem candidate_mem_iff (x y : BoundaryInput registry) (p : SourcePair) :
    p ∈ candidatePairs x y ↔ ∃ s t : Source,
      x.value.coef s ≠ 0 ∧ y.value.coef t ≠ 0 ∧ SourcePair.ofIds s.id t.id = p := by
  simp only [candidatePairs, mem_dedup, List.mem_flatMap, List.mem_map,
    BoundaryInput.mem_activeSources]
  constructor
  · rintro ⟨s, hs, t, ht, rfl⟩
    exact ⟨s, t, hs, ht, rfl⟩
  · rintro ⟨s, t, hs, ht, rfl⟩
    exact ⟨s, hs, t, ht, rfl⟩

-- The program refers to a particular lifetime for each unordered pair.
-- Authorising another lifetime for that pair cannot replace the named one.
def requiredAssertions (scope : ScopeBindings) (x y : BoundaryInput registry) : List Assertion :=
  (candidatePairs x y).map fun p => ⟨p, scope p⟩

def declared (A : Authority) (history : List ScopeEvent) (scope : ScopeBindings)
    (x y : BoundaryInput registry) : Prop :=
  ∀ a ∈ requiredAssertions scope x y, a.usable A history

instance (A : Authority) (history : List ScopeEvent) (scope : ScopeBindings)
    (x y : BoundaryInput registry) : Decidable (declared A history scope x y) :=
  inferInstanceAs (Decidable (∀ a ∈ requiredAssertions scope x y, a.usable A history))

def SourceSeparated (x y : BoundaryInput registry) : Prop :=
  ∀ p ∈ candidatePairs x y, p.lo < p.hi

instance (x y : BoundaryInput registry) : Decidable (SourceSeparated x y) :=
  inferInstanceAs (Decidable (∀ p ∈ candidatePairs x y, p.lo < p.hi))

theorem sourceSeparated_iff (x y : BoundaryInput registry) :
    SourceSeparated x y ↔ ∀ s t : Source,
      x.value.coef s ≠ 0 → y.value.coef t ≠ 0 → s.id ≠ t.id := by
  constructor
  · intro h s t hs ht
    exact (SourcePair.ofIds_strict _ _).mp (h _ (candidate_mem x y s t hs ht))
  · intro h p hp
    obtain ⟨s, t, hs, ht, rfl⟩ := (candidate_mem_iff x y p).mp hp
    exact (SourcePair.ofIds_strict _ _).mpr (h s t hs ht)

-- Both operands must carry active uncertainty. The boundary has no vacuous
-- declaration rule for exact operands. Labels are descriptive metadata.
def BoundaryShape (history : List ScopeEvent) (x y : BoundaryInput registry) : Prop :=
  HistoryWF history ∧ x.activeSources ≠ [] ∧ y.activeSources ≠ [] ∧ SourceSeparated x y

instance (history : List ScopeEvent) (x y : BoundaryInput registry) :
    Decidable (BoundaryShape history x y) :=
  inferInstanceAs (Decidable (HistoryWF history ∧ x.activeSources ≠ [] ∧
    y.activeSources ≠ [] ∧ SourceSeparated x y))

def Admission (A : Authority) (history : List ScopeEvent) (scope : ScopeBindings)
    (x y : BoundaryInput registry) : Prop :=
  BoundaryShape history x y ∧ declared A history scope x y

instance (A : Authority) (history : List ScopeEvent) (scope : ScopeBindings)
    (x y : BoundaryInput registry) : Decidable (Admission A history scope x y) :=
  inferInstanceAs (Decidable (BoundaryShape history x y ∧ declared A history scope x y))

def boundaryCombine (A : Authority) (history : List ScopeEvent) (scope : ScopeBindings)
    (x y : BoundaryInput registry) : Option FactoredValue :=
  if Admission A history scope x y then some (add x.value y.value) else none

theorem t3c_none_iff (A : Authority) (history : List ScopeEvent) (scope : ScopeBindings)
    (x y : BoundaryInput registry) :
    boundaryCombine A history scope x y = none ↔
      ¬ BoundaryShape history x y ∨ ¬ declared A history scope x y := by
  by_cases h : Admission A history scope x y
  · rw [boundaryCombine, if_pos h]
    simp [h.1, h.2]
  · rw [boundaryCombine, if_neg h]
    simp only [true_iff]
    by_cases hs : BoundaryShape history x y
    · exact Or.inr fun hd => h ⟨hs, hd⟩
    · exact Or.inl hs

theorem t3c_acceptance (A : Authority) (history : List ScopeEvent) (scope : ScopeBindings)
    (x y : BoundaryInput registry) (v : FactoredValue) :
    boundaryCombine A history scope x y = some v ↔
      Admission A history scope x y ∧ v = add x.value y.value := by
  by_cases h : Admission A history scope x y <;> simp [boundaryCombine, h, eq_comm]

theorem boundary_shared_refused (A : Authority) (history : List ScopeEvent) (scope : ScopeBindings)
    (x y : BoundaryInput registry) (s t : Source)
    (hx : x.value.coef s ≠ 0) (hy : y.value.coef t ≠ 0) (he : s.id = t.id) :
    boundaryCombine A history scope x y = none := by
  apply (t3c_none_iff ..).2
  exact Or.inl (fun h => (sourceSeparated_iff x y).1 h.2.2.2 s t hx hy he)

theorem boundary_self_refused (A : Authority) (history : List ScopeEvent) (scope : ScopeBindings)
    (x : BoundaryInput registry) : boundaryCombine A history scope x x = none := by
  cases hx : x.activeSources with
  | nil => exact (t3c_none_iff ..).2 (Or.inl fun h => h.2.1 hx)
  | cons s ss =>
    have hs := (x.mem_activeSources s).1 (by simp [hx])
    exact boundary_shared_refused A history scope x x s s hs hs rfl

def BoundaryInput.relabel (x : BoundaryInput registry) (label : Nat) : BoundaryInput registry :=
  { x with value := { x.value with label } }

theorem boundary_label_invariant (A : Authority) (history : List ScopeEvent) (scope : ScopeBindings)
    (x y : BoundaryInput registry) (lx ly : Nat) :
    Admission A history scope (x.relabel lx) (y.relabel ly) ↔
      Admission A history scope x y := Iff.rfl

theorem add_coef_origin (x y : FactoredValue) (s : Source) (h : (add x y).coef s ≠ 0) :
    x.coef s ≠ 0 ∨ y.coef s ≠ 0 := by
  by_cases hx : x.coef s = 0
  · exact Or.inr fun hy => h (by simp [add, addF, hx, hy, Rat.zero_add])
  · exact Or.inl hx

def BoundaryInput.combine (x y : BoundaryInput registry) : BoundaryInput registry :=
  { value := add x.value y.value
    may := x.may ++ y.may
    insts := x.insts ++ y.insts
    may_sound := by
      intro s hs
      rcases add_coef_origin _ _ s hs with hx | hy
      · exact List.mem_append_left _ (x.may_sound s hx)
      · exact List.mem_append_right _ (y.may_sound s hy)
    insts_sound := by
      intro s hs
      rcases add_coef_origin _ _ s hs with hx | hy
      · exact List.mem_append_left _ (x.insts_sound s hx)
      · exact List.mem_append_right _ (y.insts_sound s hy)
    source_sound := by
      intro s hs
      rcases add_coef_origin _ _ s hs with hx | hy
      · exact x.source_sound s hx
      · exact y.source_sound s hy }

theorem boundary_model_cov_zero (M : Model) (x y : BoundaryInput registry)
    (h : SourceSeparated x y) : M.cov x.value y.value = 0 :=
  cov_zero_of_no_shared_source M _ _ (fun s hx =>
    Classical.byContradiction fun hy => (sourceSeparated_iff x y).1 h s s hx hy rfl)

-- True cross moments include every source, including private and hidden
-- components. The model's diagonal covariance uses unit source variances.
abbrev SourceMoments := Nat → Nat → Rat

def Assertion.holds (C : SourceMoments) (a : Assertion) : Prop :=
  C a.pair.lo a.pair.hi = 0 ∧ C a.pair.hi a.pair.lo = 0

def trueCrossCov (C : SourceMoments) (M : Model) (x y : FactoredValue) : Rat :=
  rsum (fun s => rsum (fun t => x.coef s * y.coef t * C s.id t.id) M.sources) M.sources

def trueVar (C : SourceMoments) (M : Model) (x : FactoredValue) : Rat :=
  trueCrossCov C M x x

theorem trueCrossCov_add_left (C : SourceMoments) (M : Model) (x y z : FactoredValue) :
    trueCrossCov C M (add x y) z = trueCrossCov C M x z + trueCrossCov C M y z := by
  unfold trueCrossCov
  rw [← rsum_add]
  apply rsum_congr
  intro s _
  rw [← rsum_add]
  apply rsum_congr
  intro t _
  simp [add, addF, Rat.add_mul]

theorem trueCrossCov_add_right (C : SourceMoments) (M : Model) (x y z : FactoredValue) :
    trueCrossCov C M x (add y z) = trueCrossCov C M x y + trueCrossCov C M x z := by
  unfold trueCrossCov
  rw [← rsum_add]
  apply rsum_congr
  intro s _
  rw [← rsum_add]
  apply rsum_congr
  intro t _
  simp [add, addF, Rat.mul_add, Rat.add_mul]

theorem trueCrossCov_zero (C : SourceMoments) (M : Model) (x y : FactoredValue)
    (h : ∀ s t : Source, x.coef s ≠ 0 → y.coef t ≠ 0 → C s.id t.id = 0) :
    trueCrossCov C M x y = 0 := by
  unfold trueCrossCov
  rw [← rsum_zero M.sources]
  apply rsum_congr
  intro s _
  rw [← rsum_zero M.sources]
  apply rsum_congr
  intro t _
  by_cases hs : x.coef s = 0
  · simp [hs]
  by_cases ht : y.coef t = 0
  · simp [ht]
  simp [h s t hs ht]

def AssertionWorld (A : Authority) (history : List ScopeEvent) (C : SourceMoments) : Prop :=
  ∀ a : Assertion, a.usable A history → a.holds C

theorem declared_cross_moments (A : Authority) (history : List ScopeEvent)
    (scope : ScopeBindings) (x y : BoundaryInput registry) (C : SourceMoments)
    (hd : declared A history scope x y) (world : AssertionWorld A history C)
    (s t : Source) (hs : x.value.coef s ≠ 0) (ht : y.value.coef t ≠ 0) :
    C s.id t.id = 0 ∧ C t.id s.id = 0 := by
  let p := SourcePair.ofIds s.id t.id
  have hp : (⟨p, scope p⟩ : Assertion) ∈ requiredAssertions scope x y :=
    List.mem_map_of_mem (f := fun p => Assertion.mk p (scope p)) (candidate_mem x y s t hs ht)
  have hh := world _ (hd _ hp)
  by_cases hle : s.id ≤ t.id
  · simpa [Assertion.holds, p, SourcePair.ofIds, Nat.min_eq_left hle,
      Nat.max_eq_right hle] using hh
  · have hge := Nat.le_of_lt (Nat.lt_of_not_ge hle)
    simpa [Assertion.holds, p, SourcePair.ofIds, Nat.min_eq_right hge,
      Nat.max_eq_left hge, and_comm] using hh

theorem boundary_cov_sound (A : Authority) (history : List ScopeEvent) (scope : ScopeBindings)
    (M : Model) (x y : BoundaryInput registry) (v : FactoredValue) (C : SourceMoments)
    (h : boundaryCombine A history scope x y = some v)
    (hx : supportedOn M x.value) (hy : supportedOn M y.value)
    (world : AssertionWorld A history C) :
    M.cov x.value y.value = trueCrossCov C M x.value y.value ∧ supportedOn M v := by
  obtain ⟨ha, rfl⟩ := (t3c_acceptance ..).1 h
  refine ⟨?_, ?_⟩
  · rw [boundary_model_cov_zero M x y ha.1.2.2.2]
    exact (trueCrossCov_zero C M _ _ (fun s t hs ht =>
      (declared_cross_moments A history scope x y C ha.2 world s t hs ht).1)).symm
  · intro s hs
    rcases add_coef_origin _ _ s hs with hs | hs
    · exact hx s hs
    · exact hy s hs

theorem boundary_var_sound (A : Authority) (history : List ScopeEvent) (scope : ScopeBindings)
    (M : Model) (x y : BoundaryInput registry) (v : FactoredValue) (C : SourceMoments)
    (h : boundaryCombine A history scope x y = some v)
    (hx : supportedOn M x.value) (hy : supportedOn M y.value)
    (world : AssertionWorld A history C) :
    trueVar C M v = trueVar C M x.value + trueVar C M y.value ∧ supportedOn M v := by
  have hsupport := (boundary_cov_sound A history scope M x y v C h hx hy world).2
  obtain ⟨ha, rfl⟩ := (t3c_acceptance ..).1 h
  refine ⟨?_, hsupport⟩
  unfold trueVar
  rw [trueCrossCov_add_left, trueCrossCov_add_right, trueCrossCov_add_right]
  rw [trueCrossCov_zero C M x.value y.value (fun s t hs ht =>
        (declared_cross_moments A history scope x y C ha.2 world s t hs ht).1),
      trueCrossCov_zero C M y.value x.value (fun t s ht hs =>
        (declared_cross_moments A history scope x y C ha.2 world s t hs ht).2),
      Rat.add_zero, Rat.zero_add]

theorem boundary_model_var_sum (A : Authority) (history : List ScopeEvent) (scope : ScopeBindings)
    (M : Model) (x y : BoundaryInput registry) (v : FactoredValue)
    (h : boundaryCombine A history scope x y = some v) :
    M.var v = M.var x.value + M.var y.value := by
  obtain ⟨ha, rfl⟩ := (t3c_acceptance ..).1 h
  have hx := boundary_model_cov_zero M x y ha.1.2.2.2
  have hy := cov_comm M y.value x.value
  have he : M.var (add x.value y.value) = M.var (linearized 1 x.value 1 y.value) := by
    apply rsum_congr
    intro s _
    simp [add, linearized, addF, scaleF, Rat.one_mul]
  rw [he, t1_linear_propagation M 1 1, hy, hx]
  simp [cov_self, sq, Rat.one_mul, Rat.mul_one, Rat.zero_add, Rat.add_zero]

theorem boundary_model_var_agrees (A : Authority) (history : List ScopeEvent) (scope : ScopeBindings)
    (M : Model) (x y : BoundaryInput registry) (v : FactoredValue) (C : SourceMoments)
    (h : boundaryCombine A history scope x y = some v)
    (hx : supportedOn M x.value) (hy : supportedOn M y.value)
    (world : AssertionWorld A history C)
    (mx : M.var x.value = trueVar C M x.value) (my : M.var y.value = trueVar C M y.value) :
    M.var v = trueVar C M v := by
  rw [boundary_model_var_sum A history scope M x y v h,
    (boundary_var_sound A history scope M x y v C h hx hy world).1, mx, my]

def programSource : Source := ⟨0, 0, .program⟩
def etaOneSource : Source := ⟨1, 1, .instance⟩
def etaTwoSource : Source := ⟨2, 2, .instance⟩

def tacPrivate (id : Nat) : Source := ⟨id + 10, id, .instance⟩

def tacModel : Model :=
  { sources := [programSource, etaOneSource, etaTwoSource, tacPrivate 1, tacPrivate 2]
    sources_nodup := by decide +kernel }

def fPop : FactoredValue :=
  { label := 10, center := 10, coef := single programSource 1 }

def etaOne : FactoredValue :=
  { label := 11, center := 0, coef := addF (single etaOneSource 1) (single (tacPrivate etaOneSource.id) 1) }

def etaTwo : FactoredValue :=
  { label := 12, center := 0, coef := addF (single etaTwoSource 1) (single (tacPrivate etaTwoSource.id) 1) }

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
    tacModel.cov tacPatientOne tacPatientTwo = 1 := by decide +kernel

theorem W2_collapse_one :
    tacModel.cov (collapse tacModel etaOneSet tacPatientOne) tacPatientTwo =
      tacModel.cov tacPatientOne tacPatientTwo := rfl

theorem W2_collapse_two :
    tacModel.cov tacPatientOne (collapse tacModel etaTwoSet tacPatientTwo) =
      tacModel.cov tacPatientOne tacPatientTwo := rfl

def boundarySourceOne : Source := ⟨10, 1, .instance⟩
def boundarySourceTwo : Source := ⟨11, 1, .instance⟩
def boundarySourceThree : Source := ⟨12, 1, .instance⟩

def boundaryRegistry : SourceRegistry
  | 10 => some boundarySourceOne
  | 11 => some boundarySourceTwo
  | 12 => some boundarySourceThree
  | _ => none

def singletonInput (s : Source) (label : Nat) (weight : Rat)
    (hs : boundaryRegistry s.id = some s) : BoundaryInput boundaryRegistry :=
  { value := ⟨label, 0, single s weight, fun _ => false⟩
    may := [s.site]
    insts := [s.id]
    may_sound := by
      intro t ht
      by_cases he : t = s
      · simp [he]
      · simp [single, he] at ht
    insts_sound := by
      intro t ht
      by_cases he : t = s
      · simp [he]
      · simp [single, he] at ht
    source_sound := by
      intro t ht
      by_cases he : t = s
      · simpa [he] using hs
      · simp [single, he] at ht }

def boundaryOne : BoundaryInput boundaryRegistry := singletonInput boundarySourceOne 21 1 (by decide +kernel)
def boundaryTwo : BoundaryInput boundaryRegistry := singletonInput boundarySourceTwo 22 1 (by decide +kernel)
def boundaryThree : BoundaryInput boundaryRegistry := singletonInput boundarySourceThree 23 1 (by decide +kernel)

def W3Pair : SourcePair := SourcePair.ofIds 10 11
def W3Scope : ScopeBindings := fun _ => .closing 7
def W3Assertion : Assertion := ⟨W3Pair, .closing 7⟩
def W3Authority : Authority := [W3Assertion]
def W3Output : FactoredValue := add boundaryOne.value boundaryTwo.value

theorem W3_candidates : candidatePairs boundaryOne boundaryTwo = [W3Pair] := by decide +kernel
theorem W3_refused : boundaryCombine [] [.enter 7] W3Scope boundaryOne boundaryTwo = none := by
  exact (t3c_none_iff ..).2 (Or.inr (by decide +kernel))

theorem W3_asserted :
    boundaryCombine W3Authority [.enter 7] W3Scope boundaryOne boundaryTwo = some W3Output :=
  (t3c_acceptance ..).2 ⟨by decide +kernel, rfl⟩

theorem W3_outside_scope :
    boundaryCombine W3Authority [.enter 8] W3Scope boundaryOne boundaryTwo = none :=
  (t3c_none_iff ..).2 (Or.inr (by decide +kernel))

theorem W3_after_close :
    boundaryCombine W3Authority [.enter 7, .close 7, .enter 7] W3Scope boundaryOne boundaryTwo = none :=
  (t3c_none_iff ..).2 (Or.inl (by decide +kernel))

theorem W3_runtime_ids :
    sitesDisjoint boundaryOne.insts boundaryTwo.insts ∧
    boundaryCombine [] [.enter 7] W3Scope boundaryOne boundaryTwo = none ∧
    boundaryCombine W3Authority [.enter 7] W3Scope boundaryOne boundaryTwo = some W3Output :=
  ⟨by decide +kernel, W3_refused, W3_asserted⟩

theorem W3_equal_labels :
    Admission W3Authority [.enter 7] W3Scope boundaryOne (boundaryTwo.relabel 21) :=
  (boundary_label_invariant W3Authority [.enter 7] W3Scope boundaryOne boundaryTwo 21 21).2 (by decide +kernel)

theorem W3_shared_source :
    boundaryCombine [⟨SourcePair.ofIds 10 10, .program⟩] [] (fun _ => .program)
      boundaryOne (boundaryOne.relabel 23) = none :=
  boundary_shared_refused _ _ _ _ _ boundarySourceOne boundarySourceOne (by decide +kernel) (by decide +kernel) rfl

theorem W3_empty_refused :
    boundaryCombine W3Authority [.enter 7] W3Scope boundaryOne
      (singletonInput boundarySourceTwo 22 0 (by decide +kernel)) = none :=
  (t3c_none_iff ..).2 (Or.inl (by decide +kernel))

theorem W3_incomplete_coverage :
    boundaryCombine W3Authority [.enter 7] W3Scope boundaryOne (boundaryTwo.combine boundaryThree) = none :=
  (t3c_none_iff ..).2 (Or.inr (by decide +kernel))

def boundaryModel : Model :=
  ⟨[boundarySourceOne, boundarySourceTwo], by decide +kernel⟩

theorem W3_private_scale :
    let twice := singletonInput boundarySourceOne 22 2 (by decide +kernel)
    twice.value.coef = (scale 2 boundaryOne.value).coef ∧
    boundaryModel.var (add boundaryOne.value twice.value) = 9 ∧
    boundaryCombine W3Authority [.enter 7] W3Scope boundaryOne twice = none := by
  dsimp only
  refine ⟨?_, by decide +kernel, ?_⟩
  · apply Finsupp.ext
    · rfl
    · intro s
      by_cases h : s = boundarySourceOne <;>
        simp [scale, scaleF, boundaryOne, singletonInput, single, h, Rat.mul_one, Rat.mul_zero]
  · exact boundary_shared_refused _ _ _ _ _ boundarySourceOne boundarySourceOne
      (by decide +kernel) (by decide +kernel) rfl

theorem W3_false_assertion :
    let C : SourceMoments := fun _ _ => 1
    boundaryCombine W3Authority [.enter 7] W3Scope boundaryOne boundaryTwo = some W3Output ∧
      ¬ AssertionWorld W3Authority [.enter 7] C ∧
      boundaryModel.cov boundaryOne.value boundaryTwo.value ≠
        trueCrossCov C boundaryModel boundaryOne.value boundaryTwo.value ∧
      trueVar C boundaryModel W3Output ≠
        trueVar C boundaryModel boundaryOne.value + trueVar C boundaryModel boundaryTwo.value := by
  refine ⟨W3_asserted, ?_, by decide +kernel, by decide +kernel⟩
  intro h
  have he := (h W3Assertion (by decide +kernel)).1
  exact (by decide +kernel : (1 : Rat) ≠ 0) he

end Sounio.N26
