import N26FactorModel

namespace Sounio.N26

/-! A three-level extension of the exact-rational N-26 factor model.

The `Level` map describes how a group column is stored. A fold marks
the column hidden while retaining its registered coefficient. Dropping
that coefficient from a projected cross-covariance requires at most one
live carrier. Aggregation uses the same boundary admission test on the
complete lineage, including hidden columns. Labels are descriptive.
-/

inductive Level where
  | privateLevel
  | groupLevel (g : Nat)
  | global
deriving DecidableEq

structure ThreeLevelModel extends Model where
  level : Source → Level

structure CompactGroupValue where
  label : Nat
  group : Nat
  levels : Source → Level
  coeff : Finsupp Source Rat
  supported : ∀ s, coeff s ≠ 0 → levels s = .groupLevel group

structure PromotedSparse where
  label : Nat
  group : Nat
  levels : Source → Level
  support : List Source
  nodup : support.Nodup
  coeff : Source → Rat
  complete : ∀ s, coeff s ≠ 0 → s ∈ support

structure GroupColumn where
  levels : Source → Level
  group : Nat
  source : Source
  source_level : levels source = .groupLevel group

def PromotedSparse.toFinsupp (p : PromotedSparse) : Finsupp Source Rat :=
  { support := p.support
    nodup := p.nodup
    toFun := p.coeff
    support_complete := p.complete }

def zeroAt (f : Finsupp Source Rat) (s : Source) : Finsupp Source Rat :=
  { support := f.support
    nodup := f.nodup
    toFun := fun t => if t = s then 0 else f t
    support_complete := by
      intro t ht
      exact Classical.byContradiction (fun hmem =>
        let hc : f t = 0 := Classical.byContradiction (fun hne =>
          hmem (f.support_complete t hne))
        ht (by simp [hc])) }

theorem zeroAt_eq (f : Finsupp Source Rat) (s : Source) (h : f s = 0) :
    zeroAt f s = f := by
  apply Finsupp.ext
  · rfl
  · intro t
    by_cases ht : t = s
    · simpa [zeroAt, ht, h]
    · simp [zeroAt, ht]

def CompactGroupValue.toValue (c : CompactGroupValue) : FactoredValue :=
  { label := c.label
    center := 0
    coef := c.coeff
    hidden := fun _ => false }

def CompactGroupValue.promote (c : CompactGroupValue) : PromotedSparse :=
  { label := c.label
    group := c.group
    levels := c.levels
    support := c.coeff.support
    nodup := c.coeff.nodup
    coeff := c.coeff
    complete := c.coeff.support_complete }

def PromotedSparse.toValue (p : PromotedSparse) : FactoredValue :=
  { label := p.label
    center := 0
    coef := p.toFinsupp
    hidden := fun _ => false }

theorem promoted_toFinsupp_eq (c : CompactGroupValue) :
    c.promote.toFinsupp = c.coeff := by
  apply Finsupp.ext
  · rfl
  · intro s
    rfl

theorem G1_var (M : Model) (c : CompactGroupValue) :
    M.var c.toValue = M.var c.promote.toValue := by
  simp [CompactGroupValue.toValue, CompactGroupValue.promote,
    PromotedSparse.toValue, PromotedSparse.toFinsupp]

theorem G1_cov (M : Model) (c d : CompactGroupValue) :
    M.cov c.toValue d.toValue = M.cov c.promote.toValue d.promote.toValue := by
  simp [CompactGroupValue.toValue, CompactGroupValue.promote,
    PromotedSparse.toValue, PromotedSparse.toFinsupp]

def singletonSet (s : Source) : SourceSet :=
  { mem := fun t => if t = s then true else false
    elems := [s]
    elems_nodup := by simp
    complete := by intro t h; simp_all }

theorem inSet_singleton_iff (s t : Source) :
    inSet (singletonSet s) t ↔ t = s := by
  simp [inSet, singletonSet]

theorem rsum_singleton_mem (ss : List Source) (hnd : ss.Nodup)
    (s : Source) (hs : s ∈ ss) (f : Source → Rat) :
    rsum (fun t => if (singletonSet s).mem t then f t else 0) ss = f s := by
  induction ss with
  | nil => simp at hs
  | cons t ts ih =>
    have ⟨htsnot, htsnd⟩ := List.nodup_cons.mp hnd
    by_cases hts : t = s
    · subst t
      have hzeroEq : rsum (fun t => if t = s then f t else 0) ts = 0 := by
        have hzero' : rsum (fun t => if t = s then f t else 0) ts =
            rsum (fun _ => 0) ts := rsum_congr (by
          intro u hu
          have hus : u ≠ s := by
            intro hus
            exact htsnot (hus ▸ hu)
          simp [hus])
        rw [hzero']
        exact rsum_zero ts
      simp only [rsum]
      simp [singletonSet, hzeroEq, Rat.add_zero]
    · have hstail : s ∈ ts := by
        exact (List.mem_cons.mp hs).resolve_left (fun h => hts h.symm)
      have htail := ih htsnd hstail
      have htail' : rsum (fun t => if t = s then f t else 0) ts = f s := by
        simpa [singletonSet] using htail
      simp only [rsum]
      simp [singletonSet, hts, htail', Rat.zero_add]

def foldColumn (M : Model) (s : Source) (x : FactoredValue) : FactoredValue :=
  collapse M (singletonSet s) x

def GroupColumn.fold (c : GroupColumn) (M : Model) (x : FactoredValue) : FactoredValue :=
  foldColumn M c.source x

def moveUp (x : FactoredValue) : FactoredValue := x

def atMostOneOn (s : Source) (L : List FactoredValue) : Prop :=
  ∀ x ∈ L, ∀ y ∈ L, x ≠ y → x.coef s = 0 ∨ y.coef s = 0

-- This projection omits just the named column, even if the sparse storage
-- has other hidden columns. The full model continues to use all columns.
def projectedCov (M : Model) (s : Source) (x y : FactoredValue) : Rat :=
  rsum (fun t => if t = s then 0 else x.coef t * y.coef t) M.sources

def foldPreserves (M : Model) (s : Source) (L : List FactoredValue) : Prop :=
  ∀ x ∈ L, M.var (foldColumn M s x) = M.var x ∧
    ∀ y ∈ L, x ≠ y → projectedCov M s x y = M.cov x y

theorem cov_fold_singleton (M : Model) (s : Source) (x y : FactoredValue)
    (hs : s ∈ M.sources) :
    projectedCov M s x y = M.cov x y - x.coef s * y.coef s := by
  have hp := rsum_partition (singletonSet s) (fun t => x.coef t * y.coef t) M.sources
  rw [rsum_singleton_mem M.sources M.sources_nodup s hs] at hp
  have hp' : projectedCov M s x y + x.coef s * y.coef s = M.cov x y := by
    simpa [projectedCov, singletonSet, Model.cov] using hp
  rw [← hp', Rat.add_sub_cancel]

theorem G2_move_up (M : Model) (c : GroupColumn) (x y : FactoredValue) :
    M.var (moveUp x) = M.var x ∧
      M.cov (moveUp x) y = M.cov x y ∧
      M.cov y (moveUp x) = M.cov y x := by
  exact ⟨rfl, rfl, rfl⟩

theorem G2_fold_iff (M : Model) (c : GroupColumn) (L : List FactoredValue)
    (hc : c.source ∈ M.sources) :
    foldPreserves M c.source L ↔ atMostOneOn c.source L := by
  constructor
  · intro hp x hx y hy hxy
    have he := (hp x hx).2 y hy hxy
    rw [cov_fold_singleton M c.source x y hc, Rat.sub_eq_add_neg] at he
    have hz : -(x.coef c.source * y.coef c.source) = 0 :=
      Rat.add_left_cancel _ (he.trans (Rat.add_zero _).symm)
    exact Rat.mul_eq_zero.mp (by simpa using congrArg (fun q : Rat => -q) hz)
  · intro h x hx
    refine ⟨rfl, ?_⟩
    intro y hy hxy
    rw [cov_fold_singleton M c.source x y hc]
    rcases h x hx y hy hxy with hz | hz <;> simp [hz, Rat.sub_eq_add_neg, Rat.add_zero]

theorem G2_explicit_counterexample (c : GroupColumn) :
    ∃ (M : Model) (x y : FactoredValue),
      x.label ≠ y.label ∧ x.coef c.source ≠ 0 ∧ y.coef c.source ≠ 0 ∧
      projectedCov M c.source x y ≠ M.cov x y := by
  let M : Model := ⟨[c.source], by simp⟩
  let x : FactoredValue := { label := 1, center := 0, coef := single c.source 1 }
  let y : FactoredValue := { label := 2, center := 0, coef := single c.source 1 }
  refine ⟨M, x, y, by simp [x, y], ?_, ?_, ?_⟩
  · simp [x, single]
  · simp [y, single]
  · simp [projectedCov, Model.cov, M, x, y, single, rsum, Rat.add_zero]

theorem linearized_after_fold (M : Model) (c : GroupColumn)
    (x y : FactoredValue) (a b : Rat) :
    M.var (linearized a (foldColumn M c.source x) b (foldColumn M c.source y)) =
      M.var (linearized a x b y) := rfl

variable {registry : SourceRegistry}

def foldInput (M : Model) (c : GroupColumn) (x : BoundaryInput registry) :
    BoundaryInput registry :=
  { x with value := foldColumn M c.source x.value }

/-- Folded and open operands take the same admission path and produce the
    same aggregate. The aggregate's full lineage includes the folded column. -/
theorem G3_aggregation_after_close (M : Model) (c : GroupColumn)
    (A : Authority) (history : List ScopeEvent) (scope : ScopeBindings)
    (x y : BoundaryInput registry) :
    boundaryCombine A history scope (foldInput M c x) (foldInput M c y) =
      boundaryCombine A history scope x y := rfl

theorem G3_gated_aggregation_after_close (M : Model) (c : GroupColumn)
    (A : Authority) (history : List ScopeEvent) (scope : ScopeBindings)
    (x y : BoundaryInput registry) (v : FactoredValue)
    (h : boundaryCombine A history scope x y = some v) :
    boundaryCombine A history scope (foldInput M c x) (foldInput M c y) = some v ∧
      M.var v = M.var x.value + M.var y.value :=
  ⟨(G3_aggregation_after_close M c A history scope x y).trans h,
    boundary_model_var_sum A history scope M x y v h⟩

/-! W5: two patients, two samples, a global population factor, group-level
patient effects, and private sample noise. -/

def w5Global : Source := ⟨50, 0, .program⟩
def w5EtaOne : Source := ⟨51, 1, .instance⟩
def w5EtaTwo : Source := ⟨52, 2, .instance⟩

def w5Levels : Source → Level := fun s =>
  if s = w5Global then .global else
    if s = w5EtaOne then .groupLevel 1 else
      if s = w5EtaTwo then .groupLevel 2 else .privateLevel

def w5Private (id : Nat) : Source := ⟨id, id, .instance⟩

def w5Model : Model :=
  { sources := [w5Global, w5EtaOne, w5EtaTwo,
      w5Private 1001, w5Private 1002, w5Private 2001, w5Private 2002]
    sources_nodup := by decide }

def w5GroupedModel : ThreeLevelModel :=
  { toModel := w5Model
    level := w5Levels }

def w5ColumnOne : GroupColumn :=
  { levels := w5Levels
    group := 1
    source := w5EtaOne
    source_level := by simp [w5Levels, w5Global, w5EtaOne, w5EtaTwo] }

theorem W5_levels :
    w5GroupedModel.level w5Global = .global ∧
      w5GroupedModel.level w5EtaOne = .groupLevel 1 ∧
        w5GroupedModel.level w5EtaTwo = .groupLevel 2 := by
  simp [w5GroupedModel, w5Levels, w5Global, w5EtaOne, w5EtaTwo]

def w5Value (label privateId : Nat) (eta : Source) : FactoredValue :=
  { label := label
    center := 0
    coef := addF (addF (single w5Global 1) (single eta 1)) (single (w5Private privateId) 1) }

def w5P1S1 : FactoredValue := w5Value 101 1001 w5EtaOne
def w5P1S2 : FactoredValue := w5Value 102 1002 w5EtaOne
def w5P2S1 : FactoredValue := w5Value 201 2001 w5EtaTwo
def w5P2S2 : FactoredValue := w5Value 202 2002 w5EtaTwo

theorem w5_one_add_one : (1 : Rat) + 1 = 2 := by
  rw [Rat.add_def']
  rfl

theorem W5_within_patient_open :
    w5Model.cov w5P1S1 w5P1S2 = 2 ∧
      w5Model.cov w5P2S1 w5P2S2 = 2 := by decide +kernel

theorem W5_close_two_moves_up :
    moveUp w5P1S1 = w5P1S1 ∧ moveUp w5P1S2 = w5P1S2 ∧
      w5Model.cov (moveUp w5P1S1) (moveUp w5P1S2) =
        w5Model.cov w5P1S1 w5P1S2 := by
  exact ⟨rfl, rfl, rfl⟩

theorem W5_fold_one_exact :
    w5Model.var (w5ColumnOne.fold w5Model w5P1S1) =
      w5Model.var w5P1S1 := by
  exact collapse_var w5Model (singletonSet w5EtaOne) w5P1S1

def groupWitnessColumn : GroupColumn :=
  ⟨fun _ => .groupLevel 1, 1, boundarySourceOne, rfl⟩

theorem W5_group_fold_shared_refused :
    boundaryCombine W3Authority [.enter 7] W3Scope
      (foldInput boundaryModel groupWitnessColumn boundaryOne) (boundaryOne.relabel 42) = none :=
  boundary_shared_refused _ _ _ _ _ boundarySourceOne boundarySourceOne
    (by decide +kernel) (by decide +kernel) rfl

end Sounio.N26
