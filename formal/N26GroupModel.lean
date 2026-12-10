import N26FactorModel

namespace Sounio.N26

/-! A three-level extension of the exact-rational N-26 factor model.

The `Level` function is deliberately external to `Source`: the already proved
factor model remains unchanged, while a grouped client can attach private,
group, and global provenance to the same source universe.

`GroupColumn` deliberately models one source per group column. A group with
several sources, such as `eta_CL` and `eta_V`, is represented by several
columns over the same model rather than by collapsing those sources into one
column.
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
    priv := 0
    priv_nonneg := by decide }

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
    priv := 0
    priv_nonneg := by decide }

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
  ∀ x, x ∈ L → ∀ y, y ∈ L → x.label ≠ y.label →
    x.coef s = 0 ∨ y.coef s = 0

def distinctLabels (L : List FactoredValue) : Prop :=
  ∀ x, x ∈ L → ∀ y, y ∈ L → x ≠ y → x.label ≠ y.label

def foldPreserves (M : Model) (s : Source) (L : List FactoredValue) : Prop :=
  ∀ x, x ∈ L →
    M.var (foldColumn M s x) = M.var x ∧
      ∀ y, y ∈ L → x.label ≠ y.label →
        M.cov (foldColumn M s x) y = M.cov x y ∧
          M.cov y (foldColumn M s x) = M.cov y x

theorem cov_comm_of_ne (M : Model) (x y : FactoredValue)
    (hxy : x.label ≠ y.label) : M.cov x y = M.cov y x := by
  simp only [Model.cov, hxy, Ne.symm hxy, if_false]
  rw [rsum_congr (by
    intro s hs
    exact Rat.mul_comm (x.coef s) (y.coef s))]

theorem cov_fold_of_zero (M : Model) (s : Source) (x y : FactoredValue)
    (hxzero : ∀ t, inSet (singletonSet s) t → x.coef t = 0) :
    M.cov (foldColumn M s x) y = M.cov x y ∧
      M.cov y (foldColumn M s x) = M.cov y x := by
  have hcoef : ∀ t, (foldColumn M s x).coef t = x.coef t := by
    intro t
    by_cases ht : t = s
    · have hs0 : x.coef s = 0 := hxzero s (by simp [inSet, singletonSet])
      simpa [foldColumn, collapse, singletonSet, ht] using hs0.symm
    · simp [foldColumn, collapse, singletonSet, ht]
  have hpriv : (foldColumn M s x).priv = x.priv := by
    have hsum : rsum
        (fun t => if (singletonSet s).mem t then sq (x.coef t) else 0) M.sources = 0 := by
      calc
        rsum (fun t => if (singletonSet s).mem t then sq (x.coef t) else 0) M.sources =
            rsum (fun _ => 0) M.sources := rsum_congr (by
              intro t ht
              by_cases hts : (singletonSet s).mem t = true
              · simp [inSet, hts, hxzero t hts, sq]
              · simp [hts])
        _ = 0 := rsum_zero M.sources
    simp [foldColumn, collapse, hsum, Rat.add_zero]
  constructor
  · have hsumxy : rsum (fun t => (foldColumn M s x).coef t * y.coef t) M.sources =
        rsum (fun t => x.coef t * y.coef t) M.sources := rsum_congr (by
      intro t ht
      rw [hcoef t])
    have hlabel : (foldColumn M s x).label = x.label := rfl
    simp only [Model.cov, hlabel, hpriv]
    rw [hsumxy]
  · have hsumyx : rsum (fun t => y.coef t * (foldColumn M s x).coef t) M.sources =
        rsum (fun t => y.coef t * x.coef t) M.sources := rsum_congr (by
      intro t ht
      rw [hcoef t])
    have hlabel : (foldColumn M s x).label = x.label := rfl
    simp only [Model.cov, hlabel]
    rw [hsumyx]

theorem cov_fold_singleton (M : Model) (s : Source) (x y : FactoredValue)
    (hxy : x.label ≠ y.label) (hs : s ∈ M.sources) :
    M.cov (foldColumn M s x) y = M.cov x y - x.coef s * y.coef s := by
  have hremoved : rsum
      (fun t => if (singletonSet s).mem t then x.coef t * y.coef t else 0) M.sources =
      x.coef s * y.coef s :=
    rsum_singleton_mem M.sources M.sources_nodup s hs
      (fun t => x.coef t * y.coef t)
  have hpartition := rsum_partition (singletonSet s)
    (fun t => x.coef t * y.coef t) M.sources
  have hkeep : rsum
      (fun t => if (singletonSet s).mem t then 0 else x.coef t * y.coef t) M.sources =
      rsum (fun t => x.coef t * y.coef t) M.sources - x.coef s * y.coef s := by
    rw [← hpartition, hremoved, Rat.add_sub_cancel]
  simp only [Model.cov, foldColumn, collapse, hxy, if_false]
  have hcoef : rsum
      (fun t => (if (singletonSet s).mem t then 0 else x.coef t) * y.coef t)
      M.sources = rsum
      (fun t => if (singletonSet s).mem t then 0 else x.coef t * y.coef t)
      M.sources := by
    apply rsum_congr
    intro t ht
    by_cases hts : (singletonSet s).mem t
    · simp [hts]
    · simp [hts]
  rw [hcoef, hkeep]
  simp only [Rat.add_zero]

theorem G2_move_up (M : Model) (c : GroupColumn) (x y : FactoredValue) :
    M.var (moveUp x) = M.var x ∧
      M.cov (moveUp x) y = M.cov x y ∧
      M.cov y (moveUp x) = M.cov y x := by
  exact ⟨rfl, rfl, rfl⟩

theorem G2_fold_iff (M : Model) (c : GroupColumn) (L : List FactoredValue)
    (hc : c.source ∈ M.sources) (hlabels : distinctLabels L) :
    foldPreserves M c.source L ↔ atMostOneOn c.source L := by
  let s := c.source
  constructor
  · intro hp x hx y hy hxy
    by_cases hx0 : x.coef s = 0
    · exact Or.inl hx0
    by_cases hy0 : y.coef s = 0
    · exact Or.inr hy0
    exfalso
    have hxycov := (hp x hx).2 y hy hxy
    have hne : x.coef s * y.coef s ≠ 0 := by
      intro hz
      rcases (Rat.mul_eq_zero.mp hz) with hz | hz
      · exact hx0 hz
      · exact hy0 hz
    have hz : x.coef s * y.coef s = 0 := by
      have hfold := cov_fold_singleton M s x y hxy hc
      rw [hfold] at hxycov
      have hcancel : - (x.coef s * y.coef s) = 0 := by
        apply Rat.add_left_cancel (M.cov x y)
        calc
          M.cov x y + - (x.coef s * y.coef s) = M.cov x y := by
            simpa [Rat.sub_eq_add_neg] using hxycov.1
          _ = M.cov x y + 0 := (Rat.add_zero _).symm
      have hcancel' := congrArg (fun q : Rat => -q) hcancel
      simpa using hcancel'
    exact hne hz
  · intro hone x hx
    constructor
    · exact collapse_var M (singletonSet s) x
    · intro y hy hxy
      by_cases hx0 : x.coef s = 0
      · have hxzero : ∀ t, inSet (singletonSet s) t → x.coef t = 0 := by
          intro t hts
          rw [(inSet_singleton_iff s t).mp hts]
          exact hx0
        exact cov_fold_of_zero M s x y hxzero
      · have hy0 : y.coef s = 0 := by
          rcases hone x hx y hy hxy with h | h
          · exact False.elim (hx0 h)
          · exact h
        have hu : ∀ z, z ∈ L → z.label ≠ x.label →
            ∀ t, inSet (singletonSet s) t → z.coef t = 0 := by
          intro z hz hzx t hts
          have hzs := hone x hx z hz (Ne.symm hzx)
          rcases hzs with hzs | hzs
          · exact False.elim (hx0 hzs)
          · rw [(inSet_singleton_iff s t).mp hts]
            exact hzs
        have hc := t2_exact_collapse M (singletonSet s) L x hx hu
        exact ⟨hc.2.1 y hy (Ne.symm hxy), hc.2.2 y hy (Ne.symm hxy)⟩

theorem G2_explicit_counterexample (c : GroupColumn) :
    ∃ (M : Model) (x y : FactoredValue),
      x.label ≠ y.label ∧ x.coef c.source ≠ 0 ∧ y.coef c.source ≠ 0 ∧
      M.cov (foldColumn M c.source x) y ≠ M.cov x y := by
  let M : Model := { sources := [c.source], sources_nodup := by simp }
  let x : FactoredValue :=
    { label := 1, center := 0, coef := single c.source 1, priv := 0, priv_nonneg := by decide }
  let y : FactoredValue :=
    { label := 2, center := 0, coef := single c.source 1, priv := 0, priv_nonneg := by decide }
  refine ⟨M, x, y, by simp [x, y], by
    simp [x, single, Rat.zero_add, Rat.add_zero], by
    simp [y, single, Rat.zero_add, Rat.add_zero], ?_⟩
  simp [foldColumn, collapse, singletonSet, Model.cov, M, x, y, single, rsum,
    Rat.zero_add, Rat.add_zero]

theorem G3_aggregation_after_close (M : Model) (c : GroupColumn)
    (x y : FactoredValue) (a b : Rat)
    (hc : c.source ∈ M.sources)
    (hxy : x.label ≠ y.label)
    (hone : atMostOneOn c.source [x, y]) :
    M.var (linearized a (foldColumn M c.source x) b (foldColumn M c.source y)) =
      M.var (linearized a x b y) := by
  have hlabels : distinctLabels [x, y] := by
    intro z hz w hw hzw
    have hz' : z = x ∨ z = y := by simpa using hz
    have hw' : w = x ∨ w = y := by simpa using hw
    rcases hz' with rfl | rfl <;> rcases hw' with rfl | rfl
    · exact False.elim (hzw rfl)
    · exact hxy
    · exact Ne.symm hxy
    · exact False.elim (hzw rfl)
  have hxy0 := (G2_fold_iff M c [x, y] hc hlabels).mpr hone
  have hx := hxy0 x (by simp) |>.1
  have hy := hxy0 y (by simp) |>.1
  have hcross : M.cov (foldColumn M c.source x) (foldColumn M c.source y) = M.cov x y := by
    rcases hone x (by simp) y (by simp) hxy with hx0 | hy0
    · have hz : ∀ t, inSet (singletonSet c.source) t → x.coef t = 0 := by
        intro t ht
        rw [(inSet_singleton_iff c.source t).mp ht]
        exact hx0
      calc
        M.cov (foldColumn M c.source x) (foldColumn M c.source y) =
            M.cov x (foldColumn M c.source y) := (cov_fold_of_zero M c.source x
              (foldColumn M c.source y) hz).1
        _ = M.cov x y := ((hxy0 y (by simp)).2 x (by simp) (Ne.symm hxy)).2
    · have hz : ∀ t, inSet (singletonSet c.source) t → y.coef t = 0 := by
        intro t ht
        rw [(inSet_singleton_iff c.source t).mp ht]
        exact hy0
      calc
        M.cov (foldColumn M c.source x) (foldColumn M c.source y) =
            M.cov (foldColumn M c.source x) y := (cov_fold_of_zero M c.source y
              (foldColumn M c.source x) hz).2
        _ = M.cov x y := ((hxy0 x (by simp)).2 y (by simp) hxy).1
  have hcross' : M.cov (foldColumn M c.source y) (foldColumn M c.source x) = M.cov y x := by
    calc
      M.cov (foldColumn M c.source y) (foldColumn M c.source x) =
          M.cov (foldColumn M c.source x) (foldColumn M c.source y) :=
            cov_comm_of_ne M (foldColumn M c.source y) (foldColumn M c.source x) (Ne.symm hxy)
      _ = M.cov x y := hcross
      _ = M.cov y x := cov_comm_of_ne M x y hxy
  rw [t1_linear_propagation M a b (foldColumn M c.source x) (foldColumn M c.source y) (by
    simpa only [foldColumn, collapse] using hxy),
    t1_linear_propagation M a b x y hxy]
  rw [cov_self M (foldColumn M c.source x), cov_self M (foldColumn M c.source y),
    cov_self M x, cov_self M y, hx, hy, hcross, hcross']

/-! W5: two patients, two samples, a global population factor, group-level
patient effects, and private sample noise. -/

def w5Global : Source := ⟨50, 0, .program⟩
def w5EtaOne : Source := ⟨51, 1, .instance⟩
def w5EtaTwo : Source := ⟨52, 2, .instance⟩

def w5Levels : Source → Level := fun s =>
  if s = w5Global then .global else
    if s = w5EtaOne then .groupLevel 1 else
      if s = w5EtaTwo then .groupLevel 2 else .privateLevel

def w5Model : Model :=
  { sources := [w5Global, w5EtaOne, w5EtaTwo]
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

def w5Value (label : Nat) (eta : Source) : FactoredValue :=
  { label := label
    center := 0
    coef := addF (single w5Global 1) (single eta 1)
    priv := 1
    priv_nonneg := by decide }

def w5P1S1 : FactoredValue := w5Value 101 w5EtaOne
def w5P1S2 : FactoredValue := w5Value 102 w5EtaOne
def w5P2S1 : FactoredValue := w5Value 201 w5EtaTwo
def w5P2S2 : FactoredValue := w5Value 202 w5EtaTwo

theorem w5_one_add_one : (1 : Rat) + 1 = 2 := by
  rw [Rat.add_def']
  rfl

theorem W5_within_patient_open :
    w5Model.cov w5P1S1 w5P1S2 = 2 ∧
      w5Model.cov w5P2S1 w5P2S2 = 2 := by
  simp [Model.cov, w5Model, w5P1S1, w5P1S2, w5P2S1, w5P2S2, w5Value,
    w5Global, w5EtaOne, w5EtaTwo, addF, single, rsum, Rat.add_zero,
    Rat.zero_add, Rat.mul_one, Rat.one_mul, w5_one_add_one]

theorem W5_close_two_moves_up :
    moveUp w5P1S1 = w5P1S1 ∧ moveUp w5P1S2 = w5P1S2 ∧
      w5Model.cov (moveUp w5P1S1) (moveUp w5P1S2) =
        w5Model.cov w5P1S1 w5P1S2 := by
  exact ⟨rfl, rfl, rfl⟩

theorem W5_fold_one_exact :
    w5Model.var (w5ColumnOne.fold w5Model w5P1S1) =
      w5Model.var w5P1S1 := by
  exact collapse_var w5Model (singletonSet w5EtaOne) w5P1S1

end Sounio.N26
