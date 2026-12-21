import Mathlib.LinearAlgebra.Matrix.PosDef
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
An interval interpreter for the real estimator. Inputs, including thresholds, are
the exact reals represented by their bit patterns. Only endpoint operations and
the final width need outward rounding. No model of the computed mean is needed.
-/
namespace Fusion.L5
noncomputable section
open scoped Classical

structure Outward where
  down : ℝ → ℝ
  up : ℝ → ℝ
  lower : ∀ z, down z ≤ z
  upper : ∀ z, z ≤ up z

/-- A nearest result cannot lie beyond the two neighbouring numbers
around the input. No relative-error premise, including at underflow. -/
theorem bracket {prev next fl z : ℝ} (hp : prev < fl) (hn : fl < next)
    (left : |fl - z| ≤ |prev - z|) (right : |fl - z| ≤ |next - z|) :
    prev ≤ z ∧ z ≤ next := by
  constructor
  · by_contra! h
    rw [abs_of_pos (sub_pos.mpr (h.trans hp)), abs_of_pos (sub_pos.mpr h)] at left
    linarith
  · by_contra! h
    rw [abs_of_neg (sub_neg.mpr (hn.trans h)), abs_of_neg (sub_neg.mpr h)] at right
    linarith

structure Root where
  f : ℝ → ℝ
  pos : ∀ x, 0 ≤ x → 0 ≤ f x
  sq : ∀ x, 0 ≤ x → f x * f x = x

theorem Root.mono (s : Root) {x y : ℝ} (hx : 0 ≤ x) (h : x ≤ y) :
    s.f x ≤ s.f y := by
  by_contra! hn
  have hy := hx.trans h
  nlinarith [s.pos y hy, s.sq x hx, s.sq y hy]

structure Box where
  lo : ℝ
  hi : ℝ
  ok : Prop

def Holds (b : Box) (x : ℝ) := b.ok → b.lo ≤ x ∧ x ≤ b.hi

def corners (op : ℝ → ℝ → ℝ) (a b c d : ℝ) :=
  op (op (a*c) (a*d)) (op (b*c) (b*d))

theorem product {a b c d x y : ℝ} (hx : a ≤ x ∧ x ≤ b) (hy : c ≤ y ∧ y ≤ d) :
    corners min a b c d ≤ x*y ∧ x*y ≤ corners max a b c d := by
  have row (t : ℝ) : min (t*c) (t*d) ≤ t*y ∧ t*y ≤ max (t*c) (t*d) := by
    rcases le_total 0 t with h | h
    · exact ⟨(min_le_left _ _).trans (mul_le_mul_of_nonneg_left hy.1 h),
        (mul_le_mul_of_nonneg_left hy.2 h).trans (le_max_right _ _)⟩
    · exact ⟨(min_le_right _ _).trans (mul_le_mul_of_nonpos_left hy.2 h),
        (mul_le_mul_of_nonpos_left hy.1 h).trans (le_max_left _ _)⟩
  rcases le_total 0 y with h | h
  · exact ⟨(min_le_left _ _).trans ((row a).1.trans (mul_le_mul_of_nonneg_right hx.1 h)),
      (mul_le_mul_of_nonneg_right hx.2 h).trans ((row b).2.trans (le_max_right _ _))⟩
  · exact ⟨(min_le_right _ _).trans ((row b).1.trans (mul_le_mul_of_nonpos_right hx.2 h)),
      (mul_le_mul_of_nonpos_right hx.1 h).trans ((row a).2.trans (le_max_left _ _))⟩

/-- Denominators must be positive. Use explicit sign branches otherwise. -/
inductive E where
  | lit (x : ℝ)
  | bad
  | neg (x : E)
  | add (x y : E)
  | mul (x y : E)
  | recip (x : E)
  | root (x : E)
  | le (x y yes no : E)

instance : Add E := ⟨E.add⟩
instance : Neg E := ⟨E.neg⟩
instance : Sub E := ⟨fun x y => x + -y⟩
instance : Mul E := ⟨E.mul⟩
instance : Div E := ⟨fun x y => x * E.recip y⟩

def real (s : Root) : E → ℝ
  | .lit x => x
  | .bad => 0
  | .neg x => -real s x
  | .add x y => real s x + real s y
  | .mul x y => real s x * real s y
  | .recip x => (real s x)⁻¹
  | .root x => s.f (real s x)
  | .le x y t f => if real s x ≤ real s y then real s t else real s f

/-- Domain of the exact expression. Only the selected arm must be defined. -/
def defined (s : Root) : E → Prop
  | .lit _ => True
  | .bad => False
  | .neg x => defined s x
  | .add x y | .mul x y => defined s x ∧ defined s y
  | .recip x => defined s x ∧ 0 < real s x
  | .root x => defined s x ∧ 0 ≤ real s x
  | .le x y t f => defined s x ∧ defined s y ∧
    (if real s x ≤ real s y then defined s t else defined s f)

def select (a b t f : Box) : Box :=
  let c := a.ok ∧ b.ok
  if a.hi ≤ b.lo then ⟨t.lo, t.hi, c ∧ t.ok⟩
  else if b.hi < a.lo then ⟨f.lo, f.hi, c ∧ f.ok⟩
  else ⟨min t.lo f.lo, max t.hi f.hi, c ∧ t.ok ∧ f.ok⟩

def bounds (r : Outward) (s : Root) : E → Box
  | .lit x => ⟨x, x, True⟩
  | .bad => ⟨0, 0, False⟩
  | .neg x =>
    let a := bounds r s x
    ⟨-a.hi, -a.lo, a.ok⟩
  | .add x y =>
    let a := bounds r s x
    let b := bounds r s y
    ⟨r.down (a.lo+b.lo), r.up (a.hi+b.hi), a.ok ∧ b.ok⟩
  | .mul x y =>
    let a := bounds r s x
    let b := bounds r s y
    ⟨r.down (corners min a.lo a.hi b.lo b.hi),
      r.up (corners max a.lo a.hi b.lo b.hi), a.ok ∧ b.ok⟩
  | .recip x =>
    let a := bounds r s x
    ⟨r.down a.hi⁻¹, r.up a.lo⁻¹, a.ok ∧ 0 < a.lo⟩
  | .root x =>
    let a := bounds r s x
    ⟨r.down (s.f a.lo), r.up (s.f a.hi), a.ok ∧ 0 ≤ a.lo⟩
  | .le x y t f => select (bounds r s x) (bounds r s y) (bounds r s t) (bounds r s f)

theorem branch {a b t f : Box} {x y u v : ℝ}
    (ha : Holds a x) (hb : Holds b y) (ht : Holds t u) (hf : Holds f v) :
    Holds (select a b t f) (if x ≤ y then u else v) := by
  unfold select
  dsimp only
  split
  · rename_i h
    intro ok
    rw [if_pos (((ha ok.1.1).2.trans h).trans (hb ok.1.2).1)]
    exact ht ok.2
  split
  · rename_i h
    intro ok
    rw [if_neg (not_le.mpr (lt_of_le_of_lt (hb ok.1.2).2 (h.trans_le (ha ok.1.1).1)))]
    exact hf ok.2
  intro ok
  split
  · exact ⟨(min_le_left _ _).trans (ht ok.2.1).1, (ht ok.2.1).2.trans (le_max_left _ _)⟩
  · exact ⟨(min_le_right _ _).trans (hf ok.2.2).1, (hf ok.2.2).2.trans (le_max_right _ _)⟩

theorem enclosure (r : Outward) (s : Root) (e : E) :
    Holds (bounds r s e) (real s e) := by
  induction e with
  | lit x => exact fun _ => ⟨le_rfl, le_rfl⟩
  | bad => exact fun h => False.elim h
  | neg x ih => exact fun h => ⟨neg_le_neg (ih h).2, neg_le_neg (ih h).1⟩
  | add x y ih jh =>
    intro h
    exact ⟨(r.lower _).trans (add_le_add (ih h.1).1 (jh h.2).1),
      (add_le_add (ih h.1).2 (jh h.2).2).trans (r.upper _)⟩
  | mul x y ih jh =>
    intro h
    have p := product (ih h.1) (jh h.2)
    exact ⟨(r.lower _).trans p.1, p.2.trans (r.upper _)⟩
  | recip x ih =>
    intro h
    exact ⟨(r.lower _).trans (inv_anti₀ (h.2.trans_le (ih h.1).1) (ih h.1).2),
      (inv_anti₀ h.2 (ih h.1).1).trans (r.upper _)⟩
  | root x ih =>
    intro h
    exact ⟨(r.lower _).trans (s.mono h.2 (ih h.1).1),
      (s.mono (h.2.trans (ih h.1).1) (ih h.1).2).trans (r.upper _)⟩
  | le x y t f a b c d => exact branch a b c d

theorem domain (r : Outward) (s : Root) (e : E) :
    (bounds r s e).ok → defined s e := by
  induction e with
  | lit x => exact fun _ => trivial
  | bad => exact fun h => h
  | neg x ih => exact ih
  | add x y ih jh | mul x y ih jh => exact fun h => ⟨ih h.1, jh h.2⟩
  | recip x ih => exact fun h => ⟨ih h.1, h.2.trans_le (enclosure r s x h.1).1⟩
  | root x ih => exact fun h => ⟨ih h.1, h.2.trans (enclosure r s x h.1).1⟩
  | le x y t f a b c d =>
    rw [bounds, defined]
    unfold select
    dsimp only
    split
    · rename_i h
      intro ok
      have hxy := ((enclosure r s x ok.1.1).2.trans h).trans (enclosure r s y ok.1.2).1
      rw [if_pos hxy]
      exact ⟨a ok.1.1, b ok.1.2, c ok.2⟩
    split
    · rename_i h
      intro ok
      have hyx := lt_of_le_of_lt (enclosure r s y ok.1.2).2
        (h.trans_le (enclosure r s x ok.1.1).1)
      rw [if_neg (not_le.mpr hyx)]
      exact ⟨a ok.1.1, b ok.1.2, d ok.2⟩
    intro ok
    refine ⟨a ok.1.1, b ok.1.2, ?_⟩
    split
    · exact c ok.2.1
    · exact d ok.2.2

def width (r : Outward) (b : Box) (m : ℝ) :=
  max (r.up (m - b.lo)) (r.up (b.hi - m))

theorem certificate (r : Outward) (s : Root) (e : E) (m : ℝ)
    (h : (bounds r s e).ok) : |m - real s e| ≤ width r (bounds r s e) m := by
  have p := enclosure r s e h
  apply abs_le.mpr
  constructor
  · have u := (sub_le_sub_right p.2 m).trans (r.upper _)
    exact le_trans (neg_le_neg (le_max_right _ _)) (by simpa only [neg_sub] using neg_le_neg u)
  · exact ((sub_le_sub_left p.1 m).trans (r.upper _)).trans (le_max_left _ _)

/-- Accumulate child radii linearly after a local comparison at stored values.
W encloses the exact coefficient. No independence premise. -/
theorem accumulate (r : Outward) {delta w err a W b : ℝ}
    (hd : |delta| ≤ a) (hw : |w| ≤ W) (he : |err| ≤ b) :
    |delta + w * err| ≤ r.up (a + r.up (W*b)) := by
  apply (abs_add_le _ _).trans
  rw [abs_mul]
  exact (add_le_add hd ((mul_le_mul hw he (abs_nonneg _) ((abs_nonneg _).trans hw)).trans
    (r.upper _))).trans (r.upper _)

/-- Each entry describes one child value at the parent. The expression for
its weight may use the child's entire exact metadata computation. -/
structure Child where
  weight : E
  stored : ℝ
  target : ℝ
  radius : ℝ

def gain (r : Outward) (s : Root) (e : E) :=
  let b := bounds r s e
  max (-b.lo) b.hi

theorem gain_bound (r : Outward) (s : Root) (e : E) (h : (bounds r s e).ok) :
    |real s e| ≤ gain r s e := by
  have p := enclosure r s e h
  rw [abs_le]
  exact ⟨(neg_le_neg (le_max_left (- (bounds r s e).lo) _)).trans
    (by simpa only [neg_neg] using p.1), p.2.trans (le_max_right _ _)⟩

def linear (s : Root) (f : Child → ℝ) : List Child → ℝ
  | [] => 0
  | x::xs => linear s f xs + real s x.weight * f x

def propagate (r : Outward) (s : Root) (a : ℝ) : List Child → ℝ
  | [] => a
  | x::xs => r.up (propagate r s a xs + r.up (gain r s x.weight * x.radius))

theorem nested (r : Outward) (s : Root) (xs : List Child) (delta a : ℝ)
    (h : |delta| ≤ a)
    (hc : ∀ x ∈ xs, (bounds r s x.weight).ok ∧ |x.stored - x.target| ≤ x.radius) :
    |delta + linear s Child.stored xs - linear s Child.target xs| ≤ propagate r s a xs := by
  induction xs with
  | nil => simpa [linear, propagate] using h
  | cons x xs ih =>
    have hx := hc x (by simp)
    have tail := ih (fun y hy => hc y (List.mem_cons_of_mem x hy))
    have step := accumulate r tail (gain_bound r s x.weight hx.1) hx.2
    rw [linear, linear, propagate]
    rw [show delta + (linear s Child.stored xs + real s x.weight * x.stored) -
        (linear s Child.target xs + real s x.weight * x.target) =
        delta + linear s Child.stored xs - linear s Child.target xs +
        real s x.weight * (x.stored - x.target) by ring]
    exact step

/-- Optional outward rounding on read for a rectangular Type B model. -/
theorem read_bound (r : Outward) (s : Root) (a : ℝ) (ha : 0 ≤ a)
    (h : 0 < r.down (s.f 3)) :
    a / s.f 3 ≤ r.up (a * r.up (r.down (s.f 3))⁻¹) := by
  rw [div_eq_mul_inv]
  exact (mul_le_mul_of_nonneg_left ((inv_anti₀ h (r.lower _)).trans
    (r.upper _)) ha).trans (r.upper _)

def zero := E.lit 0
def one := E.lit 1
def two := E.lit 2
def low (a b : E) := E.le a b a b
def high (a b : E) := E.le a b b a
def magnitude (a : E) := E.le zero a a (-a)
def eqCase (a b t f : E) := E.le a b (E.le b a t f) f
def sumE (xs : List E) := xs.foldl (· + ·) zero

/-- Aligned, zero-padded source and observation slots. -/
structure Source where
  sensitivity : E
  unit : E

def amp (a : Source) :=
  match a.sensitivity with
  | .lit x => if x = 1 then a.unit else a.sensitivity * a.unit
  | _ => a.sensitivity * a.unit

theorem amp_real (s : Root) (a : Source) :
    real s (amp a) = real s a.sensitivity * real s a.unit := by
  obtain ⟨x, u⟩ := a
  cases x with
  | lit x =>
    by_cases h : x = 1
    · subst x
      simp [amp, real]
    · simp only [amp, h, if_false]
      rfl
  | _ => rfl

structure Axis where
  value : E
  total : E
  source : Nat → Source
  weight : Nat → E

structure Slots where
  sources : List Nat
  ids : List Nat
  residual : Nat → E

def variance (x : Axis) := x.total * x.total

def cov (k : Slots) (x y : Axis) :=
  sumE (k.sources.map fun i => amp (x.source i) * amp (y.source i)) +
  sumE (k.ids.map fun i => x.weight i * y.weight i * k.residual i)

def tie (k : Slots) (x y : Axis) :=
  let delta := fun i => x.weight i - y.weight i
  let d := sumE (k.ids.map fun i => delta i * delta i)
  let num := sumE (k.ids.map fun i => -(y.weight i * delta i))
  eqCase d zero (.lit (1/2)) (num / d)

def difference (k : Slots) (x y : Axis) (sd : E) :=
  let t := fun i => (amp (y.source i) - amp (x.source i)) / sd
  let u := fun i => (k.residual i).root / sd
  let v := fun i => (y.weight i - x.weight i) * u i
  let d := sumE (k.sources.map fun i => t i * t i) +
    sumE (k.ids.map fun i => v i * v i)
  let num := sumE (k.sources.map fun i => amp (y.source i) / sd * t i) +
    sumE (k.ids.map fun i => y.weight i * u i * v i)
  eqCase d zero (tie k x y) (num / d)

def direct (vx c v s d : E) := eqCase vx c one ((v - s) / d)

def seqWeight (k : Slots) (x y : Axis) (switch : ℝ) :=
  let vx := variance x
  let vy := variance y
  let c := cov k x y
  let scale := high vx vy
  let v := vy / scale
  let s := c / scale
  let d := vx / scale + v - two * s
  E.le d (.lit switch) (difference k x y scale.root) (direct vx c v s d)

def pair (x y : Axis) (w : E) := w*x.value + (one-w)*y.value

def correction (x y z : Axis) :=
  let vx := variance x
  let vy := variance y
  let vc := variance z
  let scale := low vc (low vx vy)
  let a := scale / vx
  let b := scale / vy
  let c := scale / vc
  let info := a+b-c
  E.le vc zero .bad (eqCase vx zero x.value (eqCase vy zero y.value
    (a/info*x.value + b/info*y.value + -(c/info)*z.value)))

/-- A guard on a real branch can be checked separately from the value.
Passing this test suffices even for a guard that is close to its threshold. -/
theorem guard_le (r : Outward) (s : Root) (x y : E)
    (hx : (bounds r s x).ok) (hy : (bounds r s y).ok)
    (h : (bounds r s x).hi ≤ (bounds r s y).lo) : real s x ≤ real s y :=
  ((enclosure r s x hx).2.trans h).trans (enclosure r s y hy).1

def Certified (r : Outward) (s : Root) (e : E) :=
  (bounds r s e).ok → ∀ m : ℝ, |m - real s e| ≤ width r (bounds r s e) m

theorem seq_bound (r : Outward) (s : Root) (k : Slots) (x y : Axis) (switch : ℝ) :
    Certified r s (pair x y (seqWeight k x y switch)) :=
  fun h m => certificate r s _ m h

theorem correction_bound (r : Outward) (s : Root) (x y z : Axis) :
    Certified r s (correction x y z) :=
  fun h m => certificate r s _ m h

/- A continuation represents the remainder of the scalar computation after a
pivot decision. Implement lazily, sharing matrix entries within a state. -/
abbrev Grid := Nat → Nat → E

structure State where
  m : Grid
  q : Grid

structure Joint where
  n : Nat
  axis : Nat → Axis
  slots : Slots
  stop : ℝ
  nullCut : ℝ

def Joint.indices (j : Joint) := List.range j.n

def Joint.sigma (j : Joint) (i k : Nat) :=
  if i = k then variance (j.axis i)
  else cov j.slots (j.axis (max i k)) (j.axis (min i k))

def Joint.smallest (j : Joint) :=
  j.indices.foldl (fun a i =>
    let v := j.sigma i i
    eqCase v zero a (eqCase a zero v.root (low a v.root))) zero

def Joint.scale (j : Joint) (i : Nat) :=
  let v := j.sigma i i
  eqCase v zero j.smallest v.root

/-- Eliminate the dependency that would obscure the first tau = 0. -/
theorem diagonal (s : Root) {v : ℝ} (h : 0 < v) : v / s.f v / s.f v = 1 := by
  have hs := s.sq v h.le
  rw [div_div, hs, div_self h.ne']

def Joint.initial (j : Joint) : State :=
  ⟨fun i k => if i = k then eqCase (j.sigma i i) zero zero one
              else j.sigma i k / j.scale i / j.scale k,
   fun i k => if i = k then one else zero⟩

def Joint.pivots (j : Joint) :=
  j.indices.flatMap fun i => (j.indices.filter (i < ·)).map (i, ·)

/-- Strict update in row-major order, so earlier ties win. -/
def scan (m : Grid) (next : Nat → Nat → E → E) :
    List (Nat × Nat) → Nat → Nat → E → E
  | [], p, r, top => next p r top
  | (i,k)::xs, p, r, top =>
    let h := magnitude (m i k)
    E.le h top (scan m next xs p r top) (scan m next xs i k h)

def rotate (z : State) (p r : Nat) : State :=
  let off := z.m p r
  let diff := z.m r r - z.m p p
  let tau := E.le zero off (diff / (two*off)) ((-diff) / (two * -off))
  let sign := E.le zero tau one (-one)
  let t := sign / (magnitude tau + (one + tau*tau).root)
  let cs := one / (one + t*t).root
  let sn := t*cs
  let turn := fun (a : Grid) i k =>
    if k = p then cs*a i p - sn*a i r
    else if k = r then sn*a i p + cs*a i r
    else a i k
  let m := fun i k =>
    if i = p ∧ k = p then z.m p p - t*off
    else if i = r ∧ k = r then z.m r r + t*off
    else if (i = p ∧ k = r) ∨ (i = r ∧ k = p) then zero
    else if i = p ∨ i = r then turn z.m k i
    else turn z.m i k
  ⟨m, turn z.q⟩

def project (j : Joint) (z : State) (k : Nat) :=
  let ratio := fun i => j.smallest / j.scale i
  let proj := fun i => sumE (j.indices.map fun l => z.q l i * ratio l)
  let nullNorm := sumE (j.indices.map fun i =>
    E.le (z.m i i) zero (proj i * proj i) zero)
  let coeff := fun i => E.le nullNorm (.lit j.nullCut)
    (E.le (z.m i i) zero zero (proj i / z.m i i))
    (E.le (z.m i i) zero (proj i) zero)
  let total := sumE (j.indices.map fun i => coeff i * proj i)
  sumE (j.indices.map fun i => coeff i * z.q k i * ratio k) / total

def jacobi (j : Joint) (finish : State → E) : Nat → State → E
  | 0, z => scan z.m (fun _ _ h => E.le h (.lit j.stop) (finish z) .bad)
      j.pivots 0 1 zero
  | fuel+1, z => scan z.m (fun p r h =>
      E.le h (.lit j.stop) (finish z) (jacobi j finish fuel (rotate z p r)))
      j.pivots 0 1 zero

def jointMean (j : Joint) :=
  jacobi j (fun z => sumE (j.indices.map fun i => project j z i * (j.axis i).value))
    128 j.initial

theorem joint_bound (r : Outward) (s : Root) (j : Joint) :
    Certified r s (jointMean j) :=
  fun h m => certificate r s _ m h

#print axioms guard_le
#print axioms gain_bound
#print axioms nested
#print axioms read_bound
#print axioms domain
#print axioms diagonal
#print axioms amp_real
#print axioms bracket
#print axioms Root.mono
#print axioms product
#print axioms branch
#print axioms enclosure
#print axioms certificate
#print axioms accumulate
#print axioms seq_bound
#print axioms correction_bound
#print axioms joint_bound

end
end Fusion.L5
