/-!
Exact specification of the diagonal-pivoted Schur test in ir/lower.sio.
A vector is a finite list of weighted channels (duplicates allowed). Thus
PSD quantifies over every linear combination, including those not queried.
The result concerns rational arithmetic. The binary64 residual tolerance,
IR generation and the assignment of physical sources are outside this model.
-/
namespace Sounio.CorrelationPSD

variable {ι : Type}
abbrev Matrix (ι : Type) := ι → ι → Rat
abbrev Vec (ι : Type) := List (ι × Rat)

def row (a : Matrix ι) (p : ι) : Vec ι → Rat
  | [] => 0
  | (i, x) :: xs => a p i * x + row a p xs

def quad (a : Matrix ι) : Vec ι → Rat
  | [] => 0
  | (i, x) :: xs => a i i * x * x + 2 * x * row a i xs + quad a xs

def PSD (a : Matrix ι) := ∀ xs, 0 ≤ quad a xs
def Sym (a : Matrix ι) := ∀ i j, a i j = a j i

def schur (a : Matrix ι) (p : ι) : Matrix ι :=
  fun i j => a i j - a p i * a p j * (a p p)⁻¹

variable {a : Matrix ι} {p : ι}

theorem schur_sym (s : Sym a) : Sym (schur a p) := by
  intro i j
  unfold schur
  rw [s i j, Rat.mul_comm (a p i)]

theorem pivot_cleared (h : 0 < a p p) (j : ι) : schur a p p j = 0 := by
  have inv := Rat.inv_mul_cancel (a p p) (by grind)
  unfold schur
  grind

theorem row_step (a : Matrix ι) (p i : ι) (xs : Vec ι) :
    row (schur a p) i xs = row a i xs - a p i * row a p xs * (a p p)⁻¹ := by
  induction xs with
  | nil => simp only [row]; grind
  | cons t xs ih =>
    obtain ⟨j, x⟩ := t
    simp only [row, ih]
    unfold schur
    grind

theorem quad_step (a : Matrix ι) (p : ι) (xs : Vec ι) :
    quad (schur a p) xs = quad a xs - row a p xs * row a p xs * (a p p)⁻¹ := by
  induction xs with
  | nil => simp only [quad, row]; grind
  | cons t xs ih =>
    obtain ⟨j, x⟩ := t
    simp only [quad, row, row_step, ih]
    unfold schur
    grind

/-- A positive pivot splits off a nonnegative square. Conversely,
    prepending the minimizing coefficient exposes every negative residual. -/
theorem positive_step (h : 0 < a p p) : PSD a ↔ PSD (schur a p) := by
  have inv := Rat.inv_mul_cancel (a p p) (by grind)
  constructor
  · intro good xs
    have g := good ((p, -(row a p xs * (a p p)⁻¹)) :: xs)
    rw [quad] at g
    rw [quad_step]
    have cancel : a p p * -(row a p xs * (a p p)⁻¹) = -row a p xs := by grind
    rw [cancel] at g
    grind
  · intro good xs
    have g := good xs
    rw [quad_step] at g
    have sq : 0 ≤ row a p xs * row a p xs := by
      simpa [Lean.Grind.Semiring.pow_two] using
        Lean.Grind.OrderedRing.sq_nonneg (R := Rat) (a := row a p xs)
    have ip := Rat.le_of_lt (Rat.inv_pos.mpr h)
    have := Rat.mul_nonneg sq ip
    grind

/-- If no diagonal is positive, every entry must vanish. In particular
    a zero diagonal with a nonzero off-diagonal cannot be skipped. -/
theorem terminal (h : ∀ i, a i i ≤ 0) :
    PSD a ↔ ∀ i j, a i j = 0 := by
  constructor
  · intro good i j
    have u := good [(i,1),(j,1)]
    have v := good [(i,1),(j,-1)]
    simp only [quad, row] at u v
    have hi := h i
    have hj := h j
    grind
  · intro zero xs
    have rz (i : ι) (ys : Vec ι) : row a i ys = 0 := by
      induction ys with
      | nil => rfl
      | cons t ys ih => simp [row, zero, ih, Rat.zero_add]
    induction xs with
    | nil => simp [quad]
    | cons t xs ih => simpa [quad, zero, rz, Rat.zero_add] using ih

/-- A terminal trace may choose any strictly positive pivot, in particular
    the largest diagonal. No inverse is required at a singular terminal. -/
inductive Trace : Matrix ι → Matrix ι → Prop where
  | stop {a : Matrix ι} (h : ∀ i, a i i ≤ 0) : Trace a a
  | step {a b : Matrix ι} {p : ι} (h : 0 < a p p) (tail : Trace (schur a p) b) : Trace a b

theorem global_criterion {b : Matrix ι} (t : Trace a b) :
    PSD a ↔ ∀ i j, b i j = 0 := by
  induction t with
  | stop h => exact terminal h
  | step h _ ih => exact (positive_step h).trans ih

/-- Executable exact oracle. The first positive diagonal suffices over Rat.
    The floating implementation chooses the largest for numerical stability. -/
def reduce [DecidableEq ι] (a : Matrix ι) (live : List ι) : Nat → Matrix ι
  | 0 => a
  | k + 1 =>
    match live.find? (fun p => decide (0 < a p p)) with
    | none => a
    | some p => reduce (schur a p) (live.erase p) k

theorem reduce_trace [DecidableEq ι] (k : Nat) (live : List ι)
    (size : live.length ≤ k) (s : Sym a)
    (outside : ∀ i, i ∉ live → ∀ j, a i j = 0) :
    Trace a (reduce a live k) := by
  induction k generalizing a live with
  | zero =>
    have empty : live = [] := by simpa using size
    subst live
    exact .stop fun i => by rw [outside i (by simp) i]; grind
  | succ k ih =>
    rw [reduce]
    split
    · rename_i h
      apply Trace.stop
      intro i
      by_cases hi : i ∈ live
      · have hn := List.find?_eq_none.mp h i hi
        simp at hn
        grind
      · rw [outside i hi i]
        grind
    · rename_i p h
      have hp := List.find?_some h
      have pos : 0 < a p p := of_decide_eq_true hp
      apply Trace.step pos
      apply ih _ _ (schur_sym s)
      · intro i gone j
        by_cases eq : i = p
        · subst i
          exact pivot_cleared pos j
        have absent : i ∉ live := fun hi => gone ((List.mem_erase_of_ne eq).mpr hi)
        unfold schur
        rw [s p i, outside i absent p, outside i absent j]
        grind
      · rw [List.length_erase_of_mem (List.mem_of_find?_eq_some h)]
        omega

def checkPSD {n : Nat} (a : Matrix (Fin n)) : Bool :=
  let ids := List.finRange n
  let b := reduce a ids n
  ids.all fun i => ids.all fun j => decide (b i j = 0)

theorem checkPSD_iff {n : Nat} (m : Matrix (Fin n)) (s : Sym m) :
    checkPSD m = true ↔ PSD m := by
  have t := reduce_trace n (List.finRange n) (by simp) s (by simp)
  rw [global_criterion t]
  simp [checkPSD, List.all_eq_true]

def equicorr (n : Nat) (rho : Rat) : Matrix (Fin n) :=
  fun i j => if i = j then 1 else rho

#guard checkPSD (equicorr 3 (-3/4)) == false
#guard checkPSD (equicorr 3 (-1/2)) == true
#guard checkPSD (equicorr 3 1) == true
#guard checkPSD (equicorr 4 (-2/5)) == false

end Sounio.CorrelationPSD
