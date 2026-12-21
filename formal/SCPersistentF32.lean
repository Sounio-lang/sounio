import SCSpatialReproducibleFpga

/-! HR10.4. The ghost inventory is a list up to permutation of exact bit patterns.
The raw state does not determine membership. Only acknowledged traces are replayed.
The last word of a query uses a parameter for finite rounding. No compiler,
hardware, or queue refinement is assumed or certified here. -/
namespace Sounio.SCPersistentF32
open Sounio.SCSpatialReproducibleFpga

abbrev Word := Fin (2^32)
abbrev State := Fin 15 → Int

def exponent (x : Word) := x.val / 8388608 % 256
def finite (x : Word) (h : exponent x < 255) : FiniteF32 :=
  ⟨decide (x.val ≥ 2147483648), exponent x, x.val % 8388608, h, Nat.mod_lt _ (by decide)⟩

def category (x : Word) : Nat :=
  if exponent x = 255 then
    if x.val % 8388608 ≠ 0 then 10 else if x.val < 2147483648 then 11 else 12
  else if x.val = 2147483648 then 13 else 14

def delta (x : Word) : State := fun i =>
  if hi : i.val < 10 then
    if hx : exponent x < 255 then f32Term10 (finite x hx) ⟨i.val, hi⟩ else 0
  else if i.val = category x then 1 else 0

def empty : State := fun _ => 0
def add (s : State) (x : Word) : State := fun i => s i + delta x i
def sub (s : State) (x : Word) : State := fun i => s i - delta x i
def rebuild : List Word → State
  | [] => empty
  | x :: xs => add (rebuild xs) x

def limbs (s : State) : Kulisch10 := fun i => s ⟨i.val, by omega⟩

theorem finite_decode_exact (x : Word) (h : exponent x < 255) :
    val10 (limbs (delta x)) = f32ScaledInt (finite x h) := by
  have eq : limbs (delta x) = f32Term10 (finite x h) := by
    funext i
    simp [limbs, delta, i.isLt, h]
  rw [eq, ← f32_two_limb_split_exact, addBits10, kulisch10_merge_zero_left]

def contribution (x : Word) : Int :=
  if h : exponent x < 255 then f32ScaledInt (finite x h) else 0

theorem rebuild_exact (xs : List Word) :
    val10 (limbs (rebuild xs)) = (xs.map contribution).sum := by
  induction xs with
  | nil => exact val10_zero
  | cons x xs ih =>
    have hd : val10 (limbs (delta x)) = contribution x := by
      unfold contribution
      split
      · exact finite_decode_exact _ _
      · have eq : limbs (delta x) = zero10 := by
          funext i
          simp [limbs, delta, i.isLt, *, zero10]
        rw [eq, val10_zero]
    change val10 (merge10 (limbs (rebuild xs)) (limbs (delta x))) = _
    rw [kulisch10_merge_val_hom, ih, hd, List.map_cons, List.sum_cons, Int.add_comm]

theorem add_sub (s : State) (x : Word) : sub (add s x) x = s := by
  funext i
  simp [sub, add]

theorem sub_add (s : State) (x : Word) : add (sub s x) x = s := by
  funext i
  simp [sub, add]

theorem rebuild_perm {xs ys : List Word} (p : xs.Perm ys) : rebuild xs = rebuild ys := by
  induction p with
  | nil => rfl
  | cons x _ ih => simp only [rebuild, ih]
  | swap x y xs =>
    funext i
    simp only [rebuild, add]
    omega
  | trans _ _ ih jh => exact ih.trans jh

theorem remove_one {xs ys : List Word} {x : Word} (p : xs.Perm (x :: ys)) :
    sub (rebuild xs) x = rebuild ys := by
  rw [rebuild_perm p, rebuild, add_sub]

-- Includes the observable raw state, so even a query that normalizes without
-- changing the final word would violate the specification.
abbrev Snapshot := State × Nat
def observe (round : Int → Nat) (s : State) : Snapshot :=
  (s, if s 10 > 0 ∨ (s 11 > 0 ∧ s 12 > 0) then 0x7fc00000
      else if s 11 > 0 then 0x7f800000
      else if s 12 > 0 then 0xff800000
      else if s 13 > 0 ∧ s 14 = 0 then 0x80000000
      else round (val10 (limbs s)))

inductive Cmd where
  | insert (x : Word)
  | remove (x : Word)
  | query
  | reset

def step (s : State) : Cmd → State
  | .insert x => add s x
  | .remove x => sub s x
  | .query => s
  | .reset => empty

def run (round : Int → Nat) (s : State) : List Cmd → State × List Snapshot
  | [] => (s, [])
  | c :: cs =>
    let r := run round (step s c) cs
    match c with
    | .query => (r.1, observe round s :: r.2)
    | _ => r

-- Reference semantics recomputes from the live words at each query.
inductive Valid (round : Int → Nat) : List Word → List Cmd → List Word → List Snapshot → Prop
  | done {xs} : Valid round xs [] xs []
  | put {xs cs ys os x} : xs.length < 4096 → Valid round (x :: xs) cs ys os →
      Valid round xs (.insert x :: cs) ys os
  | take {xs rest cs ys os x} : xs.Perm (x :: rest) → Valid round rest cs ys os →
      Valid round xs (.remove x :: cs) ys os
  | peek {xs cs ys os} : Valid round xs cs ys os →
      Valid round xs (.query :: cs) ys (observe round (rebuild xs) :: os)
  | clear {xs cs ys os} : Valid round [] cs ys os → Valid round xs (.reset :: cs) ys os

theorem trace_refines_rebuild {r xs cs ys os} (h : Valid r xs cs ys os) :
    run r (rebuild xs) cs = (rebuild ys, os) := by
  induction h with
  | done => rfl
  | put _ _ ih => exact ih
  | take p _ ih => simp only [run, step, remove_one p, ih]
  | peek _ ih => simp only [run, step, ih]
  | clear _ ih => exact ih

theorem capacity_preserved {r xs cs ys os} (h : Valid r xs cs ys os)
    (cap : xs.length ≤ 4096) : ys.length ≤ 4096 := by
  induction h with
  | done => exact cap
  | put lt _ ih => apply ih; simp; omega
  | take p _ ih => apply ih; have e := p.length_eq; simp at e; omega
  | peek _ ih => exact ih cap
  | clear _ ih => exact ih (by decide)

theorem query_neutral (r : Int → Nat) (s : State) :
    run r s [.query] = (s, [observe r s]) := rfl

theorem reset_erases (s t : State) : step s .reset = step t .reset := rfl

theorem repeated_query_remove (r : Int → Nat) (s : State) (x : Word) :
    run r s [.query, .query, .remove x] =
      (sub s x, [observe r s, observe r s]) := by rfl

theorem reset_idempotent (s : State) :
    step (step s .reset) .reset = step s .reset := rfl

theorem reset_replay (r : Int → Nat) (s : State) (xs : List Word) :
    run r s (.reset :: xs.reverse.map Cmd.insert) = (rebuild xs, []) := by
  suffices ∀ (ys : List Word) (t : State),
      run r t (ys.map Cmd.insert) = (ys.foldl add t, []) by
    have rev : xs.reverse.foldl add empty = rebuild xs := by
      induction xs with
      | nil => rfl
      | cons x xs ih => simp [List.reverse_cons, List.foldl_append, ih, rebuild]
    simpa only [run, step, rev] using this xs.reverse empty
  intro ys
  induction ys with
  | nil => intros; rfl
  | cons x ys ih => intro t; exact ih (add t x)

-- The worker may have advanced despite a lost acknowledgement. Quiescence
-- means no old command can arrive after RESET. The proof quantifies over
-- every possible state at that fence.
inductive Phase where
  | closed | initializing | ready | uncertain | ended
  deriving DecidableEq

structure Session where
  phase : Phase
  confirmed : List Word

def loseAck (s : Session) : Session := {s with phase := .uncertain}
def dispatchable (s : Session) : Prop := s.phase = .ready

theorem lost_ack_blocks_retry (s : Session) :
    ¬dispatchable (loseAck s) ∧ (loseAck s).confirmed = s.confirmed := by
  simp [dispatchable, loseAck]

theorem fenced_recovery (r : Int → Nat) (s : Session) (unknown : State) :
    run r unknown (.reset :: (loseAck s).confirmed.reverse.map Cmd.insert) =
      (rebuild s.confirmed, []) := reset_replay r unknown s.confirmed

-- Machine bounds are separate from the algebraic trace theorem.
theorem shifted_bound (x : FiniteF32) :
    f32Mant x * 2 ^ (f32Shift x % 32) < 2 ^ 55 := by
  have hm : f32Mant x ≤ 16777215 := by
    have := x.h_fr
    unfold f32Mant
    split <;> omega
  have hp : 2 ^ (f32Shift x % 32) ≤ (2 : Nat)^31 :=
    Nat.pow_le_pow_right (by decide) (by omega)
  exact Nat.lt_of_le_of_lt (Nat.mul_le_mul hm hp) (by decide)

theorem limb_bound (x : FiniteF32) (i : Fin 10) :
    -4294967296 < f32Term10 x i ∧ f32Term10 x i < 4294967296 := by
  have h := shifted_bound x
  simp only [f32Term10, merge10, unitLimb, LIMB_BASE, f32SignMul]
  generalize f32Mant x * 2 ^ (f32Shift x % 32) = m at h ⊢
  by_cases hs : x.sign = true <;> simp [hs] <;> split <;> split <;> omega

theorem delta_bound (x : Word) (i : Fin 15) :
    -4294967296 < delta x i ∧ delta x i < 4294967296 := by
  unfold delta
  split
  · split
    · exact limb_bound _ _
    · decide
  · split <;> decide

theorem rebuilt_bound (xs : List Word) (i : Fin 15) :
    -(xs.length : Int) * 4294967295 ≤ rebuild xs i ∧
    rebuild xs i ≤ (xs.length : Int) * 4294967295 := by
  induction xs with
  | nil => simp [rebuild, empty]
  | cons x xs ih =>
    have h := delta_bound x i
    simp only [rebuild, add, List.length_cons, Int.natCast_add, Int.natCast_one]
    omega

theorem raw_limb_fits (xs : List Word) (i : Fin 15) (h : xs.length ≤ 4096) :
    -(2^44 : Int) < rebuild xs i ∧ rebuild xs i < 2^44 := by
  have := rebuilt_bound xs i
  omega

theorem counter_bound (xs : List Word) (i : Fin 15) (hi : 10 ≤ i.val) :
    0 ≤ rebuild xs i ∧ rebuild xs i ≤ (xs.length : Int) := by
  induction xs with
  | nil => simp [rebuild, empty]
  | cons x xs ih =>
    have d : 0 ≤ delta x i ∧ delta x i ≤ 1 := by
      simp only [delta, dif_neg (Nat.not_lt.mpr hi)]
      split <;> decide
    simp only [rebuild, add, List.length_cons, Int.natCast_add, Int.natCast_one]
    omega

-- Normalization divides v - low by the base, including for negative v.
theorem exact_carry (v : Int) :
    (v - v % 4294967296) / 4294967296 = v / 4294967296 := by omega

theorem carry_fits (limb carry : Int)
    (h : -(2^44 : Int) < limb ∧ limb < 2^44)
    (hc : -4097 ≤ carry ∧ carry ≤ 4097) :
    let v := limb + carry;
    -4097 ≤ v / 4294967296 ∧ v / 4294967296 ≤ 4097 ∧
    -(2^63 : Int) ≤ v - v % 4294967296 ∧ v - v % 4294967296 < 2^63 := by
  dsimp
  omega

end Sounio.SCPersistentF32
