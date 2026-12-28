/- Linear slot checks on explicit loop edges. The slot order is lexical.
   The model assumes a stable prefix of slots and a complete local suffix. -/
namespace LinearRefill

structure Slot where
  before : Bool
  after : Bool
  affine : Bool

def check (s : Slot) : Nat :=
  if s.before && !s.after then 39
  else if !s.before && s.after && !s.affine then 40
  else 0

def safe (s : Slot) : Prop :=
  (s.before = true → s.after = true) ∧
  (s.affine = false → s.before = s.after)

theorem slot_exact (s : Slot) : check s = 0 ↔ safe s := by
  obtain ⟨b, a, f⟩ := s
  cases b <;> cases a <;> cases f <;> simp [check, safe]

def scan : List Slot → Nat
  | [] => 0
  | s :: ss => if check s = 0 then scan ss else check s

theorem scan_exact (ss : List Slot) : scan ss = 0 ↔ ∀ s ∈ ss, safe s := by
  induction ss with
  | nil => simp [scan]
  | cons s ss ih =>
    by_cases h : check s = 0
    · simp [scan, h, ih, (slot_exact s).mp h]
    · simp [scan, h, mt (slot_exact s).mpr h]

def edge (outer locals : List Slot) (valueExit : Bool) : Nat :=
  let rc := if valueExit then 0 else scan outer
  if rc = 0 then (if locals.any (fun s => s.after && !s.affine) then 40 else 0)
  else rc

theorem edge_exact (outer locals : List Slot) (valueExit : Bool) :
    edge outer locals valueExit = 0 ↔
      (valueExit = false → ∀ s ∈ outer, safe s) ∧
      (∀ s ∈ locals, s.after = true → s.affine = true) := by
  cases valueExit <;> by_cases h : scan outer = 0 <;>
    simp [edge, h, ← scan_exact]

def digit (n : Nat) (affine : Bool) : Slot :=
  ⟨n % 2 == 1, n % 4 ≥ 2, affine⟩

def row (n : Nat) : Nat :=
  edge [digit n false, digit (n / 4) (n / 16 % 2 == 1)]
    [digit (n / 32) (n / 32 % 2 == 1)] (n ≥ 128)

-- Each slot is projected onto the list of paths reaching the same join.
-- True means consumed. The first strict observation fixes the requirement.
def consistent (affine : Bool) (xs : List Bool) : Prop :=
  affine = true ∨ ∀ x ∈ xs, ∀ y ∈ xs, x = y

theorem strict_exit_agreement (x : Bool) (xs : List Bool) :
    consistent false (x :: xs) ↔ ∀ y ∈ xs, y = x := by
  constructor
  · intro h y hy
    rcases h with h | h
    · contradiction
    · exact h y (by simp [hy]) x (by simp)
  · intro h
    right
    have all : ∀ y ∈ x :: xs, y = x := by simpa using h
    exact fun a ha b hb => (all a ha).trans (all b hb).symm

-- The compiler keeps its first strict bit unchanged and accumulates conflict.
def mismatch (first : Bool) (prior : Bool) (xs : List Bool) : Bool :=
  xs.foldl (fun bad x => bad || (x != first)) prior

theorem strict_fold_exact (first prior : Bool) (xs : List Bool) :
    mismatch first prior xs = false ↔ prior = false ∧ consistent false (first :: xs) := by
  rw [strict_exit_agreement]
  unfold mismatch
  induction xs generalizing prior with
  | nil => simp
  | cons x xs ih => simp [ih, and_assoc]

theorem affine_exit_available (xs : List Bool) :
    xs.foldl (· || ·) false = false ↔ ∀ x ∈ xs, x = false := by
  have aux (ys : List Bool) (init : Bool) :
      ys.foldl (· || ·) init = false ↔ init = false ∧ ∀ y ∈ ys, y = false := by
    induction ys generalizing init with
    | nil => simp
    | cons y ys ih => simp [ih, and_assoc]
  simp [aux]

def exitRow (n : Nat) : Nat :=
  let steps := (List.range 3).filter (fun i => n / 2^i % 2 == 1)
  let strict := steps.map (fun i => n / 2^(i+3) % 2 == 1)
  let affine := steps.map (fun i => n / 2^(i+6) % 2 == 1)
  if steps.isEmpty then 8
  else if strict.contains true && strict.contains false then 40
  else (if strict.contains true then 1 else 0) + (if affine.contains true then 2 else 0)

-- Only an unconditional arm covers a scalar regardless of guards. A pair
-- of Boolean patterns also covers the two-element domain.
structure Arm where
  guarded : Bool
  anyValue : Bool
  yes : Bool
  no : Bool

def covers (a : Arm) (b : Bool) : Bool :=
  !a.guarded && (a.anyValue || (if b then a.yes else a.no))

def complete (arms : List Arm) (boolean : Bool) : Bool :=
  arms.any (fun a => !a.guarded && a.anyValue) ||
  (boolean && arms.any (fun a => !a.guarded && a.yes) &&
              arms.any (fun a => !a.guarded && a.no))

theorem boolean_covered (arms : List Arm) :
    complete arms true = true ↔ ∀ b : Bool, ∃ a ∈ arms, covers a b = true := by
  simp [complete, covers, Bool.forall_bool, and_or_left, exists_or]
  <;> grind

theorem open_covered (arms : List Arm) :
    complete arms false = true ↔ ∃ a ∈ arms, a.guarded = false ∧ a.anyValue = true := by
  simp [complete]

def armDigit (n : Nat) : Arm :=
  ⟨n % 8 ≥ 4, n % 4 == 1, n % 4 == 2, n % 4 == 3⟩

def matchRow (n : Nat) : Nat :=
  let arms := [armDigit n, armDigit (n / 8), armDigit (n / 64)]
  if complete arms (n ≥ 512) then 0 else 1

end LinearRefill

#print axioms LinearRefill.slot_exact
#print axioms LinearRefill.scan_exact
#print axioms LinearRefill.edge_exact
#print axioms LinearRefill.strict_exit_agreement
#print axioms LinearRefill.affine_exit_available
#print axioms LinearRefill.strict_fold_exact
#print axioms LinearRefill.boolean_covered
#print axioms LinearRefill.open_covered
