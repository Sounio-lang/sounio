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

end LinearRefill

#print axioms LinearRefill.slot_exact
#print axioms LinearRefill.scan_exact
#print axioms LinearRefill.edge_exact
