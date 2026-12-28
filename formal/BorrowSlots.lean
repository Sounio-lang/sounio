-- Model of the low-bit-first keys in self-hosted/check/borrow.sio.
-- A path ends at the leading one. Missing nodes read as a default value.
namespace BorrowSlots

def path (k : Nat) : List Bool :=
  if k ≤ 1 then [] else decide (k % 2 = 1) :: path (k / 2)
termination_by k
decreasing_by omega

def decode : List Bool → Nat
  | [] => 1
  | b :: rest => 2 * decode rest + if b then 1 else 0

theorem recover (k : Nat) (hk : 0 < k) : decode (path k) = k := by
  induction k using Nat.strongRecOn with
  | ind k ih =>
    rw [path]
    split
    · simp [decode]; omega
    · rw [decode, ih (k / 2) (by omega) (by omega)]
      simp
      split <;> omega

inductive Tree (α : Type) where
  | empty
  | node (v : Option α) (even odd : Tree α)

variable {α : Type}

def value : Tree α → Option α
  | .empty => none
  | .node v _ _ => v

def next (t : Tree α) (b : Bool) : Tree α :=
  match t with
  | .empty => .empty
  | .node _ l r => if b then r else l

def read (t : Tree α) : List Bool → Option α
  | [] => value t
  | b :: bs => read (next t b) bs

def write (t : Tree α) (v : α) : List Bool → Tree α
  | [] => .node (some v) (next t false) (next t true)
  | false :: bs => .node (value t) (write (next t false) v bs) (next t true)
  | true :: bs => .node (value t) (next t false) (write (next t true) v bs)

theorem update (t : Tree α) (v : α) (p q : List Bool) :
    read (write t v p) q = if q = p then some v else read t q := by
  induction p generalizing t q with
  | nil => cases q with
    | nil => rfl
    | cons b bs => cases b <;> simp [read, write, next]
  | cons a as ih =>
    cases q with
    | nil => cases a <;> simp [read, write, value]
    | cons b bs => cases a <;> cases b <;> simp [read, write, next, ih]

theorem slot (t : Tree α) (v : α) (i j : Nat) :
    read (write t v (path (i+1))) (path (j+1)) =
      if j = i then some v else read t (path (j+1)) := by
  rw [update]
  by_cases h : j = i
  · simp [h]
  · have d : path (j+1) ≠ path (i+1) := by
      intro e
      have := congrArg decode e
      rw [recover _ (by omega), recover _ (by omega)] at this
      omega
    simp [d,h]

theorem extra (t : Tree α) (v : α) (i j : Nat) (hi : 128 ≤ i) (hj : 128 ≤ j) :
    read (write t v (path (i-127))) (path (j-127)) =
      if j = i then some v else read t (path (j-127)) := by
  rw [show i-127 = (i-128)+1 by omega, show j-127 = (j-128)+1 by omega, slot]
  simp [show (j-128 = i-128) ↔ j = i by omega]

end BorrowSlots
#print axioms BorrowSlots.recover
#print axioms BorrowSlots.update
#print axioms BorrowSlots.slot
#print axioms BorrowSlots.extra

namespace BorrowSlots

-- Read each version after all updates. The order crosses both child
-- directions and revisits the root, internal nodes and deep leaves.
def rows : IO Unit := do
  let keys := [1, 2, 3, 127, 128, 129, 255, 256, 257, 511, 512, 513]
  let mut t : Tree Nat := .empty
  let mut roots := [t]
  for i in [0:24] do
    let k := keys[(i * 7) % keys.length]!
    t := write t (i+1) (path k)
    roots := t :: roots
  for root in roots do
    for k in keys do
      IO.println ((read root (path k)).getD 0)

end BorrowSlots
