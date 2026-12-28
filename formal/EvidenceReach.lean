-- A declaration is a vertex. A field (including a variant payload) contributes
-- an edge for every nominal type it mentions after structural descent.
-- A mark denotes a direct occurrence of a private evidence representation.
namespace EvidenceReach

variable {V : Type} (edge : V → V → Prop) (root : V)

inductive Path : V → Prop where
  | start : Path root
  | step {a b : V} : Path a → edge a b → Path b

-- The worklist is represented by membership in the discovered set. Inserting
-- successors of a previously discovered vertex preserves reachability.
theorem discover (seen : V → Prop) (a : V)
    (sound : ∀ v, seen v → Path edge root v) (ha : seen a) :
    ∀ v, (seen v ∨ edge a v) → Path edge root v := by
  intro v hv
  cases hv with
  | inl old => exact sound v old
  | inr next => exact .step (sound a ha) next

-- When every discovered vertex was scanned, closure under outgoing edges
-- includes every path. Cycles and declaration order need no extra hypothesis.
theorem exhausted (seen : V → Prop) (initial : seen root)
    (closed : ∀ a b, seen a → edge a b → seen b) :
    ∀ v, Path edge root v → seen v := by
  intro v path
  induction path with
  | start => exact initial
  | step _ link ih => exact closed _ _ ih link

theorem cast_iff (seen mark : V → Prop) (initial : seen root)
    (sound : ∀ v, seen v → Path edge root v)
    (closed : ∀ a b, seen a → edge a b → seen b) :
    (∀ v, seen v → ¬mark v) ↔ ¬∃ v, Path edge root v ∧ mark v := by
  constructor
  · rintro clean ⟨v, path, hit⟩
    exact clean v (exhausted edge root seen initial closed v path) hit
  · intro safe v visited hit
    exact safe ⟨v, sound v visited, hit⟩

#print axioms discover
#print axioms exhausted
#print axioms cast_iff

-- Independent four-vertex oracle. Every non-root vertex points back to
-- the root. Only the tip holds a witness. Optional edges form a diamond.
inductive Vertex where
  | base | left | right | tip
open Vertex

def diamond (a b c d : Bool) : Vertex → Vertex → Prop
  | base, left => a = true
  | base, right => b = true
  | left, tip => c = true
  | right, tip => d = true
  | _, base => True
  | _, _ => False

def reachesTip (a b c d : Bool) : Bool := (a && c) || (b && d)

theorem diamond_iff (a b c d : Bool) :
    Path (diamond a b c d) base tip ↔ reachesTip a b c d = true := by
  let seen : Vertex → Prop
    | base => True
    | left => a = true
    | right => b = true
    | tip => reachesTip a b c d = true
  constructor
  · intro path
    have closed : ∀ x y, seen x → diamond a b c d x y → seen y := by
      intro x y
      cases x <;> cases y <;> simp [seen, diamond, reachesTip] <;> grind
    exact exhausted _ _ seen trivial closed tip path
  · simp only [reachesTip, Bool.or_eq_true, Bool.and_eq_true]
    rintro (⟨ha,hc⟩ | ⟨hb,hd⟩)
    · have h : Path (diamond a b c d) base left := .step .start ha
      exact .step h hc
    · have h : Path (diamond a b c d) base right := .step .start hb
      exact .step h hd

def matrix : IO Unit := do
  for mask in [:16] do
    let bit := fun (i : Nat) => mask.testBit i
    let deny := reachesTip (bit 0) (bit 1) (bit 2) (bit 3)
    IO.println s!"{mask} {if deny then "deny" else "allow"}"

#print axioms diamond_iff
end EvidenceReach
