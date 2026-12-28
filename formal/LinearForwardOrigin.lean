import LinearForwardScope

namespace LinearForwardOrigin
open LinearForwardScope

-- A pattern environment distinguishes free names from selected components.
-- The source lists live in the environment *outside* the pattern.
abbrev Origin := Nat → List Nat

def under (ctx : Context) (src : Origin) : Context :=
  fun k => supported ctx (src k)

theorem project (ctx : Context) (src : Origin) (targets : List Nat) :
    valid ctx (targets.flatMap src) ↔ valid (under ctx src) targets := by
  simp only [valid, List.mem_flatMap, under, supported, List.all_eq_true]
  grind

theorem arm (ctx : Context) (src : Origin) (targets : List Nat) (locals : List Binding) :
    valid ctx ((exitAll targets locals).flatMap src) ↔
      valid (enterAll (under ctx src) locals) targets := by
  rw [project, resolve_block]

-- Any runtime-selected target has a single-use contract whenever every
-- selected name has a nonempty origin and the checker accepted the union.
theorem selected (ctx : Context) (src : Origin) (targets : List Nat)
    (checked : valid ctx (targets.flatMap src)) (k : Nat) (used : k ∈ targets)
    (nonempty : src k ≠ []) :
    (∃ v, v ∈ src k) ∧ ∀ v ∈ src k, ctx v = true := by
  constructor
  · exact List.exists_mem_of_ne_nil _ nonempty
  · intro v hv
    exact checked _ (List.mem_flatMap.mpr ⟨k,used,hv⟩)

theorem duplicate (ctx : Context) (src : Origin) (k : Nat) (keys : List Nat) (h : k ∈ keys) :
    valid ctx ((k :: keys).flatMap src) ↔ valid ctx (keys.flatMap src) := by
  rw [project, project]
  simp only [valid, List.mem_cons]
  grind

-- Two projections, with the possibility of returning either bound value.
-- The source terms denote forward, other, and twice, respectively.
def rows : IO Unit := do
  for first in [0,1,2] do
    for second in [0,1,2] do
      for choice in [0,1,2] do
        let one := if choice == 1 then second else first
        let two := if choice == 0 then first else second
        IO.println s!"{first} {second} {choice} {decide (one < 2 ∧ two < 2)}"
end LinearForwardOrigin

#print axioms LinearForwardOrigin.project
#print axioms LinearForwardOrigin.arm
#print axioms LinearForwardOrigin.selected
#print axioms LinearForwardOrigin.duplicate

namespace LinearForwardOrigin

-- A constructor has a known tag. For a stored Result either tag can
-- reach the call. Payload compatibility is a premise supplied by the
-- structural signature checker, including the effect row.
def accepts (compatible : Bool → Prop) : Option Bool → Prop
  | some tag => compatible tag
  | none => compatible true ∧ compatible false

theorem active_signature (compatible : Bool → Prop) (known : Option Bool) :
    accepts compatible known ↔
      ∀ tag, (known = none ∨ known = some tag) → compatible tag := by
  cases known with
  | none =>
    constructor
    · intro h tag _
      cases tag
      · exact h.2
      · exact h.1
    · intro h
      exact ⟨h true (.inl rfl), h false (.inl rfl)⟩
  | some tag => simp [accepts]
end LinearForwardOrigin
#print axioms LinearForwardOrigin.active_signature

namespace LinearForwardOrigin
open LinearForwardScope

-- The count attached to the initializer cuts off later shadowing.
-- The source mapping is a premise about the selected constructor fields.
def atSlot (ctx : Context) (history : List Binding) (slot : Nat)
    (src : Origin) (keys : List Nat) : Prop :=
  valid ctx (exitAll (keys.flatMap src) (history.take slot))

theorem stored (ctx : Context) (before after : List Binding)
    (src : Origin) (keys : List Nat) :
    atSlot ctx (before ++ after) before.length src keys ↔
      valid (under (enterAll ctx before) src) keys := by
  unfold atSlot
  rw [List.take_left, resolve_block, project]

theorem stored_selected (ctx : Context) (before after : List Binding)
    (src : Origin) (keys : List Nat)
    (ok : atSlot ctx (before ++ after) before.length src keys)
    (k v : Nat) (hk : k ∈ keys) (hv : v ∈ src k) :
    enterAll ctx before v = true := by
  rw [stored, ← project] at ok
  exact ok v (List.mem_flatMap.mpr ⟨k,hk,hv⟩)

-- A second projection may select several fields of the same aggregate.
theorem nested (ctx : Context) (outer inner : Origin) (keys : List Nat) :
    valid ctx ((keys.flatMap inner).flatMap outer) ↔
      valid (under (under ctx outer) inner) keys := by
  rw [project, project]

end LinearForwardOrigin
#print axioms LinearForwardOrigin.stored
#print axioms LinearForwardOrigin.stored_selected
#print axioms LinearForwardOrigin.nested
