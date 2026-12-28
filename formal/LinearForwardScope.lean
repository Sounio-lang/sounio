-- A binding carries the set of outer names required to authorize a call.
-- A mutable binding or a pattern payload has no forwarding guarantee.
namespace LinearForwardScope

abbrev Context := Nat → Bool

def valid (ctx : Context) (keys : List Nat) : Prop :=
  ∀ k ∈ keys, ctx k = true

def inScope (ctx : Context) (key : Nat) (ok : Bool) : Context :=
  fun k => if k = key then ok else ctx k

def hide (ctx : Context) (bound : List Nat) : Context :=
  fun k => if k ∈ bound then false else ctx k

theorem hidden_exact (ctx : Context) (bound keys : List Nat) :
    valid (hide ctx bound) keys ↔ valid ctx keys ∧ ∀ k ∈ keys, k ∉ bound := by
  unfold valid hide
  grind

theorem local_exact (ctx : Context) (key : Nat) (ok : Bool) (keys : List Nat) :
    valid (inScope ctx key ok) keys ↔
    valid ctx (keys.filter (· != key)) ∧ (key ∈ keys → ok = true) := by
  unfold valid inScope
  simp only [List.mem_filter, bne_iff_ne]
  grind

-- The initializer contributes once, even if many branches use the local.
def exitScope (keys : List Nat) (key : Nat) (rhs : List Nat) :=
  if key ∈ keys then rhs ++ keys.filter (· != key) else keys

def supported (ctx : Context) (rhs : List Nat) : Bool := rhs.all ctx

theorem substitute (ctx : Context) (keys : List Nat) (key : Nat) (rhs : List Nat) :
    valid ctx (exitScope keys key rhs) ↔
    valid (inScope ctx key (supported ctx rhs)) keys := by
  rw [local_exact]
  unfold exitScope valid supported
  split <;> simp only [List.mem_append, List.mem_filter, bne_iff_ne, List.all_eq_true] <;> grind

theorem shadowed (ctx : Context) (key : Nat) (old fresh : Bool) :
    inScope (inScope ctx key old) key fresh = inScope ctx key fresh := by
  funext k
  by_cases h : k = key <;> simp [inScope,h]

theorem separate_arms (ctx : Context) (l r xs ys : List Nat) :
    valid (hide ctx l) xs ∧ valid (hide ctx r) ys ↔
    valid ctx (xs ++ ys) ∧ (∀ k ∈ xs, k ∉ l) ∧ (∀ k ∈ ys, k ∉ r) := by
  rw [hidden_exact, hidden_exact]
  unfold valid
  simp only [List.mem_append]
  grind

end LinearForwardScope
#print axioms LinearForwardScope.hidden_exact
#print axioms LinearForwardScope.local_exact
#print axioms LinearForwardScope.substitute
#print axioms LinearForwardScope.shadowed
#print axioms LinearForwardScope.separate_arms

namespace LinearForwardScope

-- 0 forward, 1 other, 2 twice, 3 unrelated pattern key, 4 saved.
-- The saved alias sees the arm binder. The final expression also sees
-- a later declaration named forward. Compute the reference in source order.
def rows : IO Unit := do
  for binder in [0,3] do
    for original in [0,1,2] do
      for replacement in [1,2] do
        for second in [0,1,2] do
          let arm := hide (fun k => decide (k < 2)) [binder]
          let saved := inScope arm 4 (arm original)
          let inner := inScope saved 0 (saved replacement)
          IO.println s!"{binder} {original} {replacement} {second} {supported inner [4,second]}"

end LinearForwardScope

namespace LinearForwardScope

-- Ordered immutable binders in a block. Resolve the tail first when
-- leaving scope, or extend the environment first when entering it.
abbrev Binding := Nat × List Nat

def enterAll (ctx : Context) : List Binding → Context
  | [] => ctx
  | (key, rhs) :: tail => enterAll (inScope ctx key (supported ctx rhs)) tail

def exitAll (targets : List Nat) : List Binding → List Nat
  | [] => targets
  | (key, rhs) :: tail => exitScope (exitAll targets tail) key rhs

theorem resolve_block (ctx : Context) (targets : List Nat) (bindings : List Binding) :
    valid ctx (exitAll targets bindings) ↔ valid (enterAll ctx bindings) targets := by
  induction bindings generalizing ctx with
  | nil => rfl
  | cons b bs ih =>
    obtain ⟨k,rhs⟩ := b
    rw [exitAll, enterAll, substitute, ih]

theorem resolve_arm (ctx : Context) (bound targets : List Nat) (bindings : List Binding) :
    valid (enterAll (hide ctx bound) bindings) targets ↔
    valid ctx (exitAll targets bindings) ∧ ∀ k ∈ exitAll targets bindings, k ∉ bound := by
  rw [← resolve_block, hidden_exact]

end LinearForwardScope
#print axioms LinearForwardScope.resolve_block
#print axioms LinearForwardScope.resolve_arm
