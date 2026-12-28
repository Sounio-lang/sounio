import LinearForwardScope

namespace LinearForwardUpdate
open LinearForwardScope

-- Concrete function identities can differ even when their contracts agree.
abbrev Store := Nat → Nat
def write (s : Store) (key value : Nat) : Store := fun k => if k = key then value else s k
def sound (safe : Nat → Prop) (ctx : Context) (s : Store) : Prop :=
  ∀ k, ctx k = true → safe (s k)

-- An assignment reads its chosen source before writing the destination.
-- A snapshot is a write to a fresh key. A later write may reuse a key.
inductive Runs : Store → List Binding → Store → Prop where
  | done (s) : Runs s [] s
  | step {s t : Store} {key source : Nat} {rhs : List Nat} {tail : List Binding}
      (pick : source ∈ rhs)
      (more : Runs (write s key (s source)) tail t) :
      Runs s ((key, rhs) :: tail) t

theorem preserve {safe : Nat → Prop} {ctx : Context} {s t : Store} {steps : List Binding}
    (run : Runs s steps t) (h : sound safe ctx s) :
    sound safe (enterAll ctx steps) t := by
  induction run generalizing ctx with
  | done => exact h
  | @step s t key source rhs tail pick more ih =>
    apply ih
    intro k ok
    by_cases eq : k = key
    · subst k
      simp [inScope, supported, List.all_eq_true] at ok
      simpa [write] using h source (ok source pick)
    · simp [inScope, eq] at ok
      simpa [write, eq] using h k ok

theorem chosen_safe {safe : Nat → Prop} {ctx : Context} {s t : Store}
    {steps : List Binding} {keys : List Nat} {k : Nat}
    (run : Runs s steps t) (h : sound safe ctx s)
    (checked : valid ctx (exitAll keys steps)) (pick : k ∈ keys) : safe (t k) :=
  preserve run h k ((resolve_block ctx keys steps).mp checked k pick)

-- Direct execution in source order, independent of exitAll. Sources are
-- forward, other, twice, the live slot, or its saved initial value.
def rows : IO Unit := do
  for initial in [0,1,2] do
    for next in [0,1,2,3,4] do
      for last in [0,1,2,3,4] do
        for result in [3,4] do
          let read := fun slot key => if key == 3 then slot else if key == 4 then initial else key
          let current := read (read initial next) last
          IO.println s!"{initial} {next} {last} {result} {decide (read current result < 2)}"
end LinearForwardUpdate
#print axioms LinearForwardUpdate.preserve
#print axioms LinearForwardUpdate.chosen_safe

namespace LinearForwardUpdate

-- One primitive source with nonnegative variance in scaled units.
-- Signed coefficients retain shared-source dependence after copying.
def variance (coeff : Int) (v : Nat) : Int := coeff * coeff * (v : Int)

theorem snapshot_covariance (before after : Int) (v : Nat) :
    variance (before - before) v = 0 ∧
    variance (before + after) v =
      variance before v + variance after v + 2 * before * after * (v : Int) := by
  constructor
  · simp [variance]
  · unfold variance
    grind

end LinearForwardUpdate
#print axioms LinearForwardUpdate.snapshot_covariance
