namespace OpenStudy
-- An arm pairs a wire identity with a receiver index.
def route (tag : Nat) : List (Nat × Nat) → Option Nat
  | [] => none
  | (k,r)::xs => if tag = k then some r else route tag xs

theorem dispatch {arms : List (Nat × Nat)} {tag handler : Nat}
    (unique : (arms.map Prod.fst).Nodup) (present : (tag,handler) ∈ arms) :
    route tag arms = some handler := by
  induction arms with
  | nil => simp at present
  | cons a xs ih =>
    obtain ⟨k,r⟩ := a
    simp only [List.map_cons, List.nodup_cons] at unique
    rcases List.mem_cons.mp present with h | h
    · cases h
      simp [route]
    · have ne : tag ≠ k := by
        intro he
        apply unique.1
        exact List.mem_map.mpr ⟨(tag,handler),h,he⟩
      simp [route, ne, ih unique.2 h]

theorem missing {arms : List (Nat × Nat)} {tag : Nat}
    (absent : tag ∉ arms.map Prod.fst) : route tag arms = none := by
  induction arms with
  | nil => rfl
  | cons a xs ih =>
    obtain ⟨k,r⟩ := a
    simp only [List.map_cons, List.mem_cons, not_or] at absent
    simp [route, absent.1, ih absent.2]
structure Packet where
  id : Int
  data : Int
  reason : Nat
  family : Nat

abbrev Runtime := Nat → Packet
-- The receiver on a hit owns the packet. Only the last arm receives
-- metadata, including the reason code even when the ID was invalid.
abbrev Arms := List (Nat × Nat)
inductive Event where
  | transfer (receiver ptr : Nat)
  | abstain (id : Int) (family reason : Nat)
  deriving DecidableEq

def select (r : Runtime) (p : Nat) (arms : Arms) : Event :=
  match route (r p).family arms with
  | some j => .transfer j p
  | none => .abstain (r p).id (r p).family (r p).reason

variable {r : Runtime} {p : Nat} {arms : Arms}

theorem hit (unique : (arms.map Prod.fst).Nodup)
    (j : Nat) (member : ((r p).family,j) ∈ arms) :
    select r p arms = .transfer j p := by
  simp [select,dispatch unique member]

theorem miss (absent : (r p).family ∉ arms.map Prod.fst) :
    select r p arms = .abstain (r p).id (r p).family (r p).reason := by
  simp [select,missing absent]

theorem metadata_only {s : Runtime}
    (idEq : (r p).id = (s p).id) (famEq : (r p).family = (s p).family)
    (whyEq : (r p).reason = (s p).reason) : select r p arms = select s p arms := by
  simp only [select,idEq,famEq,whyEq]
-- The pointer is linear, even if the decision is to abstain. A policy
-- may return a new owner of any family, including the same family.
def consume (r : Runtime) (arms : Arms) : Option Nat → Option (Event × Option Nat)
  | none => none
  | some p => some (select r p arms,none)

theorem once {s : Runtime} {more : Arms} {e : Event} {x y : Option Nat}
    (step : consume r arms x = some (e,y)) : consume s more y = none := by
  cases x <;> simp [consume] at step
  rw [← step.2]
  rfl

abbrev Policy := Event → Runtime × Nat

def evolve (arms : Arms) (f : Policy) (r : Runtime) (p : Nat) :
    List Event → Prop
  | [] => True
  | e::es => consume r arms (some p) = some (e,none) ∧
      evolve arms f (f e).1 (f e).2 es

def trace (arms : Arms) (f : Policy) (r : Runtime) (p : Nat) : Nat → List Event
  | 0 => []
  | n+1 =>
    let e := select r p arms
    e :: trace arms f (f e).1 (f e).2 n

theorem run (f : Policy) (n : Nat) :
    evolve arms f r p (trace arms f r p n) ∧ (trace arms f r p n).length = n := by
  induction n generalizing r p with
  | zero => exact ⟨trivial,rfl⟩
  | succ n ih =>
    let e := select r p arms
    obtain ⟨valid,len⟩ := ih (r:=(f e).1) (p:=(f e).2)
    exact ⟨⟨rfl,valid⟩,congrArg Nat.succ len⟩

theorem deterministic (f : Policy) (es : List Event) (h : evolve arms f r p es) :
    es = trace arms f r p es.length := by
  induction es generalizing r p with
  | nil => rfl
  | cons e es ih =>
    obtain ⟨step,rest⟩ := h
    simp only [consume,Option.some.injEq,Prod.mk.injEq] at step
    have eq := step.1
    subst e
    exact congrArg (List.cons _) (ih rest)

-- Independent replay. The contingency table is independent when the
-- diagonal products agree. The consumer has no receiver for rise.
def decide (n : Nat) (previous : Int) : Int :=
  if previous < 0 then (if 2*6 = 4*3 then 1 else 0)
  else if previous = 1 then 0
  else if 2*(n%8) ≤ 10 then 2*(n%8 : Nat) else -2

def rows : IO Unit := do
  let mut previous := (0:Int)
  for n in List.range 10004 do
    previous := decide n previous
    IO.println s!"{10000000+n} {previous}"

#print axioms dispatch
#print axioms missing
#print axioms hit
#print axioms miss
#print axioms metadata_only
#print axioms once
#print axioms run
#print axioms deterministic
end OpenStudy
