namespace MutableFacts

-- A binder identifies a declaration position, not a spelling. A reference
-- resolves this position when it is bound. Unknown represents no proof.
abbrev Facts := Nat → Option Int
abbrev Scope := String → Nat

def store (s : Facts) (dst : Nat) (v : Option Int) : Facts :=
  fun k => if k = dst then v else s k

def shadow (env : Scope) (x : String) (fresh : Nat) : Scope :=
  fun y => if y = x then fresh else env y

theorem written (s : Facts) (dst : Nat) (v : Option Int) :
    store s dst v dst = v := by simp [store]

theorem separate (s : Facts) (dst k : Nat) (v : Option Int) (h : k ≠ dst) :
    store s dst v k = s k := by simp [store, h]

theorem hidden (s : Facts) (env : Scope) (x : String) (fresh : Nat)
    (h : fresh ≠ env x) (v : Option Int) :
    store s (env x) v (shadow env x fresh x) = s fresh ∧
    store s (env x) v (env x) = v := by
  simp [shadow, store, h]

theorem escaped (s : Facts) (dst : Nat) (n : Int) :
    store s dst none dst ≠ some n := by simp [store]

theorem recover (s : Facts) (dst : Nat) (n : Int) :
    store (store s dst none) dst (some n) = store s dst (some n) := by
  funext k
  by_cases h : k = dst <;> simp [store, h]

inductive Op where
  | set | add | sub | mul | div | rem | xor

def symbol : Op → String
  | .set => "="
  | .add => "+="
  | .sub => "-="
  | .mul => "*="
  | .div => "/="
  | .rem => "%="
  | .xor => "^="

-- The matrix uses nonnegative operands. For xor only that fragment is
-- modeled. Signed division and remainder truncate toward zero.
def eval (op : Op) (x y : Int) : Option Int :=
  match op with
  | .set => some y
  | .add => some (x + y)
  | .sub => some (x - y)
  | .mul => some (x * y)
  | .div => if y = 0 then none else some (x.tdiv y)
  | .rem => if y = 0 then none else some (x.tmod y)
  | .xor => if x < 0 ∨ y < 0 then none else some (Int.ofNat (x.toNat ^^^ y.toNat))

def checked (op : Op) (x y : Int) : Option Int := do
  let n ← eval op x y
  if -(2^63) ≤ n ∧ n < 2^63 then some n else none

theorem fits (op : Op) (x y n : Int) (ok : checked op x y = some n) :
    eval op x y = some n ∧ -(2^63) ≤ n ∧ n < 2^63 := by
  cases h : eval op x y with
  | none => simp [checked,h] at ok
  | some m =>
    simp [checked,h] at ok
    obtain ⟨bound,rfl⟩ := ok
    exact ⟨rfl, bound⟩

theorem zeroDivisor (x : Int) :
    checked .div x 0 = none ∧ checked .rem x 0 = none := by simp [checked,eval]

def rows : IO Unit := do
  for (op,y) in [(Op.set,0),(.set,3),(.add,0),(.add,3),(.sub,3),(.sub,1),
      (.mul,0),(.mul,2),(.div,4),(.div,1),(.rem,3),(.rem,2),(.xor,3),(.xor,1)] do
    let some v := checked op 3 y | throw (IO.userError "invalid row")
    IO.println s!"{symbol op} {y} {if v == 0 then "E056" else toString (12 / v)}"

end MutableFacts
#print axioms MutableFacts.written
#print axioms MutableFacts.separate
#print axioms MutableFacts.hidden
#print axioms MutableFacts.escaped
#print axioms MutableFacts.recover
#print axioms MutableFacts.fits
#print axioms MutableFacts.zeroDivisor

namespace MutableFacts
abbrev Links := Nat → Option Nat

def follow (edges : Links) (root : Nat) : Nat → Option Nat
  | 0 => some root
  | n+1 => (edges root).bind fun next => follow edges next n

def redirect (edges : Links) (root to : Nat) : Links :=
  fun i => if i = root then some to else edges i

theorem redirected (edges : Links) (root to : Nat) :
    follow (redirect edges root to) root 1 = some to := by
  simp [follow, redirect]

theorem double (edges : Links) (root mid dst : Nat)
    (first : edges root = some mid) (second : edges mid = some dst) :
    follow edges root 2 = some dst := by
  simp [follow, first, second]

theorem missing (edges : Links) (root n : Nat) (h : edges root = none) :
    follow edges root (n+1) = none := by simp [follow, h]

def exitLink (start : Nat) (a b : Option Nat) : Option Nat :=
  if a = b then (match a with | some d => if d < start then some d else none | none => none) else none

theorem retained (start dest : Nat) (a b : Option Nat)
    (ok : exitLink start a b = some dest) :
    a = some dest ∧ b = some dest ∧ dest < start := by
  unfold exitLink at ok
  split at ok
  · subst b
    cases a with
    | none => contradiction
    | some p =>
      by_cases h : p < start
      · simp [h] at ok
        subst dest
        exact ⟨rfl, rfl, h⟩
      · simp [h] at ok
  · contradiction
end MutableFacts
#print axioms MutableFacts.redirected
#print axioms MutableFacts.double
#print axioms MutableFacts.missing
#print axioms MutableFacts.retained

namespace MutableFacts

def escapes (marks : List Nat) (origin target : Nat) : Bool :=
  marks.any fun start => decide (origin < start ∧ start ≤ target)

theorem rejectedIff (marks : List Nat) (origin target : Nat) :
    escapes marks origin target = true ↔
      ∃ start ∈ marks, origin < start ∧ start ≤ target := by
  simp [escapes]

theorem survives (marks : List Nat) (origin target : Nat)
    (accepted : escapes marks origin target = false) :
    ∀ start ∈ marks, origin < start → target < start := by
  intro start member outer
  apply Nat.lt_of_not_le
  intro h
  have bad := (rejectedIff marks origin target).mpr
    ⟨start, member, outer, h⟩
  rw [accepted] at bad
  contradiction

end MutableFacts
#print axioms MutableFacts.rejectedIff
#print axioms MutableFacts.survives
