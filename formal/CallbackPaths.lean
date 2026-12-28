namespace CallbackPaths

-- Count one selected binding. A failed certificate denotes no result.
inductive Tree where
  | leaf (uses : Nat)
  | seq (a b : Tree)
  | branch (guard yes no : Tree)
  | short (left right : Tree)

def count : Tree → Option Nat
  | .leaf n => some n
  | .seq a b => do return (← count a) + (← count b)
  | .branch g y n => do
    let c ← count g
    let l ← count y
    let r ← count n
    if l = r then some (c + l) else none
  | .short l r => do
    let a ← count l
    let b ← count r
    if b = 0 then some a else none

inductive Path : Tree → Nat → Prop where
  | leaf (n) : Path (.leaf n) n
  | seq {a b m n} : Path a m → Path b n → Path (.seq a b) (m+n)
  | yes {g y n i j} : Path g i → Path y j → Path (.branch g y n) (i+j)
  | no {g y n i j} : Path g i → Path n j → Path (.branch g y n) (i+j)
  | skip {a b i} : Path a i → Path (.short a b) i
  | take {a b i j} : Path a i → Path b j → Path (.short a b) (i+j)

theorem agrees {t : Tree} {n : Nat} (p : Path t n) :
    ∀ k, count t = some k → n = k := by
  induction p with
  | leaf => simp [count]
  | seq _ _ ha hb | yes _ _ ha hb | no _ _ ha hb | take _ _ ha hb =>
    intro k h
    simp [count, Option.bind_eq_some_iff] at h
    grind
  | skip _ ha =>
    intro k h
    simp [count, Option.bind_eq_some_iff] at h
    grind

theorem exactlyOnce {t : Tree} (ok : count t = some 1) {n} (p : Path t n) :
    n = 1 := agrees p 1 ok

theorem divergent {t : Tree} {n m} (a : Path t n) (b : Path t m) (ne : n ≠ m) :
    count t = none := by
  cases h : count t with
  | none => rfl
  | some k => exact False.elim (ne ((agrees a k h).trans (agrees b k h).symm))

def rows : IO Unit := do
  for a in [0,1,2] do
    for b in [0,1,2] do
      let t := Tree.branch (.leaf 0) (.leaf a) (.leaf b)
      for flag in [false,true] do
        IO.println s!"{a} {b} {flag} {count t == some 1}"

end CallbackPaths
#print axioms CallbackPaths.agrees
#print axioms CallbackPaths.exactlyOnce
#print axioms CallbackPaths.divergent
