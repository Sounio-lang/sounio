import Init
namespace HistoryPolynomial

abbrev Powers := List (Nat × Nat)

def eval (env : Nat → Int) : Powers → Int
  | [] => 1
  | (k,n)::xs => env k ^ n * eval env xs

-- Order is needed for coefficient collection. The denotation theorem holds
-- even without the ordering side conditions on the two unequal-head steps.
inductive Merge : Powers → Powers → Powers → Prop where
  | leftEnd (ys) : Merge [] ys ys
  | rightEnd (xs) : Merge xs [] xs
  | left {xs ys zs p} : Merge xs ys zs → Merge (p::xs) ys (p::zs)
  | right {xs ys zs p} : Merge xs ys zs → Merge xs (p::ys) (p::zs)
  | same {xs ys zs k i j} : Merge xs ys zs →
      Merge ((k,i)::xs) ((k,j)::ys) ((k,i+j)::zs)

theorem merge_eval (env : Nat → Int) {xs ys zs} (h : Merge xs ys zs) :
    eval env zs = eval env xs * eval env ys := by
  induction h with
  | leftEnd | rightEnd => simp [eval]
  | left _ ih | right _ ih => simp only [eval, ih]; grind
  | same _ ih => simp only [eval, ih, Int.pow_add]; grind

def total (env : Nat → Int) : List (Powers × Int) → Int
  | [] => 0
  | (p,c)::xs => c * eval env p + total env xs

def accumulate (p : Powers) (c : Int) : List (Powers × Int) → List (Powers × Int)
  | [] => [(p,c)]
  | (q,d)::xs => if p = q then (q,d+c)::xs else (q,d)::accumulate p c xs

theorem collect_eval (env : Nat → Int) (p : Powers) (c : Int) (xs) :
    total env (accumulate p c xs) = c * eval env p + total env xs := by
  induction xs with
  | nil => simp [accumulate,total]
  | cons head xs ih =>
    obtain ⟨q,d⟩ := head
    by_cases h : p = q
    · subst q; simp [accumulate,total]; grind
    · simp [accumulate,h,total,ih]; grind

-- A successful row accumulates each product of one left term with
-- the right polynomial. Skipping zero products leaves the same denotation.
abbrev Poly := List (Powers × Int)
inductive Row (p : Powers) (a : Int) : Poly → Poly → Poly → Prop where
  | done (s) : Row p a [] s s
  | skip {q b xs s r} : a*b = 0 → Row p a xs s r → Row p a ((q,b)::xs) s r
  | step {q b xs s r pq} : Merge p q pq →
      Row p a xs (accumulate pq (a*b) s) r → Row p a ((q,b)::xs) s r

theorem row_eval (env : Nat → Int) {p a ys s r} (h : Row p a ys s r) :
    total env r = total env s + a * eval env p * total env ys := by
  induction h with
  | done => simp [total]
  | skip hz _ ih =>
    simp only [total]
    have := Int.mul_eq_zero.mp hz
    grind
  | step hm _ ih =>
    rw [ih, collect_eval, merge_eval env hm]
    simp only [total]
    grind

inductive Product (ys : Poly) : Poly → Poly → Poly → Prop where
  | done (s) : Product ys [] s s
  | step {p a xs s m r} : Row p a ys s m → Product ys xs m r →
      Product ys ((p,a)::xs) s r

theorem product_eval (env : Nat → Int) {xs ys s r} (h : Product ys xs s r) :
    total env r = total env s + total env xs * total env ys := by
  induction h with
  | done => simp [total]
  | step hr _ ih =>
    rw [ih, row_eval env hr]
    simp only [total]
    grind

#print axioms row_eval
#print axioms product_eval

theorem cancel (x y z : Int) : (x+y)*z*x-(z*x)*x-y*(x*z) = 0 := by grind

theorem separate (x y z : Int) : x*x*y - x*x*z = x*x*(y-z) := by grind

#print axioms merge_eval
#print axioms collect_eval
#print axioms cancel
#print axioms separate
-- Separate the obligations of evaluating an expression from its denotation.
-- Equal projected identities coalesce even if their coefficients cancel.
inductive UnionRefs : List Nat → List Nat → List Nat → Prop where
  | leftEnd (ys) : UnionRefs [] ys ys
  | rightEnd (xs) : UnionRefs xs [] xs
  | left {xs ys zs k} : UnionRefs xs ys zs → UnionRefs (k::xs) ys (k::zs)
  | right {xs ys zs k} : UnionRefs xs ys zs → UnionRefs xs (k::ys) (k::zs)
  | same {xs ys zs k} : UnionRefs xs ys zs → UnionRefs (k::xs) (k::ys) (k::zs)

theorem union_mem {xs ys zs} (h : UnionRefs xs ys zs) (id : Nat) :
    id ∈ zs ↔ id ∈ xs ∨ id ∈ ys := by
  induction h <;> simp_all <;> grind

theorem ceilings_preserved {xs ys zs} (h : UnionRefs xs ys zs)
    (charge cap : Nat → Nat) :
    (∀ i ∈ zs, charge i ≤ cap i) ↔
    (∀ i ∈ xs, charge i ≤ cap i) ∧ (∀ i ∈ ys, charge i ≤ cap i) := by
  simp only [union_mem h]
  grind

theorem subtraction_guard (a b : Int)
    (ha : -9223372036854775808 ≤ a ∧ a ≤ 9223372036854775807)
    (hb : -9223372036854775808 ≤ b ∧ b ≤ 9223372036854775807) :
    (if b < 0 then a ≤ 9223372036854775807 + b else -9223372036854775808 + b ≤ a) ↔
    -9223372036854775808 ≤ a-b ∧ a-b ≤ 9223372036854775807 := by
  split <;> omega

#print axioms union_mem
#print axioms ceilings_preserved
#print axioms subtraction_guard


def rows : IO Unit := do
  for degree in [3,4,7,16,31,62] do
    for b in [1,2] do
      for c in [1,2] do
        let x : Int := b
        let y : Int := c
        IO.println s!"{degree} {y^degree} {x^degree - y^degree}"

end HistoryPolynomial
