namespace DependentNormalization

-- Pure arithmetic fragment. The native reducer leaves an operation stuck
-- if its result cannot be represented. The modeled step assumes it fits.
inductive Term where
  | lit (x : Int)
  | bin (op : Int → Int → Int) (a b : Term)

open Term

def value : Term → Int
  | lit x => x
  | bin f l r => f (value l) (value r)

def cost : Term → Nat
  | lit _ => 0
  | bin _ l r => cost l + cost r + 1

inductive Step : Term → Term → Prop where
  | head (f x y) : Step (bin f (lit x) (lit y)) (lit (f x y))
  | left {l l'} (f r) : Step l l' → Step (bin f l r) (bin f l' r)
  | right {r r'} (f x) : Step r r' → Step (bin f (lit x) r) (bin f (lit x) r')

theorem reduction {t u} (h : Step t u) :
    value t = value u ∧ cost t = cost u + 1 := by
  induction h with
  | head => simp [value,cost]
  | left _ _ _ ih => simp [value,cost,ih.1,ih.2,Nat.add_right_comm]
  | right _ _ _ ih => simp [value,cost,ih.1,ih.2]

inductive Steps : Nat → Term → Term → Prop where
  | done (t) : Steps 0 t t
  | next {n t u v} : Step t u → Steps n u v → Steps (n+1) t v

theorem account {n t u} (h : Steps n t u) :
    value t = value u ∧ cost t = cost u + n := by
  induction h with
  | done => simp
  | next step _ ih =>
    obtain ⟨eq,spent⟩ := reduction step
    exact ⟨eq.trans ih.1,by omega⟩

theorem finished {n t x} (h : Steps n t (lit x)) :
    x = value t ∧ n = cost t := by
  obtain ⟨eq,spent⟩ := account h
  simp [value,cost] at eq spent
  exact ⟨eq.symm,spent.symm⟩

def pair (x y : Int) :=
  bin (· * ·) (bin (· + ·) (lit x) (lit y)) (bin (· - ·) (lit x) (lit y))

theorem pair_trace (x y : Int) : Steps 3 (pair x y) (lit ((x+y)*(x-y))) :=
  .next (.left _ _ (.head _ _ _))
    (.next (.right _ _ (.head _ _ _)) (.next (.head _ _ _) (.done _)))

def rows : IO Unit := do
  for i in [:17] do
    for j in [:17] do
      IO.println (value (pair ((i:Int)-8) ((j:Int)-8)))

#print axioms reduction
#print axioms account
#print axioms finished
#print axioms pair_trace
end DependentNormalization
