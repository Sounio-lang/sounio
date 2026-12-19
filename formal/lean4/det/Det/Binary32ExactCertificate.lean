import Det.Binary32TwoRules

namespace Det.Binary32

def inWindow : V → Bool
  | .fin _ m e => decide (0 < m ∧ window m e)
  | _ => false

private theorem inWindow_iff (v : V) :
    inWindow v = true ↔ roundV A v ≠ roundV B v := by
  rw [roundV_separates]
  cases v <;> simp [inWindow, exactWindow]

def separates : Prim → List Bits → Bool
  | .mul, [a,b] => inWindow (prodV (decode a) (decode b))
  | .fma, [a,b,c] => inWindow (sumV (prodV (decode a) (decode b)) (decode c))
  | _, _ => false

theorem separates_iff (rest : RefSem) (p : Prim) (xs : List Bits) :
    separates p xs = true ↔ rules A rest p xs ≠ rules B rest p xs := by
  unfold separates
  split
  · exact inWindow_iff _
  · exact inWindow_iff _
  · rename_i h₁ h₂
    by_cases hp : p = .mul ∨ p = .fma
    · rcases hp with rfl | rfl <;> unfold rules method <;> split <;> simp_all
    · have h := clear_call rest (p,xs) (fun hh => (hp hh).elim)
      simp_all

private abbrev answer (r : RefSem) (c : Call) := r c.1 c.2

def noHits (r : RefSem) : List Step → List Bits → Prop
  | [], _ => True
  | f :: fs, xs => separates (f xs).1 (f xs).2 = false ∧
      noHits r fs (answer r (f xs) :: xs)

private theorem recover (r : RefSem) (fs : List Step) (xs : List Bits) :
    (history r fs xs).drop fs.length = xs := by
  induction fs generalizing xs with
  | nil => rfl
  | cons f fs ih =>
    simp only [history, List.length_cons, List.drop_succ, ih, List.tail_cons]

theorem history_exact (rest : RefSem) (fs : List Step) (xs : List Bits) :
    history (rules A rest) fs xs = history (rules B rest) fs xs ↔
    noHits (rules A rest) fs xs := by
  induction fs generalizing xs with
  | nil => simp [history, noHits]
  | cons f fs ih =>
    let c := f xs
    have hx := separates_iff rest c.1 c.2
    change (history _ fs (answer _ c :: xs) = history _ fs (answer _ c :: xs)) ↔
      separates c.1 c.2 = false ∧ _
    constructor
    · intro eq
      have hh := congrArg (List.drop fs.length) eq
      rw [recover, recover] at hh
      have he := (List.cons.inj hh).1
      refine ⟨by simpa [he, answer] using (show separates c.1 c.2 = false by
        cases h : separates c.1 c.2 <;> simp_all [answer]), ?_⟩
      apply (ih _).1
      rwa [← he] at eq
    · rintro ⟨h, tail⟩
      have he : answer (rules A rest) c = answer (rules B rest) c := by
        simpa [h, answer] using hx.symm.not
      rw [← he]
      exact (ih _).2 tail

/-- A clean prefix may have any length, including zero. -/
theorem first_divergence (rest : RefSem) (pre : List Step) (f : Step) (xs : List Bits)
    (clean : noHits (rules A rest) pre xs)
    (hit : let c := f (history (rules A rest) pre xs); separates c.1 c.2 = true) :
    history (rules A rest) pre xs = history (rules B rest) pre xs ∧
    answer (rules A rest) (f (history (rules A rest) pre xs)) ≠
    answer (rules B rest) (f (history (rules B rest) pre xs)) := by
  have eq := (history_exact rest pre xs).2 clean
  exact ⟨eq, by rw [← eq]; exact (separates_iff rest _ _).1 hit⟩

theorem term_exact (rest : RefSem) (vendor : Nat → List Bits → Bits) (env : Env) (e : Term) :
    let calls := (termTrace (rules A rest) vendor env e).calls
    (eval ⟨rules A rest,vendor⟩ env e = eval ⟨rules B rest,vendor⟩ env e ∧
     ∀ c ∈ calls, answer (rules A rest) c = answer (rules B rest) c) ↔
    ∀ c ∈ calls, separates c.1 c.2 = false := by
  dsimp only
  have localEq (c : Call) : answer (rules A rest) c = answer (rules B rest) c ↔
      separates c.1 c.2 = false := by
    have h := separates_iff rest c.1 c.2
    cases hs : separates c.1 c.2 <;> simp_all [answer]
  constructor
  · exact fun h c hc => (localEq c).1 (h.2 c hc)
  · intro h
    have agree := fun c hc => (localEq c).2 (h c hc)
    exact ⟨(termTrace _ vendor env e).replay _ agree, agree⟩

def discarded : Term := .letIn 0 (.prim .mul [.f32Lit 0x00800001,.f32Lit 0x3f7ffffe]) (.f32Lit 0)

theorem discarded_typed (Γ : TyEnv) : HasType Γ discarded Ty.f32Det :=
  .letIn (.prim rfl (.cons .f32Lit (.cons .f32Lit .nil))) .f32Lit

theorem discarded_hit (rest : RefSem) (vendor : Nat → List Bits → Bits) (env : Env) :
    eval ⟨rules A rest,vendor⟩ env discarded = eval ⟨rules B rest,vendor⟩ env discarded ∧
    ∃ c ∈ (termTrace (rules A rest) vendor env discarded).calls, separates c.1 c.2 = true := by
  refine ⟨rfl, ⟨(.mul,[0x00800001,0x3f7ffffe]), ?_, by decide⟩⟩
  change _ ∈ [(_,_)]
  simp

#print axioms separates_iff
#print axioms history_exact
#print axioms first_divergence
#print axioms term_exact
#print axioms discarded_typed
#print axioms discarded_hit
end Det.Binary32
