import Det.Binary32ExactCertificate

namespace Det.Binary32

/-- A policy sees the zero-based step number and all words, newest first.
The initial words do not count as steps. Tininess has exactly the cases A and B. -/
abbrev Choice := Nat → List Bits → Tininess

def allA : Choice := fun _ _ => A
def allB : Choice := fun _ _ => B

def chosenWord (rest : RefSem) (p : Choice) (i : Nat) (xs : List Bits) (f : Step) : Bits :=
  let c := f xs
  rules (p i xs) rest c.1 c.2

def mixedHistory (rest : RefSem) (p : Choice) : List Step → List Bits → Nat → List Bits
  | [], xs, _ => xs
  | f :: fs, xs, i =>
    mixedHistory rest p fs (chosenWord rest p i xs f :: xs) (i+1)

def mixedClean (rest : RefSem) (p : Choice) : List Step → List Bits → Nat → Prop
  | [], _, _ => True
  | f :: fs, xs, i =>
    separates (f xs).1 (f xs).2 = false ∧
    mixedClean rest p fs (chosenWord rest p i xs f :: xs) (i+1)

variable (rest : RefSem) (fs : List Step) (xs : List Bits)

theorem constant_history (t : Tininess) (i : Nat) :
    mixedHistory rest (fun _ _ => t) fs xs i = history (rules t rest) fs xs := by
  induction fs generalizing xs i with
  | nil => rfl
  | cons f fs ih => exact ih _ (i+1)

theorem allA_history : mixedHistory rest allA fs xs 0 = history (rules A rest) fs xs :=
  constant_history rest fs xs A 0

theorem allB_history : mixedHistory rest allB fs xs 0 = history (rules B rest) fs xs :=
  constant_history rest fs xs B 0

theorem allA_clean (i : Nat) :
    mixedClean rest allA fs xs i ↔ noHits (rules A rest) fs xs := by
  induction fs generalizing xs i with
  | nil => exact Iff.rfl
  | cons f fs ih =>
    rw [mixedClean, noHits]
    exact and_congr_right fun _ => ih _ (i+1)

private theorem clean_word (c : Call) (h : separates c.1 c.2 = false) (t : Tininess) :
    rules t rest c.1 c.2 = rules A rest c.1 c.2 := by
  cases t
  · rfl
  · symm
    apply Decidable.byContradiction
    intro ne
    have hit := (separates_iff rest c.1 c.2).2 ne
    simp [h] at hit

/-- P2. The witness supplies only its own clean calls. Equal words keep the
next operand selector on exactly the same input for both policies. -/
theorem clean_replay (p q : Choice) (i : Nat) (h : mixedClean rest p fs xs i) :
    mixedHistory rest p fs xs i = mixedHistory rest q fs xs i ∧
    mixedClean rest q fs xs i := by
  induction fs generalizing xs i with
  | nil => exact ⟨rfl, trivial⟩
  | cons f fs ih =>
    rw [mixedClean] at h
    have eq : chosenWord rest p i xs f = chosenWord rest q i xs f :=
      (clean_word rest (f xs) h.1 (p i xs)).trans (clean_word rest (f xs) h.1 (q i xs)).symm
    have tail := ih _ (i+1) h.2
    rw [mixedHistory, mixedHistory, mixedClean, ← eq]
    exact ⟨tail.1, h.1, tail.2⟩

theorem some_clean_iff_all_clean :
    (∃ p, mixedClean rest p fs xs 0) ↔ ∀ p, mixedClean rest p fs xs 0 := by
  constructor
  · rintro ⟨p,h⟩ q
    exact (clean_replay rest fs xs p q 0 h).2
  · exact fun h => ⟨allA, h allA⟩

/-- P1. Necessity uses just the two constant policies. -/
theorem choice_independence :
    (∀ p q, mixedHistory rest p fs xs 0 = mixedHistory rest q fs xs 0) ↔
      noHits (rules A rest) fs xs := by
  constructor
  · intro h
    apply (history_exact rest fs xs).1
    rw [← allA_history, ← allB_history]
    exact h allA allB
  · intro h p q
    have clean := (allA_clean rest fs xs 0).2 h
    have eq := fun r => (clean_replay rest fs xs allA r 0 clean).1
    exact (eq p).symm.trans (eq q)

/-- Evaluate the next word after executing precisely the given prefix. -/
def nextWord (rest : RefSem) (p : Choice) (pre : List Step) (xs : List Bits) (f : Step) :=
  chosenWord rest p pre.length (mixedHistory rest p pre xs 0) f

theorem first_choice_divergence (hit : ¬ noHits (rules A rest) fs xs) :
    ∃ pre f post, fs = pre ++ f :: post ∧ noHits (rules A rest) pre xs ∧
      separates (f (history (rules A rest) pre xs)).1 (f (history (rules A rest) pre xs)).2 = true ∧
      (∀ p, mixedHistory rest p pre xs 0 = history (rules A rest) pre xs) ∧
      nextWord rest allA pre xs f ≠ nextWord rest allB pre xs f := by
  obtain ⟨pre,f,post,eq,clean,sep⟩ := first_hit_exists rest fs xs hit
  refine ⟨pre,f,post,eq,clean,sep,?_,?_⟩
  · intro p
    exact ((choice_independence rest pre xs).2 clean p allA).trans (allA_history rest pre xs)
  · unfold nextWord
    rw [allA_history, allB_history]
    exact (first_divergence rest pre f xs clean sep).2

section Generic
universe u v
variable {C : Type u} {W : Type v}

/-- Relational execution. No global selector or inhabitance assumption is needed. -/
def Runs (allowed : C → W → Prop) : List (List W → C) → List W → List W → Prop
  | [], xs, ys => ys = xs
  | f :: fs, xs, ys => ∃ w, allowed (f xs) w ∧ Runs allowed fs (w :: xs) ys

/-- The answer itself witnesses existence. Uniqueness is local to this call. -/
def singletonAnswer (allowed : C → W → Prop) (c : C) (w : W) : Prop :=
  allowed c w ∧ ∀ z, allowed c z → z = w

theorem singleton_run_unique (allowed : C → W → Prop) (steps : List (List W → C))
    (initial result : List W) (h : Runs (singletonAnswer allowed) steps initial result) :
    ∀ ys, Runs allowed steps initial ys ↔ ys = result := by
  induction steps generalizing initial with
  | nil =>
    rw [Runs] at h
    subst result
    exact fun _ => Iff.rfl
  | cons f steps ih =>
    rw [Runs] at h
    obtain ⟨w,⟨hw,unique⟩,tail⟩ := h
    intro ys
    rw [Runs]
    constructor
    · rintro ⟨z,hz,run⟩
      rw [unique z hz] at run
      exact (ih _ tail ys).1 run
    · exact fun eq => ⟨w,hw,(ih _ tail ys).2 eq⟩

end Generic

def productStep (a b : Bits) : Step := fun _ => (.mul, [a,b])

theorem separating_example :
    let fs := [productStep 0x00800001 0x3f7ffffe]
    ¬ mixedClean rest allA fs [] 0 ∧
      mixedHistory rest allA fs [] 0 ≠ mixedHistory rest allB fs [] 0 := by
  dsimp only
  have hit : separates .mul [0x00800001,0x3f7ffffe] = true := by decide
  constructor
  · intro h
    have h' : separates .mul [0x00800001,0x3f7ffffe] = false := h.1
    simp [hit] at h'
  · intro eq
    rw [allA_history, allB_history] at eq
    have h := (history_exact rest _ _).1 eq
    have h' : separates .mul [0x00800001,0x3f7ffffe] = false := h.1
    simp [hit] at h'

theorem clean_example :
    let fs := [productStep 0x00800000 0x3f800000]
    (∀ p, mixedClean rest p fs [] 0) ∧
      ∀ p q, mixedHistory rest p fs [] 0 = mixedHistory rest q fs [] 0 :=
  ⟨fun _ => ⟨minimum_times_one, trivial⟩,
    (choice_independence rest _ []).2 ⟨minimum_times_one, trivial⟩⟩

#print axioms constant_history
#print axioms allA_history
#print axioms allB_history
#print axioms allA_clean
#print axioms clean_word
#print axioms clean_replay
#print axioms some_clean_iff_all_clean
#print axioms choice_independence
#print axioms first_choice_divergence
#print axioms singleton_run_unique
#print axioms separating_example
#print axioms clean_example

end Det.Binary32
