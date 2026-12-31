import Init

/-! HR11.2. The abstract syntax below starts after parsing and name resolution.
The proof does not verify the compiler or its machine code. -/
namespace Sounio.SCInformationContract

local notation "W" => BitVec 64
def ones : W := BitVec.allOnes 64

private theorem ones_bit (i : Nat) (hi : i < 64) : ones.getLsbD i = true := by
  rw [ones, BitVec.getLsbD_allOnes, decide_eq_true hi]

@[simp] private theorem ones_elem (i : Nat) (hi : i < 64) : ones[i] = true := by
  simpa [hi] using ones_bit i hi

inductive Term where
  | state | side | lit (v : W)
  | xor (a b : Term) | band (a b : Term) | bor (a b : Term)

def eval (s x : W) : Term → W
  | .state => s
  | .side => x
  | .lit v => v
  | .xor a b => eval s x a ^^^ eval s x b
  | .band a b => eval s x a &&& eval s x b
  | .bor a b => eval s x a ||| eval s x b

def mux (k a b : W) := (~~~k &&& a) ||| (k &&& b)

-- Reconstruct any mixed input from the four uniform evaluations.
theorem table (e : Term) (s x : W) :
    eval s x e = mux x (mux s (eval 0 0 e) (eval ones 0 e))
                       (mux s (eval 0 ones e) (eval ones ones e)) := by
  induction e with
  | state | side | lit =>
    apply BitVec.eq_of_getLsbD_eq
    intro i hi
    simp [eval, mux, hi] <;> grind
  | xor a b ha hb | band a b ha hb | bor a b ha hb =>
    simp only [eval]
    rw [ha, hb]
    apply BitVec.eq_of_getLsbD_eq
    intro i hi
    by_cases hs : s.getLsbD i <;> by_cases hx : x.getLsbD i <;> simp [mux, hi] <;> grind

def lost (e : Term) (x : W) := ~~~(eval 0 x e ^^^ eval ones x e)

theorem collision (e : Term) (x : W) (bad : lost e x ≠ 0) :
    ∃ s : W, s ≠ 0 ∧ eval s x e = eval 0 x e := by
  refine ⟨lost e x, bad, ?_⟩
  unfold lost
  have h := table e (~~~(eval 0 x e ^^^ eval ones x e)) x
  have a := table e 0 x
  have b := table e ones x
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  have ha := congrArg (fun w : W => w.getLsbD i) a
  have hb := congrArg (fun w : W => w.getLsbD i) b
  have hh := congrArg (fun w : W => w.getLsbD i) h
  unfold mux at ha
  rw [show ~~~(0 : W) = ones by decide] at ha
  simp [mux, hi] at ha hb hh ⊢
  grind

theorem recovery (e : Term) (a : lost e 0 = 0) (b : lost e ones = 0) (s x : W) :
    eval s x e = s ^^^ mux x (eval 0 0 e) (eval 0 ones e) := by
  rw [table e s x]
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  have ha := congrArg (fun w : W => w.getLsbD i) a
  have hb := congrArg (fun w : W => w.getLsbD i) b
  simp [lost, mux, hi] at ha hb ⊢
  grind

theorem fixed_side (e : Term) (a : lost e 0 = 0) (b : lost e ones = 0) (x s t : W)
    (h : eval s x e = eval t x e) : s = t := by
  rw [recovery e a b s x, recovery e a b t x] at h
  have h' := congrArg (fun w : W => w ^^^ mux x (eval 0 0 e) (eval 0 ones e)) h
  simpa [BitVec.xor_assoc] using h'

theorem unconditional (e : Term) (a : lost e 0 = 0) (b : lost e ones = 0)
    (c : eval 0 0 e = eval 0 ones e) (s x : W) : eval s x e ^^^ eval 0 0 e = s := by
  rw [recovery e a b s x, c]
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  by_cases hs : s.getLsbD i <;> by_cases hx : x.getLsbD i <;> simp [mux, hi] <;> grind

theorem needs_side (e : Term) (a : lost e 0 = 0) (b : lost e ones = 0)
    (c : eval 0 0 e ≠ eval 0 ones e) :
    ∃ t : W, t ≠ 0 ∧ eval t ones e = eval 0 0 e := by
  refine ⟨eval 0 0 e ^^^ eval 0 ones e, ?_, ?_⟩
  · simpa using c
  rw [recovery e a b _ ones]
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  simp [mux, hi] <;> grind

end Sounio.SCInformationContract
