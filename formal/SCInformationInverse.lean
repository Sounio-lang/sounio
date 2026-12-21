import SCInformationContract

/-! A certificate supplies the actual forward and generated trees. Equality
with the canonical inverse is checked by kernel reduction on closed terms. -/
namespace Sounio.SCInformationContract

def synth (e : Term) (givenSide : Bool) : Term :=
  let a := eval 0 0 e
  let b := eval 0 ones e
  if givenSide then .xor .state (.xor (.lit a) (.band .side (.lit (a ^^^ b))))
  else .xor .state (.lit a)

def Inverse (e inv : Term) (givenSide : Bool) : Prop :=
  ∀ s x : BitVec 64, ∀ z : BitVec 64,
    let side := if givenSide then x else z
    eval (eval s x e) side inv = s ∧ eval (eval s side inv) x e = s

private theorem select_xor (a b x : BitVec 64) :
    mux x a b = a ^^^ (x &&& (a ^^^ b)) := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  simp [mux, hi]
  grind

theorem certified_given (e inv : Term) (a : lost e 0 = 0) (b : lost e ones = 0)
    (shape : inv = synth e true) : Inverse e inv true := by
  subst inv
  intro s x z
  simp only [synth, if_true, eval]
  rw [recovery e a b s x, recovery e a b _ x, select_xor]
  simp [BitVec.xor_assoc]

theorem certified_alone (e inv : Term) (a : lost e 0 = 0) (b : lost e ones = 0)
    (c : eval 0 0 e = eval 0 ones e) (shape : inv = synth e false) :
    Inverse e inv false := by
  subst inv
  intro s x z
  simp only [synth, Bool.false_eq_true, if_false, eval]
  refine ⟨unconditional e a b c s x, ?_⟩
  have h := unconditional e a b c (s ^^^ eval 0 0 e) x
  have h' := congrArg (fun w => w ^^^ eval 0 0 e) h
  simpa [BitVec.xor_assoc] using h'

end Sounio.SCInformationContract
