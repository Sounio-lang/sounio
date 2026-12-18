import Init

/-! HR11.4. Explicit wrapping operations on BitVec 64. Both orders of
literal multiplication are represented so the tree preserves the source. -/
namespace Sounio.SCInformationAffine

local notation "W" => BitVec 64

inductive Term where
  | state | side | lit (v : W)
  | add (l r : Term) | sub (l r : Term)
  | left (k : W) (r : Term) | right (l : Term) (k : W)

def eval (s x : W) : Term → W
  | .state => s
  | .side => x
  | .lit v => v
  | .add l r => eval s x l + eval s x r
  | .sub l r => eval s x l - eval s x r
  | .left k r => k * eval s x r
  | .right l k => eval s x l * k

structure Form where
  a : W
  b : W
  c : W

def normalize : Term → Form
  | .state => ⟨1, 0, 0⟩
  | .side => ⟨0, 1, 0⟩
  | .lit v => ⟨0, 0, v⟩
  | .add l r =>
    let u := normalize l
    let v := normalize r
    ⟨u.a + v.a, u.b + v.b, u.c + v.c⟩
  | .sub l r =>
    let u := normalize l
    let v := normalize r
    ⟨u.a - v.a, u.b - v.b, u.c - v.c⟩
  | .left k r =>
    let v := normalize r
    ⟨k * v.a, k * v.b, k * v.c⟩
  | .right l k =>
    let u := normalize l
    ⟨u.a * k, u.b * k, u.c * k⟩

theorem normalized (e : Term) (s x : W) :
    eval s x e = (normalize e).a * s + ((normalize e).b * x + (normalize e).c) := by
  induction e <;> simp only [eval, normalize] <;> grind

-- The compiler uses six wrapping Newton steps. Square the error at
-- each step, tracking its factor of two separately from its quotient.
def step (a k : W) := k * (2 - a * k)
private theorem liftUnit (a k m r : W) (h : 1 - k * a = m * r) :
    1 - step a k * a = (m * m) * (r * r) := by
  have h' : 1 - step a k * a = (1 - k * a) * (1 - k * a) := by unfold step; grind
  rw [h', h]
  grind

def newton (a : W) : Nat → W
  | 0 => 1
  | n+1 => step a (newton a n)

theorem odd_unit (a q : W) (odd : a = 2 * q + 1) : newton a 6 * a = 1 := by
  have h0 : 1 - newton a 0 * a = 2 * (-q) := by simp only [newton]; grind
  have h1 := liftUnit _ _ _ _ h0
  have h2 := liftUnit _ _ _ _ h1
  have h3 := liftUnit _ _ _ _ h2
  have h4 := liftUnit _ _ _ _ h3
  have h5 := liftUnit _ _ _ _ h4
  have h6 := liftUnit _ _ _ _ h5
  have hz : 1 - newton a 6 * a = 0 := by
    exact h6.trans (by simp)
  exact (show ∀ t : W, 1 - t = 0 → t = 1 by grind) _ hz

def synth (f : Form) (k : W) (givenSide : Bool) : Term :=
  let offset := if givenSide then .add (.left f.b .side) (.lit f.c) else Term.lit f.c
  .left k (.sub .state offset)

def Inverse (e inv : Term) (givenSide : Bool) : Prop :=
  ∀ s x z : W, let side := if givenSide then x else z
    eval (eval s x e) side inv = s ∧ eval (eval s side inv) x e = s

private theorem cancel (a k y t : W) (h : k * a = 1) :
    k * (a * y + t - t) = y ∧ a * (k * (y - t)) + t = y := by
  have h' : a * k = 1 := by rw [BitVec.mul_comm, h]
  simp [BitVec.add_sub_cancel, ← BitVec.mul_assoc, h, h', BitVec.sub_add_cancel]

theorem certified (e inv : Term) (givenSide : Bool) (k : W)
    (unit : k * (normalize e).a = 1)
    (side : givenSide = true ∨ (normalize e).b = 0)
    (shape : inv = synth (normalize e) k givenSide) :
    Inverse e inv givenSide := by
  subst inv
  intro s x z
  cases givenSide with
  | true =>
    simp only [synth, if_true, eval]
    rw [normalized e s x, normalized e _ x]
    exact cancel _ _ _ _ unit
  | false =>
    have hb : (normalize e).b = 0 := by simpa using side
    simp only [synth, Bool.false_eq_true, if_false, eval]
    rw [normalized e s x, normalized e _ x]
    simpa [hb] using cancel _ _ s (normalize e).c unit

theorem fixed_collision (e : Term) (d : W) (hd : d ≠ 0) (h : (normalize e).a * d = 0) :
    d ≠ 0 ∧ eval d 0 e = eval 0 0 e := by
  exact ⟨hd, by rw [normalized e d, normalized e 0]; simp [h]⟩

theorem even_collision (e : Term) (q : W) (even : (normalize e).a = 2 * q) :
    eval 9223372036854775808 0 e = eval 0 0 e := by
  have h : (normalize e).a * 9223372036854775808 = 0 := by
    rw [even, BitVec.mul_comm 2 q, BitVec.mul_assoc, show (2 : W) * 9223372036854775808 = 0 by decide]
    simp
  exact (fixed_collision e _ (by decide) h).2

theorem side_collision (e : Term) (h : (normalize e).b ≠ 0) :
    (normalize e).b ≠ 0 ∧ eval (normalize e).b (-(normalize e).a) e = eval 0 0 e := by
  refine ⟨h, ?_⟩
  rw [normalized e _ _, normalized e 0 0]
  grind

end Sounio.SCInformationAffine
