import SCInformationPipeline

/-! HR12.0: an abstract single-CU frame at the tag boundary.
The array implementation, access control and bus protocol are outside this model. -/
namespace Sounio.SCInformationFrame
open SCInformationPipeline SCInformationRecovery SCInformationAffine
local notation "Word" => BitVec 64

abbrev Data (n : Nat) := Fin n → Word
abbrev State (n : Nat) := Option (Data n)

-- A rejected operation leaves state unchanged and returns no payload.
def step {n : Nat} (stages : List Term) (save undo : Tree)
    (live : State n) (op : Nat) (input : Data n) (side : Word) :
    State n × Option (Data n) :=
  match live, op with
  | none, 0 => (some (fun i => run (input i) 0 0 save),
                some (fun i => execute stages (input i) side))
  | some tags, 1 => (none, some (fun i => run (input i) side (tags i) undo))
  | _, _ => (live, none)

theorem reject {n : Nat} (stages : List Term) (save undo : Tree)
    (live : State n) (op : Nat) (input : Data n) (x : Word)
    (bad : op > 1 ∨ (op = 1 ↔ live.isSome = false)) :
    step stages save undo live op input x = (live, none) := by
  cases live <;> cases op with
  | zero => simp_all [step]
  | succ op => cases op <;> simp_all [step]

theorem roundtrip {n d : Nat} {stages : List Term} {save undo : Tree}
    {givenSide : Bool} (proof : GlobalOptimal stages save undo d givenSide)
    (input : Data n) (x : Word) :
    let f := step stages save undo none 0 input x
    (∀ i, (run (input i) 0 0 save).toNat < 2^d) ∧
    f.2 = some (fun i => execute stages (input i) x) ∧
    step stages save undo f.1 1 (f.2.getD (fun _ => 0)) x = (none, some input) := by
  refine ⟨fun i => (proof.1 (input i) x x).1, rfl, ?_⟩
  simp only [step, Option.getD_some, Prod.mk.injEq, true_and, Option.some.injEq]
  funext i
  simpa using (proof.1 (input i) x x).2

-- The HLS inverse joins the fields with bitwise OR. This proof does
-- not require a carry-propagating addition or a side-word register.
theorem join (d : Nat) (hd : d ≤ 64) (s a offset k : Word)
    (scale : k * a = BitVec.twoPow 64 d) :
    ((k * (a * s + offset - offset)) >>> d) |||
      ((s >>> (64-d)) <<< (64-d)) = s := by
  rw [BitVec.add_sub_cancel, ← BitVec.mul_assoc, scale, BitVec.mul_comm,
      ← BitVec.shiftLeft_eq_mul_twoPow]
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  by_cases h : i < 64 - d
  · have low : d + i < 64 := by omega
    simp [h, hi, low]
  · have high : 64 - d + (i - (64-d)) = i := by omega
    rw [BitVec.getLsbD_or, BitVec.getLsbD_ushiftRight,
        BitVec.getLsbD_of_ge _ _ (by omega)]
    simp [h, hi, high]

end Sounio.SCInformationFrame
