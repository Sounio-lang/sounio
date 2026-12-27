import SCInformationAffine

/-! HR11.5. Width counts information in a fixed-size auxiliary channel.
All states are allowed and the side word is fixed for the lower bound. -/
namespace Sounio.SCInformationRecovery
open Sounio.SCInformationAffine
local notation "W" => BitVec 64

private theorem split_size (d : Nat) (hd : d ≤ 64) :
    2^d * 2^(64-d) = (2^64 : Nat) := by
  rw [← Nat.pow_add, Nat.add_sub_of_le hd]

theorem tag_range (s : W) (d : Nat) (hd : d ≤ 64) :
    (s >>> (64-d)).toNat < 2^d := by
  rw [BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow,
      Nat.div_lt_iff_lt_mul (Nat.pow_pos (by decide)), split_size d hd]
  exact s.isLt

theorem reassemble (s : W) (d : Nat) (hd : d ≤ 64) :
    ((BitVec.ofNat 64 (2^d) * s) >>> d) +
      (s >>> (64-d)) * BitVec.ofNat 64 (2^(64-d)) = s := by
  have lo : ((BitVec.ofNat 64 (2^d) * s) >>> d).toNat = s.toNat % 2^(64-d) := by
    rw [BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow, BitVec.toNat_mul,
        BitVec.toNat_ofNat, Nat.mod_mul_mod, ← split_size d hd, Nat.mul_mod_mul_left,
        Nat.mul_div_cancel_left _ (Nat.pow_pos (by decide))]
  have h := congrArg (BitVec.ofNat 64) (Nat.mod_add_div s.toNat (2^(64-d)))
  rw [Nat.mul_comm (2^(64-d)), BitVec.ofNat_add, BitVec.ofNat_mul, ← lo,
      ← Nat.shiftRight_eq_div_pow, ← BitVec.toNat_ushiftRight] at h
  simpa only [BitVec.ofNat_toNat, BitVec.setWidth_eq] using h

private theorem count_injection {n m : Nat} (f : Fin n → Fin m) (hf : Function.Injective f) :
    n ≤ m := by
  have distinct : ((List.finRange n).map f).Nodup :=
    List.Pairwise.map f (fun _ _ h e => h (hf e)) (List.nodup_finRange n)
  have sub : (List.finRange n).map f ⊆ List.finRange m :=
    fun x _ => List.mem_finRange x
  simpa using distinct.length_le_of_subset sub

-- Even an arbitrary encoder chosen for a specific x must separate
-- 2^d states with the same output. It need not use high bits.
theorem lower_bound (e : Term) (d : Nat) (hd : d ≤ 64)
    (kill : (normalize e).a * BitVec.ofNat 64 (2^(64-d)) = 0)
    (x : W) (n : Nat) (save : W → Fin n) (undo : W → Fin n → W)
    (ok : ∀ s, undo (eval s x e) (save s) = s) : 2^d ≤ n := by
  let stride := 2^(64-d)
  let state := fun j : Fin (2^d) => BitVec.ofNat 64 (j.val * stride)
  have exactNat (j : Fin (2^d)) : (state j).toNat = j.val * stride := by
    have h := Nat.mul_lt_mul_of_pos_right j.isLt (show 0 < stride from Nat.pow_pos (by decide))
    rw [show 2^d * stride = 2^64 from split_size d hd] at h
    exact Nat.mod_eq_of_lt h
  have same (j : Fin (2^d)) : eval (state j) x e = eval 0 x e := by
    rw [normalized e (state j), normalized e 0]
    unfold state stride
    rw [BitVec.ofNat_mul, BitVec.mul_comm (BitVec.ofNat 64 j.val), ← BitVec.mul_assoc, kill]
    simp
  apply count_injection (fun j => save (state j))
  intro i j hij
  have eq : state i = state j := by
    calc
      _ = undo (eval (state i) x e) (save (state i)) := (ok _).symm
      _ = undo (eval (state j) x e) (save (state j)) := by rw [same i, same j, show save (state i) = save (state j) from hij]
      _ = state j := ok _
  have h := congrArg BitVec.toNat eq
  rw [exactNat i, exactNat j] at h
  exact Fin.ext (Nat.eq_of_mul_eq_mul_right (show 0 < stride from Nat.pow_pos (by decide)) h)

-- Actual generated operations. The first argument is the input for
-- the record tree and the observed output for the recovery tree.
inductive Tree where
  | arg | side | tag | lit (v : W)
  | add (l r : Tree) | sub (l r : Tree) | mul (l r : Tree)
  | shr (l : Tree) (n : Nat)

def run (s x t : W) : Tree → W
  | .arg => s
  | .side => x
  | .tag => t
  | .lit v => v
  | .add l r => run s x t l + run s x t r
  | .sub l r => run s x t l - run s x t r
  | .mul l r => run s x t l * run s x t r
  | .shr l n => run s x t l >>> n

def recorder (d : Nat) : Tree :=
  if d = 0 then .lit 0 else if d = 64 then .arg else .shr .arg (64-d)

def decoder (f : Form) (d : Nat) (k : W) (givenSide : Bool) : Tree :=
  let offset : Tree := if givenSide then .add (.mul (.lit f.b) .side) (.lit f.c) else .lit f.c
  let product := Tree.mul (.lit k) (.sub .arg offset)
  if d = 64 then .tag else if d = 0 then product else
    .add (.shr product d) (.mul .tag (.lit (BitVec.ofNat 64 (2^(64-d)))))

theorem record_eq (s : W) (d : Nat) :
    run s 0 0 (recorder d) = s >>> (64-d) := by
  unfold recorder
  split
  · subst d
    exact (BitVec.ushiftRight_eq_zero (by decide : 64 ≤ 64)).symm
  split
  · subst d
    exact (BitVec.ushiftRight_zero s).symm
  rfl

def Optimal (e : Term) (save undo : Tree) (d : Nat) (givenSide : Bool) : Prop :=
  (∀ s x z : W, let t := run s 0 0 save
    t.toNat < 2^d ∧ run (eval s x e) (if givenSide then x else z) t undo = s) ∧
  (∀ (x : W) (n : Nat) (enc : W → Fin n) (dec : W → Fin n → W),
    (∀ s, dec (eval s x e) (enc s) = s) → 2^d ≤ n)

theorem certified (e : Term) (save undo : Tree) (d : Nat) (givenSide : Bool) (k : W)
    (hd : d ≤ 64)
    (scale : k * (normalize e).a = BitVec.ofNat 64 (2^d))
    (kill : (normalize e).a * BitVec.ofNat 64 (2^(64-d)) = 0)
    (side : givenSide = true ∨ (normalize e).b = 0)
    (hs : save = recorder d) (hu : undo = decoder (normalize e) d k givenSide) :
    Optimal e save undo d givenSide := by
  refine ⟨?_, lower_bound e d hd kill⟩
  subst save undo
  intro s x z
  dsimp only
  rw [record_eq]
  refine ⟨tag_range s d hd, ?_⟩
  by_cases full : d = 64
  · subst d
    exact BitVec.ushiftRight_zero s
  have h : k * (eval s x e - ((normalize e).b * x + (normalize e).c)) =
      BitVec.ofNat 64 (2^d) * s := by
    rw [normalized e s x, BitVec.add_sub_cancel, ← BitVec.mul_assoc, scale]
  have offset : run (eval s x e) (if givenSide then x else z) (s >>> (64-d))
      (if givenSide then .add (.mul (.lit (normalize e).b) .side) (.lit (normalize e).c)
       else .lit (normalize e).c) = (normalize e).b * x + (normalize e).c := by
    cases givenSide
    · have hb : (normalize e).b = 0 := by simpa using side
      simp [run, hb]
    rfl
  simp only [decoder, if_neg full]
  by_cases zero : d = 0
  · rw [if_pos zero]
    simp only [run, offset, h]
    subst d
    simp
  simp only [if_neg zero, run, offset, h]
  exact reassemble s d hd

theorem minimal_bits (e : Term) (save undo : Tree) (d : Nat) (givenSide : Bool)
    (cert : Optimal e save undo d givenSide) (x : W) (b : Nat)
    (enc : W → Fin (2^b)) (dec : W → Fin (2^b) → W)
    (ok : ∀ s, dec (eval s x e) (enc s) = s) : d ≤ b :=
  (Nat.pow_le_pow_iff_right (by decide : 1 < 2)).mp (cert.2 x _ enc dec ok)

end Sounio.SCInformationRecovery
