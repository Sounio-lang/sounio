import Det.Binary32Correct
import Det.Binary32DivSqrt
import Det.Counterexample

namespace Det.Binary32

abbrev A := Tininess.afterRounding
abbrev B := Tininess.beforeRounding
def minBits (s : Bool) : Bits := pack ⟨signBit s, 1, 0⟩

/-- Integer comparison in the binade immediately below minimum normal.
With L = floor(log2 M), E+L = -127 selects [2^-127,2^-126).
In this binade the lower endpoint is (2^25-1) * 2^(L-24) in
units of M. For L < 24 no integer M reaches that endpoint. -/
def window (M : Nat) (E : Int) : Prop :=
  (Nat.log2 M : Int) + E = -127 ∧
  33554431 * 2 ^ (Nat.log2 M + 1 - 24) ≤ 2 * M

instance (M : Nat) (E : Int) : Decidable (window M E) := by unfold window; infer_instance

private theorem carry_iff (M k : Nat) (h : M < 16777216 * 2^k) :
    rne M k = 16777216 ↔ 33554431 * 2^k ≤ 2*M := by
  let P := 2^k
  have hp : 0 < P := Nat.two_pow_pos _
  have hq : M / P < 16777216 := (Nat.div_lt_iff_lt_mul hp).2 h
  by_cases top : M / P = 16777215
  · have hsum := Nat.div_add_mod M P
    rw [top, Nat.mul_comm P] at hsum
    simp only [rne, ← show P = 2^k from rfl, top]
    split <;> (try split) <;> simp_all (config := { decide := true }) only [Nat.reduceMod, Nat.reduceBEq, Bool.false_eq_true, if_false] <;> omega
  · have hlow : M < 16777215 * P := (Nat.div_lt_iff_lt_mul hp).1 (by omega)
    have hu := rne_le M k
    change rne M k ≤ M / P + 1 at hu
    change _ ↔ 33554431 * P ≤ 2*M
    omega

private theorem nonTiny (s : Bool) (M : Nat) (E : Int)
    (h : ¬ (Nat.log2 M : Int) + E < -126) :
    roundFin A s M E = roundFin B s M E := by
  simp [roundFin_eq, flushOf, A, B, h]

/-- On the window the two output words are determined, including their sign.
Outside the window the words agree, including overflow. -/
theorem twoRules (s : Bool) (M : Nat) (E : Int) (hm : 0 < M) :
    if window M E then
      roundFin A s M E = minBits s ∧ roundFin B s M E = mkZero s
    else roundFin A s M E = roundFin B s M E := by
  classical
  by_cases tiny : (Nat.log2 M : Int) + E < -126
  · let S := min (E-23) (-151)
    have hs : S ≤ E := by dsimp [S]; omega
    have ht : S ≤ -126 := by dsimp [S]; omega
    have hz := roundFin_before_ftz s M E S hm hs ht ((exact_tiny_iff M E S hm hs ht).2 tiny)
    have zero_of_exp (h : rexp M E + 150 ≤ 0) : roundFin A s M E = mkZero s := by
      obtain ⟨lo,hi⟩ := rsig_bounds M hm
      have hr := rexp_ge M E
      have hs' : S ≤ rexp M E := by dsimp [S]; omega
      exact roundFin_after_ftz s M E S hm hs' ht ((below_min_normal_iff _ _ _ lo hi hs' ht).2 h)
    obtain ⟨_, hi⟩ := log2_bounds M hm
    by_cases small : Nat.log2 M + 1 ≤ 24
    · have hu := Nat.pow_le_pow_right (n := 2) (by decide) small
      have hmax : M < 16777216 := Nat.lt_of_lt_of_le hi hu
      have hw : ¬ window M E := by
        simp only [window, Nat.sub_eq_zero_of_le small, Nat.pow_zero, Nat.mul_one]; omega
      rw [if_neg hw, hz]
      apply zero_of_exp
      simp only [rexp, if_pos small]; omega
    · let k := Nat.log2 M + 1 - 24
      have hk : k + 24 = Nat.log2 M + 1 := by dsimp [k]; omega
      have hu : M < 16777216 * 2^k := by
        rw [show (16777216 : Nat) = 2^24 by decide, ← Nat.pow_add, Nat.add_comm, hk]; exact hi
      have hc := carry_iff M k hu
      by_cases hw : window M E
      · have ⟨he, hmid⟩ := hw
        have carry := hc.2 hmid
        have he' : E + (k : Int) + 1 + 150 = 1 := by omega
        rw [if_pos hw]
        refine ⟨?_, hz⟩
        simp [roundFin, small, ← show k = Nat.log2 M + 1 - 24 from rfl, carry, finish, A, he', minBits]
      · rw [if_neg hw, hz]
        apply zero_of_exp
        simp only [rexp, if_neg small]
        change (if rne M k = 16777216 then _ else _) + 150 ≤ 0
        split
        · rename_i carry
          have hm' := hc.1 carry
          have he : (Nat.log2 M : Int) + E ≠ -127 := fun he => hw ⟨he, hm'⟩
          dsimp [k] at *; omega
        · dsimp [k] at *; omega
  · have hw : ¬ window M E := fun h => tiny (by have := h.1; omega)
    rw [if_neg hw]; exact nonTiny s M E tiny

theorem twoRules_iff (s : Bool) (M : Nat) (E : Int) (hm : 0 < M) :
    roundFin A s M E ≠ roundFin B s M E ↔ window M E := by
  have h := twoRules s M E hm
  by_cases hw : window M E
  · rw [if_pos hw] at h
    simp [hw, h.1, h.2]; cases s <;> decide
  · simpa [hw] using (show ¬ (roundFin A s M E ≠ roundFin B s M E) from
      fun ne => ne (by simpa [hw] using h))

private theorem finSafe (s : Bool) (M : Nat) (E : Int)
    (safe : ∀ p, roundFin A s M E ≠ minBits p) :
    roundFin A s M E = roundFin B s M E := by
  cases M with
  | zero =>
    by_cases he : E < -126
    · simp [roundFin, A, B, finish, he, show ¬ (255 ≤ E - 23 + 150) by omega, show E - 23 + 150 ≤ 0 by omega]
    · apply nonTiny; simpa using he
  | succ m =>
    have h := twoRules s (m+1) E (by omega)
    split at h
    · exact (safe s h.1).elim
    · exact h

private theorem decodedGrid (a : Bits) (ha : IsFin a) : V.Above (-149) (decode a) := by
  obtain ⟨hn, hi⟩ := ha
  by_cases he : (unpack a).e = 255
  · by_cases hm : (unpack a).m = 0
    · exact (hi _ (by simp [decode, he, hm])).elim
    · exact (hn (by simp [decode, he, hm])).elim
  · by_cases hz : (unpack a).e = 0
    · simp [decode, he, hz, V.Above]
    · simp [decode, he, hz, V.Above]; omega
      simp [V.Above]; simp at h; omega

theorem sumGrid (a b : Bits) (ha : IsFin a) (hb : IsFin b) :
    V.Above (-149) (sumV (decode a) (decode b)) :=
  (sumV_exact _ _ _ (decodedGrid a ha) (decodedGrid b hb)).2

theorem add_rules (a b : Bits) (ha : IsFin a) (hb : IsFin b) :
    add A a b = add B a b := by
  have h := sumGrid a b ha hb
  unfold add
  cases hv : sumV (decode a) (decode b) with
  | fin s m e =>
    rw [hv] at h
    change -149 ≤ e at h
    simp only [roundV]
    split
    · rfl
    · rename_i hn
      apply Classical.byContradiction
      intro ne
      obtain ⟨he, hl⟩ := (twoRules_iff s m e (by omega)).1 ne
      have hlog : Nat.log2 m + 1 ≤ 23 := by omega
      have hh := (log2_bounds m (by omega)).2
      have hp := Nat.pow_le_pow_right (n := 2) (by decide) hlog
      have : m < 8388608 := Nat.lt_of_lt_of_le hh hp
      rw [Nat.sub_eq_zero_of_le (by omega : Nat.log2 m + 1 ≤ 24)] at hl
      simp at hl; omega
  | _ => rfl

theorem sub_rules (a b : Bits) (ha : IsFin a) (hb : IsFin b) :
    sub A a b = sub B a b := add_rules a (negBits b) ha (isFin_negBits b hb)

private theorem roundSafe (v : V) (h : ∀ s, roundV A v ≠ minBits s) :
    roundV A v = roundV B v := by
  cases v with
  | fin s m e =>
    by_cases hm : m = 0
    · simp [roundV, hm]
    · simp only [roundV, if_neg hm] at *; exact finSafe _ _ _ h
  | _ => rfl

theorem div_rules (a b : Bits) (h : ∀ s, div A a b ≠ minBits s) : div A a b = div B a b := by
  unfold div at *
  cases ha : decode a <;> cases hb : decode b <;> rw [ha, hb] at h <;> first | rfl | exact finSafe _ _ _ h

theorem sqrt_rules (a : Bits) : sqrt A a = sqrt B a := by
  unfold sqrt
  cases hd : decode a with
  | fin s m e =>
    have he : -150 ≤ e := by
      have hf : IsFin a := ⟨by simp [hd], by simp [hd]⟩
      have hh := decodedGrid a hf
      rw [hd] at hh; change -149 ≤ e at hh; omega
    cases s
    · simp only
      split <;> apply nonTiny <;> omega
    · rfl
  | inf s => cases s <;> rfl
  | zero _ => rfl
  | nan => rfl

theorem converse_counterexample :
    mul A 0x00800000 0x3f800000 = minBits false ∧
    mul B 0x00800000 0x3f800000 = minBits false := by decide

end Det.Binary32
