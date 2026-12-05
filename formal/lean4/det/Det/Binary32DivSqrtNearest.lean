/-
  formal/lean4/det/Det/Binary32DivSqrtNearest.lean

  Nearest across binades for binary32 `div` and `sqrt` (the open goals of
  `Binary32DivSqrt.lean`, closed here).

  * `div_rn_nearest`: when `div t a b` is normal, its value `q · 2^e2` is at least as
    close to the exact quotient `(ma · 2^ea) / (mb · 2^eb)` as every binary32 magnitude
    `q' · 2^e'` (`q' < 2^24`: normals, subnormals and zero), compared exactly in Nat
    at any common scale `S`;
  * `div_rn_tie`: if another significand at the same exponent is exactly as close, `q`
    is even;
  * `sqrt_rn_nearest`, `sqrt_rn_tie`: the same for `√(m · 2^e)`, the comparison to the
    irrational target stated without reals (`closerSqrt`).

  The argument: `div` and `sqrt` hand `roundFin` a sticky significand `M` with
  `2^26 ≤ M`, so `roundFin` rounds at `k = log2 M + 1 - 24 ≥ 2`
  (`round_pos_ge_two`) to `rne M k · 2^(E+k)` (`rval_large`). A candidate whose
  exponent is at least `E + k` is a multiple of the rounding step, and
  `ro_div_nearest` / `ro_sqrt_nearest` apply; a candidate with a smaller exponent is
  below `2^23 · 2^(E+k)`, which is itself a multiple and lies between that candidate
  and the target (the sticky bit sits below an even bound). Everything is read at the
  scale `min S E` and carried back to `S` by cancelling a power of two.

  Mathlib-free, no `sorry`, no custom axioms.
-/
import Det.Binary32DivSqrt
import Det.Binary32Correct

namespace Det.Binary32

/-! ## 1. Bit patterns -/

/-- A normal pattern: biased exponent in `[1, 254]`. -/
def IsNormal (x : UInt32) : Prop := 1 ≤ (unpack x).e ∧ (unpack x).e ≤ 254

theorem decode_fin_bounds (x : UInt32) (p : Bool) (m : Nat) (e : Int)
    (h : decode x = .fin p m e) : 8388608 ≤ m ∧ m < 16777216 := by
  unfold decode at h
  simp only at h
  split at h
  · split at h <;> cases h
  · split at h
    · cases h
    · injection h with _ hm _
      subst hm
      have : (unpack x).m < 8388608 := by simp only [unpack]; omega
      omega

theorem unpack_mkZero_e (neg : Bool) : (unpack (mkZero neg)).e = 0 := by
  cases neg <;> decide

theorem unpack_mkInf_e (neg : Bool) : (unpack (mkInf neg)).e = 255 := by
  cases neg <;> decide

/-- A normal `finish` output decodes to exactly the significand and exponent it was given. -/
theorem finish_of_normal (neg fl : Bool) (q : Nat) (e2 : Int)
    (hq1 : 8388608 ≤ q) (hq2 : q < 16777216) (h : IsNormal (finish neg fl q e2)) :
    decode (finish neg fl q e2) = .fin neg q e2 := by
  unfold IsNormal at h
  by_cases hfl : fl = true
  · simp only [finish, hfl, if_true, unpack_mkZero_e] at h; omega
  · have hfl' : fl = false := by simpa using hfl
    subst hfl'
    by_cases h1 : e2 + 150 ≥ 255
    · simp only [finish, h1, if_true, Bool.false_eq_true, if_false, unpack_mkInf_e] at h; omega
    · by_cases h2 : e2 + 150 ≤ 0
      · simp only [finish, h1, h2, if_true, Bool.false_eq_true, if_false, unpack_mkZero_e] at h
        omega
      · exact finish_normal neg q e2 hq1 hq2 (by omega) (by omega)

/-! ## 2. Nat arithmetic shared by both operations -/

theorem ndist_le_of_below (x w w0 : Nat) (h1 : w ≤ w0) (h2 : w0 ≤ x) :
    ndist w0 x ≤ ndist w x := by
  unfold ndist; split <;> split <;> omega

/-- An odd sticky significand at or above an even bound leaves its even part at or above it. -/
theorem even_bound (B Q s : Nat) (hB : B % 2 = 0) (hs : s ≤ 1) (h : B ≤ 2 * Q + s) :
    B ≤ 2 * Q := by omega

theorem pow23k_even (k : Nat) : (2 ^ 23 * 2 ^ k) % 2 = 0 := by
  rw [Nat.mul_mod]
  simp

/-- The bound `2^23 · 2^k = 2^(log2 M)` of the window. -/
theorem window_lo (M : Nat) (hn : 24 < Nat.log2 M + 1) :
    2 ^ 23 * 2 ^ (Nat.log2 M + 1 - 24) ≤ M := by
  have hM : 0 < M := by
    rcases Nat.eq_zero_or_pos M with h | h
    · subst h; simp at hn
    · exact h
  have hlo := (log2_bounds M hM).1
  have : 2 ^ 23 * 2 ^ (Nat.log2 M + 1 - 24) = 2 ^ Nat.log2 M := by
    rw [← Nat.pow_add]; congr 1; omega
  rw [this]; exact hlo

/-! ## 3. Division: the core inequality at a scale below the rounding step -/

theorem div_core (N D k d W : Nat) (hD : 0 < D) (hk : 2 ≤ k)
    (hM : 2 ^ 23 * 2 ^ k ≤ 2 * (N / D) + (if N % D = 0 then 0 else 1))
    (hW : 2 ^ (k + d) ∣ W ∨ W ≤ 2 ^ 23 * 2 ^ (k + d)) :
    ndist (rne (2 * (N / D) + (if N % D = 0 then 0 else 1)) k * 2 ^ (k + d) * D) (2 * N * 2 ^ d) ≤
      ndist (W * D) (2 * N * 2 ^ d) := by
  -- multiples of the rounding step: `ro_div_nearest`, scaled by `2^d`
  have hmul : ∀ c : Nat,
      ndist (rne (2 * (N / D) + (if N % D = 0 then 0 else 1)) k * 2 ^ (k + d) * D) (2 * N * 2 ^ d) ≤
        ndist (c * 2 ^ (k + d) * D) (2 * N * 2 ^ d) := by
    intro c
    have h := ro_div_nearest N D k c hD hk
    have e1 : ∀ x : Nat, x * 2 ^ (k + d) * D = x * 2 ^ k * D * 2 ^ d := by
      intro x; rw [Nat.pow_add]; simp only [Nat.mul_assoc, Nat.mul_comm (2 ^ d) D]
    rw [e1, e1, ndist_mul_right, ndist_mul_right]
    exact Nat.mul_le_mul_right _ h
  rcases hW with ⟨c, rfl⟩ | hle
  · rw [Nat.mul_comm (2 ^ (k + d)) c]; exact hmul c
  · have h0 := hmul (2 ^ 23)
    refine Nat.le_trans h0 (ndist_le_of_below _ _ _ (Nat.mul_le_mul_right D hle) ?_)
    -- `2^23 · 2^(k+d) · D ≤ 2N · 2^d`: the even bound sits below the quotient
    have hQ : 2 ^ 23 * 2 ^ k ≤ 2 * (N / D) := by
      apply even_bound _ _ (if N % D = 0 then 0 else 1) (pow23k_even k) (by split <;> omega) hM
    have hQD : 2 * (N / D) * D ≤ 2 * N := by
      rw [Nat.mul_assoc]; exact Nat.mul_le_mul_left 2 (Nat.div_mul_le_self N D)
    have hb : 2 ^ 23 * 2 ^ k * D ≤ 2 * N := Nat.le_trans (Nat.mul_le_mul_right D hQ) hQD
    have e2 : 2 ^ 23 * 2 ^ (k + d) * D = 2 ^ 23 * 2 ^ k * D * 2 ^ d := by
      rw [Nat.pow_add]; simp only [Nat.mul_assoc, Nat.mul_comm (2 ^ d) D]
    rw [e2]; exact Nat.mul_le_mul_right _ hb

/-! ## 4. Changing the scale -/

theorem pow_split (x S E : Int) (h1 : S ≤ x) (h2 : E ≤ S) :
    2 ^ (x - E).toNat = 2 ^ (x - S).toNat * 2 ^ (S - E).toNat := by
  rw [← Nat.pow_add]; congr 1; omega

theorem ndist_cancel (a b c f : Nat) (hf : 0 < f)
    (h : ndist (a * f) (b * f) ≤ ndist (c * f) (b * f)) : ndist a b ≤ ndist c b := by
  rw [ndist_mul_right, ndist_mul_right] at h
  exact Nat.le_of_mul_le_mul_right h hf

/-- A candidate read at scale `T` is a multiple of the rounding step `2^(k+d)` or lies
    below `2^23 · 2^(k+d)`. -/
theorem cand_split (q' : Nat) (e' T : Int) (k d : Nat) (hq' : q' < 2 ^ 24) :
    2 ^ (k + d) ∣ q' * 2 ^ (e' - T).toNat ∨ q' * 2 ^ (e' - T).toNat ≤ 2 ^ 23 * 2 ^ (k + d) := by
  by_cases hh : k + d ≤ (e' - T).toNat
  · left; exact Nat.dvd_trans (Nat.pow_dvd_pow 2 hh) (Nat.dvd_mul_left _ _)
  · right
    have h1 : q' * 2 ^ (e' - T).toNat < 2 ^ 24 * 2 ^ (e' - T).toNat :=
      Nat.mul_lt_mul_of_pos_right hq' (Nat.two_pow_pos _)
    have h2 : 2 ^ 24 * 2 ^ (e' - T).toNat ≤ 2 ^ 23 * 2 ^ (k + d) := by
      rw [← Nat.pow_add, ← Nat.pow_add]
      exact Nat.pow_le_pow_right (by decide) (by omega)
    omega

/-! ## 5. Division over bit patterns -/

theorem div_fin_eq (t : Tininess) (a b : UInt32) (pa pb : Bool) (ma mb : Nat) (ea eb : Int)
    (hda : decode a = .fin pa ma ea) (hdb : decode b = .fin pb mb eb) :
    div t a b = roundFin t (pa != pb) (divSig ma mb) (ea - eb - 27) := by
  simp only [div, hda, hdb]

theorem divSig_large (ma mb : Nat) (ha1 : 8388608 ≤ ma) (ha2 : ma < 16777216)
    (hb1 : 8388608 ≤ mb) (hb2 : mb < 16777216) : 24 < Nat.log2 (divSig ma mb) + 1 := by
  have hw := divSig_window ma mb ha1 ha2 hb1 hb2
  have : 25 ≤ Nat.log2 (divSig ma mb) :=
    Nat.le_log2 (by omega) |>.2 (by rw [show (2:Nat) ^ 25 = 33554432 from rfl]; omega)
  omega

/-- The division inequality at a scale `T ≤ E` (`E = ea - eb - 27`). -/
theorem div_at (ma mb : Nat) (ea eb T : Int) (ha1 : 8388608 ≤ ma) (ha2 : ma < 16777216)
    (hb1 : 8388608 ≤ mb) (hb2 : mb < 16777216) (hT : T ≤ ea - eb - 27)
    (q' : Nat) (e' : Int) (hq' : q' < 2 ^ 24) :
    ndist (rsig (divSig ma mb) * 2 ^ (rexp (divSig ma mb) (ea - eb - 27) - T).toNat * mb)
        (ma * 2 ^ (ea - eb - T).toNat) ≤
      ndist (q' * 2 ^ (e' - T).toNat * mb) (ma * 2 ^ (ea - eb - T).toNat) := by
  have hn := divSig_large ma mb ha1 ha2 hb1 hb2
  have hk := round_pos_ge_two (divSig ma mb)
    (by have := divSig_window ma mb ha1 ha2 hb1 hb2; omega)
  rw [rval_large _ _ _ (by omega) hT]
  have hlo := window_lo (divSig ma mb) hn
  have htarget : ma * 2 ^ (ea - eb - T).toNat = 2 * (ma * 2 ^ 26) * 2 ^ (ea - eb - 27 - T).toNat := by
    have : (ea - eb - T).toNat = 1 + 26 + (ea - eb - 27 - T).toNat := by omega
    rw [this, Nat.pow_add, Nat.pow_add]; simp only [Nat.pow_one]
    simp only [Nat.mul_comm, Nat.mul_left_comm]
  rw [htarget]
  generalize Nat.log2 (divSig ma mb) + 1 - 24 = k at *
  have hW := cand_split q' e' T k (ea - eb - 27 - T).toNat hq'
  unfold divSig at hlo ⊢
  exact div_core (ma * 2 ^ 26) mb k _ _ (by omega) hk hlo hW

theorem div_rn_nearest (t : Tininess) (a b : UInt32)
    (hr : IsNormal (div t a b)) (pa pb : Bool) (ma mb : Nat) (ea eb : Int)
    (hda : decode a = .fin pa ma ea) (hdb : decode b = .fin pb mb eb) :
    ∃ q e2, decode (div t a b) = .fin (pa != pb) q e2 ∧ 8388608 ≤ q ∧ q < 16777216 ∧
      ∀ (q' : Nat) (e' S : Int), q' < 2 ^ 24 → S ≤ e2 → S ≤ e' → S ≤ ea - eb →
        ndist (q * 2 ^ (e2 - S).toNat * mb) (ma * 2 ^ (ea - eb - S).toNat) ≤
          ndist (q' * 2 ^ (e' - S).toNat * mb) (ma * 2 ^ (ea - eb - S).toNat) := by
  obtain ⟨ha1, ha2⟩ := decode_fin_bounds a pa ma ea hda
  obtain ⟨hb1, hb2⟩ := decode_fin_bounds b pb mb eb hdb
  rw [div_fin_eq t a b pa pb ma mb ea eb hda hdb, roundFin_eq] at hr ⊢
  have hM0 : 0 < divSig ma mb := by have := divSig_window ma mb ha1 ha2 hb1 hb2; omega
  obtain ⟨hq1, hq2⟩ := rsig_bounds _ hM0
  refine ⟨_, _, finish_of_normal _ _ _ _ hq1 hq2 hr, hq1, hq2, ?_⟩
  intro q' e' S hq' hS2 hS' hSab
  by_cases hSE : S ≤ ea - eb - 27
  · exact div_at ma mb ea eb S ha1 ha2 hb1 hb2 hSE q' e' hq'
  · -- read at `E`, then cancel `2^(S-E)`
    have h := div_at ma mb ea eb (ea - eb - 27) ha1 ha2 hb1 hb2 (Int.le_refl _) q' e' hq'
    have hf : 0 < 2 ^ (S - (ea - eb - 27)).toNat := Nat.two_pow_pos _
    apply ndist_cancel _ _ _ _ hf
    rw [pow_split _ S _ hS2 (by omega), pow_split _ S _ hSab (by omega),
      pow_split _ S _ hS' (by omega)] at h
    simp only [Nat.mul_assoc, Nat.mul_comm (2 ^ (S - (ea - eb - 27)).toNat) mb] at h ⊢
    exact h

theorem ndist_eq_cancel (a b c f : Nat) (hf : 0 < f)
    (h : ndist (a * f) (b * f) = ndist (c * f) (b * f)) : ndist a b = ndist c b := by
  rw [ndist_mul_right, ndist_mul_right] at h
  exact Nat.eq_of_mul_eq_mul_right hf h

theorem rsig_large_nocarry (M : Nat) (hn : 24 < Nat.log2 M + 1)
    (hc : rne M (Nat.log2 M + 1 - 24) ≠ 16777216) :
    rsig M = rne M (Nat.log2 M + 1 - 24) ∧
      ∀ E : Int, rexp M E = E + ((Nat.log2 M + 1 - 24 : Nat) : Int) := by
  have hn' : ¬ (Nat.log2 M + 1 ≤ 24) := by omega
  exact ⟨by simp only [rsig, hn', hc, if_false], fun E => by simp only [rexp, hn', hc, if_false]⟩

theorem rsig_carry (M : Nat) (hn : 24 < Nat.log2 M + 1)
    (hc : rne M (Nat.log2 M + 1 - 24) = 16777216) : rsig M = 8388608 := by
  have hn' : ¬ (Nat.log2 M + 1 ≤ 24) := by omega
  simp only [rsig, hn', hc, if_false, if_true]

/-- **Ties to even.** If another significand at the same exponent is exactly as close
    to the quotient, the significand returned by `div` is even. -/
theorem div_rn_tie (t : Tininess) (a b : UInt32)
    (hr : IsNormal (div t a b)) (pa pb : Bool) (ma mb : Nat) (ea eb : Int)
    (hda : decode a = .fin pa ma ea) (hdb : decode b = .fin pb mb eb) :
    ∃ q e2, decode (div t a b) = .fin (pa != pb) q e2 ∧
      ∀ (q' : Nat) (S : Int), q' ≠ q → S ≤ e2 → S ≤ ea - eb →
        ndist (q * 2 ^ (e2 - S).toNat * mb) (ma * 2 ^ (ea - eb - S).toNat) =
          ndist (q' * 2 ^ (e2 - S).toNat * mb) (ma * 2 ^ (ea - eb - S).toNat) → q % 2 = 0 := by
  obtain ⟨ha1, ha2⟩ := decode_fin_bounds a pa ma ea hda
  obtain ⟨hb1, hb2⟩ := decode_fin_bounds b pb mb eb hdb
  rw [div_fin_eq t a b pa pb ma mb ea eb hda hdb, roundFin_eq] at hr ⊢
  have hM0 : 0 < divSig ma mb := by have := divSig_window ma mb ha1 ha2 hb1 hb2; omega
  obtain ⟨hq1, hq2⟩ := rsig_bounds _ hM0
  refine ⟨_, _, finish_of_normal _ _ _ _ hq1 hq2 hr, ?_⟩
  intro q' S hne hS2 hSab heq
  have hn := divSig_large ma mb ha1 ha2 hb1 hb2
  have hk := round_pos_ge_two (divSig ma mb)
    (by have := divSig_window ma mb ha1 ha2 hb1 hb2; omega)
  by_cases hc : rne (divSig ma mb) (Nat.log2 (divSig ma mb) + 1 - 24) = 16777216
  · rw [rsig_carry _ hn hc]
  obtain ⟨hs, hx⟩ := rsig_large_nocarry _ hn hc
  rw [hs] at heq hne ⊢
  rw [hx] at heq hS2
  -- bring the tie to scale `E = ea - eb - 27`, where `ro_div_tie` reads it
  have hE : ndist (rne (divSig ma mb) (Nat.log2 (divSig ma mb) + 1 - 24) *
        2 ^ (Nat.log2 (divSig ma mb) + 1 - 24) * mb) (2 * (ma * 2 ^ 26)) =
      ndist (q' * 2 ^ (Nat.log2 (divSig ma mb) + 1 - 24) * mb) (2 * (ma * 2 ^ 26)) := by
    generalize Nat.log2 (divSig ma mb) + 1 - 24 = k at *
    generalize rne (divSig ma mb) k = r at *
    have h27 : 2 * (ma * 2 ^ 26) = ma * 2 ^ 27 := by
      rw [show (2:Nat) ^ 27 = 2 * 2 ^ 26 from rfl]; simp only [Nat.mul_left_comm]
    rw [h27]
    by_cases hSE : S ≤ ea - eb - 27
    · have f := Nat.two_pow_pos (ea - eb - 27 - S).toNat
      apply ndist_eq_cancel _ _ _ _ f
      have e1 : ∀ x : Nat, x * 2 ^ k * mb * 2 ^ (ea - eb - 27 - S).toNat =
          x * 2 ^ (ea - eb - 27 + (k : Int) - S).toNat * mb := by
        intro x
        rw [show (ea - eb - 27 + (k : Int) - S).toNat = k + (ea - eb - 27 - S).toNat by omega,
          Nat.pow_add]
        simp only [Nat.mul_assoc, Nat.mul_comm]
      have e2 : ma * 2 ^ 27 * 2 ^ (ea - eb - 27 - S).toNat = ma * 2 ^ (ea - eb - S).toNat := by
        rw [Nat.mul_assoc, ← Nat.pow_add]; congr 2; omega
      rw [e1, e1, e2]; exact heq
    · have f := Nat.two_pow_pos (S - (ea - eb - 27)).toNat
      have e1 : ∀ x : Nat, x * 2 ^ k * mb =
          x * 2 ^ (ea - eb - 27 + (k : Int) - S).toNat * mb * 2 ^ (S - (ea - eb - 27)).toNat := by
        intro x
        rw [show k = (ea - eb - 27 + (k : Int) - S).toNat + (S - (ea - eb - 27)).toNat by omega]
        rw [Nat.pow_add]
        simp only [Nat.mul_comm, Nat.mul_left_comm]
        rw [show (ea - eb - 27 + ((((ea - eb - 27 + ↑k - S).toNat +
          (S - (ea - eb - 27)).toNat : Nat)) : Int) - S).toNat = (ea - eb - 27 + ↑k - S).toNat by omega]
      have e2 : ma * 2 ^ 27 = ma * 2 ^ (ea - eb - S).toNat * 2 ^ (S - (ea - eb - 27)).toNat := by
        rw [Nat.mul_assoc, ← Nat.pow_add]; congr 2; omega
      rw [e1, e1, e2, ndist_mul_right, ndist_mul_right, heq]
  unfold divSig at hE hne ⊢
  exact ro_div_tie (ma * 2 ^ 26) mb _ q' (by omega) hk hne hE

/-! ## 6. Square root: `closerSqrt` under scaling and below the target -/

theorem sq_lt {x y : Nat} (h : x < y) : x * x < y * y := by
  have h1 := sq_mono (show x + 1 ≤ y by omega)
  have h2 := sq_succ x
  omega

theorem sq_mul (x c : Nat) : (x * c) * (x * c) = (x * x) * (c * c) := Nat.mul_mul_mul_comm x c x c

theorem closerSqrt_scale_up (a b N c : Nat) (hc : 0 < c) (h : closerSqrt a b N) :
    closerSqrt (a * c) (b * c) (N * c * c) := by
  have hs : (a * c + b * c) * (a * c + b * c) = (a + b) * (a + b) * (c * c) := by
    rw [← Nat.add_mul, sq_mul]
  have hN : 16 * (N * c * c) = 16 * N * (c * c) := by
    simp only [Nat.mul_assoc]
  unfold closerSqrt at h ⊢
  rw [hs, hN]
  rcases h with rfl | ⟨h1, h2⟩ | ⟨h1, h2⟩
  · left; rfl
  · right; left; exact ⟨Nat.mul_lt_mul_of_pos_right h1 hc, Nat.mul_le_mul_right _ h2⟩
  · right; right; exact ⟨Nat.mul_lt_mul_of_pos_right h1 hc, Nat.mul_le_mul_right _ h2⟩

theorem closerSqrt_scale_down (a b N c : Nat) (hc : 0 < c)
    (h : closerSqrt (a * c) (b * c) (N * c * c)) : closerSqrt a b N := by
  have hs : (a * c + b * c) * (a * c + b * c) = (a + b) * (a + b) * (c * c) := by
    rw [← Nat.add_mul, sq_mul]
  have hN : 16 * (N * c * c) = 16 * N * (c * c) := by
    simp only [Nat.mul_assoc]
  have hcc : 0 < c * c := Nat.mul_pos hc hc
  unfold closerSqrt at h ⊢
  rw [hs, hN] at h
  rcases h with h | ⟨h1, h2⟩ | ⟨h1, h2⟩
  · left; exact Nat.eq_of_mul_eq_mul_right hc h
  · right; left
    exact ⟨Nat.lt_of_mul_lt_mul_right h1, Nat.le_of_mul_le_mul_right h2 hcc⟩
  · right; right
    exact ⟨Nat.lt_of_mul_lt_mul_right h1, Nat.le_of_mul_le_mul_right h2 hcc⟩

/-- A candidate `W` at or below a grid point `W0` that is itself at or below the target
    `2√N` is no closer than `W0`. -/
theorem closerSqrt_below (R W0 W N : Nat) (h : closerSqrt R W0 N) (hW : W ≤ W0)
    (hW0 : W0 * W0 ≤ 4 * N) : closerSqrt R W N := by
  have h4 : (W0 + W0) * (W0 + W0) = 4 * (W0 * W0) := by
    rw [← Nat.two_mul, Nat.mul_mul_mul_comm]
  unfold closerSqrt at h ⊢
  rcases h with rfl | ⟨h1, h2⟩ | ⟨h1, h2⟩
  · by_cases he : W = R
    · left; exact he.symm
    · right; right
      have := sq_mono (show R + W ≤ R + R by omega)
      exact ⟨by omega, by omega⟩
  · exfalso
    have := sq_lt (show R + W0 < W0 + W0 by omega)
    omega
  · right; right
    have := sq_mono (show R + W ≤ R + W0 by omega)
    exact ⟨by omega, by omega⟩

/-! ## 7. Square root: the core inequality -/

theorem sqrt_core (N k d W : Nat) (hk : 2 ≤ k)
    (hM : 2 ^ 23 * 2 ^ k ≤ 2 * Nat.sqrt N + (if Nat.sqrt N * Nat.sqrt N = N then 0 else 1))
    (hW : 2 ^ (k + d) ∣ W ∨ W ≤ 2 ^ 23 * 2 ^ (k + d)) :
    closerSqrt (rne (2 * Nat.sqrt N + (if Nat.sqrt N * Nat.sqrt N = N then 0 else 1)) k * 2 ^ (k + d))
      W (N * 2 ^ d * 2 ^ d) := by
  have hmul : ∀ c : Nat,
      closerSqrt (rne (2 * Nat.sqrt N + (if Nat.sqrt N * Nat.sqrt N = N then 0 else 1)) k * 2 ^ (k + d))
        (c * 2 ^ (k + d)) (N * 2 ^ d * 2 ^ d) := by
    intro c
    have h := closerSqrt_scale_up _ _ _ (2 ^ d) (Nat.two_pow_pos d) (ro_sqrt_nearest N k c hk)
    simp only [Nat.pow_add, Nat.mul_assoc] at h ⊢
    exact h
  rcases hW with ⟨c, rfl⟩ | hle
  · rw [Nat.mul_comm (2 ^ (k + d)) c]; exact hmul c
  · apply closerSqrt_below _ _ _ _ (hmul (2 ^ 23)) hle
    have hQ : 2 ^ 23 * 2 ^ k ≤ 2 * Nat.sqrt N := by
      apply even_bound _ _ (if Nat.sqrt N * Nat.sqrt N = N then 0 else 1) (pow23k_even k)
        (by split <;> omega) hM
    have hsq := sq_mono hQ
    have hle' := Nat.sqrt_le N
    have h2 : 2 * Nat.sqrt N * (2 * Nat.sqrt N) = 4 * (Nat.sqrt N * Nat.sqrt N) := by
      rw [Nat.mul_mul_mul_comm]
    have hb : (2 ^ 23 * 2 ^ k) * (2 ^ 23 * 2 ^ k) ≤ 4 * N := by
      have := Nat.mul_le_mul_left 4 hle'
      omega
    have e1 : 2 ^ 23 * 2 ^ (k + d) = 2 ^ 23 * 2 ^ k * 2 ^ d := by
      rw [Nat.pow_add, Nat.mul_assoc]
    rw [e1, sq_mul]
    have := Nat.mul_le_mul_right (2 ^ d * 2 ^ d) hb
    simp only [Nat.mul_assoc] at this ⊢
    exact this

/-! ## 8. Square root over bit patterns -/

/-- `sqrt` on a positive normal: the significand is made to carry an even exponent. -/
theorem sqrt_fin_eq (t : Tininess) (a : UInt32) (m : Nat) (e : Int)
    (hda : decode a = .fin false m e) :
    ∃ m2 E, sqrt t a = roundFin t false (sqrtSig m2) E ∧
      ((e = 2 * E + 28 ∧ m2 = m) ∨ (e = 2 * E + 29 ∧ m2 = 2 * m)) := by
  by_cases he : e % 2 = 0
  · exact ⟨m, e / 2 - 14, by simp only [sqrt, hda, he, if_true], Or.inl ⟨by omega, rfl⟩⟩
  · exact ⟨2 * m, (e - 1) / 2 - 14, by simp only [sqrt, hda, he, if_false],
      Or.inr ⟨by omega, rfl⟩⟩

theorem sqrtSig_large (m2 : Nat) (h1 : 8388608 ≤ m2) (h2 : m2 < 33554432) :
    24 < Nat.log2 (sqrtSig m2) + 1 := by
  have hw := sqrtSig_window m2 h1 h2
  have : 25 ≤ Nat.log2 (sqrtSig m2) :=
    Nat.le_log2 (by omega) |>.2 (by rw [show (2:Nat) ^ 25 = 33554432 from rfl]; omega)
  omega

/-- The target at scale `T ≤ E`: `m · 2^(e - 2T) = 4 · (m2 · 2^26) · 4^(E - T)`. -/
theorem sqrt_target (m m2 : Nat) (e E T : Int) (hT : T ≤ E)
    (hrel : (e = 2 * E + 28 ∧ m2 = m) ∨ (e = 2 * E + 29 ∧ m2 = 2 * m)) :
    m * 2 ^ (e - 2 * T).toNat =
      m2 * 2 ^ 26 * 2 ^ (E - T).toNat * 2 ^ (E - T).toNat * 2 * 2 := by
  rcases hrel with ⟨he, rfl⟩ | ⟨he, rfl⟩
  · rw [show (e - 2 * T).toNat = (E - T).toNat + (E - T).toNat + 1 + 1 + 26 by omega]
    simp only [Nat.pow_add, Nat.pow_one, Nat.mul_assoc, Nat.mul_comm, Nat.mul_left_comm]
  · rw [show (e - 2 * T).toNat = (E - T).toNat + (E - T).toNat + 1 + 1 + 1 + 26 by omega]
    simp only [Nat.pow_add, Nat.pow_one, Nat.mul_assoc, Nat.mul_comm, Nat.mul_left_comm]

theorem sqrt_at (m m2 : Nat) (e E T : Int) (h1 : 8388608 ≤ m2) (h2 : m2 < 33554432)
    (hrel : (e = 2 * E + 28 ∧ m2 = m) ∨ (e = 2 * E + 29 ∧ m2 = 2 * m)) (hT : T ≤ E)
    (q' : Nat) (e' : Int) (hq' : q' < 2 ^ 24) :
    closerSqrt (2 * (rsig (sqrtSig m2) * 2 ^ (rexp (sqrtSig m2) E - T).toNat))
      (2 * (q' * 2 ^ (e' - T).toNat)) (m * 2 ^ (e - 2 * T).toNat) := by
  have hn := sqrtSig_large m2 h1 h2
  have hk := round_pos_ge_two (sqrtSig m2) (by have := sqrtSig_window m2 h1 h2; omega)
  rw [rval_large _ _ _ (by omega) hT, sqrt_target m m2 e E T hT hrel]
  have hlo := window_lo (sqrtSig m2) hn
  generalize Nat.log2 (sqrtSig m2) + 1 - 24 = k at *
  have hW := cand_split q' e' T k (E - T).toNat hq'
  unfold sqrtSig at hlo ⊢
  have h := closerSqrt_scale_up _ _ _ 2 (by decide)
    (sqrt_core (m2 * 2 ^ 26) k (E - T).toNat _ hk hlo hW)
  rw [Nat.mul_comm 2, Nat.mul_comm 2 (q' * _)]
  exact h

/-- **Nearest across binades for `sqrt`.** When `sqrt t a` is normal, its value is at
    least as close to `√(m · 2^e)` as every binary32 magnitude `q' · 2^e'`; both sides
    are doubled and scaled by `2^(-S)` so that the comparison stays in Nat. -/
theorem sqrt_rn_nearest (t : Tininess) (a : UInt32)
    (hr : IsNormal (sqrt t a)) (m : Nat) (e : Int) (hda : decode a = .fin false m e) :
    ∃ q e2, decode (sqrt t a) = .fin false q e2 ∧ 8388608 ≤ q ∧ q < 16777216 ∧
      ∀ (q' : Nat) (e' S : Int), q' < 2 ^ 24 → S ≤ e2 → S ≤ e' → 2 * S ≤ e →
        -- |q·2^e2 - √(m·2^e)| ≤ |q'·2^e' - √(m·2^e)|, both sides scaled by 2^(-S)
        closerSqrt (2 * (q * 2 ^ (e2 - S).toNat)) (2 * (q' * 2 ^ (e' - S).toNat))
          (m * 2 ^ (e - 2 * S).toNat) := by
  obtain ⟨hm1, hm2⟩ := decode_fin_bounds a false m e hda
  obtain ⟨m2, E, hsq, hrel⟩ := sqrt_fin_eq t a m e hda
  have h1 : 8388608 ≤ m2 := by rcases hrel with ⟨_, rfl⟩ | ⟨_, rfl⟩ <;> omega
  have h2 : m2 < 33554432 := by rcases hrel with ⟨_, rfl⟩ | ⟨_, rfl⟩ <;> omega
  rw [hsq, roundFin_eq] at hr ⊢
  have hM0 : 0 < sqrtSig m2 := by have := sqrtSig_window m2 h1 h2; omega
  obtain ⟨hq1, hq2⟩ := rsig_bounds _ hM0
  refine ⟨_, _, finish_of_normal _ _ _ _ hq1 hq2 hr, hq1, hq2, ?_⟩
  intro q' e' S hq' hS2 hS' hSe
  by_cases hSE : S ≤ E
  · exact sqrt_at m m2 e E S h1 h2 hrel hSE q' e' hq'
  · have h := sqrt_at m m2 e E E h1 h2 hrel (Int.le_refl _) q' e' hq'
    have hf : 0 < 2 ^ (S - E).toNat := Nat.two_pow_pos _
    apply closerSqrt_scale_down _ _ _ _ hf
    rw [pow_split _ S _ hS2 (by omega), pow_split _ S _ hS' (by omega),
      show (e - 2 * E).toNat = (e - 2 * S).toNat + (S - E).toNat + (S - E).toNat by omega,
      Nat.pow_add, Nat.pow_add] at h
    simp only [Nat.mul_assoc] at h ⊢
    exact h

/-- A `closerSqrt` comparison of two significands at exponent `E + k`, read at any scale
    `S ≤ E + k` with `2S ≤ e`, is the same comparison read at scale `E`. -/
theorem sqrt_tie_transfer (m m2 : Nat) (e E S : Int) (k u v : Nat)
    (hrel : (e = 2 * E + 28 ∧ m2 = m) ∨ (e = 2 * E + 29 ∧ m2 = 2 * m))
    (hS : S ≤ E + (k : Int)) (hSe : 2 * S ≤ e)
    (h : closerSqrt (2 * (u * 2 ^ (E + (k : Int) - S).toNat)) (2 * (v * 2 ^ (E + (k : Int) - S).toNat))
      (m * 2 ^ (e - 2 * S).toNat)) :
    closerSqrt (u * 2 ^ k) (v * 2 ^ k) (m2 * 2 ^ 26) := by
  by_cases hSE : S ≤ E
  · rw [sqrt_target m m2 e E S hSE hrel,
      show (E + (k : Int) - S).toNat = k + (E - S).toNat by omega, Nat.pow_add] at h
    apply closerSqrt_scale_down _ _ _ (2 ^ (E - S).toNat * 2) (by have := Nat.two_pow_pos (E - S).toNat; omega)
    simp only [Nat.mul_assoc, Nat.mul_comm, Nat.mul_left_comm] at h ⊢
    exact h
  · have hj := Nat.two_pow_pos (S - E).toNat
    have h' := closerSqrt_scale_up _ _ _ _ hj h
    have hX : m * 2 ^ (e - 2 * S).toNat * 2 ^ (S - E).toNat * 2 ^ (S - E).toNat =
        m * 2 ^ (e - 2 * E).toNat := by
      rw [Nat.mul_assoc, Nat.mul_assoc, ← Nat.pow_add, ← Nat.pow_add]; congr 2; omega
    have hU : ∀ x : Nat, 2 * (x * 2 ^ (E + (k : Int) - S).toNat) * 2 ^ (S - E).toNat = x * 2 ^ k * 2 := by
      intro x
      have hp : 2 ^ k = 2 ^ (E + (k : Int) - S).toNat * 2 ^ (S - E).toNat := by
        rw [← Nat.pow_add]; congr 1; omega
      rw [hp]; simp only [Nat.mul_comm, Nat.mul_left_comm]
    rw [hX, hU, hU, sqrt_target m m2 e E E (Int.le_refl _) hrel,
      show (E - E).toNat = 0 by omega, Nat.pow_zero, Nat.mul_one, Nat.mul_one] at h'
    exact closerSqrt_scale_down _ _ _ 2 (by decide) h'

/-- **Ties to even for `sqrt`.** If another significand at the same exponent is exactly as
    close to `√(m · 2^e)` (each at least as close as the other), the significand returned by
    `sqrt` is even. -/
theorem sqrt_rn_tie (t : Tininess) (a : UInt32)
    (hr : IsNormal (sqrt t a)) (m : Nat) (e : Int) (hda : decode a = .fin false m e) :
    ∃ q e2, decode (sqrt t a) = .fin false q e2 ∧
      ∀ (q' : Nat) (S : Int), q' ≠ q → S ≤ e2 → 2 * S ≤ e →
        closerSqrt (2 * (q * 2 ^ (e2 - S).toNat)) (2 * (q' * 2 ^ (e2 - S).toNat))
          (m * 2 ^ (e - 2 * S).toNat) →
        closerSqrt (2 * (q' * 2 ^ (e2 - S).toNat)) (2 * (q * 2 ^ (e2 - S).toNat))
          (m * 2 ^ (e - 2 * S).toNat) → q % 2 = 0 := by
  obtain ⟨hm1, hm2⟩ := decode_fin_bounds a false m e hda
  obtain ⟨m2, E, hsq, hrel⟩ := sqrt_fin_eq t a m e hda
  have h1 : 8388608 ≤ m2 := by rcases hrel with ⟨_, rfl⟩ | ⟨_, rfl⟩ <;> omega
  have h2 : m2 < 33554432 := by rcases hrel with ⟨_, rfl⟩ | ⟨_, rfl⟩ <;> omega
  rw [hsq, roundFin_eq] at hr ⊢
  have hM0 : 0 < sqrtSig m2 := by have := sqrtSig_window m2 h1 h2; omega
  obtain ⟨hq1, hq2⟩ := rsig_bounds _ hM0
  refine ⟨_, _, finish_of_normal _ _ _ _ hq1 hq2 hr, ?_⟩
  intro q' S hne hS2 hSe hc1 hc2
  have hn := sqrtSig_large m2 h1 h2
  have hk := round_pos_ge_two (sqrtSig m2) (by have := sqrtSig_window m2 h1 h2; omega)
  by_cases hc : rne (sqrtSig m2) (Nat.log2 (sqrtSig m2) + 1 - 24) = 16777216
  · rw [rsig_carry _ hn hc]
  obtain ⟨hs, hx⟩ := rsig_large_nocarry _ hn hc
  rw [hs] at hc1 hc2 hne ⊢
  rw [hx] at hc1 hc2 hS2
  have t1 := sqrt_tie_transfer m m2 e E S _ _ _ hrel hS2 hSe hc1
  have t2 := sqrt_tie_transfer m m2 e E S _ _ _ hrel hS2 hSe hc2
  unfold sqrtSig at t1 t2 hne ⊢
  exact ro_sqrt_tie (m2 * 2 ^ 26) _ q' hk hne t1 t2

-- Non-vacuity: the hypotheses are met by 1/3 and √2 (kernel-checked).
example : IsNormal (div .afterRounding 0x3F800000 0x40400000) ∧
    decode 0x3F800000 = .fin false 8388608 (-23) ∧
    decode 0x40400000 = .fin false 12582912 (-22) := by
  unfold IsNormal; decide

example : IsNormal (sqrt .afterRounding 0x40000000) ∧
    decode 0x40000000 = .fin false 8388608 (-22) := by
  have hs : Nat.sqrt (8388608 * 2 ^ 26) = 23726566 :=
    sqrt_eq_of_bounds _ _ (by decide) (by decide)
  have hd : decode 0x40000000 = .fin false 8388608 (-22) := by decide
  refine ⟨?_, hd⟩
  unfold IsNormal
  simp only [sqrt, hd, sqrtSig, show ((-22 : Int) % 2 = 0) = True from by decide, if_true, hs]
  decide

end Det.Binary32
