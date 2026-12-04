/-
  formal/lean4/det/Det/Binary32DivSqrt.lean

  Division and square root under the binary32 `f32@Det` contract (RNE, DAZ, FTZ,
  canonical NaN), by integer digit recurrence: no reciprocal / rsqrt seed, no FMA.

  The choice of algorithm (decision 7 of the NVIDIA SASS front, 2026-12-04, asked for
  a provable sequence): the exact quotient `ma / mb` and root `√m` are bracketed by
  integer division and `Nat.sqrt` with a sticky bit ("round to odd"), then rounded once
  by `roundFin`. Nothing about the vendor seed instructions (MUFU.RCP / MUFU.RSQ) is
  assumed, so no hypothesis on an undocumented error bound is needed; the SASS lowering
  of this algorithm uses only integer instructions whose semantics are exact.

  Proved here (no `sorry`, no custom axioms):
  * `ro_div_nearest`, `ro_div_tie`: the sticky significand `2⌊N/D⌋ + [D ∤ N]` rounded to
    nearest-even at `2^k`, `k ≥ 2`, is the multiple of `2^k` nearest to `2N/D`, even on a tie;
  * `ro_sqrt_nearest`, `ro_sqrt_tie`: the same for `2⌊√N⌋ + [N not a square]` and `2√N`,
    with the comparison to the irrational target stated without reals (`closerSqrt`);
  * `divSig_window`, `sqrtSig_window`, `round_pos_ge_two`: for binary32 significands the
    sticky bit lies at least two places below `roundFin`'s rounding point, so the two
    lemmas above apply to `div` and `sqrt` as defined;
  * kernel-checked readings: 1/3 = 0x3EAAAAAB, 1/0, 0/(-0), -6/3, √4 = 2, √2 = 0x3FB504F3.

  NOT proved here (stated in `Binary32DivSqrtOpen.lean` with `sorry`, outside the `Det`
  library): the composition over raw bit patterns — that `div t a b` and `sqrt t a`, when
  the result is normal, are nearest among *all* binary32 magnitudes across binades (the
  analogue of `roundFin_nearest_binary32` for a rational / irrational target).
-/
import Det.Binary32Round

namespace Det.Binary32

/-! ## 1. Round to odd collapses to round to nearest-even -/

theorem ndist_mul_right (x y D : Nat) : ndist (x * D) (y * D) = ndist x y * D := by
  rcases Nat.eq_zero_or_pos D with hD0 | hD0
  · subst hD0; simp [ndist]
  unfold ndist
  rcases Nat.le_total y x with h | h
  · have hm : y * D ≤ x * D := Nat.mul_le_mul_right D h
    simp only [h, hm, if_true, Nat.sub_mul]
  · have hm : x * D ≤ y * D := Nat.mul_le_mul_right D h
    by_cases h1 : y ≤ x
    · have he : x = y := Nat.le_antisymm h h1
      subst he; simp
    · have h2 : ¬ (y * D ≤ x * D) := by
        intro h2
        have : x * D = y * D := Nat.le_antisymm hm h2
        exact h1 (Nat.le_of_eq (Nat.eq_of_mul_eq_mul_right hD0 this).symm)
      simp only [h1, h2, if_false, Nat.sub_mul]

theorem ndist_comm (a b : Nat) : ndist a b = ndist b a := by
  unfold ndist; split <;> split <;> omega

theorem four_dvd_pow (k : Nat) (hk : 2 ≤ k) : 4 ∣ 2 ^ k := by
  have : 2 ^ k = 2 ^ 2 * 2 ^ (k - 2) := by rw [← Nat.pow_add]; congr 1; omega
  rw [this]; exact Nat.dvd_mul_right _ _

theorem ro_div_nearest (N D k q' : Nat) (hD : 0 < D) (hk : 2 ≤ k) :
    ndist (rne (2 * (N / D) + (if N % D = 0 then 0 else 1)) k * 2 ^ k * D) (2 * N) ≤
      ndist (q' * 2 ^ k * D) (2 * N) := by
  have hdm := Nat.div_add_mod N D
  have hml := Nat.mod_lt N hD
  have hP4 := four_dvd_pow k hk
  have hnear := rne_nearest (2 * (N / D) + (if N % D = 0 then 0 else 1)) k q'
  generalize hQ : N / D = Q at *
  generalize hR : N % D = R at *
  generalize rne (2 * Q + (if R = 0 then 0 else 1)) k = q at *
  generalize 2 ^ k = P at *
  obtain ⟨c, rfl⟩ := hP4
  have ha4 : q * (4 * c) = 4 * (q * c) := by rw [Nat.mul_left_comm]
  have hb4 : q' * (4 * c) = 4 * (q' * c) := by rw [Nat.mul_left_comm]
  rw [ha4, hb4] at hnear ⊢
  generalize q * c = u at *
  generalize q' * c = v at *
  have hN : 2 * N = 2 * Q * D + 2 * R := by rw [Nat.mul_assoc, Nat.mul_comm Q D]; omega
  rw [hN]
  by_cases hR0 : R = 0
  · subst hR0
    simp only [if_true, Nat.add_zero, Nat.mul_zero] at hnear ⊢
    rw [ndist_mul_right, ndist_mul_right]
    rw [ndist_comm (4 * u), ndist_comm (4 * v)]
    exact Nat.mul_le_mul_right D hnear
  · simp only [hR0, if_false] at hnear
    have hQD : 2 * Q * D = 2 * (Q * D) := Nat.mul_assoc 2 Q D
    rw [hQD]
    unfold ndist at hnear ⊢
    -- a = 4u, b = 4v, M = 2Q+1
    rcases Nat.lt_or_ge (4 * u) (2 * Q + 1) with ha | ha <;>
    rcases Nat.lt_or_ge (4 * v) (2 * Q + 1) with hb | hb
    · -- both below: b ≤ a
      have hba : 4 * v ≤ 4 * u := by split at hnear <;> split at hnear <;> omega
      have h1 := Nat.mul_le_mul_right D hba
      have h2 := Nat.mul_le_mul_right D (show 4 * u ≤ 2 * Q by omega)
      simp only [Nat.mul_assoc] at h1 h2 ⊢
      split <;> split <;> omega
    · -- a below, b above: a + b ≥ 4Q+4
      have hs : 4 * Q + 4 ≤ 4 * u + 4 * v := by split at hnear <;> split at hnear <;> omega
      have h1 := Nat.mul_le_mul_right D hs
      have h2 := Nat.mul_le_mul_right D (show 4 * u ≤ 2 * Q by omega)
      have h3 := Nat.mul_le_mul_right D (show 2 * Q + 2 ≤ 4 * v by omega)
      simp only [Nat.add_mul, Nat.mul_assoc] at h1 h2 h3 ⊢
      split <;> split <;> omega
    · -- a above, b below: a + b ≤ 4Q
      have hs : 4 * u + 4 * v ≤ 4 * Q := by split at hnear <;> split at hnear <;> omega
      have h1 := Nat.mul_le_mul_right D hs
      have h2 := Nat.mul_le_mul_right D (show 2 * Q + 2 ≤ 4 * u by omega)
      have h3 := Nat.mul_le_mul_right D (show 4 * v ≤ 2 * Q by omega)
      simp only [Nat.add_mul, Nat.mul_assoc] at h1 h2 h3 ⊢
      split <;> split <;> omega
    · -- both above: a ≤ b
      have hab : 4 * u ≤ 4 * v := by split at hnear <;> split at hnear <;> omega
      have h1 := Nat.mul_le_mul_right D hab
      have h2 := Nat.mul_le_mul_right D (show 2 * Q + 2 ≤ 4 * u by omega)
      simp only [Nat.add_mul, Nat.mul_assoc] at h1 h2 ⊢
      split <;> split <;> omega

/-- `closerSqrt a b N` holds iff `|a - 2√N| ≤ |b - 2√N|`, stated without reals: for
    `a < b` the target lies at or below the midpoint, `2·2√N ≤ a + b`; for `b < a` at or
    above it. -/
def closerSqrt (a b N : Nat) : Prop :=
  a = b ∨ (a < b ∧ 16 * N ≤ (a + b) * (a + b)) ∨ (b < a ∧ (a + b) * (a + b) ≤ 16 * N)

theorem sq_succ (s : Nat) : (s + 1) * (s + 1) = s * s + 2 * s + 1 := by
  rw [Nat.add_mul, Nat.mul_add, Nat.mul_one, Nat.one_mul]; omega

theorem sq_mono {x y : Nat} (h : x ≤ y) : x * x ≤ y * y := Nat.mul_le_mul h h

theorem ro_sqrt_nearest (N k q' : Nat) (hk : 2 ≤ k) :
    closerSqrt (rne (2 * Nat.sqrt N + (if Nat.sqrt N * Nat.sqrt N = N then 0 else 1)) k * 2 ^ k)
      (q' * 2 ^ k) N := by
  have hlo := Nat.sqrt_le N
  have hhi := Nat.lt_succ_sqrt N
  have hP4 := four_dvd_pow k hk
  have hnear := rne_nearest (2 * Nat.sqrt N + (if Nat.sqrt N * Nat.sqrt N = N then 0 else 1)) k q'
  generalize Nat.sqrt N = Q at *
  generalize rne (2 * Q + (if Q * Q = N then 0 else 1)) k = q at *
  generalize 2 ^ k = P at *
  obtain ⟨c, rfl⟩ := hP4
  have ha4 : q * (4 * c) = 4 * (q * c) := by rw [Nat.mul_left_comm]
  have hb4 : q' * (4 * c) = 4 * (q' * c) := by rw [Nat.mul_left_comm]
  rw [ha4, hb4] at hnear ⊢
  generalize q * c = u at *
  generalize q' * c = v at *
  have hsum : (4 * u + 4 * v) * (4 * u + 4 * v) = 16 * ((u + v) * (u + v)) := by
    rw [← Nat.mul_add, Nat.mul_mul_mul_comm]
  unfold closerSqrt
  rw [hsum]
  simp only [Nat.succ_eq_add_one] at hhi
  -- (u+v)² ≥ (Q+1)² > N when u+v ≥ Q+1; (u+v)² ≤ Q² ≤ N when u+v ≤ Q
  have hup : Q + 1 ≤ u + v → N ≤ (u + v) * (u + v) := fun h => by
    have := sq_mono h; omega
  have hdn : u + v ≤ Q → (u + v) * (u + v) ≤ N := fun h => by
    have := sq_mono h; omega
  have hdnQ : u + v ≤ Q → (u + v) * (u + v) ≤ Q * Q := fun h => sq_mono h
  have hupQ : Q ≤ u + v → Q * Q ≤ (u + v) * (u + v) := fun h => sq_mono h
  rcases Nat.lt_trichotomy u v with huv | huv | huv
  · right; left; refine ⟨by omega, ?_⟩
    by_cases hs : Q * Q = N
    · simp only [hs, if_true, Nat.add_zero] at hnear
      have : Q ≤ u + v := by unfold ndist at hnear; split at hnear <;> split at hnear <;> omega
      have := hupQ this; omega
    · simp only [hs, if_false] at hnear
      have : Q + 1 ≤ u + v := by unfold ndist at hnear; split at hnear <;> split at hnear <;> omega
      have := hup this; omega
  · left; omega
  · right; right; refine ⟨by omega, ?_⟩
    by_cases hs : Q * Q = N
    · simp only [hs, if_true, Nat.add_zero] at hnear
      have : u + v ≤ Q := by unfold ndist at hnear; split at hnear <;> split at hnear <;> omega
      have := hdnQ this; omega
    · simp only [hs, if_false] at hnear
      have : u + v ≤ Q := by unfold ndist at hnear; split at hnear <;> split at hnear <;> omega
      have := hdn this; omega

/-- Two distinct multiples of `P` at the same distance from `M`, one of them the RNE
    choice: `M` is exactly half-way, so the RNE choice is even. -/
theorem rne_tie_of_equidistant (M k q' : Nat) (hne : q' ≠ rne M k)
    (heq : ndist (rne M k * 2 ^ k) M = ndist (q' * 2 ^ k) M) : rne M k % 2 = 0 := by
  have hs := rne_spec M k
  apply rne_tie_even
  have hdm := Nat.div_add_mod M (2 ^ k)
  have hP : 0 < 2 ^ k := Nat.two_pow_pos k
  have hml := Nat.mod_lt M hP
  have hge := rne_ge M k
  have hle := rne_le M k
  generalize rne M k = q at *
  generalize 2 ^ k = P at *
  generalize M / P = d at *
  generalize M % P = r at *
  unfold ndist at heq
  have hPd : P * d = d * P := Nat.mul_comm _ _
  have hqd : q = d ∨ q = d + 1 := by omega
  rcases Nat.lt_or_ge q' q with h | h
  · have h1 : q' * P + P ≤ q * P := by
      have := Nat.mul_le_mul_right P (Nat.succ_le_of_lt h); rw [Nat.succ_mul] at this; exact this
    rcases hqd with rfl | rfl
    · split at heq <;> split at heq <;> omega
    · rw [Nat.succ_mul] at h1 hs heq
      split at heq <;> split at heq <;> omega
  · have h' : q < q' := by omega
    have h1 : q * P + P ≤ q' * P := by
      have := Nat.mul_le_mul_right P (Nat.succ_le_of_lt h'); rw [Nat.succ_mul] at this; exact this
    rcases hqd with rfl | rfl
    · split at heq <;> split at heq <;> omega
    · rw [Nat.succ_mul] at h1 hs heq
      split at heq <;> split at heq <;> omega

theorem ro_div_tie (N D k q' : Nat) (hD : 0 < D) (hk : 2 ≤ k)
    (hne : q' ≠ rne (2 * (N / D) + (if N % D = 0 then 0 else 1)) k)
    (heq : ndist (rne (2 * (N / D) + (if N % D = 0 then 0 else 1)) k * 2 ^ k * D) (2 * N) =
      ndist (q' * 2 ^ k * D) (2 * N)) :
    rne (2 * (N / D) + (if N % D = 0 then 0 else 1)) k % 2 = 0 := by
  have hdm := Nat.div_add_mod N D
  have hml := Nat.mod_lt N hD
  by_cases hR : N % D = 0
  · apply rne_tie_of_equidistant _ k q' (by simpa [hR] using hne)
    have hN : 2 * N = (2 * (N / D) + (if N % D = 0 then 0 else 1)) * D := by
      simp only [hR, if_true, Nat.add_zero]
      rw [Nat.mul_assoc, Nat.mul_comm (N / D) D]; omega
    rw [hN, ndist_mul_right, ndist_mul_right] at heq
    exact Nat.eq_of_mul_eq_mul_right hD heq
  · exfalso
    have hP4 := four_dvd_pow k hk
    have hP0 : 0 < 2 ^ k := Nat.two_pow_pos k
    simp only [hR, if_false] at hne heq
    generalize hQ : N / D = Q at *
    generalize hRR : N % D = R at *
    generalize rne (2 * Q + 1) k = q at *
    generalize 2 ^ k = P at *
    obtain ⟨c, rfl⟩ := hP4
    have hc : 0 < c := by omega
    have ha4 : q * (4 * c) * D = 4 * (q * c * D) := by
      rw [Nat.mul_left_comm, Nat.mul_assoc]
    have hb4 : q' * (4 * c) * D = 4 * (q' * c * D) := by
      rw [Nat.mul_left_comm, Nat.mul_assoc]
    rw [ha4, hb4] at heq
    have huv : q * c * D ≠ q' * c * D := by
      intro h
      exact hne (Nat.eq_of_mul_eq_mul_right hc (Nat.eq_of_mul_eq_mul_right hD h)).symm
    -- equal distance from 2N with distinct points: they are mirror images, 4(x+y) = 4N
    have hsum : q * c * D + q' * c * D = N := by
      unfold ndist at heq; split at heq <;> split at heq <;> omega
    rw [← Nat.add_mul, ← hdm, Nat.mul_comm] at hsum
    have := congrArg (· % D) hsum
    simp only [Nat.mul_mod_right, Nat.mul_add_mod, Nat.mod_eq_of_lt hml] at this
    exact hR this.symm

/-- Ties for the square root: if another grid point is exactly as close to `2√N`,
    the RNE choice is even. (A tie forces `N` to be a perfect square.) -/
theorem ro_sqrt_tie (N k q' : Nat) (hk : 2 ≤ k)
    (hne : q' ≠ rne (2 * Nat.sqrt N + (if Nat.sqrt N * Nat.sqrt N = N then 0 else 1)) k)
    (h1 : closerSqrt (rne (2 * Nat.sqrt N + (if Nat.sqrt N * Nat.sqrt N = N then 0 else 1)) k * 2 ^ k)
      (q' * 2 ^ k) N)
    (h2 : closerSqrt (q' * 2 ^ k)
      (rne (2 * Nat.sqrt N + (if Nat.sqrt N * Nat.sqrt N = N then 0 else 1)) k * 2 ^ k) N) :
    rne (2 * Nat.sqrt N + (if Nat.sqrt N * Nat.sqrt N = N then 0 else 1)) k % 2 = 0 := by
  have hlo := Nat.sqrt_le N
  have hhi := Nat.lt_succ_sqrt N
  have hP4 := four_dvd_pow k hk
  have hP0 : 0 < 2 ^ k := Nat.two_pow_pos k
  simp only [Nat.succ_eq_add_one] at hhi
  generalize hQ : Nat.sqrt N = Q at *
  generalize hq : rne (2 * Q + (if Q * Q = N then 0 else 1)) k = q at *
  -- keep `rne` visible for the final step
  have hqr := hq
  generalize hPk : 2 ^ k = P at *
  obtain ⟨c, rfl⟩ := hP4
  have hc : 0 < c := by omega
  have ha4 : q * (4 * c) = 4 * (q * c) := by rw [Nat.mul_left_comm]
  have hb4 : q' * (4 * c) = 4 * (q' * c) := by rw [Nat.mul_left_comm]
  rw [ha4, hb4] at h1 h2
  have huv : q * c ≠ q' * c := fun h => hne (Nat.eq_of_mul_eq_mul_right hc h).symm
  generalize hu : q * c = u at *
  generalize hv : q' * c = v at *
  have hsum : (4 * u + 4 * v) * (4 * u + 4 * v) = 16 * ((u + v) * (u + v)) := by
    rw [← Nat.mul_add, Nat.mul_mul_mul_comm]
  have hsum' : (4 * v + 4 * u) * (4 * v + 4 * u) = 16 * ((u + v) * (u + v)) := by
    rw [Nat.add_comm (4 * v), hsum]
  unfold closerSqrt at h1 h2
  rw [hsum] at h1; rw [hsum'] at h2
  have hN : N = (u + v) * (u + v) := by omega
  -- then `Nat.sqrt N = u + v`, the root is exact and the sticky bit is 0
  have hQS : Q = u + v := by
    rcases Nat.lt_trichotomy Q (u + v) with h | h | h
    · have := sq_mono (show Q + 1 ≤ u + v by omega); omega
    · exact h
    · have := sq_mono (show u + v + 1 ≤ Q by omega); have := sq_succ (u + v); omega
  subst hQS
  have hex : (u + v) * (u + v) = N := hN.symm
  simp only [hex, if_true, Nat.add_zero] at hq
  rw [← hq]
  apply rne_tie_of_equidistant (2 * (u + v)) k q' (by rw [hq]; exact hne)
  rw [hq, hPk, hb4, ha4]
  unfold ndist; split <;> split <;> omega

/-! ## 2. Division and square root, by integer digit recurrence -/

/-- `Nat.sqrt` is the unique root: from the two bracketing inequalities. -/
theorem sqrt_eq_of_bounds (N Q : Nat) (h1 : Q * Q ≤ N) (h2 : N < (Q + 1) * (Q + 1)) :
    Nat.sqrt N = Q := by
  have hlo := Nat.sqrt_le N
  have hhi := Nat.lt_succ_sqrt N
  simp only [Nat.succ_eq_add_one] at hhi
  generalize Nat.sqrt N = S at *
  rcases Nat.lt_trichotomy S Q with h | h | h
  · have := sq_mono (show S + 1 ≤ Q by omega); omega
  · exact h
  · have := sq_mono (show Q + 1 ≤ S by omega); omega

/-- Sticky significand of `ma / mb` with 26 extra quotient bits: `2⌊ma·2^26/mb⌋ + [rem ≠ 0]`.
    Its value at exponent `ea - eb - 27` is the quotient rounded to odd. -/
def divSig (ma mb : Nat) : Nat :=
  2 * (ma * 2 ^ 26 / mb) + (if ma * 2 ^ 26 % mb = 0 then 0 else 1)

/-- Sticky significand of `√(m·2^26)`: `2⌊√(m·2^26)⌋ + [inexact]`. -/
def sqrtSig (m : Nat) : Nat :=
  2 * Nat.sqrt (m * 2 ^ 26) + (if Nat.sqrt (m * 2 ^ 26) * Nat.sqrt (m * 2 ^ 26) = m * 2 ^ 26 then 0 else 1)

/-- Division under the binary32 `f32@Det` contract: DAZ on inputs, RNE, FTZ on the output,
    every NaN result canonical. No reciprocal seed, no FMA: the exact quotient is bracketed by
    integer division and rounded once by `roundFin`. -/
def div (t : Tininess) (a b : UInt32) : UInt32 :=
  match decode a, decode b with
  | .nan, _ => canonNaN
  | _, .nan => canonNaN
  | .inf _, .inf _ => canonNaN
  | .zero _, .zero _ => canonNaN
  | .inf p, .zero q => mkInf (p != q)
  | .inf p, .fin q _ _ => mkInf (p != q)
  | .zero p, .inf q => mkZero (p != q)
  | .fin p _ _, .inf q => mkZero (p != q)
  | .zero p, .fin q _ _ => mkZero (p != q)
  | .fin p _ _, .zero q => mkInf (p != q)
  | .fin p ma ea, .fin q mb eb => roundFin t (p != q) (divSig ma mb) (ea - eb - 27)

/-- Square root under the same contract. `√(-0) = -0`, a negative finite or `-∞` gives the
    canonical NaN. The exponent is made even (exactly, by doubling the significand), the
    significand is scaled by `2^26` and its integer root bracketed. -/
def sqrt (t : Tininess) (a : UInt32) : UInt32 :=
  match decode a with
  | .nan => canonNaN
  | .inf false => mkInf false
  | .inf true => canonNaN
  | .zero p => mkZero p
  | .fin true _ _ => canonNaN
  | .fin false m e =>
    if e % 2 = 0 then roundFin t false (sqrtSig m) (e / 2 - 14)
    else roundFin t false (sqrtSig (2 * m)) ((e - 1) / 2 - 14)

/-! ### The sticky bit lies at least two places below the rounding point -/

theorem divSig_window (ma mb : Nat) (ha1 : 8388608 ≤ ma) (ha2 : ma < 16777216)
    (hb1 : 8388608 ≤ mb) (hb2 : mb < 16777216) :
    67108864 ≤ divSig ma mb ∧ divSig ma mb < 268435456 := by
  have hb : 0 < mb := by omega
  have hq1 : 33554432 ≤ ma * 2 ^ 26 / mb :=
    (Nat.le_div_iff_mul_le hb).2 (by rw [show (2:Nat) ^ 26 = 67108864 from rfl]; omega)
  have hq2 : ma * 2 ^ 26 / mb < 134217728 :=
    (Nat.div_lt_iff_lt_mul hb).2 (by rw [show (2:Nat) ^ 26 = 67108864 from rfl]; omega)
  unfold divSig; split <;> omega

theorem sqrtSig_window (m : Nat) (h1 : 8388608 ≤ m) (h2 : m < 33554432) :
    33554432 ≤ sqrtSig m ∧ sqrtSig m < 268435456 := by
  have hlo := Nat.sqrt_le (m * 2 ^ 26)
  have hhi := Nat.lt_succ_sqrt (m * 2 ^ 26)
  simp only [Nat.succ_eq_add_one] at hhi
  generalize hS : Nat.sqrt (m * 2 ^ 26) = S at *
  rw [show (2:Nat) ^ 26 = 67108864 from rfl] at hlo hhi
  have hS1 : 16777216 ≤ S := by
    rcases Nat.lt_or_ge S 16777216 with h | h
    · have := sq_mono (show S + 1 ≤ 16777216 by omega); omega
    · exact h
  have hS2 : S < 134217728 := by
    rcases Nat.lt_or_ge S 134217728 with h | h
    · exact h
    · have := sq_mono h; omega
  unfold sqrtSig; rw [hS]; split <;> omega

/-- In the window, `roundFin` rounds at `k = log2 M + 1 - 24 ≥ 2`: the hypotheses of
    `ro_div_nearest` / `ro_sqrt_nearest` hold. -/
theorem round_pos_ge_two (M : Nat) (h : 33554432 ≤ M) : 2 ≤ Nat.log2 M + 1 - 24 := by
  have : 25 ≤ Nat.log2 M := Nat.le_log2 (by omega) |>.2 (by rw [show (2:Nat) ^ 25 = 33554432 from rfl]; exact h)
  omega

-- Readings, kernel-checked: 1/3 = 0x3EAAAAAB, 1/0 = +inf, 0/0 = canonical NaN, -6/3 = -2.
example : div .afterRounding 0x3F800000 0x40400000 = 0x3EAAAAAB := by decide
example : div .afterRounding 0x3F800000 0x00000000 = 0x7F800000 := by decide
example : div .afterRounding 0x00000000 0x80000000 = 0x7FC00000 := by decide
example : div .afterRounding 0xC0C00000 0x40400000 = 0xC0000000 := by decide

-- √4 = 2 and √2 = 0x3FB504F3: the integer roots are pinned by `sqrt_eq_of_bounds`, the rest
-- is kernel evaluation.
example : sqrt .afterRounding 0x40800000 = 0x40000000 := by
  have hs : Nat.sqrt (2 * 8388608 * 2 ^ 26) = 33554432 :=
    sqrt_eq_of_bounds _ _ (by decide) (by decide)
  have hd : decode 0x40800000 = .fin false 8388608 (-21) := by decide
  simp only [sqrt, hd, sqrtSig, show ((-21 : Int) % 2 = 0) = False from by decide, if_false, hs]
  decide

example : sqrt .afterRounding 0x40000000 = 0x3FB504F3 := by
  have hs : Nat.sqrt (8388608 * 2 ^ 26) = 23726566 :=
    sqrt_eq_of_bounds _ _ (by decide) (by decide)
  have hd : decode 0x40000000 = .fin false 8388608 (-22) := by decide
  simp only [sqrt, hd, sqrtSig, show ((-22 : Int) % 2 = 0) = True from by decide, if_true, hs]
  decide

end Det.Binary32
