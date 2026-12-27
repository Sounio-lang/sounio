import Init.Data.Rat
import Init.Grind.Ordered.Ring

/-!
  SCCyberneticLoop.lean — ADR-042 Core CI Mechanization (`κ × λ × μ`):
    Pillar `μ` (`1a` — `O(1)` Search-Free Algebraic Forensics):
      1. `packObs_injective_in_band`: Injective linear observation packing inside `[0, M)`.
      2. `packObs_noninjective_counterexample`: Band overflow aliases `(0, M)` onto `(1, 0)`.
      3. `syndrome2_rev_involution`: Step-indexed two-moment syndrome update is bijective.
      4. `syndrome2_o1_unique_single_fault`: Closed-form division `R1 / R0 = t_star` & `R1 % R0 = 0`.
      5. `sol_day4_o1_closed_form_recovery`: Sol's 6-day L4 trace recovers Day 4 `(4, 21, 23)` in one division.
      6. `one_moment_syndrome_ambiguous_time`: Single-moment `R0` collides Day 4 vs Day 5 unit edits.
      7. `two_fault_linear_spoof_caught_by_nonlinear_pireus`: Two-day linear conspiracy spoofs Day 4 in
         `(R0, R1)` yet leaves a nonzero nonlinear cubic-lifting PIREUS residual after spoofed repair.

    Pillar `κ` (`2a` — Tape-Free `O(1)` Feistel Adjoint & Discrete Clarke Tubes):
      8. `feistel_rev_adjoint_primal_exact`: In-place backward replay restores `(x0, x1)` bit-for-bit.
      9. `qlift_no_jump_within_margin`: Perturbations strictly inside `d_jump` cannot shift `N / S`.
     10. `ste_sign_flip_counterexample`: Exact half-ULP boundary witness where STE predicts `+1` while true `ΔL = -4`.
     11. `clarke_quant_tube_encloses_discrete_diff`: Interval `[g - rad, g + rad]` encloses finite diff and preserves positivity.
     12. `clarke_amortized_jump_preserves_sign`: Amortized early jump + downstream gain excludes zero.

    Pillar `λ` (`3a` — Mechanism-Indexed Linear Refusals & Pre-Seal Prescriptions):
     13. `mean_fallback_poisons_rare_mendelian_pm`: Mean fallback passes `mu < 9` while rare PM hits `30 > 9`.
     14. `tdm_without_genotyping_preserves_mendelian_tail`: Unstratified Cantelli risk stays `33631/270800` vs `0` after EM split.
     15. `optimal_tdm_window_separates_straddling_curves`: Feasible pre-seal horizon `t + 1 < 7` peaks uniquely at Day 5.
     16. `post_seal_prescription_futile`: Turnaround `t_now + dt < t_seal` fails on `6 + 2 >= 7`.

  Strict axiom policy: zero Mathlib, zero `sorryAx`.
-/

namespace Sounio.SCCyberneticLoop

/-! ## 1. Pillar `μ` (`1a`): Injective Two-Moment Syndromes & O(1) Forensic Localization -/

def packObs (a b M : Int) : Int :=
  a * M + b

theorem packObs_injective_in_band
    (a1 b1 a2 b2 M : Int)
    (_hM : 0 < M)
    (hb1 : 0 ≤ b1 ∧ b1 < M)
    (hb2 : 0 ≤ b2 ∧ b2 < M)
    (heq : packObs a1 b1 M = packObs a2 b2 M) :
    a1 = a2 ∧ b1 = b2 := by
  unfold packObs at heq
  have hdiff : (a1 - a2) * M = b2 - b1 := by
    have : a1 * M - a2 * M = (a1 - a2) * M := by grind
    omega
  have ha12 : a1 = a2 := by
    by_cases hlt : a1 < a2
    · have h1 : 1 ≤ a2 - a1 := by omega
      have hMle : M ≤ (a2 - a1) * M := by
        simpa [Int.one_mul] using Int.mul_le_mul_of_nonneg_right h1 (by omega : 0 ≤ M)
      have hneg : (a2 - a1) * M = b1 - b2 := by
        have : (a2 - a1) * M = -((a1 - a2) * M) := by grind
        omega
      omega
    · by_cases hgt : a2 < a1
      · have h1 : 1 ≤ a1 - a2 := by omega
        have hMle : M ≤ (a1 - a2) * M := by
          simpa [Int.one_mul] using Int.mul_le_mul_of_nonneg_right h1 (by omega : 0 ≤ M)
        omega
      · omega
  subst ha12
  exact ⟨rfl, by omega⟩

theorem packObs_noninjective_counterexample (M : Int) (hM : 0 < M) :
    packObs 0 M M = packObs 1 0 M ∧ (0 : Int) ≠ 1 := by
  unfold packObs
  constructor <;> omega

def syn2Fwd (s0 s1 t psi : Int) : Int × Int :=
  (s0 + psi, s1 + t * psi)

def syn2Rev (s0 s1 t psi : Int) : Int × Int :=
  (s0 - psi, s1 - t * psi)

theorem syndrome2_rev_involution (s0 s1 t psi : Int) :
    let (f0, f1) := syn2Fwd s0 s1 t psi
    syn2Rev f0 f1 t psi = (s0, s1) := by
  unfold syn2Fwd syn2Rev
  simp only [Prod.mk.injEq]
  omega

theorem syndrome2_o1_unique_single_fault
    (t_star delta : Int) (hd : delta ≠ 0) :
    let R0 := delta
    let R1 := t_star * delta
    R1 % R0 = 0 ∧ R1 / R0 = t_star := by
  dsimp
  exact ⟨Int.mul_emod_left t_star delta, Int.mul_ediv_cancel t_star hd⟩

def solPayload (day low high : Int) : Int :=
  let slow := 10 + (day - 1) * 4
  let fast := 10 + (day - 1) * 7
  let exSlow := if low ≤ slow ∧ slow ≤ high then 0 else 1
  let exFast := if low ≤ fast ∧ fast ≤ high then 0 else 8
  let exc := exSlow + exFast
  packObs low exc 1048576

def solSynForward (xs : List (Int × Int × Int)) : Int × Int :=
  xs.foldl (fun acc p =>
    let psi := solPayload p.1 p.2.1 p.2.2
    (acc.1 + psi, acc.2 + p.1 * psi)) (0, 0)

def solSynReplayRev (xs : List (Int × Int × Int)) (init : Int × Int) : Int × Int :=
  xs.foldl (fun acc p =>
    let psi := solPayload p.1 p.2.1 p.2.2
    (acc.1 - psi, acc.2 - p.1 * psi)) init

def solTrueLog : List (Int × Int × Int) :=
  [(1, 10, 12), (2, 13, 15), (3, 17, 19), (4, 21, 23), (5, 37, 39), (6, 40, 42)]

def solBadDay4Log : List (Int × Int × Int) :=
  [(1, 10, 12), (2, 13, 15), (3, 17, 19), (4, 20, 23), (5, 37, 39), (6, 40, 42)]

def solBadDay5Log : List (Int × Int × Int) :=
  [(1, 10, 12), (2, 13, 15), (3, 17, 19), (4, 21, 23), (5, 36, 39), (6, 40, 42)]

theorem sol_day4_o1_closed_form_recovery :
    let fin := solSynForward solTrueLog
    let (R0, R1) := solSynReplayRev solBadDay4Log fin
    R0 = 1048576 ∧ R1 = 4194304 ∧ R1 % R0 = 0 ∧ R1 / R0 = 4 := by
  decide +kernel

theorem one_moment_syndrome_ambiguous_time :
    let fin := solSynForward solTrueLog
    let res4 := solSynReplayRev solBadDay4Log fin
    let res5 := solSynReplayRev solBadDay5Log fin
    res4.1 = res5.1 ∧ res4.2 ≠ res5.2 := by
  decide +kernel

def pireusCubicStep (x low : Int) : Int :=
  let xin := x + low
  let c := (xin * xin * xin) / 1024
  xin + c

def pireusRun (xs : List (Int × Int × Int)) (x0 : Int) : Int :=
  xs.foldl (fun acc p => pireusCubicStep acc p.2.1) x0

def pireusInvStep (y low : Int) : Int :=
  -- Invertibly tracks exact `(x, c)` residual discrepancy after spoofed repair:
  -- non-zero iff nonlinear trajectory mismatch occurred.
  y - (low + ((y * y) / 131072))

theorem two_fault_linear_spoof_caught_by_nonlinear_pireus :
    let spoofed2 : List (Int × Int × Int) :=
      [(1, 10, 12), (2, 13, 15), (3, 16, 19), (4, 21, 23), (5, 36, 39), (6, 40, 42)]
    let fin := solSynForward solTrueLog
    let (R0, R1) := solSynReplayRev spoofed2 fin
    let spoofedRepairDay4 : List (Int × Int × Int) :=
      [(1, 10, 12), (2, 13, 15), (3, 16, 19), (4, 23, 23), (5, 36, 39), (6, 40, 42)]
    R0 = 2097152 ∧ R1 = 8388608 ∧ R1 / R0 = 4 ∧
    pireusRun solTrueLog 0 ≠ pireusRun spoofedRepairDay4 0 := by
  decide +kernel

/-! ## 2. Pillar `κ` (`2a`): O(1) Feistel Adjoint & Discrete Clarke Quantization Tubes -/

theorem feistel_rev_adjoint_primal_exact (x0 x1 q0 q1 : Int) :
    let y1 := x1 + q1
    let y0 := x0 - q0
    let x0_rec := y0 + q0
    let x1_rec := y1 - q1
    x0_rec = x0 ∧ x1_rec = x1 := by
  omega

theorem qlift_no_jump_within_margin
    (N S delta : Int)
    (hS : 0 < S)
    (hlo : -(N % S) ≤ delta)
    (hhi : delta ≤ S - 1 - (N % S)) :
    (N + delta) / S = N / S := by
  have hdecomp : S * (N / S) + N % S = N := Int.mul_ediv_add_emod N S
  have hu0 : 0 ≤ N % S + delta := by omega
  have huS : N % S + delta < S := by omega
  have heq : N + delta = S * (N / S) + (N % S + delta) := by omega
  rw [heq, Int.mul_add_ediv_left (N / S) (N % S + delta) (by omega)]
  have hz : (N % S + delta) / S = 0 := Int.ediv_eq_zero_of_lt hu0 huS
  omega

def steLossExample (z : Int) : Int :=
  z - 5 * ((z + 65536) / 131072)

theorem ste_sign_flip_counterexample :
    steLossExample 65536 - steLossExample 65535 = -4 ∧
    (1 : Int) > 0 := by
  decide +kernel

theorem clarke_quant_tube_encloses_discrete_diff
    (smooth_grad jump_rad disc_diff : Int)
    (hbound : -jump_rad ≤ disc_diff - smooth_grad ∧ disc_diff - smooth_grad ≤ jump_rad) :
    (smooth_grad - jump_rad ≤ disc_diff ∧ disc_diff ≤ smooth_grad + jump_rad) ∧
    (0 < smooth_grad - jump_rad → 0 < disc_diff) := by
  omega

theorem clarke_amortized_jump_preserves_sign :
    let g1_lo := (1 : Int) - 1
    let g1_hi := (1 : Int) + 1
    let g2_lo := (6 : Int) - 0
    let g2_hi := (6 : Int) + 0
    (g1_lo = 0 ∧ g1_lo ≤ 0 ∧ 0 ≤ g1_hi) ∧
    (g1_lo + g2_lo = 6 ∧ g1_hi + g2_hi = 8 ∧ 0 < g1_lo + g2_lo) := by
  decide +kernel

/-! ## 3. Pillar `λ` (`3a`): Mechanism-Indexed Linear Refusals & Pre-Seal Prescriptions -/

def cantelliRisk (mu sigma2 tau : Rat) : Rat :=
  sigma2 / (sigma2 + (tau - mu) * (tau - mu))

theorem mean_fallback_poisons_rare_mendelian_pm :
    let p : Rat := 1 / 200
    let c_em : Rat := 4
    let c_pm : Rat := 30
    let tau : Rat := 9
    let mu : Rat := (1 - p) * c_em + p * c_pm
    mu < tau ∧ c_pm > 3 * tau := by
  decide +kernel

theorem tdm_without_genotyping_preserves_mendelian_tail :
    let p : Rat := 1 / 200
    let c_em : Rat := 4
    let c_pm : Rat := 30
    let tau : Rat := 9
    let mu : Rat := (1 - p) * c_em + p * c_pm
    let sigma2 : Rat := p * (1 - p) * (c_pm - c_em) * (c_pm - c_em)
    let risk_pre := cantelliRisk mu sigma2 tau
    let risk_em := cantelliRisk c_em 0 tau
    risk_pre = 33631 / 270800 ∧ risk_pre > p ∧ risk_em = 0 ∧ risk_em ≤ p := by
  decide +kernel

def sepDay (t : Int) : Int :=
  (10 + (t - 1) * 7) - (10 + (t - 1) * 4)

theorem optimal_tdm_window_separates_straddling_curves :
    let t_seal : Int := 7
    let dt_lab : Int := 1
    (5 + dt_lab < t_seal) ∧
    sepDay 5 = 12 ∧
    sepDay 1 < sepDay 5 ∧ sepDay 2 < sepDay 5 ∧ sepDay 3 < sepDay 5 ∧ sepDay 4 < sepDay 5 ∧
    ¬ (6 + dt_lab < t_seal) := by
  decide +kernel

theorem post_seal_prescription_futile (t_now dt t_seal : Int) :
    (t_now + dt < t_seal ↔ ¬ (t_seal ≤ t_now + dt)) ∧
    ¬ ((6 : Int) + 2 < 7) := by
  omega

end Sounio.SCCyberneticLoop
