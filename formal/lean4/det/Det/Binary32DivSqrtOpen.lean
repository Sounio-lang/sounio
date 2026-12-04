/-
  formal/lean4/det/Det/Binary32DivSqrtOpen.lean

  OPEN GOALS for `Det.Binary32.div` / `Det.Binary32.sqrt` (statements only, `sorry`).
  This file is NOT imported by the `Det` library: `Det` stays sorry-free, and none of
  these theorems is in `formal/lean4/AxiomReport.lean`. Check it with
    cd formal/lean4 && lake env lean det/Det/Binary32DivSqrtOpen.lean
  Each `sorry` below is a goal still to prove, nothing else:

  1. `div_rn_nearest`  — a normal result is nearest to `a / b` among all binary32
     magnitudes (every binade), comparison exact in integers at a common scale `S`.
  2. (not yet stated)  — ties to even for `div`, lifting `ro_div_tie` through `roundFin_large`.
  3. `sqrt_rn_nearest` — the same for `√a`, comparison through `closerSqrt`-style squares.
  4. (not yet stated)  — ties to even for `sqrt`, lifting `ro_sqrt_tie`.

  What is already proved and how it should be used: `ro_div_nearest` / `ro_sqrt_nearest`
  give nearest at the rounding grid of `roundFin` (`k ≥ 2` by `divSig_window` /
  `sqrtSig_window` / `round_pos_ge_two`); `roundFin_large` gives the decoded significand
  and exponent; what is missing is the cross-binade step of `rne_nearest_all` with a
  rational (resp. irrational) target, and the carry case `rne M k = 2^24`.
-/
import Det.Binary32DivSqrt

namespace Det.Binary32

/-- A normal pattern: biased exponent in `[1, 254]`. -/
def IsNormal (x : UInt32) : Prop := 1 ≤ (unpack x).e ∧ (unpack x).e ≤ 254

theorem div_rn_nearest (t : Tininess) (a b : UInt32) (ha : IsNormal a) (hb : IsNormal b)
    (hr : IsNormal (div t a b)) (pa pb : Bool) (ma mb : Nat) (ea eb : Int)
    (hda : decode a = .fin pa ma ea) (hdb : decode b = .fin pb mb eb) :
    ∃ q e2, decode (div t a b) = .fin (pa != pb) q e2 ∧ 8388608 ≤ q ∧ q < 16777216 ∧
      ∀ (q' : Nat) (e' S : Int), q' < 2 ^ 24 → S ≤ e2 → S ≤ e' → S ≤ ea - eb →
        ndist (q * 2 ^ (e2 - S).toNat * mb) (ma * 2 ^ (ea - eb - S).toNat) ≤
          ndist (q' * 2 ^ (e' - S).toNat * mb) (ma * 2 ^ (ea - eb - S).toNat) := by
  sorry

theorem sqrt_rn_nearest (t : Tininess) (a : UInt32) (ha : IsNormal a)
    (hr : IsNormal (sqrt t a)) (m : Nat) (e : Int) (hda : decode a = .fin false m e) :
    ∃ q e2, decode (sqrt t a) = .fin false q e2 ∧ 8388608 ≤ q ∧ q < 16777216 ∧
      ∀ (q' : Nat) (e' S : Int), q' < 2 ^ 24 → S ≤ e2 → S ≤ e' → 2 * S ≤ e →
        -- |q·2^e2 - √(m·2^e)| ≤ |q'·2^e' - √(m·2^e)|, both sides scaled by 2^(-S)
        closerSqrt (2 * (q * 2 ^ (e2 - S).toNat)) (2 * (q' * 2 ^ (e' - S).toNat))
          (m * 2 ^ (e - 2 * S).toNat) := by
  sorry

end Det.Binary32
