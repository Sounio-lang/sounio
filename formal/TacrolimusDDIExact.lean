/-
Machine-checked exact integer/outward-rounded pharmacology theorems for the
Tacrolimus + Sirolimus CYP3A4 / P-gp drug-drug interaction model
(`stdlib/darwin_pbpk/ddi/tacrolimus_sirolimus_ddi.sio`,
`formal/lean4/SounioTacrolimusDDI.lean`, and
`demos/faers_cyp_ddi_verdict/`).

All proofs are axiom-free (zero `sorry`, zero custom axioms).
-/

namespace Sounio.TacrolimusDDIExact

/-- Exact integer ceiling division `ceil(a / d)` for `d > 0`. -/
def ceilDiv (a d : Nat) : Nat :=
  if d == 0 then 0 else (a + d - 1) / d

/-- Exact integer Michaelis-Menten cross-multiplied monotonicity core:
    for `0 <= r`, `0 <= k`, `c1 <= c2`,
      `r * c1 * (k + c2) <= r * c2 * (k + c1)`. -/
theorem mmCrossMul_monotone (r c1 c2 k : Int)
    (hr : 0 ≤ r) (hk : 0 ≤ k) (hc : c1 ≤ c2) :
    r * c1 * (k + c2) ≤ r * c2 * (k + c1) := by
  have h1 : r * c1 * (k + c2) = r * c1 * k + r * (c1 * c2) := by
    rw [Int.mul_add, Int.mul_assoc r c1 c2]
  have h2 : r * c2 * (k + c1) = r * c2 * k + r * (c1 * c2) := by
    rw [Int.mul_add, Int.mul_assoc r c2 c1, Int.mul_comm c2 c1]
  rw [h1, h2]
  have hrc : r * c1 ≤ r * c2 := Int.mul_le_mul_of_nonneg_left hc hr
  have hrck : r * c1 * k ≤ r * c2 * k := Int.mul_le_mul_of_nonneg_right hrc hk
  omega

/-- Outward-rounded additive PBox composition never narrows uncertainty width. -/
theorem outwardAddWidth_ge_left (a_lo a_hi b_lo b_hi : Nat)
    (ha : a_lo ≤ a_hi) (hb : b_lo ≤ b_hi) :
    a_hi - a_lo ≤ (a_hi + b_hi) - (a_lo + b_lo) := by
  omega

/-- Outward-rounded integer Fréchet multiplicative bioavailability boost
    (`combo_lo = floor(f_lo * (1e6 + d_lo) / 1e6)`,
     `combo_hi = ceil(f_hi * (1e6 + d_hi) / 1e6)`) never narrows the baseline
    bioavailability interval `[f_lo, f_hi]` (before `[0, 100%]` clamping). -/
theorem outwardScaleComboWidth_ge_base (f_lo f_hi d_lo d_hi : Nat)
    (hf : f_lo ≤ f_hi) (hd : d_lo ≤ d_hi) :
    f_hi - f_lo ≤
      (f_hi * (1000000 + d_hi) + 999999) / 1000000 -
      (f_lo * (1000000 + d_lo)) / 1000000 := by
  have hprod : f_lo * d_lo ≤ f_hi * d_hi := Nat.mul_le_mul hf hd
  have hexp_lo : f_lo * (1000000 + d_lo) = f_lo * 1000000 + f_lo * d_lo := Nat.mul_add f_lo 1000000 d_lo
  have hexp_hi : f_hi * (1000000 + d_hi) = f_hi * 1000000 + f_hi * d_hi := Nat.mul_add f_hi 1000000 d_hi
  have hdiff : (f_hi - f_lo) * 1000000 + f_lo * (1000000 + d_lo) ≤ f_hi * (1000000 + d_hi) := by
    rw [hexp_lo, hexp_hi]
    have hmul : (f_hi - f_lo) * 1000000 + f_lo * 1000000 = f_hi * 1000000 := by
      have := Nat.add_mul (f_hi - f_lo) f_lo 1000000
      have hsub : f_hi - f_lo + f_lo = f_hi := Nat.sub_add_cancel hf
      rw [hsub] at this
      exact this.symm
    omega
  omega

/-- Epistemic confidence decay under DDI composition never increases confidence. -/
theorem confDecay_le_min (c1 c2 : Nat) :
    (min c1 c2 * 99) / 100 ≤ min c1 c2 := by
  omega

/-- Outward-rounded upper bioavailability bound (in ppm, clamped to 1,000,000). -/
def comboHiPpm (f_hi r_hi k_lo conc : Nat) : Nat :=
  let d_hi := ceilDiv (r_hi * conc) (k_lo + conc)
  let raw_hi := ceilDiv (f_hi * (1000000 + d_hi)) 1000000
  min 1000000 raw_hi

/-- Outward-rounded lower bioavailability bound (in ppm). -/
def comboLoPpm (f_lo r_lo k_hi conc : Nat) : Nat :=
  let d_lo := (r_lo * conc) / (k_hi + conc)
  (f_lo * (1000000 + d_lo)) / 1000000

/-- Zero-axiom kernel certificate for lower-trough Sirolimus co-administration
    (`[S] = 6,000 ng/L`, `F_base ∈ [200000, 300000]` ppm, `R_max ∈ [150000, 450000]` ppm,
     `K_i ∈ [2000, 8000]` ng/L): `combo_hi = 401,250 ppm <= 410,000 ppm` cap. -/
theorem tacrolimus_siro6_therapeutic_verified :
    comboHiPpm 300000 450000 2000 6000 = 401250 ∧
    comboHiPpm 300000 450000 2000 6000 ≤ 410000 ∧
    comboLoPpm 200000 150000 8000 6000 = 212857 ∧
    300000 - 200000 ≤
      comboHiPpm 300000 450000 2000 6000 - comboLoPpm 200000 150000 8000 6000 := by
  decide

/-- Zero-axiom kernel certificate for standard Sirolimus co-administration
    (`[S] = 12,000 ng/L`): worst-case `K_i = 2,000 ng/L` gives `combo_hi = 415,715 ppm`,
    exceeding the `410,000 ppm` cap -> ALERT. -/
theorem tacrolimus_siro12_therapeutic_verified :
    comboHiPpm 300000 450000 2000 12000 = 415715 ∧
    410000 < comboHiPpm 300000 450000 2000 12000 ∧
    comboLoPpm 200000 150000 8000 12000 = 218000 ∧
    300000 - 200000 ≤
      comboHiPpm 300000 450000 2000 12000 - comboLoPpm 200000 150000 8000 12000 := by
  decide

/-- Zero-axiom kernel certificate for supratherapeutic Sirolimus co-administration
    (`[S] = 40,000 ng/L`): `combo_hi = 428,572 ppm > 410,000 ppm` cap -> ALERT. -/
theorem tacrolimus_high_inhib_alert_verified :
    comboHiPpm 300000 450000 2000 40000 = 428572 ∧
    410000 < comboHiPpm 300000 450000 2000 40000 ∧
    300000 - 200000 ≤
      comboHiPpm 300000 450000 2000 40000 - comboLoPpm 200000 150000 8000 40000 := by
  decide

-- ============================================================================
-- PG(2,2) Fano-plane labelling discrepancy (Cayley-Dickson XOR vs FAERS CSV)
-- ============================================================================

/-- Sort a triple of naturals ascending. -/
def sortTriple (a b c : Nat) : Nat × Nat × Nat :=
  let (x, y) := if a ≤ b then (a, b) else (b, a)
  let (x, z) := if x ≤ c then (x, c) else (c, x)
  let (y, z) := if y ≤ z then (y, z) else (z, y)
  (x, y, z)

/-- The 7 Fano lines of the Cayley-Dickson XOR octonion basis (`i ^ j ^ k = 0`),
    matching `stdlib/algebra/octonion.sio` and `formal/FanoLabellingOrbits.lean`. -/
def cdXorFanoLines : List (Nat × Nat × Nat) :=
  [(1,2,3), (1,4,5), (1,6,7), (2,4,6), (2,5,7), (3,4,7), (3,5,6)]

/-- The 7 Fano lines marked `True` in `data/faers_*.csv` (cyclic `PG(2,2)` labelling). -/
def faersCyclicFanoLines : List (Nat × Nat × Nat) :=
  [(1,2,4), (1,3,7), (1,5,6), (2,3,5), (2,6,7), (3,4,6), (4,5,7)]

/-- Explicit `S_7` isomorphism mapping `cdXorFanoLines` onto `faersCyclicFanoLines`. -/
def cdToFaersPerm : List Nat := [1, 2, 4, 3, 7, 5, 6]

/-- Apply a 1-indexed length-7 permutation to a triple and return the sorted image. -/
def applyPermTriple (σ : List Nat) (line : Nat × Nat × Nat) : Nat × Nat × Nat :=
  let (a, b, c) := line
  sortTriple (σ.getD (a - 1) 0) (σ.getD (b - 1) 0) (σ.getD (c - 1) 0)

/-- All 21 unordered pairs `(u, v)` with `1 ≤ u < v ≤ 7`. -/
def all21Pairs7 : List (Nat × Nat) :=
  [1,2,3,4,5,6,7].flatMap (fun u =>
    [1,2,3,4,5,6,7].filterMap (fun v =>
      if u < v then some (u, v) else none))

/-- All 35 unordered triples `(a, b, c)` with `1 ≤ a < b < c ≤ 7`. -/
def all35Triples7 : List (Nat × Nat × Nat) :=
  [1,2,3,4,5,6,7].flatMap (fun a =>
    [1,2,3,4,5,6,7].flatMap (fun b =>
      [1,2,3,4,5,6,7].filterMap (fun c =>
        if a < b && b < c then some (a, b, c) else none)))

/-- Check whether `lines` forms a valid 7-line Steiner triple system `S(2,3,7)` (`PG(2,2)`). -/
def isSteinerPG22 (lines : List (Nat × Nat × Nat)) : Bool :=
  lines.length == 7 &&
  lines.all (fun (a, b, c) => 1 ≤ a && a < b && b < c && c ≤ 7) &&
  all21Pairs7.all (fun (u, v) =>
    (lines.filter (fun (a, b, c) =>
      (a == u || b == u || c == u) && (a == v || b == v || c == v))).length == 1)

/-- Zero-axiom kernel theorem explaining the Wave-2 FAERS `H1` discovery (`mismatch = 42`):
    both the Cayley-Dickson XOR labelling (`stdlib/algebra/octonion.sio`) and the
    cyclic labelling (`data/faers_*.csv`) are valid isomorphic `PG(2,2)` Fano planes
    (connected by `cdToFaersPerm = [1,2,4,3,7,5,6]`), yet they share **0** lines and
    differ on **14** of the 35 triples per table (`3 * 14 = 42` across 3 FAERS tables). -/
theorem faers_cyclic_vs_cd_fano_isomorphic_disjoint :
    isSteinerPG22 cdXorFanoLines = true ∧
    isSteinerPG22 faersCyclicFanoLines = true ∧
    (cdXorFanoLines.filter (fun l => faersCyclicFanoLines.contains l)).length = 0 ∧
    (all35Triples7.filter (fun t => cdXorFanoLines.contains t != faersCyclicFanoLines.contains t)).length = 14 ∧
    (cdXorFanoLines.all (fun l => faersCyclicFanoLines.contains (applyPermTriple cdToFaersPerm l))) = true := by
  decide

end Sounio.TacrolimusDDIExact
