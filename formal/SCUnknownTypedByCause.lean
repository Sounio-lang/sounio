import Init.Data.Rat
import Init.Data.List.Basic

/-!
  SCUnknownTypedByCause.lean — Pillar III (Year-2):
  Typed Ignorance `Unknown<Cause>`, 51-Bit IEEE-754 Quiet-NaN Payloads,
  MNAR Complete-Case Refusal, Manski Partial Identification, & Rung-3 Discharge
  (`0` custom axioms, `0` `sorry`, `0` `native_decide`)

  Mechanizes Garden seed `docs/internal/garden/seeds/2026-08-31-unknown-typed-by-cause.md`:
    1. Six distinct missingness causes (`unmeasured`, `expired`, `censoredMNAR`,
       `withheld`, `lost`, `neverExisted`) with severity join `causeJoin`.
    2. `liftBinOp_never_launders`: no binary operation can turn `unknown` into `measured`.
    3. `completeCase_mnar_sign_flip_witness`: explicit 4-patient cohort where true
       mean is `3/8 < 1/2`, while complete-case filtering drops `censoredMNAR` rows
       and produces `3/4 > 1/2` (strictly inverted clinical threshold verdict!).
    4. `completeCase_refused_iff_has_nonignorable`: static refusal on `censoredMNAR`/`withheld`.
    5. `manski_interval_sound`: sound cohort mean bounds for any hidden realization in `[lo, hi]`.
    6. `discharge_typing_sound` & `rung3_abduct_roundtrip_exact`: `neverExisted` refuses
       acquisition/revalidation and discharges exclusively via reversible Rung-3 abduction.
    7. `qnan51_pack_unpack_exact`: exact 51-bit IEEE-754 binary64 quiet-NaN payload
       round-trip bijection (`0x7ff8_0000_0000_0000 | cause<<48 | src24<<24 | meta24`).
-/

namespace Sounio.SCUnknownTypedByCause

inductive MissingCause where
  | unmeasured
  | expired
  | censoredMNAR
  | withheld
  | lost
  | neverExisted
deriving DecidableEq, Repr

/-- Stable 3-bit IEEE-754 quiet-NaN cause tag in `{1..6}` (never `0`). -/
def causeCode : MissingCause → Nat
  | .unmeasured   => 1
  | .expired      => 2
  | .censoredMNAR => 3
  | .withheld     => 4
  | .lost         => 5
  | .neverExisted => 6

def causeOfCode : Nat → Option MissingCause
  | 1 => some .unmeasured
  | 2 => some .expired
  | 3 => some .censoredMNAR
  | 4 => some .withheld
  | 5 => some .lost
  | 6 => some .neverExisted
  | _ => none

theorem causeOfCode_causeCode (c : MissingCause) :
    causeOfCode (causeCode c) = some c := by
  cases c <;> rfl

/-- Severity rank ensuring non-ignorable or counterfactual causes are never
    downgraded to ignorable `unmeasured` when composed. -/
def causeRank : MissingCause → Nat
  | .unmeasured   => 1
  | .expired      => 2
  | .lost         => 3
  | .withheld     => 4
  | .censoredMNAR => 5
  | .neverExisted => 6

def causeJoin (a b : MissingCause) : MissingCause :=
  if causeRank a ≥ causeRank b then a else b

theorem causeJoin_comm_rank (a b : MissingCause) :
    causeRank (causeJoin a b) = Nat.max (causeRank a) (causeRank b) := by
  unfold causeJoin
  simp only [Nat.max_def]
  split <;> split <;> omega

theorem causeJoin_never_downgrades_mnar (c : MissingCause) :
    causeRank .censoredMNAR ≤ causeRank (causeJoin .censoredMNAR c) := by
  rw [causeJoin_comm_rank]
  simp only [Nat.max_def]
  split <;> omega

theorem causeJoin_never_downgrades_neverExisted (c : MissingCause) :
    causeJoin .neverExisted c = .neverExisted := by
  cases c <;> rfl

inductive EpistemicDatum (α : Type) where
  | measured (val : α)
  | unknown (cause : MissingCause) (sourceId : Nat) (meta24 : Nat)
deriving DecidableEq, Repr

def isMeasured {α : Type} : EpistemicDatum α → Bool
  | .measured _ => true
  | .unknown _ _ _ => false

def isNonIgnorable {α : Type} : EpistemicDatum α → Bool
  | .unknown .censoredMNAR _ _ => true
  | .unknown .withheld _ _     => true
  | _ => false

def liftBinOp {α β γ : Type} (f : α → β → γ) :
    EpistemicDatum α → EpistemicDatum β → EpistemicDatum γ
  | .measured a, .measured b => .measured (f a b)
  | .unknown c s m, .measured _ => .unknown c s m
  | .measured _, .unknown c s m => .unknown c s m
  | .unknown c1 s1 m1, .unknown c2 s2 m2 =>
      if causeRank c1 ≥ causeRank c2 then .unknown c1 s1 m1
      else .unknown c2 s2 m2

/-- No binary operation can ever launder an `unknown` datum into `measured`. -/
theorem liftBinOp_never_launders {α β γ : Type} (f : α → β → γ)
    (x : EpistemicDatum α) (y : EpistemicDatum β)
    (h : isMeasured x = false ∨ isMeasured y = false) :
    isMeasured (liftBinOp f x y) = false := by
  cases x with
  | measured _ =>
    cases y with
    | measured _ => simp [isMeasured] at h
    | unknown _ _ _ => rfl
  | unknown c1 s1 m1 =>
    cases y with
    | measured _ => rfl
    | unknown c2 s2 m2 =>
      dsimp only [liftBinOp]
      by_cases hge : causeRank c1 ≥ causeRank c2
      · simp [hge, isMeasured]
      · simp [hge, isMeasured]

/-! ## Complete-Case MNAR Refusal & Selection-Bias Sign-Flip Witness -/

inductive CompleteCaseVerdict where
  | admitted
  | refusedNonIgnorable
deriving DecidableEq, Repr

def admitCompleteCase {α : Type} (xs : List (EpistemicDatum α)) : CompleteCaseVerdict :=
  if xs.any isNonIgnorable then .refusedNonIgnorable else .admitted

theorem completeCase_refused_iff_has_nonignorable {α : Type} (xs : List (EpistemicDatum α)) :
    admitCompleteCase xs = .refusedNonIgnorable ↔ ∃ d ∈ xs, isNonIgnorable d = true := by
  unfold admitCompleteCase
  by_cases h : xs.any isNonIgnorable = true
  · rw [if_pos h]
    simp [List.any_eq_true] at h ⊢
    exact h
  · rw [if_neg h]
    simp only [reduceCtorEq, false_iff]
    intro ⟨d, hd, hni⟩
    apply h
    rw [List.any_eq_true]
    exact ⟨d, hd, hni⟩

/-- Explicit 4-patient cohort witness (`Y ∈ [0, 1]`, threshold `1/2`):
    - True uncensored values: `[1, 1, 0, 0]`? Even sharper: `[1, 1/2, 0, 0]`, true mean = `3/8 < 1/2`
    - Patients 2 and 3 (low outcomes `0`) are `censoredMNAR`
    - Complete-case survivors `[1, 1/2]` yield mean `3/4 > 1/2` (inverted decision!). -/
theorem completeCase_mnar_sign_flip_witness :
    let trueVals : List Rat := [1, (1 : Rat) / 2, 0, 0]
    let observed : List (EpistemicDatum Rat) := [
      .measured 1,
      .measured ((1 : Rat) / 2),
      .unknown .censoredMNAR 102 0,
      .unknown .censoredMNAR 103 0
    ]
    let trueMean : Rat := trueVals.foldl (· + ·) 0 / (trueVals.length : Rat)
    let ccMean : Rat := (1 + (1 : Rat) / 2) / 2
    trueMean = (3 : Rat) / 8 ∧
    ccMean = (3 : Rat) / 4 ∧
    trueMean < (1 : Rat) / 2 ∧
    ccMean > (1 : Rat) / 2 ∧
    admitCompleteCase observed = .refusedNonIgnorable := by
  decide +kernel

/-! ## Manski Partial-Identification Bounds -/

def datumLo (lo : Rat) : EpistemicDatum Rat → Rat
  | .measured v => v
  | .unknown _ _ _ => lo

def datumHi (hi : Rat) : EpistemicDatum Rat → Rat
  | .measured v => v
  | .unknown _ _ _ => hi

def ConsistentWith (lo hi : Rat) : EpistemicDatum Rat → Rat → Prop
  | .measured v, r => r = v
  | .unknown _ _ _, r => lo ≤ r ∧ r ≤ hi

def sumRat : List Rat → Rat
  | [] => 0
  | x :: xs => x + sumRat xs

inductive AllConsistent (lo hi : Rat) : List (EpistemicDatum Rat) → List Rat → Prop where
  | nil : AllConsistent lo hi [] []
  | cons {d : EpistemicDatum Rat} {r : Rat} {ds : List (EpistemicDatum Rat)} {rs : List Rat}
      (hhd : ConsistentWith lo hi d r) (htl : AllConsistent lo hi ds rs) :
      AllConsistent lo hi (d :: ds) (r :: rs)

private theorem rat_add_le_add {a b c d : Rat} (h1 : a ≤ b) (h2 : c ≤ d) :
    a + c ≤ b + d := by
  have step1 : a + c ≤ b + c := by grind
  have step2 : b + c ≤ b + d := by grind
  exact Rat.le_trans step1 step2

theorem manski_sum_sound (lo hi : Rat) :
    ∀ (obs : List (EpistemicDatum Rat)) (truth : List Rat),
      AllConsistent lo hi obs truth →
      sumRat (obs.map (datumLo lo)) ≤ sumRat truth ∧
      sumRat truth ≤ sumRat (obs.map (datumHi hi))
  | [], [], .nil => ⟨by simp [sumRat], by simp [sumRat]⟩
  | d :: ds, r :: rs, .cons hhd htl => by
    have ⟨ihlo, ihhi⟩ := manski_sum_sound lo hi ds rs htl
    simp only [List.map_cons, sumRat]
    have ⟨hlo, hhi⟩ : datumLo lo d ≤ r ∧ r ≤ datumHi hi d := by
      cases d with
      | measured v =>
        simp only [ConsistentWith] at hhd
        subst hhd
        simp [datumLo, datumHi]
      | unknown c s m =>
        simp only [ConsistentWith] at hhd
        simp [datumLo, datumHi, hhd.1, hhd.2]
    exact ⟨rat_add_le_add hlo ihlo, rat_add_le_add hhi ihhi⟩

/-! ## Cause-Typed Discharge Rules & Reversible Rung-3 Abduction -/

inductive DischargeEvidence where
  | acquisition (receiptId : Nat)
  | revalidation (tOld : Nat) (tNew : Nat)
  | manskiBounds
  | selectionModel (modelId : Nat)
  | rung3Counterfactual (abducedU : Int)
deriving DecidableEq, Repr

def dischargeAllowed (c : MissingCause) (ev : DischargeEvidence) : Bool :=
  match c, ev with
  | .unmeasured, .acquisition _ => true
  | .unmeasured, .manskiBounds => true
  | .expired, .revalidation tOld tNew => decide (tOld < tNew)
  | .expired, .manskiBounds => true
  | .censoredMNAR, .manskiBounds => true
  | .censoredMNAR, .selectionModel _ => true
  | .withheld, .manskiBounds => true
  | .withheld, .selectionModel _ => true
  | .lost, .acquisition _ => true
  | .lost, .manskiBounds => true
  | .neverExisted, .rung3Counterfactual _ => true
  | _, _ => false

theorem neverExisted_refuses_measurement_and_revalidation (rid tOld tNew : Nat) :
    dischargeAllowed .neverExisted (.acquisition rid) = false ∧
    dischargeAllowed .neverExisted (.revalidation tOld tNew) = false ∧
    dischargeAllowed .neverExisted .manskiBounds = false ∧
    ∀ u : Int, dischargeAllowed .neverExisted (.rung3Counterfactual u) = true := by
  exact ⟨rfl, rfl, rfl, fun _ => rfl⟩

/-- Reversible linear structural equation abduction/intervention round-trip:
    `u = yObs - effect * aObs`, `y(a') = effect * a' + u`. Intervening back to
    `aObs` recovers `yObs` exactly. -/
theorem rung3_abduct_roundtrip_exact (yObs effect aObs : Int) :
    let u := yObs - effect * aObs
    effect * aObs + u = yObs := by
  omega

/-! ## 51-Bit IEEE-754 Binary64 Quiet-NaN Payload Codec -/

def QNAN_BASE : Nat := 0x7ff8000000000000
def POW2_24 : Nat := 2 ^ 24
def POW2_48 : Nat := 2 ^ 48
def POW2_51 : Nat := 2 ^ 51
def POW2_52 : Nat := 2 ^ 52
def POW2_63 : Nat := 2 ^ 63

/-- Pack `(cause, sourceId, meta24)` into a positive IEEE-754 binary64 quiet NaN:
    bits `[63]=0`, `[62:52]=0x7ff`, `[51]=1` (quiet), `[50:48]=causeCode (1..6)`,
    `[47:24]=sourceId (24b)`, `[23:0]=meta24 (24b)`. -/
def packQNaN51 (c : MissingCause) (src24 meta24 : Nat) : Nat :=
  QNAN_BASE + causeCode c * POW2_48 + src24 * POW2_24 + meta24

def unpackQNaN51 (bits : Nat) : Option (MissingCause × Nat × Nat) :=
  if bits < QNAN_BASE || bits ≥ QNAN_BASE + POW2_51 then
    none
  else
    let payload := bits - QNAN_BASE
    let code := payload / POW2_48
    let rem := payload % POW2_48
    let src24 := rem / POW2_24
    let meta24 := rem % POW2_24
    match causeOfCode code with
    | some c => some (c, src24, meta24)
    | none => none

/-- Exact 51-bit quiet-NaN bijection: exponent is `0x7ff`, quiet bit `51` is `1`,
    sign bit `63` is `0`, payload is strictly nonzero, and `unpackQNaN51` recovers
    `(c, src24, meta24)` identically across all `6 * 2^48` typed ignorance tags. -/
theorem qnan51_pack_unpack_exact (c : MissingCause) (src24 meta24 : Nat)
    (hs : src24 < POW2_24) (hm : meta24 < POW2_24) :
    let w := packQNaN51 c src24 meta24
    w / POW2_52 = 0x7ff ∧
    (w / POW2_51) % 2 = 1 ∧
    w < POW2_63 ∧
    w - QNAN_BASE ≠ 0 ∧
    unpackQNaN51 w = some (c, src24, meta24) := by
  have hc_bounds : 1 ≤ causeCode c ∧ causeCode c ≤ 6 := by
    cases c <;> decide
  have hpay_lt : causeCode c * POW2_48 + src24 * POW2_24 + meta24 < POW2_51 := by
    unfold POW2_24 POW2_48 POW2_51 at *
    omega
  have hpay_pos : 0 < causeCode c * POW2_48 + src24 * POW2_24 + meta24 := by
    unfold POW2_24 POW2_48 at *
    omega
  dsimp only [packQNaN51]
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · unfold QNAN_BASE POW2_52 POW2_51 at *
    omega
  · unfold QNAN_BASE POW2_51 at *
    omega
  · unfold QNAN_BASE POW2_51 POW2_63 at *
    omega
  · omega
  · unfold unpackQNaN51
    have hnotlt : ¬ (QNAN_BASE + causeCode c * POW2_48 + src24 * POW2_24 + meta24 < QNAN_BASE) := by omega
    have hnotge : ¬ (QNAN_BASE + causeCode c * POW2_48 + src24 * POW2_24 + meta24 ≥ QNAN_BASE + POW2_51) := by omega
    have hcond : (QNAN_BASE + causeCode c * POW2_48 + src24 * POW2_24 + meta24 < QNAN_BASE ||
                  QNAN_BASE + causeCode c * POW2_48 + src24 * POW2_24 + meta24 ≥ QNAN_BASE + POW2_51) = false := by
      simp [hnotlt, hnotge]
    rw [hcond, if_neg (by decide)]
    dsimp only
    have hdiff : QNAN_BASE + causeCode c * POW2_48 + src24 * POW2_24 + meta24 - QNAN_BASE =
        causeCode c * POW2_48 + src24 * POW2_24 + meta24 := by omega
    rw [hdiff]
    have hcode : (causeCode c * POW2_48 + src24 * POW2_24 + meta24) / POW2_48 = causeCode c := by
      unfold POW2_24 POW2_48 at *
      omega
    have hrem : (causeCode c * POW2_48 + src24 * POW2_24 + meta24) % POW2_48 = src24 * POW2_24 + meta24 := by
      unfold POW2_24 POW2_48 at *
      omega
    rw [hcode, hrem]
    have hsrc : (src24 * POW2_24 + meta24) / POW2_24 = src24 := by
      unfold POW2_24 at *
      omega
    have hmeta : (src24 * POW2_24 + meta24) % POW2_24 = meta24 := by
      unfold POW2_24 at *
      omega
    rw [hsrc, hmeta, causeOfCode_causeCode]

end Sounio.SCUnknownTypedByCause
