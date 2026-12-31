/-
  formal/SCXorZeroEncounter.lean

  Pure-kernel Lean 4 formalization for Pillar VI:
    - `XorConvolution(bits, twist)` displacement reindexing and twist taxonomy
      (`docs/internal/garden/seeds/2026-08-27-xor-convolution-cocycle.md`)
    - `ZeroEncounter` 7-tag non-fungible zero provenance and explicit discharge
      (`docs/internal/garden/seeds/2026-07-11-the-zero-of-encounter.md`)

  Zero custom axioms, zero `sorry`, zero `native_decide`.
-/

namespace SCXorZeroEncounter

/-! ## 1. XOR displacement reindexing -/

theorem xor_partner_involutive (i d : Nat) : (i ^^^ d) ^^^ d = i := by
  rw [Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]

theorem xor_reindex_iff (i j d : Nat) : (i ^^^ j = d) ↔ (j = i ^^^ d) := by
  constructor
  · intro h
    rw [← h, ← Nat.xor_assoc, Nat.xor_self, Nat.zero_xor]
  · intro h
    rw [h, ← Nat.xor_assoc, Nat.xor_self, Nat.zero_xor]

/-! ## 2. Cayley-Dickson sign & twist vs group 2-cocycle separation -/

def cdSigma : Nat → Nat → Nat → Int
  | a, b, 0 => if a == 0 || b == 0 then 1 else -1
  | a, b, 1 => if a == 0 || b == 0 then 1 else -1
  | a, b, bits + 1 =>
    if a == 0 || b == 0 then 1
    else
      let half := 1 <<< bits
      let aHi := a >= half
      let bHi := b >= half
      let aLo := a &&& (half - 1)
      let bLo := b &&& (half - 1)
      if !aHi && !bHi then cdSigma aLo bLo bits
      else if !aHi && bHi then cdSigma bLo aLo bits
      else if aHi && !bHi then
        if bLo == 0 then cdSigma aLo 0 bits
        else -(cdSigma aLo bLo bits)
      else
        if bLo == 0 then -(cdSigma 0 aLo bits)
        else cdSigma bLo aLo bits

def leftSquareLaw (bits : Nat) : Bool :=
  let dim := 1 <<< bits
  (List.range dim).all fun i =>
    if i == 0 then true
    else (List.range dim).all fun j =>
      cdSigma i j bits * cdSigma i (i ^^^ j) bits == -1

def groupTwoCocycle (bits : Nat) : Bool :=
  let dim := 1 <<< bits
  (List.range dim).all fun i =>
    (List.range dim).all fun j =>
      (List.range dim).all fun k =>
        cdSigma i j bits * cdSigma (i ^^^ j) k bits ==
          cdSigma j k bits * cdSigma i (j ^^^ k) bits

theorem cdSigma_bits1_group_two_cocycle : groupTwoCocycle 1 = true := by
  decide +kernel

theorem cdSigma_bits2_group_two_cocycle : groupTwoCocycle 2 = true := by
  decide +kernel

theorem cdSigma_bits2_leftSquare : leftSquareLaw 2 = true := by
  decide +kernel

theorem cdSigma_bits3_leftSquare : leftSquareLaw 3 = true := by
  decide +kernel

theorem cdSigma_bits3_counterexample_1_2_4 :
    cdSigma 1 2 3 * cdSigma (1 ^^^ 2) 4 3 ≠
    cdSigma 2 4 3 * cdSigma 1 (2 ^^^ 4) 3 := by
  decide +kernel

theorem cdSigma_bits3_leftSquare_not_two_cocycle :
    leftSquareLaw 3 = true ∧ groupTwoCocycle 3 = false := by
  decide +kernel

theorem cdSigma_bits4_leftSquare_not_two_cocycle :
    leftSquareLaw 4 = true ∧ groupTwoCocycle 4 = false := by
  decide +kernel

/-! ## 3. Sedenion zero-divisor encounter via displacement reduction (`bits = 4`) -/

def zdZ (i : Nat) : Int :=
  if i == 3 then 1 else if i == 10 then 1 else 0

def zdW (j : Nat) : Int :=
  if j == 6 then 1 else if j == 15 then -1 else 0

def normSq16 (v : Nat → Int) : Int :=
  (List.range 16).foldl (fun acc i => acc + v i * v i) 0

def xorConvCoord (bits : Nat) (a b : Nat → Int) (d : Nat) : Int :=
  let dim := 1 <<< bits
  (List.range dim).foldl (fun acc i =>
    acc + cdSigma i (i ^^^ d) bits * a i * b (i ^^^ d)) 0

theorem cdSigma_bits4_sedenion_zd_encounter :
    normSq16 zdZ = 2 ∧
    normSq16 zdW = 2 ∧
    ∀ d : Fin 16, xorConvCoord 4 zdZ zdW d.val = 0 := by
  decide +kernel

/-! ## 4. Seven-tag `ZeroEncounter` non-fungibility and discharge discipline -/

inductive ZeroKind where
  | absent
  | cancelled
  | annihilated
  | belowResolution
  | rounded
  | gated
  | unknown
  deriving DecidableEq, Repr

def ZeroKind.flag : ZeroKind → Nat
  | .absent => 1
  | .cancelled => 2
  | .annihilated => 4
  | .belowResolution => 8
  | .rounded => 16
  | .gated => 32
  | .unknown => 64

theorem zeroKind_flag_injective :
    ∀ a b : ZeroKind, a.flag = b.flag → a = b := by
  intro a b h
  cases a <;> cases b <;> first | rfl | (simp [ZeroKind.flag] at h)

structure ZeroReceipt where
  kind : ZeroKind
  surfaceZero : Int
  witnessTag : Nat
  hSurface : surfaceZero = 0
  hTag : witnessTag ≠ 0

theorem same_surface_distinct_provenance (r1 r2 : ZeroReceipt)
    (hne : r1.kind ≠ r2.kind) :
    r1.surfaceZero = r2.surfaceZero ∧ r1.kind.flag ≠ r2.kind.flag := by
  refine ⟨by rw [r1.hSurface, r2.hSurface], ?_⟩
  intro hflag
  exact hne (zeroKind_flag_injective r1.kind r2.kind hflag)

structure ErasedZero where
  surfaceZero : Int
  sourceFlag : Nat
  reasonTag : Nat
  hReason : reasonTag ≠ 0

def dischargeZero (r : ZeroReceipt) (reasonTag : Nat) : Option ErasedZero :=
  if h : reasonTag = 0 then none
  else some { surfaceZero := r.surfaceZero
              sourceFlag := r.kind.flag
              reasonTag := reasonTag
              hReason := h }

theorem dischargeZero_refuses_zero_reason (r : ZeroReceipt) :
    dischargeZero r 0 = none := by
  simp [dischargeZero]

theorem dischargeZero_preserves_flag (r : ZeroReceipt) {reason : Nat}
    (h : reason ≠ 0) :
    ∃ e, dischargeZero r reason = some e ∧
         e.sourceFlag = r.kind.flag ∧
         e.reasonTag = reason ∧
         e.surfaceZero = 0 := by
  refine ⟨{ surfaceZero := r.surfaceZero
            sourceFlag := r.kind.flag
            reasonTag := reason
            hReason := h }, ?_, rfl, rfl, r.hSurface⟩
  simp [dischargeZero, h]

end SCXorZeroEncounter
