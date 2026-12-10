/-
  formal/lean4/det/Det/Exp.lean

  Bit-level reference semantics (oracle) for the S1 exp function.  `expF32` is
  a derived function, not a KIR primitive: a later KIR exp is written from the
  trusted `Det.Binary32` contract primitives.  The arithmetic is deliberately
  the source sequence, expressed only through those primitives and explicit
  integer steps.

  This file makes no accuracy claim about the approximation to exp.
-/

import Det.Binary32Thresholds

namespace Det.Binary32.Exp

def tininess : Tininess := .afterRounding

def loBits : UInt32 := 0xc2aeac50
def hiBits : UInt32 := 0x42b17218

def isNaN (x : UInt32) : Prop := decode x = .nan

instance (x : UInt32) : Decidable (isNaN x) := by
  unfold isNaN
  infer_instance

/- The source comparisons are against a negative and a positive normal value.
   For non-NaN binary32 patterns their unsigned bit-pattern tests are the
   corresponding numeric comparisons; the sign tests keep the two branches
   disjoint. -/
def leLo (x : UInt32) : Prop := (unpack x).s = 1 ∧ loBits.toNat ≤ x.toNat
def geHi (x : UInt32) : Prop := (unpack x).s = 0 ∧ hiBits.toNat ≤ x.toNat

instance (x : UInt32) : Decidable (leLo x) := by
  unfold leLo
  infer_instance

instance (x : UInt32) : Decidable (geHi x) := by
  unfold geHi
  infer_instance

def arithShiftRight1 (k : Int) : Int := Int.shiftRight k 1

/- The MSL expression `(uint)((k + 127) << 23)`, with the integer step made
   explicit.  The arithmetic branch only reaches the normal exponent range. -/
def scaleBits (k : Int) : UInt32 := UInt32.ofNat ((k + 127) * 8388608).toNat

def expCore (x : UInt32) : UInt32 :=
  let t := fma tininess x 0x3fb8aa3b 0x4b400000
  let k : Int := (Int.ofNat t.toNat) - 0x4b400000
  let kf := sub tininess t 0x4b400000
  let r0 := fma tininess kf 0xbf317200 x
  let r := fma tininess kf 0xb5bfbe8e r0
  let p0 := fma tininess 0x3ab6da02 r 0x3c091d98
  let p1 := fma tininess p0 r 0x3d2aaa2f
  let p2 := fma tininess p1 r 0x3e2aaa48
  let p3 := fma tininess p2 r 0x3f000000
  let p := fma tininess p3 r 0x3f800000
  let k1 := arithShiftRight1 k
  let k2 := k - k1
  let s1 := scaleBits k1
  let s2 := scaleBits k2
  mul tininess (mul tininess p s1) s2

def expF32 (x : UInt32) : UInt32 :=
  if decode x = .nan then 0x7fc00000
  else if leLo x then 0x00000000
  else if geHi x then 0x7f800000
  else expCore x

theorem expF32_nan (x : UInt32) (h : isNaN x) :
    expF32 x = canonNaN := by
  have h' : decode x = .nan := h
  simp [expF32, h', canonNaN]

theorem expF32_le_lo (x : UInt32) (hNaN : ¬ isNaN x) (hLo : leLo x) :
    expF32 x = 0x00000000 := by
  have hNaN' : ¬ decode x = .nan := hNaN
  simp [expF32, hNaN', hLo]

theorem expF32_ge_hi (x : UInt32) (hNaN : ¬ isNaN x) (hHi : geHi x) :
    expF32 x = 0x7f800000 := by
  have hnotLo : ¬ leLo x := by
    intro hLo
    rcases hLo with ⟨hLoSign, hLoBits⟩
    rcases hHi with ⟨hHiSign, hHiBits⟩
    omega
  have hNaN' : ¬ decode x = .nan := hNaN
  simp [expF32, hNaN', hnotLo, hHi]

/-! Concrete edge witnesses.  These are finite statements about the executable
    model; the exhaustive class counts belong to the C++ twin receipt. -/

theorem expF32_pos_zero : expF32 0x00000000 = 0x3f800000 := by decide

theorem expF32_neg_zero : expF32 0x80000000 = 0x3f800000 := by decide

theorem expF32_pos_subnormal_edge : expF32 0x00000001 = 0x3f800000 := by decide

theorem expF32_neg_subnormal_edge : expF32 0x80000001 = 0x3f800000 := by decide

theorem expF32_pos_inf : expF32 0x7f800000 = 0x7f800000 := by decide

theorem expF32_neg_inf : expF32 0xff800000 = 0x00000000 := by decide

theorem expF32_low_threshold : expF32 0xc2aeac50 = 0x00000000 := by decide

theorem expF32_low_neighbor : expF32 0xc2aeac4f = 0x00800013 := by
  set_option maxRecDepth 100000 in decide

theorem expF32_high_threshold : expF32 0x42b17218 = 0x7f800000 := by decide

theorem expF32_high_neighbor : expF32 0x42b17217 = 0x7f7fffc2 := by
  set_option maxRecDepth 100000 in decide

theorem expF32_pos_subnormal_max : expF32 0x007fffff = 0x3f800000 := by decide

theorem expF32_neg_subnormal_max : expF32 0x807fffff = 0x3f800000 := by decide

theorem decode_roundFin_not_nan (t : Tininess) (p : Bool) (m : Nat) (e : Int)
    (hm : m ≠ 0) : decode (roundFin t p m e) ≠ .nan := by
  rw [roundFin_eq]
  obtain ⟨hq1, hq2⟩ := rsig_bounds m (Nat.pos_of_ne_zero hm)
  by_cases hf : flushOf t m e = true
  · rw [hf]
    change decode (mkZero p) ≠ .nan
    cases p <;> decide
  · have hf' : flushOf t m e = false := by
      cases h : flushOf t m e <;> simp_all
    rw [hf']
    by_cases ho : rexp m e + 150 ≥ 255
    · have hi : finish p false (rsig m) (rexp m e) = mkInf p := by
        simp [finish, ho]
      rw [hi]
      cases p <;> decide
    · by_cases hu : rexp m e + 150 ≤ 0
      · have hz : finish p false (rsig m) (rexp m e) = mkZero p := by
          simp [finish, ho, hu]
        rw [hz]
        cases p <;> decide
      · have hn := finish_normal p (rsig m) (rexp m e) hq1 hq2 (by omega) (by omega)
        rw [hn]
        simp

theorem roundV_nan_output_is_canonical (t : Tininess) (v : V)
    (h : decode (roundV t v) = .nan) : roundV t v = canonNaN := by
  cases v with
  | nan => rfl
  | inf p =>
      exfalso
      change decode (mkInf p) = .nan at h
      exact (by cases p <;> decide : decode (mkInf p) ≠ .nan) h
  | zero p =>
      exfalso
      change decode (mkZero p) = .nan at h
      exact (by cases p <;> decide : decode (mkZero p) ≠ .nan) h
  | fin p m e =>
      by_cases hm : m = 0
      · exfalso
        have hz : roundV t (.fin p m e) = mkZero p := by simp [roundV, hm]
        rw [hz] at h
        exact (by cases p <;> decide : decode (mkZero p) ≠ .nan) h
      · rw [roundV_fin t p m e hm] at h
        exact False.elim (decode_roundFin_not_nan t p m e hm h)

theorem mul_nan_output_is_canonical (t : Tininess) (a b : UInt32)
    (h : decode (mul t a b) = .nan) : mul t a b = canonNaN := by
  exact roundV_nan_output_is_canonical t _ h

theorem expCore_nan_output_is_canonical (x : UInt32)
    (h : decode (expCore x) = .nan) : expCore x = canonNaN := by
  unfold expCore at h ⊢
  exact mul_nan_output_is_canonical _ _ _ h

theorem expF32_nan_output_is_canonical (x : UInt32)
    (h : isNaN (expF32 x)) : expF32 x = canonNaN := by
  by_cases hn : isNaN x
  · exact expF32_nan x hn
  · by_cases hlo : leLo x
    · have hn' : ¬ decode x = .nan := hn
      have hz : expF32 x = 0x00000000 := by simp [expF32, hn', hlo]
      rw [hz] at h
      exact False.elim ((by decide : decode (0x00000000 : UInt32) ≠ .nan) h)
    · by_cases hhi : geHi x
      · have hn' : ¬ decode x = .nan := hn
        have hi : expF32 x = 0x7f800000 := by simp [expF32, hn', hlo, hhi]
        rw [hi] at h
        exact False.elim ((by decide : decode (0x7f800000 : UInt32) ≠ .nan) h)
      · have hn' : ¬ decode x = .nan := hn
        have hc := expCore_nan_output_is_canonical x
          (by simpa [isNaN, expF32, hn', hlo, hhi] using h)
        simpa [expF32, hn', hlo, hhi] using hc

end Det.Binary32.Exp
