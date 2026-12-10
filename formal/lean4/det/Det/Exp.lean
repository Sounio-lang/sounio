/-
  formal/lean4/det/Det/Exp.lean

  Bit-level reference semantics for the S1 exp sequence.  `exp` is derived,
  not a contract primitive: the arithmetic is deliberately the source
  sequence, expressed only through `Det.Binary32` contract operations.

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

/- The source comparisons are represented by the contract comparison primitives.
   DAZ and unordered handling therefore stay in one definition. -/
def leLo (x : UInt32) : Prop := f32Le x loBits = true
def geHi (x : UInt32) : Prop := f32Ge x hiBits = true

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

def expRest : RefSem := fun _ _ => 0

def expPrim1 (p : Prim) (a : UInt32) : UInt32 := refSemWith tininess expRest p [a]
def expPrim2 (p : Prim) (a b : UInt32) : UInt32 := refSemWith tininess expRest p [a, b]
def expPrim3 (p : Prim) (a b c : UInt32) : UInt32 := refSemWith tininess expRest p [a, b, c]

theorem leLo_not_geHi {x : UInt32} : leLo x → ¬ geHi x := by
  intro hlo hhi
  unfold leLo f32Le at hlo
  unfold geHi f32Ge at hhi
  split at hlo <;> simp_all
  rcases hhi with ⟨_, hhi⟩
  have hkeys : orderedKey loBits < orderedKey hiBits := by decide
  omega

def expCore (x : UInt32) : UInt32 :=
  let t := expPrim3 .fma x 0x3fb8aa3b 0x4b400000
  let tu := expPrim1 .bitcastF32ToI32 t
  let k := expPrim2 .isub tu 0x4b400000
  let kf := expPrim2 .sub t 0x4b400000
  let r0 := expPrim3 .fma kf 0xbf317200 x
  let r := expPrim3 .fma kf 0xb5bfbe8e r0
  let p0 := expPrim3 .fma 0x3ab6da02 r 0x3c091d98
  let p1 := expPrim3 .fma p0 r 0x3d2aaa2f
  let p2 := expPrim3 .fma p1 r 0x3e2aaa48
  let p3 := expPrim3 .fma p2 r 0x3f000000
  let p4 := expPrim3 .fma p3 r 0x3f800000
  let p := expPrim3 .fma p4 r 0x3f800000
  let k1 := expPrim2 .ashr k 1
  let k2 := expPrim2 .isub k k1
  let k1b := expPrim2 .iadd k1 0x0000007f
  let k2b := expPrim2 .iadd k2 0x0000007f
  let s1 := expPrim1 .bitcastI32ToF32 (expPrim2 .shl k1b 23)
  let s2 := expPrim1 .bitcastI32ToF32 (expPrim2 .shl k2b 23)
  expPrim2 .mul (expPrim2 .mul p s1) s2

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
    exact leLo_not_geHi hLo hHi
  have hNaN' : ¬ decode x = .nan := hNaN
  simp [expF32, hNaN', hnotLo, hHi]

/-! Concrete edge witnesses.  These are finite statements about the executable
    model; the exhaustive class counts belong to the C++ twin receipt. -/

theorem expF32_pos_zero : expF32 0x00000000 = 0x3f800000 := by
  set_option maxRecDepth 100000 in decide

theorem expF32_neg_zero : expF32 0x80000000 = 0x3f800000 := by
  set_option maxRecDepth 100000 in decide

theorem expF32_pos_subnormal_edge : expF32 0x00000001 = 0x3f800000 := by
  set_option maxRecDepth 100000 in decide

theorem expF32_neg_subnormal_edge : expF32 0x80000001 = 0x3f800000 := by
  set_option maxRecDepth 100000 in decide

theorem expF32_pos_inf : expF32 0x7f800000 = 0x7f800000 := by
  set_option maxRecDepth 100000 in decide

theorem expF32_neg_inf : expF32 0xff800000 = 0x00000000 := by
  set_option maxRecDepth 100000 in decide

theorem expF32_low_threshold : expF32 0xc2aeac50 = 0x00000000 := by
  set_option maxRecDepth 100000 in decide

theorem expF32_low_neighbor : expF32 0xc2aeac4f = 0x00800026 := by
  set_option maxRecDepth 100000 in decide

theorem expF32_high_threshold : expF32 0x42b17218 = 0x7f800000 := by
  set_option maxRecDepth 100000 in decide

theorem expF32_high_neighbor : expF32 0x42b17217 = 0x7f7fff84 := by
  set_option maxRecDepth 100000 in decide

theorem expF32_pos_subnormal_max : expF32 0x007fffff = 0x3f800000 := by
  set_option maxRecDepth 100000 in decide

theorem expF32_neg_subnormal_max : expF32 0x807fffff = 0x3f800000 := by
  set_option maxRecDepth 100000 in decide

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
