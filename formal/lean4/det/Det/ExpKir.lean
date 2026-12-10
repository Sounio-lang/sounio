/-
  KIR S2 spelling of the exp sequence.  Each let is one SSA line in
  self-hosted/gpu/kir/exp.kir; the text-to-definition correspondence is a
  hand-audited link in this stage, not a formal parser theorem.
-/

import Det.Exp

namespace Det.Binary32.Exp

def expKirCore (x : UInt32) : UInt32 :=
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
  let k1s := expPrim2 .shl k1b 23
  let k2s := expPrim2 .shl k2b 23
  let s1 := expPrim1 .bitcastI32ToF32 k1s
  let s2 := expPrim1 .bitcastI32ToF32 k2s
  let scaled := expPrim2 .mul p s1
  expPrim2 .mul scaled s2

theorem expKirCore_eq_expCore (x : UInt32) : expKirCore x = expCore x := by
  rfl

def expKir (x : UInt32) : UInt32 :=
  let nan := expPrim2 .cmpUnordered x x
  let x0 := expPrim3 .select nan canonNaN x
  let lo := expPrim2 .cmpLe x0 loBits
  let hi := expPrim2 .cmpGe x0 hiBits
  let core := expKirCore x0
  let z := expPrim3 .select lo 0x00000000 core
  let zi := expPrim3 .select hi 0x7f800000 z
  expPrim3 .select nan canonNaN zi

theorem expKir_eq_expF32 : ∀ x, expKir x = expF32 x := by
  intro x
  by_cases hn : decode x = .nan
  · simp [expKir, expF32, expPrim1, expPrim2, expPrim3, refSemWith,
      f32Unordered, predBits, selectBits, hn, canonNaN]
  · have hnan : expPrim2 .cmpUnordered x x = 0 := by
      simp [expPrim2, refSemWith, f32Unordered, hn, predBits]
    by_cases hlo : leLo x
    · have hhi : ¬ geHi x := leLo_not_geHi hlo
      have hhiBool : f32Ge x hiBits = false := by
        cases hcmp : f32Ge x hiBits with
        | false => rfl
        | true => exact False.elim (hhi hcmp)
      have hlo' : expPrim2 .cmpLe x loBits = 1 := by
        simpa [expPrim2, refSemWith, leLo, predBits, f32Unordered, hn] using hlo
      simp [expKir, expF32, expPrim1, expPrim2, expPrim3, refSemWith,
        f32Unordered, leLo, geHi, predBits, selectBits, hn, hnan, hlo, hhi,
        hhiBool, hlo', expKirCore_eq_expCore]
    · by_cases hhi : geHi x
      · have hloBool : f32Le x loBits = false := by
          cases hcmp : f32Le x loBits with
          | false => rfl
          | true => exact False.elim (hlo hcmp)
        have hhi' : expPrim2 .cmpGe x hiBits = 1 := by
          simpa [expPrim2, refSemWith, geHi, predBits, f32Unordered, hn] using hhi
        simp [expKir, expF32, expPrim1, expPrim2, expPrim3, refSemWith,
          f32Unordered, leLo, geHi, predBits, selectBits, hn, hnan, hlo,
          hloBool, hhi, hhi', expKirCore_eq_expCore]
      · have hloBool : f32Le x loBits = false := by
          cases hcmp : f32Le x loBits with
          | false => rfl
          | true => exact False.elim (hlo hcmp)
        have hhiBool : f32Ge x hiBits = false := by
          cases hcmp : f32Ge x hiBits with
          | false => rfl
          | true => exact False.elim (hhi hcmp)
        simp [expKir, expF32, expPrim1, expPrim2, expPrim3, refSemWith,
          f32Unordered, leLo, geHi, predBits, selectBits, hn, hnan, hlo,
          hloBool, hhi, hhiBool, expKirCore_eq_expCore]

#print axioms expKirCore_eq_expCore
#print axioms expKir_eq_expF32
#print axioms expF32_nan
#print axioms expF32_le_lo
#print axioms expF32_ge_hi
#print axioms expCore_nan_output_is_canonical
#print axioms expF32_nan_output_is_canonical

end Det.Binary32.Exp
