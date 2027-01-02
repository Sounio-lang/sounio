/-
  formal/SCTriRootCrossISATrust.lean

  Pure-kernel Lean 4 formalization for Pillar IX:
  Tri-Root Cross-ISA Thompson Triangle
  (`Root-A x86-64 hex  ⇄  Root-B x86-64 oct  ⇄  Root-C Linux AArch64 bin`).

  Zero custom axioms, zero `sorry`, zero `native_decide`.
-/

namespace SCTriRootCrossISATrust

/-! ## 1. Three roots spanning two distinct ISAs and three distinct listing formats -/

inductive ISA where
  | x86_64
  | aarch64
  deriving DecidableEq, Repr

inductive ListingFmt where
  | hexA
  | octB
  | binC
  deriving DecidableEq, Repr

inductive RootId where
  | rootA
  | rootB
  | rootC
  deriving DecidableEq, Repr

def rootISA : RootId → ISA
  | .rootA => .x86_64
  | .rootB => .x86_64
  | .rootC => .aarch64

def rootFmt : RootId → ListingFmt
  | .rootA => .hexA
  | .rootB => .octB
  | .rootC => .binC

def rootMask : RootId → Nat
  | .rootA => 1
  | .rootB => 2
  | .rootC => 4

theorem tri_root_spans_two_isas :
    rootISA .rootA ≠ rootISA .rootC ∧
    rootISA .rootB ≠ rootISA .rootC ∧
    rootFmt .rootA ≠ rootFmt .rootB ∧
    rootFmt .rootB ≠ rootFmt .rootC ∧
    rootFmt .rootA ≠ rootFmt .rootC := by
  decide

/-! ## 2. Cross-assembly 3x3 commutativity, single-root masking & dual-x86 refusal -/

def TriangleCommutes (asm : RootId → RootId → Nat) (canon : RootId → Nat) : Prop :=
  ∀ r t : RootId, asm r t = canon t

theorem triangle_nine_edges_commute {asm : RootId → RootId → Nat} {canon : RootId → Nat}
    (h : TriangleCommutes asm canon) (r1 r2 t : RootId) :
    asm r1 t = asm r2 t := by
  rw [h r1 t, h r2 t]

theorem one_byte_sabotage_refutes_triangle {asm : RootId → RootId → Nat} {canon : RootId → Nat}
    {r0 t0 : RootId} (hne : asm r0 t0 ≠ canon t0) :
    ¬ TriangleCommutes asm canon := by
  intro hc
  exact hne (hc r0 t0)

def vote2of3 (a b c : Nat) : Option (Nat × Nat) :=
  if a = b && b = c then some (a, 0)
  else if b = c then some (b, 1)
  else if a = c then some (a, 2)
  else if a = b then some (a, 4)
  else none

def unanimous3 (a b c : Nat) : Option Nat :=
  if a = b && b = c then some a else none

theorem single_root_trojan_masked_and_attributed
    (asm : RootId → RootId → Nat) (canon : RootId → Nat)
    (bad t : RootId) (poison : Nat)
    (hPoison : poison ≠ canon t)
    (hBad : asm bad t = poison)
    (hOthers : ∀ r : RootId, r ≠ bad → asm r t = canon t) :
    vote2of3 (asm .rootA t) (asm .rootB t) (asm .rootC t) =
      some (canon t, rootMask bad) := by
  cases bad with
  | rootA =>
    have hb : asm .rootB t = canon t := hOthers .rootB (by decide)
    have hc : asm .rootC t = canon t := hOthers .rootC (by decide)
    simp [vote2of3, hBad, hb, hc, hPoison, rootMask]
  | rootB =>
    have ha : asm .rootA t = canon t := hOthers .rootA (by decide)
    have hc : asm .rootC t = canon t := hOthers .rootC (by decide)
    simp [vote2of3, ha, hBad, hc, hPoison, Ne.symm hPoison, rootMask]
  | rootC =>
    have ha : asm .rootA t = canon t := hOthers .rootA (by decide)
    have hb : asm .rootB t = canon t := hOthers .rootB (by decide)
    simp [vote2of3, ha, hb, hBad, Ne.symm hPoison, rootMask]

theorem dual_x86_collusion_refused_by_arm64_unanimity
    (asm : RootId → RootId → Nat) (canon : RootId → Nat)
    (t : RootId) (poison : Nat)
    (hPoison : poison ≠ canon t)
    (hA : asm .rootA t = poison)
    (hB : asm .rootB t = poison)
    (hC : asm .rootC t = canon t) :
    unanimous3 (asm .rootA t) (asm .rootB t) (asm .rootC t) = none := by
  simp [unanimous3, hA, hB, hC, hPoison]

/-! ## 3. Exact byte-level agreement of the three listing decoders (0..255) -/

def hexDigitVal (c : Nat) : Option Nat :=
  if 48 ≤ c && c ≤ 57 then some (c - 48)
  else if 97 ≤ c && c ≤ 102 then some (c - 87)
  else none

def decodeHexPair (hi lo : Nat) : Option Nat :=
  match hexDigitVal hi, hexDigitVal lo with
  | some h, some l => some (h * 16 + l)
  | _, _ => none

def encodeHexDigit (d : Nat) : Nat :=
  if d < 10 then 48 + d else 87 + d

def octDigitVal (c : Nat) : Option Nat :=
  if 48 ≤ c && c ≤ 55 then some (c - 48) else none

def decodeOctTriple (d2 d1 d0 : Nat) : Option Nat :=
  match octDigitVal d2, octDigitVal d1, octDigitVal d0 with
  | some a, some b, some c =>
    if a ≤ 3 then some (a * 64 + b * 8 + c) else none
  | _, _, _ => none

def binDigitVal (c : Nat) : Option Nat :=
  if c = 48 then some 0 else if c = 49 then some 1 else none

def decodeBinOctet (b7 b6 b5 b4 b3 b2 b1 b0 : Nat) : Option Nat :=
  match binDigitVal b7, binDigitVal b6, binDigitVal b5, binDigitVal b4,
        binDigitVal b3, binDigitVal b2, binDigitVal b1, binDigitVal b0 with
  | some x7, some x6, some x5, some x4, some x3, some x2, some x1, some x0 =>
    some (((((((x7 * 2 + x6) * 2 + x5) * 2 + x4) * 2 + x3) * 2 + x2) * 2 + x1) * 2 + x0)
  | _, _, _, _, _, _, _, _ => none

theorem decoders_agree_all_256 :
    ∀ b : Fin 256,
      let v := b.val
      decodeHexPair (encodeHexDigit (v / 16)) (encodeHexDigit (v % 16)) = some v ∧
      decodeOctTriple (48 + v / 64) (48 + (v / 8) % 8) (48 + v % 8) = some v ∧
      decodeBinOctet
        (48 + (v / 128) % 2) (48 + (v / 64) % 2)
        (48 + (v / 32) % 2)  (48 + (v / 16) % 2)
        (48 + (v / 8) % 2)   (48 + (v / 4) % 2)
        (48 + (v / 2) % 2)   (48 + v % 2) = some v := by
  decide +kernel

theorem malformed_uppercase_hex_refused :
    decodeHexPair 52 65 = none := by
  decide +kernel

theorem malformed_octal_400_refused :
    decodeOctTriple 52 48 48 = none := by
  decide +kernel

end SCTriRootCrossISATrust
