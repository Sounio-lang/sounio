-- Scratch layout and signed, aligned branch displacements in the
-- Linux AArch64 emitter. Byte offsets are relative to a valid allocation.
namespace Arm64LabelFixups

def label (n i : Nat) := 8*n + 32*i
def patch (n j : Nat) := 40*n - 32*(j+1)

theorem disjoint (n defs jumps i j : Nat)
    (fits : defs + jumps ≤ n) (hi : i < defs) (hj : j < jumps) :
    8*n ≤ label n i ∧ label n i + 24 ≤ patch n j ∧ patch n j + 32 ≤ 40*n := by
  unfold label patch
  omega

theorem insert_label (n defs jumps : Nat) (room : defs+jumps < n) :
    label n defs + 24 ≤ 40*n - 32*jumps := by
  unfold label
  omega

theorem insert_patch (n defs jumps : Nat) (room : defs+jumps < n) :
    8*n + 32*defs ≤ patch n jumps ∧ patch n jumps + 32 ≤ 40*n := by
  unfold patch
  omega

def decode (width word : Int) := if word < width/2 then word else word-width

theorem conditional (src dst : Int) (align : (dst-src)%4 = 0)
    (low : -1048576 ≤ dst-src) (high : dst-src < 1048576) :
    src + 4 * decode 524288 (((dst-src)/4)%524288) = dst := by
  unfold decode
  split <;> omega

theorem jump (src dst : Int) (align : (dst-src)%4 = 0)
    (low : -134217728 ≤ dst-src) (high : dst-src < 134217728) :
    src + 4 * decode 67108864 (((dst-src)/4)%67108864) = dst := by
  unfold decode
  split <;> omega

-- An inverted short branch skips one word. Otherwise the wide
-- displacement starts at the second word, not at the original PC.
theorem long_conditional (src dst : Int) (taken : Bool)
    (align : (dst-src)%4 = 0)
    (low : -134217728 ≤ dst-(src+4)) (high : dst-(src+4) < 134217728) :
    (if !taken then src + 4 * decode 524288 2
      else src+4 + 4 * decode 67108864 (((dst-(src+4))/4)%67108864)) =
      (if taken then dst else src+8) := by
  cases taken with
  | false => simp [decode]
  | true => exact jump (src+4) dst (by omega) low high

-- Starting after the page-aligned payload, account for the null name,
-- null symbol, four alignments, optional property note and section table.
theorem inline_tail (payload names functions sections note a b c d : Nat)
    (fits : payload + (names + 24*(functions+1) + 8*64 + 32 + 128 + 4*7) ≤ 1048576)
    (hs : sections ≤ 8) (hn : note ≤ 32)
    (ha : a < 8) (hb : b < 8) (hc : c < 8) (hd : d < 8) :
    payload + max names 1 + a + 24*(functions+1) + b + note + c +
      (1+6+8+8+8+10+19+6) + d + sections*64 ≤ 1048576 := by
  omega

end Arm64LabelFixups
#print axioms Arm64LabelFixups.disjoint
#print axioms Arm64LabelFixups.insert_label
#print axioms Arm64LabelFixups.insert_patch
#print axioms Arm64LabelFixups.conditional
#print axioms Arm64LabelFixups.jump
#print axioms Arm64LabelFixups.long_conditional
#print axioms Arm64LabelFixups.inline_tail
