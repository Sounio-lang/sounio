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

-- A relocation occupies four eight-byte words. Allocation freshness
-- across different pages is a separate runtime assumption.
theorem record_fits (i : Nat) (h : i < 256) : 32*i+32 ≤ 8192 := by omega

theorem record_disjoint (i j : Nat) (h : i < j) : 32*i+32 ≤ 32*j := by omega

-- ADRP stores a signed page delta split into immhi and immlo.
def pageDelta (pc target : Int) := target/4096 - pc/4096
def pageBits (d : Int) := 4*((d/4)%524288) + d%4

theorem signed_page (d : Int) (lo : -1048576 ≤ d) (hi : d < 1048576) :
    decode 2097152 (pageBits d) = d := by
  unfold pageBits decode
  split <;> omega

def pageBase (pc target : Int) :=
  4096 * (pc/4096 + decode 2097152 (pageBits (pageDelta pc target)))

theorem adrp_add (pc target : Int) (lo : -1048576 ≤ pageDelta pc target)
    (hi : pageDelta pc target < 1048576) :
    pageBase pc target + target%4096 = target := by
  unfold pageBase
  rw [signed_page _ lo hi]
  unfold pageDelta
  omega

theorem adrp_ldr (pc target : Int) (lo : -1048576 ≤ pageDelta pc target)
    (hi : pageDelta pc target < 1048576) (aligned : target%8 = 0) :
    pageBase pc target + 8*(((target%4096)/8)%4096) = target := by
  have h := adrp_add pc target lo hi
  omega

-- A relocation writes one or two instruction words. This abstracts
-- each resolved word as a partial map. Disjointness is required of
-- the emitter, not inferred from the page layout.
abbrev Patch := Nat → Option Nat
abbrev Code := Nat → Nat
def applyPatch (code : Code) (p : Patch) : Code :=
  fun i => (p i).getD (code i)

theorem commute (code : Code) (p q : Patch)
    (apart : ∀ i, p i = none ∨ q i = none) :
    applyPatch (applyPatch code p) q = applyPatch (applyPatch code q) p := by
  funext i
  rcases apart i with hp | hq <;> simp [applyPatch, *]

theorem slide (ps : List Patch) (p : Patch) (code : Code)
    (apart : ∀ q ∈ ps, ∀ i, p i = none ∨ q i = none) :
    ps.foldl applyPatch (applyPatch code p) = applyPatch (ps.foldl applyPatch code) p := by
  induction ps generalizing code with
  | nil => rfl
  | cons q rest ih =>
    simp only [List.foldl_cons]
    rw [commute code p q (apart q (by simp))]
    exact ih _ (fun r hr => apart r (List.mem_cons_of_mem _ hr))

theorem reverse_patches (ps : List Patch) (code : Code)
    (apart : ps.Pairwise (fun p q => ∀ i, p i = none ∨ q i = none)) :
    ps.reverse.foldl applyPatch code = ps.foldl applyPatch code := by
  induction ps with
  | nil => rfl
  | cons p rest ih =>
    obtain ⟨h,t⟩ := List.pairwise_cons.mp apart
    simp only [List.reverse_cons, List.foldl_append, List.foldl_cons, List.foldl_nil, ih t]
    exact (slide rest p code h).symm

-- Offsets in the load image. The base address is a multiple of 65536.
-- Every byte before the exclusive end of one segment lies on an
-- earlier page than the first byte of the next segment.
theorem load_separation (i stop page : Nat) (inside : i < stop)
    (supported : page = 4096 ∨ page = 16384 ∨ page = 65536) :
    i / page < ((stop + 65535) / 65536 * 65536) / page := by
  rcases supported with rfl | rfl | rfl <;> omega

end Arm64LabelFixups
#print axioms Arm64LabelFixups.load_separation
#print axioms Arm64LabelFixups.disjoint
#print axioms Arm64LabelFixups.insert_label
#print axioms Arm64LabelFixups.insert_patch
#print axioms Arm64LabelFixups.conditional
#print axioms Arm64LabelFixups.jump
#print axioms Arm64LabelFixups.long_conditional
#print axioms Arm64LabelFixups.inline_tail
#print axioms Arm64LabelFixups.record_fits
#print axioms Arm64LabelFixups.record_disjoint
#print axioms Arm64LabelFixups.signed_page
#print axioms Arm64LabelFixups.adrp_add
#print axioms Arm64LabelFixups.adrp_ldr
#print axioms Arm64LabelFixups.commute
#print axioms Arm64LabelFixups.slide
#print axioms Arm64LabelFixups.reverse_patches
