/-
  N-19, W3 (P3.3): meaningfulness under the ordinal group.

  Claim: claude/novelty/2026-12-02-N-19-erlangen-ontology.md.
  Instrument: tests/oracles/n19/n19_witness.sio (and its twins).

  A questionnaire answer is a vector of ordinal codes. A recoding applies a
  strictly increasing map to each item separately (the ordinal group acting
  item by item: categories are preserved, numbers are not). A statement is
  meaningful for this group iff its verdict does not change under any recoding
  (Luce–Narens meaningfulness).

  * `cat_pred_invariant`: every predicate that sees an answer only through
    comparisons of an item with a category of that same item is invariant.
    The DSM-style PHQ-9 count (`qcount`) is such a predicate.
  * `qsum_not_invariant`: the total-score threshold (`qsum`, total ≥ 10) is
    not invariant: an explicit recoding and answer flip its verdict.

  Mathlib-free. Axioms are reported at the end of the file.
-/
namespace SounioMeaningfulOrdinal

/-- A strictly increasing map on codes (one item's recoding). -/
def StrictIncr (f : Nat → Nat) : Prop := ∀ a b, a < b → f a < f b

/-- A strictly increasing map reflects and preserves the order of codes. -/
theorem StrictIncr.le_iff {f : Nat → Nat} (hf : StrictIncr f) (a b : Nat) :
    b ≤ a ↔ f b ≤ f a := by
  constructor
  · intro h
    rcases Nat.lt_or_eq_of_le h with hlt | heq
    · exact Nat.le_of_lt (hf b a hlt)
    · rw [heq]; exact Nat.le_refl _
  · intro h
    rcases Nat.lt_or_ge a b with hlt | hge
    · exact absurd h (Nat.not_le_of_lt (hf a b hlt))
    · exact hge

/-- An answer to an `n`-item questionnaire. -/
abbrev Answer (n : Nat) := Fin n → Nat

/-- A per-item recoding. -/
abbrev Recoding (n : Nat) := Fin n → Nat → Nat

def Recoding.Ordinal {n : Nat} (g : Recoding n) : Prop := ∀ i, StrictIncr (g i)

/-- The answer as seen through category comparisons: item `i` is at or above category `c`. -/
def atLeast {n : Nat} (x : Answer n) (i : Fin n) (c : Nat) : Bool := decide (c ≤ x i)

/-- The same comparisons evaluated on recoded numbers against the recoded category. -/
def atLeastRec {n : Nat} (g : Recoding n) (x : Answer n) (i : Fin n) (c : Nat) : Bool :=
  decide (g i c ≤ g i (x i))

theorem atLeastRec_eq {n : Nat} (g : Recoding n) (hg : g.Ordinal) (x : Answer n) :
    atLeastRec g x = atLeast x := by
  funext i c
  unfold atLeastRec atLeast
  exact decide_eq_decide.mpr ((hg i).le_iff (x i) c).symm

/-- Any statement built from item-versus-category comparisons. -/
theorem cat_pred_invariant {n : Nat} (F : (Fin n → Nat → Bool) → Bool)
    (g : Recoding n) (hg : g.Ordinal) (x : Answer n) :
    F (atLeastRec g x) = F (atLeast x) := by
  rw [atLeastRec_eq g hg x]

/-! ### PHQ-9 -/

/-- Number of items `i < k` at or above category 2 under the comparison view `v`. -/
def countUpTo (v : Fin 9 → Nat → Bool) : (k : Nat) → k ≤ 9 → Nat
  | 0, _ => 0
  | k + 1, h => countUpTo v k (Nat.le_of_succ_le h) + (if v ⟨k, h⟩ 2 then 1 else 0)

/-- DSM-style PHQ-9 criterion: at least 5 items at category ≥ 2, including item 0 or item 1. -/
def qcountView (v : Fin 9 → Nat → Bool) : Bool :=
  decide (5 ≤ countUpTo v 9 (Nat.le_refl 9)) && (v 0 2 || v 1 2)

theorem qcount_invariant (g : Recoding 9) (hg : g.Ordinal) (x : Answer 9) :
    qcountView (atLeastRec g x) = qcountView (atLeast x) :=
  cat_pred_invariant qcountView g hg x

/-- Total score of an answer, as numbers. -/
def total (x : Answer 9) : Nat :=
  x 0 + x 1 + x 2 + x 3 + x 4 + x 5 + x 6 + x 7 + x 8

/-- The total-score criterion: total ≥ 10. -/
def qsum (x : Answer 9) : Bool := decide (10 ≤ total x)

/-- The recoding `c ↦ c + 1` applied to every item. -/
def shift : Recoding 9 := fun _ c => c + 1

theorem shift_ordinal : shift.Ordinal := by
  intro _ a b h
  exact Nat.succ_lt_succ h

/-- Item 0 at code 1, every other item at code 0. -/
def oneMild : Answer 9 := fun i => if i.val = 0 then 1 else 0

/-- The recoded answer. -/
def recode (g : Recoding 9) (x : Answer 9) : Answer 9 := fun i => g i (x i)

theorem qsum_not_invariant :
    ∃ g : Recoding 9, g.Ordinal ∧ ∃ x : Answer 9, qsum (recode g x) ≠ qsum x :=
  ⟨shift, shift_ordinal, oneMild, by decide⟩

end SounioMeaningfulOrdinal

#print axioms SounioMeaningfulOrdinal.cat_pred_invariant
#print axioms SounioMeaningfulOrdinal.qcount_invariant
#print axioms SounioMeaningfulOrdinal.qsum_not_invariant
