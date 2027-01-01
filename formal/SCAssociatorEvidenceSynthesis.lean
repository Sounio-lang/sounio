/-
  formal/SCAssociatorEvidenceSynthesis.lean

  Pure-kernel Lean 4 formalization for Pillar XI:
  Associators for Evidence Synthesis (NMA) & Non-Associative Meaning
  (`docs/internal/garden/seeds/2026-05-09-novelty-weather-map.md`, Constellations 3 & 4)
  including the anti-hype self-falsification theorem showing where classical
  Bucher loop inconsistency strictly beats the octonion associator.

  Zero custom axioms, zero `sorry`, zero `native_decide`.
-/

namespace SCAssociatorEvidenceSynthesis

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

def assocNonZero (i j k : Nat) : Bool :=
  let sL := cdSigma i j 3 * cdSigma (i ^^^ j) k 3
  let sR := cdSigma j k 3 * cdSigma i (j ^^^ k) 3
  sL != sR

def countOctAssocFails : Nat :=
  (List.range 7).foldl (fun a i =>
    a + (List.range 7).foldl (fun b j =>
      b + (List.range 7).foldl (fun c k =>
        if assocNonZero (i + 1) (j + 1) (k + 1) then c + 1 else c) 0) 0) 0

theorem fano_168_nonassociative_triples :
    countOctAssocFails = 168 := by
  decide +kernel

theorem fano_175_associative_triples :
    343 - countOctAssocFails = 175 := by
  decide +kernel

def octMulCoord (a b : Nat → Int) (d : Nat) : Int :=
  (List.range 8).foldl (fun acc i =>
    acc + cdSigma i (i ^^^ d) 3 * a i * b (i ^^^ d)) 0

def octSub (a b : Nat → Int) (d : Nat) : Int :=
  a d - b d

def octAssoc (a b c : Nat → Int) : Nat → Int :=
  octSub (octMulCoord (octMulCoord a b) c) (octMulCoord a (octMulCoord b c))

def octNormSq (v : Nat → Int) : Int :=
  (List.range 8).foldl (fun acc i => acc + v i * v i) 0

def bucherContrast (dAB dBC dAC : Int) : Int :=
  dAB + dBC - dAC

-- Non-coplanar Fano triad: e₁, e₂, e₄ (since 1 ^^^ 2 = 3 ≠ 4).
def armA (i : Nat) : Int := if i == 1 then 3 else 0
def armB (i : Nat) : Int := if i == 2 then 5 else 0
def armC (i : Nat) : Int := if i == 4 then 8 else 0

theorem parenthesized_design_detected_where_bucher_is_zero :
    bucherContrast 3 5 8 = 0 ∧
    octNormSq (octAssoc armA armB armC) > 0 := by
  decide +kernel

-- Anti-hype self-falsifier: coplanar quaternionic subalgebra {e₀, e₁, e₂, e₃}
-- (since 1 ^^^ 2 = 3) with genuine Bucher loop inconsistency 4 + 4 - 2 = 6 ≠ 0.
def coplanarA (i : Nat) : Int := if i == 1 then 4 else 0
def coplanarB (i : Nat) : Int := if i == 2 then 4 else 0
def coplanarC (i : Nat) : Int := if i == 3 then 2 else 0

theorem anti_hype_coplanar_loop_falsifier :
    bucherContrast 4 4 2 = 6 ∧
    bucherContrast 4 4 2 ≠ 0 ∧
    octNormSq (octAssoc coplanarA coplanarB coplanarC) = 0 := by
  decide +kernel

-- Constellation 4: identical token multiset {a, b, c} differs under
-- parenthesization ((a * b) * c) vs (a * (b * c)) iff ||[a, b, c]||² ≠ 0.
-- Purely constructive (zero Classical.choice).
private theorem int_sq_nonneg (x : Int) : x * x ≥ 0 := by
  cases x with
  | ofNat n =>
    exact Int.mul_nonneg (Int.natCast_nonneg n) (Int.natCast_nonneg n)
  | negSucc n =>
    have h : Int.negSucc n < 0 := Int.negSucc_lt_zero n
    exact Int.le_of_lt (Int.mul_pos_of_neg_of_neg h h)

private theorem int_sq_pos {x : Int} (hx : x ≠ 0) : x * x > 0 := by
  cases x with
  | ofNat n =>
    cases n with
    | zero => exact absurd rfl hx
    | succ k =>
      have hp : (↑(k + 1) : Int) > 0 := Int.natCast_pos.mpr (Nat.succ_pos k)
      exact Int.mul_pos hp hp
  | negSucc n =>
    have hn : Int.negSucc n < 0 := Int.negSucc_lt_zero n
    exact Int.mul_pos_of_neg_of_neg hn hn

theorem constellation4_parenthesization_rupture (a b c : Nat → Int) :
    (octNormSq (octAssoc a b c) ≠ 0) ↔
    (∃ d ∈ List.range 8, octMulCoord (octMulCoord a b) c d ≠ octMulCoord a (octMulCoord b c) d) := by
  constructor
  · intro hne
    have hscan : ∀ (l : List Nat) (acc : Int),
        (l.foldl (fun s i => s + octAssoc a b c i * octAssoc a b c i) acc ≠ acc) →
        ∃ d ∈ l, octAssoc a b c d ≠ 0 := by
      intro l
      induction l with
      | nil => intro acc h; exact absurd rfl h
      | cons x xs ih =>
        intro acc h
        simp only [List.foldl] at h
        by_cases hx : octAssoc a b c x = 0
        · simp only [hx, Int.mul_zero, Int.add_zero] at h
          rcases ih acc h with ⟨d, hd, hdn⟩
          exact ⟨d, List.mem_cons_of_mem x hd, hdn⟩
        · exact ⟨x, List.mem_cons_self, hx⟩
    unfold octNormSq at hne
    rcases hscan (List.range 8) 0 hne with ⟨d, hd, hdn⟩
    refine ⟨d, hd, ?_⟩
    unfold octAssoc octSub at hdn
    omega
  · rintro ⟨d, hd, hdiff⟩ hzero
    have hpos : octAssoc a b c d * octAssoc a b c d > 0 := by
      unfold octAssoc octSub
      have hsub : octMulCoord (octMulCoord a b) c d - octMulCoord a (octMulCoord b c) d ≠ 0 := by omega
      exact int_sq_pos hsub
    have hge : ∀ (l : List Nat) (acc : Int),
        acc ≥ 0 →
        l.foldl (fun s i => s + octAssoc a b c i * octAssoc a b c i) acc ≥ acc := by
      intro l
      induction l with
      | nil => intro acc _; simp only [List.foldl]; omega
      | cons x xs ih =>
        intro acc hacc
        have hsq : octAssoc a b c x * octAssoc a b c x ≥ 0 := int_sq_nonneg _
        have hstep := ih (acc + octAssoc a b c x * octAssoc a b c x) (by omega)
        simp only [List.foldl]
        omega
    have hmem : ∀ (l : List Nat) (acc : Int),
        acc ≥ 0 → d ∈ l →
        l.foldl (fun s i => s + octAssoc a b c i * octAssoc a b c i) acc ≥
          acc + octAssoc a b c d * octAssoc a b c d := by
      intro l
      induction l with
      | nil => intro _ _ h; cases h
      | cons x xs ih =>
        intro acc hacc hxd
        simp only [List.mem_cons] at hxd
        simp only [List.foldl]
        rcases hxd with rfl | hxs
        · exact hge xs (acc + octAssoc a b c d * octAssoc a b c d) (by omega)
        · have hsq : octAssoc a b c x * octAssoc a b c x ≥ 0 := int_sq_nonneg _
          have hrec := ih (acc + octAssoc a b c x * octAssoc a b c x) (by omega) hxs
          omega
    have hbound := hmem (List.range 8) 0 (by omega) hd
    unfold octNormSq at hzero
    omega

end SCAssociatorEvidenceSynthesis
