/-!
# Sounio.SCStructureConstantCert — ADR-045 Algebraic Law Verification & Cayley-Dickson Census

Pure Lean 4 core formalization (no Mathlib, no `sorryAx`, no custom `axiom`)
of compile-time algebraic law certification directly from bilinear structure
constants `T : Fin n → Fin n → Fin n → Int`:

1. **General Bilinear / Trilinear Law Soundness**:
   - `certComm_sound`: `T i j r = T j i r → x · y = y · x`.
   - `certAssoc_sound`: `assocTensor T i j k r = 0 → (x · y) · z = x · (y · z)`.
   - `polarized_left_alt_sound`: `A_{ijk} + A_{jik} = 0 → (x · x) · y = x · (x · y)`.
   - `polarized_flex_sound`: `A_{ijk} + A_{kji} = 0 → (x · y) · x = x · (y · x)`.
2. **The Sedenion Basis-Square Trap (`sedenion_basis_square_trap`)**:
   In `𝕊₁₆`, all `256` basis pairs `(i, k)` satisfy `[eᵢ, eᵢ, eₖ] = 0`, yet `672` triples
   violate polarized alternativity `[eᵢ, eⱼ, eₖ] + [eⱼ, eᵢ, eₖ] = 0`, witnessed by
   `(x · x) · y ≠ x · (x · y)` at `x = e₁ + e₁₀, y = e₄`, whereas polarized flexibility
   holds for all `4096` triples.
3. **Complete Cayley-Dickson Census**:
   - `ℍ₄`: `0 / 64` non-associative triples.
   - `𝕆₈`: `168 / 512` non-associative triples, `0` polarized alt/flex failures, `0` ZDs.
   - `𝕊₁₆`: `1848 / 4096` non-associative triples, `84` primitive ZD elements (`42` assessors,
     `7` box-kites × `12` vertices), `336` ordered / `168` projective annihilating pairs.
4. **Support-Mask Reassociation & IEEE-754 ZD Collapse Safety**:
   - `support_mask_reassoc_sound` & `sedenion_subsupport_cert_discriminates`.
   - `exact_int_zd_pair_annihilates` & `ieee754_zd_collapse_sound_iff_finite_product`.
-/

namespace Sounio.SCStructureConstantCert

-- ===========================================================================
-- §1. Finite Sums and Bilinear Structure-Constant Algebras over ℤ
-- ===========================================================================

/-- Finite sum of `f 0 + ... + f (n - 1)` over `Int`. -/
def finSum : (n : Nat) → (Fin n → Int) → Int
  | 0, _     => 0
  | k + 1, f => finSum k (fun i => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) + f ⟨k, Nat.lt_succ_self k⟩

theorem finSum_eq_zero (n : Nat) (f : Fin n → Int) (h : ∀ i, f i = 0) :
    finSum n f = 0 := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [finSum]
    rw [ih (fun i => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) (fun i => h _), h _]
    rfl

theorem finSum_congr (n : Nat) (f g : Fin n → Int) (h : ∀ i, f i = g i) :
    finSum n f = finSum n g := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [finSum]
    rw [ih _ _ (fun i => h _), h _]

theorem finSum_add (n : Nat) (f g : Fin n → Int) :
    finSum n (fun i => f i + g i) = finSum n f + finSum n g := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [finSum]
    rw [ih (fun i => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) (fun i => g ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)]
    omega

theorem finSum_sub (n : Nat) (f g : Fin n → Int) :
    finSum n (fun i => f i - g i) = finSum n f - finSum n g := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [finSum]
    rw [ih (fun i => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) (fun i => g ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)]
    omega

theorem finSum_smul (n : Nat) (c : Int) (f : Fin n → Int) :
    finSum n (fun i => c * f i) = c * finSum n f := by
  induction n with
  | zero => simp [finSum]
  | succ k ih =>
    simp only [finSum]
    rw [ih (fun i => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩), Int.mul_add]

theorem finSum_smul_right (n : Nat) (c : Int) (f : Fin n → Int) :
    finSum n (fun i => f i * c) = finSum n f * c := by
  induction n with
  | zero => simp [finSum]
  | succ k ih =>
    simp only [finSum]
    rw [ih (fun i => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩), Int.add_mul]

theorem finSum_swap (n m : Nat) (f : Fin n → Fin m → Int) :
    finSum n (fun i => finSum m (f i)) = finSum m (fun j => finSum n (fun i => f i j)) := by
  induction n with
  | zero =>
    simp only [finSum]
    symm
    exact finSum_eq_zero m _ (fun _ => rfl)
  | succ k ih =>
    simp only [finSum]
    rw [ih (fun i j => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ j)]
    rw [← finSum_add]

/-- Multiplication in a finite-dimensional algebra defined by structure constants `T i j r`. -/
def algMul (n : Nat) (T : Fin n → Fin n → Fin n → Int) (x y : Fin n → Int) : Fin n → Int :=
  fun r => finSum n (fun i => finSum n (fun j => x i * y j * T i j r))

/-- Basis associator coefficient `[e_i, e_j, e_k]_r`. -/
def assocTensor (n : Nat) (T : Fin n → Fin n → Fin n → Int) (i j k r : Fin n) : Int :=
  finSum n (fun p => T i j p * T p k r) - finSum n (fun q => T j k q * T i q r)

-- ===========================================================================
-- §2. Universal Commutativity, Associativity & Polarized Expansion Theorems
-- ===========================================================================

/-- **Theorem 1:** Symmetric structure constants certify vector-level commutativity. -/
theorem certComm_sound (n : Nat) (T : Fin n → Fin n → Fin n → Int)
    (hcomm : ∀ i j r : Fin n, T i j r = T j i r)
    (x y : Fin n → Int) (r : Fin n) :
    algMul n T x y r = algMul n T y x r := by
  unfold algMul
  rw [finSum_swap]
  apply finSum_congr
  intro j
  apply finSum_congr
  intro i
  rw [hcomm i j r, Int.mul_comm (x i) (y j)]

private theorem mul3_comm13 (a b c : Int) : a * b * c = c * b * a := by
  calc
    a * b * c = c * (a * b) := Int.mul_comm (a * b) c
    _ = c * (b * a) := by rw [Int.mul_comm a b]
    _ = c * b * a := (Int.mul_assoc c b a).symm

/-- Master trilinear identity for the associator of three vectors over arbitrary `T`. -/
theorem assoc_bilinear_expand (n : Nat) (T : Fin n → Fin n → Fin n → Int)
    (x y z : Fin n → Int) (r : Fin n) :
    algMul n T (algMul n T x y) z r - algMul n T x (algMul n T y z) r =
      finSum n (fun i => finSum n (fun j => finSum n (fun k =>
        x i * y j * z k * assocTensor n T i j k r))) := by
  have hL :
      algMul n T (algMul n T x y) z r =
        finSum n (fun i => finSum n (fun j => finSum n (fun k =>
          x i * y j * z k * finSum n (fun p => T i j p * T p k r)))) := by
    unfold algMul
    calc
      finSum n (fun p => finSum n (fun k =>
          (finSum n (fun i => finSum n (fun j => x i * y j * T i j p))) * z k * T p k r))
        = finSum n (fun p => finSum n (fun k =>
            finSum n (fun i => finSum n (fun j => (x i * y j * T i j p) * z k * T p k r)))) := by
            apply finSum_congr; intro p; apply finSum_congr; intro k
            rw [← finSum_smul_right, ← finSum_smul_right]
            apply finSum_congr; intro i
            rw [← finSum_smul_right, ← finSum_smul_right]
      _ = finSum n (fun i => finSum n (fun j => finSum n (fun k =>
            finSum n (fun p => x i * y j * z k * (T i j p * T p k r))))) := by
            -- Reorder sum indices (p, k, i, j) → (p, i, k, j) → (i, p, k, j)
            --   → (i, p, j, k) → (i, j, p, k) → (i, j, k, p).
            calc
              finSum n (fun p => finSum n (fun k =>
                  finSum n (fun i => finSum n (fun j => (x i * y j * T i j p) * z k * T p k r))))
                = finSum n (fun p => finSum n (fun i =>
                    finSum n (fun k => finSum n (fun j => (x i * y j * T i j p) * z k * T p k r)))) := by
                    apply finSum_congr; intro p; rw [finSum_swap]
              _ = finSum n (fun i => finSum n (fun p =>
                    finSum n (fun k => finSum n (fun j => (x i * y j * T i j p) * z k * T p k r)))) := finSum_swap n n _
              _ = finSum n (fun i => finSum n (fun p =>
                    finSum n (fun j => finSum n (fun k => (x i * y j * T i j p) * z k * T p k r)))) := by
                    apply finSum_congr; intro i; apply finSum_congr; intro p; rw [finSum_swap]
              _ = finSum n (fun i => finSum n (fun j =>
                    finSum n (fun p => finSum n (fun k => (x i * y j * T i j p) * z k * T p k r)))) := by
                    apply finSum_congr; intro i; rw [finSum_swap]
              _ = finSum n (fun i => finSum n (fun j =>
                    finSum n (fun k => finSum n (fun p => (x i * y j * T i j p) * z k * T p k r)))) := by
                    apply finSum_congr; intro i; apply finSum_congr; intro j; rw [finSum_swap]
              _ = finSum n (fun i => finSum n (fun j =>
                    finSum n (fun k => finSum n (fun p => x i * y j * z k * (T i j p * T p k r))))) := by
                    apply finSum_congr; intro i
                    apply finSum_congr; intro j
                    apply finSum_congr; intro k
                    apply finSum_congr; intro p
                    calc
                      (x i * y j * T i j p) * z k * T p k r
                        = (x i * y j * T i j p) * (z k * T p k r) := Int.mul_assoc _ _ _
                      _ = x i * y j * (T i j p * (z k * T p k r)) := Int.mul_assoc _ _ _
                      _ = x i * y j * (z k * T p k r * T i j p) := by rw [Int.mul_comm (T i j p) (z k * T p k r)]
                      _ = x i * y j * (z k * (T p k r * T i j p)) := by rw [Int.mul_assoc (z k)]
                      _ = x i * y j * z k * (T p k r * T i j p) := (Int.mul_assoc (x i * y j) (z k) _).symm
                      _ = x i * y j * z k * (T i j p * T p k r) := by rw [Int.mul_comm (T p k r) (T i j p)]
      _ = finSum n (fun i => finSum n (fun j => finSum n (fun k =>
            x i * y j * z k * finSum n (fun p => T i j p * T p k r)))) := by
            apply finSum_congr; intro i
            apply finSum_congr; intro j
            apply finSum_congr; intro k
            exact finSum_smul n (x i * y j * z k) (fun p => T i j p * T p k r)
  have hR :
      algMul n T x (algMul n T y z) r =
        finSum n (fun i => finSum n (fun j => finSum n (fun k =>
          x i * y j * z k * finSum n (fun q => T j k q * T i q r)))) := by
    unfold algMul
    calc
      finSum n (fun i => finSum n (fun q =>
          x i * (finSum n (fun j => finSum n (fun k => y j * z k * T j k q))) * T i q r))
        = finSum n (fun i => finSum n (fun q =>
            finSum n (fun j => finSum n (fun k => x i * (y j * z k * T j k q) * T i q r)))) := by
            apply finSum_congr; intro i; apply finSum_congr; intro q
            rw [← finSum_smul, ← finSum_smul_right]
            apply finSum_congr; intro j
            rw [← finSum_smul, ← finSum_smul_right]
      _ = finSum n (fun i => finSum n (fun j => finSum n (fun k =>
            finSum n (fun q => x i * y j * z k * (T j k q * T i q r))))) := by
            apply finSum_congr; intro i
            rw [finSum_swap]
            apply finSum_congr; intro j
            rw [finSum_swap]
            apply finSum_congr; intro k
            apply finSum_congr; intro q
            calc
              x i * (y j * z k * T j k q) * T i q r
                = x i * (y j * z k * T j k q * T i q r) := Int.mul_assoc _ _ _
              _ = x i * (y j * z k * (T j k q * T i q r)) := by rw [Int.mul_assoc (y j * z k)]
              _ = x i * (y j * (z k * (T j k q * T i q r))) := by rw [Int.mul_assoc (y j)]
              _ = x i * y j * (z k * (T j k q * T i q r)) := (Int.mul_assoc (x i) (y j) _).symm
              _ = x i * y j * z k * (T j k q * T i q r) := (Int.mul_assoc (x i * y j) (z k) _).symm
      _ = finSum n (fun i => finSum n (fun j => finSum n (fun k =>
            x i * y j * z k * finSum n (fun q => T j k q * T i q r)))) := by
            apply finSum_congr; intro i
            apply finSum_congr; intro j
            apply finSum_congr; intro k
            exact finSum_smul n (x i * y j * z k) (fun q => T j k q * T i q r)
  rw [hL, hR, ← finSum_sub]
  apply finSum_congr; intro i
  rw [← finSum_sub]
  apply finSum_congr; intro j
  rw [← finSum_sub]
  apply finSum_congr; intro k
  unfold assocTensor
  rw [Int.mul_sub]

/-- **Theorem 2:** Vanishing associator tensor certifies full associativity for all vectors. -/
theorem certAssoc_sound (n : Nat) (T : Fin n → Fin n → Fin n → Int)
    (hassoc : ∀ i j k r : Fin n, assocTensor n T i j k r = 0)
    (x y z : Fin n → Int) (r : Fin n) :
    algMul n T (algMul n T x y) z r = algMul n T x (algMul n T y z) r := by
  have hsub : algMul n T (algMul n T x y) z r - algMul n T x (algMul n T y z) r = 0 := by
    rw [assoc_bilinear_expand]
    exact finSum_eq_zero n _ (fun i => finSum_eq_zero n _ (fun j =>
      finSum_eq_zero n _ (fun k => by rw [hassoc i j k r, Int.mul_zero])))
  omega

/-- **Theorem 3:** Polarized left-alternativity check on `T` implies `(x·x)·z = x·(x·z)` for all vectors. -/
theorem polarized_left_alt_sound (n : Nat) (T : Fin n → Fin n → Fin n → Int)
    (hpol : ∀ i j k r : Fin n, assocTensor n T i j k r + assocTensor n T j i k r = 0)
    (x z : Fin n → Int) (r : Fin n) :
    algMul n T (algMul n T x x) z r = algMul n T x (algMul n T x z) r := by
  let S := algMul n T (algMul n T x x) z r - algMul n T x (algMul n T x z) r
  have hS1 : S = finSum n (fun i => finSum n (fun j => finSum n (fun k =>
      x i * x j * z k * assocTensor n T i j k r))) :=
    assoc_bilinear_expand n T x x z r
  have hS2 : S = finSum n (fun i => finSum n (fun j => finSum n (fun k =>
      x i * x j * z k * assocTensor n T j i k r))) := by
    rw [hS1, finSum_swap]
    apply finSum_congr; intro j
    apply finSum_congr; intro i
    apply finSum_congr; intro k
    rw [Int.mul_comm (x i) (x j)]
  have hsum :
      finSum n (fun i => finSum n (fun j => finSum n (fun k =>
        x i * x j * z k * assocTensor n T i j k r))) +
      finSum n (fun i => finSum n (fun j => finSum n (fun k =>
        x i * x j * z k * assocTensor n T j i k r))) = 0 := by
    rw [← finSum_add]
    apply finSum_eq_zero; intro i
    rw [← finSum_add]
    apply finSum_eq_zero; intro j
    rw [← finSum_add]
    apply finSum_eq_zero; intro k
    rw [← Int.mul_add, hpol i j k r, Int.mul_zero]
  have h2S : S + S = 0 := by
    rw [← hS1, ← hS2] at hsum
    exact hsum
  omega

/-- **Theorem 4:** Polarized flexibility check on `T` implies `(x·y)·x = x·(y·x)` for all vectors. -/
theorem polarized_flex_sound (n : Nat) (T : Fin n → Fin n → Fin n → Int)
    (hpol : ∀ i j k r : Fin n, assocTensor n T i j k r + assocTensor n T k j i r = 0)
    (x y : Fin n → Int) (r : Fin n) :
    algMul n T (algMul n T x y) x r = algMul n T x (algMul n T y x) r := by
  let S := algMul n T (algMul n T x y) x r - algMul n T x (algMul n T y x) r
  have hS1 : S = finSum n (fun i => finSum n (fun j => finSum n (fun k =>
      x i * y j * x k * assocTensor n T i j k r))) :=
    assoc_bilinear_expand n T x y x r
  have hS2 : S = finSum n (fun i => finSum n (fun j => finSum n (fun k =>
      x i * y j * x k * assocTensor n T k j i r))) := by
    calc
      S = finSum n (fun i => finSum n (fun j => finSum n (fun k =>
            x i * y j * x k * assocTensor n T i j k r))) := hS1
      _ = finSum n (fun j => finSum n (fun i => finSum n (fun k =>
            x i * y j * x k * assocTensor n T i j k r))) := finSum_swap n n _
      _ = finSum n (fun j => finSum n (fun k => finSum n (fun i =>
            x i * y j * x k * assocTensor n T i j k r))) := by
            apply finSum_congr; intro j; exact finSum_swap n n _
      _ = finSum n (fun k => finSum n (fun j => finSum n (fun i =>
            x i * y j * x k * assocTensor n T i j k r))) := finSum_swap n n _
      _ = finSum n (fun i => finSum n (fun j => finSum n (fun k =>
            x i * y j * x k * assocTensor n T k j i r))) := by
            apply finSum_congr; intro k
            apply finSum_congr; intro j
            apply finSum_congr; intro i
            rw [mul3_comm13 (x i) (y j) (x k)]
  have hsum :
      finSum n (fun i => finSum n (fun j => finSum n (fun k =>
        x i * y j * x k * assocTensor n T i j k r))) +
      finSum n (fun i => finSum n (fun j => finSum n (fun k =>
        x i * y j * x k * assocTensor n T k j i r))) = 0 := by
    rw [← finSum_add]
    apply finSum_eq_zero; intro i
    rw [← finSum_add]
    apply finSum_eq_zero; intro j
    rw [← finSum_add]
    apply finSum_eq_zero; intro k
    rw [← Int.mul_add, hpol i j k r, Int.mul_zero]
  have h2S : S + S = 0 := by
    rw [← hS1, ← hS2] at hsum
    exact hsum
  omega

/-- **Theorem 5:** Support-mask reassociation soundness: if `assocTensor` vanishes
    on every basis triple `(i, j, k)` admitted by `(Qa, Qb, Qc)`, then `(a·b)·c = a·(b·c)`
    for every trio of vectors supported on `(Qa, Qb, Qc)`. -/
theorem support_mask_reassoc_sound (n : Nat) (T : Fin n → Fin n → Fin n → Int)
    (Qa Qb Qc : Fin n → Bool)
    (hmask : ∀ i j k r : Fin n,
      Qa i = true → Qb j = true → Qc k = true → assocTensor n T i j k r = 0)
    (a b c : Fin n → Int)
    (ha : ∀ i, Qa i = false → a i = 0)
    (hb : ∀ j, Qb j = false → b j = 0)
    (hc : ∀ k, Qc k = false → c k = 0)
    (r : Fin n) :
    algMul n T (algMul n T a b) c r = algMul n T a (algMul n T b c) r := by
  have hsub : algMul n T (algMul n T a b) c r - algMul n T a (algMul n T b c) r = 0 := by
    rw [assoc_bilinear_expand]
    apply finSum_eq_zero; intro i
    apply finSum_eq_zero; intro j
    apply finSum_eq_zero; intro k
    cases hqa : Qa i with
    | false => rw [ha i hqa, Int.zero_mul, Int.zero_mul, Int.zero_mul]
    | true =>
      cases hqb : Qb j with
      | false => rw [hb j hqb, Int.mul_zero, Int.zero_mul, Int.zero_mul]
      | true =>
        cases hqc : Qc k with
        | false => rw [hc k hqc, Int.mul_zero, Int.zero_mul]
        | true => rw [hmask i j k r hqa hqb hqc, Int.mul_zero]
  omega

-- ===========================================================================
-- §3. Cayley-Dickson Tower & Exact Finite Census (ℍ₄, 𝕆₈, 𝕊₁₆)
-- ===========================================================================

/-- Canonical Cayley-Dickson basis sign `σ(a, b)` at level `bits`. -/
def cdSigma (a b : Nat) : Nat → Int
  | 0 => 1
  | bits + 1 =>
    if a == 0 || b == 0 then 1
    else if bits == 0 then -1
    else
      let half := 1 <<< bits
      let aLo := a % half
      let bLo := b % half
      if a < half then
        if b < half then cdSigma aLo bLo bits
        else cdSigma bLo aLo bits
      else
        if b < half then
          if bLo == 0 then cdSigma aLo bLo bits else -(cdSigma aLo bLo bits)
        else
          if bLo == 0 then -(cdSigma bLo aLo bits) else cdSigma bLo aLo bits

/-- Structure-constant tensor `T i j r` of the Cayley-Dickson algebra at level `bits`. -/
def cdTable (bits : Nat) (i j r : Fin (1 <<< bits)) : Int :=
  if (i.val ^^^ j.val) == r.val then cdSigma i.val j.val bits else 0

/-- Scalar basis associator `[eᵢ, eⱼ, eₖ]` coefficient at target `i ⊕ j ⊕ k`. -/
def cdAssocVal (bits i j k : Nat) : Int :=
  cdSigma i j bits * cdSigma (i ^^^ j) k bits -
  cdSigma j k bits * cdSigma i (j ^^^ k) bits

/-- Count of triples `(i, j, k)` in `0..N-1` with nonzero Cayley-Dickson associator. -/
def countNonAssocCD (bits : Nat) : Nat :=
  let N := 1 <<< bits
  (List.range N).foldl (fun acc i =>
    acc + (List.range N).foldl (fun acc2 j =>
      acc2 + (List.range N).foldl (fun acc3 k =>
        if cdAssocVal bits i j k != 0 then acc3 + 1 else acc3
      ) 0
    ) 0
  ) 0

/-- Count of diagonal pairs `(i, k)` with `[eᵢ, eᵢ, eₖ] ≠ 0` (the basis-square check). -/
def countDiagAltFailuresCD (bits : Nat) : Nat :=
  let N := 1 <<< bits
  (List.range N).foldl (fun acc i =>
    acc + (List.range N).foldl (fun acc2 k =>
      if cdAssocVal bits i i k != 0 then acc2 + 1 else acc2
    ) 0
  ) 0

/-- Count of triples `(i, j, k)` violating polarized alternativity `[eᵢ,eⱼ,eₖ] + [eⱼ,eᵢ,eₖ] = 0`. -/
def countPolLeftAltFailuresCD (bits : Nat) : Nat :=
  let N := 1 <<< bits
  (List.range N).foldl (fun acc i =>
    acc + (List.range N).foldl (fun acc2 j =>
      acc2 + (List.range N).foldl (fun acc3 k =>
        if cdAssocVal bits i j k + cdAssocVal bits j i k != 0 then acc3 + 1 else acc3
      ) 0
    ) 0
  ) 0

/-- Count of triples `(i, j, k)` violating polarized flexibility `[eᵢ,eⱼ,eₖ] + [eₖ,eⱼ,eᵢ] = 0`. -/
def countPolFlexFailuresCD (bits : Nat) : Nat :=
  let N := 1 <<< bits
  (List.range N).foldl (fun acc i =>
    acc + (List.range N).foldl (fun acc2 j =>
      acc2 + (List.range N).foldl (fun acc3 k =>
        if cdAssocVal bits i j k + cdAssocVal bits k j i != 0 then acc3 + 1 else acc3
      ) 0
    ) 0
  ) 0

/-- Octonion structure table with a single Fano sign flip `(1, 2) -> -e₃`. -/
def cdCorruptOctTable (i j r : Fin 8) : Int :=
  if i.val == 1 && j.val == 2 && r.val == 3 then -1
  else cdTable 3 i j r

def octCorruptAltFails : Bool :=
  (cdSigma 1 4 3 * (cdCorruptOctTable ⟨1 ^^^ 4, by decide⟩ ⟨2, by decide⟩ ⟨7, by decide⟩) +
   cdCorruptOctTable ⟨2, by decide⟩ ⟨4, by decide⟩ ⟨6, by decide⟩ *
     cdCorruptOctTable ⟨1, by decide⟩ ⟨6, by decide⟩ ⟨7, by decide⟩) == 0

/-- **Theorem 6:** Quaternions `ℍ₄` have `0 / 64` non-associative triples. -/
theorem quat_cd2_laws_certified :
    countNonAssocCD 2 = 0 ∧ cdSigma 1 2 2 ≠ cdSigma 2 1 2 := by
  decide

/-- **Theorem 7:** Octonions `𝕆₈` have `168 / 512` non-associative triples, `0` polarized
    alternativity failures, and `0` polarized flexibility failures. -/
theorem oct_cd3_laws_certified_168 :
    countNonAssocCD 3 = 168 ∧
    countPolLeftAltFailuresCD 3 = 0 ∧
    countPolFlexFailuresCD 3 = 0 := by
  decide

/-- **Theorem 8:** Sedenions `𝕊₁₆` have `1848 / 4096` non-associative triples, `672`
    polarized alternativity failures, and `0` polarized flexibility failures. -/
theorem sed_cd4_laws_certified_1848_flex :
    countNonAssocCD 4 = 1848 ∧
    countPolLeftAltFailuresCD 4 = 672 ∧
    countPolFlexFailuresCD 4 = 0 := by
  decide +kernel

/-- Concrete vector counterexample witnessing the Sedenion basis-square trap:
    `x = e₁ + e₁₀`, `y = e₄`. `(x · x) · y` and `x · (x · y)` differ at basis component `e₁₅`. -/
def sedTrapX (i : Fin 16) : Int := if i.val == 1 || i.val == 10 then 1 else 0
def sedTrapY (i : Fin 16) : Int := if i.val == 4 then 1 else 0

/-- **Theorem 9 (The Sedenion Basis-Square Trap):** Every diagonal pair `(i, k)` passes
    `[eᵢ, eᵢ, eₖ] = 0` (`0 / 256` failures), yet polarized alternativity catches `672` failing
    triples and `x = e₁ + e₁₀, y = e₄` breaks `(x · x) · y = x · (x · y)` at `e₁₅`. -/
theorem sedenion_basis_square_trap :
    countDiagAltFailuresCD 4 = 0 ∧
    countPolLeftAltFailuresCD 4 = 672 ∧
    algMul 16 (cdTable 4) (algMul 16 (cdTable 4) sedTrapX sedTrapX) sedTrapY ⟨15, by decide⟩ ≠
    algMul 16 (cdTable 4) sedTrapX (algMul 16 (cdTable 4) sedTrapX sedTrapY) ⟨15, by decide⟩ := by
  decide +kernel

/-- **Theorem 10:** Corrupting one octonion product sign `(1, 2) ↦ -e₃` breaks `[e₁,e₂,e₄]+[e₂,e₁,e₄]=0`. -/
theorem corrupted_octonion_sign_flip_breaks_polarized_alt :
    assocTensor 8 cdCorruptOctTable ⟨1, by decide⟩ ⟨2, by decide⟩ ⟨4, by decide⟩ ⟨7, by decide⟩ +
    assocTensor 8 cdCorruptOctTable ⟨2, by decide⟩ ⟨1, by decide⟩ ⟨4, by decide⟩ ⟨7, by decide⟩ ≠ 0 := by
  decide

-- ===========================================================================
-- §4. Sedenion Zero-Divisor Census (84 Vertices / 42 Assessors / 7 Box-Kites)
-- ===========================================================================

/-- Primitive imaginary two-blade sedenion element `e_{lo} + (sign ? -1 : 1) * e_{hi}`,
    with `lo ∈ {1..7}`, `hi ∈ {9..15}`, `lo ^^^ hi ≠ 8`. -/
def primZDMulZero (lo1 hi1 : Nat) (s1 : Bool) (lo2 hi2 : Nat) (s2 : Bool) : Bool :=
  -- `(v1 · v2)_r` vanishes for every `r ∈ {0..15}`.
  (List.range 16).all (fun r =>
    let val :=
      (if r == (lo1 ^^^ lo2) then cdSigma lo1 lo2 4 else 0) +
      (if r == (lo1 ^^^ hi2) then (if s2 then -cdSigma lo1 hi2 4 else cdSigma lo1 hi2 4) else 0) +
      (if r == (hi1 ^^^ lo2) then (if s1 then -cdSigma hi1 lo2 4 else cdSigma hi1 lo2 4) else 0) +
      (if r == (hi1 ^^^ hi2) then (if s1 != s2 then -cdSigma hi1 hi2 4 else cdSigma hi1 hi2 4) else 0)
    val == 0)

def sedAllPrimElements : List (Nat × Nat × Bool) :=
  (List.range 7).flatMap fun i0 =>
    let lo := i0 + 1
    (List.range 7).flatMap fun j0 =>
      let hi := j0 + 9
      if (lo ^^^ hi) != 8 then [(lo, hi, false), (lo, hi, true)] else []

def countSedPrimAnnihilatingPairs : Nat :=
  sedAllPrimElements.foldl (fun acc u =>
    acc + sedAllPrimElements.foldl (fun acc2 v =>
      if primZDMulZero u.1 u.2.1 u.2.2 v.1 v.2.1 v.2.2 then acc2 + 1 else acc2
    ) 0
  ) 0

def sedAssessorPlanes : List (Nat × Nat) :=
  (List.range 7).flatMap fun i0 =>
    let lo := i0 + 1
    (List.range 7).filterMap fun j0 =>
      let hi := j0 + 9
      if (lo ^^^ hi) != 8 then some (lo, hi) else none

def sedBoxKiteSizes : List Nat :=
  (List.range 7).map fun f0 =>
    let fib := f0 + 9
    (sedAllPrimElements.filter (fun u => (u.1 ^^^ u.2.1) == fib)).length

/-- **Theorem 11:** Complete `𝕊₁₆` structural census: `84` primitive 2-blade ZD vertices,
    `42` assessor planes, and `7` box-kites of `12` vertices each. -/
theorem sed_primitive_zd_vertices_84_assessors_42_boxkites_7 :
    sedAllPrimElements.length = 84 ∧
    sedAssessorPlanes.length = 42 ∧
    sedBoxKiteSizes = [12, 12, 12, 12, 12, 12, 12] := by
  decide

set_option maxRecDepth 40000 in
set_option maxHeartbeats 4000000 in
/-- **Theorem 12:** Exact annihilating pair census in `𝕊₁₆`: `336` ordered (`168` projective)
    zero-divisor pairs among the `84` primitive 2-blade elements. -/
theorem sed_annihilating_pairs_336_projective_168 :
    countSedPrimAnnihilatingPairs = 336 := by
  decide +kernel

-- ===========================================================================
-- §5. Sedenion Sub-Support Certification & IEEE-754 ZD Collapse Safety
-- ===========================================================================

def sedMaskCheck (Qa Qb Qc : Fin 16 → Bool) : Bool :=
  (List.finRange 16).all fun i =>
    if !Qa i then true
    else (List.finRange 16).all fun j =>
      if !Qb j then true
      else (List.finRange 16).all fun k =>
        if !Qc k then true
        else cdAssocVal 4 i.val j.val k.val == 0

def sedGoodMask (r : Fin 16) : Bool :=
  r.val == 0 || r.val == 3 || r.val == 9 || r.val == 10

def sedBadMaskA (r : Fin 16) : Bool := r.val == 1
def sedBadMaskB (r : Fin 16) : Bool := r.val == 10
def sedBadMaskC (r : Fin 16) : Bool := r.val == 4

/-- **Theorem 13:** Support-mask certification in `𝕊₁₆` admits an associative 4D subalgebra
    `{e₀, e₃, e₉, e₁₀}` while rejecting the non-associative triple `({e₁}, {e₁₀}, {e₄})`. -/
theorem sedenion_subsupport_cert_discriminates :
    sedMaskCheck sedGoodMask sedGoodMask sedGoodMask = true ∧
    sedMaskCheck sedBadMaskA sedBadMaskB sedBadMaskC = false := by
  decide

/-- Canonical de Marrais zero-divisor pair `u(α) = α(e₃ + e₁₀)`, `v(β) = β(e₆ - e₁₅)` over `ℤ`. -/
def zdU (α : Int) (r : Fin 16) : Int :=
  if r.val == 3 || r.val == 10 then α else 0

def zdV (β : Int) (r : Fin 16) : Int :=
  if r.val == 6 then β else if r.val == 15 then -β else 0

/-- **Theorem 14:** Over exact integers (and finite bounded scalars), `u(α) ·_{𝕊} v(β) = 0`
    identically for every `α, β : Int`. -/
theorem exact_int_zd_pair_annihilates (α β : Int) (r : Fin 16) :
    algMul 16 (cdTable 4) (zdU α) (zdV β) r = 0 := by
  rcases r with ⟨rv, hrv⟩
  have hr : rv = 0 ∨ rv = 1 ∨ rv = 2 ∨ rv = 3 ∨ rv = 4 ∨ rv = 5 ∨ rv = 6 ∨ rv = 7 ∨
      rv = 8 ∨ rv = 9 ∨ rv = 10 ∨ rv = 11 ∨ rv = 12 ∨ rv = 13 ∨ rv = 14 ∨ rv = 15 := by omega
  rcases hr with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
      rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
    simp [algMul, finSum, zdU, zdV, cdTable, cdSigma, Int.mul_neg] <;>
    omega

/-- Extended IEEE-754 arithmetic model capturing overflow (`PosInf`/`NegInf`) and `NaN`
    erasure when a compiler replaces `(α ⊗ β) ⊖ (α ⊗ β)` by `0.0`. -/
inductive ExtFloat where
  | Finite (v : Int)
  | PosInf
  | NegInf
  | NaN
  deriving DecidableEq

def extMul (bound : Int) : ExtFloat → ExtFloat → ExtFloat
  | ExtFloat.NaN, _ => ExtFloat.NaN
  | _, ExtFloat.NaN => ExtFloat.NaN
  | ExtFloat.PosInf, ExtFloat.PosInf => ExtFloat.PosInf
  | ExtFloat.PosInf, ExtFloat.NegInf => ExtFloat.NegInf
  | ExtFloat.NegInf, ExtFloat.PosInf => ExtFloat.NegInf
  | ExtFloat.NegInf, ExtFloat.NegInf => ExtFloat.PosInf
  | ExtFloat.PosInf, ExtFloat.Finite a =>
      if a > 0 then ExtFloat.PosInf else if a < 0 then ExtFloat.NegInf else ExtFloat.NaN
  | ExtFloat.NegInf, ExtFloat.Finite a =>
      if a > 0 then ExtFloat.NegInf else if a < 0 then ExtFloat.PosInf else ExtFloat.NaN
  | ExtFloat.Finite a, ExtFloat.PosInf =>
      if a > 0 then ExtFloat.PosInf else if a < 0 then ExtFloat.NegInf else ExtFloat.NaN
  | ExtFloat.Finite a, ExtFloat.NegInf =>
      if a > 0 then ExtFloat.NegInf else if a < 0 then ExtFloat.PosInf else ExtFloat.NaN
  | ExtFloat.Finite a, ExtFloat.Finite b =>
      let p := a * b
      if p > bound then ExtFloat.PosInf
      else if p < -bound then ExtFloat.NegInf
      else ExtFloat.Finite p

def extSubSelf : ExtFloat → ExtFloat
  | ExtFloat.Finite _ => ExtFloat.Finite 0
  | ExtFloat.PosInf   => ExtFloat.NaN
  | ExtFloat.NegInf   => ExtFloat.NaN
  | ExtFloat.NaN      => ExtFloat.NaN

/-- **Theorem 15 (IEEE-754 ZD Collapse Safety Gate `E398`):** Replacing `(α ⊗ β) ⊖ (α ⊗ β)`
    with `Finite 0` is sound iff `extMul bound α β` produces a `Finite` value; when `α ⊗ β`
    overflows to `±∞` or receives `NaN`, exact IEEE-754 evaluation returns `NaN ≠ Finite 0`. -/
theorem ieee754_zd_collapse_sound_iff_finite_product
    (bound : Int) (α β : ExtFloat) :
    extSubSelf (extMul bound α β) = ExtFloat.Finite 0 ↔
      ∃ p : Int, extMul bound α β = ExtFloat.Finite p := by
  cases h : extMul bound α β with
  | Finite p =>
    simp [extSubSelf]
  | PosInf =>
    simp [extSubSelf]
  | NegInf =>
    simp [extSubSelf]
  | NaN =>
    simp [extSubSelf]

end Sounio.SCStructureConstantCert
