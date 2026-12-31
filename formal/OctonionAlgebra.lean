/-!
# Sounio.OctonionAlgebra — Phase 8 Formal Verification

Formalisation of the octonion (𝕆) algebra underlying Sounio's
native AVX-512 backend (`self-hosted/native/lower_ir.sio:1774`, `lower_hyper_mul_o_fano`)
and standard mathematical library (`stdlib/math/octonion.sio`).

Constructed strictly via the **Cayley-Dickson** doubling process over Hamilton quaternions (ℍ):
  x = (xA, xB), y = (yA, yB) ∈ ℍ × ℍ
  xy = (xA·yA − conj(yB)·xB, yB·xA + xB·conj(yA))

The Cayley–Dickson definition is the sole multiplication used by the proofs below.
All algebraic identities — distributivity, identities, basis products, alternative
laws, flexibility, Moufang identities, conjugate laws, and Degen's eight-square norm
multiplicativity — are proved constructively without axioms (`ADR-047`).

References:
  - Baez 2002, "The Octonions", Bull. AMS 39(2):145-205
  - Hurwitz 1898, "Über die Komposition der quadratischen Formen"
  - Conway & Smith 2003, "On Quaternions and Octonions"
-/

namespace Sounio.OctonionAlgebra

-- ---------------------------------------------------------------------------
-- §1. Quaternions (Hamilton ℍ) as the base of the Cayley-Dickson tower
-- ---------------------------------------------------------------------------

/-- Quaternion representation with 4 integer components (w, x, y, z). -/
structure Quat where
  w : Int
  x : Int
  y : Int
  z : Int
  deriving DecidableEq, Repr

def quatAdd (a b : Quat) : Quat :=
  ⟨a.w + b.w, a.x + b.x, a.y + b.y, a.z + b.z⟩

def quatSub (a b : Quat) : Quat :=
  ⟨a.w - b.w, a.x - b.x, a.y - b.y, a.z - b.z⟩

def quatNeg (a : Quat) : Quat :=
  ⟨-a.w, -a.x, -a.y, -a.z⟩

def quatConj (a : Quat) : Quat :=
  ⟨a.w, -a.x, -a.y, -a.z⟩

/-- Hamilton quaternion multiplication:
    i² = j² = k² = ijk = -1
    ij = k, jk = i, ki = j
    ji = -k, kj = -i, ik = -j -/
def quatMul (a b : Quat) : Quat where
  w := a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z
  x := a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y
  y := a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x
  z := a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w

-- ---------------------------------------------------------------------------
-- §2. Octonions (Cayley-Dickson 𝕆 = ℍ ⊕ ℍℓ)
-- ---------------------------------------------------------------------------

/-- An octonion as 8 integer components e₀..e₇.
    Working over Int gives exact arithmetic and lets `decide` verify every finite property. -/
structure Oct where
  e0 : Int
  e1 : Int
  e2 : Int
  e3 : Int
  e4 : Int
  e5 : Int
  e6 : Int
  e7 : Int
  deriving DecidableEq, Repr

def Oct.hi (x : Oct) : Quat := ⟨x.e0, x.e1, x.e2, x.e3⟩
def Oct.lo (x : Oct) : Quat := ⟨x.e4, x.e5, x.e6, x.e7⟩

def Oct.fromQuats (a b : Quat) : Oct :=
  ⟨a.w, a.x, a.y, a.z, b.w, b.x, b.y, b.z⟩

-- ---------------------------------------------------------------------------
-- §3. Basis elements (e₀ = scalar unit, e₁..e₇ = imaginary units)
-- ---------------------------------------------------------------------------

def e0 : Oct := ⟨1, 0, 0, 0, 0, 0, 0, 0⟩
def e1 : Oct := ⟨0, 1, 0, 0, 0, 0, 0, 0⟩
def e2 : Oct := ⟨0, 0, 1, 0, 0, 0, 0, 0⟩
def e3 : Oct := ⟨0, 0, 0, 1, 0, 0, 0, 0⟩
def e4 : Oct := ⟨0, 0, 0, 0, 1, 0, 0, 0⟩
def e5 : Oct := ⟨0, 0, 0, 0, 0, 1, 0, 0⟩
def e6 : Oct := ⟨0, 0, 0, 0, 0, 0, 1, 0⟩
def e7 : Oct := ⟨0, 0, 0, 0, 0, 0, 0, 1⟩

-- ---------------------------------------------------------------------------
-- §4. Addition, scaling and negation
-- ---------------------------------------------------------------------------

def octAdd (x y : Oct) : Oct :=
  ⟨x.e0 + y.e0, x.e1 + y.e1, x.e2 + y.e2, x.e3 + y.e3,
   x.e4 + y.e4, x.e5 + y.e5, x.e6 + y.e6, x.e7 + y.e7⟩

def octScale (n : Int) (x : Oct) : Oct :=
  ⟨n * x.e0, n * x.e1, n * x.e2, n * x.e3,
   n * x.e4, n * x.e5, n * x.e6, n * x.e7⟩

def octNeg (x : Oct) : Oct :=
  ⟨-x.e0, -x.e1, -x.e2, -x.e3, -x.e4, -x.e5, -x.e6, -x.e7⟩

def octSub (x y : Oct) : Oct :=
  octAdd x (octNeg y)

-- ---------------------------------------------------------------------------
-- §5. Octonion conjugate and norm squared
-- ---------------------------------------------------------------------------

/-- Octonion conjugate: negate the 7 imaginary components. -/
def octConj (x : Oct) : Oct :=
  ⟨x.e0, -x.e1, -x.e2, -x.e3, -x.e4, -x.e5, -x.e6, -x.e7⟩

/-- Norm squared: |x|² = Σ xᵢ² (the Euclidean norm squared over ℤ). -/
def octNormSq (x : Oct) : Int :=
  x.e0^2 + x.e1^2 + x.e2^2 + x.e3^2 + x.e4^2 + x.e5^2 + x.e6^2 + x.e7^2

-- ---------------------------------------------------------------------------
-- §6. Octonion multiplication via Cayley-Dickson construction
--
-- Definition: (a, b) · (c, d) = (a·c − conj(d)·b, d·a + b·conj(c))
-- Matches stdlib/math/octonion.sio and lower_ir.sio:1620 (e1·e2 = e3).
-- ---------------------------------------------------------------------------

/-- Canonical Octonion multiplication: SOLE DEFINITION via Cayley-Dickson doubling
    over Hamilton quaternions (a, b) · (c, d) = (a·c − conj(d)·b, d·a + b·conj(c)).
    Completely eliminates duplicate definitions and circularity. -/
def octMul (x y : Oct) : Oct :=
  let a := x.hi
  let b := x.lo
  let c := y.hi
  let d := y.lo
  let first := quatSub (quatMul a c) (quatMul (quatConj d) b)
  let second := quatAdd (quatMul d a) (quatMul b (quatConj c))
  Oct.fromQuats first second

-- ---------------------------------------------------------------------------
-- §7. Extensionality
-- ---------------------------------------------------------------------------

@[ext]
theorem oct_ext (x y : Oct)
    (h0 : x.e0 = y.e0) (h1 : x.e1 = y.e1) (h2 : x.e2 = y.e2) (h3 : x.e3 = y.e3)
    (h4 : x.e4 = y.e4) (h5 : x.e5 = y.e5) (h6 : x.e6 = y.e6) (h7 : x.e7 = y.e7) :
    x = y := by
  cases x; cases y; simp_all

-- ---------------------------------------------------------------------------
-- §8. Addition laws
-- ---------------------------------------------------------------------------

theorem oct_add_comm (x y : Oct) : octAdd x y = octAdd y x := by
  simp only [octAdd]; ext <;> simp [Int.add_comm]

theorem oct_add_assoc (x y z : Oct) : octAdd (octAdd x y) z = octAdd x (octAdd y z) := by
  simp only [octAdd]; ext <;> simp [Int.add_assoc]

theorem oct_add_zero (x : Oct) : octAdd x ⟨0,0,0,0,0,0,0,0⟩ = x := by
  simp only [octAdd]; ext <;> simp

theorem oct_zero_add (x : Oct) : octAdd ⟨0,0,0,0,0,0,0,0⟩ x = x := by
  simp only [octAdd]; ext <;> simp

theorem oct_add_neg (x : Oct) : octAdd x (octNeg x) = ⟨0,0,0,0,0,0,0,0⟩ := by
  simp only [octAdd, octNeg]; ext <;> simp [Int.add_right_neg]

-- ---------------------------------------------------------------------------
-- §9. Scalar multiplication laws
-- ---------------------------------------------------------------------------

theorem oct_scalar_one (x : Oct) : octScale 1 x = x := by
  simp only [octScale]; ext <;> simp

theorem oct_scalar_zero (x : Oct) : octScale 0 x = ⟨0,0,0,0,0,0,0,0⟩ := by
  simp only [octScale]; ext <;> simp

theorem oct_scalar_add (m n : Int) (x : Oct) :
    octScale (m + n) x = octAdd (octScale m x) (octScale n x) := by
  simp only [octScale, octAdd]; ext <;> simp [Int.add_mul]

theorem oct_scalar_mul_assoc (m n : Int) (x : Oct) :
    octScale (m * n) x = octScale m (octScale n x) := by
  simp only [octScale]; ext <;> simp [Int.mul_assoc]

-- ---------------------------------------------------------------------------
-- §10. Multiplication distributes over addition
-- ---------------------------------------------------------------------------

-- ---------------------------------------------------------------------------
-- §10. Multiplication distributes over addition
-- ---------------------------------------------------------------------------

/-- Distributivity of octonion multiplication over addition (left).
    Formally proved without Mathlib from the Cayley-Dickson definition. -/
theorem oct_mul_add_left (x y z : Oct) :
    octMul x (octAdd y z) = octAdd (octMul x y) (octMul x z) := by
  ext
  all_goals
    simp only [octMul, quatMul, quatAdd, quatSub, quatConj, Oct.hi, Oct.lo, Oct.fromQuats, octAdd,
               Int.mul_add, Int.add_mul, Int.neg_mul, Int.mul_neg, Int.sub_eq_add_neg, Int.neg_add]
    omega

/-- Distributivity of octonion multiplication over addition (right).
    Formally proved without Mathlib from the Cayley-Dickson definition. -/
theorem oct_mul_add_right (x y z : Oct) :
    octMul (octAdd x y) z = octAdd (octMul x z) (octMul y z) := by
  ext
  all_goals
    simp only [octMul, quatMul, quatAdd, quatSub, quatConj, Oct.hi, Oct.lo, Oct.fromQuats, octAdd,
               Int.mul_add, Int.add_mul, Int.neg_mul, Int.mul_neg, Int.sub_eq_add_neg, Int.neg_add]
    omega

/-- Canonical basis decomposition: every octonion is uniquely expressed
    as an integer linear combination of the eight standard basis elements e₀..e₇. -/
theorem oct_decompose (x : Oct) :
    x = octAdd (octScale x.e0 e0)
       (octAdd (octScale x.e1 e1)
       (octAdd (octScale x.e2 e2)
       (octAdd (octScale x.e3 e3)
       (octAdd (octScale x.e4 e4)
       (octAdd (octScale x.e5 e5)
       (octAdd (octScale x.e6 e6)
               (octScale x.e7 e7))))))) := by
  ext <;> simp [octAdd, octScale, e0, e1, e2, e3, e4, e5, e6, e7]

/-- Integer scaling distributes over octonion addition. -/
theorem oct_scale_add (n : Int) (x y : Oct) :
    octScale n (octAdd x y) = octAdd (octScale n x) (octScale n y) := by
  ext <;> simp [octScale, octAdd, Int.mul_add]


-- ---------------------------------------------------------------------------
-- §11. Identity element
-- ---------------------------------------------------------------------------

theorem oct_mul_one (x : Oct) : octMul x e0 = x := by
  ext <;> simp [octMul, Oct.hi, Oct.lo, Oct.fromQuats, quatMul, quatSub, quatAdd, quatConj, e0]

theorem oct_one_mul (x : Oct) : octMul e0 x = x := by
  ext <;> simp [octMul, Oct.hi, Oct.lo, Oct.fromQuats, quatMul, quatSub, quatAdd, quatConj, e0]

-- ---------------------------------------------------------------------------
-- §12. Non-commutativity (e₁·e₂ ≠ e₂·e₁)
-- ---------------------------------------------------------------------------

/-- Octonions are non-commutative: e₁·e₂ = +e₃ but e₂·e₁ = −e₃. -/
theorem oct_noncommutative :
    ∃ x y : Oct, octMul x y ≠ octMul y x :=
  ⟨e1, e2, by decide⟩

-- ---------------------------------------------------------------------------
-- §13. Non-associativity (e₁·e₂)·e₄ ≠ e₁·(e₂·e₄)
-- ---------------------------------------------------------------------------

theorem oct_nonassociative :
    ∃ x y z : Oct, octMul (octMul x y) z ≠ octMul x (octMul y z) :=
  ⟨e1, e2, e4, by decide⟩

-- ---------------------------------------------------------------------------
-- §13b. Reflective multivariate `Int` polynomial normalizer (ADR-047, 0 axioms)
-- ---------------------------------------------------------------------------

namespace PolyNorm

inductive PExpr where
  | const : Int → PExpr
  | var   : Nat → PExpr
  | neg   : PExpr → PExpr
  | add   : PExpr → PExpr → PExpr
  | sub   : PExpr → PExpr → PExpr
  | mul   : PExpr → PExpr → PExpr

def envAt (env : List Int) (k : Nat) : Int :=
  match env, k with
  | [], _ => 0
  | v :: _, 0 => v
  | _ :: rest, k + 1 => envAt rest k

def PExpr.eval (env : List Int) : PExpr → Int
  | .const c => c
  | .var k   => envAt env k
  | .neg a   => -a.eval env
  | .add a b => a.eval env + b.eval env
  | .sub a b => a.eval env - b.eval env
  | .mul a b => a.eval env * b.eval env

def evalMono (env : List Int) : List Nat → Int
  | [] => 1
  | k :: ks => envAt env k * evalMono env ks

def evalPoly (env : List Int) : List (List Nat × Int) → Int
  | [] => 0
  | (m, c) :: rest => c * evalMono env m + evalPoly env rest

def monoCmp : List Nat → List Nat → Ordering
  | [], [] => .eq
  | [], _ :: _ => .lt
  | _ :: _, [] => .gt
  | a :: as, b :: bs =>
    if a < b then .lt else if b < a then .gt else monoCmp as bs

theorem monoCmp_eq : ∀ {m1 m2 : List Nat}, monoCmp m1 m2 = .eq → m1 = m2
  | [], [], _ => rfl
  | [], _ :: _, h => by simp [monoCmp] at h
  | _ :: _, [], h => by simp [monoCmp] at h
  | a :: as, b :: bs, h => by
    simp only [monoCmp] at h
    split at h
    · cases h
    · split at h
      · cases h
      · have hab : a = b := by omega
        subst hab
        congr 1
        exact monoCmp_eq h

def monoInsert (k : Nat) : List Nat → List Nat
  | [] => [k]
  | x :: xs => if k ≤ x then k :: x :: xs else x :: monoInsert k xs

theorem evalMono_monoInsert (env : List Int) (k : Nat) :
    ∀ m : List Nat, evalMono env (monoInsert k m) = envAt env k * evalMono env m
  | [] => by simp [monoInsert, evalMono]
  | x :: xs => by
    simp only [monoInsert]
    split
    · rfl
    · simp only [evalMono]
      rw [evalMono_monoInsert env k xs]
      rw [← Int.mul_assoc, Int.mul_comm (envAt env x) (envAt env k), Int.mul_assoc]

def monoMul : List Nat → List Nat → List Nat
  | [], m2 => m2
  | k :: ks, m2 => monoInsert k (monoMul ks m2)

theorem evalMono_monoMul (env : List Int) :
    ∀ m1 m2 : List Nat, evalMono env (monoMul m1 m2) = evalMono env m1 * evalMono env m2
  | [], m2 => by simp [monoMul, evalMono, Int.one_mul]
  | k :: ks, m2 => by
    simp only [monoMul, evalMono]
    rw [evalMono_monoInsert, evalMono_monoMul env ks m2, Int.mul_assoc]

def polyInsert (m1 : List Nat) (c1 : Int) :
    List (List Nat × Int) → List (List Nat × Int)
  | [] => if c1 == 0 then [] else [(m1, c1)]
  | (m2, c2) :: r2 =>
    match monoCmp m1 m2 with
    | .lt => if c1 == 0 then (m2, c2) :: r2 else (m1, c1) :: (m2, c2) :: r2
    | .gt => (m2, c2) :: polyInsert m1 c1 r2
    | .eq =>
      let c := c1 + c2
      if c == 0 then r2 else (m2, c) :: r2

theorem evalPoly_polyInsert (env : List Int) (m1 : List Nat) (c1 : Int) :
    ∀ q : List (List Nat × Int),
      evalPoly env (polyInsert m1 c1 q) = c1 * evalMono env m1 + evalPoly env q
  | [] => by
    simp only [polyInsert]
    split
    · rename_i hz; have hc : c1 = 0 := eq_of_beq hz; simp [evalPoly, hc]
    · simp [evalPoly]
  | (m2, c2) :: r2 => by
    unfold polyInsert
    generalize hcmp : monoCmp m1 m2 = cmp
    cases cmp with
    | lt =>
      dsimp only
      split
      · rename_i hz; have hc : c1 = 0 := eq_of_beq hz; simp [evalPoly, hc]
      · simp [evalPoly]
    | eq =>
      dsimp only
      have hm : m1 = m2 := monoCmp_eq hcmp
      subst hm
      split
      · rename_i hz
        have hc : c1 + c2 = 0 := eq_of_beq hz
        simp only [evalPoly]
        have hcomb : c1 * evalMono env m1 + c2 * evalMono env m1 = 0 := by
          rw [← Int.add_mul, hc, Int.zero_mul]
        omega
      · simp only [evalPoly]
        have hdist : (c1 + c2) * evalMono env m1 =
            c1 * evalMono env m1 + c2 * evalMono env m1 := Int.add_mul c1 c2 _
        omega
    | gt =>
      dsimp only
      simp only [evalPoly, evalPoly_polyInsert env m1 c1 r2]
      omega

def polyMerge : List (List Nat × Int) → List (List Nat × Int) → List (List Nat × Int)
  | [], q => q
  | (m1, c1) :: r1, q => polyInsert m1 c1 (polyMerge r1 q)

theorem evalPoly_polyMerge (env : List Int) :
    ∀ p q : List (List Nat × Int),
      evalPoly env (polyMerge p q) = evalPoly env p + evalPoly env q
  | [], q => by simp [polyMerge, evalPoly, Int.zero_add]
  | (m1, c1) :: r1, q => by
    simp only [polyMerge, evalPoly, evalPoly_polyInsert, evalPoly_polyMerge env r1 q]
    omega

def polyNeg : List (List Nat × Int) → List (List Nat × Int)
  | [] => []
  | (m, c) :: r => (m, -c) :: polyNeg r

theorem evalPoly_polyNeg (env : List Int) :
    ∀ p : List (List Nat × Int), evalPoly env (polyNeg p) = -evalPoly env p
  | [] => by simp [polyNeg, evalPoly]
  | (m, c) :: r => by
    simp only [polyNeg, evalPoly]
    rw [evalPoly_polyNeg env r, Int.neg_mul]
    omega

def polyScaleTerm (m0 : List Nat) (c0 : Int) :
    List (List Nat × Int) → List (List Nat × Int)
  | [] => []
  | (m, c) :: r =>
    let coeff := c0 * c
    let hd := if coeff == 0 then [] else [(monoMul m0 m, coeff)]
    polyMerge hd (polyScaleTerm m0 c0 r)

theorem evalPoly_polyScaleTerm (env : List Int) (m0 : List Nat) (c0 : Int) :
    ∀ p : List (List Nat × Int),
      evalPoly env (polyScaleTerm m0 c0 p) = (c0 * evalMono env m0) * evalPoly env p
  | [] => by simp [polyScaleTerm, evalPoly, Int.mul_zero]
  | (m, c) :: r => by
    simp only [polyScaleTerm, evalPoly]
    rw [evalPoly_polyMerge, evalPoly_polyScaleTerm env m0 c0 r]
    have hhd : evalPoly env (if (c0 * c == 0) then [] else [(monoMul m0 m, c0 * c)]) =
        (c0 * evalMono env m0) * (c * evalMono env m) := by
      split
      · rename_i hz
        have hcz : c0 * c = 0 := eq_of_beq hz
        simp only [evalPoly]
        calc (0 : Int)
            = (c0 * c) * (evalMono env m0 * evalMono env m) := by rw [hcz, Int.zero_mul]
          _ = (c0 * evalMono env m0) * (c * evalMono env m) := by
              rw [← Int.mul_assoc, Int.mul_assoc c0 c _, Int.mul_comm c (evalMono env m0),
                  ← Int.mul_assoc c0, Int.mul_assoc]
      · simp only [evalPoly, Int.add_zero]
        rw [evalMono_monoMul, ← Int.mul_assoc, Int.mul_assoc c0 c _, Int.mul_comm c (evalMono env m0),
            ← Int.mul_assoc c0, Int.mul_assoc]
    rw [hhd, Int.mul_add]

def polyMul : List (List Nat × Int) → List (List Nat × Int) → List (List Nat × Int)
  | [], _ => []
  | (m, c) :: r, q => polyMerge (polyScaleTerm m c q) (polyMul r q)

theorem evalPoly_polyMul (env : List Int) :
    ∀ p q : List (List Nat × Int),
      evalPoly env (polyMul p q) = evalPoly env p * evalPoly env q
  | [], _ => by simp [polyMul, evalPoly, Int.zero_mul]
  | (m, c) :: r, q => by
    simp only [polyMul, evalPoly]
    rw [evalPoly_polyMerge, evalPoly_polyScaleTerm, evalPoly_polyMul env r q, Int.add_mul]

def toPoly : PExpr → List (List Nat × Int)
  | .const c => if c == 0 then [] else [([], c)]
  | .var k   => [([k], 1)]
  | .neg a   => polyNeg (toPoly a)
  | .add a b => polyMerge (toPoly a) (toPoly b)
  | .sub a b => polyMerge (toPoly a) (polyNeg (toPoly b))
  | .mul a b => polyMul (toPoly a) (toPoly b)

theorem evalPoly_toPoly (env : List Int) :
    ∀ e : PExpr, evalPoly env (toPoly e) = e.eval env
  | .const c => by
    simp only [toPoly, PExpr.eval]
    split
    · rename_i hz; have h : c = 0 := eq_of_beq hz; simp [evalPoly, h]
    · simp [evalPoly, evalMono, Int.mul_one, Int.add_zero]
  | .var k   => by simp [toPoly, evalPoly, evalMono, PExpr.eval, Int.one_mul, Int.mul_one, Int.add_zero]
  | .neg a   => by simp [toPoly, evalPoly_polyNeg, evalPoly_toPoly, PExpr.eval]
  | .add a b => by simp [toPoly, evalPoly_polyMerge, evalPoly_toPoly, PExpr.eval]
  | .sub a b => by
    simp only [toPoly, evalPoly_polyMerge, evalPoly_polyNeg, evalPoly_toPoly, PExpr.eval]
    omega
  | .mul a b => by simp [toPoly, evalPoly_polyMul, evalPoly_toPoly, PExpr.eval]

theorem pexpr_eq_of_toPoly_eq (env : List Int) (e1 e2 : PExpr)
    (h : toPoly e1 = toPoly e2) : e1.eval env = e2.eval env := by
  rw [← evalPoly_toPoly env e1, h, evalPoly_toPoly env e2]

structure PQuat where
  w : PExpr
  x : PExpr
  y : PExpr
  z : PExpr

structure POct where
  e0 : PExpr
  e1 : PExpr
  e2 : PExpr
  e3 : PExpr
  e4 : PExpr
  e5 : PExpr
  e6 : PExpr
  e7 : PExpr

def pQuatAdd (a b : PQuat) : PQuat := ⟨.add a.w b.w, .add a.x b.x, .add a.y b.y, .add a.z b.z⟩
def pQuatSub (a b : PQuat) : PQuat := ⟨.sub a.w b.w, .sub a.x b.x, .sub a.y b.y, .sub a.z b.z⟩
def pQuatConj (a : PQuat) : PQuat := ⟨a.w, .neg a.x, .neg a.y, .neg a.z⟩
def pQuatMul (a b : PQuat) : PQuat where
  w := .sub (.sub (.sub (.mul a.w b.w) (.mul a.x b.x)) (.mul a.y b.y)) (.mul a.z b.z)
  x := .sub (.add (.add (.mul a.w b.x) (.mul a.x b.w)) (.mul a.y b.z)) (.mul a.z b.y)
  y := .add (.add (.sub (.mul a.w b.y) (.mul a.x b.z)) (.mul a.y b.w)) (.mul a.z b.x)
  z := .add (.sub (.add (.mul a.w b.z) (.mul a.x b.y)) (.mul a.y b.x)) (.mul a.z b.w)

def POct.hi (x : POct) : PQuat := ⟨x.e0, x.e1, x.e2, x.e3⟩
def POct.lo (x : POct) : PQuat := ⟨x.e4, x.e5, x.e6, x.e7⟩
def POct.fromQuats (a b : PQuat) : POct := ⟨a.w, a.x, a.y, a.z, b.w, b.x, b.y, b.z⟩

def pOctVar (base : Nat) : POct :=
  ⟨.var base, .var (base+1), .var (base+2), .var (base+3),
   .var (base+4), .var (base+5), .var (base+6), .var (base+7)⟩

def pOctMul (x y : POct) : POct :=
  POct.fromQuats
    (pQuatSub (pQuatMul x.hi y.hi) (pQuatMul (pQuatConj y.lo) x.lo))
    (pQuatAdd (pQuatMul y.lo x.hi) (pQuatMul x.lo (pQuatConj y.hi)))

def pOctConj (x : POct) : POct :=
  ⟨x.e0, .neg x.e1, .neg x.e2, .neg x.e3, .neg x.e4, .neg x.e5, .neg x.e6, .neg x.e7⟩

def pOctScale (n : PExpr) (x : POct) : POct :=
  ⟨.mul n x.e0, .mul n x.e1, .mul n x.e2, .mul n x.e3,
   .mul n x.e4, .mul n x.e5, .mul n x.e6, .mul n x.e7⟩

def pOctNormSq (x : POct) : PExpr :=
  .add (.add (.add (.mul x.e0 x.e0) (.mul x.e1 x.e1))
             (.add (.mul x.e2 x.e2) (.mul x.e3 x.e3)))
       (.add (.add (.mul x.e4 x.e4) (.mul x.e5 x.e5))
             (.add (.mul x.e6 x.e6) (.mul x.e7 x.e7)))

def POct.eval (env : List Int) (p : POct) : Oct :=
  ⟨p.e0.eval env, p.e1.eval env, p.e2.eval env, p.e3.eval env,
   p.e4.eval env, p.e5.eval env, p.e6.eval env, p.e7.eval env⟩

def POct.eqPoly (a b : POct) : Bool :=
  toPoly a.e0 == toPoly b.e0 && toPoly a.e1 == toPoly b.e1 &&
  toPoly a.e2 == toPoly b.e2 && toPoly a.e3 == toPoly b.e3 &&
  toPoly a.e4 == toPoly b.e4 && toPoly a.e5 == toPoly b.e5 &&
  toPoly a.e6 == toPoly b.e6 && toPoly a.e7 == toPoly b.e7

theorem oct_eq_of_eqPoly (env : List Int) (a b : POct) (h : POct.eqPoly a b = true) :
    a.eval env = b.eval env := by
  simp only [POct.eqPoly, Bool.and_eq_true, beq_iff_eq] at h
  obtain ⟨⟨⟨⟨⟨⟨⟨h0, h1⟩, h2⟩, h3⟩, h4⟩, h5⟩, h6⟩, h7⟩ := h
  exact oct_ext _ _
    (pexpr_eq_of_toPoly_eq env _ _ h0) (pexpr_eq_of_toPoly_eq env _ _ h1)
    (pexpr_eq_of_toPoly_eq env _ _ h2) (pexpr_eq_of_toPoly_eq env _ _ h3)
    (pexpr_eq_of_toPoly_eq env _ _ h4) (pexpr_eq_of_toPoly_eq env _ _ h5)
    (pexpr_eq_of_toPoly_eq env _ _ h6) (pexpr_eq_of_toPoly_eq env _ _ h7)

def octEnv2 (x y : Oct) : List Int :=
  [x.e0, x.e1, x.e2, x.e3, x.e4, x.e5, x.e6, x.e7,
   y.e0, y.e1, y.e2, y.e3, y.e4, y.e5, y.e6, y.e7]

def octEnv3 (x y z : Oct) : List Int :=
  [x.e0, x.e1, x.e2, x.e3, x.e4, x.e5, x.e6, x.e7,
   y.e0, y.e1, y.e2, y.e3, y.e4, y.e5, y.e6, y.e7,
   z.e0, z.e1, z.e2, z.e3, z.e4, z.e5, z.e6, z.e7]

def octEnvScale (n : Int) (x y : Oct) : List Int :=
  [n,
   x.e0, x.e1, x.e2, x.e3, x.e4, x.e5, x.e6, x.e7,
   y.e0, y.e1, y.e2, y.e3, y.e4, y.e5, y.e6, y.e7]

private theorem eval_pQuatMul (env : List Int) (a b : PQuat) :
    quatMul ⟨a.w.eval env, a.x.eval env, a.y.eval env, a.z.eval env⟩
            ⟨b.w.eval env, b.x.eval env, b.y.eval env, b.z.eval env⟩ =
    ⟨(pQuatMul a b).w.eval env, (pQuatMul a b).x.eval env,
     (pQuatMul a b).y.eval env, (pQuatMul a b).z.eval env⟩ := rfl

theorem eval_pOctMul (env : List Int) (a b : POct) :
    octMul (a.eval env) (b.eval env) = (pOctMul a b).eval env := rfl

theorem eval_pOctConj (env : List Int) (a : POct) :
    octConj (a.eval env) = (pOctConj a).eval env := rfl

theorem eval_pOctScale (env : List Int) (n : PExpr) (a : POct) :
    octScale (n.eval env) (a.eval env) = (pOctScale n a).eval env := rfl

theorem eval_pOctNormSq (env : List Int) (a : POct) :
    octNormSq (a.eval env) = (pOctNormSq a).eval env := by
  simp only [octNormSq, pOctNormSq, POct.eval, PExpr.eval, Int.pow_succ, Int.pow_zero, Int.one_mul]
  omega

end PolyNorm

open PolyNorm

-- ---------------------------------------------------------------------------
-- §14. Alternative laws — constructively proved from Cayley-Dickson
-- ---------------------------------------------------------------------------

/-- Left alternative law: x(xy) = (x²)y -/
theorem oct_left_alternative (x y : Oct) :
    octMul x (octMul x y) = octMul (octMul x x) y := by
  let px := pOctVar 0
  let py := pOctVar 8
  change (pOctMul px (pOctMul px py)).eval (octEnv2 x y) =
         (pOctMul (pOctMul px px) py).eval (octEnv2 x y)
  exact oct_eq_of_eqPoly (octEnv2 x y) _ _ (by decide)

/-- Right alternative law: (yx)x = y(x²) -/
theorem oct_right_alternative (x y : Oct) :
    octMul (octMul y x) x = octMul y (octMul x x) := by
  let px := pOctVar 0
  let py := pOctVar 8
  change (pOctMul (pOctMul py px) px).eval (octEnv2 x y) =
         (pOctMul py (pOctMul px px)).eval (octEnv2 x y)
  exact oct_eq_of_eqPoly (octEnv2 x y) _ _ (by decide)

-- ---------------------------------------------------------------------------
-- §15. Flexibility identity
-- ---------------------------------------------------------------------------

/-- Flexibility: x(yx) = (xy)x — constructively proved. -/
theorem oct_flexibility (x y : Oct) :
    octMul x (octMul y x) = octMul (octMul x y) x := by
  let px := pOctVar 0
  let py := pOctVar 8
  change (pOctMul px (pOctMul py px)).eval (octEnv2 x y) =
         (pOctMul (pOctMul px py) px).eval (octEnv2 x y)
  exact oct_eq_of_eqPoly (octEnv2 x y) _ _ (by decide)

-- ---------------------------------------------------------------------------
-- §16. Moufang identities (pure-kernel, zero `native_decide`)
-- ---------------------------------------------------------------------------

set_option maxHeartbeats 2000000 in
/-- Moufang identity (left): z(x(zy)) = ((zx)z)y (pure-kernel, zero `native_decide`). -/
theorem oct_moufang_left (x y z : Oct) :
    octMul z (octMul x (octMul z y)) = octMul (octMul (octMul z x) z) y := by
  ext <;> dsimp [octMul, Oct.hi, Oct.lo, Oct.fromQuats, quatMul, quatAdd, quatSub, quatConj] <;> grind

set_option maxHeartbeats 2000000 in
/-- Moufang identity (middle): (xy)(zx) = x((yz)x) (pure-kernel, zero `native_decide`). -/
theorem oct_moufang_middle (x y z : Oct) :
    octMul (octMul x y) (octMul z x) = octMul x (octMul (octMul y z) x) := by
  ext <;> dsimp [octMul, Oct.hi, Oct.lo, Oct.fromQuats, quatMul, quatAdd, quatSub, quatConj] <;> grind

-- ---------------------------------------------------------------------------
-- §17. Scalar multiplication commutes with octMul
-- ---------------------------------------------------------------------------

/-- Integer scaling commutes with octonion multiplication (left). -/
theorem oct_scalar_comm (n : Int) (x y : Oct) :
    octMul (octScale n x) y = octScale n (octMul x y) := by
  let px := pOctVar 1
  let py := pOctVar 9
  change (pOctMul (pOctScale (.var 0) px) py).eval (octEnvScale n x y) =
         (pOctScale (.var 0) (pOctMul px py)).eval (octEnvScale n x y)
  exact oct_eq_of_eqPoly (octEnvScale n x y) _ _ (by decide)

/-- Integer scaling commutes with octonion multiplication (right). -/
theorem oct_scalar_comm_right (n : Int) (x y : Oct) :
    octMul x (octScale n y) = octScale n (octMul x y) := by
  let px := pOctVar 1
  let py := pOctVar 9
  change (pOctMul px (pOctScale (.var 0) py)).eval (octEnvScale n x y) =
         (pOctScale (.var 0) (pOctMul px py)).eval (octEnvScale n x y)
  exact oct_eq_of_eqPoly (octEnvScale n x y) _ _ (by decide)

-- ---------------------------------------------------------------------------
-- §18. Conjugate laws
-- ---------------------------------------------------------------------------

/-- Conjugation is an anti-automorphism: conj(xy) = conj(y)·conj(x). -/
theorem oct_conj_antimultiplicative (x y : Oct) :
    octConj (octMul x y) = octMul (octConj y) (octConj x) := by
  let px := pOctVar 0
  let py := pOctVar 8
  change (pOctConj (pOctMul px py)).eval (octEnv2 x y) =
         (pOctMul (pOctConj py) (pOctConj px)).eval (octEnv2 x y)
  exact oct_eq_of_eqPoly (octEnv2 x y) _ _ (by decide)

/-- Double conjugation is identity. -/
theorem oct_conj_involution (x : Oct) : octConj (octConj x) = x := by
  simp only [octConj]; ext <;> simp

set_option maxHeartbeats 2000000 in
/-- Moufang identity (right): ((xy)z)y = x(y(zy)) (pure-kernel, zero `native_decide`). -/
theorem oct_moufang_right (x y z : Oct) :
    octMul (octMul (octMul x y) z) y = octMul x (octMul y (octMul z y)) := by
  simpa only [oct_conj_antimultiplicative, oct_conj_involution] using
    congrArg octConj (oct_moufang_left (octConj z) (octConj x) (octConj y))

/-- x + conj(x) = 2·e₀ component only (real part doubled). -/
theorem oct_conj_add_real (x : Oct) :
    octAdd x (octConj x) = ⟨2 * x.e0, 0, 0, 0, 0, 0, 0, 0⟩ := by
  simp only [octAdd, octConj]; ext <;> simp [Int.two_mul, Int.add_right_neg]

/-- x · conj(x) = |x|² · e₀. -/
theorem oct_mul_conj (x : Oct) :
    octMul x (octConj x) = ⟨octNormSq x, 0, 0, 0, 0, 0, 0, 0⟩ := by
  let px := pOctVar 0
  let env := octEnv2 x x
  have hn : octNormSq x = (pOctNormSq px).eval env := eval_pOctNormSq env px
  rw [hn]
  change (pOctMul px (pOctConj px)).eval env =
         (POct.mk (pOctNormSq px) (.const 0) (.const 0) (.const 0)
                  (.const 0) (.const 0) (.const 0) (.const 0)).eval env
  exact oct_eq_of_eqPoly env _ _ (by decide)

/-- conj(x) · x = |x|² · e₀. -/
theorem oct_conj_mul (x : Oct) :
    octMul (octConj x) x = ⟨octNormSq x, 0, 0, 0, 0, 0, 0, 0⟩ := by
  let px := pOctVar 0
  let env := octEnv2 x x
  have hn : octNormSq x = (pOctNormSq px).eval env := eval_pOctNormSq env px
  rw [hn]
  change (pOctMul (pOctConj px) px).eval env =
         (POct.mk (pOctNormSq px) (.const 0) (.const 0) (.const 0)
                  (.const 0) (.const 0) (.const 0) (.const 0)).eval env
  exact oct_eq_of_eqPoly env _ _ (by decide)

-- ---------------------------------------------------------------------------
-- §19. Norm multiplicativity — Degen's eight-square identity (0 axioms, 0 `native_decide`)
-- ---------------------------------------------------------------------------

set_option maxHeartbeats 2000000 in
/-- Norm multiplicativity: the octonion norm is multiplicative.
    Constructively proved via pure-kernel `grind` (0 axioms, 0 `native_decide`). -/
theorem oct_norm_multiplicative (x y : Oct) :
    octNormSq (octMul x y) = octNormSq x * octNormSq y := by
  dsimp [octNormSq, octMul, Oct.hi, Oct.lo, Oct.fromQuats, quatMul, quatAdd, quatSub, quatConj]
  grind

-- Regression test: The error found on e6 * e4 now strictly evaluates to 1
theorem oct_norm_mult_e6_e4 : octNormSq (octMul e6 e4) = 1 := by decide

-- ---------------------------------------------------------------------------
-- §20. Power laws (from alternative laws)
-- ---------------------------------------------------------------------------

/-- x(x²) = (x²)x — consequence of alternativity. -/
theorem oct_sq_comm_left (x : Oct) :
    octMul x (octMul x x) = octMul (octMul x x) x :=
  oct_left_alternative x x

-- ---------------------------------------------------------------------------
-- §21. Connection to Sounio's epistemic GEMM kernel
-- ---------------------------------------------------------------------------

theorem gemm_tiling_nonassoc_caveat :
    ∃ (A B C : Oct),
      octMul A (octMul B C) ≠ octMul (octMul A B) C :=
  ⟨e1, e2, e4, by decide⟩

theorem gemm_safe_tile_left (tile acc : Oct) :
    octMul tile (octMul tile acc) = octMul (octMul tile tile) acc := by
  exact oct_left_alternative tile acc

theorem gemm_safe_tile_right (tile acc : Oct) :
    octMul (octMul acc tile) tile = octMul acc (octMul tile tile) := by
  exact oct_right_alternative tile acc

-- ---------------------------------------------------------------------------
-- §22. Basis multiplication (Complete 49 products of imaginary units by decide)
-- ---------------------------------------------------------------------------

theorem basis_e1_e1 : octMul e1 e1 = octNeg e0 := by decide
theorem basis_e1_e2 : octMul e1 e2 = e3 := by decide
theorem basis_e1_e3 : octMul e1 e3 = octNeg e2 := by decide
theorem basis_e1_e4 : octMul e1 e4 = e5 := by decide
theorem basis_e1_e5 : octMul e1 e5 = octNeg e4 := by decide
theorem basis_e1_e6 : octMul e1 e6 = octNeg e7 := by decide
theorem basis_e1_e7 : octMul e1 e7 = e6 := by decide

theorem basis_e2_e1 : octMul e2 e1 = octNeg e3 := by decide
theorem basis_e2_e2 : octMul e2 e2 = octNeg e0 := by decide
theorem basis_e2_e3 : octMul e2 e3 = e1 := by decide
theorem basis_e2_e4 : octMul e2 e4 = e6 := by decide
theorem basis_e2_e5 : octMul e2 e5 = e7 := by decide
theorem basis_e2_e6 : octMul e2 e6 = octNeg e4 := by decide
theorem basis_e2_e7 : octMul e2 e7 = octNeg e5 := by decide

theorem basis_e3_e1 : octMul e3 e1 = e2 := by decide
theorem basis_e3_e2 : octMul e3 e2 = octNeg e1 := by decide
theorem basis_e3_e3 : octMul e3 e3 = octNeg e0 := by decide
theorem basis_e3_e4 : octMul e3 e4 = e7 := by decide
theorem basis_e3_e5 : octMul e3 e5 = octNeg e6 := by decide
theorem basis_e3_e6 : octMul e3 e6 = e5 := by decide
theorem basis_e3_e7 : octMul e3 e7 = octNeg e4 := by decide

theorem basis_e4_e1 : octMul e4 e1 = octNeg e5 := by decide
theorem basis_e4_e2 : octMul e4 e2 = octNeg e6 := by decide
theorem basis_e4_e3 : octMul e4 e3 = octNeg e7 := by decide
theorem basis_e4_e4 : octMul e4 e4 = octNeg e0 := by decide
theorem basis_e4_e5 : octMul e4 e5 = e1 := by decide
theorem basis_e4_e6 : octMul e4 e6 = e2 := by decide
theorem basis_e4_e7 : octMul e4 e7 = e3 := by decide

theorem basis_e5_e1 : octMul e5 e1 = e4 := by decide
theorem basis_e5_e2 : octMul e5 e2 = octNeg e7 := by decide
theorem basis_e5_e3 : octMul e5 e3 = e6 := by decide
theorem basis_e5_e4 : octMul e5 e4 = octNeg e1 := by decide
theorem basis_e5_e5 : octMul e5 e5 = octNeg e0 := by decide
theorem basis_e5_e6 : octMul e5 e6 = octNeg e3 := by decide
theorem basis_e5_e7 : octMul e5 e7 = e2 := by decide

theorem basis_e6_e1 : octMul e6 e1 = e7 := by decide
theorem basis_e6_e2 : octMul e6 e2 = e4 := by decide
theorem basis_e6_e3 : octMul e6 e3 = octNeg e5 := by decide
theorem basis_e6_e4 : octMul e6 e4 = octNeg e2 := by decide
theorem basis_e6_e5 : octMul e6 e5 = e3 := by decide
theorem basis_e6_e6 : octMul e6 e6 = octNeg e0 := by decide
theorem basis_e6_e7 : octMul e6 e7 = octNeg e1 := by decide

theorem basis_e7_e1 : octMul e7 e1 = octNeg e6 := by decide
theorem basis_e7_e2 : octMul e7 e2 = e5 := by decide
theorem basis_e7_e3 : octMul e7 e3 = e4 := by decide
theorem basis_e7_e4 : octMul e7 e4 = octNeg e3 := by decide
theorem basis_e7_e5 : octMul e7 e5 = octNeg e2 := by decide
theorem basis_e7_e6 : octMul e7 e6 = e1 := by decide
theorem basis_e7_e7 : octMul e7 e7 = octNeg e0 := by decide

-- e₀ identity theorems
theorem basis_e0_left  (x : Oct) : octMul e0 x = x := oct_one_mul x
theorem basis_e0_right (x : Oct) : octMul x e0 = x := oct_mul_one x

-- ---------------------------------------------------------------------------
-- §23. Norm of basis elements
-- ---------------------------------------------------------------------------

theorem basis_norm_e0 : octNormSq e0 = 1 := by decide
theorem basis_norm_e1 : octNormSq e1 = 1 := by decide
theorem basis_norm_e2 : octNormSq e2 = 1 := by decide
theorem basis_norm_e3 : octNormSq e3 = 1 := by decide
theorem basis_norm_e4 : octNormSq e4 = 1 := by decide
theorem basis_norm_e5 : octNormSq e5 = 1 := by decide
theorem basis_norm_e6 : octNormSq e6 = 1 := by decide
theorem basis_norm_e7 : octNormSq e7 = 1 := by decide

def octMulExpanded (x y : Oct) : Oct where
  e0 := x.e0*y.e0 - x.e1*y.e1 - x.e2*y.e2 - x.e3*y.e3 - x.e4*y.e4 - x.e5*y.e5 - x.e6*y.e6 - x.e7*y.e7
  e1 := x.e0*y.e1 + x.e1*y.e0 + x.e2*y.e3 - x.e3*y.e2 + x.e4*y.e5 - x.e5*y.e4 - x.e6*y.e7 + x.e7*y.e6
  e2 := x.e0*y.e2 - x.e1*y.e3 + x.e2*y.e0 + x.e3*y.e1 + x.e4*y.e6 + x.e5*y.e7 - x.e6*y.e4 - x.e7*y.e5
  e3 := x.e0*y.e3 + x.e1*y.e2 - x.e2*y.e1 + x.e3*y.e0 + x.e4*y.e7 - x.e5*y.e6 + x.e6*y.e5 - x.e7*y.e4
  e4 := x.e0*y.e4 - x.e1*y.e5 - x.e2*y.e6 - x.e3*y.e7 + x.e4*y.e0 + x.e5*y.e1 + x.e6*y.e2 + x.e7*y.e3
  e5 := x.e0*y.e5 + x.e1*y.e4 - x.e2*y.e7 + x.e3*y.e6 - x.e4*y.e1 + x.e5*y.e0 - x.e6*y.e3 + x.e7*y.e2
  e6 := x.e0*y.e6 + x.e1*y.e7 + x.e2*y.e4 - x.e3*y.e5 - x.e4*y.e2 + x.e5*y.e3 + x.e6*y.e0 - x.e7*y.e1
  e7 := x.e0*y.e7 - x.e1*y.e6 + x.e2*y.e5 + x.e3*y.e4 - x.e4*y.e3 - x.e5*y.e2 + x.e6*y.e1 + x.e7*y.e0

/-- Algebraic 64-term component expansion theorem derived from the sole Cayley-Dickson definition. -/
theorem octMul_expand (i j : Fin 8) :
    octMul ([e0, e1, e2, e3, e4, e5, e6, e7].get i) ([e0, e1, e2, e3, e4, e5, e6, e7].get j) =
    octMulExpanded ([e0, e1, e2, e3, e4, e5, e6, e7].get i) ([e0, e1, e2, e3, e4, e5, e6, e7].get j) := by
  revert i j
  decide

-- ---------------------------------------------------------------------------
-- §24. Division-algebra property, associator, and Artin 2D subalgebra
-- ---------------------------------------------------------------------------

/-- Octonions have no zero divisors (normed division algebra property). -/
theorem oct_no_zero_divisors (x y : Oct)
    (hx : octNormSq x ≠ 0) (hy : octNormSq y ≠ 0) :
    octNormSq (octMul x y) ≠ 0 := by
  rw [oct_norm_multiplicative]
  exact Int.mul_ne_zero hx hy

/-- Exact octonion associator `(a * b) * c - a * (b * c)`. -/
def octAssoc (a b c : Oct) : Oct :=
  octSub (octMul (octMul a b) c) (octMul a (octMul b c))

/-- Exact squared Euclidean norm of the octonion associator. -/
def octAssocSq (a b c : Oct) : Int :=
  octNormSq (octAssoc a b c)

/-- Embedding of the 2D complex subalgebra `span(e₀, e₁)` into `𝕆`. -/
def octEmbed2D (u v : Int) : Oct :=
  ⟨u, v, 0, 0, 0, 0, 0, 0⟩

private def pOct2D (i0 i1 : Nat) : POct :=
  ⟨.var i0, .var i1, .const 0, .const 0, .const 0, .const 0, .const 0, .const 0⟩

/-- Artin 2D associativity: any three elements in `span(e₀, e₁)` associate identically. -/
theorem artin_2d_associative (a0 a1 b0 b1 c0 c1 : Int) :
    octMul (octMul (octEmbed2D a0 a1) (octEmbed2D b0 b1)) (octEmbed2D c0 c1) =
    octMul (octEmbed2D a0 a1) (octMul (octEmbed2D b0 b1) (octEmbed2D c0 c1)) := by
  let env : List Int := [a0, a1, b0, b1, c0, c1]
  let pa := pOct2D 0 1
  let pb := pOct2D 2 3
  let pc := pOct2D 4 5
  change (pOctMul (pOctMul pa pb) pc).eval env = (pOctMul pa (pOctMul pb pc)).eval env
  exact oct_eq_of_eqPoly env _ _ (by decide)

/-- Artin 2D negative control: squared associator norm vanishes identically on `span(e₀, e₁)`. -/
theorem artin_2d_associator_zero (a0 a1 b0 b1 c0 c1 : Int) :
    octAssocSq (octEmbed2D a0 a1) (octEmbed2D b0 b1) (octEmbed2D c0 c1) = 0 := by
  unfold octAssocSq octAssoc
  rw [artin_2d_associative]
  simp only [octSub, octAdd, octNeg, octNormSq]
  have hzero (z : Int) : z + -z = 0 := Int.add_right_neg z
  simp [hzero]

-- ---------------------------------------------------------------------------
-- §25. 16D Cayley-Dickson Sedenions & Moreno zero-divisor norm collapse
-- ---------------------------------------------------------------------------

/-- A 16D sedenion built by Cayley-Dickson doubling over `𝕆`: `𝕊 = 𝕆 ⊕ 𝕆ℓ`. -/
structure Sed where
  hi : Oct
  lo : Oct
  deriving DecidableEq, Repr

/-- Euclidean squared norm on 16D sedenions. -/
def sedNormSq (s : Sed) : Int :=
  octNormSq s.hi + octNormSq s.lo

/-- Cayley-Dickson sedenion multiplication: `(a, b)(c, d) = (ac - conj(d)b, da + b·conj(c))`. -/
def sedMul (x y : Sed) : Sed :=
  ⟨octSub (octMul x.hi y.hi) (octMul (octConj y.lo) x.lo),
   octAdd (octMul y.lo x.hi) (octMul x.lo (octConj y.hi))⟩

/-- Zero sedenion. -/
def sedZero : Sed :=
  ⟨⟨0, 0, 0, 0, 0, 0, 0, 0⟩, ⟨0, 0, 0, 0, 0, 0, 0, 0⟩⟩

/-- Moreno zero-divisor factor `u = e₃ + e₁₀`. -/
def morenoU : Sed := ⟨e3, e2⟩

/-- Moreno zero-divisor factor `v = e₆ - e₁₅`. -/
def morenoV : Sed := ⟨e6, octNeg e7⟩

/-- In 16D Cayley-Dickson sedenions, norm multiplicativity fails catastrophically:
    `‖e₃ + e₁₀‖² = 2`, `‖e₆ - e₁₅‖² = 2`, yet `(e₃ + e₁₀)(e₆ - e₁₅) = 0`. -/
theorem sedenion_moreno_zero_divisor :
    sedNormSq morenoU = 2 ∧
    sedNormSq morenoV = 2 ∧
    sedMul morenoU morenoV = sedZero ∧
    sedNormSq (sedMul morenoU morenoV) = 0 := by
  decide

-- ---------------------------------------------------------------------------
-- §26. Overflow-free 64-bit bound for Layer-3 Sporos (`octonion_assoc_verify.spb`)
-- ---------------------------------------------------------------------------

/-- Componentwise bound `∀ k ∈ {0..7}, -B ≤ x_k ≤ B`. -/
def OctBounded (B : Int) (x : Oct) : Prop :=
  (-B ≤ x.e0 ∧ x.e0 ≤ B) ∧ (-B ≤ x.e1 ∧ x.e1 ≤ B) ∧
  (-B ≤ x.e2 ∧ x.e2 ≤ B) ∧ (-B ≤ x.e3 ∧ x.e3 ≤ B) ∧
  (-B ≤ x.e4 ∧ x.e4 ≤ B) ∧ (-B ≤ x.e5 ∧ x.e5 ≤ B) ∧
  (-B ≤ x.e6 ∧ x.e6 ≤ B) ∧ (-B ≤ x.e7 ∧ x.e7 ≤ B)

instance (B : Int) (x : Oct) : Decidable (OctBounded B x) := by
  unfold OctBounded
  infer_instance

private theorem abs_mul_bound {a b M N : Int} (hM : 0 ≤ M) (hN : 0 ≤ N)
    (ha : -M ≤ a ∧ a ≤ M) (hb : -N ≤ b ∧ b ≤ N) :
    -(M * N) ≤ a * b ∧ a * b ≤ M * N := by
  have hMN : 0 ≤ M * N := Int.mul_nonneg hM hN
  cases Int.le_total 0 a with
  | inl ha0 =>
    cases Int.le_total 0 b with
    | inl hb0 =>
      have h1 : a * b ≤ M * b := Int.mul_le_mul_of_nonneg_right ha.2 hb0
      have h2 : M * b ≤ M * N := Int.mul_le_mul_of_nonneg_left hb.2 hM
      have h0 : 0 ≤ a * b := Int.mul_nonneg ha0 hb0
      exact ⟨by omega, by omega⟩
    | inr hb0 =>
      have hnb : 0 ≤ -b := by omega
      have h1 : a * (-b) ≤ M * (-b) := Int.mul_le_mul_of_nonneg_right ha.2 hnb
      have h2 : M * (-b) ≤ M * N := Int.mul_le_mul_of_nonneg_left (by omega) hM
      have h0 : 0 ≤ a * (-b) := Int.mul_nonneg ha0 hnb
      have heq : a * (-b) = -(a * b) := Int.mul_neg a b
      rw [heq] at h0 h1
      exact ⟨by omega, by omega⟩
  | inr ha0 =>
    have hna : 0 ≤ -a := by omega
    cases Int.le_total 0 b with
    | inl hb0 =>
      have h1 : (-a) * b ≤ M * b := Int.mul_le_mul_of_nonneg_right (by omega) hb0
      have h2 : M * b ≤ M * N := Int.mul_le_mul_of_nonneg_left hb.2 hM
      have h0 : 0 ≤ (-a) * b := Int.mul_nonneg hna hb0
      have heq : (-a) * b = -(a * b) := Int.neg_mul a b
      rw [heq] at h0 h1
      exact ⟨by omega, by omega⟩
    | inr hb0 =>
      have hnb : 0 ≤ -b := by omega
      have h1 : (-a) * (-b) ≤ M * (-b) := Int.mul_le_mul_of_nonneg_right (by omega) hnb
      have h2 : M * (-b) ≤ M * N := Int.mul_le_mul_of_nonneg_left (by omega) hM
      have h0 : 0 ≤ (-a) * (-b) := Int.mul_nonneg hna hnb
      have heq : (-a) * (-b) = a * b := by rw [Int.neg_mul, Int.mul_neg, Int.neg_neg]
      rw [heq] at h0 h1
      exact ⟨by omega, by omega⟩

private theorem sq_bound_of_abs {d B : Int} (hB : 0 ≤ B) (hd : -B ≤ d ∧ d ≤ B) :
    0 ≤ d ^ 2 ∧ d ^ 2 ≤ B * B := by
  have hsq : d ^ 2 = d * d := by rw [Int.pow_succ, Int.pow_succ, Int.pow_zero, Int.one_mul]
  rw [hsq]
  have hub := (abs_mul_bound hB hB hd hd).2
  cases Int.le_total 0 d with
  | inl h0 => exact ⟨Int.mul_nonneg h0 h0, hub⟩
  | inr h0 =>
    have hn : 0 ≤ -d := by omega
    have hnn : 0 ≤ (-d) * (-d) := Int.mul_nonneg hn hn
    have heq : (-d) * (-d) = d * d := by rw [Int.neg_mul, Int.mul_neg, Int.neg_neg]
    rw [heq] at hnn
    exact ⟨hnn, hub⟩

theorem octMul_bounded {M N : Int} (hM : 0 ≤ M) (hN : 0 ≤ N)
    {x y : Oct} (hx : OctBounded M x) (hy : OctBounded N y) :
    OctBounded (8 * (M * N)) (octMul x y) := by
  rcases hx with ⟨hx0, hx1, hx2, hx3, hx4, hx5, hx6, hx7⟩
  rcases hy with ⟨hy0, hy1, hy2, hy3, hy4, hy5, hy6, hy7⟩
  have p00 := abs_mul_bound hM hN hx0 hy0; have p01 := abs_mul_bound hM hN hx0 hy1
  have p02 := abs_mul_bound hM hN hx0 hy2; have p03 := abs_mul_bound hM hN hx0 hy3
  have p04 := abs_mul_bound hM hN hx0 hy4; have p05 := abs_mul_bound hM hN hx0 hy5
  have p06 := abs_mul_bound hM hN hx0 hy6; have p07 := abs_mul_bound hM hN hx0 hy7
  have p10 := abs_mul_bound hM hN hx1 hy0; have p11 := abs_mul_bound hM hN hx1 hy1
  have p12 := abs_mul_bound hM hN hx1 hy2; have p13 := abs_mul_bound hM hN hx1 hy3
  have p14 := abs_mul_bound hM hN hx1 hy4; have p15 := abs_mul_bound hM hN hx1 hy5
  have p16 := abs_mul_bound hM hN hx1 hy6; have p17 := abs_mul_bound hM hN hx1 hy7
  have p20 := abs_mul_bound hM hN hx2 hy0; have p21 := abs_mul_bound hM hN hx2 hy1
  have p22 := abs_mul_bound hM hN hx2 hy2; have p23 := abs_mul_bound hM hN hx2 hy3
  have p24 := abs_mul_bound hM hN hx2 hy4; have p25 := abs_mul_bound hM hN hx2 hy5
  have p26 := abs_mul_bound hM hN hx2 hy6; have p27 := abs_mul_bound hM hN hx2 hy7
  have p30 := abs_mul_bound hM hN hx3 hy0; have p31 := abs_mul_bound hM hN hx3 hy1
  have p32 := abs_mul_bound hM hN hx3 hy2; have p33 := abs_mul_bound hM hN hx3 hy3
  have p34 := abs_mul_bound hM hN hx3 hy4; have p35 := abs_mul_bound hM hN hx3 hy5
  have p36 := abs_mul_bound hM hN hx3 hy6; have p37 := abs_mul_bound hM hN hx3 hy7
  have p40 := abs_mul_bound hM hN hx4 hy0; have p41 := abs_mul_bound hM hN hx4 hy1
  have p42 := abs_mul_bound hM hN hx4 hy2; have p43 := abs_mul_bound hM hN hx4 hy3
  have p44 := abs_mul_bound hM hN hx4 hy4; have p45 := abs_mul_bound hM hN hx4 hy5
  have p46 := abs_mul_bound hM hN hx4 hy6; have p47 := abs_mul_bound hM hN hx4 hy7
  have p50 := abs_mul_bound hM hN hx5 hy0; have p51 := abs_mul_bound hM hN hx5 hy1
  have p52 := abs_mul_bound hM hN hx5 hy2; have p53 := abs_mul_bound hM hN hx5 hy3
  have p54 := abs_mul_bound hM hN hx5 hy4; have p55 := abs_mul_bound hM hN hx5 hy5
  have p56 := abs_mul_bound hM hN hx5 hy6; have p57 := abs_mul_bound hM hN hx5 hy7
  have p60 := abs_mul_bound hM hN hx6 hy0; have p61 := abs_mul_bound hM hN hx6 hy1
  have p62 := abs_mul_bound hM hN hx6 hy2; have p63 := abs_mul_bound hM hN hx6 hy3
  have p64 := abs_mul_bound hM hN hx6 hy4; have p65 := abs_mul_bound hM hN hx6 hy5
  have p66 := abs_mul_bound hM hN hx6 hy6; have p67 := abs_mul_bound hM hN hx6 hy7
  have p70 := abs_mul_bound hM hN hx7 hy0; have p71 := abs_mul_bound hM hN hx7 hy1
  have p72 := abs_mul_bound hM hN hx7 hy2; have p73 := abs_mul_bound hM hN hx7 hy3
  have p74 := abs_mul_bound hM hN hx7 hy4; have p75 := abs_mul_bound hM hN hx7 hy5
  have p76 := abs_mul_bound hM hN hx7 hy6; have p77 := abs_mul_bound hM hN hx7 hy7
  simp only [OctBounded, octMul, Oct.hi, Oct.lo, Oct.fromQuats, quatMul, quatAdd, quatSub, quatConj,
             Int.neg_mul, Int.mul_neg,
             Int.mul_comm y.e4, Int.mul_comm y.e5, Int.mul_comm y.e6, Int.mul_comm y.e7]
  refine ⟨⟨?_, ?_⟩, ⟨?_, ?_⟩, ⟨?_, ?_⟩, ⟨?_, ?_⟩, ⟨?_, ?_⟩, ⟨?_, ?_⟩, ⟨?_, ?_⟩, ⟨?_, ?_⟩⟩
  all_goals omega

/-- Discharges `octonion_assoc_verify.spb`'s `|v_k| ≤ 120` guard for signed 64-bit arithmetic:
    `0 ≤ ‖(ab)c - a(bc)‖² ≤ 8 * (2 * 8^2 * 120^3)^2 = 391,378,894,848,000,000 < 2^63 - 1`. -/
theorem sporos_oct_assoc_no_i64_overflow {a b c : Oct}
    (ha : OctBounded 120 a) (hb : OctBounded 120 b) (hc : OctBounded 120 c) :
    0 ≤ octAssocSq a b c ∧
    octAssocSq a b c ≤ 391378894848000000 ∧
    octAssocSq a b c < 9223372036854775807 := by
  have hab : OctBounded 115200 (octMul a b) := by
    have h := octMul_bounded (by omega) (by omega) ha hb
    simpa using h
  have hl : OctBounded 110592000 (octMul (octMul a b) c) := by
    have h := octMul_bounded (by omega) (by omega) hab hc
    simpa using h
  have hbc : OctBounded 115200 (octMul b c) := by
    have h := octMul_bounded (by omega) (by omega) hb hc
    simpa using h
  have hr : OctBounded 110592000 (octMul a (octMul b c)) := by
    have h := octMul_bounded (by omega) (by omega) ha hbc
    simpa using h
  rcases hl with ⟨hl0, hl1, hl2, hl3, hl4, hl5, hl6, hl7⟩
  rcases hr with ⟨hr0, hr1, hr2, hr3, hr4, hr5, hr6, hr7⟩
  have s0 := sq_bound_of_abs (d := (octMul (octMul a b) c).e0 - (octMul a (octMul b c)).e0) (B := 221184000) (by omega) ⟨by omega, by omega⟩
  have s1 := sq_bound_of_abs (d := (octMul (octMul a b) c).e1 - (octMul a (octMul b c)).e1) (B := 221184000) (by omega) ⟨by omega, by omega⟩
  have s2 := sq_bound_of_abs (d := (octMul (octMul a b) c).e2 - (octMul a (octMul b c)).e2) (B := 221184000) (by omega) ⟨by omega, by omega⟩
  have s3 := sq_bound_of_abs (d := (octMul (octMul a b) c).e3 - (octMul a (octMul b c)).e3) (B := 221184000) (by omega) ⟨by omega, by omega⟩
  have s4 := sq_bound_of_abs (d := (octMul (octMul a b) c).e4 - (octMul a (octMul b c)).e4) (B := 221184000) (by omega) ⟨by omega, by omega⟩
  have s5 := sq_bound_of_abs (d := (octMul (octMul a b) c).e5 - (octMul a (octMul b c)).e5) (B := 221184000) (by omega) ⟨by omega, by omega⟩
  have s6 := sq_bound_of_abs (d := (octMul (octMul a b) c).e6 - (octMul a (octMul b c)).e6) (B := 221184000) (by omega) ⟨by omega, by omega⟩
  have s7 := sq_bound_of_abs (d := (octMul (octMul a b) c).e7 - (octMul a (octMul b c)).e7) (B := 221184000) (by omega) ⟨by omega, by omega⟩
  simp only [octAssocSq, octAssoc, octNormSq, octSub, octAdd, octNeg, ← Int.sub_eq_add_neg]
  exact ⟨by omega, by omega, by omega⟩

-- ---------------------------------------------------------------------------
-- §27. Real held-out human brainwave triad (`Study 606`, PhysioNet EEGMMIDB)
-- ---------------------------------------------------------------------------

/-- Real held-out eyes-closed peak alpha octonion sample `A` (`enc - 120` from `CERT_ALPHA`). -/
def study606HumanA : Oct := ⟨45, 45, 65, 17, 111, -92, -120, -95⟩
/-- Real held-out eyes-closed peak alpha octonion sample `B` (`enc - 120` from `CERT_ALPHA`). -/
def study606HumanB : Oct := ⟨-79, -95, -63, -115, -60, 71, 41, 66⟩
/-- Real held-out eyes-closed peak alpha octonion sample `C` (`enc - 120` from `CERT_ALPHA`). -/
def study606HumanC : Oct := ⟨44, 57, 51, 14, 103, 117, 88, 101⟩

/-- Lean 4 kernel witness verifying the real held-out human `Study 606` cortical alpha
    triad is within the overflow-free `±120` box and has exact squared associator
    `70,474,646,011,992 > 1,129,716,947,777` (62.4x above squared noise + LSB bound). -/
theorem study606_human_alpha_triad_verified :
    OctBounded 120 study606HumanA ∧
    OctBounded 120 study606HumanB ∧
    OctBounded 120 study606HumanC ∧
    octAssocSq study606HumanA study606HumanB study606HumanC = 70474646011992 ∧
    1129716947777 < octAssocSq study606HumanA study606HumanB study606HumanC := by
  decide

-- ---------------------------------------------------------------------------
-- §28. Artin-Moufang AR(2) nonlinear persistence vanishing (exact over ℤ)
-- ---------------------------------------------------------------------------

/-- Zero octonion. -/
def octZero : Oct := ⟨0, 0, 0, 0, 0, 0, 0, 0⟩

private def pOctAdd (a b : POct) : POct :=
  ⟨.add a.e0 b.e0, .add a.e1 b.e1, .add a.e2 b.e2, .add a.e3 b.e3,
   .add a.e4 b.e4, .add a.e5 b.e5, .add a.e6 b.e6, .add a.e7 b.e7⟩

private def pOctNeg (a : POct) : POct :=
  ⟨.neg a.e0, .neg a.e1, .neg a.e2, .neg a.e3,
   .neg a.e4, .neg a.e5, .neg a.e6, .neg a.e7⟩

private def pOctSub (a b : POct) : POct :=
  pOctAdd a (pOctNeg b)

private def pOctAssoc (a b c : POct) : POct :=
  pOctSub (pOctMul (pOctMul a b) c) (pOctMul a (pOctMul b c))

private theorem oct_eq_real_sub_conj (u : Oct) :
    u = octSub (octScale (2 * u.e0) e0) (octConj u) := by
  simp only [octSub, octAdd, octScale, octNeg, octConj, e0]
  ext <;> dsimp <;> omega

private theorem oct_mul_neg_r (a b : Oct) :
    octMul a (octNeg b) = octNeg (octMul a b) := by
  dsimp [octNeg, octMul, Oct.hi, Oct.lo, Oct.fromQuats, quatMul, quatAdd, quatSub, quatConj]
  ext <;> simp only [Int.mul_neg, Int.neg_mul] <;> omega

private theorem oct_mul_sub_r (a b c : Oct) :
    octMul a (octSub b c) = octSub (octMul a b) (octMul a c) := by
  unfold octSub
  rw [oct_mul_add_left, oct_mul_neg_r]

private theorem oct_mul_neg_l (a b : Oct) :
    octMul (octNeg a) b = octNeg (octMul a b) := by
  dsimp [octNeg, octMul, Oct.hi, Oct.lo, Oct.fromQuats, quatMul, quatAdd, quatSub, quatConj]
  ext <;> simp only [Int.mul_neg, Int.neg_mul] <;> omega

private theorem oct_mul_sub_l (a b c : Oct) :
    octMul (octSub a b) c = octSub (octMul a c) (octMul b c) := by
  unfold octSub
  rw [oct_mul_add_right, oct_mul_neg_l]

private theorem oct_mul_conj_left_cancel (y w : Oct) :
    octMul y (octMul (octConj y) w) = octScale (octNormSq y) w := by
  have h := oct_left_alternative y w
  have hsub : octConj y = octSub (octScale (2 * y.e0) e0) y := by
    simp only [octSub, octAdd, octScale, octNeg, octConj, e0]
    ext <;> dsimp <;> omega
  have hy2 : octMul y y = octSub (octScale (2 * y.e0) y) ⟨octNormSq y, 0, 0, 0, 0, 0, 0, 0⟩ := by
    have hmul : octMul y (octConj y) = octSub (octScale (2 * y.e0) y) (octMul y y) := by
      rw [hsub, oct_mul_sub_r, oct_scalar_comm_right, oct_mul_one]
    rw [oct_mul_conj] at hmul
    have := congrArg (fun t => octAdd t (octMul y y)) hmul
    simp only [octSub, octAdd, octNeg] at this ⊢
    ext
    · have h0 := congrArg Oct.e0 this; dsimp at h0 ⊢; omega
    · have h1 := congrArg Oct.e1 this; dsimp at h1 ⊢; omega
    · have h2 := congrArg Oct.e2 this; dsimp at h2 ⊢; omega
    · have h3 := congrArg Oct.e3 this; dsimp at h3 ⊢; omega
    · have h4 := congrArg Oct.e4 this; dsimp at h4 ⊢; omega
    · have h5 := congrArg Oct.e5 this; dsimp at h5 ⊢; omega
    · have h6 := congrArg Oct.e6 this; dsimp at h6 ⊢; omega
    · have h7 := congrArg Oct.e7 this; dsimp at h7 ⊢; omega
  have hre : octMul ⟨octNormSq y, 0, 0, 0, 0, 0, 0, 0⟩ w = octScale (octNormSq y) w := by
    have heq : (⟨octNormSq y, 0, 0, 0, 0, 0, 0, 0⟩ : Oct) = octScale (octNormSq y) e0 := by
      simp [octScale, e0]
    rw [heq, oct_scalar_comm, oct_one_mul]
  have hsubl : octMul (octSub (octScale (2 * y.e0) y) ⟨octNormSq y, 0, 0, 0, 0, 0, 0, 0⟩) w =
      octSub (octScale (2 * y.e0) (octMul y w)) (octScale (octNormSq y) w) := by
    rw [oct_mul_sub_l, oct_scalar_comm, hre]
  calc octMul y (octMul (octConj y) w)
      = octMul y (octMul (octSub (octScale (2 * y.e0) e0) y) w) := by rw [hsub]
    _ = octMul y (octSub (octScale (2 * y.e0) w) (octMul y w)) := by
          have hs : octMul (octSub (octScale (2 * y.e0) e0) y) w =
              octSub (octScale (2 * y.e0) w) (octMul y w) := by
            rw [oct_mul_sub_l, oct_scalar_comm, oct_one_mul]
          rw [hs]
    _ = octSub (octScale (2 * y.e0) (octMul y w)) (octMul y (octMul y w)) := by
          rw [oct_mul_sub_r, oct_scalar_comm_right]
    _ = octSub (octScale (2 * y.e0) (octMul y w)) (octMul (octMul y y) w) := by rw [h]
    _ = octSub (octScale (2 * y.e0) (octMul y w))
               (octSub (octScale (2 * y.e0) (octMul y w)) (octScale (octNormSq y) w)) := by
          rw [hy2, hsubl]
    _ = octScale (octNormSq y) w := by
          simp only [octSub, octAdd, octNeg, octScale]
          ext <;> dsimp <;> omega

private theorem oct_assoc_add_right (a b c d : Oct) :
    octAssoc a b (octAdd c d) = octAdd (octAssoc a b c) (octAssoc a b d) := by
  unfold octAssoc
  rw [oct_mul_add_left, oct_mul_add_left, oct_mul_add_left]
  simp only [octSub, octAdd, octNeg]
  ext <;> dsimp <;> omega

private theorem oct_assoc_scale_right (a b c : Oct) (s : Int) :
    octAssoc a b (octScale s c) = octScale s (octAssoc a b c) := by
  unfold octAssoc
  rw [oct_scalar_comm_right, oct_scalar_comm_right, oct_scalar_comm_right]
  simp only [octSub, octAdd, octNeg, octScale]
  ext <;> simp only [Int.mul_add, Int.mul_neg]

private theorem oct_assoc_zero_of_eq {a b c : Oct}
    (h : octMul (octMul a b) c = octMul a (octMul b c)) :
    octAssoc a b c = octZero := by
  unfold octAssoc
  rw [h]
  simp only [octSub, octAdd, octNeg, octZero]
  have hzero (z : Int) : z + -z = 0 := Int.add_right_neg z
  simp [hzero]

/-- Artin-Moufang AR(2) product vanishing: `[x, y, x*y] = 0` for all `x, y ∈ 𝕆`,
    proved constructively via the quadratic identity `u = 2·Re(u)·e₀ - conj(u)`. -/
theorem oct_assoc_xy_zero (x y : Oct) :
    octAssoc x y (octMul x y) = octZero := by
  apply oct_assoc_zero_of_eq
  let u := octMul x y
  have hu : u = octSub (octScale (2 * u.e0) e0) (octConj u) := oct_eq_real_sub_conj u
  have hnorm_sc : octMul x (octScale (octNormSq y) (octConj x)) =
      ⟨octNormSq x * octNormSq y, 0, 0, 0, 0, 0, 0, 0⟩ := by
    rw [oct_scalar_comm_right, oct_mul_conj]
    simp only [octScale]
    ext <;> simp [Int.mul_comm]
  have hlhs : octMul u u =
      octSub (octScale (2 * u.e0) u) ⟨octNormSq x * octNormSq y, 0, 0, 0, 0, 0, 0, 0⟩ := by
    calc octMul u u
        = octMul u (octSub (octScale (2 * u.e0) e0) (octConj u)) := by rw [← hu]
      _ = octSub (octMul u (octScale (2 * u.e0) e0)) (octMul u (octConj u)) := oct_mul_sub_r _ _ _
      _ = octSub (octScale (2 * u.e0) u) ⟨octNormSq u, 0, 0, 0, 0, 0, 0, 0⟩ := by
            rw [oct_scalar_comm_right, oct_mul_one, oct_mul_conj]
      _ = octSub (octScale (2 * u.e0) u) ⟨octNormSq x * octNormSq y, 0, 0, 0, 0, 0, 0, 0⟩ := by
            rw [oct_norm_multiplicative]
  have hrhs : octMul x (octMul y u) =
      octSub (octScale (2 * u.e0) u) ⟨octNormSq x * octNormSq y, 0, 0, 0, 0, 0, 0, 0⟩ := by
    calc octMul x (octMul y u)
        = octMul x (octMul y (octSub (octScale (2 * u.e0) e0) (octConj u))) := by rw [← hu]
      _ = octMul x (octSub (octMul y (octScale (2 * u.e0) e0)) (octMul y (octConj u))) := by
            rw [oct_mul_sub_r]
      _ = octMul x (octSub (octScale (2 * u.e0) y) (octMul y (octMul (octConj y) (octConj x)))) := by
            rw [oct_scalar_comm_right, oct_mul_one, oct_conj_antimultiplicative]
      _ = octMul x (octSub (octScale (2 * u.e0) y) (octScale (octNormSq y) (octConj x))) := by
            rw [oct_mul_conj_left_cancel]
      _ = octSub (octMul x (octScale (2 * u.e0) y)) (octMul x (octScale (octNormSq y) (octConj x))) :=
            oct_mul_sub_r _ _ _
      _ = octSub (octScale (2 * u.e0) u) ⟨octNormSq x * octNormSq y, 0, 0, 0, 0, 0, 0, 0⟩ := by
            rw [oct_scalar_comm_right, hnorm_sc]
  exact hlhs.trans hrhs.symm

/-- Any octonion `z = α·x + β·y + γ·(x·y)` in the nonlinear AR(2) persistence span
    has identically vanishing associator with `(x, y)`. -/
theorem oct_ar2_nonlinear_persistence_associator_zero (α β γ : Int) (x y : Oct) :
    octAssocSq x y (octAdd (octAdd (octScale α x) (octScale β y)) (octScale γ (octMul x y))) = 0 := by
  have hx : octAssoc x y x = octZero := oct_assoc_zero_of_eq (oct_flexibility x y).symm
  have hy : octAssoc x y y = octZero := oct_assoc_zero_of_eq (oct_right_alternative y x)
  have hxy : octAssoc x y (octMul x y) = octZero := oct_assoc_xy_zero x y
  have htot : octAssoc x y (octAdd (octAdd (octScale α x) (octScale β y)) (octScale γ (octMul x y))) = octZero := by
    rw [oct_assoc_add_right, oct_assoc_add_right,
        oct_assoc_scale_right, oct_assoc_scale_right, oct_assoc_scale_right,
        hx, hy, hxy]
    simp [octAdd, octScale, octZero]
  unfold octAssocSq
  rw [htot]
  decide

-- ---------------------------------------------------------------------------
-- §29. Detailed-balance arrow-of-time oddness & pair cancellation
-- ---------------------------------------------------------------------------

/-- Reversing temporal order strictly negates the 8D octonion associator:
    `[z, y, x] = -[x, y, z]`. -/
theorem oct_assoc_time_reversal_odd (x y z : Oct) :
    octAssoc z y x = octNeg (octAssoc x y z) := by
  let px := pOctVar 0
  let py := pOctVar 8
  let pz := pOctVar 16
  change (pOctAssoc pz py px).eval (octEnv3 x y z) =
         (pOctNeg (pOctAssoc px py pz)).eval (octEnv3 x y z)
  exact oct_eq_of_eqPoly (octEnv3 x y z) _ _ (by decide)

/-- Any time-reversible forward/backward pair `(x, y, z)` + `(z, y, x)` cancels
    identically to zero — non-zero mean associator requires broken detailed balance. -/
theorem oct_detailed_balance_pair_cancel (x y z : Oct) :
    octAdd (octAssoc x y z) (octAssoc z y x) = octZero := by
  rw [oct_assoc_time_reversal_odd x y z]
  simp only [octAdd, octNeg, octZero]
  have hzero (w : Int) : w + -w = 0 := Int.add_right_neg w
  simp [hzero]

/-- While the associator vector is odd under time reversal, its squared Euclidean
    energy is strictly invariant: `‖[z, y, x]‖² = ‖[x, y, z]‖²`. -/
theorem oct_assoc_time_reversal_norm_eq (x y z : Oct) :
    octAssocSq z y x = octAssocSq x y z := by
  unfold octAssocSq
  rw [oct_assoc_time_reversal_odd]
  simp only [octNormSq, octNeg]
  have hsq (w : Int) : (-w) ^ 2 = w ^ 2 := by
    rw [Int.pow_succ, Int.pow_succ, Int.pow_zero, Int.one_mul,
        Int.pow_succ, Int.pow_succ, Int.pow_zero, Int.one_mul,
        Int.neg_mul, Int.mul_neg, Int.neg_neg]
  simp [hsq]

-- ---------------------------------------------------------------------------
-- §30. Real held-out psychiatric relapse triad (`Study 1010`, Kossakowski 2017)
-- ---------------------------------------------------------------------------

/-- Real held-out `Phase 5` relapse peak triad `A` (`row=1010`, `enc - 120`). -/
def kossakowskiRelapseA : Oct := ⟨11, 9, 1, 32, 1, 33, 9, 2⟩
/-- Real held-out `Phase 5` relapse peak triad `B` (`row=1010`, `enc - 120`). -/
def kossakowskiRelapseB : Oct := ⟨11, 9, 1, 32, 11, 33, 9, 22⟩
/-- Real held-out `Phase 5` relapse peak triad `C` (`row=1010`, `enc - 120`). -/
def kossakowskiRelapseC : Oct := ⟨31, 29, 1, 42, 21, 33, 49, 22⟩

/-- Axiom-free Lean 4 kernel witness verifying the real held-out `Study 1010`
    psychiatric relapse triad lies inside the overflow-free `±120` box, has exact
    squared associator `8,120,160,000` (64x above noise floor `126,877,500`),
    satisfies exact AR(2) surrogate vanishing, and flips sign identically on reversal. -/
theorem kossakowski_relapse_triad_verified :
    OctBounded 120 kossakowskiRelapseA ∧
    OctBounded 120 kossakowskiRelapseB ∧
    OctBounded 120 kossakowskiRelapseC ∧
    octAssocSq kossakowskiRelapseA kossakowskiRelapseB kossakowskiRelapseC = 8120160000 ∧
    126877500 < octAssocSq kossakowskiRelapseA kossakowskiRelapseB kossakowskiRelapseC ∧
    octAssocSq kossakowskiRelapseA kossakowskiRelapseB
      (octAdd kossakowskiRelapseA kossakowskiRelapseB) = 0 ∧
    octAssoc kossakowskiRelapseC kossakowskiRelapseB kossakowskiRelapseA =
      octNeg (octAssoc kossakowskiRelapseA kossakowskiRelapseB kossakowskiRelapseC) := by
  decide

end Sounio.OctonionAlgebra
