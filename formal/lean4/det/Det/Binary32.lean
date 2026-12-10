/-
  formal/lean4/det/Det/Binary32.lean

  Executable bit-level model of IEEE-754 binary32 arithmetic under the
  `f32@Det` contract: round-to-nearest-even, DAZ on inputs, FTZ on outputs,
  every NaN result canonicalized to 0x7FC00000.

  Mathlib-free, no `sorry`, no custom axioms. Every definition is computable,
  so the same text is the specification, the proof object and the checker
  that is run against silicon (`Det.Binary32Check`).

  Structure
  - `unpack` / `pack`: the sign / biased-exponent / fraction fields of a 32-bit
    pattern, by Nat arithmetic only (no bitwise operations), with both
    round-trip theorems.
  - `V`: an exact value. A finite value is `±m · 2^e` with `m : Nat`,
    `e : Int`, unbounded precision and range.
  - `sumV`, `prodV`: exact sum and exact product of `V`s. Nothing is rounded.
  - `roundV`: the only rounding point. Integer RNE (`rne`), exponent
    overflow to infinity, FTZ for tiny results under a stated tininess rule.
  - `add = roundV ∘ sumV`, `mul = roundV ∘ prodV`,
    `fma = roundV ∘ sumV ∘ prodV`: single rounding is structural.

  Tininess. IEEE-754 leaves the underflow-detection point to the
  implementation; with FTZ it decides whether an exact value just below
  2^-126 that rounds up to 2^-126 is flushed. `Tininess.afterRounding`
  keeps it, `Tininess.beforeRounding` flushes it. Which one a given device
  uses is a measured fact, not part of this file.
-/

import Det.Theorems

namespace Det.Binary32

/-! ## Fields -/

structure Fields where
  s : Nat
  e : Nat
  m : Nat
  deriving Repr, DecidableEq

/-- Split a bit pattern into sign, biased exponent and fraction. -/
def unpack (x : UInt32) : Fields :=
  ⟨x.toNat / 2147483648, x.toNat / 8388608 % 256, x.toNat % 8388608⟩

def packNat (f : Fields) : Nat := f.s * 2147483648 + f.e * 8388608 + f.m

def pack (f : Fields) : UInt32 := UInt32.ofNat (packNat f)

theorem packNat_unpack (x : UInt32) : packNat (unpack x) = x.toNat := by
  have h : x.toNat < 4294967296 := x.toNat_lt
  simp only [packNat, unpack]
  omega

theorem pack_unpack (x : UInt32) : pack (unpack x) = x := by
  simp only [pack, packNat_unpack, UInt32.ofNat_toNat]

theorem unpack_pack (f : Fields) (hs : f.s < 2) (he : f.e < 256) (hm : f.m < 8388608) :
    unpack (pack f) = f := by
  obtain ⟨s, e, m⟩ := f
  simp only at hs he hm
  have hlt : packNat ⟨s, e, m⟩ < 4294967296 := by simp only [packNat]; omega
  have hnat : (pack ⟨s, e, m⟩).toNat = packNat ⟨s, e, m⟩ := by
    simp only [pack, UInt32.toNat_ofNat', Nat.mod_eq_of_lt (show packNat ⟨s, e, m⟩ < 2 ^ 32 from hlt)]
  simp only [unpack, hnat, packNat, Fields.mk.injEq]
  omega

/-! ## Exact values -/

inductive V where
  | zero (neg : Bool)
  | fin (neg : Bool) (m : Nat) (e : Int)
  | inf (neg : Bool)
  | nan
  deriving Repr, DecidableEq

/-- Decode with DAZ: a subnormal input reads as a zero of the same sign. -/
def decode (x : UInt32) : V :=
  let f := unpack x
  let neg := f.s == 1
  if f.e == 255 then (if f.m == 0 then .inf neg else .nan)
  else if f.e == 0 then .zero neg
  else .fin neg (f.m + 8388608) ((f.e : Int) - 150)

def canonNaN : UInt32 := 0x7FC00000

def signBit (neg : Bool) : Nat := if neg then 1 else 0

def mkZero (neg : Bool) : UInt32 := pack ⟨signBit neg, 0, 0⟩

def mkInf (neg : Bool) : UInt32 := pack ⟨signBit neg, 255, 0⟩

/-- Signed integer of a finite magnitude. -/
def sgn (neg : Bool) (m : Nat) : Int := if neg then -(m : Int) else (m : Int)

/-- Exact sum. Opposite infinities give NaN; an exact zero from two
    nonzero finite operands is `+0` (round-to-nearest rule). -/
def sumV0 : V → V → V
  | .nan, _ => .nan
  | _, .nan => .nan
  | .inf p, .inf q => if p == q then .inf p else .nan
  | .inf p, _ => .inf p
  | _, .inf q => .inf q
  | .zero p, .zero q => .zero (p && q)
  | .zero _, .fin s m e => .fin s m e
  | .fin s m e, .zero _ => .fin s m e
  | .fin s1 m1 e1, .fin s2 m2 e2 =>
    let e := min e1 e2
    let t : Int := sgn s1 (m1 * 2 ^ (e1 - e).toNat) + sgn s2 (m2 * 2 ^ (e2 - e).toNat)
    if t = 0 then .zero false else .fin (decide (t < 0)) t.natAbs e

/-- Exact product. `0 · ∞` is NaN; signs combine by exclusive or. -/
def prodV0 : V → V → V
  | .nan, _ => .nan
  | _, .nan => .nan
  | .inf _, .zero _ => .nan
  | .zero _, .inf _ => .nan
  | .inf p, .inf q => .inf (p != q)
  | .inf p, .fin q _ _ => .inf (p != q)
  | .fin p _ _, .inf q => .inf (p != q)
  | .zero p, .zero q => .zero (p != q)
  | .zero p, .fin q _ _ => .zero (p != q)
  | .fin p _ _, .zero q => .zero (p != q)
  | .fin p m1 e1, .fin q m2 e2 => .fin (p != q) (m1 * m2) (e1 + e2)

/-- A finite value with significand 0 is a zero of that sign. `decode` never builds
    one, but `V` admits it, so both exact operations normalize their operands first
    (otherwise `0 · ∞` written as `.fin _ 0 _` would give ∞ instead of NaN). -/
def V.norm : V → V
  | .fin s 0 _ => .zero s
  | v => v

def sumV (x y : V) : V := sumV0 x.norm y.norm

def prodV (x y : V) : V := prodV0 x.norm y.norm

-- Regressions for zero-significand operands (review, PR #3767).
example : prodV (.fin false 0 0) (.inf false) = .nan := by decide
example : prodV (.inf true) (.fin true 0 7) = .nan := by decide
example : sumV (.fin true 0 5) (.zero false) = .zero false := by decide
example : sumV (.fin true 0 5) (.fin true 0 (-3)) = .zero true := by decide
example : sumV (.fin true 0 5) (.fin false 3 1) = .fin false 3 1 := by decide

/-! ## Rounding -/

/-- Integer round-to-nearest-even of `M / 2^k`. -/
def rne (M k : Nat) : Nat :=
  let P := 2 ^ k
  let q := M / P
  let r := M % P
  if 2 * r > P then q + 1
  else if 2 * r < P then q
  else if q % 2 == 0 then q else q + 1

inductive Tininess where
  | afterRounding
  | beforeRounding
  deriving Repr, DecidableEq

/-- Assemble a normal result from a 24-bit significand `q ∈ [2^23, 2^24)` and
    exponent `e2` (value `q · 2^e2`), applying overflow and FTZ. -/
def finish (neg : Bool) (flush : Bool) (q : Nat) (e2 : Int) : UInt32 :=
  let be := e2 + 150
  if flush then mkZero neg
  else if be ≥ 255 then mkInf neg
  else if be ≤ 0 then mkZero neg
  else pack ⟨signBit neg, be.toNat, q - 8388608⟩

/-- Round the exact finite value `±M · 2^E` (with `M > 0`) to binary32. -/
def roundFin (t : Tininess) (neg : Bool) (M : Nat) (E : Int) : UInt32 :=
  let n := Nat.log2 M + 1
  -- exact value is below 2^-126 iff log2 M + E < -126
  let exactTiny := decide ((Nat.log2 M : Int) + E < -126)
  let flush := t == .beforeRounding && exactTiny
  if n ≤ 24 then
    finish neg flush (M * 2 ^ (24 - n)) (E - ((24 - n : Nat) : Int))
  else
    let k := n - 24
    let q := rne M k
    if q = 16777216 then finish neg flush 8388608 (E + (k : Int) + 1)
    else finish neg flush q (E + (k : Int))

/-- The single rounding point. -/
def roundV (t : Tininess) : V → UInt32
  | .nan => canonNaN
  | .inf p => mkInf p
  | .zero p => mkZero p
  | .fin p m e => if m = 0 then mkZero p else roundFin t p m e

/-! ## Contract primitives -/

def add (t : Tininess) (a b : UInt32) : UInt32 := roundV t (sumV (decode a) (decode b))

def negBits (b : UInt32) : UInt32 := b ^^^ 0x80000000

def sub (t : Tininess) (a b : UInt32) : UInt32 := add t a (negBits b)

def mul (t : Tininess) (a b : UInt32) : UInt32 := roundV t (prodV (decode a) (decode b))

def fma (t : Tininess) (a b c : UInt32) : UInt32 :=
  roundV t (sumV (prodV (decode a) (decode b)) (decode c))

/-! ## Theorems on the rounding core -/

/-- RNE remainder bound: the chosen multiple of `2^k` is within half a unit. -/
theorem rne_spec (M k : Nat) :
    (rne M k * 2 ^ k ≤ M ∧ 2 * (M - rne M k * 2 ^ k) ≤ 2 ^ k) ∨
    (M < rne M k * 2 ^ k ∧ 2 * (rne M k * 2 ^ k - M) ≤ 2 ^ k) := by
  have hP : 0 < 2 ^ k := Nat.two_pow_pos k
  simp only [rne]
  generalize 2 ^ k = P at *
  have hdm := Nat.div_add_mod M P
  have hr := Nat.mod_lt M hP
  generalize M / P = q0 at *
  generalize M % P = r at *
  have hmul : (q0 + 1) * P = q0 * P + P := Nat.succ_mul q0 P
  have hc : P * q0 = q0 * P := Nat.mul_comm P q0
  split
  · right; rw [hmul]; omega
  · split
    · left; omega
    · split
      · left; omega
      · right; rw [hmul]; omega

/-- Ties go to an even quotient. -/
theorem rne_tie_even (M k : Nat) (htie : 2 * (M % 2 ^ k) = 2 ^ k) :
    rne M k % 2 = 0 := by
  simp only [rne]
  have h1 : ¬ (2 * (M % 2 ^ k) > 2 ^ k) := by omega
  have h2 : ¬ (2 * (M % 2 ^ k) < 2 ^ k) := by omega
  simp only [h1, h2, if_false]
  split
  · rename_i h; simpa using h
  · rename_i h; simp at h; omega

/-- Distance on Nat. -/
def ndist (a b : Nat) : Nat := if b ≤ a then a - b else b - a

/-- RNE is nearest: no multiple of `2^k` is strictly closer to `M`. -/
theorem rne_nearest (M k q' : Nat) :
    ndist M (rne M k * 2 ^ k) ≤ ndist M (q' * 2 ^ k) := by
  have hs := rne_spec M k
  generalize rne M k = q at *
  have hP : 0 < 2 ^ k := Nat.two_pow_pos k
  generalize 2 ^ k = P at *
  simp only [ndist]
  rcases Nat.lt_trichotomy q' q with h | h | h
  · have hle : q' * P + P ≤ q * P := by
      have := Nat.mul_le_mul_right P (Nat.succ_le_of_lt h)
      rw [Nat.succ_mul] at this; exact this
    split <;> split <;> omega
  · subst h; exact Nat.le_refl _
  · have hle : q * P + P ≤ q' * P := by
      have := Nat.mul_le_mul_right P (Nat.succ_le_of_lt h)
      rw [Nat.succ_mul] at this; exact this
    split <;> split <;> omega

/-! ## Structural theorems -/

theorem bne_comm' (a b : Bool) : (a != b) = (b != a) := by cases a <;> cases b <;> rfl

theorem sumV0_comm (x y : V) : sumV0 x y = sumV0 y x := by
  cases x <;> cases y <;> simp only [sumV0]
  all_goals first
    | rfl
    | (rename_i s1 m1 e1 s2 m2 e2; rw [Int.min_comm e1 e2, Int.add_comm (sgn s1 _)])
    | (rename_i p q; cases p <;> cases q <;> rfl)

theorem prodV0_comm (x y : V) : prodV0 x y = prodV0 y x := by
  cases x <;> cases y <;> simp only [prodV0]
  all_goals first
    | rfl
    | (rename_i p m1 e1 q m2 e2; rw [bne_comm' p q, Nat.mul_comm m1 m2, Int.add_comm e1 e2])
    | (rename_i p _ _ q; rw [bne_comm' p q])
    | (rename_i p q _ _; rw [bne_comm' p q])
    | (rename_i p q; rw [bne_comm' p q])

theorem sumV_comm (x y : V) : sumV x y = sumV y x := by
  simp only [sumV, sumV0_comm]

theorem prodV_comm (x y : V) : prodV x y = prodV y x := by
  simp only [prodV, prodV0_comm]

theorem add_comm (t : Tininess) (a b : UInt32) : add t a b = add t b a := by
  simp only [add, sumV_comm]

theorem mul_comm (t : Tininess) (a b : UInt32) : mul t a b = mul t b a := by
  simp only [mul, prodV_comm]

theorem fma_comm_ab (t : Tininess) (a b c : UInt32) : fma t a b c = fma t b a c := by
  simp only [fma, prodV_comm]

/-- Every NaN result is the canonical pattern. -/
theorem roundV_nan (t : Tininess) : roundV t .nan = canonNaN := rfl


/-- Normal inputs are fixed points of decode-then-round: every normal binary32
    value is exactly representable in the model and rounding it is the identity,
    under either tininess rule. -/
theorem roundV_decode_normal (t : Tininess) (x : UInt32)
    (he1 : 1 ≤ (unpack x).e) (he2 : (unpack x).e ≤ 254) :
    roundV t (decode x) = x := by
  have hx : x.toNat < 4294967296 := x.toNat_lt
  generalize hf : unpack x = f at he1 he2
  have hxf : pack f = x := by rw [← hf]; exact pack_unpack x
  obtain ⟨s, e, m⟩ := f
  simp only at he1 he2
  have hs : s < 2 := by
    have := congrArg Fields.s hf; simp only [unpack] at this; omega
  have hm : m < 8388608 := by
    have := congrArg Fields.m hf; simp only [unpack] at this; omega
  have hlog : Nat.log2 (m + 8388608) = 23 :=
    (Nat.log2_eq_iff (by omega)).2 ⟨by rw [show (2:Nat) ^ 23 = 8388608 from rfl]; omega,
      by rw [show (2:Nat) ^ (23 + 1) = 16777216 from rfl]; omega⟩
  have hne255 : (e == 255) = false := by simp; omega
  have hne0 : (e == 0) = false := by simp; omega
  have hm0 : ¬ (m + 8388608 = 0) := by omega
  have hsb : signBit (s == 1) = s := by
    simp only [signBit]; split <;> rename_i h <;> simp at h <;> omega
  have htiny : decide (((23 : Nat) : Int) + ((e : Int) - 150) < -126) = false := by
    simp; omega
  have h24 : (23 + 1 ≤ 24) = True := by decide
  have hz : 24 - (23 + 1) = 0 := rfl
  simp only [decode, hf, hne255, hne0, Bool.false_eq_true, if_false]
  simp only [roundV, hm0, if_false, roundFin, hlog, finish, htiny, Bool.and_false,
    Bool.false_eq_true, h24, if_true, hz, Nat.pow_zero, Nat.mul_one]
  have hb : (e : Int) - 150 - ((0 : Nat) : Int) + 150 = (e : Int) := by omega
  have hb1 : ¬ ((e : Int) ≥ 255) := by omega
  have hb2 : ¬ ((e : Int) ≤ 0) := by omega
  simp only [hb, hb1, hb2, if_false, Int.toNat_natCast]
  rw [hsb, show m + 8388608 - 8388608 = m by omega]
  exact hxf

/-! ## Integer, comparison, and selection contract primitives -/

def i32Signed (x : UInt32) : Int :=
  if x.toNat < 2147483648 then (x.toNat : Int) else (x.toNat : Int) - 4294967296

def i32Bits (x : Int) : UInt32 :=
  if x < 0 then UInt32.ofNat (4294967296 - x.natAbs % 4294967296)
  else UInt32.ofNat x.toNat

def i32Add (a b : UInt32) : UInt32 := UInt32.ofNat (a.toNat + b.toNat)

def i32Sub (a b : UInt32) : UInt32 := UInt32.ofNat (a.toNat + 4294967296 - b.toNat)

def i32Ashr (a n : UInt32) : UInt32 := i32Bits (Int.shiftRight (i32Signed a) n.toNat)

def i32Shl (a n : UInt32) : UInt32 := UInt32.ofNat (a.toNat * 2 ^ n.toNat)

/-- DAZ is explicit here for comparisons, even though `decode` also reads
    exponent-zero inputs as signed zero. -/
def dazBits (x : UInt32) : UInt32 :=
  let f := unpack x
  if f.e == 0 then pack ⟨f.s, 0, 0⟩ else x

def compareBits (x : UInt32) : UInt32 :=
  let y := dazBits x
  let f := unpack y
  if f.e == 0 && f.m == 0 then pack ⟨0, 0, 0⟩ else y

def orderedKey (x : UInt32) : Nat :=
  let y := compareBits x
  if y.toNat < 2147483648 then 2147483648 + y.toNat else 4294967295 - y.toNat

def f32Unordered (a b : UInt32) : Bool := decode a == .nan || decode b == .nan

def f32Le (a b : UInt32) : Bool :=
  if f32Unordered a b then false else orderedKey a ≤ orderedKey b

def f32Ge (a b : UInt32) : Bool :=
  if f32Unordered a b then false else orderedKey b ≤ orderedKey a

def predBits (b : Bool) : UInt32 := if b then 1 else 0

def selectBits (p a b : UInt32) : UInt32 := if p != 0 then a else b

/-! ## Link to the `f32@Det` calculus -/

/-- Concrete reference semantics for the arithmetic contract primitives.
    Primitives this file does not model (div, sqrt, compare, neg, abs,
    copysign) and ill-arity argument lists are delegated to `rest`. -/
def refSemWith (t : Tininess) (rest : RefSem) : RefSem
  | .add, [a, b] => add t a b
  | .sub, [a, b] => sub t a b
  | .mul, [a, b] => mul t a b
  | .fma, [a, b, c] => fma t a b c
  | .bitcastF32ToI32, [a] => a
  | .bitcastI32ToF32, [a] => a
  | .iadd, [a, b] => i32Add a b
  | .isub, [a, b] => i32Sub a b
  | .ashr, [a, n] => i32Ashr a n
  | .shl, [a, n] => i32Shl a n
  | .cmpLe, [a, b] => predBits (f32Le a b)
  | .cmpGe, [a, b] => predBits (f32Ge a b)
  | .cmpUnordered, [a, b] => predBits (f32Unordered a b)
  | .select, [p, a, b] => selectBits p a b
  | p, args => rest p args

/-- `det_agree` at this reference: two backends whose contract primitives
    compute `Det.Binary32` (with the same tininess rule and the same `rest`)
    agree bit for bit on every closed well-typed `@Det` term. -/
theorem det_agree_binary32 (t : Tininess) (rest : RefSem) {B1 B2 : Backend}
    (h1 : Conf (refSemWith t rest) B1) (h2 : Conf (refSemWith t rest) B2)
    {e : Term} {b : BaseTy} (ht : HasType TyEnv.empty e ⟨b, .det⟩) :
    eval B1 Env.empty e = eval B2 Env.empty e :=
  det_agree h1 h2 ht

end Det.Binary32
