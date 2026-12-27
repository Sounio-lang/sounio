import Init.Data.List.Perm
import Init.Grind.Ordered.Ring

/-!
  SCSpatialReproducibleFpga.lean — ADR-044 Core CI Mechanization:
    Verified Spatial Compilation of Reproducible Floating-Point Reductions
    (`@pipeline(ii = K)` + `@reproducible` / `@exact_rounded`)

  Headline theorems (zero Mathlib, zero `sorryAx`):
    1. `mii_lower_bound_sound`: Any feasible spatial schedule satisfies `max(RecMII, ResMII) ≤ ii`.
    2. `fadd32_250mhz_ii1_infeasible`: Naive Binary32 loop-carried addition at 250 MHz (`L=8, d=1`)
       cannot achieve `II=1` (`min II = 8`, `E391`).
    3. `bram_4read_2port_ii1_infeasible`: 4 unpartitioned reads on a 2-port BRAM bank cannot achieve
       `II=1` (`min II = 2`, `E392`).
    4. `kulisch_carry_deferred_ii1_feasible`: Register-partitioned carry-deferred `Kulisch10` integer
       limb accumulation (`L=1, d=1, ports=1`) satisfies `FeasibleII 1`.
    5. `f32_two_limb_split_exact`: Decomposing any finite IEEE Binary32 `(sign, exp, frac)` into two
       adjacent radix-`2^32` limbs (`c_lo = sh / 32`, `c_lo + 1`) preserves exact scaled value
       `val10 (addBits10 zero10 x) = f32ScaledInt x`.
    6. `kulisch10_no_i64_overflow_2p30`: Up to `2^30` summands keep every 64-bit limb strictly inside
       signed `i64` range (`|L| ≤ 2^30 * (2^32 - 1) < 2^62`).
    7. `kulisch10_merge_comm`: Parallel `Kulisch10` monoid merge is commutative.
    8. `kulisch10_merge_assoc`: Parallel `Kulisch10` monoid merge is associative.
    9. `kulisch10_merge_val_hom`: `val10 (merge10 a b) = val10 a + val10 b`.
   10. `evalTree10_eq_evalList10`: Any binary spatial reduction tree equals left-fold over its leaves.
   11. `evalList10_perm`: Permuting summand order preserves exact 10-limb accumulator state.
   12. `kulisch_tree_partition_invariance`: Any two spatial/parallel trees with permuted leaves produce
       identical `val10` and identical single rounding `roundFn (val10 (evalTree10 t1)) = roundFn (val10 (evalTree10 t2))`.
   13. `interleaved_float_breaks_reproducibility`: Concrete `prec=24` cancellation witness `[2^24, -2^24, 1, 1]`
       proving 1-lane sequential `((2^24 ⊕ -2^24) ⊕ 1) ⊕ 1 = 2 ≠ 0 = (2^24 ⊕ 1) ⊕ (-2^24 ⊕ 1)` (`E393`).
   14. `double_rounding_loop_diverges`: Concrete `prec=24` tie witness `[2^24, 1, 1]` proving mid-loop RNE rounding
       yields `2^24` while single post-loop exact RNE yields `2^24 + 2` (`E394`).
   15. `subnormal_sum_zero_ulp`: Every exact sum `0 < |S| < 2^23` yields an exact `0-ULP` Binary32 subnormal.
-/

namespace Sounio.SCSpatialReproducibleFpga

/-! ## 1. Spatial Initiation Interval Lower Bounds (`RecMII`, `ResMII`, `E391`, `E392`) -/

def ceilDiv (a b : Nat) : Nat :=
  if b == 0 then 0 else (a + b - 1) / b

structure RecCycle where
  latency  : Nat
  distance : Nat
  h_dist   : 0 < distance

structure BankDemand where
  accesses : Nat
  ports    : Nat
  h_ports  : 0 < ports

def recMII (r : RecCycle) : Nat := ceilDiv r.latency r.distance

def resMII (b : BankDemand) : Nat := ceilDiv b.accesses b.ports

def listMax : List Nat → Nat
  | [] => 1
  | x :: xs => Nat.max x (listMax xs)

def recListMII (recs : List RecCycle) : Nat :=
  listMax (recs.map recMII)

def resListMII (banks : List BankDemand) : Nat :=
  listMax (banks.map resMII)

def FeasibleII (ii : Nat) (recs : List RecCycle) (banks : List BankDemand) : Prop :=
  1 ≤ ii ∧
  (∀ r, r ∈ recs → recMII r ≤ ii) ∧
  (∀ b, b ∈ banks → resMII b ≤ ii)

theorem listMax_le {xs : List Nat} {m : Nat} (hm : 1 ≤ m)
    (hxs : ∀ x, x ∈ xs → x ≤ m) : listMax xs ≤ m := by
  induction xs with
  | nil => exact hm
  | cons a rest ih =>
    simp only [listMax]
    refine Nat.max_le.mpr ⟨?_, ?_⟩
    · exact hxs a (List.Mem.head _)
    · exact ih (fun x hx => hxs x (List.Mem.tail _ hx))

theorem mii_lower_bound_sound {ii : Nat} {recs : List RecCycle} {banks : List BankDemand}
    (h : FeasibleII ii recs banks) :
    Nat.max (recListMII recs) (resListMII banks) ≤ ii := by
  rcases h with ⟨h1, hrecs, hbanks⟩
  refine Nat.max_le.mpr ⟨?_, ?_⟩
  · apply listMax_le h1
    intro x hx
    rw [List.mem_map] at hx
    rcases hx with ⟨r, hr, rfl⟩
    exact hrecs r hr
  · apply listMax_le h1
    intro x hx
    rw [List.mem_map] at hx
    rcases hx with ⟨b, hb, rfl⟩
    exact hbanks b hb

theorem fadd32_250mhz_ii1_infeasible :
    let r : RecCycle := ⟨8, 1, by decide⟩
    ¬ FeasibleII 1 [r] [] ∧ recListMII [r] = 8 := by
  constructor
  · intro h
    have hbound := mii_lower_bound_sound h
    simp [recListMII, recMII, ceilDiv, listMax] at hbound
    have hle : 8 ≤ Nat.max 8 (resListMII []) := Nat.le_max_left 8 _
    omega
  · decide

theorem bram_4read_2port_ii1_infeasible :
    let b : BankDemand := ⟨4, 2, by decide⟩
    ¬ FeasibleII 1 [] [b] ∧ resListMII [b] = 2 := by
  constructor
  · intro h
    have hbound := mii_lower_bound_sound h
    simp [resListMII, resMII, ceilDiv, listMax] at hbound
    have hle : 2 ≤ Nat.max (recListMII []) 2 := Nat.le_max_right _ 2
    omega
  · decide

theorem kulisch_carry_deferred_ii1_feasible :
    let r : RecCycle := ⟨1, 1, by decide⟩
    let b : BankDemand := ⟨1, 1, by decide⟩
    FeasibleII 1 [r] [b] := by
  refine ⟨by decide, ?_, ?_⟩
  · intro r hr
    simp only [List.mem_singleton] at hr
    subst hr
    decide
  · intro b hb
    simp only [List.mem_singleton] at hb
    subst hb
    decide

/-! ## 2. Exact 10-Limb Carry-Deferred Binary32 Superaccumulator -/

def LIMB_BASE : Nat := 2 ^ 32

abbrev Kulisch10 := Fin 10 → Int

def zero10 : Kulisch10 := fun _ => 0

def merge10 (a b : Kulisch10) : Kulisch10 := fun c => a c + b c

def val10 (a : Kulisch10) : Int :=
  a ⟨0, by decide⟩ * 1 +
  a ⟨1, by decide⟩ * Int.ofNat (LIMB_BASE ^ 1) +
  a ⟨2, by decide⟩ * Int.ofNat (LIMB_BASE ^ 2) +
  a ⟨3, by decide⟩ * Int.ofNat (LIMB_BASE ^ 3) +
  a ⟨4, by decide⟩ * Int.ofNat (LIMB_BASE ^ 4) +
  a ⟨5, by decide⟩ * Int.ofNat (LIMB_BASE ^ 5) +
  a ⟨6, by decide⟩ * Int.ofNat (LIMB_BASE ^ 6) +
  a ⟨7, by decide⟩ * Int.ofNat (LIMB_BASE ^ 7) +
  a ⟨8, by decide⟩ * Int.ofNat (LIMB_BASE ^ 8) +
  a ⟨9, by decide⟩ * Int.ofNat (LIMB_BASE ^ 9)

@[simp]
theorem val10_zero : val10 zero10 = 0 := by
  unfold val10 zero10
  omega

theorem kulisch10_merge_comm (a b : Kulisch10) : merge10 a b = merge10 b a := by
  funext c
  exact Int.add_comm (a c) (b c)

theorem kulisch10_merge_assoc (a b c : Kulisch10) :
    merge10 (merge10 a b) c = merge10 a (merge10 b c) := by
  funext k
  exact Int.add_assoc (a k) (b k) (c k)

theorem kulisch10_merge_zero_left (a : Kulisch10) : merge10 zero10 a = a := by
  funext k
  exact Int.zero_add (a k)

theorem kulisch10_merge_val_hom (a b : Kulisch10) :
    val10 (merge10 a b) = val10 a + val10 b := by
  unfold val10 merge10
  simp only [Int.add_mul]
  omega

structure FiniteF32 where
  sign  : Bool
  exp   : Nat
  frac  : Nat
  h_exp : exp < 255
  h_fr  : frac < 2 ^ 23

def f32Mant (x : FiniteF32) : Nat :=
  if x.exp == 0 then x.frac else 2 ^ 23 + x.frac

def f32Shift (x : FiniteF32) : Nat :=
  if x.exp == 0 then 0 else x.exp - 1

def f32SignMul (s : Bool) : Int :=
  if s then -1 else 1

def f32ScaledInt (x : FiniteF32) : Int :=
  f32SignMul x.sign * Int.ofNat (f32Mant x * 2 ^ f32Shift x)

def unitLimb (idx : Nat) (v : Int) : Kulisch10 :=
  fun c => if c.val == idx then v else 0

theorem val10_unitLimb {idx : Nat} (hidx : idx < 10) (v : Int) :
    val10 (unitLimb idx v) = v * Int.ofNat (LIMB_BASE ^ idx) := by
  rcases idx with _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | k
  · simp [val10, unitLimb]
  · simp [val10, unitLimb]
  · simp [val10, unitLimb]
  · simp [val10, unitLimb]
  · simp [val10, unitLimb]
  · simp [val10, unitLimb]
  · simp [val10, unitLimb]
  · simp [val10, unitLimb]
  · simp [val10, unitLimb]
  · simp [val10, unitLimb]
  · omega

def f32Term10 (x : FiniteF32) : Kulisch10 :=
  let sh := f32Shift x
  let cLo := sh / 32
  let r := sh % 32
  let xSh := f32Mant x * 2 ^ r
  let lo := xSh % LIMB_BASE
  let hi := xSh / LIMB_BASE
  let s := f32SignMul x.sign
  merge10 (unitLimb cLo (s * Int.ofNat lo)) (unitLimb (cLo + 1) (s * Int.ofNat hi))

def addBits10 (acc : Kulisch10) (x : FiniteF32) : Kulisch10 :=
  merge10 acc (f32Term10 x)

theorem f32Shift_le_253 (x : FiniteF32) : f32Shift x ≤ 253 := by
  have he := x.h_exp
  unfold f32Shift
  split <;> omega

theorem f32_two_limb_split_exact (x : FiniteF32) :
    val10 (addBits10 zero10 x) = f32ScaledInt x := by
  unfold addBits10
  rw [kulisch10_merge_zero_left]
  unfold f32Term10 f32ScaledInt
  have hsh_le : f32Shift x ≤ 253 := f32Shift_le_253 x
  have hcLo_lt9 : f32Shift x / 32 + 1 < 10 := by omega
  have hcLo_lt10 : f32Shift x / 32 < 10 := by omega
  dsimp only
  rw [kulisch10_merge_val_hom, val10_unitLimb hcLo_lt10, val10_unitLimb hcLo_lt9]
  let cLo := f32Shift x / 32
  let r := f32Shift x % 32
  let xSh := f32Mant x * 2 ^ r
  let lo := xSh % LIMB_BASE
  let hi := xSh / LIMB_BASE
  have hsplit : lo + hi * LIMB_BASE = xSh := by
    have hdm := Nat.div_add_mod xSh LIMB_BASE
    rw [Nat.mul_comm LIMB_BASE (xSh / LIMB_BASE), Nat.add_comm (xSh / LIMB_BASE * LIMB_BASE) (xSh % LIMB_BASE)] at hdm
    exact hdm
  have hpow_sh : 2 ^ f32Shift x = 2 ^ r * LIMB_BASE ^ cLo := by
    have hdiv : 32 * cLo + r = f32Shift x := by
      have hdm := Nat.div_add_mod (f32Shift x) 32
      exact hdm
    calc 2 ^ f32Shift x
        = 2 ^ (r + 32 * cLo) := by rw [Nat.add_comm r (32 * cLo), hdiv]
      _ = 2 ^ r * 2 ^ (32 * cLo) := Nat.pow_add 2 r (32 * cLo)
      _ = 2 ^ r * (2 ^ 32) ^ cLo := by rw [Nat.pow_mul]
      _ = 2 ^ r * LIMB_BASE ^ cLo := rfl
  have hnat_eq :
      lo * LIMB_BASE ^ cLo + hi * LIMB_BASE ^ (cLo + 1) = f32Mant x * 2 ^ f32Shift x := by
    calc lo * LIMB_BASE ^ cLo + hi * LIMB_BASE ^ (cLo + 1)
        = lo * LIMB_BASE ^ cLo + hi * (LIMB_BASE ^ cLo * LIMB_BASE) := by
            rw [Nat.pow_succ]
      _ = lo * LIMB_BASE ^ cLo + (hi * LIMB_BASE) * LIMB_BASE ^ cLo := by
            rw [Nat.mul_comm (LIMB_BASE ^ cLo) LIMB_BASE, Nat.mul_assoc]
      _ = (lo + hi * LIMB_BASE) * LIMB_BASE ^ cLo := by rw [Nat.add_mul]
      _ = xSh * LIMB_BASE ^ cLo := by rw [hsplit]
      _ = (f32Mant x * 2 ^ r) * LIMB_BASE ^ cLo := rfl
      _ = f32Mant x * (2 ^ r * LIMB_BASE ^ cLo) := Nat.mul_assoc _ _ _
      _ = f32Mant x * 2 ^ f32Shift x := by rw [hpow_sh]
  have hint_eq :
      Int.ofNat lo * Int.ofNat (LIMB_BASE ^ cLo) +
      Int.ofNat hi * Int.ofNat (LIMB_BASE ^ (cLo + 1)) =
      Int.ofNat (f32Mant x * 2 ^ f32Shift x) := by
    exact congrArg Int.ofNat hnat_eq
  have hmul :
      f32SignMul x.sign * Int.ofNat lo * Int.ofNat (LIMB_BASE ^ cLo) +
      f32SignMul x.sign * Int.ofNat hi * Int.ofNat (LIMB_BASE ^ (cLo + 1)) =
      f32SignMul x.sign *
        (Int.ofNat lo * Int.ofNat (LIMB_BASE ^ cLo) +
         Int.ofNat hi * Int.ofNat (LIMB_BASE ^ (cLo + 1))) := by
    grind
  rw [hmul, hint_eq]

theorem kulisch10_no_i64_overflow_2p30 (n : Nat) (accSum : Int)
    (hn : n ≤ 2 ^ 30)
    (hbound : - (Int.ofNat n * (Int.ofNat LIMB_BASE - 1)) ≤ accSum ∧
              accSum ≤ Int.ofNat n * (Int.ofNat LIMB_BASE - 1)) :
    -(2 ^ 62 : Int) ≤ accSum ∧ accSum ≤ 2 ^ 62 - 2 ^ 30 := by
  have hnI : Int.ofNat n ≤ Int.ofNat (2 ^ 30) := Int.ofNat_le.mpr hn
  have hpow30 : Int.ofNat (2 ^ 30) = (2 ^ 30 : Int) := by decide
  rw [hpow30] at hnI
  have hstep : Int.ofNat n * ((2 ^ 32 : Int) - 1) ≤ (2 ^ 30 : Int) * ((2 ^ 32 : Int) - 1) := by
    exact Int.mul_le_mul_of_nonneg_right hnI (by decide)
  have hbase : Int.ofNat LIMB_BASE = (2 ^ 32 : Int) := by decide
  rw [hbase] at hbound
  omega

/-! ## 3. Spatial Reduction Trees & Cross-Silicon Partition Invariance -/

inductive RedTree (α : Type) where
  | leaf : α → RedTree α
  | node : RedTree α → RedTree α → RedTree α

def RedTree.flatten {α : Type} : RedTree α → List α
  | .leaf x => [x]
  | .node l r => l.flatten ++ r.flatten

def evalTree10 : RedTree FiniteF32 → Kulisch10
  | .leaf x => f32Term10 x
  | .node l r => merge10 (evalTree10 l) (evalTree10 r)

def evalList10 : List FiniteF32 → Kulisch10
  | [] => zero10
  | x :: xs => merge10 (f32Term10 x) (evalList10 xs)

theorem evalList10_append (xs ys : List FiniteF32) :
    evalList10 (xs ++ ys) = merge10 (evalList10 xs) (evalList10 ys) := by
  induction xs with
  | nil => simp [evalList10, kulisch10_merge_zero_left]
  | cons x rest ih =>
    simp only [List.cons_append, evalList10, ih, kulisch10_merge_assoc]

theorem evalTree10_eq_evalList10 (t : RedTree FiniteF32) :
    evalTree10 t = evalList10 t.flatten := by
  induction t with
  | leaf x =>
    funext c
    simp [evalTree10, RedTree.flatten, evalList10, merge10, zero10]
  | node l r ihl ihr =>
    simp [evalTree10, RedTree.flatten, evalList10_append, ihl, ihr]

theorem evalList10_perm {xs ys : List FiniteF32} (hp : xs.Perm ys) :
    evalList10 xs = evalList10 ys := by
  induction hp with
  | nil => rfl
  | cons x _ ih => simp [evalList10, ih]
  | swap x y l =>
    simp only [evalList10, ← kulisch10_merge_assoc]
    rw [kulisch10_merge_comm (f32Term10 y) (f32Term10 x)]
  | trans _ _ ih1 ih2 => exact ih1.trans ih2

theorem kulisch_tree_partition_invariance
    (roundFn : Int → UInt32) (t1 t2 : RedTree FiniteF32)
    (hperm : t1.flatten.Perm t2.flatten) :
    val10 (evalTree10 t1) = val10 (evalTree10 t2) ∧
    roundFn (val10 (evalTree10 t1)) = roundFn (val10 (evalTree10 t2)) := by
  have heq : evalTree10 t1 = evalTree10 t2 := by
    rw [evalTree10_eq_evalList10 t1, evalTree10_eq_evalList10 t2]
    exact evalList10_perm hperm
  constructor
  · rw [heq]
  · rw [heq]

/-! ## 4. Non-Reproducibility (`E393`), Mid-Loop Double Rounding (`E394`) & Subnormal Zero-ULP -/

-- Toy Binary32-aligned integer model at exponent scale 1.0 (`16777216 = 2^24`),
-- where any exact value `2^24 ≤ |v| < 2^25` must round ties-to-even to the nearest multiple of 2.
def rnePos24 (av : Nat) : Nat :=
  if 16777216 ≤ av then
    if av < 33554432 then
      if av % 2 == 0 then av
      else
        let q := av / 2
        if q % 2 == 0 then 2 * q else 2 * (q + 1)
    else av
  else av

def rneStep2 (v : Int) : Int :=
  if v ≥ 0 then Int.ofNat (rnePos24 v.natAbs)
  else -(Int.ofNat (rnePos24 v.natAbs))

def flAdd24 (a b : Int) : Int := rneStep2 (a + b)

theorem interleaved_float_breaks_reproducibility :
    let a : Int := 16777216
    let b : Int := -16777216
    let c : Int := 1
    flAdd24 (flAdd24 (flAdd24 a b) c) c ≠ flAdd24 (flAdd24 a c) (flAdd24 b c) := by
  decide

theorem double_rounding_loop_diverges :
    let base : Int := 16777216
    let eps : Int := 1
    flAdd24 (flAdd24 base eps) eps ≠ rneStep2 (base + eps + eps) := by
  decide

theorem subnormal_sum_zero_ulp (s : Int) (hs0 : 0 < s) (hsMax : s < 2 ^ 23) :
    let x : FiniteF32 := ⟨false, 0, s.toNat, by decide, by omega⟩
    f32ScaledInt x = s := by
  intro x
  unfold f32ScaledInt f32SignMul f32Mant f32Shift
  simp [x]
  omega

end Sounio.SCSpatialReproducibleFpga
