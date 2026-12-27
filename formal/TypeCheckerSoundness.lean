/-!
# Sounio.TypeCheckerSoundness — Phase 8.4 Formal Verification

Operational soundness for `Knowledge<Float>` type-check against a small
big-step evaluation semantics.

**Context.**  `formal/TypeChecker.lean:307-317` previously carried:
```lean
theorem check_implies_infer ... : True → ∃ T' : Ty, Sub T' T := by
  intro _; exact ⟨T, Sub.refl T⟩
```
— a witness-only existential with no operational content.  Kimi 2.6's
forensic review flagged this trivial proof as the meta-gap Phase 3 would
close.

This file provides the first substantive operational soundness proof for
Sounio's epistemic calculus:

  * Extends type-level subtyping with an **epistemic bound**
    `EpBound { radius, conf_floor }` — a wrapper over `Sub` capturing the
    uncertainty envelope a program is asserted to respect.
  * Defines a minimal epistemic calculus (`KLit`, `KAdd`) with big-step
    evaluation semantics that mirror `stdlib/epistemic/gum.sio`
    (`gum_add` delta-method: `ε_sum = ε_a + ε_b`; combined confidence
    `= min(c_a, c_b)`).
  * Proves `check_ep_implies_eval_bounded`:  if `Check e b` holds and
    `e ⇓ v`, then `v.eps ≤ b.radius` and `v.conf ≥ b.conf_floor`.

**Scope.**  The calculus covers literals and addition.  Multiplication
is a documented open-work item: the GUM multiplication formula
(`ε = |b|·ε_a + |a|·ε_b`) requires the Check rule to commit to the
operand magnitudes ex ante; a `MagnitudeCert` sub-judgement can close
this gap in a follow-up phase.  The `Check`+`Eval` semantics for
addition already demonstrates the proof pattern.

Self-contained.  No Mathlib.  No dependency on `TypeChecker.lean`.
Zero sorry.  Zero custom axioms (`Rat` exact carrier + `Float` `NaN` refutation).
-/

namespace Sounio.TypeCheckerSoundness

-- ---------------------------------------------------------------------------
-- §1. IEEE-754 fail-open counterexample (pure kernel binary64 model)
-- ---------------------------------------------------------------------------

/-- Explicit IEEE-754 binary64 bit-field carrier (no opaque `Float`, kernel-reducible). -/
structure IEEE64Bits where
  sign : Bool
  exp  : Nat
  mant : Nat
  deriving DecidableEq, Repr

def IEEE64Bits.isNaN (x : IEEE64Bits) : Bool := x.exp == 2047 && x.mant != 0
def IEEE64Bits.isZero (x : IEEE64Bits) : Bool := x.exp == 0 && x.mant == 0

def ieee64Le (a b : IEEE64Bits) : Bool :=
  if a.isNaN || b.isNaN then false
  else if a.isZero && b.isZero then true
  else if a.sign != b.sign then a.sign
  else if !a.sign then (a.exp < b.exp) || (a.exp == b.exp && a.mant ≤ b.mant)
  else (b.exp < a.exp) || (b.exp == a.exp && b.mant ≤ a.mant)

def ieee64Gt (a b : IEEE64Bits) : Bool := ieee64Le b a && a != b && !a.isNaN && !b.isNaN

def ieee64QNaN : IEEE64Bits := ⟨false, 2047, 1 <<< 51⟩
def ieee64One  : IEEE64Bits := ⟨false, 1023, 0⟩

/-- A naive fail-open threshold check `if unc > bound { refuse }` accepts `NaN`
    because both `NaN > 1.0` and `NaN ≤ 1.0` are `false` in IEEE-754.
    Proved purely in the Lean 4 kernel (`0` axioms, `0` `native_decide`). -/
theorem ieee754_nan_breaks_fail_open_gate :
    ieee64Gt ieee64QNaN ieee64One = false ∧ ieee64Le ieee64QNaN ieee64One = false := by
  decide

private theorem rat_add_le_add {a b c d : Rat} (hab : a ≤ b) (hcd : c ≤ d) :
    a + c ≤ b + d :=
  Rat.le_trans (Rat.add_le_add_right.mpr hab) (Rat.add_le_add_left.mpr hcd)

-- ---------------------------------------------------------------------------
-- §2. Minimal types and epistemic bounds (finite rational model)
-- ---------------------------------------------------------------------------

/-- The subset of `Ty` this file reasons about. -/
inductive Ty : Type where
  | float      : Ty
  | knowledge  : Ty → Ty
  deriving DecidableEq, Repr

/-- Epistemic bound: the user-asserted upper bound on uncertainty radius
    and lower bound on confidence (finite rational model, zero axioms). -/
structure EpBound where
  radius      : Rat
  conf_floor  : Rat
  deriving Repr

/-- Tightening either the radius or the confidence floor produces a
    subtype (the wrapper over `Sub` that Phase 3 installs). -/
def SubEp (t1 t2 : Ty) (b1 b2 : EpBound) : Prop :=
  t1 = t2 ∧ b1.radius ≤ b2.radius ∧ b2.conf_floor ≤ b1.conf_floor

-- ---------------------------------------------------------------------------
-- §3. Structural lemmas over `SubEp`
-- ---------------------------------------------------------------------------

theorem subEp_refl (t : Ty) (b : EpBound) : SubEp t t b b := by
  refine ⟨rfl, Rat.le_refl, Rat.le_refl⟩

theorem subEp_trans (t1 t2 t3 : Ty) (b1 b2 b3 : EpBound)
    (h12 : SubEp t1 t2 b1 b2) (h23 : SubEp t2 t3 b2 b3) :
    SubEp t1 t3 b1 b3 := by
  obtain ⟨ht12, hr12, hc12⟩ := h12
  obtain ⟨ht23, hr23, hc23⟩ := h23
  refine ⟨ht12.trans ht23, Rat.le_trans hr12 hr23, Rat.le_trans hc23 hc12⟩

/-- Knowledge covariance: if `t1 = t2` and `b1 ≤ b2`,
    then `Knowledge t1 @ b1 ≤ Knowledge t2 @ b2`. -/
theorem subEp_knowledge_cov (t1 t2 : Ty) (b1 b2 : EpBound)
    (ht : t1 = t2)
    (hr : b1.radius ≤ b2.radius)
    (hc : b2.conf_floor ≤ b1.conf_floor) :
    SubEp (Ty.knowledge t1) (Ty.knowledge t2) b1 b2 := by
  refine ⟨?_, hr, hc⟩
  congr 1

-- ---------------------------------------------------------------------------
-- §4. The epistemic calculus
-- ---------------------------------------------------------------------------

/-- Minimal epistemic expression language.  Mirrors finite-guarded
    `Knowledge<f64>` arithmetic in `stdlib/epistemic/knowledge.sio`. -/
inductive Expr : Type where
  | kLit (val eps conf : Rat) : Expr
  | kAdd (e1 e2 : Expr)       : Expr
  deriving Repr

/-- Values are Knowledge literals. -/
inductive IsValue : Expr → Prop where
  | litIsVal (val eps conf : Rat) : IsValue (Expr.kLit val eps conf)

-- ---------------------------------------------------------------------------
-- §5. Big-step semantics
-- ---------------------------------------------------------------------------

/-- Big-step evaluation.  `Eval e v ε c` means `e` reduces to the
    Knowledge value with point estimate `v`, uncertainty radius `ε`,
    and confidence floor `c`.

    Addition composes ε linearly (delta-method first-order) and takes
    the minimum confidence via an `if-then-else` encoding of `min`. -/
inductive Eval : Expr → Rat → Rat → Rat → Prop where
  | evLit (v ε c : Rat) :
      Eval (Expr.kLit v ε c) v ε c
  | evAdd (e1 e2 : Expr) (v1 ε1 c1 v2 ε2 c2 : Rat)
      (h1 : Eval e1 v1 ε1 c1) (h2 : Eval e2 v2 ε2 c2) :
      Eval (Expr.kAdd e1 e2) (v1 + v2) (ε1 + ε2)
           (if c1 ≤ c2 then c1 else c2)

-- ---------------------------------------------------------------------------
-- §6. The `Check` relation
-- ---------------------------------------------------------------------------

/-- `Check e b` certifies that every value of `e` (reachable by big-step
    evaluation) has uncertainty radius `≤ b.radius` and confidence
    floor `≥ b.conf_floor`. -/
inductive Check : Expr → EpBound → Prop where
  | chkLit (v ε c : Rat) (b : EpBound)
      (hε : ε ≤ b.radius) (hc : b.conf_floor ≤ c) :
      Check (Expr.kLit v ε c) b
  | chkAdd (e1 e2 : Expr) (b1 b2 b : EpBound)
      (h1 : Check e1 b1) (h2 : Check e2 b2)
      (hradd : b1.radius + b2.radius ≤ b.radius)
      (hcon1 : b.conf_floor ≤ b1.conf_floor)
      (hcon2 : b.conf_floor ≤ b2.conf_floor) :
      Check (Expr.kAdd e1 e2) b

-- ---------------------------------------------------------------------------
-- §7. Main operational soundness theorem
-- ---------------------------------------------------------------------------

/-- Helper: `c ≤ (if a ≤ b then a else b)` whenever `c ≤ a` and `c ≤ b`. -/
private theorem ite_le_of_le (a b c : Rat) (ha : c ≤ a) (hb : c ≤ b) :
    c ≤ (if a ≤ b then a else b) := by
  by_cases h : a ≤ b
  · simp [h]; exact ha
  · simp [h]; exact hb

/-- **Operational soundness (zero-axiom `Rat` bridge).**

    If `Check e b` holds, every big-step evaluation of `e` yields a value
    whose uncertainty radius does not exceed `b.radius` and whose
    confidence floor is no less than `b.conf_floor`. -/
theorem check_ep_implies_eval_bounded
    (e : Expr) (b : EpBound) (v ε c : Rat)
    (hchk : Check e b) (hev : Eval e v ε c) :
    ε ≤ b.radius ∧ b.conf_floor ≤ c := by
  induction hchk generalizing v ε c with
  | chkLit v0 ε0 c0 b hε hc =>
    cases hev with
    | evLit => exact ⟨hε, hc⟩
  | chkAdd e1 e2 b1 b2 b h1 h2 hradd hcon1 hcon2 ih1 ih2 =>
    cases hev with
    | evAdd _ _ v1 ε1 c1 v2 ε2 c2 h_e1 h_e2 =>
      obtain ⟨hε1, hc1⟩ := ih1 v1 ε1 c1 h_e1
      obtain ⟨hε2, hc2⟩ := ih2 v2 ε2 c2 h_e2
      refine ⟨?_, ?_⟩
      · have add_mono : ε1 + ε2 ≤ b1.radius + b2.radius :=
          rat_add_le_add hε1 hε2
        exact Rat.le_trans add_mono hradd
      · have c1_ok : b.conf_floor ≤ c1 := Rat.le_trans hcon1 hc1
        have c2_ok : b.conf_floor ≤ c2 := Rat.le_trans hcon2 hc2
        exact ite_le_of_le c1 c2 b.conf_floor c1_ok c2_ok

-- ---------------------------------------------------------------------------
-- §8. Summary
-- ---------------------------------------------------------------------------

/-!
## Verified Properties (`0` custom axioms)

| Property                                                   | Status  | Location                        |
|------------------------------------------------------------|---------|---------------------------------|
| Fail-open IEEE-754 `NaN` refutation                        | Proved  | `ieee754_nan_breaks_fail_open_gate` |
| SubEp reflexivity                                          | Proved  | `subEp_refl`                    |
| SubEp transitivity                                         | Proved  | `subEp_trans`                   |
| SubEp Knowledge covariance                                 | Proved  | `subEp_knowledge_cov`           |
| Operational soundness (`Check e b ∧ e ⇓ v ⟹ v ≤ b`)       | Proved  | `check_ep_implies_eval_bounded` |

## Axioms
None (`0` custom axioms). All 3 prior `Float` axioms removed (`ADR-047`).
-/

end Sounio.TypeCheckerSoundness
