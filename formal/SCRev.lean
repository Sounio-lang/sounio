/-
  SCRev.lean — ADR-037 Station R4: Mechanized Lean 4 Proof Suite for SC_rev

  Covers the core theorems of ADR-037 (Reversible & Counterfactual Calculus):
    1. `affine_disjoint_sound` (E356 Ruling 2): Constant + closed-form integer
       affine index disjointness via Bezout / GCD divisibility.
    2. `sc_rev_involution`, `sc_rev_bijection`, `qlift_rn_determinism` (Theorems 1 & 4):
       Syntactic adjoint involution `I(I(S)) = S`, big-step store bijection
       under E355..E358 well-formedness (including `ifEnsure` postconditions,
       Ruling 1 auto-ensure, and bounded `forRange` loop reversal), and
       disjoint-footprint lifting invariance for arbitrary pure deterministic RHS.
    3. `temporal_seal_monotone`, `rollback_refused_when_sealed`, and
       `counterfactual_store_preservation` (Theorems 2 & 5): BiologicalStore
       irrevocability monotonicity, E359 refusal of live rollback once sealed,
       and Pearl Rung-3 4-phase in-place counterfactual restoration (retiring
       the 2026-07-25 `revivable.sio` snapshot-cheat ledger debt).
    4. `zd_clinical_noninterference` (Theorem 3): Protected clinical readout
       projection `piClin` over Sedenion16 / Pathion32 annihilator subspaces
       satisfies `piClin (st + delta) = piClin st` identically.
    5. `obskey_forward_invert_releases` & `author_forward_invert_never_releases`:
       Bridge to `SCCore.lean` (ADR-032 Amendment A1.1-A1.4) proving `io` ObsKey
       cancellation yields `normF = []` (`¬live`, releases `require`), whereas
       spoofed `author` keys remain `live` and are refused.
    6. `lint_vs_refinement_discriminant` (ADR-032 Decision 4): Explicit pair
       `(S_good, S_corrupt)` where `CoreLintOK S_corrupt = true` (and
       `WellTypedRev` holds) while semantic bijection against `invertStmt S_good`
       fails.

  Axiom policy: strictly within `{propext, Quot.sound}`; zero `sorryAx`, zero
  custom `axiom` declarations, zero `Classical.choice`.
-/

import SCCore

set_option linter.unusedSimpArgs false
set_option linter.unnecessarySimpa false

namespace Sounio.SCRev

/-! ## 1. Ruling 2: Integer Affine Footprint Disjointness (E356) -/

/-- Decidable O(1) affine footprint disjointness checker (ADR-037 §10 Ruling 2):
    two affine accesses `a * i + b` and `c * i + d` over the same loop index
    are statically disjoint if they have identical slope with distinct offsets
    (`a == c && b != d`), or if `gcd(a, c)` does not divide `(d - b)`. -/
def affineDisjoint (a b c d : Int) : Bool :=
  (a == c && b != d) || ((d - b) % (Int.gcd a c : Int) != 0)

private theorem int_gcd_dvd_left (a c : Int) : (Int.gcd a c : Int) ∣ a := by
  have h : Int.gcd a c ∣ a.natAbs := Nat.gcd_dvd_left a.natAbs c.natAbs
  exact Int.ofNat_dvd_left.mpr h

private theorem int_gcd_dvd_right (a c : Int) : (Int.gcd a c : Int) ∣ c := by
  have h : Int.gcd a c ∣ c.natAbs := Nat.gcd_dvd_right a.natAbs c.natAbs
  exact Int.ofNat_dvd_left.mpr h

/-- **E356 Ruling 2 Soundness (`affine_disjoint_sound`):**
    If `(a = c ∧ b ≠ d)` or `¬((Int.gcd a c : Int) ∣ (d - b))`, then for every
    integer index `i`, `a * i + b ≠ c * i + d`. -/
theorem affine_disjoint_sound (a b c d : Int)
    (h : (a = c ∧ b ≠ d) ∨ ¬((Int.gcd a c : Int) ∣ (d - b))) :
    ∀ i : Int, a * i + b ≠ c * i + d := by
  intro i heq
  rcases h with ⟨hac, hbd⟩ | hndvd
  · subst hac
    apply hbd
    omega
  · apply hndvd
    have hdiff : (a - c) * i = d - b := by
      have : a * i - c * i = d - b := by omega
      rw [← Int.sub_mul] at this
      exact this
    have hg1 : (Int.gcd a c : Int) ∣ a := int_gcd_dvd_left a c
    have hg2 : (Int.gcd a c : Int) ∣ c := int_gcd_dvd_right a c
    have hsub : (Int.gcd a c : Int) ∣ (a - c) := Int.dvd_sub hg1 hg2
    have hmul : (Int.gcd a c : Int) ∣ (a - c) * i := Int.dvd_mul_of_dvd_left (c := i) hsub
    rwa [hdiff] at hmul

/-- Soundness of the executable boolean check `affineDisjoint`. -/
theorem affineDisjoint_bool_sound (a b c d : Int) (h : affineDisjoint a b c d = true) :
    ∀ i : Int, a * i + b ≠ c * i + d := by
  unfold affineDisjoint at h
  simp only [Bool.or_eq_true, Bool.and_eq_true, beq_iff_eq, bne_iff_ne, ne_eq] at h
  apply affine_disjoint_sound a b c d
  rcases h with ⟨hac, hbd⟩ | hmod
  · exact Or.inl ⟨hac, hbd⟩
  · right
    intro hdvd
    apply hmod
    exact Int.emod_eq_zero_of_dvd hdvd

/-! ## 2. SC_rev Syntax, Syntactic Adjoint, Footprints & Big-Step Bijection -/

/-- Exact 64-bit two's-complement Abelian register word (`i64` / `u64`). -/
abbrev Word := BitVec 64

/-- Integer-indexed register store (Abelian group under `+`, `-`, `^^^`). -/
abbrev Store := Int → Word

def Store.get (σ : Store) (k : Int) : Word := σ k

def Store.set (σ : Store) (k : Int) (v : Word) : Store :=
  fun x => if x = k then v else σ x

theorem Store.get_set_same (σ : Store) (k : Int) (v : Word) :
    (σ.set k v) k = v := by
  simp [Store.set]

theorem Store.get_set_ne (σ : Store) (k x : Int) (v : Word) (h : x ≠ k) :
    (σ.set k v) x = σ x := by
  simp [Store.set, h]

theorem Store.set_set_same (σ : Store) (k : Int) (v1 v2 : Word) :
    (σ.set k v1).set k v2 = σ.set k v2 := by
  funext x
  by_cases h : x = k <;> simp [Store.set, h]

theorem Store.set_set_id (σ : Store) (k : Int) :
    σ.set k (σ k) = σ := by
  funext x
  by_cases h : x = k <;> simp [Store.set, h]

/-- Read-only environment mapping loop/parameter identifiers to integer values. -/
abbrev Env := Nat → Int

def Env.set (ρ : Env) (x : Nat) (v : Int) : Env :=
  fun y => if y = x then v else ρ y

/-- Addressable memory places in `SC_rev`: constant slots or affine loop slots. -/
inductive Place where
  | slot (idx : Int)
  | affine (var : Nat) (a b : Int)
  deriving DecidableEq, Repr

def Place.eval (ρ : Env) : Place → Int
  | .slot idx => idx
  | .affine var a b => a * ρ var + b

/-- Static disjointness predicate on places (`E356` Ruling 2). -/
def PlaceDisjoint : Place → Place → Bool
  | .slot i, .slot j => i != j
  | .affine v1 a b, .affine v2 c d => v1 == v2 && affineDisjoint a b c d
  | _, _ => false

theorem place_disjoint_sound (p1 p2 : Place) (h : PlaceDisjoint p1 p2 = true) :
    ∀ ρ : Env, p1.eval ρ ≠ p2.eval ρ := by
  intro ρ
  cases p1 with
  | slot i =>
    cases p2 with
    | slot j =>
      simp only [PlaceDisjoint, bne_iff_ne, ne_eq] at h
      simpa [Place.eval] using h
    | affine _ _ _ => simp [PlaceDisjoint] at h
  | affine v1 a b =>
    cases p2 with
    | slot _ => simp [PlaceDisjoint] at h
    | affine v2 c d =>
      simp only [PlaceDisjoint, Bool.and_eq_true, beq_iff_eq] at h
      rcases h with ⟨hv, haff⟩
      subst hv
      exact affineDisjoint_bool_sound a b c d haff (ρ v1)

/-- Pure RHS expressions (including arbitrary deterministic `qlift` projections). -/
inductive RExpr where
  | const (v : Word)
  | envVar (x : Nat)
  | read (p : Place)
  | add (a b : RExpr)
  | sub (a b : RExpr)
  | mul (a b : RExpr)
  | xor (a b : RExpr)
  | qlift (f : Word → Word) (a : RExpr)

def RExpr.eval (ρ : Env) (σ : Store) : RExpr → Word
  | .const v => v
  | .envVar x => BitVec.ofInt 64 (ρ x)
  | .read p => σ (p.eval ρ)
  | .add a b => a.eval ρ σ + b.eval ρ σ
  | .sub a b => a.eval ρ σ - b.eval ρ σ
  | .mul a b => a.eval ρ σ * b.eval ρ σ
  | .xor a b => a.eval ρ σ ^^^ b.eval ρ σ
  | .qlift f a => f (a.eval ρ σ)

def RExpr.reads : RExpr → List Place
  | .const _ => []
  | .envVar _ => []
  | .read p => [p]
  | .add a b => a.reads ++ b.reads
  | .sub a b => a.reads ++ b.reads
  | .mul a b => a.reads ++ b.reads
  | .xor a b => a.reads ++ b.reads
  | .qlift _ a => a.reads

theorem RExpr.eval_frame (ρ : Env) (σ σ' : Store) (e : RExpr)
    (h : ∀ p ∈ e.reads, σ' (p.eval ρ) = σ (p.eval ρ)) :
    e.eval ρ σ' = e.eval ρ σ := by
  induction e with
  | const _ => rfl
  | envVar _ => rfl
  | read p =>
    simp only [RExpr.eval]
    exact h p (by simp [RExpr.reads])
  | add a b iha ihb =>
    simp only [RExpr.eval]
    rw [iha (fun p hp => h p (by simp [RExpr.reads, hp])),
        ihb (fun p hp => h p (by simp [RExpr.reads, hp]))]
  | sub a b iha ihb =>
    simp only [RExpr.eval]
    rw [iha (fun p hp => h p (by simp [RExpr.reads, hp])),
        ihb (fun p hp => h p (by simp [RExpr.reads, hp]))]
  | mul a b iha ihb =>
    simp only [RExpr.eval]
    rw [iha (fun p hp => h p (by simp [RExpr.reads, hp])),
        ihb (fun p hp => h p (by simp [RExpr.reads, hp]))]
  | xor a b iha ihb =>
    simp only [RExpr.eval]
    rw [iha (fun p hp => h p (by simp [RExpr.reads, hp])),
        ihb (fun p hp => h p (by simp [RExpr.reads, hp]))]
  | qlift f a iha =>
    simp only [RExpr.eval]
    rw [iha (fun p hp => h p (by simp [RExpr.reads, hp]))]

/-- Pure boolean predicates for `if ... ensure ...` branch control. -/
inductive RCond where
  | bconst (b : Bool)
  | eq (a b : RExpr)
  | and (a b : RCond)
  | or (a b : RCond)
  | not (a : RCond)
  | envEven (x : Nat)

def RCond.eval (ρ : Env) (σ : Store) : RCond → Bool
  | .bconst b => b
  | .eq a b => a.eval ρ σ == b.eval ρ σ
  | .and a b => a.eval ρ σ && b.eval ρ σ
  | .or a b => a.eval ρ σ || b.eval ρ σ
  | .not a => !(a.eval ρ σ)
  | .envEven x => (ρ x % 2) == 0

def RCond.reads : RCond → List Place
  | .bconst _ => []
  | .eq a b => a.reads ++ b.reads
  | .and a b => a.reads ++ b.reads
  | .or a b => a.reads ++ b.reads
  | .not a => a.reads
  | .envEven _ => []

theorem RCond.eval_frame (ρ : Env) (σ σ' : Store) (c : RCond)
    (h : ∀ p ∈ c.reads, σ' (p.eval ρ) = σ (p.eval ρ)) :
    c.eval ρ σ' = c.eval ρ σ := by
  induction c with
  | bconst _ => rfl
  | eq a b =>
    simp only [RCond.eval]
    rw [RExpr.eval_frame ρ σ σ' a (fun p hp => h p (by simp [RCond.reads, hp])),
        RExpr.eval_frame ρ σ σ' b (fun p hp => h p (by simp [RCond.reads, hp]))]
  | and a b iha ihb =>
    simp only [RCond.eval]
    rw [iha (fun p hp => h p (by simp [RCond.reads, hp])),
        ihb (fun p hp => h p (by simp [RCond.reads, hp]))]
  | or a b iha ihb =>
    simp only [RCond.eval]
    rw [iha (fun p hp => h p (by simp [RCond.reads, hp])),
        ihb (fun p hp => h p (by simp [RCond.reads, hp]))]
  | not a iha =>
    simp only [RCond.eval]
    rw [iha (fun p hp => h p (by simp [RCond.reads, hp]))]
  | envEven _ => rfl

/-- Core `SC_rev` statement AST (ADR-037 §3 & §6). -/
inductive RevStmt where
  | addAssign (p : Place) (e : RExpr)
  | subAssign (p : Place) (e : RExpr)
  | xorAssign (p : Place) (e : RExpr)
  | swap (p1 p2 : Place)
  | seq (s1 s2 : RevStmt)
  | ifEnsure (c : RCond) (s1 s2 : RevStmt) (q : RCond)
  | forRange (var : Nat) (lo hi : Int) (asc : Bool) (body : RevStmt)

/-- Syntactic adjoint functor `I[[S]]` (ADR-037 §6). -/
def invertStmt : RevStmt → RevStmt
  | .addAssign p e => .subAssign p e
  | .subAssign p e => .addAssign p e
  | .xorAssign p e => .xorAssign p e
  | .swap p1 p2 => .swap p1 p2
  | .seq s1 s2 => .seq (invertStmt s2) (invertStmt s1)
  | .ifEnsure c s1 s2 q => .ifEnsure q (invertStmt s1) (invertStmt s2) c
  | .forRange v lo hi asc body => .forRange v lo hi (!asc) (invertStmt body)

/-- **Theorem 1a (`sc_rev_involution`):** Syntactic inversion is an exact
    involution: `invertStmt (invertStmt s) = s`. -/
theorem sc_rev_involution (s : RevStmt) : invertStmt (invertStmt s) = s := by
  induction s with
  | addAssign _ _ => rfl
  | subAssign _ _ => rfl
  | xorAssign _ _ => rfl
  | swap _ _ => rfl
  | seq s1 s2 ih1 ih2 => simp [invertStmt, ih1, ih2]
  | ifEnsure c s1 s2 q ih1 ih2 => simp [invertStmt, ih1, ih2]
  | forRange v lo hi asc body ih => cases asc <;> simp [invertStmt, ih]

/-- Write footprint places of a statement. -/
def RevStmt.writes : RevStmt → List Place
  | .addAssign p _ => [p]
  | .subAssign p _ => [p]
  | .xorAssign p _ => [p]
  | .swap p1 p2 => [p1, p2]
  | .seq s1 s2 => s1.writes ++ s2.writes
  | .ifEnsure _ s1 s2 _ => s1.writes ++ s2.writes
  | .forRange _ _ _ _ body => body.writes

/- Big-step reversible semantics `evalRev`. -/
mutual
  def evalForAsc (ρ : Env) (v : Nat) : Int → Nat → RevStmt → Store → Option Store
    | _, 0, _, σ => some σ
    | i, n + 1, body, σ =>
        match evalRev (ρ.set v i) body σ with
        | some σ1 => evalForAsc ρ v (i + 1) n body σ1
        | none => none

  def evalForDesc (ρ : Env) (v : Nat) : Int → Nat → RevStmt → Store → Option Store
    | _, 0, _, σ => some σ
    | i, n + 1, body, σ =>
        match evalForDesc ρ v (i + 1) n body σ with
        | some σ1 => evalRev (ρ.set v i) body σ1
        | none => none

  def evalRev (ρ : Env) : RevStmt → Store → Option Store
    | .addAssign p e, σ =>
        let idx := p.eval ρ
        some (σ.set idx (σ idx + e.eval ρ σ))
    | .subAssign p e, σ =>
        let idx := p.eval ρ
        some (σ.set idx (σ idx - e.eval ρ σ))
    | .xorAssign p e, σ =>
        let idx := p.eval ρ
        some (σ.set idx (σ idx ^^^ e.eval ρ σ))
    | .swap p1 p2, σ =>
        let i1 := p1.eval ρ
        let i2 := p2.eval ρ
        let v1 := σ i1
        let v2 := σ i2
        some ((σ.set i1 v2).set i2 v1)
    | .seq s1 s2, σ =>
        match evalRev ρ s1 σ with
        | some σ1 => evalRev ρ s2 σ1
        | none => none
    | .ifEnsure c s1 s2 q, σ =>
        if c.eval ρ σ then
          match evalRev ρ s1 σ with
          | some σ' => if q.eval ρ σ' then some σ' else none
          | none => none
        else
          match evalRev ρ s2 σ with
          | some σ' => if !(q.eval ρ σ') then some σ' else none
          | none => none
    | .forRange v lo hi asc body, σ =>
        let n : Nat := if lo ≤ hi then (hi - lo).toNat else 0
        if asc then evalForAsc ρ v lo n body σ
        else evalForDesc ρ v lo n body σ
end

/-- `CoreLintOK`: decidable syntactic well-formedness checker (`E356` / `E357`).
    Enforces non-aliasing read/write footprints (`E356`) and swap disjointness. -/
def CoreLintOK : RevStmt → Bool
  | .addAssign p e => e.reads.all (PlaceDisjoint p)
  | .subAssign p e => e.reads.all (PlaceDisjoint p)
  | .xorAssign p e => e.reads.all (PlaceDisjoint p)
  | .swap p1 p2 => PlaceDisjoint p1 p2
  | .seq s1 s2 => CoreLintOK s1 && CoreLintOK s2
  | .ifEnsure _ s1 s2 _ => CoreLintOK s1 && CoreLintOK s2
  | .forRange _ _ _ _ body => CoreLintOK body

/-- Semantic well-formedness predicate `WellTypedRev` parameterized by an
    environment `ρ` (implied by `CoreLintOK`). -/
def WellTypedRev (ρ : Env) : RevStmt → Prop
  | .addAssign p e => ∀ q ∈ e.reads, p.eval ρ ≠ q.eval ρ
  | .subAssign p e => ∀ q ∈ e.reads, p.eval ρ ≠ q.eval ρ
  | .xorAssign p e => ∀ q ∈ e.reads, p.eval ρ ≠ q.eval ρ
  | .swap p1 p2 => p1.eval ρ ≠ p2.eval ρ
  | .seq s1 s2 => WellTypedRev ρ s1 ∧ WellTypedRev ρ s2
  | .ifEnsure _ s1 s2 _ => WellTypedRev ρ s1 ∧ WellTypedRev ρ s2
  | .forRange v _ _ _ body => ∀ i : Int, WellTypedRev (ρ.set v i) body

theorem coreLint_implies_wellTyped (s : RevStmt) (h : CoreLintOK s = true) :
    ∀ ρ : Env, WellTypedRev ρ s := by
  induction s with
  | addAssign p e =>
    intro ρ q hq
    simp only [CoreLintOK, List.all_eq_true] at h
    exact place_disjoint_sound p q (h q hq) ρ
  | subAssign p e =>
    intro ρ q hq
    simp only [CoreLintOK, List.all_eq_true] at h
    exact place_disjoint_sound p q (h q hq) ρ
  | xorAssign p e =>
    intro ρ q hq
    simp only [CoreLintOK, List.all_eq_true] at h
    exact place_disjoint_sound p q (h q hq) ρ
  | swap p1 p2 =>
    intro ρ
    simp only [CoreLintOK] at h
    exact place_disjoint_sound p1 p2 h ρ
  | seq s1 s2 ih1 ih2 =>
    intro ρ
    simp only [CoreLintOK, Bool.and_eq_true] at h
    exact ⟨ih1 h.1 ρ, ih2 h.2 ρ⟩
  | ifEnsure _ s1 s2 _ ih1 ih2 =>
    intro ρ
    simp only [CoreLintOK, Bool.and_eq_true] at h
    exact ⟨ih1 h.1 ρ, ih2 h.2 ρ⟩
  | forRange v _ _ _ body ih =>
    intro ρ i
    simp only [CoreLintOK] at h
    exact ih h (ρ.set v i)

theorem wellTyped_invert (ρ : Env) (s : RevStmt) (h : WellTypedRev ρ s) :
    WellTypedRev ρ (invertStmt s) := by
  induction s generalizing ρ with
  | addAssign _ _ => exact h
  | subAssign _ _ => exact h
  | xorAssign _ _ => exact h
  | swap _ _ => exact h
  | seq _ _ ih1 ih2 => exact ⟨ih2 ρ h.2, ih1 ρ h.1⟩
  | ifEnsure _ _ _ _ ih1 ih2 => exact ⟨ih1 ρ h.1, ih2 ρ h.2⟩
  | forRange v _ _ _ _ ih =>
    intro i
    exact ih (ρ.set v i) (h i)

private theorem word_add_sub_cancel (a b : Word) : a + b - b = a := by
  rw [BitVec.add_sub_cancel]

private theorem word_sub_add_cancel (a b : Word) : a - b + b = a := by
  rw [BitVec.sub_add_cancel]

private theorem word_xor_cancel (a b : Word) : (a ^^^ b) ^^^ b = a := by
  rw [BitVec.xor_assoc, BitVec.xor_self, BitVec.xor_zero]

private theorem addAssign_invert (ρ : Env) (p : Place) (e : RExpr) (σ : Store)
    (h : ∀ q ∈ e.reads, p.eval ρ ≠ q.eval ρ) :
    let idx := p.eval ρ
    let σ' := σ.set idx (σ idx + e.eval ρ σ)
    σ'.set idx (σ' idx - e.eval ρ σ') = σ := by
  intro idx σ'
  have he : e.eval ρ σ' = e.eval ρ σ := by
    apply RExpr.eval_frame
    intro q hq
    exact Store.get_set_ne σ idx (q.eval ρ) _ (h q hq).symm
  rw [he]
  have hget : σ' idx = σ idx + e.eval ρ σ := Store.get_set_same σ idx _
  rw [hget, word_add_sub_cancel, Store.set_set_same, Store.set_set_id]

private theorem subAssign_invert (ρ : Env) (p : Place) (e : RExpr) (σ : Store)
    (h : ∀ q ∈ e.reads, p.eval ρ ≠ q.eval ρ) :
    let idx := p.eval ρ
    let σ' := σ.set idx (σ idx - e.eval ρ σ)
    σ'.set idx (σ' idx + e.eval ρ σ') = σ := by
  intro idx σ'
  have he : e.eval ρ σ' = e.eval ρ σ := by
    apply RExpr.eval_frame
    intro q hq
    exact Store.get_set_ne σ idx (q.eval ρ) _ (h q hq).symm
  rw [he]
  have hget : σ' idx = σ idx - e.eval ρ σ := Store.get_set_same σ idx _
  rw [hget, word_sub_add_cancel, Store.set_set_same, Store.set_set_id]

private theorem xorAssign_invert (ρ : Env) (p : Place) (e : RExpr) (σ : Store)
    (h : ∀ q ∈ e.reads, p.eval ρ ≠ q.eval ρ) :
    let idx := p.eval ρ
    let σ' := σ.set idx (σ idx ^^^ e.eval ρ σ)
    σ'.set idx (σ' idx ^^^ e.eval ρ σ') = σ := by
  intro idx σ'
  have he : e.eval ρ σ' = e.eval ρ σ := by
    apply RExpr.eval_frame
    intro q hq
    exact Store.get_set_ne σ idx (q.eval ρ) _ (h q hq).symm
  rw [he]
  have hget : σ' idx = σ idx ^^^ e.eval ρ σ := Store.get_set_same σ idx _
  rw [hget, word_xor_cancel, Store.set_set_same, Store.set_set_id]

private theorem swap_invert (ρ : Env) (p1 p2 : Place) (σ : Store)
    (h : p1.eval ρ ≠ p2.eval ρ) :
    let i1 := p1.eval ρ
    let i2 := p2.eval ρ
    let σ' := (σ.set i1 (σ i2)).set i2 (σ i1)
    (σ'.set i1 (σ' i2)).set i2 (σ' i1) = σ := by
  intro i1 i2 σ'
  have hi2 : σ' i2 = σ i1 := Store.get_set_same _ i2 _
  have hi1 : σ' i1 = σ i2 := by
    have h1 : σ' i1 = (σ.set i1 (σ i2)) i1 := Store.get_set_ne _ i2 i1 _ h
    rw [h1, Store.get_set_same]
  funext k
  by_cases hk2 : k = i2
  · subst hk2; simp [Store.set, h.symm, hi1]
  · by_cases hk1 : k = i1
    · subst hk1; simp [Store.set, hk2, hi2]
    · simp [Store.set, hk1, hk2, σ']

/-- **Theorem 1b (`sc_rev_bijection`):**
    For every well-typed `SC_rev` statement `s` and store `σ`, if `s` succeeds
    and produces `σ'`, then `invertStmt s` succeeds on `σ'` and recovers `σ`
    bit-identically. -/
theorem sc_rev_bijection (ρ : Env) (s : RevStmt) (σ σ' : Store)
    (hwf : WellTypedRev ρ s)
    (heval : evalRev ρ s σ = some σ') :
    evalRev ρ (invertStmt s) σ' = some σ := by
  induction s generalizing ρ σ σ' with
  | addAssign p e =>
    simp only [evalRev, Option.some.injEq] at heval
    subst heval
    simp only [invertStmt, evalRev, Option.some.injEq]
    exact addAssign_invert ρ p e σ hwf
  | subAssign p e =>
    simp only [evalRev, Option.some.injEq] at heval
    subst heval
    simp only [invertStmt, evalRev, Option.some.injEq]
    exact subAssign_invert ρ p e σ hwf
  | xorAssign p e =>
    simp only [evalRev, Option.some.injEq] at heval
    subst heval
    simp only [invertStmt, evalRev, Option.some.injEq]
    exact xorAssign_invert ρ p e σ hwf
  | swap p1 p2 =>
    simp only [evalRev, Option.some.injEq] at heval
    subst heval
    simp only [invertStmt, evalRev, Option.some.injEq]
    exact swap_invert ρ p1 p2 σ hwf
  | seq s1 s2 ih1 ih2 =>
    simp only [evalRev] at heval
    cases h1 : evalRev ρ s1 σ with
    | none => simp [h1] at heval
    | some σ1 =>
      simp [h1] at heval
      simp only [invertStmt, evalRev]
      rw [ih2 ρ σ1 σ' hwf.2 heval]
      exact ih1 ρ σ σ1 hwf.1 h1
  | ifEnsure c s1 s2 q ih1 ih2 =>
    simp only [evalRev] at heval
    by_cases hc : c.eval ρ σ = true
    · simp only [hc, ↓reduceIte] at heval
      cases h1 : evalRev ρ s1 σ with
      | none => simp [h1] at heval
      | some σ1 =>
        simp only [h1] at heval
        by_cases hq : q.eval ρ σ1 = true
        · simp only [hq, ↓reduceIte, Option.some.injEq] at heval
          subst heval
          simp only [invertStmt, evalRev, hq, ↓reduceIte, ih1 ρ σ σ1 hwf.1 h1, hc]
        · simp [hq] at heval
    · have hcf : c.eval ρ σ = false := Bool.eq_false_iff.mpr hc
      simp only [hcf, Bool.false_eq_true, ↓reduceIte] at heval
      cases h2 : evalRev ρ s2 σ with
      | none => simp [h2] at heval
      | some σ1 =>
        simp only [h2] at heval
        by_cases hq : q.eval ρ σ1 = true
        · simp [hq] at heval
        · have hqf : q.eval ρ σ1 = false := Bool.eq_false_iff.mpr hq
          simp only [hqf, Bool.not_false, ↓reduceIte, Option.some.injEq] at heval
          subst heval
          simp only [invertStmt, evalRev, hqf, Bool.false_eq_true, ↓reduceIte,
            ih2 ρ σ σ1 hwf.2 h2, hcf, Bool.not_false]
  | forRange v lo hi asc body ih =>
    have hbody : ∀ i : Int, WellTypedRev (ρ.set v i) body := hwf
    clear hwf
    simp only [invertStmt, evalRev] at heval ⊢
    generalize (if lo ≤ hi then (hi - lo).toNat else 0) = n at heval ⊢
    cases asc
    · simp only [Bool.false_eq_true, ↓reduceIte] at heval
      simp only [Bool.not_false, ↓reduceIte]
      induction n generalizing lo σ σ' with
      | zero =>
        simp only [evalForDesc, Option.some.injEq] at heval
        simp [evalForAsc, heval]
      | succ n ihn =>
        simp only [evalForDesc] at heval
        cases hdesc : evalForDesc ρ v (lo + 1) n body σ with
        | none => simp [hdesc] at heval
        | some σ1 =>
          simp only [hdesc] at heval
          have hstep := ih (ρ.set v lo) σ1 σ' (hbody lo) heval
          have hrest := ihn (lo + 1) σ σ1 hdesc
          simp [evalForAsc, hstep, hrest]
    · simp only [↓reduceIte] at heval
      simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte]
      induction n generalizing lo σ σ' with
      | zero =>
        simp only [evalForAsc, Option.some.injEq] at heval
        simp [evalForDesc, heval]
      | succ n ihn =>
        simp only [evalForAsc] at heval
        cases hstep : evalRev (ρ.set v lo) body σ with
        | none => simp [hstep] at heval
        | some σ1 =>
          simp only [hstep] at heval
          have hrest := ihn (lo + 1) σ1 σ' heval
          have hinv := ih (ρ.set v lo) σ σ1 (hbody lo) hstep
          simp [evalForDesc, hrest, hinv]

/-- Symmetric inverse direction: `invertStmt s` inverted is `s` by `sc_rev_involution`. -/
theorem sc_rev_bijection_rev (ρ : Env) (s : RevStmt) (σ σ' : Store)
    (hwf : WellTypedRev ρ s)
    (heval : evalRev ρ (invertStmt s) σ' = some σ) :
    evalRev ρ s σ = some σ' := by
  have h := sc_rev_bijection ρ (invertStmt s) σ' σ (wellTyped_invert ρ s hwf) heval
  rwa [sc_rev_involution] at h

private theorem evalRev_preserves_slot (s : RevStmt) (x : Int) :
    ∀ (ρ : Env) (σ σ' : Store),
      (∀ (ρ' : Env), ∀ w ∈ s.writes, w.eval ρ' ≠ x) →
      evalRev ρ s σ = some σ' →
      σ' x = σ x := by
  induction s with
  | addAssign p e =>
    intro ρ σ σ' hx he
    simp only [evalRev, Option.some.injEq] at he; subst he
    exact Store.get_set_ne σ (p.eval ρ) x _ (hx ρ p (by simp [RevStmt.writes])).symm
  | subAssign p e =>
    intro ρ σ σ' hx he
    simp only [evalRev, Option.some.injEq] at he; subst he
    exact Store.get_set_ne σ (p.eval ρ) x _ (hx ρ p (by simp [RevStmt.writes])).symm
  | xorAssign p e =>
    intro ρ σ σ' hx he
    simp only [evalRev, Option.some.injEq] at he; subst he
    exact Store.get_set_ne σ (p.eval ρ) x _ (hx ρ p (by simp [RevStmt.writes])).symm
  | swap p1 p2 =>
    intro ρ σ σ' hx he
    simp only [evalRev, Option.some.injEq] at he; subst he
    have h1 : x ≠ p1.eval ρ := (hx ρ p1 (by simp [RevStmt.writes])).symm
    have h2 : x ≠ p2.eval ρ := (hx ρ p2 (by simp [RevStmt.writes])).symm
    simp [Store.set, h1, h2]
  | seq s1 s2 ih1 ih2 =>
    intro ρ σ σ' hx he
    simp only [evalRev] at he
    cases h1 : evalRev ρ s1 σ with
    | none => simp [h1] at he
    | some σ1 =>
      simp only [h1] at he
      have ha := ih2 ρ σ1 σ' (fun ρ' w hw => hx ρ' w (by simp [RevStmt.writes, hw])) he
      have hb := ih1 ρ σ σ1 (fun ρ' w hw => hx ρ' w (by simp [RevStmt.writes, hw])) h1
      exact ha.trans hb
  | ifEnsure c' s1 s2 q ih1 ih2 =>
    intro ρ σ σ' hx he
    simp only [evalRev] at he
    by_cases hc : c'.eval ρ σ = true
    · simp only [hc, ↓reduceIte] at he
      cases h1 : evalRev ρ s1 σ with
      | none => simp [h1] at he
      | some σ1 =>
        simp only [h1] at he
        by_cases hq : q.eval ρ σ1 = true
        · simp only [hq, ↓reduceIte, Option.some.injEq] at he; subst he
          exact ih1 ρ σ σ1 (fun ρ' w hw => hx ρ' w (by simp [RevStmt.writes, hw])) h1
        · simp [hq] at he
    · have hcf : c'.eval ρ σ = false := Bool.eq_false_iff.mpr hc
      simp only [hcf, Bool.false_eq_true, ↓reduceIte] at he
      cases h2 : evalRev ρ s2 σ with
      | none => simp [h2] at he
      | some σ1 =>
        simp only [h2] at he
        by_cases hq : q.eval ρ σ1 = true
        · simp [hq] at he
        · have hqf : q.eval ρ σ1 = false := Bool.eq_false_iff.mpr hq
          simp only [hqf, Bool.not_false, ↓reduceIte, Option.some.injEq] at he; subst he
          exact ih2 ρ σ σ1 (fun ρ' w hw => hx ρ' w (by simp [RevStmt.writes, hw])) h2
  | forRange v lo hi asc body ih =>
    intro ρ σ σ' hx he
    simp only [evalRev] at he
    have hbody : ∀ (ρ' : Env), ∀ w ∈ body.writes, w.eval ρ' ≠ x :=
      fun ρ' w hw => hx ρ' w (by simpa [RevStmt.writes] using hw)
    clear hx
    generalize (if lo ≤ hi then (hi - lo).toNat else 0) = n at he
    cases asc
    · simp only [Bool.false_eq_true, ↓reduceIte] at he
      induction n generalizing lo σ σ' with
      | zero =>
        simp only [evalForDesc, Option.some.injEq] at he; subst he; rfl
      | succ n ihn =>
        simp only [evalForDesc] at he
        cases hd : evalForDesc ρ v (lo + 1) n body σ with
        | none => simp [hd] at he
        | some σ1 =>
          simp only [hd] at he
          have h1 := ih (ρ.set v lo) σ1 σ' hbody he
          have h2 := ihn (lo + 1) σ σ1 hd
          exact h1.trans h2
    · simp only [↓reduceIte] at he
      induction n generalizing lo σ σ' with
      | zero =>
        simp only [evalForAsc, Option.some.injEq] at he; subst he; rfl
      | succ n ihn =>
        simp only [evalForAsc] at he
        cases hs : evalRev (ρ.set v lo) body σ with
        | none => simp [hs] at he
        | some σ1 =>
          simp only [hs] at he
          have h1 := ihn (lo + 1) σ1 σ' he
          have h2 := ih (ρ.set v lo) σ σ1 hbody hs
          exact h1.trans h2

/-- **Theorem 1c (Ruling 1 Disjoint-Predicate Auto-Ensure Soundness):**
    If every write in `s` is disjoint from every read of condition `c`,
    executing `s` preserves the truth value of `c` identically, justifying
    automatic elaboration `if c { s1 } else { s2 } => ... ensure c`. -/
theorem evalRev_preserves_disjoint_cond (ρ : Env) (s : RevStmt) (c : RCond) (σ σ' : Store)
    (hdisj : ∀ (ρ' : Env), ∀ w ∈ s.writes, ∀ r ∈ c.reads, w.eval ρ' ≠ r.eval ρ)
    (heval : evalRev ρ s σ = some σ') :
    c.eval ρ σ' = c.eval ρ σ := by
  apply RCond.eval_frame
  intro r hr
  exact evalRev_preserves_slot s (r.eval ρ) ρ σ σ' (fun ρ' w hw => hdisj ρ' w hw r hr) heval

/-- **Theorem 4 (`qlift_rn_determinism` — Disjoint-Footprint Lifting Soundness):**
    Any pure deterministic function `g : Word → Word` (modeling non-injective
    nonlinear `.rn.f64` physics quantized via `qlift_rn`) on a disjoint read slot
    induces an exact bijection under `+=`, `-=`, and `^=`. -/
theorem qlift_rn_determinism (g : Word → Word) (ρ : Env) (σ : Store)
    (rwIdx wrIdx : Int) (hne : wrIdx ≠ rwIdx) :
    (let sAdd := RevStmt.addAssign (.slot wrIdx) (.qlift g (.read (.slot rwIdx)))
     ∃ σ', evalRev ρ sAdd σ = some σ' ∧ evalRev ρ (invertStmt sAdd) σ' = some σ) ∧
    (let sSub := RevStmt.subAssign (.slot wrIdx) (.qlift g (.read (.slot rwIdx)))
     ∃ σ', evalRev ρ sSub σ = some σ' ∧ evalRev ρ (invertStmt sSub) σ' = some σ) ∧
    (let sXor := RevStmt.xorAssign (.slot wrIdx) (.qlift g (.read (.slot rwIdx)))
     ∃ σ', evalRev ρ sXor σ = some σ' ∧ evalRev ρ (invertStmt sXor) σ' = some σ) := by
  dsimp only
  refine ⟨?_, ?_, ?_⟩
  · refine ⟨σ.set wrIdx (σ wrIdx + g (σ rwIdx)), ?_, ?_⟩
    · simp only [evalRev, Place.eval, RExpr.eval]
    · apply sc_rev_bijection ρ _ σ _
      · intro q hq
        simp only [RExpr.reads, List.mem_singleton] at hq
        subst hq
        simpa [Place.eval] using hne
      · simp only [evalRev, Place.eval, RExpr.eval]
  · refine ⟨σ.set wrIdx (σ wrIdx - g (σ rwIdx)), ?_, ?_⟩
    · simp only [evalRev, Place.eval, RExpr.eval]
    · apply sc_rev_bijection ρ _ σ _
      · intro q hq
        simp only [RExpr.reads, List.mem_singleton] at hq
        subst hq
        simpa [Place.eval] using hne
      · simp only [evalRev, Place.eval, RExpr.eval]
  · refine ⟨σ.set wrIdx (σ wrIdx ^^^ g (σ rwIdx)), ?_, ?_⟩
    · simp only [evalRev, Place.eval, RExpr.eval]
    · apply sc_rev_bijection ρ _ σ _
      · intro q hq
        simp only [RExpr.reads, List.mem_singleton] at hq
        subst hq
        simpa [Place.eval] using hne
      · simp only [evalRev, Place.eval, RExpr.eval]

/-! ## 3. Biological Temporal Seal & Counterfactual Store Preservation (Theorems 2 & 5) -/

/-- `BiologicalStore` pairing exact algebraic registers with an irrevocable
    biological seal latch (`Revivable<T>`, retiring the 2026-07-25 `revivable.sio`
    copy-buffer debt). -/
structure BiologicalStore where
  regs : Store
  «seal» : Bool

def sealIrrevocable (bs : BiologicalStore) : BiologicalStore :=
  { bs with «seal» := true }

def stepBiological (ρ : Env) (s : RevStmt) (triggerSeal : Store → Bool)
    (bs : BiologicalStore) : Option BiologicalStore :=
  match evalRev ρ s bs.regs with
  | some regs' => some { regs := regs', «seal» := bs.«seal» || triggerSeal regs' }
  | none => none

/-- **Theorem 5a (`temporal_seal_monotone`):**
    Every forward biological transition preserves `seal = true → seal' = true`. -/
theorem temporal_seal_monotone (ρ : Env) (s : RevStmt) (triggerSeal : Store → Bool)
    (bs bs' : BiologicalStore)
    (hstep : stepBiological ρ s triggerSeal bs = some bs')
    (hsealed : bs.«seal» = true) :
    bs'.«seal» = true := by
  unfold stepBiological at hstep
  cases he : evalRev ρ s bs.regs with
  | none => simp [he] at hstep
  | some regs' =>
    simp only [he, Option.some.injEq] at hstep
    subst hstep
    simp [hsealed]

theorem sealIrrevocable_sets_seal (bs : BiologicalStore) :
    (sealIrrevocable bs).«seal» = true := rfl

inductive RevErr where
  | e355SealViolation
  | evalFailed
  deriving DecidableEq, Repr

/-- Live biological rollback (`rollback_revivable`): executes the syntactic
    inverse only when `seal = false`; refuses with `E359` when sealed. -/
def rollbackRevivable (ρ : Env) (s : RevStmt) (bs : BiologicalStore) :
    Except RevErr BiologicalStore :=
  if bs.«seal» then .error .e355SealViolation
  else match evalRev ρ (invertStmt s) bs.regs with
    | some regs' => .ok { regs := regs', «seal» := false }
    | none => .error .evalFailed

/-- **Theorem 5b (`rollback_refused_when_sealed`, E359):**
    Live `rollback_revivable` refuses with `e355SealViolation` whenever `seal = true`. -/
theorem rollback_refused_when_sealed (ρ : Env) (s : RevStmt) (bs : BiologicalStore)
    (hsealed : bs.«seal» = true) :
    rollbackRevivable ρ s bs = .error .e355SealViolation := by
  simp [rollbackRevivable, hsealed]

/-- Forward execution of an observation/intervention trajectory. -/
def applySeq (step : Env → RevStmt) : List Env → Store → Option Store
  | [], σ => some σ
  | u :: us, σ =>
      match evalRev u (step u) σ with
      | some σ1 => applySeq step us σ1
      | none => none

/-- Backward adjoint execution of an observation/intervention trajectory. -/
def invertSeq (step : Env → RevStmt) : List Env → Store → Option Store
  | [], σ => some σ
  | u :: us, σ =>
      match invertSeq step us σ with
      | some σ1 => evalRev u (invertStmt (step u)) σ1
      | none => none

theorem applySeq_invertSeq (step : Env → RevStmt) (hwf : ∀ u, WellTypedRev u (step u))
    (us : List Env) (σ σ' : Store) (h : applySeq step us σ = some σ') :
    invertSeq step us σ' = some σ := by
  induction us generalizing σ σ' with
  | nil =>
    simp only [applySeq, Option.some.injEq] at h
    simp [invertSeq, h]
  | cons u us ih =>
    simp only [applySeq] at h
    cases h1 : evalRev u (step u) σ with
    | none => simp [h1] at h
    | some σ1 =>
      simp only [h1] at h
      simp only [invertSeq]
      rw [ih σ1 σ' h]
      exact sc_rev_bijection u (step u) σ σ1 (hwf u) h1

theorem invertSeq_applySeq (step : Env → RevStmt) (hwf : ∀ u, WellTypedRev u (step u))
    (us : List Env) (σ σ' : Store) (h : invertSeq step us σ = some σ') :
    applySeq step us σ' = some σ := by
  induction us generalizing σ σ' with
  | nil =>
    simp only [invertSeq, Option.some.injEq] at h
    simp [applySeq, h]
  | cons u us ih =>
    simp only [invertSeq] at h
    cases h1 : invertSeq step us σ with
    | none => simp [h1] at h
    | some σ1 =>
      simp only [h1] at h
      simp only [applySeq]
      have hstep : evalRev u (step u) σ' = some σ1 :=
        sc_rev_bijection_rev u (step u) σ' σ1 (hwf u) h
      rw [hstep]
      exact ih σ σ1 h1

/-- Pearl Rung-3 4-phase in-place `counterfactual` execution (ADR-037 §7):
    (1) Abduction (`invertSeq` over observed history),
    (2) Action (`applySeq` over intervened regimen),
    (3) Prediction (`probe st_cf`),
    (4) Restoration (`invertSeq` intervention + `applySeq` observed history).
    Runs in `O(1)` memory without snapshots and succeeds even when `seal = true`. -/
def evalCounterfactual {α : Type} (step : Env → RevStmt) (obs iv : List Env)
    (probe : Store → α) (bs : BiologicalStore) : Option (α × BiologicalStore) :=
  match invertSeq step obs bs.regs with
  | none => none
  | some stK =>
      match applySeq step iv stK with
      | none => none
      | some stCf =>
          let result := probe stCf
          match invertSeq step iv stCf with
          | none => none
          | some stK' =>
              match applySeq step obs stK' with
              | none => none
              | some stAfter => some (result, { regs := stAfter, «seal» := bs.«seal» })

/-- **Theorem 2 (`counterfactual_store_preservation`):**
    `evalCounterfactual` returns `probe st_cf` while leaving the ambient
    `BiologicalStore` bit-identical (`bsAfter = bs`), even if `bs.seal = true`. -/
theorem counterfactual_store_preservation {α : Type} (step : Env → RevStmt)
    (hwf : ∀ u, WellTypedRev u (step u))
    (obs iv : List Env) (probe : Store → α) (bs bsAfter : BiologicalStore) (out : α)
    (hcf : evalCounterfactual step obs iv probe bs = some (out, bsAfter)) :
    bsAfter = bs ∧
      (∃ stK stCf, invertSeq step obs bs.regs = some stK ∧
        applySeq step iv stK = some stCf ∧ out = probe stCf) := by
  unfold evalCounterfactual at hcf
  cases h1 : invertSeq step obs bs.regs with
  | none => simp [h1] at hcf
  | some stK =>
    simp only [h1] at hcf
    cases h2 : applySeq step iv stK with
    | none => simp [h2] at hcf
    | some stCf =>
      simp only [h2] at hcf
      have hinv : invertSeq step iv stCf = some stK :=
        applySeq_invertSeq step hwf iv stK stCf h2
      have hfwd : applySeq step obs stK = some bs.regs :=
        invertSeq_applySeq step hwf obs bs.regs stK h1
      simp only [hinv, hfwd, Option.some.injEq, Prod.mk.injEq] at hcf
      rcases hcf with ⟨hout, hbs⟩
      subst hbs
      exact ⟨rfl, stK, stCf, rfl, h2, hout.symm⟩

/-! ## 4. Zero-Divisor Algebraic Non-Interference (Theorem 3) -/

/-- 16D Sedenion state vector. -/
abbrev Sedenion16 := Fin 16 → Int

/-- 32D Pathion state vector. -/
abbrev Pathion32 := Fin 32 → Int

def Sedenion16.add (a b : Sedenion16) : Sedenion16 := fun i => a i + b i

def Pathion32.add (a b : Pathion32) : Pathion32 := fun i => a i + b i

/-- Linear clinical readout projection `πClin` over a finite-dimensional
    Cayley-Dickson array (`Fin n → Int`) defined by a weight matrix `W`. -/
def piClin {n m : Nat} (W : Fin m → Fin n → Int) (st : Fin n → Int) : Fin m → Int :=
  fun k => (List.finRange n).foldl (fun acc j => acc + W k j * st j) 0

private theorem foldl_add_linear {n : Nat} (f g : Fin n → Int) (xs : List (Fin n)) (a b : Int) :
    xs.foldl (fun acc j => acc + (f j + g j)) (a + b) =
      xs.foldl (fun acc j => acc + f j) a + xs.foldl (fun acc j => acc + g j) b := by
  induction xs generalizing a b with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.foldl_cons]
    have hstep : a + b + (f x + g x) = (a + f x) + (b + g x) := by omega
    rw [hstep]
    exact ih (a + f x) (b + g x)

theorem piClin_add {n m : Nat} (W : Fin m → Fin n → Int) (st δ : Fin n → Int) :
    piClin W (fun i => st i + δ i) = fun k => piClin W st k + piClin W δ k := by
  funext k
  unfold piClin
  have hlin : (List.finRange n).foldl (fun acc j => acc + W k j * (st j + δ j)) 0 =
      (List.finRange n).foldl (fun acc j => acc + (W k j * st j + W k j * δ j)) (0 + 0) := by
    refine congrArg (fun f => (List.finRange n).foldl f 0) ?_
    funext acc j
    rw [Int.mul_add]
  rw [hlin]
  exact foldl_add_linear (fun j => W k j * st j) (fun j => W k j * δ j) (List.finRange n) 0 0

/-- **Theorem 3 (`zd_clinical_noninterference`):**
    If right-annihilator coordinates `δ` satisfy `piClin W δ = 0`, then
    perturbing any Sedenion16 or Pathion32 state by `δ` leaves the protected
    clinical readout `piClin W` identically unchanged. -/
theorem zd_clinical_noninterference {n m : Nat} (W : Fin m → Fin n → Int)
    (st δ : Fin n → Int)
    (hann : ∀ k : Fin m, piClin W δ k = 0) :
    piClin W (fun i => st i + δ i) = piClin W st := by
  rw [piClin_add]
  funext k
  rw [hann k, Int.add_zero]

/-- Specialized Sedenion16 clinical readout `(e6 + e15)` channel (`s[6] + s[15]`
    from `sedenion_adaptation.sio` / `sequence.sio`). -/
def piClinSedenion (st : Sedenion16) : Int := st ⟨6, by decide⟩ + st ⟨15, by decide⟩

theorem zd_sedenion_noninterference (st δ : Sedenion16)
    (hann : piClinSedenion δ = 0) :
    piClinSedenion (Sedenion16.add st δ) = piClinSedenion st := by
  unfold piClinSedenion Sedenion16.add at *
  omega

/-- Concrete dark-fiber perturbation `δ = e6 - e15 + e4 + e13` annihilated by
    `piClinSedenion` (`δ[6] + δ[15] = 0`). -/
def sedenionDarkDelta : Sedenion16
  | ⟨4, _⟩ => 1
  | ⟨6, _⟩ => 1
  | ⟨13, _⟩ => 1
  | ⟨15, _⟩ => -1
  | _ => 0

example : piClinSedenion sedenionDarkDelta = 0 := by decide

/-! ## 5. ADR-032 Amendment A1 Bridge to SCCore (`ObsKey` vs Spoofed `author`) -/

section SCCoreBridge

open SCCore

def obsKeyExpr (n : Nat) (lo hi : Int) (d r : Nat) : Expr :=
  .knight n lo hi (.occurrence (.io d r))

def authorKeyExpr (n : Nat) (lo hi : Int) (a : Nat) : Expr :=
  .knight n lo hi (.occurrence (.author a))

theorem obskey_normF_empty (n d r : Nat) :
    normF [(.occurrence n (.io d r), 1), (.occurrence n (.io d r), -1)] = [] := by
  simp [normF, Src.releasing, insertR]

private theorem typeOf_obsKey (fns : List Expr) (fuel : Nat) (Γ : List (Nat × Ty))
    (p : List Nat) (n d r : Nat) (lo hi : Int) (hle : lo ≤ hi) :
    typeOf [] fns (fuel + 1) Γ [] p (obsKeyExpr n lo hi d r) =
      some (.kn (.known []) (.known [.occurrence n (.io d r)])
        (some [(.occurrence n (.io d r), 1)])) := by
  simp [typeOf, obsKeyExpr, hle, Ident.src]

private theorem typeOf_authorKey (fns : List Expr) (fuel : Nat) (Γ : List (Nat × Ty))
    (p : List Nat) (n a : Nat) (lo hi : Int) (hle : lo ≤ hi) :
    typeOf [] fns (fuel + 1) Γ [] p (authorKeyExpr n lo hi a) =
      some (.kn (.known []) (.known [.occurrence n (.author a)])
        (some [(.occurrence n (.author a), 1)])) := by
  simp [typeOf, authorKeyExpr, hle, Ident.src]

private theorem typeOf_add_of {fns : List Expr} {fuel : Nat} {Γ : List (Nat × Ty)}
    {p : List Nat} {a b : Expr} {ta tb tr : Ty}
    (ha : typeOf [] fns fuel Γ [] p a = some ta)
    (hb : typeOf [] fns fuel Γ [] p b = some tb)
    (ht : tyAdd ta tb = some tr) :
    typeOf [] fns (fuel + 1) Γ [] p (.add a b) = some tr := by
  simp [typeOf, ha, hb, ht]

private theorem typeOf_sub_of {fns : List Expr} {fuel : Nat} {Γ : List (Nat × Ty)}
    {p : List Nat} {a b : Expr} {ta tb tb' tr : Ty}
    (ha : typeOf [] fns fuel Γ [] p a = some ta)
    (hb : typeOf [] fns fuel Γ [] p b = some tb)
    (hs : tyScale (-1) tb = some tb')
    (ht : tyAdd ta tb' = some tr) :
    typeOf [] fns (fuel + 1) Γ [] p (.sub a b) = some tr := by
  simp [typeOf, ha, hb, hs, ht]

private theorem typeOf_require_of {fns : List Expr} {fuel : Nat} {Γ : List (Nat × Ty)}
    {p : List Nat} {a : Expr} {A K : SSet} {f : Option LinF}
    (ha : typeOf [] fns fuel Γ [] p a = some (.kn A K f)) :
    typeOf [] fns (fuel + 1) Γ [] p (.require a) =
      if reqOK K f then some .num else none := by
  simp [typeOf, ha]

/-- **Theorem 6a (`obskey_forward_invert_releases`):**
    Adding `knight n lo hi (.occurrence (.io d r))` and subtracting the same
    `ObsKey` during `invert` reduces `normF` to `[]` (`live = false`) and
    releases `require` (`typeOf ... = some .num`) for any Knightian-free
    accumulator `acc`. -/
theorem obskey_forward_invert_releases (fns : List Expr) (fuel : Nat) (Γ : List (Nat × Ty))
    (p : List Nat) (acc : Expr) (A : SSet) (n d r : Nat) (lo hi : Int)
    (hle : lo ≤ hi)
    (hacc : typeOf [] fns (fuel + 1) Γ [] p acc = some (.kn A (.known []) (some []))) :
    normF [(.occurrence n (.io d r), 1), (.occurrence n (.io d r), -1)] = [] ∧
    live [(.occurrence n (.io d r), 1), (.occurrence n (.io d r), -1)] = false ∧
    typeOf [] fns (fuel + 4) Γ [] p
      (.require (.sub (.add acc (obsKeyExpr n lo hi d r)) (obsKeyExpr n lo hi d r))) =
        some .num := by
  refine ⟨obskey_normF_empty n d r, ?_, ?_⟩
  · simp [live, obskey_normF_empty]
  · have hk1 := typeOf_obsKey fns fuel Γ p n d r lo hi hle
    have hk2 := typeOf_obsKey fns (fuel + 1) Γ p n d r lo hi hle
    have hadd := typeOf_add_of hacc hk1 (by simp [tyAdd, appF, SSet.join]; rfl)
    have hsub := typeOf_sub_of hadd hk2 (by simp [tyScale, scaleF]; rfl)
      (by simp [tyAdd, appF, SSet.join]; rfl)
    have hl : live [(.occurrence n (.io d r), 1), (.occurrence n (.io d r), -1)] = false := by
      simp [live, obskey_normF_empty]
    rw [typeOf_require_of hsub]
    simp [reqOK, hl]

/-- **Theorem 6b (`author_forward_invert_never_releases`):**
    Performing the exact same forward-add and invert-subtract with a spoofed
    `author` key never cancels on `normF`, remains `live = true` (via
    `SCCore.author_never_releases`), and is refused by `require` (`none`). -/
theorem author_forward_invert_never_releases (fns : List Expr) (fuel : Nat) (Γ : List (Nat × Ty))
    (p : List Nat) (acc : Expr) (A : SSet) (n a : Nat) (lo hi : Int)
    (hle : lo ≤ hi)
    (hacc : typeOf [] fns (fuel + 1) Γ [] p acc = some (.kn A (.known []) (some []))) :
    live [(.occurrence n (.author a), 1), (.occurrence n (.author a), -1)] = true ∧
    normF [(.occurrence n (.author a), 1), (.occurrence n (.author a), -1)] ≠ [] ∧
    typeOf [] fns (fuel + 4) Γ [] p
      (.require (.sub (.add acc (authorKeyExpr n lo hi a)) (authorKeyExpr n lo hi a))) =
        none := by
  have hlive : live [(.occurrence n (.author a), 1), (.occurrence n (.author a), -1)] = true := by
    apply author_never_releases
    · intro e he
      simp only [List.mem_cons, List.not_mem_nil, or_false] at he
      rcases he with rfl | rfl <;> rfl
    · exact ⟨(.occurrence n (.author a), 1), by simp, by simp⟩
  have hne : normF [(.occurrence n (.author a), 1), (.occurrence n (.author a), -1)] ≠ [] := by
    intro hnil
    have hfalse : live [(.occurrence n (.author a), 1), (.occurrence n (.author a), -1)] = false := by
      simp [live, hnil]
    rw [hlive] at hfalse
    cases hfalse
  refine ⟨hlive, hne, ?_⟩
  have hk1 := typeOf_authorKey fns fuel Γ p n a lo hi hle
  have hk2 := typeOf_authorKey fns (fuel + 1) Γ p n a lo hi hle
  have hadd := typeOf_add_of hacc hk1 (by simp [tyAdd, appF, SSet.join]; rfl)
  have hsub := typeOf_sub_of hadd hk2 (by simp [tyScale, scaleF]; rfl)
    (by simp [tyAdd, appF, SSet.join]; rfl)
  have hkne : SSet.known [Src.occurrence n (Key.author a), Src.occurrence n (Key.author a)] ≠
      SSet.known [] := by
    intro h
    cases h
  rw [typeOf_require_of hsub]
  simp [reqOK, hlive, hkne]

end SCCoreBridge

/-! ## 6. Core Lint vs. Semantic Refinement Discriminant (ADR-032 Decision 4) -/

/-- Good statement: `s[0] += 1`. -/
def sGoodDiscriminant : RevStmt := .addAssign (.slot 0) (.const 1)

/-- Corrupted statement: `s[0] += 2` (syntactically well-typed, breaks inverse symmetry). -/
def sCorruptDiscriminant : RevStmt := .addAssign (.slot 0) (.const 2)

/-- **ADR-032 Decision 4 Discriminant (`lint_vs_refinement_discriminant`):**
    Constructs `(sGoodDiscriminant, sCorruptDiscriminant)` such that `CoreLintOK`
    and `WellTypedRev` PASS on `sCorruptDiscriminant`, while semantic bijection
    against `invertStmt sGoodDiscriminant` FAILS. -/
theorem lint_vs_refinement_discriminant :
    CoreLintOK sCorruptDiscriminant = true ∧
    (∀ ρ : Env, WellTypedRev ρ sCorruptDiscriminant) ∧
    ∃ (ρ : Env) (σ σ' : Store),
      evalRev ρ sCorruptDiscriminant σ = some σ' ∧
      evalRev ρ (invertStmt sGoodDiscriminant) σ' ≠ some σ := by
  refine ⟨rfl, ?_, ?_⟩
  · intro ρ q hq
    simp [sCorruptDiscriminant, RExpr.reads] at hq
  · refine ⟨fun _ => 0, fun _ => 0, Store.set (fun _ => 0) 0 2,
      by simp [sCorruptDiscriminant, evalRev, Place.eval, RExpr.eval], ?_⟩
    intro heq
    simp only [sGoodDiscriminant, invertStmt, evalRev, Option.some.injEq] at heq
    have h0 := congrFun heq 0
    simp [Store.set, Place.eval, RExpr.eval] at h0

end Sounio.SCRev
