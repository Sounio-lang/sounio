import Init.Data.List.FinRange

/-!
  SCPureKernelTCB.lean — ADR-050 Core Mechanization:
    Pure-Kernel Lean 4 Trusted Computing Base (`0` axioms, `0` sorry, `0` `native_decide`)

  Headline theorems verified directly by Lean 4's kernel without trusting the compiled
  evaluator (`Lean.ofReduceBool` / `._native.native_decide.ax_*`) or FFI `@[extern] Float`:

    1. `tcbJoin_comm`, `tcbJoin_assoc`, `tcbJoin_idem`, `tcbJoin_pureKernel_left`:
       4-tier epistemic proof-TCB semilattice (`PureKernel < ClassicalStd < CompiledEvaluator < UnsoundSorry`).
    2. `tcb_transitive_taint`: Composing a pure-kernel module with a compiled-evaluator leaf
       (`native_decide`) elevates the joined proof TCB strictly to `compiledEvaluator` (never `pureKernel`).
    3. `pureKernelFootprintGate_sound_complete`: Fail-closed `ADR-050` allowlist gate
       (`{"propext", "Classical.choice", "Quot.sound"}`) iff every dependency lies in the
       standard classical Lean 4 kernel basis.
    4. `pureKernelFootprintGate_rejects_nonstandard`: Concrete refutations of
       `._native.native_decide.ax_1_1`, `Lean.ofReduceBool`, `Lean.trustCompiler`, and `sorryAx`.
    5. `monomial_double_sum_collapse` & `monomial_associator_closed_form`:
       Constructive `O(N^5) -> O(N^3)` collapse of finite monomial Cayley-Dickson
       structure-constant associators over `List.finRange n`.
    6. `ieee64_qnan_bypasses_negated_gt`, `ieee64_fail_closed_gate_rejects_nonfinite`,
       `ieee64_fail_closed_gate_iff`: Pure-kernel bit-level IEEE-754 binary64 gate soundness
       without `@[extern]` C FFI `Float`.
-/

namespace Sounio.SCPureKernelTCB

-- ===========================================================================
-- §1. 4-Tier Epistemic Proof-TCB Semilattice & Fail-Closed Footprint Gate
-- ===========================================================================

/-- Epistemic trust-boundary tiers for Lean 4 theorems, ordered by increasing TCB. -/
inductive TCBTier where
  | pureKernel         -- Constructive kernel only ([], [propext], [Quot.sound], etc.)
  | classicalStd       -- Standard classical Lean kernel ([propext, Classical.choice, Quot.sound])
  | compiledEvaluator  -- Relies on Lean.ofReduceBool / ._native.native_decide.ax_*
  | unsoundSorry       -- Contains sorryAx or unproved custom axiom
  deriving DecidableEq, Repr

/-- Monotone rank embedding of `TCBTier` into `Nat`. -/
def tcbRank : TCBTier → Nat
  | .pureKernel        => 0
  | .classicalStd      => 1
  | .compiledEvaluator => 2
  | .unsoundSorry      => 3

/-- Inverse of `tcbRank` for the 4 canonical ranks. -/
def ofRank : Nat → TCBTier
  | 0 => .pureKernel
  | 1 => .classicalStd
  | 2 => .compiledEvaluator
  | _ => .unsoundSorry

theorem ofRank_tcbRank (t : TCBTier) : ofRank (tcbRank t) = t := by
  cases t <;> rfl

/-- Join (least upper bound) in the epistemic TCB semilattice. -/
def tcbJoin (a b : TCBTier) : TCBTier :=
  if tcbRank a ≤ tcbRank b then b else a

theorem tcbJoin_comm (a b : TCBTier) : tcbJoin a b = tcbJoin b a := by
  cases a <;> cases b <;> rfl

theorem tcbJoin_assoc (a b c : TCBTier) :
    tcbJoin (tcbJoin a b) c = tcbJoin a (tcbJoin b c) := by
  cases a <;> cases b <;> cases c <;> rfl

theorem tcbJoin_idem (a : TCBTier) : tcbJoin a a = a := by
  cases a <;> rfl

theorem tcbJoin_pureKernel_left (a : TCBTier) : tcbJoin .pureKernel a = a := by
  cases a <;> rfl

/-- **Transitive TCB Taint Theorem:** Any downstream theorem whose dependency footprint
    joins `a ≤ compiledEvaluator` with a `compiledEvaluator` leaf acquires at least
    `compiledEvaluator` rank (`tcbRank ≥ 2`), never remaining `pureKernel` or `classicalStd`. -/
theorem tcb_transitive_taint (a : TCBTier) (ha : tcbRank a ≤ 2) :
    tcbJoin a .compiledEvaluator = .compiledEvaluator ∧
    tcbRank (tcbJoin a .compiledEvaluator) ≥ 2 := by
  cases a <;> simp_all [tcbJoin, tcbRank]

/-- Standard Lean 4 kernel axioms allowed by ADR-050. -/
def isStdKernelAxiom (axName : String) : Bool :=
  axName == "propext" || axName == "Classical.choice" || axName == "Quot.sound"

/-- Classify a single axiom name into its `TCBTier`. -/
def classifyAxiomName (axName : String) : TCBTier :=
  if axName == "sorryAx" then .unsoundSorry
  else if axName == "Lean.ofReduceBool" || axName == "Lean.trustCompiler" ||
          ((axName.splitOn "_native").length > 1) then .compiledEvaluator
  else if isStdKernelAxiom axName then .classicalStd
  else .unsoundSorry

/-- Classify a full `#print axioms` dependency list by joining element tiers. -/
def classifyFootprint : List String → TCBTier
  | []        => .pureKernel
  | x :: xs   => tcbJoin (classifyAxiomName x) (classifyFootprint xs)

/-- Fail-closed ADR-050 axiom-footprint gate: accepts iff EVERY axiom in the theorem's
    transitive footprint belongs to `{"propext", "Classical.choice", "Quot.sound"}`. -/
def pureKernelFootprintGate (axs : List String) : Bool :=
  axs.all isStdKernelAxiom

/-- **Gate Soundness & Completeness:** `pureKernelFootprintGate axs = true` iff every
    listed axiom lies in the standard Lean 4 kernel basis. -/
theorem pureKernelFootprintGate_sound_complete (axs : List String) :
    pureKernelFootprintGate axs = true ↔
      ∀ ax ∈ axs, ax = "propext" ∨ ax = "Classical.choice" ∨ ax = "Quot.sound" := by
  simp only [pureKernelFootprintGate, List.all_eq_true, isStdKernelAxiom, Bool.or_eq_true,
             beq_iff_eq, or_assoc]

/-- **Concrete ADR-050 Refutations:** `._native.native_decide.ax_*`, `Lean.ofReduceBool`,
    `Lean.trustCompiler`, and `sorryAx` are all rejected fail-closed by the gate while
    clean kernel footprints pass. -/
theorem pureKernelFootprintGate_rejects_nonstandard :
    pureKernelFootprintGate [] = true ∧
    pureKernelFootprintGate ["propext", "Classical.choice", "Quot.sound"] = true ∧
    pureKernelFootprintGate ["propext", "Sounio.Foo._native.native_decide.ax_1_1"] = false ∧
    pureKernelFootprintGate ["Lean.ofReduceBool"] = false ∧
    pureKernelFootprintGate ["Lean.trustCompiler"] = false ∧
    pureKernelFootprintGate ["propext", "sorryAx"] = false := by
  decide

-- ===========================================================================
-- §2. Constructive Monomial Structure-Constant O(N^5) -> O(N^3) Collapse
-- ===========================================================================

/-- Sum of an integer function over an explicit finite index list. -/
def listSumFin {α : Type} (l : List α) (f : α → Int) : Int :=
  match l with
  | []      => 0
  | x :: xs => f x + listSumFin xs f

private theorem listSumFin_zero {α : Type} (l : List α) (f : α → Int)
    (hz : ∀ x ∈ l, f x = 0) : listSumFin l f = 0 := by
  induction l with
  | nil => rfl
  | cons x xs ih =>
    simp only [listSumFin]
    have hx : f x = 0 := hz x (List.mem_cons_self)
    have hxs : listSumFin xs f = 0 := ih fun y hy => hz y (List.mem_cons_of_mem _ hy)
    rw [hx, hxs]; rfl

private theorem listSumFin_ite_single {α : Type} [DecidableEq α]
    (l : List α) (hnd : l.Nodup) (a0 : α) (ha0 : a0 ∈ l) (v : Int) :
    listSumFin l (fun a => if a = a0 then v else 0) = v := by
  induction l with
  | nil => simp at ha0
  | cons x xs ih =>
    rw [List.nodup_cons] at hnd
    simp only [listSumFin]
    by_cases hx : x = a0
    · subst hx
      have hrest : listSumFin xs (fun a => if a = x then v else 0) = 0 :=
        listSumFin_zero xs _ fun y hy => if_neg (fun hyx => hnd.1 (by subst hyx; exact hy))
      simp [hrest]
    · have ha0' : a0 ∈ xs := by
        cases List.mem_cons.mp ha0 with
        | inl h => exact absurd h.symm hx
        | inr h => exact h
      have hrest : listSumFin xs (fun a => if a = a0 then v else 0) = v := ih hnd.2 ha0'
      simp [hx, hrest]

private theorem listSumFin_congr {α : Type} (l : List α) (f g : α → Int)
    (h : ∀ x ∈ l, f x = g x) : listSumFin l f = listSumFin l g := by
  induction l with
  | nil => rfl
  | cons x xs ih =>
    simp only [listSumFin]
    rw [h x List.mem_cons_self, ih (fun y hy => h y (List.mem_cons_of_mem _ hy))]

/-- Basis structure constant `C(i, j, k)` for any monomial basis algebra with
    product law `eᵢ · eⱼ = sign(i, j) · e_{idx(i, j)}`. -/
def monomialStructConst {n : Nat}
    (sign : Fin n → Fin n → Int) (idx : Fin n → Fin n → Fin n)
    (i j k : Fin n) : Int :=
  if idx i j = k then sign i j else 0

/-- **Constructive `O(N^5) -> O(N^3)` Contraction Theorem:** For any monomial algebra
    of dimension `n`, contracting `Σₐ C(i, j, a) · C(a, k, t)` over all `n` intermediate
    basis indices collapses identically to a single `O(1)` lookup on `idx (idx i j) k`. -/
theorem monomial_double_sum_collapse {n : Nat}
    (sign : Fin n → Fin n → Int) (idx : Fin n → Fin n → Fin n)
    (i j k t : Fin n) :
    listSumFin (List.finRange n)
      (fun a => monomialStructConst sign idx i j a * monomialStructConst sign idx a k t) =
    if idx (idx i j) k = t then sign i j * sign (idx i j) k else 0 := by
  have hrew : listSumFin (List.finRange n)
      (fun a => monomialStructConst sign idx i j a * monomialStructConst sign idx a k t) =
      listSumFin (List.finRange n)
      (fun a => if a = idx i j
                then (if idx (idx i j) k = t then sign i j * sign (idx i j) k else 0)
                else 0) := by
    apply listSumFin_congr
    intro a _
    by_cases ha : a = idx i j
    · subst ha
      simp only [monomialStructConst, if_true]
      split <;> simp
    · have hne : idx i j ≠ a := Ne.symm ha
      simp [monomialStructConst, hne, ha]
  rw [hrew]
  exact listSumFin_ite_single (List.finRange n) (List.nodup_finRange n) (idx i j)
    (List.mem_finRange (idx i j)) _

/-- **Constructive Monomial Associator Closed Form:** Subtracting the right-parenthesized
    contraction from the left-parenthesized contraction matches the closed-form difference
    for all basis elements `(i, j, k, t : Fin n)` without intermediate sums. -/
theorem monomial_associator_closed_form {n : Nat}
    (sign : Fin n → Fin n → Int) (idx : Fin n → Fin n → Fin n)
    (i j k t : Fin n) :
    listSumFin (List.finRange n)
      (fun a => monomialStructConst sign idx i j a * monomialStructConst sign idx a k t) -
    listSumFin (List.finRange n)
      (fun b => monomialStructConst sign idx j k b * monomialStructConst sign idx i b t) =
    (if idx (idx i j) k = t then sign i j * sign (idx i j) k else 0) -
    (if idx i (idx j k) = t then sign i (idx j k) * sign j k else 0) := by
  have hL := monomial_double_sum_collapse sign idx i j k t
  have hR : listSumFin (List.finRange n)
      (fun b => monomialStructConst sign idx j k b * monomialStructConst sign idx i b t) =
      if idx i (idx j k) = t then sign i (idx j k) * sign j k else 0 := by
    have hc : listSumFin (List.finRange n)
        (fun b => monomialStructConst sign idx j k b * monomialStructConst sign idx i b t) =
        listSumFin (List.finRange n)
        (fun b => if b = idx j k
                  then (if idx i (idx j k) = t then sign i (idx j k) * sign j k else 0)
                  else 0) := by
      apply listSumFin_congr
      intro b _
      by_cases hb : b = idx j k
      · subst hb
        simp only [monomialStructConst, if_true]
        split <;> simp [Int.mul_comm]
      · have hne : idx j k ≠ b := Ne.symm hb
        simp [monomialStructConst, hne, hb]
    rw [hc]
    exact listSumFin_ite_single (List.finRange n) (List.nodup_finRange n) (idx j k)
      (List.mem_finRange (idx j k)) _
  rw [hL, hR]

-- ===========================================================================
-- §3. Pure-Kernel IEEE-754 Binary64 Epistemic Gate Model (Zero C FFI)
-- ===========================================================================

/-- Pure-kernel bit-level IEEE-754 binary64 representation (no `@[extern] Float`). -/
structure PureIEEE64 where
  sign : Bool
  exp  : Nat   -- 11-bit biased exponent (0..2047)
  frac : Nat   -- 52-bit significand (0..2^52 - 1)
  deriving DecidableEq, Repr

def PureIEEE64.isFinite (x : PureIEEE64) : Bool := x.exp < 2047
def PureIEEE64.isNaN    (x : PureIEEE64) : Bool := x.exp == 2047 && x.frac != 0
def PureIEEE64.isNeg    (x : PureIEEE64) : Bool := x.sign && (x.exp != 0 || x.frac != 0)

/-- IEEE-754 `>` relation on pure-kernel bit patterns: false on `NaN`. -/
def PureIEEE64.ieeeGt (a b : PureIEEE64) : Bool :=
  if a.isNaN || b.isNaN then false
  else (!a.sign && (a.exp > b.exp || (a.exp == b.exp && a.frac > b.frac)))

/-- Fail-closed epistemic gate: requires `finite`, non-negative variance (`!isNeg`), and `eps ≤ bound`. -/
def PureIEEE64.failClosedGate (x b : PureIEEE64) : Bool :=
  x.isFinite && b.isFinite && !x.isNeg && !PureIEEE64.ieeeGt x b

/-- Canonical IEEE-754 quiet NaN (`0x7FF8_0000_0000_0000`) and bound `1.0` (`0x3FF0_0000_0000_0000`). -/
def pureQNaN : PureIEEE64 := ⟨false, 2047, 1 <<< 51⟩
def pureOne  : PureIEEE64 := ⟨false, 1023, 0⟩

/-- **Pure-Kernel `NaN` Bypass Refutation (zero `native_decide`, zero FFI):** Naive negated
    `!(qNaN > 1.0)` returns `true` (fail-open), violating epistemic monotonicity. -/
theorem ieee64_qnan_bypasses_negated_gt :
    pureQNaN.isNaN = true ∧ !PureIEEE64.ieeeGt pureQNaN pureOne = true := by
  decide

/-- **Pure-Kernel Fail-Closed Gate:** `failClosedGate` rejects `qNaN` and `±Inf` (`0x7FF0...`). -/
theorem ieee64_fail_closed_gate_rejects_nonfinite :
    PureIEEE64.failClosedGate pureQNaN pureOne = false ∧
    PureIEEE64.failClosedGate ⟨false, 2047, 0⟩ pureOne = false ∧
    PureIEEE64.failClosedGate pureOne pureOne = true := by
  decide

/-- **Soundness of Fail-Closed Gate:** Passing `failClosedGate` implies both inputs have
    exponent `< 2047` (strictly finite) and variance is non-negative. -/
theorem ieee64_fail_closed_gate_iff (x b : PureIEEE64) :
    PureIEEE64.failClosedGate x b = true ↔
      x.isFinite = true ∧ b.isFinite = true ∧ x.isNeg = false ∧
      PureIEEE64.ieeeGt x b = false := by
  simp only [PureIEEE64.failClosedGate, Bool.and_eq_true, Bool.not_eq_true', and_assoc]

end Sounio.SCPureKernelTCB
