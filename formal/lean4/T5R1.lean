import FirstClassRegions
import SounioRawCallStack

namespace Sounio.ModulePrivacy.Regions

/-- Inspect the current allocator entry for the candidate identity. The cast
transition separately checks that the input bits equal the candidate address. -/
def checkR1 (h : Heap) (p : Cert) : Bool :=
  match h p.region with
  | .live b => decide (b.shape = p.shape ∧ p.pos < b.shape.extent)
  | _ => false

theorem checkR1_exact (h : Heap) (p : Cert) :
    checkR1 h p = true ↔ Valid h p := by
  cases e : h p.region <;> simp [checkR1, Valid, e] <;> grind

/-- Weakest precondition on an executed cast from a well-typed state.
Every policy preserving WT must imply this test for each such cast. -/
theorem checkR1_iff_post_wt {s t p} (before : WT s) (ev : Step s (.r1 p) t) :
    checkR1 s.heap p = true ↔ WT t := by
  cases ev with
  | localOp ev =>
    generalize eq : s.regs = rs at ev
    cases ev with
    | r1 addr =>
      constructor
      · intro ok
        apply step_wt (.localOp (eq ▸ Local.r1 addr)) _ before
        simpa [Operands, OperandRule, eq, certifies_iff] using (checkR1_exact _ _).mp ok
      · intro ok
        exact (checkR1_exact _ _).mpr (valid_ptr.mp (ok.roots.1 _ (by simp)))

/-- R3 preserves the allocation's type and shape. It may only reduce write
permission, and may not restore it after a read-only view was created. -/
def checkR3 (h : Heap) (p : Cert) (sh : Shape) (readOnly : Bool) : Prop :=
  Certifies (signature h) {p with shape := sh, readOnly := readOnly} ∧
    sh.base = p.shape.base ∧ (p.readOnly = true → readOnly = true)

theorem checkR3_exact (h : Heap) (p : Cert) (sh : Shape) (readOnly : Bool) :
    checkR3 h p sh readOnly ↔
      OperandRule (signature h) 0 (.r3 sh readOnly) [.ptr p] := by
  rfl

def operandCheck (s : State) (op : Op) : Prop :=
  match op with
  | .r1 p => checkR1 s.heap p = true
  | .r3 sh readOnly => Operands s (.r3 sh readOnly)
  | other => Operands s other

/-- Preconditions imposed on the actual trace, with an executable R1 check. -/
inductive Execution (pol : Policy) : State → State → Prop where
  | entry : Execution pol s s
  | next : Execution pol s t → Step t op u → Gate pol t op → operandCheck t op →
      Execution pol s u

theorem operands_of_check {s op t} (ev : Step s op t) (ok : operandCheck s op) :
    Operands s op := by
  cases op <;> try exact ok
  case r1 p =>
    cases ev with
    | localOp ev =>
      generalize eq : s.regs = rs at ev
      cases ev
      simpa [Operands, OperandRule, eq, certifies_iff] using (checkR1_exact _ _).mp ok


theorem t5_execution {pol m t} (run : Execution pol (initial m) t) :
    WT t ∧ Origins t := by
  generalize hs : initial m = s at run
  induction run with
  | entry => subst_vars; exact initial_ok _
  | next prior ev gate typed ih =>
    obtain ⟨wt,orig⟩ := ih
    have operands := operands_of_check ev typed
    exact ⟨step_wt ev operands wt, step_origins ev operands orig⟩

end Sounio.ModulePrivacy.Regions

namespace Sounio.ModulePrivacy.Calls

/-- Any local strengthening of R1, even a rule rejecting every R1, leaves
the existing closed R3-only execution admitted by the read-scoped premises. -/
def r1Only (rule : State → Option (Nat × Nat) → Prop) (s : State) : Prop :=
  match s.stack with
  | f :: _ => match f.rest with
    | ⟨.castR1 target, _⟩ :: _ => rule s target
    | _ => True
  | _ => True

theorem r1_cannot_repair_t5 (rule : State → Option (Nat × Nat) → Prop) :
    HoldsFor transferProg (r1Only rule) (initial issuer) 5 ∧
    HoldsFor transferProg (ExceptBoundary transferProg .d1double) (initial issuer) 5 ∧
    ∃ last, iterate transferProg (initial issuer) 5 = .running last ∧
      Reach transferProg (initial issuer) last ∧ ¬ StateOK last := by
  refine ⟨by repeat' constructor, boundary_all_other_checks _, ?_⟩
  let last := match iterate transferProg (initial issuer) 5 with
    | .running s => s
    | _ => initial issuer
  have steps : iterate transferProg (initial issuer) 5 = .running last := rfl
  refine ⟨last, steps, iterate_reaches 5 steps, ?_⟩
  intro ok
  have impossible : Origin.forged = .issued := ok.1.1.1
  cases impossible

end Sounio.ModulePrivacy.Calls
