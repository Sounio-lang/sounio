import SounioModulePrivacy

/-! Revision 2, abstract admission and pointer-source judgments.
The evaluator here projects only private observations; each observation
can have a different declaring module and type. Compiler correspondence and
the full calculus remain open. -/
namespace Sounio.ModulePrivacy.Revision2

structure Handle where
  owner : Nat
  typeId : Nat
  origin : Origin
  ckPtr : Nat
  length : Nat
  deriving DecidableEq

inductive Operand where
  | parameter
  | fresh
  | privateValue (h : Handle) (constructorInput : Operand)
  | ownProjection (h : Handle) (constructorInput : Operand)
  | ordinaryProjection (base : Operand)
  | combine (lhs rhs : Operand)

def privateInputs : Operand → List Handle
  | .parameter | .fresh => []
  | .privateValue h rest | .ownProjection h rest => h :: privateInputs rest
  | .ordinaryProjection rest => privateInputs rest
  | .combine lhs rhs => privateInputs lhs ++ privateInputs rhs

def tainted : Operand → Bool
  | .parameter => true
  | .fresh | .privateValue .. | .ownProjection .. => false
  | .ordinaryProjection base => tainted base
  | .combine lhs rhs => tainted lhs || tainted rhs

def cpuBuf (length ptr : Nat) : Handle := ⟨0, 0, .issued, ptr, length⟩

theorem local_cpuBuf (n ptr : Nat) :
    tainted .parameter = true ∧
    tainted (.ownProjection (cpuBuf n ptr) .parameter) = false ∧
    (cpuBuf n ptr).origin = .issued := ⟨rfl, rfl, rfl⟩

def projectedAddress : Operand → Option Nat
  | .ownProjection h _ => some h.ckPtr
  | _ => none

/-- Comparison with conservative propagation through the local constructor. -/
def localTaintBefore : Operand → Bool
  | .parameter => true
  | .fresh => false
  | .privateValue _ source | .ownProjection _ source | .ordinaryProjection source =>
      localTaintBefore source
  | .combine a b => localTaintBefore a || localTaintBefore b

theorem local_ck_ptr_before_after (length ptr : Nat) :
    let op := Operand.ownProjection (cpuBuf length ptr) .parameter
    localTaintBefore op = true ∧ tainted op = false ∧ projectedAddress op = some ptr :=
  ⟨rfl, rfl, rfl⟩

/-- Provenance relation for observation-preserving operations. A typed load
requires an actual stored value, including after allocation movement. -/
inductive Transport : Handle → Handle → Prop where
  | copy (h) : Transport h h
  | move (h) : Transport h h
  | returned (h) : Transport h h
  | aggregate (h) : Transport h h
  | borrow (h) : Transport h h
  | borrowMut (h) : Transport h h
  | typedLoad {memory : Nat → Option Handle} {addr h} :
      memory addr = some h → Transport h h

theorem transport_origin {before after : Handle} (t : Transport before after) :
    before.origin = after.origin := by cases t <;> rfl

inductive Observation where
  | constructed (owner typ ptr len : Nat)
  | publicWrite (before : Handle) (newPayload : Nat)
  | transported (before after : Handle)
  | raw (op : Operand) (handler : Bool) (addr : Nat) (heap : Nat → Option Handle) (h : Handle)

def observed : Observation → Handle
  | .constructed m t p n => ⟨m, t, .issued, p, n⟩
  | .publicWrite before payload => {before with ckPtr := payload}
  | .transported _ h | .raw _ _ _ _ h => h

def Admitted (history : List Handle) : Observation → Prop
  | .constructed .. => True
  | .publicWrite before _ => before ∈ history
  | .transported a b => a ∈ history ∧ Transport a b
  | .raw op handler addr heap h =>
      (handler = true → tainted op = false) ∧
      (handler = false → tainted op = false) ∧
      (tainted op = false → heap addr = some h) ∧
      (∀ address stored, heap address = some stored → stored ∈ history) ∧
      (∀ input ∈ privateInputs op, input ∈ history)

inductive Trace (initial : List Handle) : List Handle → Prop where
  | start : Trace initial initial
  | append {history obs} : Trace initial history → Admitted history obs →
      Trace initial (observed obs :: history)

/-- Simultaneous across all owners and types. The measure is trace length.
The second raw premise supplies the extra entry/call coverage obligation;
the remaining premises locate the value in a concrete cell and require that
its content was previously observed. Issuance is obtained from induction. -/
theorem d1pp_sound {initial history : List Handle}
    (seed : ∀ h ∈ initial, h.origin = .issued) (trace : Trace initial history) :
    ∀ h ∈ history, h.origin = .issued := by
  induction trace with
  | start => exact seed
  | @append hist obs prev ok ih =>
    intro h mem
    rcases List.mem_cons.mp mem with eq | old
    · subst h
      cases obs with
      | constructed => rfl
      | publicWrite before _ => exact ih before ok
      | transported a b => exact (transport_origin ok.2).symm.trans (ih a ok.1)
      | raw op handler addr heap h =>
        apply ih h
        apply ok.2.2.2.1 addr
        apply ok.2.2.1
        cases handler with
        | true => exact ok.1 rfl
        | false => exact ok.2.1 rfl
    · exact ih h old

/-- Every private value contained inside the operand (even a declassified
projection) and every live typed heap cell has prior provenance. -/
theorem operands_and_heap_issued {initial history : List Handle}
    (seed : ∀ h ∈ initial, h.origin = .issued) (trace : Trace initial history)
    {op handler addr heap h} (admit : Admitted history (.raw op handler addr heap h)) :
    (∀ input ∈ privateInputs op, input.origin = .issued) ∧
    (∀ address stored, heap address = some stored → stored.origin = .issued) := by
  have previous := d1pp_sound seed trace
  exact ⟨fun input mem => previous input (admit.2.2.2.2 input mem),
         fun address stored cell => previous stored (admit.2.2.2.1 address stored cell)⟩

/-- A mutable public payload can break an invariant without changing origin. -/
theorem public_payload_counterexample :
    let initial := cpuBuf 0 0
    let updated := {initial with ckPtr := 1}
    updated.origin = initial.origin ∧ initial.ckPtr = 0 ∧ updated.ckPtr ≠ 0 := by decide

theorem public_update_reachable :
    let issued := cpuBuf 0 0
    let updated := {issued with ckPtr := 1}
    Trace [] [updated, issued] ∧ updated.origin = .issued ∧ updated.ckPtr ≠ issued.ckPtr := by
  constructor
  · apply Trace.append (obs := .publicWrite (cpuBuf 0 0) 1)
    · exact Trace.append (obs := .constructed 0 0 0 0) Trace.start trivial
    · exact List.Mem.head _
  · exact ⟨rfl, by decide⟩

inductive Source where
  | allocation | castR1 | castR3 | privatePayload (h : Handle) | entry | null | place
  deriving DecidableEq

inductive Pointer where
  | alloc | fromInt | retype (p : Pointer) | payload (h : Handle)
  | copy (p : Pointer) | offset (base : Pointer) | entry | null | addressOf
  | realloc (retained : Bool) (old : Pointer)

def source : Pointer → Source
  | .alloc | .realloc false _ => .allocation
  | .fromInt => .castR1
  | .retype _ => .castR3
  | .payload h => .privatePayload h
  | .copy p | .offset p | .realloc true p => source p
  | .entry => .entry
  | .null => .null
  | .addressOf => .place

def PointerInputOK : Pointer → Prop
  | .entry | .null | .addressOf => False
  | .payload h => h.origin = .issued
  | .copy p | .offset p | .realloc true p => PointerInputOK p
  | _ => True

theorem pointer_sources_closed (p : Pointer) (ok : PointerInputOK p) :
    source p = .allocation ∨ source p = .castR1 ∨ source p = .castR3 ∨
      (∃ h, h.origin = .issued ∧
        source p = .privatePayload h) := by
  induction p with
  | alloc => exact Or.inl rfl
  | fromInt => exact Or.inr (Or.inl rfl)
  | retype => exact Or.inr (Or.inr (Or.inl rfl))
  | payload h => exact Or.inr (Or.inr (Or.inr ⟨h, ok, rfl⟩))
  | copy p ih | offset p ih => exact ih ok
  | entry | null | addressOf => exact False.elim ok
  | realloc keep p ih =>
    cases keep with
    | true => exact ih ok
    | false => exact Or.inl rfl

theorem additional_pointer_roots :
    source .entry = .entry ∧ source .null = .null ∧ source .addressOf = .place :=
  ⟨rfl, rfl, rfl⟩

#print axioms additional_pointer_roots
#print axioms local_ck_ptr_before_after
#print axioms operands_and_heap_issued
#print axioms d1pp_sound
#print axioms local_cpuBuf
#print axioms transport_origin
#print axioms public_payload_counterexample
#print axioms public_update_reachable
#print axioms pointer_sources_closed
end Sounio.ModulePrivacy.Revision2
