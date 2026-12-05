import SounioForceFieldComplex

/-!
N-14 Revision 1. This fragment checks the scope of the effect assumptions.
The full calculus claim and Madaros correspondence are both NOT ESTABLISHED.
The observation abstracts a single typed raw read. No machine addresses,
memory layouts or compiler implementation are used.
-/
namespace Sounio.ModulePrivacy

inductive Origin where
  | issued | forged
  deriving DecidableEq

structure ReadEvent where
  moduleContainsHandler : Bool
  declaresRaw : Bool
  inHandler : Bool
  parameterDerived : Bool
  observed : Origin

/-- H5 together with local coverage of the operation's effect. -/
def EffectCovered (e : ReadEvent) : Prop :=
  (e.declaresRaw = true → e.moduleContainsHandler = true) ∧
  (e.inHandler = true ∨ e.declaresRaw = true) ∧
  (e.inHandler = true → e.moduleContainsHandler = true)

/-- D1′ on discharge. -/
def DischargeOK (e : ReadEvent) : Prop :=
  e.inHandler = true → e.parameterDerived = false

/-- Revised H2 for a successful typed read. -/
def BaseReadOK (e : ReadEvent) : Prop :=
  e.moduleContainsHandler = true → e.parameterDerived = false → e.observed = .issued

/-- A Raw-declaring entry in a module containing a separate handler.
The event is outside the handler and its operand is a parameter. -/
def rawEntry : ReadEvent := ⟨true, true, false, true, .forged⟩

theorem listed_rules_allow_unhandled_entry :
    EffectCovered rawEntry ∧ DischargeOK rawEntry ∧ BaseReadOK rawEntry ∧
      rawEntry.observed = .forged := by
  simp [EffectCovered, DischargeOK, BaseReadOK, rawEntry]

/-- An explicit extra obligation suffices locally. Interprocedural checking
would have to derive this for a closed entry and every raw callee. -/
theorem issued_read_of_covered_operands (e : ReadEvent)
    (effects : EffectCovered e) (discharge : DischargeOK e) (base : BaseReadOK e)
    (coverage : e.inHandler = false → e.parameterDerived = false) :
    e.observed = .issued := by
  have trusted : e.moduleContainsHandler = true := by
    obtain h | h := effects.2.1
    · exact effects.2.2 h
    · exact effects.1 h
  apply base trusted
  cases h : e.inHandler with
  | false => exact coverage h
  | true => exact discharge h

/-- Effect projection of P12 outside the base. -/
theorem outside_p12_needs_raw :
    ¬ EffectCovered ⟨false, false, false, false, .forged⟩ := by
  simp [EffectCovered]

/-- Fresh allocation is untainted. In a handler D1′ permits the
operation, while H2 excludes a successful observation of forged data. -/
theorem handled_p12_fails_h2 :
    let e : ReadEvent := ⟨true, false, true, false, .forged⟩
    EffectCovered e ∧ DischargeOK e ∧ ¬ BaseReadOK e := by
  simp [EffectCovered, DischargeOK, BaseReadOK]

theorem parameter_read_fails_discharge :
    let e : ReadEvent := ⟨true, false, true, true, .forged⟩
    EffectCovered e ∧ ¬ DischargeOK e ∧ BaseReadOK e := by
  simp [EffectCovered, DischargeOK, BaseReadOK]

#print axioms outside_p12_needs_raw
#print axioms handled_p12_fails_h2
#print axioms parameter_read_fails_discharge
#print axioms listed_rules_allow_unhandled_entry
#print axioms issued_read_of_covered_operands
/-- Tail calls preserve the ambient Raw effect. The read event records
the callee's lexical handler context. This projection omits returns and heap. -/
inductive Body where
  | call (target : Nat)
  | read (event : ReadEvent)

structure Function where
  raw : Bool
  body : Body

abbrev Program := Nat → Function

inductive State where
  | running (function : Nat)
  | value (origin : Origin)
  deriving DecidableEq

def step (p : Program) : State → State
  | .running f => match (p f).body with
    | .call target => .running target
    | .read e => .value e.observed
  | .value o => .value o

def FunctionsOK (p : Program) : Prop := ∀ f, match (p f).body with
  | .call target => (p target).raw = true → (p f).raw = true
  | .read e => (p f).raw = e.declaresRaw ∧ EffectCovered e ∧ DischargeOK e ∧ BaseReadOK e

def readViaCall : Program
  | 0 => ⟨true, .call 1⟩
  | _ + 1 => ⟨true, .read rawEntry⟩

theorem raw_entry_reaches_forged :
    FunctionsOK readViaCall ∧
    step readViaCall (step readViaCall (.running 0)) = .value .forged := by
  refine ⟨?_, rfl⟩
  intro f
  cases f with
  | zero => simp [readViaCall]
  | succ => exact ⟨rfl, listed_rules_allow_unhandled_entry.1,
      listed_rules_allow_unhandled_entry.2.1, listed_rules_allow_unhandled_entry.2.2.1⟩

/-- In this tail-call fragment a pure root stays pure. All successful reads
along such a run are issued because effect coverage puts them under discharge. -/
def PureOrIssued (p : Program) : State → Prop
  | .running f => (p f).raw = false
  | .value o => o = .issued

theorem pure_step (p : Program) (h : FunctionsOK p) (s : State)
    (hs : PureOrIssued p s) : PureOrIssued p (step p s) := by
  cases s with
  | value o => exact hs
  | running f =>
    have hf := h f
    change (p f).raw = false at hs
    cases hb : (p f).body with
    | call target =>
      simp only [hb] at hf
      simp only [step, hb, PureOrIssued]
      cases hr : (p target).raw with
      | false => rfl
      | true => have bad := hf hr; simp [hs] at bad
    | read e =>
      simp only [hb] at hf
      obtain ⟨row, effect, discharge, base⟩ := hf
      have pureRow : e.declaresRaw = false := row.symm.trans hs
      have handled : e.inHandler = true := effect.2.1.resolve_right (by simp [pureRow])
      exact (show PureOrIssued p (step p (.running f)) from by
        simpa [step, hb, PureOrIssued] using base (effect.2.2 handled) (discharge handled))

def run (p : Program) (s : State) : Nat → State
  | 0 => s
  | n + 1 => step p (run p s n)

theorem pure_entry_issued (p : Program) (h : FunctionsOK p)
    (entry : Nat) (he : (p entry).raw = false) (n : Nat) :
    PureOrIssued p (run p (.running entry) n) := by
  induction n with
  | zero => exact he
  | succ n ih => exact pure_step p h _ ih

#print axioms raw_entry_reaches_forged
#print axioms pure_entry_issued
/-- Bridge assumption for this origin-only projection: every issued payload
at the point of observation has a successful step-1 covering result.
This leaves the constructor and mutation preservation obligations explicit. -/
theorem pure_entry_system_face (p : Program) (h : FunctionsOK p)
    (entry : Nat) (he : (p entry).raw = false) (n : Nat) (o : Origin)
    (observed : run p (.running entry) n = .value o)
    (payload : Sounio.ForceFieldComplex.I64)
    (issuedPayload : o = .issued → ∃ m, Sounio.ForceFieldComplex.covering payload = some m) :
    Sounio.ForceFieldComplex.Face payload.toNat := by
  have issued := pure_entry_issued p h entry he n
  rw [observed] at issued
  obtain ⟨m, hm⟩ := issuedPayload issued
  exact ⟨m, Sounio.ForceFieldComplex.covering_sound hm⟩

#print axioms pure_entry_system_face

/-- With no restriction on the value returned by a successful raw read beyond
H2, an untainted operand is exactly what guarantees issuance uniformly. -/
theorem uniform_read_iff_untainted (e : ReadEvent) (effect : EffectCovered e) :
    (∀ o : Origin, BaseReadOK {e with observed := o} → o = .issued) ↔
    e.parameterDerived = false := by
  have trusted : e.moduleContainsHandler = true := by
    rcases effect.2.1 with h | h
    · exact effect.2.2 h
    · exact effect.1 h
  constructor
  · intro uniform
    cases taint : e.parameterDerived with
    | false => rfl
    | true =>
      have bad := uniform .forged (by simp [BaseReadOK, taint])
      cases bad
  · intro taint o base
    exact base trusted taint
#print axioms uniform_read_iff_untainted


inductive Slot where
  | ordinary (payload : Nat)
  | privateValue (o : Origin) (payload : Nat)
  deriving DecidableEq

def Slot.write (payload : Nat) : Slot → Slot
  | .ordinary _ => .ordinary payload
  | .privateValue o _ => .privateValue o payload

inductive IndexResult where
  | exit (status : Nat)
  | live (heap : List Slot)
  deriving DecidableEq

/-- An array owns its designated extent in a flat model. A memory fault is
distinguished from failure of the index check. -/
def writeIndex (checked : Bool) (heap : List Slot) (base extent index payload : Nat) :
    IndexResult :=
  if checked && decide (extent ≤ index) then .exit 101
  else match heap[base + index]? with
    | none => .exit 1
    | some slot => .live (heap.set (base + index) (slot.write payload))

theorem checked_index_exits (heap : List Slot) (base extent index payload : Nat)
    (oob : extent ≤ index) :
    writeIndex true heap base extent index payload = .exit 101 := by
  simp [writeIndex, oob]

theorem checked_write_frames_other_cells {heap next : List Slot} {base extent index payload : Nat}
    (live : writeIndex true heap base extent index payload = .live next)
    (address : Nat) (outside : address < base ∨ base + extent ≤ address) :
    next[address]? = heap[address]? := by
  unfold writeIndex at live
  split at live
  · cases live
  · rename_i inside
    simp at inside
    split at live
    · cases live
    · cases live
      apply List.getElem?_set_ne
      omega

/-- A checked and an unchecked policy applied to the identical state and
index. The source program is a single pure array update. -/
theorem neighboring_index_witness :
    let initial := [Slot.ordinary 0, .privateValue .issued 0]
    writeIndex true initial 0 1 1 1 = .exit 101 ∧
    writeIndex false initial 0 1 1 1 = .live [.ordinary 0, .privateValue .issued 1] := by
  decide
#print axioms checked_write_frames_other_cells
#print axioms checked_index_exits
#print axioms neighboring_index_witness


/-- Elaborated field metadata from the declaring module layout. -/
structure Field where
  owner : Fin 4
  exported : Bool

inductive Place where
  | root
  | field (base : Place) (f : Field)
  | borrowMut (base : Place)
  | deref (base : Place)

def fieldVisible (current : Fin 4) (f : Field) : Bool :=
  f.exported || decide (current = f.owner)

def placeVisible (current : Fin 4) : Place → Bool
  | .root => true
  | .field base f => placeVisible current base && fieldVisible current f
  | .borrowMut base | .deref base => placeVisible current base

inductive Operation where
  | read (p : Place)
  | write (p : Place)
  | literal (fields : List Field)
  | pattern (fields : List Field)
  | call (callee : Nat)

/-- Callee ownership and bodies come from a loaded declaration table. -/
structure Declaration where
  owner : Fin 4
  body : Place

def permitted (env : Nat → Declaration) (current : Fin 4) : Operation → Bool
  | .read p | .write p => placeVisible current p
  | .literal fs | .pattern fs => fs.all (fieldVisible current)
  | .call callee => placeVisible (env callee).owner (env callee).body

theorem foreign_private_refused (current owner : Fin 4) (different : current ≠ owner) :
    let f : Field := ⟨owner, false⟩
    let p := Place.field .root f
    let env : Nat → Declaration := fun _ => ⟨owner, p⟩
    permitted env current (.literal [f]) = false ∧
    permitted env current (.pattern [f]) = false ∧
    permitted env current (.read p) = false ∧
    permitted env current (.write p) = false ∧
    permitted env current (.read (.borrowMut p)) = false ∧
    permitted env current (.write (.field (.deref (.borrowMut .root)) f)) = false ∧
    permitted env current (.read (.field p ⟨current, true⟩)) = false ∧
    permitted env current (.read (.field (.deref .root) f)) = false ∧
    permitted env current (.call 0) = true := by
  simp [permitted, placeVisible, fieldVisible, different]
#print axioms foreign_private_refused

end Sounio.ModulePrivacy
