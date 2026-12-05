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
end Sounio.ModulePrivacy
