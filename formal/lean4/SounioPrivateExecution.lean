import SounioPrivateOperands

/-! Executable refinement of Revision 2 for one typed register, a flat heap,
and straight-line function bodies. H2 is external and is checked only on the
actual resolved cells. A byte cell is decodable by the raw reader even when
no private constructor has executed. -/
namespace Sounio.ModulePrivacy.Revision2.Execution

inductive Cell where
  | unmapped
  | bytes (bits : Nat)
  | typed (h : Handle)
  deriving DecidableEq

structure Machine where
  reg : Option Handle
  heap : Nat → Cell
  history : List Handle

def empty : Machine := ⟨none, fun _ => .unmapped, []⟩

def Machine.record (s : Machine) (h : Handle) : Machine :=
  {s with reg := some h, history := h :: s.history}

def Machine.write (s : Machine) (addr : Nat) (c : Cell) : Machine :=
  {s with heap := fun k => if k = addr then c else s.heap k}

inductive AddrExpr where
  | parameter (n : Nat)
  | fresh (n : Nat)
  | privateField

def resolve (s : Machine) : AddrExpr → Option Nat
  | .parameter n | .fresh n => some n
  | .privateField => s.reg.map Handle.ckPtr

def operandTaint : AddrExpr → Bool
  | .parameter _ => true
  | .fresh _ | .privateField => false

inductive Instr where
  | construct (owner typeId ptr len : Nat)
  | changePublic (ptr : Nat)
  | store (addr : Nat)
  | writeBytes (addr bits : Nat)
  | read (handler : Bool) (op : AddrExpr) (owner typeId : Nat)

def allowed (current : Nat) (row : Bool) : Instr → Bool
  | .construct owner .. => decide (current = owner)
  | .read handled op .. => if handled then !operandTaint op else row
  | _ => true

def matchesType (h : Handle) (owner typeId : Nat) : Bool :=
  h.owner == owner && h.typeId == typeId

def decode (owner typeId : Nat) : Cell → Option Handle
  | .unmapped => none
  | .typed h => if matchesType h owner typeId then some h else none
  | .bytes bits => some ⟨owner, typeId, .forged, bits, 0⟩

def step (current : Nat) (s : Machine) : Instr → Option Machine
  | .construct m t p n => some (s.record ⟨m, t, if current = m then .issued else .forged, p, n⟩)
  | .changePublic p => s.reg.map fun h => s.record {h with ckPtr := p}
  | .store a => s.reg.map fun h => s.write a (.typed h)
  | .writeBytes a v => some (s.write a (.bytes v))
  | .read _ op m t => do
    let a ← resolve s op
    let h ← decode m t (s.heap a)
    return {s with reg := some h}

/-- H2 at one read excludes untyped bytes only after declassification.
Wrong-type and unmapped cells fault in this machine. -/
def H2At (s : Machine) : Instr → Prop
  | .read _ op .. => operandTaint op = false →
      ∀ a, resolve s op = some a → ∀ bits, s.heap a ≠ .bytes bits
  | _ => True

def Consistent (s : Machine) : Prop :=
  (∀ h ∈ s.history, h.origin = .issued) ∧
  (∀ h, s.reg = some h → h ∈ s.history) ∧
  (∀ a h, s.heap a = .typed h → h ∈ s.history)

theorem empty_consistent : Consistent empty := by simp [Consistent, empty]

theorem record_consistent {s : Machine} (ok : Consistent s) {h : Handle}
    (issued : h.origin = .issued) : Consistent (s.record h) := by
  rcases ok with ⟨hist, _, heap⟩
  refine ⟨?_, ?_, ?_⟩
  · intro v mem
    rcases List.mem_cons.mp mem with eq | prior
    · exact eq ▸ issued
    · exact hist v prior
  · intro v eq
    cases Option.some.inj eq
    exact List.Mem.head _
  · intro a v eq
    exact List.Mem.tail _ (heap a v eq)

theorem write_consistent {s : Machine} (ok : Consistent s) (a : Nat) (c : Cell)
    (valid : ∀ h, c = .typed h → h ∈ s.history) : Consistent (s.write a c) := by
  refine ⟨ok.1, ok.2.1, ?_⟩
  intro k h eq
  by_cases same : k = a
  · exact valid h (by simpa [Machine.write, same] using eq)
  · exact ok.2.2 k h (by simpa [Machine.write, same] using eq)

theorem pure_read_coverage {current : Nat} {handled : Bool} {op : AddrExpr} {m t : Nat}
    (typed : allowed current false (.read handled op m t) = true) :
    handled = true ∧ operandTaint op = false := by
  cases handled <;> simp_all [allowed]

theorem step_consistent {current : Nat} {s next : Machine} (ok : Consistent s) (i : Instr)
    (typed : allowed current false i = true) (base : H2At s i)
    (executed : step current s i = some next) : Consistent next := by
  cases i with
  | construct m t p n =>
    cases Option.some.inj executed
    have authorized : current = m := by simpa [allowed] using typed
    exact record_consistent ok (by simp [authorized])
  | changePublic p =>
    cases reg : s.reg with
    | none => simp [step, reg] at executed
    | some h =>
      simp [step, reg] at executed
      subst next
      exact record_consistent ok (ok.1 h (ok.2.1 h reg))
  | store a =>
    cases reg : s.reg with
    | none => simp [step, reg] at executed
    | some h =>
      simp [step, reg] at executed
      subst next
      exact write_consistent ok a _ (by intro v eq; cases eq; exact ok.2.1 h reg)
  | writeBytes a v =>
    cases Option.some.inj executed
    exact write_consistent ok a _ (by intro h eq; cases eq)
  | read handler op m t =>
    have untainted := (pure_read_coverage typed).2
    cases addr : resolve s op with
    | none => simp [step, addr] at executed
    | some a =>
      cases cell : s.heap a with
      | unmapped => simp [step, addr, cell, decode] at executed
      | bytes bits => exact False.elim (base untainted a addr bits cell)
      | typed h =>
        by_cases matching : matchesType h m t = true
        · simp [step, addr, cell, decode, matching] at executed
          subst next
          refine ⟨ok.1, ?_, ok.2.2⟩
          intro v eq
          cases Option.some.inj eq
          exact ok.2.2 a h cell
        · simp [step, addr, cell, decode, matching] at executed

/-- Prefix executions can end before the next instruction faults. -/
inductive Executes (current : Nat) : Machine → List Instr → Machine → Prop where
  | nil (s) : Executes current s [] s
  | cons {s i mid tail last} : step current s i = some mid →
      Executes current mid tail last → Executes current s (i :: tail) last

def H2Along (current : Nat) (s : Machine) : List Instr → Prop
  | [] => True
  | i :: rest => H2At s i ∧ ∀ mid, step current s i = some mid → H2Along current mid rest

theorem execution_consistent {current : Nat} {s last : Machine} {code : List Instr}
    (exec : Executes current s code last) (ok : Consistent s)
    (typed : ∀ i ∈ code, allowed current false i = true) (base : H2Along current s code) :
    Consistent last := by
  induction exec with
  | nil => exact ok
  | @cons start i mid tail last st _ ih =>
    exact ih (step_consistent ok i (typed i (List.Mem.head _)) base.1 st)
      (fun j mem => typed j (List.Mem.tail _ mem)) (base.2 mid st)

theorem d1pp_execution_sound {current : Nat} {code : List Instr} {last : Machine}
    (exec : Executes current empty code last) (typed : ∀ i ∈ code, allowed current false i = true)
    (base : H2Along current empty code) :
    (∀ h, last.reg = some h → h.origin = .issued) ∧
    (∀ a h, last.heap a = .typed h → h.origin = .issued) := by
  have ok := execution_consistent exec empty_consistent typed base
  exact ⟨fun h reg => ok.1 h (ok.2.1 h reg),
         fun a h cell => ok.1 h (ok.2.2 a h cell)⟩

/-- Evidence that H2 is independent of typing: fresh operands pass discharge,
and a raw read over mapped bytes has a value in the unrestricted dynamics. -/
theorem typed_fresh_requires_h2 :
    let bytes := empty.write 3 (.bytes 9)
    let read := Instr.read true (.fresh 3) 1 2
    step 1 empty (.writeBytes 3 9) = some bytes ∧ allowed 1 false read = true ∧
    ¬ H2At bytes read ∧
      (step 1 bytes read).bind Machine.reg = some ⟨1, 2, .forged, 9, 0⟩ := by
  refine ⟨rfl, rfl, ?_, rfl⟩
  intro base
  exact base rfl 3 rfl 9 rfl

/-- A nonempty closed execution stores the locally constructed private handle
and uses its own projection as a typed read operand. -/
theorem issued_local_roundtrip :
    let h : Handle := ⟨1, 2, .issued, 3, 7⟩
    let made := empty.record h
    let stored := made.write 3 (.typed h)
    let code := [Instr.construct 1 2 3 7, .store 3, .read true .privateField 1 2]
    Executes 1 empty code stored ∧ stored.reg = some h ∧
    (∀ i ∈ code, allowed 1 false i = true) ∧ H2Along 1 empty code := by
  refine ⟨.cons rfl (.cons rfl (.cons rfl (.nil _))), rfl, ?_, ?_⟩
  · simp [allowed, operandTaint]
  · simp [H2Along, H2At, step, resolve, operandTaint, Machine.write, Machine.record, empty]

structure PtrMachine where
  objects : Machine
  localSlot : Option Nat
  pointer : Option (Nat × Source)
  frontier : Nat

def start : PtrMachine := ⟨empty, none, none, 1⟩

inductive PInstr where
  | core (i : Instr)
  | declareSlot
  | addressOfSlot
  | nullConst
  | fresh
  | fromInteger (n : Nat)
  | retype
  | privatePayload
  | copy
  | offset (n : Nat)
  | realloc (retained : Bool)

def pstep (current : Nat) (s : PtrMachine) : PInstr → Option PtrMachine
  | .core i => (step current s.objects i).map fun next => {s with objects := next}
  | .declareSlot => some {s with localSlot := some s.frontier, frontier := s.frontier + 1}
  | .addressOfSlot => s.localSlot.map fun address => {s with pointer := some (address, .place)}
  | .nullConst => some {s with pointer := some (0, .null)}
  | .fresh => some {s with pointer := some (s.frontier, .allocation), frontier := s.frontier + 1}
  | .fromInteger n => some {s with pointer := some (n, .castR1)}
  | .retype => s.pointer.map fun p => {s with pointer := some (p.1, .castR3)}
  | .privatePayload => s.objects.reg.map fun h => {s with pointer := some (h.ckPtr, .privatePayload h)}
  | .copy => s.pointer.map fun p => {s with pointer := some p}
  | .offset n => s.pointer.map fun p => {s with pointer := some (p.1 + n, p.2)}
  | .realloc retained => s.pointer.map fun _ =>
      if retained then s else {s with pointer := some (s.frontier, .allocation), frontier := s.frontier + 1}

def prun (current : Nat) (s : PtrMachine) : List PInstr → Option PtrMachine
  | [] => some s
  | i :: rest => (pstep current s i).bind fun next => prun current next rest

def pointerRoot (result : Option PtrMachine) : Option (Nat × Source) :=
  result.bind PtrMachine.pointer

/-- The closed state has no parameters or initial pointer. Taking a slot's
address obtains a non-null place-derived reference; the pointer register uses
a common IR address carrier. At the source level the borrow is a reference.
If stack-slot creation counts as fresh allocation, this case may instead be
classified under allocation by following the slot's own history. -/
theorem reachable_place_pointer :
    pointerRoot (prun 0 start [.declareSlot, .addressOfSlot, .copy]) = some (1, .place) := rfl

/-- The null constant is an independent reachable source even without
slots or parameters. It cannot witness a successful dereference. -/
theorem reachable_null_pointer :
    pointerRoot (prun 0 start [.nullConst]) = some (0, .null) := rfl

/-- All closed-run roots. Entry parameters would require an initial-state
contract. A handle root carries the exact issued handle. -/
def ClosedRoot : Source → Prop
  | .entry => False
  | .privatePayload h => h.origin = .issued
  | _ => True

/-- Under the original list of roots the reachable null observation is
impossible. This statement concerns all pointer values, including sentinels. -/
def OriginalRoot : Source → Prop
  | .allocation | .castR1 | .castR3 => True
  | .privatePayload h => h.origin = .issued
  | _ => False

theorem original_roots_incomplete :
    ∃ code result address src, prun 0 start code = some result ∧
      result.pointer = some (address, src) ∧ ¬ OriginalRoot src :=
  ⟨[.nullConst], _, 0, .null, rfl, rfl, id⟩

def PtrConsistent (s : PtrMachine) : Prop := Consistent s.objects ∧
  ∀ p, s.pointer = some p → ClosedRoot p.2

def PPolicy (current : Nat) (s : PtrMachine) : PInstr → Prop
  | .core i => allowed current false i = true ∧ H2At s.objects i
  | _ => True

theorem ptr_step_consistent {current : Nat} {s next : PtrMachine} (ok : PtrConsistent s)
    (i : PInstr) (policy : PPolicy current s i) (st : pstep current s i = some next) : PtrConsistent next := by
  obtain ⟨objects, roots⟩ := ok
  cases i with
  | core i =>
    cases e : step current s.objects i with
    | none => simp [pstep, e] at st
    | some mid =>
      simp [pstep, e] at st
      subst next
      exact ⟨step_consistent objects i policy.1 policy.2 e, roots⟩
  | declareSlot =>
    cases Option.some.inj st
    exact ⟨objects, roots⟩
  | addressOfSlot =>
    cases e : s.localSlot with
    | none => simp [pstep, e] at st
    | some n => simp [pstep, e] at st; subst next; exact ⟨objects, by simp [ClosedRoot]⟩
  | nullConst | fresh | fromInteger =>
    cases Option.some.inj st
    exact ⟨objects, by simp [ClosedRoot]⟩
  | retype =>
    cases e : s.pointer with
    | none => simp [pstep, e] at st
    | some p => simp [pstep, e] at st; subst next; exact ⟨objects, by simp [ClosedRoot]⟩
  | privatePayload =>
    cases e : s.objects.reg with
    | none => simp [pstep, e] at st
    | some h =>
      simp [pstep, e] at st
      subst next
      refine ⟨objects, ?_⟩
      intro p eq
      cases Option.some.inj eq
      exact objects.1 h (objects.2.1 h e)
  | copy | offset =>
    cases e : s.pointer with
    | none => simp [pstep, e] at st
    | some p =>
      simp [pstep, e] at st
      subst next
      exact ⟨objects, by intro v eq; cases Option.some.inj eq; exact roots p e⟩
  | realloc keep =>
    cases e : s.pointer with
    | none => simp [pstep, e] at st
    | some p =>
      cases keep with
      | true => simp [pstep, e] at st; subst next; exact ⟨objects, roots⟩
      | false => simp [pstep, e] at st; subst next; exact ⟨objects, by simp [ClosedRoot]⟩

def PPolicyAlong (current : Nat) (s : PtrMachine) : List PInstr → Prop
  | [] => True
  | i :: rest => PPolicy current s i ∧ ∀ mid, pstep current s i = some mid → PPolicyAlong current mid rest

theorem prun_consistent {current : Nat} {s last : PtrMachine} (code : List PInstr)
    (ok : PtrConsistent s) (policy : PPolicyAlong current s code) (run : prun current s code = some last) :
    PtrConsistent last := by
  induction code generalizing s with
  | nil => cases Option.some.inj run; exact ok
  | cons i rest ih =>
    cases st : pstep current s i with
    | none => simp [prun, st] at run
    | some mid =>
      apply ih (ptr_step_consistent ok i policy.1 st) (policy.2 mid st)
      simpa [prun, st] using run

theorem reachable_pointer_sources {current : Nat} {last : PtrMachine} (code : List PInstr)
    (policy : PPolicyAlong current start code) (run : prun current start code = some last)
    (p : Nat × Source) (observe : last.pointer = some p) : ClosedRoot p.2 := by
  have initial : PtrConsistent start := ⟨empty_consistent, by simp [start]⟩
  exact (prun_consistent code initial policy run).2 p observe

#print axioms original_roots_incomplete
#print axioms reachable_pointer_sources
#print axioms reachable_place_pointer
#print axioms reachable_null_pointer
#print axioms typed_fresh_requires_h2
#print axioms issued_local_roundtrip
#print axioms d1pp_execution_sound
#print axioms pure_read_coverage
end Sounio.ModulePrivacy.Revision2.Execution
