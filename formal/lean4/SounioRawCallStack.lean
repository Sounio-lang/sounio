import SounioPrivateExecution

/-! Review 1. A common deterministic instruction machine for the two
discharge policies. Taint and provenance are ghost metadata. Heap addresses
are integers; a nonzero address alone supplies no runtime type guarantee. -/
namespace Sounio.ModulePrivacy.Calls
open Revision2 (Handle Source)

inductive Mode where | d1prime | d1double
  deriving DecidableEq

structure Marks where
  prime : Bool
  double : Bool
  deriving DecidableEq

def clean : Marks := ⟨false, false⟩
def dirty : Marks := ⟨true, true⟩
def mark (policy : Mode) (m : Marks) := match policy with
  | .d1prime => m.prime
  | .d1double => m.double

inductive Data where
  | word (n : Int)
  | privateVal (h : Handle)
  deriving DecidableEq

structure Ptr where
  addr : Int
  source : Source
  target : Option (Nat × Nat)
  marks : Marks
  deriving DecidableEq

structure Regs where
  data : Data
  marks : Marks
  pointer : Option Ptr
  refAddr : Option Int
  deriving DecidableEq

def emptyRegs : Regs := ⟨.word 0, clean, none, none⟩
def ptrAt (r : Regs) (a : Int) (source : Source) (marks : Marks) (target : Option (Nat × Nat) := none) : Regs :=
  {r with pointer := some ⟨a, source, target, marks⟩}

inductive Op where
  | integer (n : Int)
  | argument
  | construct (owner typ : Nat)
  | publicBound (n : Nat)
  | ptrField
  | allocate
  | nullConst
  | borrowLocal
  | refToRaw
  | castR1 (target : Option (Nat × Nat))
  | castR2
  | castR3 (target : Option (Nat × Nat))
  | write
  | load (owner typ : Nat)
  | indexPublic (offset : Nat)
  | index (extent offset : Nat)
  | call (target : Nat)
  deriving DecidableEq

structure Cmd where
  op : Op
  handler : Bool := false
  deriving DecidableEq

structure Fn where
  owner : Nat
  raw : Bool
  code : List Cmd

abbrev Program := List Fn

def trusted (p : Program) (owner : Nat) : Bool :=
  p.any fun f => f.owner == owner && f.code.any (·.handler)

structure Frame where
  fn : Fn
  rest : List Cmd
  arg : Regs

/-- Initialized cells are runtime tagged; the map also distinguishes
unmapped addresses. Writes replace the tag and data together. -/
abbrev Heap := Int → Option Data

structure World where
  reg : Regs
  heap : Heap
  fresh : Nat

structure State where
  world : World
  stack : List Frame

def initialWorld : World := ⟨emptyRegs, fun _ => none, 1⟩

def enter (p : Program) (entry : Nat) : Option State :=
  p[entry]?.map fun f => ⟨initialWorld, [⟨f, f.code, emptyRegs⟩]⟩

inductive Outcome where
  | running (s : State)
  | fault (code : Nat)
  | done

abbrev FaultOr := Except Nat

def dataBits : Data → Int
  | .word n => n
  | .privateVal h => Int.ofNat h.ckPtr

def sameType (d : Data) (owner typ : Nat) : Bool :=
  match d with
  | .privateVal h => h.owner == owner && h.typeId == typ
  | .word _ => false

/-- Unrestricted load can introduce a forged handle from bytes or from a
different runtime struct type. No safety hypothesis occurs in this function. -/
def typedDecode (d : Data) (owner typ : Nat) : Handle :=
  match d with
  | .privateVal h => if sameType d owner typ then h
      else ⟨owner, typ, .forged, (dataBits d).toNat, 0⟩
  | .word n => ⟨owner, typ, .forged, n.toNat, 0⟩

def resolveCell (w : World) : FaultOr (Ptr × Data) :=
  match w.reg.pointer with
  | none => .error 1
  | some ptr => if ptr.addr = 0 then .error 1 else
      match w.heap ptr.addr with
      | none => .error 1
      | some d => .ok (ptr, d)

def put (heap : Heap) (a : Int) (d : Data) : Heap :=
  fun k => if k = a then some d else heap k

def paramRegs (r : Regs) : Regs :=
  {r with marks := match r.data with | .word _ => dirty | .privateVal _ => clean,
          pointer := r.pointer.map fun p => {p with marks := dirty}}

def localOp (w : World) (f : Frame) : Op → FaultOr World
  | .integer n => .ok {w with reg := {w.reg with data := .word n, marks := clean}}
  | .argument => .ok {w with reg := paramRegs f.arg}
  | .construct m t =>
      let n := (dataBits w.reg.data).toNat
      let origin := if m = f.fn.owner then Origin.issued else .forged
      .ok {w with reg := {w.reg with data := .privateVal ⟨m,t,origin,n,n⟩, marks := ⟨w.reg.marks.prime,false⟩}}
  | .publicBound n => match w.reg.data with
    | .word _ => .error 1
    | .privateVal h => .ok {w with reg := {w.reg with data := .privateVal {h with length := n}}}
  | .ptrField => match w.reg.data with
    | .word _ => .error 1
    | .privateVal h => .ok {w with reg := ptrAt w.reg h.ckPtr (.privatePayload h) ⟨w.reg.marks.prime,false⟩}
  | .allocate =>
    let a : Int := w.fresh
    .ok {reg := ptrAt w.reg a .allocation clean, heap := put w.heap a (.word 0), fresh := w.fresh+1}
  | .nullConst => .ok {w with reg := ptrAt w.reg 0 .null clean}
  | .borrowLocal =>
    let a : Int := w.fresh
    .ok {reg := {w.reg with refAddr := some a}, heap := put w.heap a w.reg.data, fresh := w.fresh+1}
  | .refToRaw => match w.reg.refAddr with
    | none => .error 1
    | some a => .ok {w with reg := ptrAt w.reg a .place w.reg.marks}
  | .castR1 target => match w.reg.data with
    | .privateVal _ => .error 1
    | .word n => .ok {w with reg := ptrAt w.reg n .castR1 w.reg.marks target}
  | .castR2 => match w.reg.pointer with
    | none => .error 1
    | some q => .ok {w with reg := {w.reg with data := .word q.addr, marks := q.marks}}
  | .castR3 target => match w.reg.pointer with
    | none => .error 1
    | some q => .ok {w with reg := ptrAt w.reg q.addr .castR3 q.marks target}
  | .indexPublic offset => match w.reg.data with
    | .word _ => .error 1
    | .privateVal h => if offset < h.length then
        match w.reg.pointer with
        | none => .error 1
        | some q => .ok {w with reg := ptrAt w.reg (q.addr + offset) q.source q.marks q.target}
      else .error 101
  | .index extent offset => if offset < extent then
      match w.reg.pointer with
      | none => .error 1
      | some q => .ok {w with reg := ptrAt w.reg (q.addr + offset) q.source q.marks q.target}
    else .error 101
  | .write => do
    let (ptr, _) ← resolveCell w
    return {w with heap := put w.heap ptr.addr w.reg.data}
  | .load m t => do
    let (ptr, d) ← resolveCell w
    return {w with reg := {w.reg with data := .privateVal (typedDecode d m t), marks := ⟨ptr.marks.prime,false⟩}}
  | .call _ => .error 1 -- dispatched in step

def step (p : Program) (s : State) : Outcome :=
  match s.stack with
  | [] => .done
  | f :: tail => match f.rest with
    | [] => .running ⟨s.world, tail⟩
    | c :: rest =>
      let suspended := {f with rest := rest}
      match c.op with
      | .call target => match p[target]? with
        | none => .fault 1
        | some g => .running ⟨s.world, ⟨g,g.code,s.world.reg⟩ :: suspended :: tail⟩
      | op => match localOp s.world f op with
        | .error n => .fault n
        | .ok w => .running ⟨w,suspended :: tail⟩

/-- Only the cast forms and calls of Raw-declaring functions require Raw
here. A typed pointer load itself can occur in an ordinary module. -/
def needsRaw (p : Program) : Op → Bool
  | .castR1 _ | .castR2 | .castR3 _ | .refToRaw => true
  | .call target => (p[target]?.map Fn.raw).getD false
  | _ => false

def operandMarks (r : Regs) : Op → Marks
  | .load .. | .castR2 | .castR3 _ | .write => (r.pointer.map Ptr.marks).getD clean
  | _ => r.marks

def Effects (p : Program) (f : Frame) (c : Cmd) : Prop :=
  (needsRaw p c.op = true → (c.handler = true ∨ f.fn.raw = true)) ∧
  (f.fn.raw = true → trusted p f.fn.owner = true) ∧
  (c.handler = true → trusted p f.fn.owner = true)

def Discharge (mode : Mode) (r : Regs) (c : Cmd) : Prop :=
  c.handler = true → mark mode (operandMarks r c.op) = false

def FieldOK (f : Frame) : Op → Prop
  | .construct owner _ => owner = f.fn.owner
  | _ => True

def RuntimeMatch (w : World) (c : Cmd) : Prop := match c.op with
  | .load m t => ∀ result, resolveCell w = .ok result → sameType result.2 m t = true
  | _ => True

/-- H2 is confined to untainted observations in trusted modules and checks
runtime *type*. It never mentions issuance or the result of typedDecode. -/
def H2 (p : Program) (mode : Mode) (w : World) (f : Frame) (c : Cmd) : Prop :=
  trusted p f.fn.owner = true → mark mode (operandMarks w.reg c.op) = false → RuntimeMatch w c

/-- Two remaining obligations are explicit. Unmasked trusted reads can
operate on tainted operands. In untrusted code a typed pointer may cross a
call boundary. These are not consequences of H2 or the cast effect rules. -/
def UnmaskedCoverage (p : Program) (mode : Mode) (w : World) (f : Frame) (c : Cmd) : Prop :=
  trusted p f.fn.owner = true → c.handler = false →
    mark mode (operandMarks w.reg c.op) = true → RuntimeMatch w c

def BoundaryCoverage (p : Program) (w : World) (f : Frame) (c : Cmd) : Prop :=
  trusted p f.fn.owner = false → RuntimeMatch w c

def OperandTypes (w : World) : Op → Prop
  | .load m t => ∀ q, w.reg.pointer = some q → q.target = some (m,t)
  | .write => ∀ q, w.reg.pointer = some q →
      match w.reg.data with
      | .word _ => q.target = none
      | .privateVal h => q.target = some (h.owner,h.typeId)
  | .castR3 target => ∀ q, w.reg.pointer = some q → q.target ≠ target
  | _ => True

structure Checks (p : Program) (mode : Mode) (w : World) (f : Frame) (c : Cmd) : Prop where
  operandTypes : OperandTypes w c.op
  field : FieldOK f c.op
  effects : Effects p f c
  discharge : Discharge mode w.reg c
  base : H2 p mode w f c
  unmasked : UnmaskedCoverage p mode w f c
  boundary : BoundaryCoverage p w f c

def DataOK : Data → Prop
  | .word _ => True
  | .privateVal h => h.origin = .issued

def SourceOK : Source → Prop
  | .entry => False
  | .privatePayload h => h.origin = .issued
  | _ => True

def PtrOK (o : Option Ptr) : Prop := ∀ q, o = some q → SourceOK q.source
def RegOK (r : Regs) : Prop := DataOK r.data ∧ PtrOK r.pointer
def HeapOK (h : Heap) : Prop := ∀ a d, h a = some d → DataOK d
def WorldOK (w : World) : Prop := RegOK w.reg ∧ HeapOK w.heap
def StackOK (stack : List Frame) : Prop := ∀ f ∈ stack, RegOK f.arg
def StateOK (s : State) : Prop := WorldOK s.world ∧ StackOK s.stack

theorem checked_match {p mode w f c} (checks : Checks p mode w f c) : RuntimeMatch w c := by
  cases trust : trusted p f.fn.owner with
  | false => exact checks.boundary trust
  | true =>
    cases taint : mark mode (operandMarks w.reg c.op) with
    | false => exact checks.base trust taint
    | true =>
      cases h : c.handler with
      | false => exact checks.unmasked trust h taint
      | true => have bad := checks.discharge h; simp [taint] at bad

theorem put_ok {h : Heap} (ok : HeapOK h) (a : Int) (d : Data) (v : DataOK d) : HeapOK (put h a d) := by
  intro k val eq
  by_cases same : k = a
  · simp [put,same] at eq
    exact eq ▸ v
  · exact ok k val (by simpa [put,same] using eq)

theorem resolved_data {w : World} (ok : HeapOK w.heap) {pair : Ptr × Data}
    (eq : resolveCell w = .ok pair) : DataOK pair.2 := by
  unfold resolveCell at eq
  split at eq <;> try contradiction
  split at eq <;> try contradiction
  split at eq <;> try contradiction
  rename_i d mapped
  cases eq
  exact ok _ _ mapped

theorem decode_ok {m t : Nat} {d : Data} (ok : DataOK d) (tag : sameType d m t = true) :
    (typedDecode d m t).origin = .issued := by
  cases d with
  | word => contradiction
  | privateVal h => simpa [typedDecode,tag,DataOK] using ok

theorem ptr_at_ok (r : Regs) (a : Int) (src : Source) (marks : Marks)
    {target : Option (Nat × Nat)} (data : DataOK r.data) (source : SourceOK src) : RegOK (ptrAt r a src marks target) :=
  ⟨data, by intro q eq; cases Option.some.inj eq; exact source⟩

theorem param_ok {r : Regs} (ok : RegOK r) : RegOK (paramRegs r) := by
  refine ⟨ok.1, ?_⟩
  intro q eq
  cases hp : r.pointer with
  | none => simp [paramRegs,hp] at eq
  | some ptr =>
    simp [paramRegs,hp] at eq
    subst q
    exact ok.2 ptr hp

theorem local_preserves_tags {w f c next} (world : WorldOK w) (arg : RegOK f.arg)
    (field : FieldOK f c.op) (matched : RuntimeMatch w c)
    (ev : localOp w f c.op = .ok next) : WorldOK next := by
  obtain ⟨reg,heap⟩ := world
  obtain ⟨op,masked⟩ := c
  cases op with
  | integer n =>
    cases ev
    exact ⟨⟨trivial,reg.2⟩,heap⟩
  | argument =>
    cases ev
    exact ⟨param_ok arg,heap⟩
  | construct m t =>
    have owner : m = f.fn.owner := field
    cases ev
    exact ⟨⟨by simp [DataOK,owner],reg.2⟩,heap⟩
  | publicBound n =>
    cases hd : w.reg.data with
    | word => simp [localOp,hd] at ev
    | privateVal h =>
      simp [localOp,hd] at ev
      subst next
      exact ⟨⟨by simpa [hd,DataOK] using reg.1,reg.2⟩,heap⟩
  | ptrField =>
    cases hd : w.reg.data with
    | word => simp [localOp,hd] at ev
    | privateVal h =>
      simp [localOp,hd] at ev
      subst next
      exact ⟨ptr_at_ok _ _ _ _ reg.1 (by simpa [hd,DataOK,SourceOK] using reg.1),heap⟩
  | allocate =>
    cases ev
    exact ⟨ptr_at_ok _ _ _ _ reg.1 trivial,put_ok heap _ _ trivial⟩
  | nullConst =>
    cases ev
    exact ⟨ptr_at_ok _ _ _ _ reg.1 trivial,heap⟩
  | borrowLocal =>
    cases ev
    exact ⟨reg,put_ok heap _ _ reg.1⟩
  | refToRaw =>
    cases hr : w.reg.refAddr with
    | none => simp [localOp,hr] at ev
    | some a =>
      simp [localOp,hr] at ev
      subst next
      exact ⟨ptr_at_ok _ _ _ _ reg.1 trivial,heap⟩
  | castR1 =>
    cases hd : w.reg.data with
    | privateVal => simp [localOp,hd] at ev
    | word n =>
      simp [localOp,hd] at ev
      subst next
      exact ⟨ptr_at_ok _ _ _ _ reg.1 trivial,heap⟩
  | castR2 =>
    cases hp : w.reg.pointer with
    | none => simp [localOp,hp] at ev
    | some q =>
      simp [localOp,hp] at ev
      subst next
      exact ⟨⟨trivial,by simpa [hp] using reg.2⟩,heap⟩
  | castR3 =>
    cases hp : w.reg.pointer with
    | none => simp [localOp,hp] at ev
    | some q =>
      simp [localOp,hp] at ev
      subst next
      exact ⟨ptr_at_ok _ _ _ _ reg.1 trivial,heap⟩
  | indexPublic i =>
    cases hd : w.reg.data with
    | word => simp [localOp,hd] at ev
    | privateVal h =>
      by_cases inside : i < h.length
      · cases hp : w.reg.pointer with
        | none => simp [localOp,hd,inside,hp] at ev
        | some q =>
          simp [localOp,hd,inside,hp] at ev
          subst next
          exact ⟨ptr_at_ok _ _ _ _ (by simpa [hd] using reg.1) (reg.2 q hp),heap⟩
      · simp [localOp,hd,inside] at ev
  | index n i =>
    by_cases inside : i < n
    · cases hp : w.reg.pointer with
      | none => simp [localOp,inside,hp] at ev
      | some q =>
        simp [localOp,inside,hp] at ev
        subst next
        exact ⟨ptr_at_ok _ _ _ _ reg.1 (reg.2 q hp),heap⟩
    · simp [localOp,inside] at ev
  | write =>
    cases cell : resolveCell w with
    | error n => simp [localOp,cell,Bind.bind,Except.bind] at ev
    | ok pair =>
      obtain ⟨q,d⟩ := pair
      simp [localOp,cell,Bind.bind,Except.bind,pure,Except.pure] at ev
      subst next
      exact ⟨reg,put_ok heap _ _ reg.1⟩
  | load m t =>
    cases cell : resolveCell w with
    | error n => simp [localOp,cell,Bind.bind,Except.bind] at ev
    | ok pair =>
      obtain ⟨q,d⟩ := pair
      simp [localOp,cell,Bind.bind,Except.bind,pure,Except.pure] at ev
      subst next
      exact ⟨⟨decode_ok (resolved_data heap cell) (matched _ cell),reg.2⟩,heap⟩
  | call => cases ev

theorem local_preserves {p mode w f c next} (world : WorldOK w) (arg : RegOK f.arg)
    (checks : Checks p mode w f c) (ev : localOp w f c.op = .ok next) : WorldOK next :=
  local_preserves_tags world arg checks.field (checked_match checks) ev

def AtStep (p : Program) (mode : Mode) (s : State) : Prop :=
  match s.stack with
  | [] => True
  | f :: _ => match f.rest with
    | [] => True
    | c :: _ => Checks p mode s.world f c

theorem stack_cons {f : Frame} {tail : List Frame} (a : RegOK f.arg) (t : StackOK tail) :
    StackOK (f :: tail) := by
  intro x mem
  rcases List.mem_cons.mp mem with eq | rest
  · exact eq ▸ a
  · exact t x rest

theorem step_preserves_tags {p s next} (ok : StateOK s)
    (checked : ∀ f tail c rest, s.stack = f :: tail → f.rest = c :: rest →
      FieldOK f c.op ∧ RuntimeMatch s.world c)
    (ev : step p s = .running next) : StateOK next := by
  obtain ⟨w,stk⟩ := s
  cases stk with
  | nil => cases ev
  | cons f tail =>
    have arg := ok.2 f (List.Mem.head _)
    have tailOK : StackOK tail := fun k mem => ok.2 k (List.Mem.tail _ mem)
    cases code : f.rest with
    | nil =>
      simp [step,code] at ev
      subst next
      exact ⟨ok.1,tailOK⟩
    | cons c rest =>
      obtain ⟨field,matched⟩ := checked f tail c rest rfl code
      have kont : StackOK ({f with rest := rest} :: tail) := stack_cons arg tailOK
      simp only [step,code] at ev
      split at ev
      · split at ev
        · cases ev
        · cases ev
          exact ⟨ok.1,stack_cons ok.1.1 kont⟩
      · split at ev
        · cases ev
        · rename_i w' evaluated
          cases ev
          exact ⟨local_preserves_tags ok.1 arg field matched evaluated,kont⟩

theorem step_preserves {p mode s next} (ok : StateOK s) (checked : AtStep p mode s)
    (ev : step p s = .running next) : StateOK next := by
  apply step_preserves_tags ok _ ev
  intro f tail c rest stk code
  have allChecks : Checks p mode s.world f c := by simpa [AtStep,stk,code] using checked
  exact ⟨allChecks.field,checked_match allChecks⟩

theorem emptyOK : RegOK emptyRegs := ⟨trivial,by intro q eq; cases eq⟩

theorem enter_ok {p entry s} (launch : enter p entry = some s) : StateOK s := by
  unfold enter at launch
  cases ef : p[entry]? with
  | none => simp [ef] at launch
  | some f =>
    simp [ef] at launch
    subst s
    exact ⟨⟨emptyOK,by intro a v eq; cases eq⟩,stack_cons emptyOK (by simp [StackOK])⟩

/-- Unfiltered operational reachability. This definition uses only step. -/
inductive Reach (p : Program) (start : State) : State → Prop where
  | zero : Reach p start start
  | snoc {current next} : Reach p start current → step p current = .running next → Reach p start next

def OnCommands (p : Program) (start : State) (q : World → Frame → Cmd → Prop) : Prop :=
  ∀ s, Reach p start s → ∀ f tail c rest, s.stack = f :: tail → f.rest = c :: rest →
    q s.world f c

def Typing (p : Program) (mode : Mode) (w : World) (f : Frame) (c : Cmd) : Prop :=
  OperandTypes w c.op ∧ FieldOK f c.op ∧ Effects p f c ∧ Discharge mode w.reg c

theorem shared_issued {p mode entry start last} (launch : enter p entry = some start)
    (run : Reach p start last) (typed : OnCommands p start (Typing p mode))
    (base : OnCommands p start (H2 p mode))
    (unmasked : OnCommands p start (UnmaskedCoverage p mode))
    (boundary : OnCommands p start (BoundaryCoverage p)) : StateOK last := by
  induction run with
  | zero => exact enter_ok launch
  | @snoc current next prior ev ih =>
    apply step_preserves ih (mode := mode) _ ev
    unfold AtStep
    split
    · trivial
    · rename_i f tail stk
      split
      · trivial
      · rename_i c rest code
        obtain ⟨ty,field,effects,discharge⟩ := typed current prior f tail c rest stk code
        exact ⟨ty,field,effects,discharge,base _ prior _ _ _ _ stk code,
          unmasked _ prior _ _ _ _ stk code,boundary _ prior _ _ _ _ stk code⟩

theorem t1_issued_only {p entry start last} (launch : enter p entry = some start)
    (run : Reach p start last) (typed : OnCommands p start (Typing p .d1prime))
    (base : OnCommands p start (H2 p .d1prime))
    (unmasked : OnCommands p start (UnmaskedCoverage p .d1prime))
    (boundary : OnCommands p start (BoundaryCoverage p)) : StateOK last :=
  shared_issued launch run typed base unmasked boundary

theorem t5_d1pp_sound {p entry start last} (launch : enter p entry = some start)
    (run : Reach p start last) (typed : OnCommands p start (Typing p .d1double))
    (base : OnCommands p start (H2 p .d1double))
    (unmasked : OnCommands p start (UnmaskedCoverage p .d1double))
    (boundary : OnCommands p start (BoundaryCoverage p)) : StateOK last :=
  shared_issued launch run typed base unmasked boundary

theorem t6_reachable_sources {p mode entry start last} (launch : enter p entry = some start)
    (run : Reach p start last) (typed : OnCommands p start (Typing p mode))
    (base : OnCommands p start (H2 p mode))
    (unmasked : OnCommands p start (UnmaskedCoverage p mode))
    (boundary : OnCommands p start (BoundaryCoverage p)) :
    PtrOK last.world.reg.pointer ∧ ∀ f ∈ last.stack, PtrOK f.arg.pointer := by
  have safe := shared_issued launch run typed base unmasked boundary
  exact ⟨safe.1.1.2,fun f mem => (safe.2 f mem).2⟩

#print axioms t1_issued_only
#print axioms t5_d1pp_sound
#print axioms t6_reachable_sources

def iterate (p : Program) (s : State) : Nat → Outcome
  | 0 => .running s
  | n+1 => match iterate p s n with
    | .running mid => step p mid
    | out => out

theorem iterate_reaches {p start last} (n : Nat) (ev : iterate p start n = .running last) :
    Reach p start last := by
  induction n generalizing last with
  | zero => cases ev; exact .zero
  | succ n ih =>
    simp only [iterate] at ev
    cases prior : iterate p start n with
    | running mid => rw [prior] at ev; exact .snoc (ih prior) ev
    | done => simp [prior] at ev
    | fault code => simp [prior] at ev

def rootView : Outcome → Option Source
  | .running s => s.world.reg.pointer.map Ptr.source
  | _ => none

def dataView : Outcome → Option Data
  | .running s => some s.world.reg.data
  | _ => none

/-- A pure entry creates a typed pointer in a handler. The ordinary callee
receives that pointer as its function parameter and performs a typed read.
The typed access is not itself a Raw cast. -/
def issuer : Fn := ⟨0,false,[⟨.allocate,false⟩,⟨.castR3 (some (1,2)),true⟩,⟨.call 1,false⟩]⟩
def consumer : Fn := ⟨1,false,[⟨.argument,false⟩,⟨.load 1 2,false⟩]⟩
def transferProg : Program := [issuer,consumer]
def initial (f : Fn) : State := ⟨initialWorld,[⟨f,f.code,emptyRegs⟩]⟩
def transferred : Handle := ⟨1,2,.forged,0,0⟩

theorem boundary_run :
    enter transferProg 0 = some (initial issuer) ∧
    dataView (iterate transferProg (initial issuer) 5) = some (.privateVal transferred) ∧
    trusted transferProg 0 = true ∧ trusted transferProg 1 = false :=
  ⟨rfl,rfl,rfl,rfl⟩

theorem boundary_forged_reachable :
    ∃ last, Reach transferProg (initial issuer) last ∧ ¬ StateOK last := by
  let last := match iterate transferProg (initial issuer) 5 with
    | .running s => s
    | _ => initial issuer
  refine ⟨last, iterate_reaches 5 (by rfl), ?_⟩
  intro ok
  have impossible : Origin.forged = .issued := ok.1.1.1
  cases impossible

def ExceptBoundary (p : Program) (mode : Mode) (s : State) : Prop :=
  match s.stack with
  | [] => True
  | f :: _ => match f.rest with
    | [] => True
    | c :: _ => OperandTypes s.world c.op ∧ FieldOK f c.op ∧ Effects p f c ∧
         Discharge mode s.world.reg c ∧ H2 p mode s.world f c ∧ UnmaskedCoverage p mode s.world f c

def HoldsFor (p : Program) (test : State → Prop) (s : State) : Nat → Prop
  | 0 => True
  | n+1 => test s ∧ match step p s with
    | .running mid => HoldsFor p test mid n
    | _ => True

theorem boundary_all_other_checks (mode : Mode) :
    HoldsFor transferProg (ExceptBoundary transferProg mode) (initial issuer) 5 := by
  cases mode <;> simp +decide [HoldsFor,ExceptBoundary,transferProg,issuer,consumer,initial,
    step,localOp,ptrAt,paramRegs,emptyRegs,initialWorld,OperandTypes,FieldOK,Effects,
    Discharge,H2,UnmaskedCoverage,RuntimeMatch,clean,dirty,resolveCell,put,typedDecode] <;> exact True.intro

theorem mismatched_decode_is_forged {d : Data} {m t : Nat} (bad : sameType d m t = false) :
    (typedDecode d m t).origin = .forged := by
  cases d <;> simp [typedDecode,bad]

theorem h2_excludes_mismatched_load {p mode w f m t masked} (trust : trusted p f.fn.owner = true)
    (untaint : mark mode (operandMarks w.reg (.load m t)) = false)
    (h2 : H2 p mode w f ⟨.load m t,masked⟩) {pair} (resolved : resolveCell w = .ok pair) :
    sameType pair.2 m t = true := h2 trust untaint pair resolved

theorem null_load_store_fault (w : World) (f : Frame) (q : Ptr)
    (hp : w.reg.pointer = some q) (zero : q.addr = 0) (m t : Nat) :
    localOp w f (.load m t) = .error 1 ∧ localOp w f .write = .error 1 := by
  simp [localOp,resolveCell,hp,zero,Bind.bind,Except.bind]

/-- This enumerates the sources, including the direct reference-to-pointer
cast with unchanged pointee. Parameters of internal calls inherit the
source of the supplied pointer. -/
def Enumerated (s : Source) : Prop :=
  s = .allocation ∨ s = .castR1 ∨ s = .castR3 ∨ s = .null ∨ s = .place ∨
  ∃ h, h.origin = .issued ∧ s = .privatePayload h

theorem enumerate {s : Source} (ok : SourceOK s) : Enumerated s := by
  cases s <;> simp_all [SourceOK,Enumerated]

theorem pointer_sources_across_calls {p mode entry start last} (launch : enter p entry = some start)
    (run : Reach p start last) (typed : OnCommands p start (Typing p mode))
    (base : OnCommands p start (H2 p mode))
    (unmasked : OnCommands p start (UnmaskedCoverage p mode))
    (boundary : OnCommands p start (BoundaryCoverage p)) :
    (∀ q, last.world.reg.pointer = some q → Enumerated q.source) ∧
    (∀ f ∈ last.stack, ∀ q, f.arg.pointer = some q → Enumerated q.source) := by
  obtain ⟨reg,stack⟩ := t6_reachable_sources launch run typed base unmasked boundary
  exact ⟨fun q h => enumerate (reg q h), fun f m q h => enumerate (stack f m q h)⟩

def borrowing : Fn := ⟨0,false,[⟨.borrowLocal,false⟩,⟨.refToRaw,true⟩,⟨.call 1,false⟩]⟩
def echoArg : Fn := ⟨1,false,[⟨.argument,false⟩]⟩
theorem borrowed_pointer_returns :
    enter [borrowing,echoArg] 0 = some (initial borrowing) ∧
    rootView (iterate [borrowing,echoArg] (initial borrowing) 5) = some .place :=
  ⟨rfl,rfl⟩

def frameBound : Fn := ⟨0,false,[
  ⟨.allocate,false⟩,⟨.allocate,false⟩,⟨.integer 1,false⟩,
  ⟨.castR1 (some (0,2)),true⟩,⟨.construct 0 8,false⟩,⟨.publicBound 2,false⟩,
  ⟨.indexPublic 1,false⟩,⟨.load 0 2,true⟩]⟩

def readWorld (out : Outcome) : World :=
  match out with | .running s => s.world | _ => initialWorld

theorem public_bound_forge_conflicts_h2 (mode : Mode) :
    let p := [frameBound]
    let w := readWorld (iterate p (initial frameBound) 7)
    let f : Frame := ⟨frameBound,[⟨.load 0 2,true⟩],emptyRegs⟩
    dataView (iterate p (initial frameBound) 8) = some (.privateVal ⟨0,2,.forged,0,0⟩) ∧
    ¬ H2 p mode w f ⟨.load 0 2,true⟩ := by
  refine ⟨rfl, ?_⟩
  intro safe
  have taint : mark mode (operandMarks (readWorld (iterate [frameBound] (initial frameBound) 7)).reg
    (.load 0 2)) = false := by cases mode <;> rfl
  have bad := safe (by rfl) taint (_, Data.word 0) (by rfl)
  cases bad

#print axioms boundary_forged_reachable
#print axioms public_bound_forge_conflicts_h2
#print axioms boundary_run
#print axioms boundary_all_other_checks
#print axioms h2_excludes_mismatched_load
#print axioms null_load_store_fault
#print axioms pointer_sources_across_calls
#print axioms borrowed_pointer_returns
end Sounio.ModulePrivacy.Calls
