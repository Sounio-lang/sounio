import SounioRawCallStack

/-! Export validation on the existing call-stack machine. Grants and their
extents are proof metadata; the runtime transition remains Calls.step. -/
namespace Sounio.ModulePrivacy.Calls.Exports
open Sounio.ModulePrivacy.Calls

structure Grant where
  base : Int
  extent : Nat
  owner : Nat
  typ : Nat
  deriving DecidableEq

def Inside (g : Grant) (addr : Int) : Prop :=
  g.base ≤ addr ∧ addr < g.base + Int.ofNat g.extent

def TagAt (heap : Heap) (g : Grant) (addr : Int) : Prop :=
  addr ≠ 0 → ∀ d, heap addr = some d → sameType d g.owner g.typ = true

def Valid (heap : Heap) (g : Grant) : Prop :=
  ∀ addr, Inside g addr → TagAt heap g addr

def LedgerOK (heap : Heap) (ledger : List Grant) : Prop :=
  ∀ g ∈ ledger, Valid heap g

def Covers (g : Grant) (addr : Int) (owner typ : Nat) : Prop :=
  Inside g addr ∧ g.owner = owner ∧ g.typ = typ

def Certified (ledger : List Grant) (r : Regs) : Prop :=
  ∀ q m t, r.pointer = some q → q.target = some (m,t) → ∃ g ∈ ledger, Covers g q.addr m t

def AtOwner (s : State) : Option Nat := s.stack.head?.map fun f => f.fn.owner

def crossing (p : Program) (s next : State) : Bool :=
  match AtOwner s, AtOwner next with
  | some a, some b => trusted p a && !trusted p b
  | _, _ => false

/-- Returned pointers and call arguments use the actual post-step registers.
At a crossing either an already-live grant or a newly validated grant may
cover the exported pointer. -/
def HandOff (p : Program) (s next : State) (old new : List Grant) : Prop :=
  (crossing p s next = false → new = []) ∧
  (∀ g ∈ new, Valid next.world.heap g) ∧
  (crossing p s next = true → Certified (new ++ old) next.world.reg)

def frameGrant : Grant := ⟨1,1,0,2⟩

theorem one_cell_valid (heap : Heap) (g : Grant) (extent : g.extent = 1) :
    Valid heap g ↔ TagAt heap g g.base := by
  constructor
  · intro valid
    apply valid
    simp [Inside,extent]; omega
  · intro tag addr bounds
    have bound := bounds.2
    have low := bounds.1
    change addr < g.base + (g.extent : Int) at bound
    simp [extent] at bound
    have eq : addr = g.base := by omega
    exact eq ▸ tag

theorem first_bad_export_rejected :
    let w := readWorld (iterate transferProg (initial issuer) 3)
    ∀ g, Covers g 1 1 2 → ¬ Valid w.heap g := by
  intro w g cover valid
  have impossible := valid 1 cover.1 (by decide) (.word 0) (by rfl)
  cases impossible

/-- A trusted producer exports a correctly tagged cell; a later alias
retags the same cell. The saved callee argument still holds the old type. -/
def aliasProducer : Fn := ⟨0,false,[
  ⟨.allocate,false⟩,⟨.castR3 (some (0,2)),true⟩,⟨.construct 0 2,false⟩,
  ⟨.write,false⟩,⟨.call 1,false⟩]⟩
def aliasClient : Fn := ⟨1,false,[
  ⟨.call 2,false⟩,⟨.argument,false⟩,⟨.load 0 2,false⟩]⟩
def aliasWriter : Fn := ⟨0,false,[
  ⟨.castR3 none,true⟩,⟨.integer 9,false⟩,⟨.write,false⟩,⟨.nullConst,false⟩]⟩
def aliasProgram : Program := [aliasProducer,aliasClient,aliasWriter]

def aliasState (n : Nat) : State :=
  match iterate aliasProgram (initial aliasProducer) n with
  | .running s => s
  | _ => initial aliasProducer

theorem alias_export_first_valid :
    crossing aliasProgram (aliasState 4) (aliasState 5) = true ∧
    Valid (aliasState 5).world.heap frameGrant ∧ Certified [frameGrant] (aliasState 5).world.reg := by
  refine ⟨rfl, (one_cell_valid _ _ rfl).2 ?_, ?_⟩
  · intro nz d eq
    change some (.privateVal ⟨0,2,.issued,0,0⟩ : Data) = some d at eq
    cases eq
    rfl
  · intro q m t hp ht
    change some _ = some q at hp
    cases Option.some.inj hp
    cases Option.some.inj ht
    exact ⟨frameGrant, List.Mem.head _, by exact ⟨⟨by decide,by decide⟩,rfl,rfl⟩⟩

theorem alias_export_return_valid :
    crossing aliasProgram (aliasState 10) (aliasState 11) = true ∧
    Certified [] (aliasState 11).world.reg := by
  refine ⟨rfl, ?_⟩
  intro q m t hp ht
  change some _ = some q at hp
  cases Option.some.inj hp
  cases ht

theorem alias_invalidates_handoff :
    ¬ Valid (aliasState 9).world.heap frameGrant ∧
    dataView (iterate aliasProgram (initial aliasProducer) 13) =
      some (.privateVal ⟨0,2,.forged,9,0⟩) := by
  refine ⟨?_,rfl⟩
  intro valid
  have bad := ((one_cell_valid _ _ rfl).1 valid) (by decide) (.word 9) (by rfl)
  cases bad

#print axioms first_bad_export_rejected
#print axioms alias_export_first_valid
#print axioms alias_export_return_valid
#print axioms alias_invalidates_handoff

def mutation (w : World) : Op → Option (Int × Data)
  | .allocate => some (w.fresh, .word 0)
  | .borrowLocal => some (w.fresh, w.reg.data)
  | .write => w.reg.pointer.map fun q => (q.addr, w.reg.data)
  | _ => none

def applyMutation (heap : Heap) : Option (Int × Data) → Heap
  | none => heap
  | some (addr,d) => put heap addr d

theorem local_heap_exact (s w : World) (f : Frame) (op : Op) (ev : localOp s f op = .ok w) :
    w.heap = applyMutation s.heap (mutation s op) := by
  cases op <;> simp only [localOp, mutation, Bind.bind, Except.bind, pure, Except.pure,
    resolveCell] at ev ⊢
  all_goals repeat' first | split at ev | contradiction | cases ev <;> rfl
  rename_i _ pair lookup
  cases Except.ok.inj ev
  split at lookup <;> try contradiction
  rename_i q hp
  split at lookup <;> try contradiction
  split at lookup <;> try contradiction
  cases lookup
  simp [hp,applyMutation]

def atMutation (s : State) : Option (Int × Data) :=
  match s.stack with
  | [] => none
  | f :: _ => f.rest.head?.bind fun c => mutation s.world c.op

theorem step_heap_exact {p s next} (ev : step p s = .running next) :
    next.world.heap = applyMutation s.world.heap (atMutation s) := by
  obtain ⟨w,stk⟩ := s
  cases stk with
  | nil => cases ev
  | cons f tail =>
    cases code : f.rest with
    | nil =>
      simp [step,code] at ev
      subst next
      simp [atMutation,code,applyMutation]
    | cons c rest =>
      simp only [step,code] at ev
      split at ev
      · rename_i target callOp
        split at ev
        · cases ev
        · cases ev
          simp [atMutation,code,callOp,mutation,applyMutation]
      · split at ev
        · cases ev
        · rename_i w' evaluated
          cases ev
          simpa [atMutation,code] using local_heap_exact _ _ _ _ evaluated

/-- The writer checks exactly the affected live permissions, including aliases
held in suspended frames. Payload changes which preserve a tag are allowed. -/
def WritesRespect (ledger : List Grant) (s : State) : Prop :=
  ∀ a d, atMutation s = some (a,d) → a ≠ 0 →
    ∀ g ∈ ledger, Inside g a → sameType d g.owner g.typ = true

theorem mutation_preserves_ledger {p s next ledger} (ev : step p s = .running next)
    (live : LedgerOK s.world.heap ledger) (write : WritesRespect ledger s) :
    LedgerOK next.world.heap ledger := by
  rw [step_heap_exact ev]
  cases act : atMutation s with
  | none => exact live
  | some pair =>
    obtain ⟨a,d⟩ := pair
    intro g mem k within nz val cell
    by_cases addr : k = a
    · subst k
      simp [applyMutation,put] at cell
      subst val
      exact write a d act nz g mem within
    · exact live g mem k within nz val (by simpa [applyMutation,put,addr] using cell)

theorem write_condition_exact {p s next ledger} (ev : step p s = .running next)
    (old : LedgerOK s.world.heap ledger) :
    WritesRespect ledger s ↔ LedgerOK next.world.heap ledger := by
  constructor
  · exact mutation_preserves_ledger ev old
  · intro good a d changeAt nz g mem inside
    apply good g mem a inside nz d
    simp [step_heap_exact ev,changeAt,applyMutation,put]

theorem recovered_match {w : World} {ledger : List Grant} {cmd : Cmd}
    (valid : LedgerOK w.heap ledger) (pointer : Certified ledger w.reg)
    (nominal : OperandTypes w cmd.op) : RuntimeMatch w cmd := by
  cases op : cmd.op <;> simp only [RuntimeMatch, op] <;> try trivial
  rename_i m t
  intro pair resolved
  unfold resolveCell at resolved
  split at resolved <;> try contradiction
  rename_i ptr hp
  split at resolved <;> try contradiction
  rename_i nz
  split at resolved <;> try contradiction
  rename_i d cell
  cases resolved
  rw [op] at nominal
  obtain ⟨g,mem,bounds,owner,typ⟩ := pointer ptr m t hp (nominal ptr hp)
  simpa [owner,typ] using valid g mem ptr.addr bounds nz d cell


def shifted (op : Op) : Option Nat := match op with
  | .index _ off | .indexPublic off => some off
  | _ => none

/-- Bounds are checked against a grant's allocation extent. A public
payload bound cannot expand the grant. No contents or runtime tags are
consulted by this obligation. -/
def OffsetOK (ledger : List Grant) (r : Regs) (op : Op) : Prop :=
  ∀ off, shifted op = some off → ∀ q m t, r.pointer = some q → q.target = some (m,t) →
    ∃ g ∈ ledger, Covers g q.addr m t ∧ Covers g (q.addr + off) m t

theorem extend_cert {old r} (more : List Grant) (cert : Certified old r) :
    Certified (more ++ old) r := by
  intro q m t hp ht
  obtain ⟨g,mem,ok⟩ := cert q m t hp ht
  exact ⟨g,List.mem_append_right _ mem,ok⟩

theorem empty_ptr_cert (ledger : List Grant) (r : Regs) (nonep : r.pointer = none) :
    Certified ledger r := by intro q _ _ h; simp [nonep] at h

theorem untyped_ptr_cert (ledger : List Grant) (r : Regs) (a : Int) (src : Revision2.Source)
    (marks : Marks) : Certified ledger (ptrAt r a src marks) := by
  intro q m t hp ht
  cases Option.some.inj hp
  cases ht

theorem param_cert {ledger r} (arg : Certified ledger r) : Certified ledger (paramRegs r) := by
  intro q m t hp ht
  cases saved : r.pointer with
  | none => simp [paramRegs,saved] at hp
  | some prev =>
    simp [paramRegs,saved] at hp
    subst q
    exact arg prev m t saved ht

theorem shift_cert {ledger r op} {off : Nat} {q} (ok : OffsetOK ledger r op)
    (shift : shifted op = some off) (hp : r.pointer = some q) :
    Certified ledger (ptrAt r (q.addr + off) q.source q.marks q.target) := by
  intro ptr m t eq target
  cases Option.some.inj eq
  obtain ⟨g,mem,_,hi⟩ := ok off shift q m t hp target
  exact ⟨g,mem,hi⟩

theorem no_client_raw {p f c} (outside : trusted p f.fn.owner = false)
    (effects : Effects p f c) (raw : needsRaw p c.op = true) : False := by
  rcases effects.1 raw with masked | explicit
  · have bad := effects.2.2 masked; simp [outside] at bad
  · have bad := effects.2.1 explicit; simp [outside] at bad

theorem local_client_cert {p ledger w f c next} (outside : trusted p f.fn.owner = false)
    (effects : Effects p f c) (active : Certified ledger w.reg)
    (saved : Certified ledger f.arg) (offsets : OffsetOK ledger w.reg c.op)
    (ev : localOp w f c.op = .ok next) : Certified ledger next.reg := by
  obtain ⟨op,mask⟩ := c
  cases op with
  | integer | construct | borrowLocal => cases ev; exact active
  | argument => cases ev; exact param_cert saved
  | publicBound n =>
    cases h : w.reg.data <;> simp [localOp,h] at ev
    subst next; exact active
  | ptrField =>
    cases h : w.reg.data <;> simp [localOp,h] at ev
    subst next; exact untyped_ptr_cert _ _ _ _ _
  | allocate | nullConst => cases ev; exact untyped_ptr_cert _ _ _ _ _
  | refToRaw | castR1 | castR2 | castR3 => exact False.elim (no_client_raw outside effects rfl)
  | write | load =>
    cases h : resolveCell w <;> simp [localOp,h,Bind.bind,Except.bind,pure,Except.pure] at ev
    all_goals subst next; exact active
  | index extent off =>
    by_cases inside : off < extent
    · cases ptr : w.reg.pointer <;> simp [localOp,inside,ptr] at ev
      subst next
      exact shift_cert offsets rfl ptr
    · simp [localOp,inside] at ev
  | indexPublic off =>
    cases hd : w.reg.data with
    | word => simp [localOp,hd] at ev
    | privateVal handle =>
      by_cases inside : off < handle.length
      · cases ptr : w.reg.pointer <;> simp [localOp,hd,inside,ptr] at ev
        subst next
        exact shift_cert offsets rfl ptr
      · simp [localOp,hd,inside] at ev
  | call => cases ev

def Saved (p : Program) (l : List Grant) (stack : List Frame) : Prop :=
  ∀ f ∈ stack, trusted p f.fn.owner = false → Certified l f.arg

def Tracked (p : Program) (l : List Grant) (s : State) : Prop :=
  (∀ f rest, s.stack = f :: rest → trusted p f.fn.owner = false → Certified l s.world.reg) ∧
    Saved p l s.stack

def LocalChecks (p : Program) (l : List Grant) (s : State) : Prop :=
  ∀ f tail c rest, s.stack = f :: tail → f.rest = c :: rest →
    trusted p f.fn.owner = false → Effects p f c ∧ OffsetOK l s.world.reg c.op

theorem saved_cons {p l f tail}
    (head : trusted p f.fn.owner = false → Certified l f.arg) (old : Saved p l tail) :
    Saved p l (f :: tail) := by
  intro x mem status
  rcases List.mem_cons.mp mem with eq | rest
  · subst x; exact head status
  · exact old _ rest status

theorem extend_saved {p old tail} (more : List Grant) (saved : Saved p old tail) :
    Saved p (more ++ old) tail :=
  fun f mem trust => extend_cert more (saved f mem trust)

theorem tracked_step {p s next old new} (known : Tracked p old s)
    (localCheck : LocalChecks p old s) (hand : HandOff p s next old new)
    (ev : step p s = .running next) : Tracked p (new ++ old) next := by
  obtain ⟨w,stk⟩ := s
  cases stk with
  | nil => cases ev
  | cons f tail =>
    have savedArg := known.2 f (List.Mem.head _)
    have savedTail : Saved p old tail := fun x mem => known.2 x (List.Mem.tail _ mem)
    have act := known.1 f tail rfl
    cases code : f.rest with
    | nil =>
      simp [step,code] at ev
      subst next
      refine ⟨?_,extend_saved new savedTail⟩
      intro caller rest eq untrusted
      change tail = caller :: rest at eq
      subst tail
      cases src : trusted p f.fn.owner with
      | false => exact extend_cert new (act src)
      | true => exact hand.2.2 (by simp [crossing,AtOwner,src,untrusted])
    | cons c rest =>
      have kont : Saved p (new ++ old) ({f with rest := rest} :: tail) :=
        saved_cons (fun u => extend_cert new (savedArg u)) (extend_saved new savedTail)
      simp only [step,code] at ev
      split at ev
      · split at ev
        · cases ev
        · rename_i targetFn lookup
          cases ev
          have reg : trusted p targetFn.owner = false → Certified (new ++ old) w.reg := by
            intro untrusted
            cases src : trusted p f.fn.owner with
            | false => exact extend_cert new (act src)
            | true => exact hand.2.2 (by simp [crossing,AtOwner,src,untrusted])
          exact ⟨by intro x xs eq u; cases eq; exact reg u, saved_cons reg kont⟩
      · split at ev
        · cases ev
        · rename_i w' evaluated
          cases ev
          refine ⟨?_,kont⟩
          intro x xs eq u
          cases eq
          obtain ⟨effects,bounds⟩ := localCheck f tail c rest rfl code u
          exact extend_cert new (local_client_cert u effects (act u) (savedArg u) bounds evaluated)


abbrev Offers := State → State → List Grant

/-- Unrestricted accounting along Calls.step. The offers carry only addresses,
extents and nominal types. No proof of matching or issuance is stored here. -/
inductive Accounted (p : Program) (start : State) (offers : Offers) : State → List Grant → Prop where
  | initial : Accounted p start offers start []
  | next {s ledger t} : Accounted p start offers s ledger → step p s = .running t →
      Accounted p start offers t (offers s t ++ ledger)

theorem account_reach {p start s} (offers : Offers) (run : Reach p start s) :
    ∃ ledger, Accounted p start offers s ledger := by
  induction run with
  | zero => exact ⟨[],.initial⟩
  | snoc _ ev ih =>
    obtain ⟨ledger,prior⟩ := ih
    exact ⟨_,.next prior ev⟩

theorem forget_ledger {p start offers s ledger} (acc : Accounted p start offers s ledger) :
    Reach p start s := by
  induction acc with
  | initial => exact .zero
  | next _ ev ih => exact .snoc ih ev

def IndexPolicy (p : Program) (l : List Grant) (s : State) : Prop :=
  ∀ f tail c rest, s.stack = f :: tail → f.rest = c :: rest →
    trusted p f.fn.owner = false → OffsetOK l s.world.reg c.op

/-- All checks refer to a handoff, an address calculation, or a heap mutation.
Ordinary typed loads are unmodified and have no matching/certification premise. -/
structure ExportRules (p : Program) (start : State) (offers : Offers) : Prop where
  handoff : ∀ {s ledger t}, Accounted p start offers s ledger → step p s = .running t →
    HandOff p s t ledger (offers s t)
  mutation : ∀ {s ledger t}, Accounted p start offers s ledger → step p s = .running t →
    WritesRespect ledger s
  index : ∀ {s ledger}, Accounted p start offers s ledger → IndexPolicy p ledger s

theorem initial_tracked {p entry s} (launch : enter p entry = some s) : Tracked p [] s := by
  unfold enter at launch
  cases ef : p[entry]? with
  | none => simp [ef] at launch
  | some f =>
    simp [ef] at launch
    subst s
    have nonep : Certified [] emptyRegs := empty_ptr_cert _ _ rfl
    exact ⟨fun _ _ _ _ => nonep,saved_cons (fun _ => nonep) (by simp [Saved])⟩

theorem live_grants {p mode entry start offers s ledger} (launch : enter p entry = some start)
    (typed : OnCommands p start (Typing p mode)) (policy : ExportRules p start offers)
    (acc : Accounted p start offers s ledger) : LedgerOK s.world.heap ledger ∧ Tracked p ledger s := by
  induction acc with
  | initial => exact ⟨by simp [LedgerOK],initial_tracked launch⟩
  | @next current old next prior ev ih =>
    have h := policy.handoff prior ev
    have remain := mutation_preserves_ledger ev ih.1 (policy.mutation prior ev)
    refine ⟨?_, tracked_step ih.2 ?_ h ev⟩
    · intro g mem
      rcases List.mem_append.mp mem with added | kept
      · exact h.2.1 g added
      · exact remain g kept
    · intro f tail c rest stk code client
      exact ⟨(typed current (forget_ledger prior) f tail c rest stk code).2.2.1,
        policy.index prior f tail c rest stk code client⟩

theorem boundary_from_exports {p mode entry start offers}
    (launch : enter p entry = some start) (typed : OnCommands p start (Typing p mode))
    (policy : ExportRules p start offers) : OnCommands p start (BoundaryCoverage p) := by
  intro s reached f tail c rest stk code untrusted
  obtain ⟨ledger,acc⟩ := account_reach offers reached
  obtain ⟨valid,tracked⟩ := live_grants launch typed policy acc
  exact recovered_match valid (tracked.1 f tail stk untrusted) (typed s reached f tail c rest stk code).1

theorem issued_with_export_correction {p mode entry start last offers}
    (launch : enter p entry = some start) (run : Reach p start last)
    (typed : OnCommands p start (Typing p mode)) (h2 : OnCommands p start (H2 p mode))
    (unmasked : OnCommands p start (UnmaskedCoverage p mode))
    (policy : ExportRules p start offers) : StateOK last :=
  shared_issued launch run typed h2 unmasked (boundary_from_exports launch typed policy)

#print axioms write_condition_exact
#print axioms boundary_from_exports
#print axioms issued_with_export_correction

theorem alias_writer_rejected : ¬ WritesRespect [frameGrant] (aliasState 8) := by
  intro writes
  have bad := writes 1 (.word 9) rfl (by decide) frameGrant (List.Mem.head _)
    (show Inside frameGrant 1 from ⟨by decide,by decide⟩)
  cases bad

/-- Erasing a ledger entry does not revoke copies in suspended arguments. -/
theorem dropping_grant_leaves_saved_alias : ¬ Tracked aliasProgram [] (aliasState 11) := by
  intro tracking
  let f := (aliasState 11).stack[0]'(by decide)
  have mem : f ∈ (aliasState 11).stack := List.getElem_mem ..
  have cert := tracking.2 f mem (by rfl)
  obtain ⟨g,inNil,_⟩ := cert _ 0 2 (by rfl) (by rfl)
  cases inNil

theorem alias_only_two_exports (n : Nat) (hn : n < 13) :
    crossing aliasProgram (aliasState n) (aliasState (n+1)) = true ↔ n = 4 ∨ n = 10 := by
  have casesN : n=0 ∨ n=1 ∨ n=2 ∨ n=3 ∨ n=4 ∨ n=5 ∨ n=6 ∨ n=7 ∨ n=8 ∨
      n=9 ∨ n=10 ∨ n=11 ∨ n=12 := by omega
  rcases casesN with h|h|h|h|h|h|h|h|h|h|h|h|h <;> subst n <;> decide

theorem alias_other_checks (mode : Mode) :
    HoldsFor aliasProgram (ExceptBoundary aliasProgram mode) (initial aliasProducer) 13 := by
  cases mode <;> simp +decide [HoldsFor,ExceptBoundary,aliasProgram,aliasProducer,
    aliasWriter,aliasClient,initial,step,localOp,ptrAt,paramRegs,emptyRegs,initialWorld,
    OperandTypes,FieldOK,Effects,Discharge,H2,UnmaskedCoverage,RuntimeMatch,
    clean,dirty,resolveCell,put,typedDecode,dataBits,sameType,
    Bind.bind,Except.bind,pure,Except.pure] <;> exact True.intro

def compatibleWriter : Fn := ⟨0,false,[⟨.integer 9,false⟩,⟨.construct 0 2,false⟩,
  ⟨.write,false⟩,⟨.nullConst,false⟩]⟩
def compatibleProgram : Program := [aliasProducer,aliasClient,compatibleWriter]
def compatibleState (n : Nat) : State :=
  match iterate compatibleProgram (initial aliasProducer) n with
  | .running s => s
  | _ => initial aliasProducer

theorem same_tag_alias_write_allowed :
    WritesRespect [frameGrant] (compatibleState 8) ∧
    dataView (iterate compatibleProgram (initial aliasProducer) 13) =
      some (.privateVal ⟨0,2,.issued,9,9⟩) := by
  refine ⟨?_,rfl⟩
  intro a d changed nz g mem inside
  change some (1,Data.privateVal ⟨0,2,.issued,9,9⟩) = some (a,d) at changed
  cases Option.some.inj changed
  have equal := List.mem_singleton.mp mem
  subst g
  rfl

#print axioms alias_writer_rejected
#print axioms dropping_grant_leaves_saved_alias
#print axioms alias_only_two_exports
#print axioms alias_other_checks
#print axioms same_tag_alias_write_allowed
end Sounio.ModulePrivacy.Calls.Exports
