import SounioExportPermissions

/-! Option A: heap type coherence is distinct from issuance. A raw cursor
has a nominal target (none means word) and an integer address. The null
sentinel faults. Every other live raw cursor must name a mapped cell with
the indicated tag. Saved function arguments count as live. -/
namespace Sounio.ModulePrivacy.Calls.WT
open Sounio.ModulePrivacy.Calls
open Sounio.ModulePrivacy.Calls.Exports

abbrev Ty := Option (Nat × Nat)
def tag : Data → Ty
  | .word _ => none
  | .privateVal h => some (h.owner,h.typeId)

def At (heap : Heap) (a : Int) (t : Ty) : Prop :=
  a = 0 ∨ ∃ d, heap a = some d ∧ tag d = t

def RWT (heap : Heap) (r : Regs) : Prop := ∀ q, r.pointer = some q → At heap q.addr q.target
def StackWT (heap : Heap) (stk : List Frame) : Prop := ∀ f ∈ stk, RWT heap f.arg
def HeapWT (s : State) : Prop := RWT s.world.heap s.world.reg ∧ StackWT s.world.heap s.stack
def ExtendsTags (old new : Heap) : Prop := ∀ a d, old a = some d →
    ∃ d', new a = some d' ∧ tag d' = tag d

theorem lift_at {old new} (ext : ExtendsTags old new) {a t} (valid : At old a t) :
    At new a t := by
  rcases valid with z | ⟨d,mapped,typed⟩
  · exact Or.inl z
  · obtain ⟨v,h,ty⟩ := ext a d mapped
    exact Or.inr ⟨v,h,ty.trans typed⟩

theorem lift_reg {old new r} (ext : ExtendsTags old new) (valid : RWT old r) :
    RWT new r := fun q has => lift_at ext (valid q has)

theorem fresh_extends {heap : Heap} {a : Int} (fresh : heap a = none) (v : Data) :
    ExtendsTags heap (put heap a v) := by
  intro k d cell
  by_cases same : k = a
  · simp [same,fresh] at cell
  · exact ⟨d,by simpa [put,same] using cell,rfl⟩

theorem overwrite_extends {heap : Heap} {a : Int} {old v : Data}
    (mapped : heap a = some old) (typed : tag v = tag old) :
    ExtendsTags heap (put heap a v) := by
  intro k d cell
  by_cases same : k = a
  · subst k
    rw [mapped] at cell
    cases cell
    exact ⟨v,by simp [put],typed⟩
  · exact ⟨d,by simpa [put,same] using cell,rfl⟩

/-- Whole-value assignment may change every payload bit. Its static operand
type plus pre-step cursor coherence imply that no alias sees a changed tag. -/
theorem whole_value_write {w next f} (rwt : RWT w.heap w.reg)
    (types : OperandTypes w .write) (ev : localOp w f .write = .ok next) :
    ExtendsTags w.heap next.heap := by
  cases hp : w.reg.pointer with
  | none => simp [localOp,resolveCell,hp,Bind.bind,Except.bind] at ev
  | some q =>
    by_cases nz : q.addr = 0
    · simp [localOp,resolveCell,hp,nz,Bind.bind,Except.bind] at ev
    · obtain ⟨old,mapped,target⟩ := (rwt q hp).resolve_left nz
      have wt := types q hp
      have source : tag w.reg.data = q.target := by
        cases d : w.reg.data <;> simp [d,tag] at wt ⊢ <;> exact wt.symm
      simp [localOp,resolveCell,hp,nz,mapped,Bind.bind,Except.bind,pure,Except.pure] at ev
      subst next
      exact overwrite_extends mapped (source.trans target.symm)

def freshOp : Op → Bool
  | .allocate | .borrowLocal => true
  | _ => false

def VacantFor (w : World) (op : Op) : Prop := freshOp op = true → w.heap w.fresh = none

/-- Additional formation obligations for pointer-producing ordinary expressions.
The historical machine's public bound is just a payload; it is not evidence
of an allocation extent. A real layout/extent checker would establish the
index clause. The private field clause is the declaring layout's obligation. -/
def Formation (w : World) : Op → Prop
  | .ptrField => ∀ h, w.reg.data = .privateVal h → At w.heap h.ckPtr none
  | .index n i => i < n → ∀ q, w.reg.pointer = some q → At w.heap (q.addr+i) q.target
  | .indexPublic i => ∀ h, w.reg.data = .privateVal h → i < h.length →
      ∀ q, w.reg.pointer = some q → At w.heap (q.addr+i) q.target
  | _ => True

theorem assign_ptr {heap r a source marks t} (ok : At heap a t) :
    RWT heap (ptrAt r a source marks t) := by
  intro q eq
  cases Option.some.inj eq
  exact ok

theorem parameter_wt {heap r} (ok : RWT heap r) : RWT heap (paramRegs r) := by
  intro q hp
  cases old : r.pointer with
  | none => simp [paramRegs,old] at hp
  | some prev =>
    simp [paramRegs,old] at hp
    subst q
    exact ok prev old

theorem untrusted_local {p w f c next}
    (outside : trusted p f.fn.owner = false) (eff : Effects p f c)
    (types : OperandTypes w c.op) (formation : Formation w c.op)
    (front : VacantFor w c.op) (active : RWT w.heap w.reg) (arg : RWT w.heap f.arg)
    (ev : localOp w f c.op = .ok next) :
    RWT next.heap next.reg ∧ ExtendsTags w.heap next.heap := by
  have reflExt : ExtendsTags w.heap w.heap := fun a d h => ⟨d,h,rfl⟩
  obtain ⟨op,mask⟩ := c
  cases op with
  | integer | construct => cases ev; exact ⟨active,reflExt⟩
  | argument => cases ev; exact ⟨parameter_wt arg,reflExt⟩
  | publicBound n =>
    cases hd : w.reg.data <;> simp [localOp,hd] at ev
    subst next; exact ⟨active,reflExt⟩
  | ptrField =>
    cases hd : w.reg.data with
    | word => simp [localOp,hd] at ev
    | privateVal h =>
      simp [localOp,hd] at ev
      subst next; exact ⟨assign_ptr (formation h hd),reflExt⟩
  | allocate =>
    cases ev
    exact ⟨assign_ptr (.inr ⟨.word 0,by simp [put],rfl⟩),fresh_extends (front rfl) _⟩
  | borrowLocal =>
    cases ev
    have ext := fresh_extends (front rfl) w.reg.data
    exact ⟨lift_reg ext active,ext⟩
  | nullConst => cases ev; exact ⟨assign_ptr (.inl rfl),reflExt⟩
  | castR1 | castR2 | castR3 | refToRaw =>
    exact False.elim (no_client_raw outside eff rfl)
  | write =>
    have ext := whole_value_write active types ev
    cases cell : resolveCell w <;> simp [localOp,cell,Bind.bind,Except.bind,pure,Except.pure] at ev
    subst next; exact ⟨lift_reg ext active,ext⟩
  | load m t =>
    cases cell : resolveCell w <;> simp [localOp,cell,Bind.bind,Except.bind,pure,Except.pure] at ev
    subst next; exact ⟨active,reflExt⟩
  | index n i =>
    by_cases inside : i < n
    · cases hp : w.reg.pointer <;> simp [localOp,inside,hp] at ev
      subst next; exact ⟨assign_ptr (formation inside _ hp),reflExt⟩
    · simp [localOp,inside] at ev
  | indexPublic i =>
    cases hd : w.reg.data with
    | word => simp [localOp,hd] at ev
    | privateVal h =>
      by_cases inside : i < h.length
      · cases hp : w.reg.pointer <;> simp [localOp,hd,inside,hp] at ev
        subst next; exact ⟨assign_ptr (formation h hd inside _ hp),reflExt⟩
      · simp [localOp,hd,inside] at ev
  | call => cases ev

def CommandsAt (s : State) (test : Frame → Cmd → Prop) : Prop :=
  ∀ f tail c rest, s.stack = f::tail → f.rest = c::rest → test f c

def NonTrusted (p : Program) (s : State) : Prop :=
  ∀ f tail, s.stack = f::tail → trusted p f.fn.owner = false

theorem wt_step {p s next} (wt : HeapWT s) (outside : NonTrusted p s)
    (checked : CommandsAt s fun f c => Effects p f c ∧ OperandTypes s.world c.op ∧ Formation s.world c.op ∧ VacantFor s.world c.op)
    (ev : step p s = .running next) : HeapWT next := by
  obtain ⟨w,stk⟩ := s
  cases stk with
  | nil => cases ev
  | cons f tail =>
    have arg := wt.2 f (List.Mem.head _)
    have saved : StackWT w.heap tail := fun x mem => wt.2 x (List.Mem.tail _ mem)
    cases code : f.rest with
    | nil =>
      simp [step,code] at ev; subst next; exact ⟨wt.1,saved⟩
    | cons c rest =>
      have kont : StackWT w.heap ({f with rest:=rest}::tail) := by
        intro x mem
        rcases List.mem_cons.mp mem with eq|old
        · cases eq; exact arg
        · exact saved _ old
      simp only [step,code] at ev
      split at ev
      · split at ev
        · cases ev
        · cases ev
          refine ⟨wt.1,?_⟩
          intro x mem
          rcases List.mem_cons.mp mem with eq|old
          · cases eq; exact wt.1
          · exact kont _ old
      · split at ev
        · cases ev
        · rename_i w' localEv; cases ev
          obtain ⟨eff,ty,form,front⟩ := checked f tail c rest rfl code
          obtain ⟨now,ext⟩ := untrusted_local (outside _ _ rfl) eff ty form front wt.1 arg localEv
          exact ⟨now,fun x mem => lift_reg ext (kont x mem)⟩

theorem wt_supplies_read {w c} (wt : RWT w.heap w.reg) (types : OperandTypes w c.op) :
    RuntimeMatch w c := by
  cases op : c.op <;> simp only [RuntimeMatch,op] <;> try trivial
  rename_i m t
  intro pair cell
  unfold resolveCell at cell
  split at cell <;> try contradiction
  rename_i q hp
  split at cell <;> try contradiction
  rename_i nz
  split at cell <;> try contradiction
  rename_i d mapped
  cases cell
  obtain ⟨d',found,typed⟩ := (wt q hp).resolve_left nz
  rw [mapped] at found
  cases found
  rw [op] at types
  have nominal := typed.trans (types q hp)
  cases d with
  | word => cases nominal
  | privateVal h =>
    obtain ⟨owner,typ⟩ := Prod.mk.inj (Option.some.inj nominal)
    simp [sameType,owner,typ]

#print axioms whole_value_write
#print axioms wt_step
#print axioms wt_supplies_read

/-- Freshness is per address. A reservation fixes one nominal type even
before there is a runtime value to read. The first initialization must
satisfy the reservation. Unwritten storage is not a source of values. -/
inductive Phase where | vacant | unwritten (reserved : Ty) | initialized (v : Data)
  deriving DecidableEq

def relaxed (cell : Phase) (target : Ty) : Prop :=
  match cell with | .unwritten _ => True | .initialized d => tag d = target | .vacant => False

def pinned (cell : Phase) (target : Ty) : Prop :=
  match cell with | .unwritten ty => ty = target | .initialized d => tag d = target | .vacant => False

theorem arbitrary_fresh_aliases_fail :
    relaxed (.unwritten none) none ∧ relaxed (.unwritten none) (some (0,1)) ∧
    ¬ relaxed (.initialized (.word 0)) (some (0,1)) := by simp [relaxed,tag]

theorem initialize_reserved {target : Ty} {value : Data} (checked : tag value = target) :
    ∀ alias, pinned (.unwritten target) alias → pinned (.initialized value) alias :=
  fun _ same => checked.trans same

/-- These primitives are imported calls in previously unbound function slots.
All user-function calls and returns still execute Calls.step. -/
inductive Prim where
  | allocValue
  | reserve
  | initialize
  | release
  | resizeStay
  | resizeMove
  deriving DecidableEq

abbrev Imports := Nat → Option Prim
structure Memory where
  core : State
  holes : List Int
  blank : Int → Option Ty

def loaded : Memory → Int → Phase := fun s a =>
  match s.core.world.heap a with
  | some d => .initialized d
  | none => match s.blank a with | none => .vacant | some t => .unwritten t

def tagValue : Ty → Data
  | none => .word 0
  | some (m,t) => .privateVal ⟨m,t,.forged,0,0⟩

/-- A tag-only view for the WT proof. The fabricated tag carrier in an
unwritten cell is never read by the evaluator or counted as a private value. -/
def overlay (h : Heap) (blank : Int → Option Ty) : Heap :=
  fun a => (h a).orElse fun _ => (blank a).map tagValue

def shadow (s : Memory) : State :=
  {s.core with world := {s.core.world with heap := overlay s.core.world.heap s.blank}}

def WellTyped (s : Memory) : Prop := HeapWT (shadow s)

def setAt {α : Type} (table : Int → α) (a : Int) (v : α) : Int → α :=
  fun k => if k = a then v else table k

def clearPtr (r : Regs) : Regs := {r with pointer := none}

def choose (s : Memory) : Option (Int × Nat × List Int) :=
  let (a,n,rest) := match s.holes with
    | k::ks => (k,s.core.world.fresh,ks)
    | [] => (Int.ofNat s.core.world.fresh,s.core.world.fresh+1,[])
  if a > 0 && (s.core.world.heap a).isNone && (s.blank a).isNone then some (a,n,rest) else none

def replaceWorld (s : Memory) (w : World) : Memory :=
  {s with core := {s.core with world := w}}

def allocated (s : Memory) (a : Int) : Bool :=
  a != 0 && ((s.core.world.heap a).isSome || (s.blank a).isSome)

def runPrim (s : Memory) : Prim → Option Memory
  | .allocValue | .reserve => none -- implemented by allocation below
  | .initialize => do
    let q ← s.core.world.reg.pointer
    let requested ← s.blank q.addr
    if q.addr = 0 || (s.core.world.heap q.addr).isSome then none else
    if tag s.core.world.reg.data != requested || q.target != requested then none else
    let w := {s.core.world with heap := put s.core.world.heap q.addr s.core.world.reg.data}
    return {(replaceWorld s w) with blank := setAt s.blank q.addr none}
  | .release => do
    let q ← s.core.world.reg.pointer
    if !allocated s q.addr then none else
    let w := {s.core.world with reg := clearPtr s.core.world.reg, heap := setAt s.core.world.heap q.addr none}
    return {(replaceWorld s w) with holes := q.addr::s.holes, blank := setAt s.blank q.addr none}
  | .resizeStay => do
    let q ← s.core.world.reg.pointer
    if allocated s q.addr then some s else none
  | .resizeMove => do
    let q ← s.core.world.reg.pointer
    if !allocated s q.addr then none else
    let (dst,n,ks) ← choose s
    if dst = q.addr then none else
    let moved := setAt (setAt s.core.world.heap q.addr none) dst (s.core.world.heap q.addr)
    let reservations := setAt (setAt s.blank q.addr none) dst (s.blank q.addr)
    let w := {reg := ptrAt s.core.world.reg dst .allocation q.marks q.target, heap := moved, fresh := n}
    return {(replaceWorld s w) with holes := q.addr::ks, blank := reservations}

def allocation (s : Memory) (reserve : Bool) : Option Memory := do
  let (a,n,rest) ← choose s
  let v := s.core.world.reg.data
  let ty := tag v
  let w := {reg := ptrAt s.core.world.reg a .allocation clean ty,
            heap := if reserve then s.core.world.heap else put s.core.world.heap a v, fresh := n}
  return {(replaceWorld s w) with holes := rest, blank := setAt s.blank a (if reserve then some ty else none)}

def evalPrim (s : Memory) : Prim → Option Memory
  | .allocValue => allocation s false
  | .reserve => allocation s true
  | other => runPrim s other

def dispatch (p : Program) (imports : Imports) (s : State) : Option (Prim × List Frame) := do
  let f::tail := s.stack | none
  let c::rest := f.rest | none
  let .call target := c.op | none
  if p[target]?.isSome then none else
  let prim ← imports target
  return (prim,{f with rest:=rest}::tail)

inductive MOutcome where | running (s : Memory) | fault (status : Nat) | done

/-- A preexisting reserved address cannot be handed out by either of the
original frontier allocation instructions. -/
def frontierReady (s : Memory) : Bool :=
  match s.core.stack with
  | f :: _ => match f.rest with
    | c :: _ => !freshOp c.op || ((overlay s.core.world.heap s.blank) s.core.world.fresh).isNone
    | _ => true
  | _ => true

def estep (p : Program) (imports : Imports) (s : Memory) : MOutcome :=
  match dispatch p imports s.core with
  | some (prim,continuation) =>
    match evalPrim s prim with
    | none => .fault 1
    | some next => .running {next with core := {next.core with stack := continuation}}
  | none => if !frontierReady s then .fault 1 else match step p s.core with
    | .running next => .running {s with core := next}
    | .fault status => .fault status
    | .done => .done

def minitial (f : Fn) : Memory := ⟨initial f,[],fun _ => none⟩
def mrun (p : Program) (imports : Imports) (s : Memory) : Nat → MOutcome
  | 0 => .running s
  | n+1 => match mrun p imports s n with
    | .running mid => estep p imports mid
    | other => other

def baseState (out : MOutcome) : State :=
  match out with | .running s => s.core | _ => initial issuer

def primitiveTable : Imports
  | 10 => some .allocValue
  | 11 => some .release
  | 12 => some .resizeMove
  | 13 => some .resizeStay
  | 14 => some .reserve
  | 15 => some .initialize
  | _ => none

/-- Closed setup allocates T, creates U and passes the T pointer and U value
to another ordinary module. The suffix has four transitions. -/
def reuseProducer : Fn := ⟨0,false,[⟨.construct 0 1,false⟩,⟨.call 10,false⟩,
                                      ⟨.construct 0 2,false⟩,⟨.call 1,false⟩]⟩
def reuseClient : Fn := ⟨1,false,[⟨.call 11,false⟩,⟨.call 10,false⟩,
                                    ⟨.argument,false⟩,⟨.load 0 1,false⟩]⟩
def reuseProgram : Program := [reuseProducer,reuseClient]
def reuseAt (n : Nat) := mrun reuseProgram primitiveTable (minitial reuseProducer) n

def stale : Memory := match reuseAt 4 with | .running s => s | _ => minitial reuseProducer

theorem four_step_stale_read :
    let after := fun n => baseState (mrun reuseProgram primitiveTable stale n)
    reuseAt 4 = .running stale ∧ trusted reuseProgram 0 = false ∧ trusted reuseProgram 1 = false ∧
    (after 1).world.heap 1 = none ∧
    (after 2).world.heap 1 = some (.privateVal ⟨0,2,.issued,0,0⟩) ∧
    ((after 3).world.reg.pointer.map Ptr.target) = some (some (0,1)) ∧
    (after 4).world.reg.data = .privateVal ⟨0,1,.forged,0,0⟩ := by
  exact ⟨rfl,rfl,rfl,rfl,rfl,rfl,rfl⟩

theorem trusted_cast_fails_wt :
    let pre := readWorld (iterate transferProg (initial issuer) 1)
    let post := readWorld (iterate transferProg (initial issuer) 2)
    RWT pre.heap pre.reg ∧ ¬ RWT post.heap post.reg := by
  constructor
  · intro q has
    change some _ = some q at has
    cases Option.some.inj has
    exact Or.inr ⟨.word 0,rfl,rfl⟩
  · intro wt
    obtain zero | ⟨d,mapped,ty⟩ := wt _ rfl
    · contradiction
    · change some (.word 0 : Data) = some d at mapped
      cases mapped; cases ty

#print axioms arbitrary_fresh_aliases_fail
#print axioms initialize_reserved
#print axioms four_step_stale_read
#print axioms trusted_cast_fails_wt

def wview (w : World) (blank : Int → Option Ty) : World :=
  {w with heap := overlay w.heap blank}

@[simp] theorem overlay_put (h blank a d) :
    overlay (put h a d) blank = put (overlay h blank) a d := by
  funext k
  by_cases eq : k = a <;> simp [overlay,put,eq]

theorem resolved_shadow {w pair} (b) (ev : resolveCell w = .ok pair) :
    resolveCell (wview w b) = .ok pair := by
  unfold resolveCell at ev ⊢
  split at ev <;> try contradiction
  rename_i q hp
  split at ev <;> try contradiction
  rename_i nz
  split at ev <;> try contradiction
  rename_i d mapped
  cases ev
  simp [wview,overlay,hp,nz,mapped]

theorem local_shadow {w f op next} (b) (ev : localOp w f op = .ok next) :
    localOp (wview w b) f op = .ok (wview next b) := by
  cases op with
  | write | load =>
    cases h : resolveCell w with
    | error n => simp [localOp,h,Bind.bind,Except.bind] at ev
    | ok pair =>
      have lifted := resolved_shadow b h
      simp [localOp,h,Bind.bind,Except.bind,pure,Except.pure] at ev
      subst next
      simp only [wview] at lifted
      simp [localOp,Bind.bind,Except.bind,pure,Except.pure,wview,lifted]
  | _ =>
    simp only [localOp,wview] at ev ⊢
    all_goals repeat' first | split at ev | contradiction | cases ev <;> simp_all

theorem step_shadow {p s next} (blank) (ev : step p s = .running next) :
    step p {s with world:=wview s.world blank} =
      .running {next with world := wview next.world blank} := by
  obtain ⟨w,stk⟩ := s
  cases stk with
  | nil => cases ev
  | cons f tail =>
    cases code : f.rest with
    | nil =>
      simp [step,code] at ev; subst next; simp [step,code]
    | cons c rest =>
      simp only [step,code] at ev ⊢
      split at ev
      · rename_i target op
        split at ev
        · cases ev
        · rename_i g found; cases ev; rfl
      · rename_i cmd notCall
        split at ev
        · cases ev
        · rename_i w' localEv
          cases ev
          rw [local_shadow blank localEv]

/-- Only the consumed active raw cursor may name the removed address.
This covers all stored function arguments. refAddr and private address
payloads are also checked separately by the release contract below. -/
def NoSavedRaw (stk : List Frame) (a : Int) : Prop :=
  ∀ f ∈ stk, ∀ q, f.arg.pointer = some q → q.addr ≠ a

def NoLatent (r : Regs) (a : Int) : Prop :=
  r.refAddr ≠ some a ∧ ∀ h, r.data = .privateVal h → (h.ckPtr : Int) ≠ a

def NoLiveAlias (s : Memory) (a : Int) : Prop :=
  NoSavedRaw s.core.stack a ∧ NoLatent s.core.world.reg a ∧
  (∀ f ∈ s.core.stack, NoLatent f.arg a) ∧
  (∀ k d, k ≠ a → s.core.world.heap k = some (.privateVal d) → (d.ckPtr : Int) ≠ a)

theorem stale_has_live_saved_alias : ¬ NoLiveAlias stale 1 := by
  intro copies
  let f := stale.core.stack[0]'(by decide)
  have bad := copies.1 f (List.getElem_mem ..) _ (by rfl)
  exact bad rfl

theorem dispatch_stack {p imports s prim kont}
    (dispatches : dispatch p imports s = some (prim,kont)) :
    ∃ f tail rest, s.stack = f::tail ∧ kont = {f with rest:=rest}::tail := by
  cases stk : s.stack with
  | nil => simp [dispatch,stk] at dispatches
  | cons f tail =>
    cases code : f.rest with
    | nil => simp [dispatch,stk,code] at dispatches
    | cons c rest =>
      cases op : c.op <;> simp [dispatch,stk,code,op] at dispatches
      rename_i target
      obtain ⟨_,resolve⟩ := dispatches
      cases imported : imports target <;> simp [imported] at resolve
      exact ⟨f,tail,rest,rfl,resolve.2.symm⟩

theorem next_stack_wt {p imports s prim kont heap}
    (disp : dispatch p imports s = some (prim,kont)) (saved : StackWT heap s.stack) :
    StackWT heap kont := by
  obtain ⟨f,tail,rest,stk,rfl⟩ := dispatch_stack disp
  rw [stk] at saved
  intro x mem
  rcases List.mem_cons.mp mem with eq|old
  · cases eq; exact saved f (List.Mem.head _)
  · exact saved x (List.Mem.tail _ old)


theorem observe_saved {heap newHeap stk a} (known : StackWT heap stk)
    (noAlias : NoSavedRaw stk a)
    (frame : ∀ k, k ≠ a → ∀ v, heap k = some v →
      ∃ d, newHeap k = some d ∧ tag d = tag v) : StackWT newHeap stk := by
  intro f mem q hp
  rcases known f mem q hp with z|⟨v,h,ty⟩
  · exact Or.inl z
  · obtain ⟨d,found,typed⟩ := frame _ (noAlias f mem q hp) _ h
    exact Or.inr ⟨d,found,typed.trans ty⟩

theorem release_preserves {s next} (old : WellTyped s)
    (aliases : ∀ q, s.core.world.reg.pointer = some q → NoLiveAlias s q.addr)
    (ev : evalPrim s .release = some next) : WellTyped next := by
  cases hp : s.core.world.reg.pointer with
  | none => simp [evalPrim,runPrim,hp] at ev
  | some q =>
    by_cases existsCell : allocated s q.addr = true
    · simp [evalPrim,runPrim,hp,existsCell] at ev
      subst next
      refine And.intro ?_ ?_
      · intro ptr eq; cases eq
      apply observe_saved old.2 (aliases q hp).1
      intro k ne v h
      exact ⟨v,by simpa [shadow,overlay,replaceWorld,setAt,ne] using h,rfl⟩
    · simp [evalPrim,runPrim,hp,existsCell] at ev

theorem choose_vacant {s a n ks} (ev : choose s = some (a,n,ks)) :
    0 < a ∧ s.core.world.heap a = none ∧ s.blank a = none := by
  unfold choose at ev
  cases holes : s.holes <;> simp [holes] at ev
  all_goals obtain ⟨⟨⟨positive,empty⟩,blank⟩,eqs⟩ := ev
  all_goals simp_all <;> omega

theorem allocated_nonzero {s a} (h : allocated s a = true) : a ≠ 0 := by
  simp [allocated] at h; exact h.1

theorem moving_preserves {s next} (old : WellTyped s)
    (aliases : ∀ q, s.core.world.reg.pointer = some q → NoLiveAlias s q.addr)
    (ev : evalPrim s .resizeMove = some next) : WellTyped next := by
  cases hp : s.core.world.reg.pointer with
  | none => simp [evalPrim,runPrim,hp] at ev
  | some q =>
    by_cases source : allocated s q.addr = true
    · cases alloc : choose s with
      | none => simp [evalPrim,runPrim,hp,alloc] at ev
      | some triple =>
        obtain ⟨dst,n,ks⟩ := triple
        by_cases different : dst = q.addr
        · simp [evalPrim,runPrim,hp,source,alloc,different] at ev
        · simp [evalPrim,runPrim,hp,source,alloc,different] at ev
          subst next
          obtain ⟨v,priorCell,ty⟩ := (old.1 q hp).resolve_left (allocated_nonzero source)
          refine ⟨assign_ptr (Or.inr ⟨v,?_,ty⟩),?_⟩
          · simpa [shadow,overlay,replaceWorld,setAt] using priorCell
          · apply observe_saved old.2 (aliases q hp).1
            intro k noOld x lookup
            by_cases target : k = dst
            · obtain ⟨_,empty,blank⟩ := choose_vacant alloc
              simp [shadow,overlay,target,empty,blank] at lookup
            · exact ⟨x,by simpa [shadow,overlay,replaceWorld,setAt,target,noOld] using lookup,rfl⟩
    · simp [evalPrim,runPrim,hp,source] at ev

theorem kept_preserves {s next} (old : WellTyped s)
    (ev : evalPrim s .resizeStay = some next) : WellTyped next := by
  cases hp : s.core.world.reg.pointer <;> simp [evalPrim,runPrim,hp] at ev
  obtain ⟨_,eq⟩ := ev
  exact eq ▸ old


theorem allocation_preserves {s next} (r : Bool) (old : WellTyped s)
    (ev : allocation s r = some next) : WellTyped next := by
  cases picked : choose s with
  | none => simp [allocation,picked] at ev
  | some triple =>
    obtain ⟨a,n,ks⟩ := triple
    obtain ⟨_,empty,unreserved⟩ := choose_vacant picked
    simp [allocation,picked] at ev
    subst next
    cases r <;> constructor
    · apply assign_ptr; exact Or.inr ⟨_,by simp [shadow,replaceWorld,put],rfl⟩
    · intro f mem q hp
      rcases old.2 f mem q hp with z|⟨d,prior,ty⟩
      · exact Or.inl z
      · by_cases hit : q.addr = a
        · simp [shadow,overlay,hit,empty,unreserved] at prior
        · exact Or.inr ⟨d,by simpa [shadow,replaceWorld,overlay,put,setAt,hit] using prior,ty⟩
    · apply assign_ptr; apply Or.inr; refine ⟨tagValue (tag s.core.world.reg.data),?_,?_⟩
      · simp [shadow,overlay,replaceWorld,empty,setAt]
      · cases v : s.core.world.reg.data <;> rfl
    · intro f mem q hp
      rcases old.2 f mem q hp with z|⟨d,prior,ty⟩
      · exact Or.inl z
      · by_cases hit : q.addr = a
        · simp [shadow,overlay,hit,empty,unreserved] at prior
        · exact Or.inr ⟨d,by simpa [shadow,replaceWorld,overlay,setAt,hit] using prior,ty⟩

theorem first_write_preserves {s next} (old : WellTyped s)
    (ev : evalPrim s .initialize = some next) : WellTyped next := by
  cases hp : s.core.world.reg.pointer with
  | none => simp [evalPrim,runPrim,hp] at ev
  | some q =>
    cases blank : s.blank q.addr with
    | none => simp [evalPrim,runPrim,hp,blank] at ev
    | some t =>
      by_cases zero : q.addr = 0
      · simp [evalPrim,runPrim,hp,zero] at ev
      · cases empty : s.core.world.heap q.addr with
        | some v => simp [evalPrim,runPrim,hp,blank,empty,zero] at ev
        | none =>
          by_cases matched : tag s.core.world.reg.data = t ∧ q.target = t
          · obtain ⟨ty,tgt⟩ := matched
            simp [evalPrim,runPrim,hp,blank,empty,zero,ty,tgt] at ev
            subst next
            have ext : ExtendsTags (overlay s.core.world.heap s.blank)
                (overlay (put s.core.world.heap q.addr s.core.world.reg.data) (setAt s.blank q.addr none)) := by
              intro k d found
              by_cases touched : k = q.addr
              · subst k; simp [overlay,empty,blank] at found
                subst d
                refine ⟨s.core.world.reg.data, by simp [overlay,put],?_⟩
                cases t <;> simpa [tagValue,tag] using ty
              · exact ⟨d,by simpa [overlay,put,setAt,touched] using found,rfl⟩
            exact ⟨lift_reg ext old.1,fun f mem => lift_reg ext (old.2 f mem)⟩
          · simp [evalPrim,runPrim,hp,blank,empty,zero] at ev
            exact False.elim (matched ev.1)

def requiresRaw : Prim → Bool
  | .release | .resizeMove | .resizeStay => true
  | _ => false

def Gate (p : Program) (imports : Imports) (s : State) : Prop :=
  CommandsAt s fun f c => ∀ prim kont, dispatch p imports s = some (prim,kont) →
    requiresRaw prim = true → c.handler = true ∨ f.fn.raw = true

theorem dispatch_has_command {p imports s prim kont} (dis : dispatch p imports s = some (prim,kont)) :
    ∃ f tail c rest, s.stack = f::tail ∧ f.rest = c::rest := by
  cases stk : s.stack with
  | nil => simp [dispatch,stk] at dis
  | cons f tail =>
    cases code : f.rest with
    | nil => simp [dispatch,stk,code] at dis
    | cons c rest => exact ⟨f,tail,c,rest,rfl,code⟩

theorem lifetime_gate_excludes_untrusted {p imports s prim kont}
    (outside : NonTrusted p s) (gate : Gate p imports s)
    (baseEffects : CommandsAt s fun f c => Effects p f c)
    (dis : dispatch p imports s = some (prim,kont)) (raw : requiresRaw prim = true) : False := by
  obtain ⟨f,tail,c,rest,stk,code⟩ := dispatch_has_command dis
  have out := outside f tail stk
  have effects := baseEffects f tail c rest stk code
  rcases gate f tail c rest stk code prim kont dis raw with mask|row
  · have bad := effects.2.2 mask; simp [out] at bad
  · have bad := effects.2.1 row; simp [out] at bad

theorem prim_keeps_stack {s mid} (prim : Prim) (changed : evalPrim s prim = some mid) :
    mid.core.stack = s.core.stack := by
  cases prim <;> simp only [evalPrim,allocation,runPrim,Bind.bind,Option.bind,pure] at changed
  all_goals repeat' first | (split at changed <;> try dsimp only at changed) | contradiction | cases changed <;> rfl

theorem estep_untrusted {p imports s next} (old : WellTyped s)
    (outside : NonTrusted p s.core) (gate : Gate p imports s.core)
    (ordinary : CommandsAt s.core fun f c =>
      Effects p f c ∧ OperandTypes s.core.world c.op ∧ Formation (shadow s).world c.op)
    (ev : estep p imports s = .running next) : WellTyped next := by
  cases dis : dispatch p imports s.core with
  | none =>
    cases ready : frontierReady s with
    | false => simp [estep,dis,ready] at ev
    | true =>
      cases coreEv : step p s.core <;> simp [estep,dis,ready,coreEv] at ev
      subst next
      apply wt_step old outside _ (step_shadow s.blank coreEv)
      intro f tail c rest stk code
      obtain ⟨eff,ty,frm⟩ := ordinary f tail c rest stk code
      refine ⟨eff,ty,frm,?_⟩
      intro alloc
      change s.core.stack = _ at stk
      simpa [frontierReady,stk,code,alloc,shadow] using ready
  | some pair =>
    obtain ⟨prim,kont⟩ := pair
    cases changed : evalPrim s prim with
    | none => simp [estep,dis,changed] at ev
    | some mid =>
      simp [estep,dis,changed] at ev
      subst next
      have good : WellTyped mid := by
        cases prim with
        | allocValue => exact allocation_preserves false old changed
        | reserve => exact allocation_preserves true old changed
        | «initialize» => exact first_write_preserves old changed
        | release | resizeMove | resizeStay =>
          exact False.elim (lifetime_gate_excludes_untrusted outside gate
            (fun f tail c rest stk code => (ordinary f tail c rest stk code).1) dis rfl)
      refine ⟨good.1,next_stack_wt dis ?_⟩
      rw [← prim_keeps_stack prim changed]
      exact good.2


theorem set_option_ok {heap : Heap} (good : HeapOK heap) (a : Int) {slot : Option Data}
    (content : ∀ d, slot = some d → DataOK d) : HeapOK (setAt heap a slot) := by
  intro k v eq
  by_cases hits : k = a
  · exact content _ (by simpa [setAt,hits] using eq)
  · exact good _ _ (by simpa [setAt,hits] using eq)

theorem allocate_origin {s next} (r : Bool) (ok : StateOK s.core)
    (ev : allocation s r = some next) : StateOK next.core := by
  cases chosen : choose s with
  | none => simp [allocation,chosen] at ev
  | some triple =>
    obtain ⟨a,n,ks⟩ := triple
    simp [allocation,chosen] at ev; subst next
    cases r
    · exact ⟨⟨ptr_at_ok _ _ _ _ ok.1.1.1 trivial,put_ok ok.1.2 _ _ ok.1.1.1⟩,ok.2⟩
    · exact ⟨⟨ptr_at_ok _ _ _ _ ok.1.1.1 trivial,ok.1.2⟩,ok.2⟩

theorem prim_origin {s next} (prim : Prim) (ok : StateOK s.core)
    (ev : evalPrim s prim = some next) : StateOK next.core := by
  cases prim with
  | allocValue => exact allocate_origin false ok ev
  | reserve => exact allocate_origin true ok ev
  | release =>
    cases hp : s.core.world.reg.pointer with
    | none => simp [evalPrim,runPrim,hp] at ev
    | some q =>
      by_cases alive : allocated s q.addr = true
      · simp [evalPrim,runPrim,hp,alive] at ev; subst next
        refine ⟨⟨⟨ok.1.1.1,?_⟩,set_option_ok ok.1.2 _ (by intro d eq; cases eq)⟩,ok.2⟩
        intro ptr h; cases h
      · simp [evalPrim,runPrim,hp,alive] at ev
  | resizeStay =>
    cases hp : s.core.world.reg.pointer <;> simp [evalPrim,runPrim,hp] at ev
    exact ev.2 ▸ ok
  | «initialize» =>
    cases hp : s.core.world.reg.pointer with
    | none => simp [evalPrim,runPrim,hp] at ev
    | some q =>
      cases virgin : s.blank q.addr with
      | none => simp [evalPrim,runPrim,hp,virgin] at ev
      | some t =>
        simp [evalPrim,runPrim,hp,virgin] at ev
        obtain ⟨_,_,eq⟩ := ev
        subst next
        exact ⟨⟨ok.1.1,put_ok ok.1.2 _ _ ok.1.1.1⟩,ok.2⟩
  | resizeMove =>
    cases hp : s.core.world.reg.pointer with
    | none => simp [evalPrim,runPrim,hp] at ev
    | some q =>
      cases chosen : choose s with
      | none => simp [evalPrim,runPrim,hp,chosen] at ev
      | some triple =>
        obtain ⟨a,n,ks⟩ := triple
        simp [evalPrim,runPrim,hp,chosen] at ev
        obtain ⟨_,_,eq⟩ := ev
        subst next
        have dropped := set_option_ok ok.1.2 q.addr (slot:=none) (by intro v h; cases h)
        exact ⟨⟨ptr_at_ok _ _ _ _ ok.1.1.1 trivial,set_option_ok dropped _ (ok.1.2 q.addr)⟩,ok.2⟩

theorem protected_primitive_wt {s next prim} (old : WellTyped s)
    (noAlias : (prim = .release ∨ prim = .resizeMove) →
      ∀ q, s.core.world.reg.pointer = some q → NoLiveAlias s q.addr)
    (ev : evalPrim s prim = some next) : WellTyped next := by
  cases prim with
  | allocValue => exact allocation_preserves false old ev
  | reserve => exact allocation_preserves true old ev
  | «initialize» => exact first_write_preserves old ev
  | resizeStay => exact kept_preserves old ev
  | release => exact release_preserves old (noAlias (.inl rfl)) ev
  | resizeMove => exact moving_preserves old (noAlias (.inr rfl)) ev

theorem live_supplies_read {s c} (wt : WellTyped s) (types : OperandTypes s.core.world c.op) :
    RuntimeMatch s.core.world c := by
  have liftedTypes : OperandTypes (shadow s).world c.op := by
    cases op : c.op <;> simp_all [OperandTypes,shadow]
  have shadowMatch := wt_supplies_read (c:=c) wt.1 liftedTypes
  cases op : c.op <;> simp only [RuntimeMatch,op] <;> try trivial
  intro pair mapped
  simp only [RuntimeMatch,op] at shadowMatch
  exact shadowMatch pair (resolved_shadow s.blank mapped)

theorem estep_origin_tags {p imports s next} (old : StateOK s.core) (wt : WellTyped s)
    (typed : CommandsAt s.core (fun f c => OperandTypes s.core.world c.op ∧ FieldOK f c.op))
    (ev : estep p imports s = .running next) : StateOK next.core := by
  cases dis : dispatch p imports s.core with
  | none =>
    cases ready : frontierReady s with
    | false => simp [estep,dis,ready] at ev
    | true =>
      cases coreEv : step p s.core <;> simp [estep,dis,ready,coreEv] at ev
      subst next
      apply step_preserves_tags old _ coreEv
      intro f tail c rest stk code
      obtain ⟨ty,field⟩ := typed f tail c rest stk code
      exact ⟨field,live_supplies_read wt ty⟩
  | some pair =>
    obtain ⟨prim,kont⟩ := pair
    cases changed : evalPrim s prim with
    | none => simp [estep,dis,changed] at ev
    | some mid =>
      simp [estep,dis,changed] at ev; subst next
      have origin := prim_origin prim old changed
      obtain ⟨f,tail,rest,stk,rfl⟩ := dispatch_stack dis
      refine ⟨origin.1,?_⟩
      intro x mem
      rcases List.mem_cons.mp mem with eq|prior
      · cases eq; exact old.2 f (by simp [stk])
      · exact old.2 _ (by simp [stk,prior])

theorem estep_origin {p imports mode s next} (old : StateOK s.core) (wt : WellTyped s)
    (typed : CommandsAt s.core (fun f c => Typing p mode s.core.world f c))
    (ev : estep p imports s = .running next) : StateOK next.core := by
  apply estep_origin_tags old wt _ ev
  intro f tail c rest stk code
  have localTypes := typed f tail c rest stk code
  exact ⟨localTypes.1,localTypes.2.1⟩

inductive MReach (p : Program) (imports : Imports) (start : Memory) : Memory → Prop where
  | zero : MReach p imports start start
  | snoc {s t} : MReach p imports start s → estep p imports s = .running t → MReach p imports start t

def TrustedAt (p : Program) (s : Memory) : Prop :=
  ∃ f tail, s.core.stack = f::tail ∧ trusted p f.fn.owner = true

def TrustedWT (p : Program) (imports : Imports) (start : Memory) : Prop :=
  ∀ s t, MReach p imports start s → TrustedAt p s → WellTyped s →
    estep p imports s = .running t → WellTyped t

def LifetimeDischarge (mode : Mode) (p : Program) (imports : Imports) (s : State) : Prop :=
  CommandsAt s fun _ c => ∀ prim kont, dispatch p imports s = some (prim,kont) →
    requiresRaw prim = true → c.handler = true →
      mark mode ((s.world.reg.pointer.map Ptr.marks).getD clean) = false

def CheckedProgram (p : Program) (imports : Imports) (mode : Mode) (start : Memory) : Prop :=
  ∀ s, MReach p imports start s →
    CommandsAt s.core (fun f c => Typing p mode s.core.world f c) ∧
    Gate p imports s.core ∧ LifetimeDischarge mode p imports s.core ∧
    CommandsAt s.core (fun f c => trusted p f.fn.owner = false → Formation (shadow s).world c.op)

theorem empty_wt (f : Fn) : WellTyped (minitial f) := by
  have empty : RWT (shadow (minitial f)).world.heap emptyRegs := by intro q eq; cases eq
  refine ⟨empty,?_⟩
  intro x mem
  change x ∈ [_] at mem
  rcases List.mem_singleton.mp mem with rfl
  exact empty

theorem issued_under_wt {p : Program} {imports mode f last} {entry : Nat}
    (launch : p[entry]? = some f) (reached : MReach p imports (minitial f) last)
    (typed : CheckedProgram p imports mode (minitial f))
    (trustedPreserves : TrustedWT p imports (minitial f)) :
    WellTyped last ∧ StateOK last.core := by
  induction reached with
  | zero =>
    have init : enter p entry = some (initial f) := by simp [enter,initial,launch]
    exact ⟨empty_wt f,enter_ok init⟩
  | @snoc s t past ev ih =>
    obtain ⟨localTypes,gate,_,formation⟩ := typed s past
    refine ⟨?_,estep_origin ih.2 ih.1 localTypes ev⟩
    by_cases trustedNow : TrustedAt p s
    · exact trustedPreserves s t past trustedNow ih.1 ev
    · have out : NonTrusted p s.core := by
        intro fn tl stk
        cases h : trusted p fn.fn.owner with
        | false => rfl
        | true => exact False.elim (trustedNow ⟨fn,tl,stk,h⟩)
      apply estep_untrusted ih.1 out gate _ ev
      intro fn tl c rest stk code
      have checked := localTypes fn tl c rest stk code
      exact ⟨checked.2.2.1,checked.1,formation fn tl c rest stk code (out fn tl stk)⟩

theorem t1a_wt {p : Program} {imports f last} {entry : Nat} (launch : p[entry]? = some f)
    (run : MReach p imports (minitial f) last) (typed : CheckedProgram p imports .d1prime (minitial f))
    (trustedPreserves : TrustedWT p imports (minitial f)) : StateOK last.core :=
  (issued_under_wt launch run typed trustedPreserves).2

theorem t5_wt {p : Program} {imports f last} {entry : Nat} (launch : p[entry]? = some f)
    (run : MReach p imports (minitial f) last) (typed : CheckedProgram p imports .d1double (minitial f))
    (trustedPreserves : TrustedWT p imports (minitial f)) : StateOK last.core :=
  (issued_under_wt launch run typed trustedPreserves).2

#print axioms estep_untrusted
#print axioms protected_primitive_wt
#print axioms t1a_wt
#print axioms t5_wt

/-- Moving copies the old payload. A self-reference inside the moved cell
survives at its new address unless relocation rewrites that field. -/
def ReleaseSafe (prim : Prim) (s : Memory) : Prop :=
  (prim = .release ∨ prim = .resizeMove) →
    ∀ q, s.core.world.reg.pointer = some q → NoLiveAlias s q.addr ∧
      (prim = .resizeMove → ∀ h, s.core.world.heap q.addr = some (.privateVal h) →
        (h.ckPtr : Int) ≠ q.addr)

theorem protected_lifetime_step {p imports s next prim kont}
    (old : WellTyped s) (dispatches : dispatch p imports s.core = some (prim,kont))
    (required : requiresRaw prim = true) (gate : Gate p imports s.core)
    (effects : CommandsAt s.core fun f c => Effects p f c)
    (aliases : ReleaseSafe prim s) (ev : estep p imports s = .running next) :
    TrustedAt p s ∧ WellTyped next := by
  obtain ⟨f,tail,c,rest,stk,code⟩ := dispatch_has_command dispatches
  have fx := effects f tail c rest stk code
  refine ⟨⟨f,tail,stk,?_⟩,?_⟩
  · rcases gate f tail c rest stk code prim kont dispatches required with handled|row
    · exact fx.2.2 handled
    · exact fx.2.1 row
  · cases pc : evalPrim s prim with
    | none => simp [estep,dispatches,pc] at ev
    | some mid =>
      simp [estep,dispatches,pc] at ev; subst next
      have good := protected_primitive_wt old (fun change q hp => (aliases change q hp).1) pc
      refine ⟨good.1,next_stack_wt dispatches ?_⟩
      rw [← prim_keeps_stack prim pc]
      exact good.2

theorem stale_release_refused_by_gate : ¬ Gate reuseProgram primitiveTable stale.core := by
  intro gate
  let f := stale.core.stack[0]'(by decide)
  have bad := gate f _ ⟨.call 11,false⟩ _ (by rfl) (by rfl) .release _ (by rfl) rfl
  cases bad <;> contradiction

def badIndexFn : Fn := ⟨0,false,[⟨.index 2 1,false⟩]⟩
def twoCells : Heap := put (put (fun _ => none) 1 (.privateVal ⟨0,1,.issued,0,0⟩))
  2 (.privateVal ⟨0,2,.issued,0,0⟩)
def indexInitial : State :=
  ⟨⟨ptrAt emptyRegs 1 .allocation clean (some (0,1)),twoCells,3⟩,
    [⟨badIndexFn,badIndexFn.code,emptyRegs⟩]⟩

theorem numeric_bound_alone_insufficient :
    let after := match step [badIndexFn] indexInitial with | .running s => s | _ => indexInitial
    NonTrusted [badIndexFn] indexInitial ∧ HeapWT indexInitial ∧ ¬ HeapWT after := by
  refine ⟨?_,?_,?_⟩
  · intro f tail eq; cases eq; rfl
  · refine ⟨assign_ptr (.inr ⟨_,rfl,rfl⟩),?_⟩
    intro x mem
    change x ∈ [_] at mem
    cases List.mem_singleton.mp mem
    intro q eq; cases eq
  · intro ok
    obtain zero|⟨d,found,ty⟩ := ok.1 _ rfl
    · contradiction
    · change some (.privateVal ⟨0,2,.issued,0,0⟩ : Data) = some d at found
      cases found; cases ty

def safeOwner : Fn := ⟨0,false,[⟨.integer 7,false⟩,⟨.call 10,false⟩,
  ⟨.call 13,true⟩,⟨.call 12,true⟩,⟨.call 11,true⟩,⟨.call 10,false⟩]⟩
def safeAt (n : Nat) : Memory :=
  match mrun [safeOwner] primitiveTable (minitial safeOwner) n with
  | .running s => s
  | _ => minitial safeOwner

theorem protected_realloc_execution :
    trusted [safeOwner] 0 = true ∧
    ((safeAt 3).core.world.reg.pointer.map Ptr.addr) = some 1 ∧
    (safeAt 4).core.world.heap 1 = none ∧ (safeAt 4).core.world.heap 2 = some (.word 7) ∧
    (safeAt 5).core.world.heap 2 = none ∧ (safeAt 6).core.world.heap 2 = some (.word 7) :=
  ⟨rfl,rfl,rfl,rfl,rfl,rfl⟩

theorem safe_move_no_alias : ReleaseSafe .resizeMove (safeAt 3) := by
  intro change q hp
  change some _ = some q at hp
  cases Option.some.inj hp
  refine ⟨⟨?_,?_,?_,?_⟩,?_⟩
  · intro f mem ptr has
    change f ∈ [_] at mem
    cases List.mem_singleton.mp mem
    cases has
  · exact ⟨by decide,by intro h eq; cases eq⟩
  · intro f mem
    change f ∈ [_] at mem
    cases List.mem_singleton.mp mem
    exact ⟨by decide,by intro h eq; cases eq⟩
  · intro k h other cell
    change (if k = 1 then some (Data.word 7) else none) = _ at cell
    split at cell <;> contradiction
  · intro moved h cell; cases cell

#print axioms protected_lifetime_step
#print axioms stale_release_refused_by_gate
#print axioms numeric_bound_alone_insufficient
#print axioms protected_realloc_execution
#print axioms safe_move_no_alias
end Sounio.ModulePrivacy.Calls.WT
