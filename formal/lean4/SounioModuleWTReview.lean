import SounioHeapWT

/-! Review 2: testing the discharge-independent global proof, decomposing
the global premise by module, and isolating the missing layout evidence.
The execution relation and allocator are unchanged. -/
namespace Sounio.ModulePrivacy.Calls.WT.Review2
open Sounio.ModulePrivacy.Calls
open Sounio.ModulePrivacy.Calls.WT

/-- Neither the ordinary handler taint predicate nor LifetimeDischarge occurs
in this contract. Raw still requires an authorized row/handler. -/
def NoDischarge (p : Program) (imports : Imports) (start : Memory) : Prop :=
  ∀ s, MReach p imports start s →
    CommandsAt s.core (fun f c =>
      OperandTypes s.core.world c.op ∧ FieldOK f c.op ∧ Effects p f c) ∧
    Gate p imports s.core ∧
    CommandsAt s.core (fun f c => trusted p f.fn.owner = false → Formation (shadow s).world c.op)

theorem drop_checks {p imports mode start} (old : CheckedProgram p imports mode start) :
    NoDischarge p imports start := by
  intro s run
  obtain ⟨typed,gate,_,form⟩ := old s run
  refine ⟨?_,gate,form⟩
  intro f tail c rest stk code
  obtain ⟨ty,field,eff,_⟩ := typed f tail c rest stk code
  exact ⟨ty,field,eff⟩

theorem issued_without_discharge {p : Program} {imports f last} {entry : Nat}
    (launch : p[entry]? = some f) (run : MReach p imports (minitial f) last)
    (typed : NoDischarge p imports (minitial f)) (tcb : TrustedWT p imports (minitial f)) :
    WellTyped last ∧ StateOK last.core := by
  induction run with
  | zero =>
    have init : enter p entry = some (initial f) := by simp [enter,initial,launch]
    exact ⟨empty_wt f,enter_ok init⟩
  | @snoc s next prior ev ih =>
    obtain ⟨localTypes,gate,formation⟩ := typed s prior
    refine ⟨?_,estep_origin_tags ih.2 ih.1 ?_ ev⟩
    · by_cases trustedNow : TrustedAt p s
      · exact tcb s next prior trustedNow ih.1 ev
      · have out : NonTrusted p s.core := by
          intro fn tl stk
          cases h : trusted p fn.fn.owner with
          | false => rfl
          | true => exact False.elim (trustedNow ⟨fn,tl,stk,h⟩)
        apply estep_untrusted ih.1 out gate _ ev
        intro fn tl c rest stk code
        obtain ⟨ty,_,eff⟩ := localTypes fn tl c rest stk code
        exact ⟨eff,ty,formation fn tl c rest stk code (out fn tl stk)⟩
    · intro fn tl c rest stk code
      have h := localTypes fn tl c rest stk code
      exact ⟨h.1,h.2.1⟩

theorem t1a_wt_nodischarge {p : Program} {imports f last} {entry : Nat}
    (launch : p[entry]? = some f) (run : MReach p imports (minitial f) last)
    (typed : NoDischarge p imports (minitial f)) (tcb : TrustedWT p imports (minitial f)) :
    StateOK last.core := (issued_without_discharge launch run typed tcb).2

theorem t5_wt_nodischarge {p : Program} {imports f last} {entry : Nat}
    (launch : p[entry]? = some f) (run : MReach p imports (minitial f) last)
    (typed : NoDischarge p imports (minitial f)) (tcb : TrustedWT p imports (minitial f)) :
    StateOK last.core := (issued_without_discharge launch run typed tcb).2

def Current (m : Nat) (s : Memory) : Prop :=
  ∃ f tail, s.core.stack = f::tail ∧ f.fn.owner = m

def ModuleWT (p : Program) (imports : Imports) (start : Memory) (m : Nat) : Prop :=
  ∀ s t, MReach p imports start s → Current m s → WellTyped s →
    estep p imports s = .running t → WellTyped t

theorem trustedWT_iff_modules (p : Program) (imports : Imports) (start : Memory) :
    TrustedWT p imports start ↔ ∀ m, trusted p m = true → ModuleWT p imports start m := by
  constructor
  · intro allWT m trust s t reach current wt ev
    obtain ⟨f,tail,stk,owner⟩ := current
    exact allWT s t reach ⟨f,tail,stk,owner ▸ trust⟩ wt ev
  · intro pieces s t reach isTrusted wt ev
    obtain ⟨f,tail,stk,trust⟩ := isTrusted
    exact pieces f.fn.owner trust s t reach ⟨f,tail,stk,rfl⟩ wt ev

/-- Partition raw cursors by the declaring module of their target type.
The word-pointer class (none) is a separate part of global coherence. -/
def targetOwner (q : Ptr) : Option Nat := q.target.map Prod.fst
def ViewRegs (owner : Option Nat) (heap : Heap) (r : Regs) : Prop :=
  ∀ q, r.pointer = some q → targetOwner q = owner → At heap q.addr q.target

def View (owner : Option Nat) (s : Memory) : Prop :=
  ViewRegs owner (shadow s).world.heap s.core.world.reg ∧
    ∀ f ∈ s.core.stack, ViewRegs owner (shadow s).world.heap f.arg

theorem wt_iff_all_views (s : Memory) : WellTyped s ↔ ∀ owner, View owner s := by
  constructor
  · intro good owner
    exact ⟨fun q hp _ => good.1 q hp,fun f mem q hp _ => good.2 f mem q hp⟩
  · intro pieces
    exact ⟨fun q hp => (pieces (targetOwner q)).1 q hp rfl,
      fun f mem q hp => (pieces (targetOwner q)).2 f mem q hp rfl⟩

/-- The required frame condition includes foreign cursor construction as
well as heap updates and suspended arguments. This is a decomposition, not
a derivation of that frame condition from taint. -/
theorem moduleWT_of_owner_and_frame {p imports start m}
    (own : ∀ s t, MReach p imports start s → Current m s → WellTyped s →
      estep p imports s = .running t → View (some m) t)
    (frame : ∀ s t, MReach p imports start s → Current m s → WellTyped s →
      estep p imports s = .running t → ∀ k, k ≠ some m → View k t) :
    ModuleWT p imports start m := by
  intro s t reach current wt ev
  apply (wt_iff_all_views t).2
  intro owner
  by_cases same : owner = some m
  · exact same ▸ own s t reach current wt ev
  · exact frame s t reach current wt ev owner same

#print axioms t1a_wt_nodischarge
#print axioms t5_wt_nodischarge
#print axioms trustedWT_iff_modules
#print axioms moduleWT_of_owner_and_frame

/-- Includes lifetime primitives imported as calls; these use the cursor
as operand. Other Raw casts/calls use the existing operand classifier. -/
def rawOperand (p : Program) (imports : Imports) (s : Memory) : Option (Nat × Marks) := do
  let f ← s.core.stack.head?
  let c ← f.rest.head?
  match dispatch p imports s.core with
  | some (prim,_) => if requiresRaw prim then
      some (f.fn.owner,(s.core.world.reg.pointer.map Ptr.marks).getD clean) else none
  | none => if needsRaw p c.op then some (f.fn.owner,operandMarks s.core.world.reg c.op) else none

def Clear (mode : Mode) (p : Program) (imports : Imports) (m : Nat) (s : Memory) : Prop :=
  ∀ marks, rawOperand p imports s = some (m,marks) → mark mode marks = false

def client : Fn := ⟨1,false,[⟨.allocate,false⟩,⟨.call 1,false⟩,
  ⟨.integer 1,false⟩,⟨.call 2,false⟩]⟩
def ownAllocation : Fn := ⟨0,false,[⟨.construct 0 8,false⟩,⟨.call 10,false⟩]⟩
def worker (callerInput : Bool) : Fn := ⟨0,false,[
  ⟨if callerInput then .argument else .integer 1,false⟩,⟨.construct 0 8,false⟩,
  ⟨.ptrField,false⟩,⟨.castR3 (some (3,9)),true⟩]⟩
def moduleProgram (callerInput : Bool) : Program := [client,ownAllocation,worker callerInput]
def observed (callerInput : Bool) (n : Nat) : Memory :=
  match mrun (moduleProgram callerInput) primitiveTable (minitial client) n with
  | .running s => s
  | _ => minitial client

theorem mrun_reaches {p imports s t} (n : Nat) (ev : mrun p imports s n = .running t) :
    MReach p imports s t := by
  induction n generalizing t with
  | zero => cases ev; exact .zero
  | succ n ih =>
    simp only [mrun] at ev
    cases r : mrun p imports s n <;> simp [r] at ev
    exact .snoc (ih r) ev

theorem before_cast_wt (fromCaller : Bool) : WellTyped (observed fromCaller 10) := by
  cases fromCaller <;> constructor
  all_goals first
    | (intro q eq; change some _ = some q at eq; cases Option.some.inj eq; exact Or.inr ⟨.word 0,rfl,rfl⟩)
    | (intro f mem; change f ∈ [_,_] at mem; rcases List.mem_cons.mp mem with eq|last
       · cases eq
         intro q hp
         change some _ = some q at hp
         cases Option.some.inj hp
         exact Or.inr ⟨.privateVal ⟨0,8,.issued,0,0⟩,rfl,rfl⟩
       · cases List.mem_singleton.mp last
         intro q hp
         cases hp)

set_option maxHeartbeats 2000000 in
theorem foreign_projection_witness (fromCaller : Bool) :
    let p := moduleProgram fromCaller
    let s := observed fromCaller 10
    let t := observed fromCaller 11
    MReach p primitiveTable (minitial client) s ∧ Current 0 s ∧ WellTyped s ∧
    estep p primitiveTable s = .running t ∧
    s.core.world.heap 2 = some (.privateVal ⟨0,8,.issued,0,0⟩) ∧
    t.core.world.heap = s.core.world.heap ∧ View (some 0) t ∧ ¬ WellTyped t := by
  cases fromCaller
  all_goals
    refine ⟨mrun_reaches 10 rfl,⟨_,_,rfl,rfl⟩,before_cast_wt _,rfl,rfl,rfl,?_,?_⟩
    · constructor
      · intro q hp target
        change some _ = some q at hp
        cases Option.some.inj hp
        cases target
      · intro f mem q hp _
        change f ∈ [_,_] at mem
        rcases List.mem_cons.mp mem with eq|last
        · cases eq
          change some _ = some q at hp
          cases Option.some.inj hp
          exact Or.inr ⟨.privateVal ⟨0,8,.issued,0,0⟩,rfl,rfl⟩
        · cases List.mem_singleton.mp last
          cases hp
    · intro bad
      have wrong := bad.1 _ rfl
      rcases wrong with zero|⟨d,found,tagged⟩
      · contradiction
      · change some (.word 0 : Data) = some d at found
        cases found; cases tagged

theorem only_raw_at_cast (input : Bool) (n : Nat) (hn : n ≤ 10) (notCast : n ≠ 10) :
    rawOperand (moduleProgram input) primitiveTable (observed input n) = none := by
  have casesN : n=0 ∨ n=1 ∨ n=2 ∨ n=3 ∨ n=4 ∨ n=5 ∨ n=6 ∨ n=7 ∨ n=8 ∨ n=9 := by omega
  rcases casesN with h|h|h|h|h|h|h|h|h|h <;> subst n <;> cases input <;> rfl

theorem constant_clear_both (mode : Mode) (n : Nat) (hn : n ≤ 10) :
    Clear mode (moduleProgram false) primitiveTable 0 (observed false n) := by
  intro marks eq
  by_cases last : n=10
  · subst n
    change some (0,clean) = some (0,marks) at eq
    cases Option.some.inj eq
    cases mode <;> rfl
  · rw [only_raw_at_cast false n hn last] at eq; cases eq

theorem caller_input_d1double_clear (n : Nat) (hn : n ≤ 10) :
    Clear .d1double (moduleProgram true) primitiveTable 0 (observed true n) := by
  intro marks eq
  by_cases last : n=10
  · subst n
    change some (0,⟨true,false⟩) = some (0,marks) at eq
    cases Option.some.inj eq
    rfl
  · rw [only_raw_at_cast true n hn last] at eq; cases eq

theorem caller_input_d1prime_rejects :
    ¬ Clear .d1prime (moduleProgram true) primitiveTable 0 (observed true 10) := by
  intro allClean
  have bad := allClean ⟨true,false⟩ rfl
  cases bad

theorem d1double_module_claim_fails :
    (∀ n ≤ 10, Clear .d1double (moduleProgram true) primitiveTable 0 (observed true n)) ∧
    ¬ ModuleWT (moduleProgram true) primitiveTable (minitial client) 0 := by
  refine ⟨caller_input_d1double_clear,?_⟩
  intro moduleSafe
  obtain ⟨reachable,owner,wt,ev,_,_,_,bad⟩ := foreign_projection_witness true
  exact bad (moduleSafe _ _ reachable owner wt ev)

theorem d1prime_module_claim_fails :
    (∀ n ≤ 10, Clear .d1prime (moduleProgram false) primitiveTable 0 (observed false n)) ∧
    ¬ ModuleWT (moduleProgram false) primitiveTable (minitial client) 0 := by
  refine ⟨constant_clear_both .d1prime,?_⟩
  intro moduleSafe
  obtain ⟨reachable,owner,wt,ev,_,_,_,bad⟩ := foreign_projection_witness false
  exact bad (moduleSafe _ _ reachable owner wt ev)

/-- Word-store projection of the caller-integer variation of P12. Its raw
integer operand crosses a function boundary. The historical fresh-allocation
probe has a distinct taint verdict. The model does not assign a byte layout. -/
def incomingWord (n : Int) : Regs := paramRegs {emptyRegs with data := .word n}
def callerStoreReg (n : Int) : Regs := ptrAt (incomingWord n) n .castR1 dirty none

theorem caller_word_store_rejected (mode : Mode) (n : Int) :
    mark mode (operandMarks (incomingWord n) (.castR1 none)) = true ∧
    mark mode (operandMarks (callerStoreReg n) .write) = true ∧
    ¬ Discharge mode (callerStoreReg n) ⟨.write,true⟩ := by
  cases mode <;> simp [operandMarks,incomingWord,callerStoreReg,paramRegs,emptyRegs,ptrAt,mark,dirty,Discharge]

#print axioms foreign_projection_witness
#print axioms d1prime_module_claim_fails
#print axioms d1double_module_claim_fails
#print axioms caller_word_store_rejected
structure Region where
  base : Int
  extent : Nat
  target : Ty

def Layout (r : Region) (heap : Heap) : Prop :=
  ∀ i : Nat, i < r.extent → ∃ d, heap (r.base + i) = some d ∧ tag d = r.target

def Position (r : Region) (pos : Nat) (regs : Regs) : Prop :=
  ∀ q, regs.pointer = some q → q.addr = r.base + pos ∧ q.target = r.target

def CheckedBound (r : Region) (pos bound : Nat) : Prop := pos + bound ≤ r.extent

theorem formation_of_extent {r pos bound i w} (layout : Layout r w.heap)
    (cursor : Position r pos w.reg) (limit : CheckedBound r pos bound) :
    Formation w (.index bound i) := by
  intro inside q hp
  obtain ⟨addr,ty⟩ := cursor q hp
  rw [addr,ty,Int.add_assoc]
  unfold CheckedBound at limit
  simpa [At] using Or.inr (layout (pos+i) (by omega)) 

theorem formation_public_of_extent {r pos i w} (layout : Layout r w.heap)
    (cursor : Position r pos w.reg)
    (limit : ∀ h, w.reg.data = .privateVal h → CheckedBound r pos h.length) :
    Formation w (.indexPublic i) := by
  intro h found inside q hp
  exact formation_of_extent layout cursor (limit h found) inside q hp

theorem extent_is_ghost :
    let heap : Heap := fun _ => some (.word 0)
    let a : Region := ⟨1,1,none⟩
    let b : Region := ⟨1,2,none⟩
    let regs := ptrAt emptyRegs 1 .castR1 clean none
    Layout a heap ∧ Layout b heap ∧ Position a 0 regs ∧ Position b 0 regs ∧
      ¬ CheckedBound a 0 2 ∧ CheckedBound b 0 2 := by
  refine ⟨fun _ _ => ⟨_,rfl,rfl⟩,fun _ _ => ⟨_,rfl,rfl⟩,?_,?_,by unfold CheckedBound; decide,by unfold CheckedBound; decide⟩ <;>
    intro q hp <;> cases Option.some.inj hp <;> exact ⟨rfl,rfl⟩

def indexClient : Fn := ⟨1,false,[⟨.allocate,false⟩,⟨.index 2 1,false⟩]⟩

def beforeIndex : Memory :=
  match mrun [indexClient] primitiveTable (minitial indexClient) 1 with
  | .running s => s
  | _ => minitial indexClient

theorem reachable_bound_without_extent :
    MReach [indexClient] primitiveTable (minitial indexClient) beforeIndex ∧
    1 < (2 : Nat) ∧ ¬ Formation beforeIndex.core.world (.index 2 1) := by
  refine ⟨mrun_reaches 1 rfl,by decide,?_⟩
  intro formed
  obtain zero|⟨d,found,_⟩ := formed (by decide) _ rfl
  · contradiction
  · cases found

end Sounio.ModulePrivacy.Calls.WT.Review2
