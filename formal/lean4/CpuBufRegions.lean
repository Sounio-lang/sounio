import FirstClassRegions

namespace Sounio.ModulePrivacy.Regions

theorem local_deterministic {h m op xs ys zs} (a : Local h m op xs ys) (b : Local h m op xs zs) :
    ys = zs := by cases a <;> cases b <;> grind

theorem step_deterministic {s op t u} (a : Step s op t) (b : Step s op u) : t = u := by
  cases a <;> cases b <;>
    first | congr 1; exact local_deterministic (by assumption) (by assumption)
          | grind [cases Local]

theorem checked_prefix {pol s ops u pre suf mid}
    (full : Checked pol s ops u) (split : ops = pre ++ suf) (part : Run s pre mid) :
    Checked pol s pre mid ∧ Checked pol mid suf u := by
  induction part generalizing ops with
  | nil => exact ⟨.nil, by simpa [split] using full⟩
  | cons step rest ih =>
    subst ops
    cases full with
    | cons ty gate next more =>
      cases step_deterministic step next
      obtain ⟨before,afterwards⟩ := ih more rfl
      exact ⟨.cons ty gate step before,afterwards⟩

/- A trace of an entered basic block, with explicit call and return actions.
The caller's locals are suspended; only the argument crosses the call. -/
namespace CpuBuf

def policy : Policy := ⟨(· = 0),(· = 0), fun _ _ => False⟩
def dataShape (n : Nat) : Shape := ⟨8,n,.word⟩
def slotShape (n : Nat) : Shape := ⟨8+8*n,1,.pointer⟩
def dataPtr (n : Nat) : Cert := ⟨0,dataShape n,0,false⟩
def slotPtr (n : Nat) : Cert := ⟨1,slotShape n,0,false⟩
def dataBlock (n : Nat) : Block := ⟨dataShape n,fun _ => .word 37⟩
def lastPtr (n : Nat) := (dataPtr n).advance (n-1)
def slotBlock (n : Nat) : Block := ⟨slotShape n,fun _ => .ptr (lastPtr n)⟩
def dataHeap (n : Nat) := put (initial 0).heap 0 (.live (dataBlock n))
def beforeStore (n : Nat) := put (dataHeap n) 1 (.live (slotBlock n))
def heap (n : Nat) := put (beforeStore n) 1 (.live {slotBlock n with
  cell := fun j => if j = 0 then .ptr (dataPtr n) else .ptr (lastPtr n)})

def allocations (n : Nat) : List Op :=
  [.literal 37,.alloc 0 (dataShape n),.dup,.offset ((n-1)*8),.alloc 1 (slotShape n),.store]

/-- Module 0 constructs the handle; client 1 obtains the private data field
by calling module 0. The caller keeps the length across that accessor call. -/
def setup (n : Nat) : List Op :=
  allocations n ++ [.wrap 0 n,
   .call 1, .length, .call 0, .field, .load, .ret]

def ready (n : Nat) : State := ⟨heap n,1,[.ptr (dataPtr n),.word n],[⟨0,[]⟩]⟩
def program (n i : Nat) := setup n ++ [.index i,.load,.ret]
def result (n : Nat) : State := ⟨heap n,0,[.word 37],[]⟩

theorem room_for_slot (n : Nat) : VacantRange (dataHeap n) (slotShape n) := by
  intro r b hit
  by_cases eq : r = 0
  · simp [dataHeap,put,eq] at hit
    subst b
    exact Or.inr (Nat.le_refl _)
  · simp [dataHeap,put,initial,eq] at hit

theorem checked_append {pol a b c xs ys} (first : Checked pol a xs b) (rest : Checked pol b ys c) :
    Checked pol a (xs++ys) c := by
  induction first with
  | nil => exact rest
  | cons ty gate ev _ ih => exact .cons ty gate ev (ih rest)

theorem alloc_exec (m : Nat) {n : Nat} (size : 0 < n) : Checked policy (initial m) (allocations n)
    ⟨heap n,m,[.ptr (slotPtr n)],[]⟩ := by
  have div : (n-1)*8/8 = n-1 := by omega
  apply Checked.cons (by trivial) (by simp [Gate,rawOp]) (.localOp .literal)
  apply Checked.cons (by rfl) (by simp [Gate,rawOp]) (.alloc rfl rfl (by simp [VacantRange,initial]) size)
  apply Checked.cons (by trivial) (by simp [Gate,rawOp]) (.localOp .dup)
  apply Checked.cons (by simp [Operands,OperandRule,dataShape]; omega) (by simp [Gate,rawOp]) (.localOp .offset)
  simp only [div]
  apply Checked.cons (by rfl) (by simp [Gate,rawOp]) (.alloc rfl rfl (room_for_slot n) Nat.zero_lt_one)
  apply Checked.cons (by exact ⟨rfl,rfl⟩) (by simp [Gate,rawOp]) (.store rfl (by rfl) Nat.zero_lt_one)
  exact .nil

theorem private_slot_round_trip (n : Nat) :
    lookup (beforeStore n) (slotPtr n) = some (.ptr (lastPtr n)) ∧
    lookup (heap n) (slotPtr n) = some (.ptr (dataPtr n)) := ⟨rfl,rfl⟩

theorem setup_exec {n : Nat} (size : 0 < n) : Checked policy (initial 0) (setup n) (ready n) := by
  apply checked_append (alloc_exec 0 size)
  apply Checked.cons (by exact ⟨rfl,rfl⟩) (by simp [Gate,rawOp]) (.localOp .wrap)
  apply Checked.cons (by trivial) (by simp [Gate,rawOp]) (.call rfl)
  apply Checked.cons (by trivial) (by simp [Gate,rawOp]) (.localOp .length)
  apply Checked.cons (by trivial) (by simp [Gate,rawOp]) (.call rfl)
  apply Checked.cons (by rfl) (by simp [Gate,rawOp]) (.localOp .field)
  apply Checked.cons (by trivial) (by simp [Gate,rawOp]) (.localOp (.load rfl))
  apply Checked.cons (by trivial) (by simp [Gate,rawOp]) (.ret rfl rfl)
  exact .nil

theorem get_exec {n i : Nat} (bound : i < n) :
    Checked policy (initial 0) (program n i) (result n) := by
  apply checked_append (setup_exec (by omega))
  apply Checked.cons (by simp [Operands, OperandRule,ready,dataPtr,dataShape]) (by simp [Gate,rawOp]) (.localOp (.index bound))
  apply Checked.cons (by trivial) (by simp [Gate,rawOp]) (.localOp (.load (v := .word 37) (by
    simp [lookup,ready,heap,beforeStore,dataHeap,dataPtr,dataBlock,put,Cert.advance,dataShape,bound])))
  apply Checked.cons (by trivial) (by simp [Gate,rawOp]) (.ret rfl rfl)
  exact .nil

theorem reachable_reads {n i : Nat} (bound : i < n) {pre post s}
    (atRead : program n i = pre ++ .load::post) (reaches : Run (initial 0) pre s)
    : ∃ p xs v, s.regs = .ptr p::xs ∧ Formation s.heap p ∧
        (∃ allocation ∈ pre, Creates p.region allocation) ∧ lookup s.heap p = some v ∧ Issued v := by
  obtain ⟨checked,remaining⟩ := checked_prefix (get_exec bound) atRead reaches
  have inv := t1a (fragment_trustedWT _) checked
  cases remaining with
  | cons _ _ step _ =>
    cases step with
    | localOp ev =>
      generalize hs : s.regs = xs at ev
      cases ev with
      | load read =>
        have cert := valid_ptr.mp (all_cons.mp (hs ▸ inv.1.roots.1)).1
        exact ⟨_,_,_,rfl,formation inv.1 cert,issued_region reaches cert,read,load_property inv.2.2 read⟩

theorem byte_index (n i : Nat) : ((dataPtr n).advance i).addr = (dataPtr n).addr + i*8 := by
  simp [Cert.addr,Cert.advance,dataPtr]

def pastEnd (n : Nat) : State := {ready n with regs := [.ptr ((dataPtr n).advance n)]}

theorem unchecked_stuck {n : Nat} (size : 0 < n) :
    Checked policy (initial 0) (setup n) (ready n) ∧
    Step (ready n) (.unchecked n) (pastEnd n) ∧
    ¬ ∃ t, Step (pastEnd n) .load t := by
  refine ⟨setup_exec size,.localOp .unchecked,?_⟩
  rintro ⟨t,ev⟩
  cases ev with
  | localOp ev =>
    generalize hs : (pastEnd n).regs = xs at ev
    cases ev with
    | load read =>
      simp [pastEnd] at hs
      obtain ⟨rfl,rfl⟩ := hs
      simp [pastEnd,ready,lookup,heap,beforeStore,dataHeap,put,Cert.advance,dataPtr,dataBlock,dataShape] at read

/-- A distinct handle layout exposes its logical bound to the client. The
field-slot capability still belongs to its declaring module (model owner 2). -/
def frameClient (n : Nat) : State :=
  ⟨heap n,1,[.handle 2 .issued (slotPtr n) n],[⟨2,[]⟩]⟩

theorem frame_exec {n : Nat} (size : 0 < n) : Checked policy (initial 2)
    (allocations n ++ [.wrap 2 n,.call 1]) (frameClient n) := by
  apply checked_append (alloc_exec 2 size)
  apply Checked.cons (by exact ⟨rfl,rfl⟩) (by simp [Gate,rawOp]) (.localOp .wrap)
  apply Checked.cons (by trivial) (by simp [Gate,rawOp]) (.call rfl)
  exact .nil

def publicReady (n limit : Nat) : State :=
  ⟨heap n,1,[.ptr (dataPtr n),.word limit],[⟨2,[]⟩]⟩

theorem public_accessor (n limit : Nat) : Checked policy (frameClient n)
    [.publicBound limit,.length,.call 2,.field,.load,.ret] (publicReady n limit) := by
  apply Checked.cons (by rfl) (by simp [Gate,rawOp]) (.localOp .publicBound)
  apply Checked.cons (by trivial) (by simp [Gate,rawOp]) (.localOp .length)
  apply Checked.cons (by trivial) (by simp [Gate,rawOp]) (.call rfl)
  apply Checked.cons (by rfl) (by simp [Gate,rawOp]) (.localOp .field)
  apply Checked.cons (by trivial) (by simp [Gate,rawOp]) (.localOp (.load rfl))
  apply Checked.cons (by trivial) (by simp [Gate,rawOp]) (.ret rfl rfl)
  exact .nil

theorem public_rule (n limit i : Nat) :
    Operands (publicReady n limit) (.index i) ↔ limit ≤ n := by
  simp [Operands,OperandRule,publicReady,dataPtr,dataShape]

theorem public_only_refused (n : Nat) :
    (∃ t, Step (publicReady n (n+1)) (.index n) t) ∧
    ¬Operands (publicReady n (n+1)) (.index n) := by
  exact ⟨⟨_,.localOp (.index (Nat.lt_succ_self n))⟩, by rw [public_rule]; omega⟩

theorem public_bad_closed {n : Nat} (size : 0 < n) :
    (∃ ops, Checked policy (initial 2) ops (publicReady n (n+1))) ∧
    (∃ t, Step (publicReady n (n+1)) (.index n) t) ∧
    ¬Operands (publicReady n (n+1)) (.index n) :=
  ⟨⟨_,checked_append (frame_exec size) (public_accessor n (n+1))⟩,public_only_refused n⟩

theorem public_certified {i limit n : Nat} (numeric : i < limit) (authority : limit ≤ n) :
    ∃ t, Checked policy (publicReady n limit) [.index i,.load] t := by
  refine ⟨_,.cons ((public_rule ..).2 authority) (by simp [Gate,rawOp]) (.localOp (.index numeric))
    (.cons (by trivial) (by simp [Gate,rawOp]) (.localOp (.load (v := .word 37) ?_)) .nil)⟩
  have hi : i < n := Nat.lt_of_lt_of_le numeric authority
  simp [lookup,publicReady,heap,beforeStore,dataHeap,dataPtr,dataBlock,put,Cert.advance,dataShape,hi]

/-- Separate lifecycle trace: the word 19 fills newly grown cells. -/
def owned (n : Nat) : State := ⟨dataHeap n,0,[.ptr (dataPtr n),.word 19],[]⟩

theorem owned_exec {n : Nat} (size : 0 < n) : Checked policy (initial 0)
    [.literal 19,.literal 37,.alloc 0 (dataShape n)] (owned n) := by
  apply Checked.cons (by trivial) (by simp [Gate,rawOp]) (.localOp .literal)
  apply Checked.cons (by trivial) (by simp [Gate,rawOp]) (.localOp .literal)
  exact .cons rfl (by simp [Gate,rawOp]) (.alloc rfl rfl (by simp [VacantRange,initial]) size) .nil

theorem owned_no_alias (n : Nat) : NoLiveAlias (owned n) 0 [.word 19] := by
  refine ⟨by simp [All,Avoid,Val.certs],by simp [owned],?_⟩
  intro j b ne hit
  simp [owned,dataHeap,put,initial,ne] at hit

theorem free_exec (n : Nat) : Checked policy (owned n) [.free] (released (owned n) 0 [.word 19]) :=
  .cons trivial (fun _ => ⟨rfl,Or.inl rfl⟩) (.free rfl rfl (by rfl) (owned_no_alias n)) .nil

def resized (n k : Nat) : State :=
  ⟨put (put (dataHeap n) 0 .dead) 1 (.live (resize (dataBlock n) (dataShape k) (.word 19))),
   0,[.ptr ⟨1,dataShape k,0,false⟩],[]⟩

theorem realloc_exec {n k : Nat} (size : 0 < k) : Checked policy (owned n)
    [.realloc 1 (dataShape k)] (resized n k) := by
  refine .cons ⟨rfl,rfl⟩ (fun _ => ⟨rfl,Or.inl rfl⟩)
    (.realloc rfl rfl (by rfl) (owned_no_alias n) rfl ?_ size ?_) .nil
  · intro j b hit
    by_cases eq : j = 0 <;> simp [owned,dataPtr,put,dataHeap,initial,eq] at hit
  · intro i hi
    simp [Avoid,dataBlock,Val.certs]

theorem resized_reads {n k i : Nat} (inside : i < k) :
    lookup (resized n k).heap ⟨1,dataShape k,i,false⟩ =
      some (if i < n then .word 37 else .word 19) := by
  by_cases old : i < n <;> simp [lookup,resized,put,resize,dataBlock,dataShape,inside,old]

theorem region_lifetime_examples :
    (∃ ops, Checked policy (initial 0) ops (released (owned 3) 0 [.word 19])) ∧
    (∃ ops, Checked policy (initial 0) ops (resized 3 5)) ∧
    (∃ ops, Checked policy (initial 0) ops (resized 3 2)) :=
  ⟨⟨_,checked_append (owned_exec (by decide)) (free_exec 3)⟩,
   ⟨_,checked_append (owned_exec (by decide)) (realloc_exec (by decide))⟩,
   ⟨_,checked_append (owned_exec (by decide)) (realloc_exec (by decide))⟩⟩

/-- Carry a real interior pointer below the release operands. The R1 base
cast uses the live allocation signature and the authorized Raw row. -/
def aliased (n k : Nat) : State :=
  ⟨dataHeap n,0,[.ptr (dataPtr n),.word 19,.ptr ((dataPtr n).advance k),.word 19],[]⟩

theorem alias_exec {n k : Nat} (inside : k < n) : Checked policy (owned n)
    [.offset (k*8),.literal 19,.literal 8,.r1 (dataPtr n)] (aliased n k) := by
  have div : k*8/8 = k := by omega
  apply Checked.cons (by simp [Operands,OperandRule,owned,dataPtr,dataShape,inside])
    (by simp [Gate,rawOp]) (.localOp .offset)
  apply Checked.cons (by trivial) (by simp [Gate,rawOp]) (.localOp .literal)
  apply Checked.cons (by trivial) (by simp [Gate,rawOp]) (.localOp .literal)
  apply Checked.cons (by simp [Operands,OperandRule,Certifies,signature,owned,dataPtr,dataShape,
    dataHeap,dataBlock,put]; omega) (fun _ => ⟨rfl,Or.inl rfl⟩) (.localOp (.r1 rfl))
  simp only [div]
  exact .nil

theorem alias_blocks_both {n k : Nat} (_interior : 0 < k) (inside : k < n) :
    (∃ ops, Checked policy (initial 0) ops (aliased n k)) ∧
    (∀ t, ¬Step (aliased n k) .free t) ∧
    ∀ t, ¬Step (aliased n k) (.realloc 1 (dataShape (n+1))) t := by
  refine ⟨⟨_,checked_append (owned_exec (by omega)) (alias_exec inside)⟩,?_,?_⟩
  · intro t ev
    cases ev with
    | localOp ev => cases ev
    | free args _ _ safe =>
      cases args
      have away := safe.1 (.ptr ((dataPtr n).advance k)) (by simp)
      simp [Avoid,Val.certs,Cert.advance] at away
  · intro t ev
    cases ev with
    | localOp ev => cases ev
    | realloc args _ _ safe _ _ _ _ =>
      cases args
      have away := safe.1 (.ptr ((dataPtr n).advance k)) (by simp)
      simp [Avoid,Val.certs,Cert.advance] at away

end CpuBuf
end Sounio.ModulePrivacy.Regions

namespace Sounio.ModulePrivacy.Regions

/-- Transitive heap reachability from live registers and suspended callers;
this also traverses a handle's private pointer slot. There is no acyclicity
assumption: every finite path through a cyclic heap is covered. -/
inductive Accessible (s : State) : Val → Prop where
  | reg : v ∈ s.regs → Accessible s v
  | saved : f ∈ s.stack → v ∈ f.saved → Accessible s v
  | cell : Accessible s v → p ∈ v.certs → lookup s.heap p = some x → Accessible s x

theorem accessible_issued {pol m ops s v} (tcb : TrustedWT pol)
    (trace : Checked pol (initial m) ops s) (path : Accessible s v) :
    Issued v ∧ ∀ p ∈ v.certs, Formation s.heap p ∧ ∃ op ∈ ops, Creates p.region op := by
  obtain ⟨wt,origins⟩ := t1a tcb trace
  have both : Issued v ∧ VWT s.heap v := by
    cases path with
    | reg mem => exact ⟨origins.1.1 _ mem,wt.roots.1 _ mem⟩
    | saved mf mv => exact ⟨origins.1.2 _ mf _ mv,wt.roots.2 _ mf _ mv⟩
    | cell _ _ read => exact ⟨load_property origins.2 read,load_property wt.cells read⟩
  exact ⟨both.1,fun p mem => ⟨formation wt (both.2 p mem),
    issued_region (checked_run trace) (both.2 p mem)⟩⟩

/-- A fixed procedure image supplies callee ownership and code. The source
call operand is a procedure number; the issued machine action carries its
declaring module. Return resumes the saved instruction stream. -/
structure Proc where
  owner : Nat
  code : List Op
abbrev Image := Nat → Option Proc
structure Control where
  code : List Op
  returns : List (List Op)

def fetch (image : Image) (c : Control) : Option (Op × Control) := do
  let op::rest := c.code | none
  match op with
  | .call fid =>
    let callee ← image fid
    return (.call callee.owner, ⟨callee.code,rest::c.returns⟩)
  | .ret =>
    let cont::stack := c.returns | none
    return (.ret, ⟨cont,stack⟩)
  | _ => return (op,⟨rest,c.returns⟩)

/-- A bounded decoder validates a complete straight-line call trace; running
out of fuel or falling off a non-entry procedure produces no trace. -/
def decode (image : Image) (c : Control) : Nat → Option (List Op)
  | 0 => if c.code.isEmpty && c.returns.isEmpty then some [] else none
  | fuel+1 =>
    if c.code.isEmpty && c.returns.isEmpty then some []
    else do
      let (op,next) ← fetch image c
      return op :: (← decode image next fuel)

def CertProgram (pol : Policy) (start : State) (code : List Op) :=
  ∀ pre op rest s, code = pre ++ op::rest → Run start pre s → Operands s op ∧ Gate pol s op

theorem program_checked {pol start code last} (typed : CertProgram pol start code)
    (run : Run start code last) : Checked pol start code last := by
  induction run with
  | nil => exact .nil
  | @cons a op b rest t step _ ih =>
    obtain ⟨types,gate⟩ := typed [] op rest a rfl .nil
    refine .cons types gate step (ih ?_)
    intro pre next tail s split prefixRun
    exact typed (op::pre) next tail s (congrArg (op::·) split) (.cons step prefixRun)

theorem checked_program {pol start code last} (run : Checked pol start code last) :
    CertProgram pol start code := by
  intro pre op rest s split reaches
  obtain ⟨_,remaining⟩ := checked_prefix run split reaches
  cases remaining with
  | cons types gate _ _ => exact ⟨types,gate⟩

theorem unchecked_run_preserves {pol m ops t} (tcb : TrustedWT pol)
    (typed : CertProgram pol (initial m) ops) (run : Run (initial m) ops t) :
    WT t ∧ Origins t := t1a tcb (program_checked typed run)

namespace CpuBuf
def imageWith (n : Nat) (indexOp : Op) : Image
  | 0 => some ⟨0,allocations n ++ [.wrap 0 n,.call 1]⟩
  | 1 => some ⟨1,[.length,.call 2,indexOp,.load,.ret]⟩
  | 2 => some ⟨0,[.field,.load,.ret]⟩
  | _ => none

def image (n i : Nat) := imageWith n (.index i)

theorem closed_program {i n : Nat} (bound : i < n) :
    ∃ main, image n i 0 = some main ∧
      decode (image n i) ⟨main.code,[]⟩ 20 = some (program n i) ∧
      CertProgram policy (initial main.owner) (program n i) ∧
      Run (initial main.owner) (program n i) (result n) := by
  exact ⟨_,rfl,rfl,checked_program (get_exec bound),checked_run (get_exec bound)⟩

theorem closed_unchecked {n : Nat} (size : 0 < n) :
    ∃ main, imageWith n (.unchecked n) 0 = some main ∧
      decode (imageWith n (.unchecked n)) ⟨main.code,[]⟩ 20 =
        some (setup n ++ [.unchecked n,.load,.ret]) ∧
      Run (initial main.owner) (setup n) (ready n) ∧
      Step (ready n) (.unchecked n) (pastEnd n) ∧
      ¬ ∃ t, Step (pastEnd n) .load t := by
  obtain ⟨setupRun,offsetStep,stuck⟩ := unchecked_stuck size
  exact ⟨_,rfl,rfl,checked_run setupRun,offsetStep,stuck⟩

end CpuBuf
end Sounio.ModulePrivacy.Regions
