import SounioModulePrivacy

/-! Founder decision 10. A small-step region machine. A live block has one
cell type, a byte base and eight-byte slots. Its cell function is observable
only inside the allocated extent. Dead allocation identities are tombstones. -/
namespace Sounio.ModulePrivacy.Regions

inductive Ty where
  | word | pointer | handle (owner : Nat)
  deriving DecidableEq

structure Shape where
  base : Nat
  extent : Nat
  layout : Ty
  deriving DecidableEq

structure Cert where
  region : Nat
  shape : Shape
  pos : Nat
  /-- R3 may narrow a live view to read-only. Ordinary stores need writable access. -/
  readOnly : Bool := false
  deriving DecidableEq

def Cert.addr (p : Cert) := p.shape.base + p.pos * 8
def Cert.advance (p : Cert) (i : Nat) := {p with pos := p.pos + i}

inductive Val where
  | word (bits : Nat)
  | ptr (p : Cert)
  | handle (owner : Nat) (origin : Origin) (fieldSlot : Cert) (len : Nat)
  deriving DecidableEq

def Val.tag : Val → Ty
  | .word _ => .word
  | .ptr _ => .pointer
  | .handle m .. => .handle m

def Val.certs : Val → List Cert
  | .word _ => []
  | .ptr p | .handle _ _ p _ => [p]

def Issued : Val → Prop
  | .handle _ o .. => o = .issued
  | _ => True

structure Block where
  shape : Shape
  cell : Nat → Val

inductive Entry where
  | unused | dead | live (b : Block)
abbrev Heap := Nat → Entry

def put (h : Heap) (r : Nat) (e : Entry) : Heap := fun j => if j = r then e else h j

def Valid (h : Heap) (p : Cert) : Prop :=
  ∃ b, h p.region = .live b ∧ b.shape = p.shape ∧ p.pos < p.shape.extent

/-- Static allocation context. Erasing the payloads of a heap gives its model. -/
abbrev Signature := Nat → Option Shape

def signature (h : Heap) : Signature := fun r =>
  match h r with
  | .live b => some b.shape
  | _ => none

def Certifies (env : Signature) (p : Cert) :=
  env p.region = some p.shape ∧ p.pos < p.shape.extent

theorem certifies_iff {h p} : Certifies (signature h) p ↔ Valid h p := by
  unfold Certifies signature Valid
  cases e : h p.region <;> simp

def VWT (h : Heap) (v : Val) := ∀ p ∈ v.certs, Valid h p

def All {α : Type} (P : α → Prop) (xs : List α) := ∀ x ∈ xs, P x

def Cells (h : Heap) (P : Val → Prop) :=
  ∀ r b, h r = .live b → ∀ i, i < b.shape.extent → P (b.cell i)

structure Frame where
  owner : Nat
  saved : List Val

structure State where
  heap : Heap
  owner : Nat
  regs : List Val
  stack : List Frame

def Roots (s : State) (P : Val → Prop) :=
  All P s.regs ∧ ∀ f ∈ s.stack, All P f.saved

structure WT (s : State) : Prop where
  roots : Roots s (VWT s.heap)
  cells : Cells s.heap (VWT s.heap)
  tags : ∀ r b, s.heap r = .live b → ∀ i, i < b.shape.extent → (b.cell i).tag = b.shape.layout

def Origins (s : State) := Roots s Issued ∧ Cells s.heap Issued

def initial (m : Nat) : State := ⟨fun _ => .unused, m, [], []⟩

def lookup (h : Heap) (p : Cert) : Option Val :=
  match h p.region with
  | .live b => if p.pos < b.shape.extent then some (b.cell p.pos) else none
  | _ => none

/-- Formation concerns the actual memory read, including its cell type. -/
def Formation (h : Heap) (p : Cert) :=
  ∃ v, lookup h p = some v ∧ v.tag = p.shape.layout

theorem valid_ptr {h p} : VWT h (.ptr p) ↔ Valid h p := by simp [VWT, Val.certs]
theorem valid_slot {h m o p n} : VWT h (.handle m o p n) ↔ Valid h p := by
  simp [VWT, Val.certs]
theorem word_wt (h : Heap) (n : Nat) : VWT h (.word n) := by simp [VWT, Val.certs]
theorem formation {s p} (wt : WT s) (hp : Valid s.heap p) : Formation s.heap p := by
  obtain ⟨b, atB, shape, inside⟩ := hp
  rw [← shape] at inside
  exact ⟨_, by simp [lookup, atB, inside], (wt.tags _ _ atB _ inside).trans (congrArg Shape.layout shape)⟩

theorem load_property {h p v P} (cells : Cells h P) (read : lookup h p = some v) : P v := by
  unfold lookup at read
  split at read <;> simp_all
  obtain ⟨hi, rfl⟩ := read
  exact cells _ _ (by assumption) _ hi

theorem advance_valid {h p i} (hp : Valid h p) (bound : p.pos + i < p.shape.extent) :
    Valid h (p.advance i) := by
  obtain ⟨b, e, eq, _⟩ := hp
  exact ⟨b, e, eq, bound⟩

inductive Op where
  | literal (n : Nat) | dup | wrap (owner len : Nat) | field | length
  | publicBound (n : Nat) | index (i : Nat) | unchecked (i : Nat) | offset (bytes : Nat)
  | r1 (witness : Cert) | r3 (target : Shape) (readOnly : Bool) | load
  | alloc (region : Nat) (shape : Shape) | store | free
  | realloc (region : Nat) (shape : Shape)
  | call (callee : Nat) | ret
  deriving DecidableEq

/-- Operational rules, independent of the operand judgement. A read beyond
the physical extent has no successor. Unchecked arithmetic can produce it. -/
inductive Local (h : Heap) (actor : Nat) : Op → List Val → List Val → Prop where
  | literal : Local h actor (.literal n) xs (.word n :: xs)
  | dup : Local h actor .dup (v::xs) (v::v::xs)
  | wrap : Local h actor (.wrap m n) (.ptr p::xs)
      (.handle m (if actor = m then .issued else .forged) p n::xs)
  | field : Local h actor .field (.handle m o p n::xs) (.ptr p::xs)
  | length : Local h actor .length (.handle m o p n::xs) (.handle m o p n::.word n::xs)
  | publicBound : Local h actor (.publicBound k) (.handle m o p n::xs) (.handle m o p k::xs)
  | index (guard : i < n) : Local h actor (.index i) (.ptr p::.word n::xs) (.ptr (p.advance i)::xs)
  | unchecked : Local h actor (.unchecked i) (.ptr p::.word n::xs) (.ptr (p.advance i)::xs)
  | offset : Local h actor (.offset bytes) (.ptr p::xs) (.ptr (p.advance (bytes/8))::xs)
  | r1 (address : bits = p.addr) : Local h actor (.r1 p) (.word bits::xs) (.ptr p::xs)
  | r3 : Local h actor (.r3 sh ro) (.ptr p::xs) (.ptr {p with shape := sh, readOnly := ro}::xs)
  | load (read : lookup h p = some v) : Local h actor .load (.ptr p::xs) (v::xs)

/-- Instantiated static operand rules. The allocation context contains shape
facts only. Natural-number premises may be discharged symbolically under a
branch refinement (the CpuBuf proof uses variables n and i). -/
def OperandRule (env : Signature) (actor : Nat) (op : Op) (args : List Val) : Prop :=
  match op, args with
  | .wrap m _, .ptr p::_ => actor = m ∧ p.shape.layout = .pointer
  | .field, .handle m .. :: _ => actor = m
  | .index _, .ptr p::.word n::_ => p.pos + n ≤ p.shape.extent
  | .unchecked _, _ => False
  | .offset k, .ptr p::_ => k % 8 = 0 ∧ p.pos + k/8 < p.shape.extent
  | .r1 p, .word _::_ => Certifies env p
  | .r3 sh ro, .ptr p::_ => Certifies env {p with shape := sh, readOnly := ro} ∧
      sh.base = p.shape.base ∧ (p.readOnly = true → ro = true)
  | .alloc _ sh, v::_ => v.tag = sh.layout
  | .store, .ptr p::v::_ => v.tag = p.shape.layout ∧ p.readOnly = false
  | .realloc _ sh, .ptr p::v::_ => sh.layout = p.shape.layout ∧ v.tag = sh.layout
  | .literal _, _ | .dup, _::_ | .call _, _::_ | .ret, _::_ => True
  | .publicBound _, .handle m .. :: _ => m = 2 -- BigFrame model owner
  | .free, .ptr _::_ | .load, .ptr _::_ | .length, .handle .. :: _ => True
  | _, _ => False

abbrev Operands (s : State) (op : Op) := OperandRule (signature s.heap) s.owner op s.regs

def rawOp : Op → Bool
  | .r1 _ | .r3 .. | .free | .realloc .. => true
  | _ => false

structure Policy where
  trusted : Nat → Prop
  declaresRaw : Nat → Prop
  handler : Nat → Op → Prop

def Gate (pol : Policy) (s : State) (op : Op) :=
  rawOp op = true → pol.trusted s.owner ∧ (pol.declaresRaw s.owner ∨ pol.handler s.owner op)

def DisjointRange (s t : Shape) :=
  s.base + 8*s.extent ≤ t.base ∨ t.base + 8*t.extent ≤ s.base

def VacantRange (h : Heap) (sh : Shape) :=
  ∀ r b, h r = .live b → DisjointRange sh b.shape

def Avoid (r : Nat) (v : Val) := ∀ p ∈ v.certs, p.region ≠ r

/-- The root used to release storage is consumed. Include all remaining
registers, suspended callers and private fields of heap-resident handles. -/
def NoLiveAlias (s : State) (r : Nat) (rest : List Val) :=
  All (Avoid r) rest ∧ (∀ f ∈ s.stack, All (Avoid r) f.saved) ∧
  ∀ j b, j ≠ r → s.heap j = .live b → ∀ i, i < b.shape.extent → Avoid r (b.cell i)

def resize (old : Block) (sh : Shape) (fill : Val) : Block :=
  ⟨sh, fun i => if i < old.shape.extent then old.cell i else fill⟩

inductive Step : State → Op → State → Prop where
  | localOp (ev : Local s.heap s.owner op s.regs ys) : Step s op {s with regs := ys}
  | alloc (args : s.regs = v::xs) (fresh : s.heap r = .unused) (room : VacantRange s.heap sh)
      (size : 0 < sh.extent) :
      Step s (.alloc r sh) {s with heap := put s.heap r (.live ⟨sh,fun _ => v⟩),
                                    regs := .ptr ⟨r,sh,0,false⟩ :: xs}
  | store (args : s.regs = .ptr p::v::xs) (atB : s.heap p.region = .live b)
      (inside : p.pos < b.shape.extent) :
      Step s .store {s with heap := put s.heap p.region (.live {b with
        cell := fun i => if i = p.pos then v else b.cell i}), regs := .ptr p::xs}
  | call (args : s.regs = v::xs) : Step s (.call m)
      {s with owner := m, regs := [v], stack := ⟨s.owner,xs⟩::s.stack}
  | ret (args : s.regs = v::xs) (frames : s.stack = f::fs) :
      Step s .ret {s with owner := f.owner, regs := v::f.saved, stack := fs}
  | free (args : s.regs = .ptr p::xs) (base : p.pos = 0) (atB : s.heap p.region = .live b)
      (safe : NoLiveAlias s p.region xs) :
      Step s .free {s with heap := put s.heap p.region .dead, regs := xs}
  | realloc (args : s.regs = .ptr p::v::xs) (base : p.pos = 0) (atB : s.heap p.region = .live b)
      (safe : NoLiveAlias s p.region (v::xs)) (fresh : s.heap r = .unused)
      (room : VacantRange (put s.heap p.region .dead) sh) (size : 0 < sh.extent)
      (retained : ∀ i, i < min b.shape.extent sh.extent → Avoid p.region (b.cell i)) :
      Step s (.realloc r sh) {s with
        heap := put (put s.heap p.region .dead) r (.live (resize b sh v)), regs := .ptr ⟨r,sh,0,false⟩::xs}


@[simp] theorem all_cons {P : Val → Prop} {v xs} : All P (v::xs) ↔ P v ∧ All P xs := by
  simp [All]
@[simp] theorem all_nil {P : Val → Prop} : All P [] := by simp [All]

theorem local_wt {s op ys} (ev : Local s.heap s.owner op s.regs ys)
    (typed : Operands s op) (wt : WT s) : All (VWT s.heap) ys := by
  have regs := wt.roots.1
  generalize hs : s.regs = rs at ev regs
  cases ev <;> simp_all [Operands, OperandRule, valid_ptr, valid_slot, word_wt, certifies_iff]
  case index => exact advance_valid regs.1 (by omega)
  case offset => exact advance_valid regs.1 typed.2
  case load read => exact load_property wt.cells read

theorem local_origin {s op ys} (ev : Local s.heap s.owner op s.regs ys)
    (typed : Operands s op) (good : Origins s) : All Issued ys := by
  have regs := good.1.1
  generalize hs : s.regs = rs at ev regs
  cases ev <;> simp_all [Operands, OperandRule, Issued]
  case load read => exact load_property good.2 read

/-- Transport along a heap update, for certificates in a value. -/
theorem lift_value {h g : Heap} {v : Val} (old : VWT h v)
    (keep : ∀ p ∈ v.certs, Valid h p → Valid g p) : VWT g v :=
  fun p mem => keep p mem (old p mem)

theorem valid_put {h r e p} (hp : Valid h p) (different : p.region ≠ r) :
    Valid (put h r e) p := by
  obtain ⟨b, hb, eq, inside⟩ := hp
  exact ⟨b, by simpa [put, different] using hb, eq, inside⟩

theorem valid_fresh {h r e p} (hp : Valid h p) (fresh : h r = .unused) :
    Valid (put h r e) p := by
  apply valid_put hp
  obtain ⟨b, atB, _⟩ := hp
  intro eq
  simp_all

theorem valid_overwrite {h r b new p} (hp : Valid h p) (prev : h r = .live b)
    (shape : new.shape = b.shape) : Valid (put h r (.live new)) p := by
  by_cases eq : p.region = r
  · obtain ⟨_,hb,sh,inside⟩ := hp
    rw [eq,prev] at hb
    cases hb
    exact ⟨new, by simp [put,eq], shape.trans sh, inside⟩
  · exact valid_put hp eq

theorem live_put {h r e j b} (hit : put h r e j = .live b) :
    (j = r ∧ e = .live b) ∨ (j ≠ r ∧ h j = .live b) := by
  by_cases eq : j = r <;> simp_all [put]

theorem all_map_pred {P Q : Val → Prop} {xs} (hp : All P xs) (f : ∀ v, P v → Q v) :
    All Q xs := fun v mem => f v (hp v mem)

theorem store_wt {s : State} {p v xs b} (wt : WT s) (args : s.regs = .ptr p::v::xs)
    (atB : s.heap p.region = .live b) (tagged : v.tag = p.shape.layout) :
    WT {s with heap := put s.heap p.region (.live {b with
      cell := fun i => if i = p.pos then v else b.cell i}), regs := .ptr p::xs} := by
  let new : Block := {b with cell := fun i => if i = p.pos then v else b.cell i}
  have lift (x) (ok : VWT s.heap x) : VWT (put s.heap p.region (.live new)) x :=
    lift_value ok (fun _ _ hp => valid_overwrite hp atB rfl)
  have hr := wt.roots.1
  rw [args,all_cons,all_cons] at hr
  obtain ⟨_,found,sh,_⟩ := valid_ptr.mp hr.1
  rw [atB] at found
  cases found
  constructor
  · exact ⟨all_cons.mpr ⟨lift _ hr.1, all_map_pred hr.2.2 lift⟩,
      fun f mem => all_map_pred (wt.roots.2 f mem) lift⟩
  · intro j block hit i hi
    rcases live_put hit with ⟨_,ent⟩ | ⟨_,old⟩
    · cases ent; apply lift; dsimp only; split <;> first | exact hr.2.1 | exact wt.cells _ _ atB _ hi
    · exact lift _ (wt.cells _ _ old _ hi)
  · intro j block hit i hi
    rcases live_put hit with ⟨_,ent⟩ | ⟨_,old⟩
    · cases ent; dsimp only; split <;> first | simpa [sh] using tagged | exact wt.tags _ _ atB _ hi
    · exact wt.tags _ _ old _ hi

def released (s : State) (r : Nat) (xs : List Val) : State :=
  {s with heap := put s.heap r .dead, regs := xs}

theorem erase_wt {s r xs} (wt : WT s) (regs : All (VWT s.heap) xs)
    (safe : NoLiveAlias s r xs) : WT (released s r xs) := by
  have lift (v) (ok : VWT s.heap v) (away : Avoid r v) : VWT (put s.heap r .dead) v :=
    lift_value ok (fun p mem hp => valid_put hp (away p mem))
  constructor
  · exact ⟨fun v mem => lift v (regs v mem) (safe.1 v mem),
      fun f mf v mv => lift v (wt.roots.2 f mf v mv) (safe.2.1 f mf v mv)⟩
  · intro j b hit i hi
    rcases live_put hit with ⟨_,bad⟩ | ⟨ne,old⟩
    · contradiction
    · exact lift _ (wt.cells _ _ old _ hi) (safe.2.2 j b ne old i hi)
  · intro j b hit i hi
    rcases live_put hit with ⟨_,bad⟩ | ⟨_,old⟩
    · contradiction
    · exact wt.tags _ _ old _ hi

theorem install_wt {s : State} {r b} (wt : WT s) (fresh : s.heap r = .unused)
    (size : 0 < b.shape.extent)
    (values : ∀ i, i < b.shape.extent → VWT s.heap (b.cell i))
    (tags : ∀ i, i < b.shape.extent → (b.cell i).tag = b.shape.layout) :
    WT {s with heap := put s.heap r (.live b), regs := .ptr ⟨r,b.shape,0,false⟩::s.regs} := by
  have lift (x) (ok : VWT s.heap x) : VWT (put s.heap r (.live b)) x :=
    lift_value ok (fun _ _ hp => valid_fresh hp fresh)
  constructor
  · exact ⟨all_cons.mpr ⟨valid_ptr.mpr ⟨b,by simp [put],rfl,size⟩,all_map_pred wt.roots.1 lift⟩,
      fun f mem => all_map_pred (wt.roots.2 f mem) lift⟩
  · intro j block hit i hi
    rcases live_put hit with ⟨_,ent⟩ | ⟨_,old⟩
    · cases ent; exact lift _ (values i hi)
    · exact lift _ (wt.cells _ _ old _ hi)
  · intro j block hit i hi
    rcases live_put hit with ⟨_,ent⟩ | ⟨_,old⟩
    · cases ent; exact tags i hi
    · exact wt.tags _ _ old _ hi

theorem alloc_wt {s : State} {v xs r sh} (wt : WT s) (args : s.regs = v::xs)
    (fresh : s.heap r = .unused) (size : 0 < sh.extent) (tagged : v.tag = sh.layout) :
    WT {s with heap := put s.heap r (.live ⟨sh,fun _ => v⟩), regs := .ptr ⟨r,sh,0,false⟩::xs} := by
  have hr := all_cons.mp (args ▸ wt.roots.1)
  have popped : WT {s with regs := xs} := ⟨⟨hr.2,wt.roots.2⟩,wt.cells,wt.tags⟩
  exact install_wt (b := ⟨sh,fun _ => v⟩) popped fresh size (fun _ _ => hr.1) (fun _ _ => tagged)

theorem step_wt {s op t} (ev : Step s op t) (typed : Operands s op) (wt : WT s) : WT t := by
  cases ev with
  | localOp ev => exact ⟨⟨local_wt (s := s) ev typed wt,wt.roots.2⟩,wt.cells,wt.tags⟩
  | alloc args fresh room size => exact alloc_wt wt args fresh size (by simpa [Operands, OperandRule,args] using typed)
  | store args atB inside =>
    simp only [Operands, OperandRule,args] at typed
    exact store_wt wt args atB typed.1
  | call args =>
    have hr := wt.roots.1
    simp only [args,all_cons] at hr
    refine ⟨⟨by simpa using hr.1, ?_⟩,wt.cells,wt.tags⟩
    intro f mem
    rcases List.mem_cons.mp mem with rfl | mem
    · exact hr.2
    · exact wt.roots.2 f mem
  | ret args frames =>
    have hr := wt.roots.1
    simp only [args,all_cons] at hr
    have stack := wt.roots.2
    rw [frames] at stack
    exact ⟨⟨all_cons.mpr ⟨hr.1,stack _ (.head _)⟩,
      fun f mem => stack f (.tail _ mem)⟩,wt.cells,wt.tags⟩
  | free args base atB safe =>
    exact erase_wt wt (all_cons.mp (args ▸ wt.roots.1)).2 safe
  | @realloc v xs stateArg r sh b p args base atB safe fresh room size retained =>
    have hr := wt.roots.1
    simp only [args,all_cons,valid_ptr] at hr
    obtain ⟨_,found,shape,_⟩ := hr.1
    rw [atB] at found
    cases found
    simp only [Operands, OperandRule,args] at typed
    have ne : r ≠ p.region := by intro eq; simp_all
    have safeXs : NoLiveAlias s p.region xs :=
      ⟨(all_cons.mp safe.1).2,safe.2⟩
    have post := erase_wt wt hr.2.2 safeXs
    apply install_wt (b := resize b sh v) post (by simpa [released,put,ne] using fresh) size
    · intro i hi
      change VWT (put s.heap p.region .dead) (if i < b.shape.extent then b.cell i else v)
      change i < sh.extent at hi
      split
      · rename_i old
        exact lift_value (wt.cells _ _ atB i old) (fun q mem hp =>
          valid_put hp (retained i (by omega) q mem))
      · exact lift_value hr.2.1 (fun q mem hp => valid_put hp ((all_cons.mp safe.1).1 q mem))
    · intro i hi
      simp only [resize]
      split
      · rw [wt.tags _ _ atB _ (by assumption),shape,typed.1]
      · exact typed.2

theorem step_origins {s op t} (ev : Step s op t) (typed : Operands s op)
    (good : Origins s) : Origins t := by
  have hr := good.1.1
  have stack := good.1.2
  cases ev with
  | localOp ev => exact ⟨⟨local_origin ev typed good,stack⟩,good.2⟩
  | alloc args fresh room size =>
    rw [args,all_cons] at hr
    refine ⟨⟨all_cons.mpr ⟨trivial,hr.2⟩,stack⟩,?_⟩
    intro j b hit i hi
    rcases live_put hit with ⟨_,ent⟩ | ⟨_,old⟩
    · cases ent; exact hr.1
    · exact good.2 _ _ old _ hi
  | store args atB inside =>
    rw [args,all_cons,all_cons] at hr
    refine ⟨⟨all_cons.mpr ⟨hr.1,hr.2.2⟩,stack⟩,?_⟩
    intro j b hit i hi
    rcases live_put hit with ⟨_,ent⟩ | ⟨_,old⟩
    · cases ent; dsimp only; split <;> first | exact hr.2.1 | exact good.2 _ _ atB _ hi
    · exact good.2 _ _ old _ hi
  | call args =>
    rw [args,all_cons] at hr
    refine ⟨⟨by simpa using hr.1,?_⟩,good.2⟩
    intro f mem
    rcases List.mem_cons.mp mem with rfl | mem
    · exact hr.2
    · exact stack f mem
  | ret args frames =>
    rw [args,all_cons] at hr
    rw [frames] at stack
    exact ⟨⟨all_cons.mpr ⟨hr.1,stack _ (.head _)⟩,fun f mem => stack f (.tail _ mem)⟩,good.2⟩
  | free args base atB safe =>
    rw [args,all_cons] at hr
    refine ⟨⟨hr.2,stack⟩,?_⟩
    intro j b hit i hi
    rcases live_put hit with ⟨_,bad⟩ | ⟨_,old⟩
    · contradiction
    · exact good.2 _ _ old _ hi
  | realloc args base atB safe fresh room size retained =>
    rw [args,all_cons,all_cons] at hr
    refine ⟨⟨all_cons.mpr ⟨trivial,hr.2.2⟩,stack⟩,?_⟩
    intro j b hit i hi
    rcases live_put hit with ⟨_,ent⟩ | ⟨_,prev⟩
    · cases ent; simp only [resize]; split <;> first | exact hr.2.1 | exact good.2 _ _ atB _ (by assumption)
    · rcases live_put prev with ⟨_,bad⟩ | ⟨_,old⟩
      · contradiction
      · exact good.2 _ _ old _ hi

/-- The unchecked trace relation also admits ill-typed and uncovered programs. -/
inductive Run : State → List Op → State → Prop where
  | nil : Run s [] s
  | cons : Step s op t → Run t ops u → Run s (op::ops) u

inductive Checked (pol : Policy) : State → List Op → State → Prop where
  | nil : Checked pol s [] s
  | cons : Operands s op → Gate pol s op → Step s op t →
      Checked pol t ops u → Checked pol s (op::ops) u

def TrustedWT (pol : Policy) := ∀ s op t, pol.trusted s.owner → WT s →
  Operands s op → Gate pol s op → Step s op t → WT t

theorem fragment_trustedWT (pol : Policy) : TrustedWT pol :=
  fun _ _ _ _ wt ty _ ev => step_wt ev ty wt

theorem initial_ok (m) : WT (initial m) ∧ Origins (initial m) := by
  constructor
  · refine ⟨?_,?_,?_⟩ <;> simp [Roots,All,Cells,initial]
  · simp [Origins,Roots,Cells,initial]

theorem preserve {pol s ops t} (tcb : TrustedWT pol) (run : Checked pol s ops t)
    (wt : WT s) (good : Origins s) : WT t ∧ Origins t := by
  induction run with
  | nil => exact ⟨wt,good⟩
  | @cons s op t _ _ types gate ev _ ih =>
    apply ih _ (step_origins ev types good)
    by_cases trusted : pol.trusted s.owner
    · exact tcb s op t trusted wt types gate ev
    · exact step_wt ev types wt

theorem t1a {pol m ops s} (tcb : TrustedWT pol) (run : Checked pol (initial m) ops s) :
    WT s ∧ Origins s := preserve tcb run (initial_ok m).1 (initial_ok m).2

/-- Quantifies all nominal owners, including handles reachable through
foreign frames and heap slots. -/
theorem t5 {pol m ops s} (tcb : TrustedWT pol) (run : Checked pol (initial m) ops s) :
    Roots s Issued ∧ Cells s.heap Issued := (t1a tcb run).2

theorem reachable_formation {pol m ops s} (run : Checked pol (initial m) ops s) :
    Roots s (fun v => ∀ p ∈ v.certs, Formation s.heap p) ∧
    Cells s.heap (fun v => ∀ p ∈ v.certs, Formation s.heap p) := by
  have wt := (t1a (fragment_trustedWT pol) run).1
  exact ⟨⟨fun v mem p hp => formation wt (wt.roots.1 v mem p hp),
    fun f mf v mv p hp => formation wt (wt.roots.2 f mf v mv p hp)⟩,
    fun j b atB i hi p hp => formation wt (wt.cells j b atB i hi p hp)⟩

theorem store_load_certificate {s t p q xs} (args : s.regs = .ptr p::.ptr q::xs)
    (ev : Step s .store t) : lookup t.heap p = some (.ptr q) := by
  cases ev with
  | localOp ev => cases ev
  | store hs atB inside =>
    rw [args] at hs
    cases hs
    simp [lookup,put,inside]

theorem released_dead {s op t p xs} (args : s.regs = .ptr p::xs)
    (ev : Step s op t) (release : op = .free ∨ ∃ r sh, op = .realloc r sh) :
    t.heap p.region = .dead := by
  rcases release with rfl | ⟨r,sh,rfl⟩
  · cases ev with
    | localOp ev => cases ev
    | free hs _ _ _ => rw [args] at hs; cases hs; simp [put]
  · cases ev with
    | localOp ev => cases ev
    | realloc hs _ old _ fresh _ _ _ =>
      rw [args] at hs
      cases hs
      have ne : p.region ≠ r := by intro eq; simp_all
      simp [put,ne]

theorem dead_stays_dead {s op t r} (dead : s.heap r = .dead) (ev : Step s op t) :
    t.heap r = .dead := by
  cases ev <;> simp_all [put] <;> intro eq <;> simp_all

theorem invalidated {s op t u p q xs later} (args : s.regs = .ptr p::xs)
    (ev : Step s op t) (release : op = .free ∨ ∃ r sh, op = .realloc r sh)
    (afterwards : Run t later u) (same : q.region = p.region) : ¬Valid u.heap q := by
  have h := released_dead args ev release
  have persist {a b : State} {ops} (steps : Run a ops b) :
      a.heap p.region = .dead → b.heap p.region = .dead := by
    induction steps with
    | nil => exact id
    | cons step _ ih => exact fun dead => ih (dead_stays_dead dead step)
  obtain dead := persist afterwards h
  rintro ⟨b,live,_,_⟩
  simp_all

theorem interior_alias_refused {s p q rest t} (same : q.region = p.region)
    (_interior : 0 < q.pos) (args : s.regs = .ptr p::.ptr q::rest) :
    ¬Step s .free t ∧ ∀ r sh, ¬Step s (.realloc r sh) t := by
  have alias : ¬Avoid p.region (.ptr q) := by simp [Avoid,Val.certs,same]
  constructor
  · intro ev
    cases ev with
    | localOp ev => cases ev
    | free hs _ _ safe =>
      rw [args] at hs
      cases hs
      exact alias (all_cons.mp safe.1).1
  · intro r sh ev
    cases ev with
    | localOp ev => cases ev
    | realloc hs _ _ safe _ _ _ _ =>
      rw [args] at hs
      cases hs
      exact alias (all_cons.mp safe.1).1

/-- An alias may live solely in another block, including the private field
of a stored handle. Heap-wide checking also covers cycles between blocks. -/
theorem stored_alias_refused {s : State} {r rest j b i q}
    (foreign : j ≠ r) (block : s.heap j = .live b) (inside : i < b.shape.extent)
    (field : q ∈ (b.cell i).certs) (same : q.region = r) : ¬NoLiveAlias s r rest :=
  fun safe => safe.2.2 j b foreign block i inside q field same

/-- A certificate's region id must have an allocation event in the trace. -/
def Creates (r : Nat) : Op → Prop
  | .alloc j _ | .realloc j _ => j = r
  | _ => False

theorem live_predecessor {s t op r b} (step : Step s op t) (now : t.heap r = .live b) :
    Creates r op ∨ ∃ old, s.heap r = .live old := by
  cases step with
  | localOp | call | ret => exact Or.inr ⟨_,now⟩
  | alloc =>
    rcases live_put now with ⟨eq,_⟩ | ⟨_,old⟩
    · exact Or.inl eq.symm
    · exact Or.inr ⟨_,old⟩
  | store _ atB _ =>
    rcases live_put now with ⟨rfl,_⟩ | ⟨_,old⟩
    · exact Or.inr ⟨_,atB⟩
    · exact Or.inr ⟨_,old⟩
  | free =>
    rcases live_put now with ⟨_,bad⟩ | ⟨_,old⟩
    · contradiction
    · exact Or.inr ⟨_,old⟩
  | realloc =>
    rcases live_put now with ⟨eq,_⟩ | ⟨_,prev⟩
    · exact Or.inl eq.symm
    · rcases live_put prev with ⟨_,bad⟩ | ⟨_,old⟩
      · contradiction
      · exact Or.inr ⟨_,old⟩

theorem allocation_history {s t ops r b} (run : Run s ops t) (live : t.heap r = .live b) :
    (∃ op ∈ ops, Creates r op) ∨ ∃ old, s.heap r = .live old := by
  induction run with
  | nil => exact Or.inr ⟨_,live⟩
  | cons step _ ih =>
    rcases ih live with ⟨op,mem,mint⟩ | ⟨old,found⟩
    · exact Or.inl ⟨op,.tail _ mem,mint⟩
    · rcases live_predecessor step found with mint | prior
      · exact Or.inl ⟨_,.head _,mint⟩
      · exact Or.inr prior

theorem issued_region {m ops s p} (run : Run (initial m) ops s) (hp : Valid s.heap p) :
    ∃ op ∈ ops, Creates p.region op := by
  obtain ⟨_,live,_,_⟩ := hp
  rcases allocation_history run live with mint | ⟨_,bad⟩
  · exact mint
  · cases bad

theorem checked_run {pol s ops t} (checked : Checked pol s ops t) : Run s ops t := by
  induction checked with
  | nil => exact .nil
  | cons _ _ step _ ih => exact .cons step ih

theorem release_raw {pol s t op ops} (checked : Checked pol s (op::ops) t)
    (release : op = .free ∨ ∃ r sh, op = .realloc r sh) :
    pol.trusted s.owner ∧ (pol.declaresRaw s.owner ∨ pol.handler s.owner op) := by
  cases checked with
  | cons _ gate _ _ => apply gate; rcases release with rfl | ⟨_,_,rfl⟩ <;> rfl

end Sounio.ModulePrivacy.Regions
