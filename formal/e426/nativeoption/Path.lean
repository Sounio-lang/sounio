import Std
namespace OP
abbrev Id := List Nat
abbrev Wire := List Nat
def i64 : Id := [105,54,52]
def atom (n : Id) : Wire := n.length :: n
structure Field where
  name : Id
  ty : Id
structure Record where
  name : Id
  fields : List Field
structure Test where
  base : Id
  field : Id
structure Arm where
  test : Test
  base : Id
  path : List Id
  pos : Nat
structure Fn where
  name : Id
  lo : Nat
  hi : Nat
  ty : Id
  param : Id
  arms : List Arm
structure Init where
  dst : Id
  base : Id
  src : Id
structure Call where
  callee : Id
  lo : Nat
  hi : Nat
  actual : Id
  borrow : Bool
  tmp : Id
  ty : Id
  copies : List Init
structure UnitAST where
  records : List Record
  defs : List Fn
  call : Call

def unique (xs : List α) (p : α → Bool) : Option α :=
  match xs.filter p with
  | [x] => some x
  | _ => none

def record (rs : List Record) (t : Id) := unique rs (·.name == t)

def lookup (rs : List Record) (t f : Id) : Option (Nat × Id) := do
  let r ← record rs t
  let (field,n) ← unique r.fields.zipIdx (fun a => a.1.name == f)
  return (n+1,field.ty)

structure Hop where
  owner : Id
  index : Nat
  field : Id
  deriving DecidableEq, Repr

def walk (rs : List Record) (t : Id) : List Id → Option (List Hop)
  | [] => if t == i64 then some [] else none
  | f::fs => do
    let (i,u) ← lookup rs t f
    let rest ← walk rs u fs
    return ⟨t,i,f⟩::rest

inductive Bound (rs : List Record) : Id → List Id → List Hop → Prop
  | endPath : Bound rs i64 [] []
  | step : lookup rs t f = some (i,u) → Bound rs u fs hs →
      Bound rs t (f::fs) (⟨t,i,f⟩::hs)

theorem walk_exact (rs : List Record) (t : Id) (fs : List Id) (hs : List Hop) :
    walk rs t fs = some hs ↔ Bound rs t fs hs := by
  constructor
  · induction fs generalizing t hs with
    | nil =>
      simp [walk]
      intro h e
      subst t hs
      exact .endPath
    | cons f fs ih =>
      intro e
      cases h : lookup rs t f with
      | none => simp [walk,h] at e
      | some p =>
        obtain ⟨i,u⟩ := p
        cases w : walk rs u fs with
        | none => simp [walk,h,w] at e
        | some l =>
          simp [walk,h,w] at e
          subst hs
          exact .step h (ih u l w)
  · intro h
    induction h with
    | endPath => simp [walk]
    | step e _ ih => simp [walk,e,ih]

-- A source path can only have one chain of resolved slots.
theorem bound_unique (x : Bound rs t fs a) (y : Bound rs t fs b) : a = b :=
  Option.some.inj ((walk_exact _ _ _ _ |>.mpr x).symm.trans ((walk_exact _ _ _ _).mpr y))

structure Row where
  guardSlot : Nat
  test : Id
  pos : Nat
  hops : List Hop
  deriving DecidableEq

def guardIndex (rs : List Record) (f : Fn) (a : Arm) : Option Nat :=
  if a.test.field.isEmpty then do
      guard a.test.base.isEmpty
      pure 0
  else do
      guard (a.test.base == f.param)
      let (n,t) ← lookup rs f.ty a.test.field
      guard (t == i64)
      pure n
def resolveArm (rs : List Record) (f : Fn) (a : Arm) : Option Row := do
  let slot ← guardIndex rs f a
  if a.path.isEmpty then
    guard a.base.isEmpty
    return ⟨slot,a.test.field,a.pos,[]⟩
  guard (a.base == f.param)
  let hs ← walk rs f.ty a.path
  return ⟨slot,a.test.field,a.pos,hs⟩

def idOf (defs : List Fn) (name : Id) :=
  unique defs.zipIdx (fun z => z.1.name == name)

def copyOK (r : Record) (a : Call) (f : Fn) :=
  if a.borrow then
    a.actual == a.tmp && !a.tmp.isEmpty && a.tmp != f.param && a.ty == f.ty &&
    a.copies.length == r.fields.length &&
    (a.copies.zip r.fields).all (fun (i,d) =>
      i.dst == d.name && i.base == f.param && i.src == d.name && d.ty == i64)
  else a.actual == f.param && a.copies.isEmpty && a.tmp.isEmpty && a.ty.isEmpty

def header (f : Fn) (i : Nat) :=
  [11+i,f.lo,f.hi] ++ atom f.name ++ atom f.ty ++ atom f.param

structure Resolved where
  head : Wire
  copied : Bool
  rows : List Row

def resolve (u : UnitAST) : Option Resolved := do
  let a := u.call
  let (caller,j) ← idOf u.defs [99,108,105,101,110,116]
  let (f,i) ← idOf u.defs a.callee
  let r ← record u.records caller.ty
  guard (i != j && caller.ty == f.ty && caller.arms.isEmpty && copyOK r a caller)
  guard (caller.lo < a.lo && a.lo < a.hi && a.hi ≤ caller.hi)
  let rows ← f.arms.mapM (resolveArm u.records f)
  guard (!rows.isEmpty && rows.length ≤ 33 && rows.getLast?.map Row.guardSlot == some 0 &&
    rows.dropLast.all (fun x => x.guardSlot != 0))
  let words := header caller j ++ [a.lo,a.hi] ++ atom a.actual ++ [a.borrow.toNat] ++ header f i
  return ⟨words,a.borrow,rows⟩
end OP

namespace OP
-- The selected row is derived from a source arm, not a field number supplied by OP1.
theorem arm_binding (h : resolveArm rs f a = some row) :
    (a.path = [] ∧ row.hops = []) ∨
    (a.base = f.param ∧ Bound rs f.ty a.path row.hops) := by
  cases hslot : guardIndex rs f a with
  | none => simp [resolveArm,hslot] at h
  | some i =>
    by_cases e : a.path = []
    · by_cases b : a.base = [] <;> simp [resolveArm,hslot,e,guard,b,failure] at h
      subst row
      exact .inl ⟨e,rfl⟩
    · cases w : walk rs f.ty a.path with
      | none => simp [resolveArm,hslot,e,w,guard] at h
      | some l =>
        by_cases b : a.base = f.param <;> simp [resolveArm,hslot,e,w,guard,b,failure] at h
        subst row
        exact .inr ⟨b,(walk_exact _ _ _ _).mp w⟩

def wireRow (r : Row) (hit bad : Bool) : Wire :=
  [r.guardSlot] ++ (if r.guardSlot == 0 then [] else atom r.test) ++
  [r.pos,r.hops.length] ++
  r.hops.flatMap (fun h => atom h.owner ++ [h.index] ++ atom h.field) ++
  [hit.toNat,bad.toNat]

-- Environments store integer guard observations. Only equality to zero is read.
abbrev Env := Nat → Int
def enabled (ρ : Env) (g : Nat) : Prop := g = 0 ∨ ρ g = 0
def skips (ρ : Env) (past : List Nat) := ∀ g ∈ past, ¬enabled ρ g
def reachable (past : List Nat) (g : Nat) := decide (0 ∉ past ∧ g ∉ past)

theorem first_exact (past : List Nat) (g : Nat) :
    reachable past g = true ↔ ∃ ρ, skips ρ past ∧ enabled ρ g := by
  simp only [reachable,decide_eq_true_eq]
  constructor
  · rintro ⟨h0,hg⟩
    refine ⟨fun i => if i = g then 0 else 1, ?_, Or.inr (by simp)⟩
    intro i hi
    have nz : i ≠ 0 := by rintro rfl; exact h0 hi
    have ne : i ≠ g := by rintro rfl; exact hg hi
    simp [enabled,nz,ne]
  · rintro ⟨ρ,h,e⟩
    exact ⟨fun h0 => h 0 h0 (.inl rfl), fun hg => h g hg e⟩

def leak (copied : Bool) (r : Row) := copied && !r.hops.isEmpty

def report (copied : Bool) (past : List Nat) : List Row → Wire × Bool
  | [] => ([],false)
  | r::rs =>
    let hit := reachable past r.guardSlot
    let bad := hit && leak copied r
    let tail := report copied (r.guardSlot::past) rs
    (wireRow r hit bad ++ tail.1,bad || tail.2)

def run (ρ : Env) : List Row → Option Row
  | [] => none
  | r::rs => if r.guardSlot == 0 || ρ r.guardSlot == 0 then some r else run ρ rs

theorem report_exact (copied : Bool) (past : List Nat) (rows : List Row) :
    (report copied past rows).2 = true ↔
    ∃ ρ r, skips ρ past ∧ run ρ rows = some r ∧ leak copied r = true := by
  induction rows generalizing past with
  | nil => simp [report,run]
  | cons r rs ih =>
    simp only [report,Bool.or_eq_true,Bool.and_eq_true,first_exact,ih]
    constructor
    · rintro (⟨⟨ρ,s,h⟩,b⟩ | ⟨ρ,x,s,h,b⟩)
      · exact ⟨ρ,r,s,by simp [run,show r.guardSlot = 0 ∨ ρ r.guardSlot = 0 from h],b⟩
      · have no := s _ List.mem_cons_self
        refine ⟨ρ,x,fun g hg => s g (List.mem_cons_of_mem _ hg),?_,b⟩
        simp [run,enabled] at no ⊢
        simp [no,h]
    · rintro ⟨ρ,x,s,h,b⟩
      by_cases yes : enabled ρ r.guardSlot
      · have eq : r = x := by simpa [run,show r.guardSlot = 0 ∨ ρ r.guardSlot = 0 from yes] using h
        exact .inl ⟨⟨ρ,s,yes⟩,eq.symm ▸ b⟩
      · refine .inr ⟨ρ,x,?_,?_,b⟩
        · intro g hg
          rcases List.mem_cons.mp hg with e|e
          · exact e.symm ▸ yes
          · exact s g e
        · simp [enabled] at yes
          simpa [run,yes] using h

def check (u : UnitAST) (wire : Wire) (bad : Bool) : Bool :=
  match resolve u with
  | none => false
  | some b =>
    let r := report b.copied [] b.rows
    wire == b.head ++ r.1 && bad == r.2

theorem accepted (h : check u wire bad = true) :
    ∃ b, resolve u = some b ∧ wire = b.head ++ (report b.copied [] b.rows).1 ∧
    (bad = true ↔ ∃ ρ r, run ρ b.rows = some r ∧ leak b.copied r = true) := by
  unfold check at h
  split at h
  · contradiction
  · rename_i b hb
    simp only [Bool.and_eq_true,beq_iff_eq] at h
    refine ⟨b,hb,h.1,?_⟩
    rw [h.2,report_exact]
    simp [skips]
end OP

namespace OP
theorem rows_bound {xs : List Arm} (h : xs.mapM (resolveArm rs f) = some rows) (hr : r ∈ rows) :
    ∃ a ∈ xs, resolveArm rs f a = some r := by
  induction xs generalizing rows with
  | nil => simp at h; subst rows; contradiction
  | cons a xs ih =>
    cases ha : resolveArm rs f a with
    | none => simp [List.mapM_cons,ha] at h
    | some y =>
      cases hb : xs.mapM (resolveArm rs f) with
      | none => simp [List.mapM_cons,ha,hb] at h
      | some ys =>
        simp [List.mapM_cons,ha,hb] at h
        subst rows
        rcases List.mem_cons.mp hr with hx|hx
        · exact ⟨a,List.mem_cons_self,hx.symm ▸ ha⟩
        · obtain ⟨b,hb',e⟩ := ih hb hx
          exact ⟨b,List.mem_cons_of_mem _ hb',e⟩

def Anchored (u : UnitAST) (b : Resolved) : Prop :=
  ∃ f i, idOf u.defs u.call.callee = some (f,i) ∧
    ∀ r ∈ b.rows, ∃ a ∈ f.arms, resolveArm u.records f a = some r ∧
      ((a.path = [] ∧ r.hops = []) ∨
       (a.base = f.param ∧ Bound u.records f.ty a.path r.hops))

theorem anchor (h : resolve u = some b) : Anchored u b := by
  unfold resolve at h
  simp only [bind, Option.bind_eq_some_iff] at h
  obtain ⟨c,_,⟨f,i⟩,ef,_,_,_,_,_,_,rows,hr,_,_,eq⟩ := h
  simp only [pure,Option.some.injEq] at eq
  subst b
  refine ⟨f,i,ef,?_⟩
  intro r mem
  obtain ⟨a,ha,e⟩ := rows_bound hr mem
  exact ⟨a,ha,e,arm_binding e⟩

-- All words, including path components, are recomputed. Changing the
-- proposed callee and its body together cannot change the fixed anchor.
theorem wire_unique (lhs : check u x a = true) (rhs : check u y b = true) :
    x = y ∧ a = b := by
  unfold check at lhs rhs
  cases h : resolve u <;> simp [h] at lhs rhs
  exact ⟨lhs.1.trans rhs.1.symm,lhs.2.trans rhs.2.symm⟩

theorem certificate (h : check u wire bad = true) :
    ∃ b, resolve u = some b ∧ Anchored u b ∧
      wire = b.head ++ (report b.copied [] b.rows).1 ∧
      (bad = true ↔ ∃ ρ r, run ρ b.rows = some r ∧ leak b.copied r = true) := by
  obtain ⟨b,e,w,hb⟩ := accepted h
  exact ⟨b,e,anchor e,w,hb⟩

#print axioms walk_exact
#print axioms bound_unique
#print axioms arm_binding
#print axioms first_exact
#print axioms report_exact
#print axioms anchor
#print axioms wire_unique
#print axioms certificate
end OP
