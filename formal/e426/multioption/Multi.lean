import Path
namespace MO
open OP
structure Global where
  name : Id
  ty : Id
  fixed : Bool
structure Param where
  name : Id
  ty : Id
structure Decl where
  name : Id
  lo : Nat
  hi : Nat
  ps : List Param
structure Actual where
  name : Id
  ref : Bool
structure Apply where
  target : Id
  lo : Nat
  hi : Nat
  tmp : Id
  ty : Id
  copies : List Init
  args : List Actual
structure Exit where
  test : Test
  base : Id
  field : Id
  pos : Nat
structure UnitAST where
  globals : List Global
  recd : Record
  callee : Decl
  caller : Decl
  arms : List Exit
  call : Apply

-- The type of a source prevents conflating a module object with a slot.
inductive Root where
  | absent
  | fixed (name : Id)
  | borrowed (actual : Nat)
  | stack
  deriving DecidableEq, Repr
inductive Source where
  | absent
  | fixed (name : Id)
  | param (index : Nat)
  deriving DecidableEq
def owner (bs : List Nat) : Source → Root
  | .absent => .absent
  | .fixed n => .fixed n
  | .param j => match bs[j]? with
    | some (n+1) => .borrowed (n+1)
    | _ => .stack

theorem transport (h : bs[j]? = some k) :
    owner (bs : List Nat) (.param j) = (if k = 0 then .stack else .borrowed k) := by
  cases k <;> simp [owner,h]
theorem static_invariant (a b : List Nat) (n : Id) :
    owner a (.fixed n) = owner b (.fixed n) ∧ owner a (.fixed n) ≠ .stack :=
  ⟨rfl, by simp [owner]⟩
theorem separate {bs : List Nat} (h : bs[i]? = some p) (g : bs[j]? = some q)
    (d : p ≠ q) : owner bs (.param i) ≠ owner bs (.param j) := by
  rw [transport h,transport g]
  split <;> split <;> simp_all

def key (slot src : Nat) := 8*(slot-1) + max 1 src
theorem key_exact {s t a b : Nat} (hs : 0 < s) (ht : 0 < t) (ha : a ≤ 8) (hb : b ≤ 8) :
    key s a = key t b ↔ s = t ∧ max 1 a = max 1 b := by unfold key; omega

def indexOf (ps : List Param) (n : Id) : Option Nat := do
  let (_,j) ← unique ps.zipIdx (fun p => p.1.name == n)
  pure j

def bindArg (u : UnitAST) (a : Actual) : Option Nat := do
  if a.ref then
    guard (!u.call.tmp.isEmpty && a.name == u.call.tmp)
    pure 0
  else
    let i ← indexOf u.caller.ps a.name
    pure (i+1)

def copyOK (u : UnitAST) : Bool :=
  let a := u.call
  if a.tmp.isEmpty then a.ty.isEmpty && a.copies.isEmpty
  else a.ty == u.recd.name && !(u.caller.ps.any (·.name == a.tmp)) &&
    a.copies.length == u.recd.fields.length &&
    (a.copies.zip u.recd.fields).all (fun (x,f) =>
      x.dst == f.name && x.src == f.name && some x.base == u.caller.ps.head?.map Param.name)

def hdr (d : Decl) (t : Id) (sid : Nat) : Wire :=
  [sid,d.lo,d.hi] ++ atom d.name ++ atom t ++ d.ps.flatMap (fun p => atom p.name) ++ [0]

structure Row where
  guardSlot : Nat
  src : Source
  words : Wire

def fieldRef (u : UnitAST) (bs : List Nat) (base field : Id) :
    Option (Nat × Nat × Nat × Wire) := do
  let i ← indexOf u.callee.ps base
  let k ← bs[i]?
  let (s,t) ← lookup [u.recd] u.recd.name field
  guard (t == i64)
  pure (i,k,s,[i+1,s] ++ atom field)

def testOf (u : UnitAST) (bs : List Nat) (t : Test) : Option (Nat × Wire) := do
  if t.field.isEmpty then
    guard t.base.isEmpty
    pure (0,[0])
  else
    let (_,k,s,w) ← fieldRef u bs t.base t.field
    pure (key s k,w ++ [key s k])

def payload (u : UnitAST) (bs : List Nat) (a : Exit) : Option (Source × Wire) := do
  if a.base.isEmpty then
    guard a.field.isEmpty
    pure (.absent,[0])
  else if a.field.isEmpty then
    guard (!(u.callee.ps.any (·.name == a.base)))
    let g ← unique u.globals (·.name == a.base)
    guard (g.fixed && g.ty == i64)
    pure (.fixed a.base,9 :: atom a.base)
  else
    let (i,k,_,w) ← fieldRef u bs a.base a.field
    pure (.param i,w ++ [k])

def lower (u : UnitAST) (bs : List Nat) (a : Exit) : Option Row := do
  let (g,gw) ← testOf u bs a.test
  let (src,w) ← payload u bs a
  pure ⟨g,src,gw ++ [a.pos] ++ w⟩

structure Res where
  head : Wire
  bs : List Nat
  rows : List Row

def valid (d : Decl) (ty : Id) : Bool :=
  0 < d.ps.length && d.ps.length ≤ 8 && d.ps.all (fun p => p.ty == ty && !p.name.isEmpty) &&
    decide (d.ps.map Param.name).Nodup

def resolve (u : UnitAST) : Option Res := do
  let a := u.call
  let f := u.callee
  let c := u.caller
  let t := u.recd.name
  guard (a.target == f.name && c.name != f.name && valid f t && valid c t &&
    f.hi ≤ c.hi && c.lo < a.lo && a.lo < a.hi && a.hi ≤ c.hi &&
    a.args.length == f.ps.length && copyOK u && u.recd.fields.all (·.ty == i64) &&
    decide (u.recd.fields.map Field.name).Nodup)
  let bs ← a.args.mapM (bindArg u)
  let rows ← u.arms.mapM (lower u bs)
  guard (rows.length ≤ 33 && rows.getLast?.map Row.guardSlot == some 0 &&
    rows.dropLast.all (fun x => x.guardSlot != 0))
  let w := hdr c t 12 ++ [a.lo,a.hi] ++ atom a.tmp ++ bs ++ hdr f t 11
  pure ⟨w,bs,rows⟩

def leak (bs : List Nat) (r : Row) := decide (owner bs r.src = Root.stack)
def run (ρ : Env) : List Row → Option Row
  | [] => none
  | r::rs => if r.guardSlot == 0 || ρ r.guardSlot == 0 then some r else run ρ rs
def report (bs : List Nat) (past : List Nat) : List Row → Wire × Bool
  | [] => ([],false)
  | r::rs =>
    let hit := reachable past r.guardSlot
    let bad := hit && leak bs r
    let tail := report bs (r.guardSlot::past) rs
    (r.words ++ [hit.toNat,bad.toNat] ++ tail.1,bad || tail.2)
theorem report_exact (bs : List Nat) (past : List Nat) (rows : List Row) :
    (report bs past rows).2 = true ↔
    ∃ ρ r, skips ρ past ∧ run ρ rows = some r ∧ leak bs r = true := by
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

def check (u : UnitAST) (w : Wire) (bad : Bool) :=
  match resolve u with
  | none => false
  | some b =>
    let r := report b.bs [] b.rows
    w == b.head ++ r.1 && bad == r.2

theorem wire_unique (a : check u x p = true) (b : check u y q = true) :
    x = y ∧ p = q := by
  unfold check at a b
  cases h : resolve u <;> simp [h] at a b
  exact ⟨a.1.trans b.1.symm,a.2.trans b.2.symm⟩

-- Each output row is justified by a source exit, with the same argument vector.
theorem from_map {xs : List α} {f : α → Option β} (h : xs.mapM f = some ys)
    (m : y ∈ ys) : ∃ x ∈ xs, f x = some y := by
  induction xs generalizing ys with
  | nil => simp at h; subst ys; contradiction
  | cons t ts ih =>
    simp only [List.mapM_cons,bind,Option.bind_eq_some_iff,pure,Option.some.injEq] at h
    obtain ⟨r,er,z,ez,e⟩ := h
    subst ys
    rcases List.mem_cons.mp m with g|g
    · exact ⟨t,List.mem_cons_self,g.symm ▸ er⟩
    · obtain ⟨a,ha,ea⟩ := ih ez g
      exact ⟨a,List.mem_cons_of_mem _ ha,ea⟩

def Anchored (u : UnitAST) (b : Res) :=
  u.call.args.mapM (bindArg u) = some b.bs ∧
  ∀ r ∈ b.rows, ∃ a ∈ u.arms, lower u b.bs a = some r

theorem anchor (h : resolve u = some b) : Anchored u b := by
  unfold resolve at h
  simp only [bind,Option.bind_eq_some_iff,pure,Option.some.injEq] at h
  obtain ⟨_,_,bs,hb,rows,hr,_,_,e⟩ := h
  subst b
  exact ⟨hb,fun _ mem => from_map hr mem⟩

-- Independently state what a payload must denote in the source.
def Denotes (u : UnitAST) (bs : List Nat) (a : Exit) : Root → Prop
  | .absent => a.base = [] ∧ a.field = []
  | .fixed n => a.base = n ∧ a.field = [] ∧
      (u.callee.ps.any (·.name == n)) = false ∧
      ∃ g, unique u.globals (·.name == n) = some g ∧ g.fixed = true ∧ g.ty = i64
  | .borrowed p => ∃ j s, indexOf u.callee.ps a.base = some j ∧
      lookup [u.recd] u.recd.name a.field = some (s,i64) ∧ bs[j]? = some p ∧ 0 < p
  | .stack => ∃ j s, indexOf u.callee.ps a.base = some j ∧
      lookup [u.recd] u.recd.name a.field = some (s,i64) ∧ bs[j]? = some 0

theorem payload_sound (e : payload u bs a = some (src,w)) :
    Denotes u bs a (owner bs src) := by
  unfold payload at e
  split at e
  · rename_i h
    simp [guard,pure,bind,Option.bind_eq_some_iff] at e
    obtain ⟨hf,hs,_⟩ := e
    subst src
    exact ⟨List.isEmpty_iff.mp h,hf⟩
  · split at e
    · rename_i hf
      simp only [bind,Option.bind_eq_some_iff,pure,Option.some.injEq,Prod.mk.injEq] at e
      obtain ⟨_,hn,g,hg,_,ok,hsrc,_⟩ := e
      subst src
      simp [guard] at hn ok
      exact ⟨rfl,List.isEmpty_iff.mp hf,by simpa using hn,g,hg,ok⟩
    · simp only [fieldRef,bind,Option.bind_eq_some_iff,pure,Option.some.injEq,Prod.mk.injEq] at e
      obtain ⟨⟨i,k,s,z⟩,⟨j,hj,p,hp,⟨slot,t⟩,ht,_,ok,ej,ep,_⟩,es,_⟩ := e
      subst src
      simp [guard] at ok
      subst t
      rw [transport hp]
      split
      · rename_i hz
        exact ⟨i,slot,hj,ht,hz ▸ hp⟩
      · exact ⟨i,slot,hj,ht,hp,by omega⟩

theorem path_sound (h : resolve u = some b) (m : r ∈ b.rows) :
    ∃ a ∈ u.arms, Denotes u b.bs a (owner b.bs r.src) := by
  obtain ⟨a,ha,e⟩ := (anchor h).2 r m
  simp only [lower,bind,Option.bind_eq_some_iff,pure,Option.some.injEq] at e
  obtain ⟨_,_,⟨src,w⟩,hp,er⟩ := e
  subst r
  exact ⟨a,ha,payload_sound hp⟩

theorem certificate (h : check u w bad = true) :
    ∃ b, resolve u = some b ∧ Anchored u b ∧
      w = b.head ++ (report b.bs [] b.rows).1 ∧
      (∀ r ∈ b.rows, ∃ a ∈ u.arms, Denotes u b.bs a (owner b.bs r.src)) ∧
      (bad = true ↔ ∃ ρ r, run ρ b.rows = some r ∧ owner b.bs r.src = .stack) := by
  unfold check at h
  split at h
  · contradiction
  · rename_i b hb
    simp only [Bool.and_eq_true,beq_iff_eq] at h
    refine ⟨b,hb,anchor hb,h.1,fun _ m => path_sound hb m,?_⟩
    rw [h.2,report_exact]
    simp [skips,leak]
end MO

namespace MO
def observations (u : UnitAST) : Option (List (Root × Bool)) := do
  let b ← resolve u
  let rec collect (past : List Nat) : List Row → List (Root × Bool)
    | [] => []
    | r::rs => (owner b.bs r.src,OP.reachable past r.guardSlot) :: collect (r.guardSlot::past) rs
  pure (collect [] b.rows)

theorem accepted (h : check u w bad = true) :
    ∃ b, resolve u = some b ∧
      (∀ r ∈ b.rows, ∃ a ∈ u.arms, Denotes u b.bs a (owner b.bs r.src)) ∧
      (bad = true ↔ ∃ ρ r, run ρ b.rows = some r ∧ owner b.bs r.src = .stack) := by
  obtain ⟨b,e,_,_,p,hb⟩ := certificate h
  exact ⟨b,e,p,hb⟩

#print axioms transport
#print axioms static_invariant
#print axioms separate
#print axioms key_exact
#print axioms report_exact
#print axioms anchor
#print axioms payload_sound
#print axioms path_sound
#print axioms wire_unique
#print axioms certificate
#print axioms accepted
end MO
