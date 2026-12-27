import Multi

/-! Object machine for the closed OP2 unit. Addresses and field indices are
zero-based. The immutable heap is total, with only declared slots observable.
The frame is disjoint from every input and every named static. -/
namespace Objects
open MO

abbrev Locations := Nat → Nat
abbrev Store := Nat → Nat → Int64
structure World where
  addr : Locations
  heap : Store

inductive Obj where
  | external (address : Nat)
  | frame
  deriving DecidableEq, Repr

inductive Ref where
  | absent
  | global (name : OP.Id)
  | member (base : Obj) (field : OP.Id)
  deriving DecidableEq, Repr

-- Read an actual expression rather than a transported OP2 source.
def actual (u : UnitAST) (w : World) (a : Actual) : Option Obj := do
  if a.ref then
    guard (!u.call.tmp.isEmpty && a.name == u.call.tmp)
    pure .frame
  else
    let j ← indexOf u.caller.ps a.name
    pure (.external (w.addr j))

def object (u : UnitAST) (w : World) (base : OP.Id) : Option Obj := do
  let j ← indexOf u.callee.ps base
  let a ← u.call.args[j]?
  actual u w a

-- Evaluate the ordered field initializers of the single permitted copy.
-- Its grammar permits reads of the first caller parameter only.
def initSlot (u : UnitAST) (w : World) (slot : Nat) : Option Int64 := do
  let x ← u.call.copies[slot]?
  let p ← u.caller.ps.head?
  guard (x.base == p.name)
  let (src,_) ← OP.lookup [u.recd] u.recd.name x.src
  pure (w.heap (w.addr 0) (src-1))

def load (u : UnitAST) (w : World) (o : Obj) (s : Nat) : Option Int64 :=
  match o with
  | .external a => some (w.heap a s)
  | .frame => initSlot u w s

def condition (u : UnitAST) (w : World) (t : OP.Test) : Option Bool := do
  if t.field.isEmpty then pure true
  else
    let o ← object u w t.base
    let (s,_) ← OP.lookup [u.recd] u.recd.name t.field
    let v ← load u w o (s-1)
    pure (v == 0)

def address (u : UnitAST) (w : World) (a : Exit) : Option Ref := do
  if a.base.isEmpty then pure .absent
  else if a.field.isEmpty then
    let g ← OP.unique u.globals (·.name == a.base)
    guard (g.fixed && g.ty == OP.i64)
    pure (.global a.base)
  else
    let o ← object u w a.base
    let _ ← OP.lookup [u.recd] u.recd.name a.field
    pure (.member o a.field)

-- An invalid read or a missing default yields none. Returning None has
-- the different result some (exit, Ref.absent).
def scan (u : UnitAST) (w : World) : List Exit → Option (Exit × Ref)
  | [] => none
  | a :: rest => do
    let yes ← condition u w a.test
    if yes then
      let p ← address u w a
      pure (a,p)
    else scan u w rest

def execute (u : UnitAST) (w : World) := scan u w u.arms

def dangling : Ref → Bool
  | .member .frame _ => true
  | _ => false

def escapes (u : UnitAST) (w : World) : Prop :=
  ∃ a p, execute u w = some (a,p) ∧ dangling p = true

end Objects
