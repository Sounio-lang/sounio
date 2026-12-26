import Certificate

/-! Decode the checked OP2 fragment, never the claimed diagnostic packet.
Names are length-prefixed bytes. A zero length terminates each list of
named entries. An unguarded exit terminates the entire projection. -/
namespace Live
open MO
abbrev Reader := StateT OP.Wire Option

def word : Reader Nat
  | [] => none
  | x :: xs => some (x,xs)

def atom : Reader OP.Id := do
  let n ← word
  let xs ← get
  let name := xs.take n
  guard (name.length == n && name.all (· < 256))
  set (xs.drop n)
  return name

def ident : Reader OP.Id := do
  let n ← atom
  guard (!n.isEmpty)
  return n

def entries (f : OP.Id → Reader α) : Nat → Reader (List α)
  | 0 => failure
  | fuel+1 => do
    let n ← atom
    if n.isEmpty then return []
    let x ← f n
    return x :: (← entries f fuel)

def decl : Reader (Nat × Decl) := do
  let sid ← word
  let lo ← word
  let hi ← word
  let name ← ident
  let ps ← entries (fun n => do return Param.mk n (← ident)) 9
  guard (lo < hi)
  return (sid,⟨name,lo,hi,ps⟩)

def actual (n : OP.Id) : Reader Actual := do
  let k ← word
  guard (k ≤ 1)
  return ⟨n,k == 1⟩

def exits (hi : Nat) : Nat → Nat → Reader (List Exit)
  | 0, _ => failure
  | fuel+1, lo => do
    let g ← atom
    let field ← if g.isEmpty then pure [] else ident
    let pos ← word
    guard (lo < pos && pos < hi)
    let payload ← word
    guard (payload ≤ 2)
    let base ← if payload == 0 then pure [] else ident
    let slot ← if payload == 2 then ident else pure []
    let arm : Exit := ⟨⟨g,field⟩,base,slot,pos⟩
    if g.isEmpty then return [arm]
    return arm :: (← exits hi fuel pos)

structure Resolved where
  callerId : Nat
  calleeId : Nat
  unit : UnitAST

def readUnit : Reader Resolved := do
  guard ((← word) == 1)
  let moduleId ← word
  let (cid,c) ← decl
  let t ← ident
  let fields ← entries (fun n => pure (OP.Field.mk n OP.i64)) 16385
  let tmp ← atom
  let ty ← if tmp.isEmpty then pure [] else ident
  let copies ← if tmp.isEmpty then pure [] else
    entries (fun n => do return OP.Init.mk n (← ident) (← ident)) 16385
  let resolvedId ← word
  guard ((← word) == moduleId)
  let start ← word
  let stop ← word
  let target ← ident
  let lo ← word
  let hi ← word
  guard (start == lo && stop == hi)
  let args ← entries actual 9
  let (fid,f) ← decl
  guard (cid != fid && fid == resolvedId && target == f.name)
  let arms ← exits f.hi 33 f.lo
  -- Tag 1 denotes a uniquely resolved immutable i64 object. Repeated
  -- uses share one declaration. Tag 2 is always a field selection.
  let names := (arms.filter (fun a => !a.base.isEmpty && a.field.isEmpty)).map Exit.base
  let globals := names.eraseDups.map (fun n => Global.mk n OP.i64 true)
  let call : Apply := ⟨target,lo,hi,tmp,ty,copies,args⟩
  return ⟨cid,fid,⟨globals,⟨t,fields⟩,f,c,arms,call⟩⟩

def decode (raw : OP.Wire) : Option Resolved := do
  guard (raw.length ≤ 16384)
  let (x,rest) ← readUnit.run raw
  guard rest.isEmpty
  return x

-- MO.resolve computes the substitution and rows. Replace the legacy
-- fixture header with the two actual signature IDs for packet comparison.
def header (x : Resolved) (bs : List Nat) : OP.Wire :=
  let u := x.unit
  let a := u.call
  hdr u.caller u.recd.name x.callerId ++ [a.lo,a.hi] ++ OP.atom a.tmp ++
    bs ++ hdr u.callee u.recd.name x.calleeId

def verify (raw packet : OP.Wire) (bad : Bool) : Bool :=
  match decode raw with
  | none => false
  | some x =>
    match resolve x.unit with
    | none => false
    | some b =>
      let r := report b.bs [] b.rows
      packet == header x b.bs ++ r.1 && bad == r.2

theorem sound (h : verify raw packet bad = true) :
    ∃ x b, decode raw = some x ∧ resolve x.unit = some b ∧
      Anchored x.unit b ∧ packet = header x b.bs ++ (report b.bs [] b.rows).1 ∧
      (bad = true ↔ ∃ w, Objects.escapes x.unit w) ∧
      (bad = false ↔ ∀ w, ∃ a p, Objects.execute x.unit w = some (a,p) ∧
        Objects.dangling p = false) := by
  unfold verify at h
  cases e : decode raw with
  | none => simp [e] at h
  | some x =>
    cases r : resolve x.unit with
    | none => simp [e,r] at h
    | some b =>
      simp [e,r] at h
      have canonical : check x.unit (b.head ++ (report b.bs [] b.rows).1) bad = true := by
        simp [check,r,h.2]
      exact ⟨x,b,rfl,r,anchor r,h.1,Objects.certified canonical,Objects.safe_iff canonical⟩

-- The same decoded unit is consumed by the object trials and the diagnostic.
theorem verdict (h : verify raw packet bad = true)
    (present : (decode raw).isSome) :
    bad = true ↔ ∃ w, Objects.escapes ((decode raw).get present).unit w := by
  obtain ⟨x,_,hx,_,_,_,eq,_⟩ := sound h
  have same : (decode raw).get present = x := Option.some.inj ((Option.some_get present).trans hx)
  rw [same]
  exact eq

theorem unique (h : verify raw pkt bad = true) (g : verify raw other alt = true) :
    pkt = other ∧ bad = alt := by
  unfold verify at h g
  split at h <;> simp_all
  split at h <;> simp_all

#print axioms sound
#print axioms verdict
#print axioms unique
end Live
