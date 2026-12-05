import FirstClassRegions

/-! Certificate transfer for a single instruction. The inputs are symbolic
operands, region declarations and the pointer certificates recorded in slots.
No payload bits are needed to transfer a slot certificate. -/
namespace Sounio.ModulePrivacy.Regions

abbrev Slots := Nat → Nat → Option Cert

def asPtr : Val → Option Cert
  | .ptr p => some p
  | _ => none

def slots (h : Heap) : Slots := fun r i =>
  match h r with
  | .live b => if i < b.shape.extent then asPtr (b.cell i) else none
  | _ => none

theorem slot_lookup {h p} : slots h p.region p.pos = (lookup h p).bind asPtr := by
  unfold slots lookup
  split <;> simp_all
  split <;> simp_all

/-- Transfer the certificate at the top of the result stack. A free that
merely uncovers the next operand transports that operand's certificate. -/
def transfer (fields : Slots) : Op → List Val → Option Cert
  | .alloc r sh, _::_ | .realloc r sh, _::_ => some ⟨r,sh,0,false⟩
  | .field, .handle _ _ p _::_ => some p
  | .index i, .ptr p::.word n::_ => if i < n then some (p.advance i) else none
  | .offset k, .ptr p::_ => some (p.advance (k/8))
  | .r1 p, .word bits::_ => if bits = p.addr then some p else none
  | .r3 sh ro, .ptr p::_ => some {p with shape := sh, readOnly := ro}
  | .load, .ptr p::_ => fields p.region p.pos
  | .dup, v::_ | .call _, v::_ | .ret, v::_ | .store, v::_ => asPtr v
  | .free, _::v::_ => asPtr v
  | _, _ => none

def Derives (env : Signature) (fields : Slots) (actor : Nat) (op : Op) (args : List Val) (p : Cert) :=
  OperandRule env actor op args ∧ transfer fields op args = some p

theorem local_transfer {h actor op args ys p xs} (ev : Local h actor op args ys)
    (typed : OperandRule (signature h) actor op args) (out : ys = .ptr p::xs) :
    transfer (slots h) op args = some p := by
  cases ev <;> simp_all [OperandRule,transfer,asPtr,slot_lookup]

theorem step_derives {s op t p xs} (step : Step s op t) (typed : Operands s op)
    (out : t.regs = .ptr p::xs) :
    Derives (signature s.heap) (slots s.heap) s.owner op s.regs p := by
  refine ⟨typed,?_⟩
  cases step with
  | localOp ev => exact local_transfer ev typed out
  | _ => simp_all [transfer,asPtr]

theorem asPtr_eq {v p} : asPtr v = some p ↔ v = .ptr p := by
  cases v <;> simp [asPtr]

theorem local_output {h actor op args ys p} (ev : Local h actor op args ys)
    (rule : transfer (slots h) op args = some p) : ∃ xs, ys = .ptr p::xs := by
  cases ev <;> simp_all [transfer,slot_lookup,asPtr_eq]

theorem step_output {s op t p} (step : Step s op t)
    (rule : Derives (signature s.heap) (slots s.heap) s.owner op s.regs p) :
    ∃ xs, t.regs = .ptr p::xs := by
  have infer := rule.2
  cases step with
  | localOp ev => exact local_output ev infer
  | @free xs _ _ _ args _ _ _ =>
    rw [args] at infer
    cases xs <;> simp_all [transfer,asPtr_eq]
  | _ => simp_all [transfer,asPtr_eq]

theorem derived_formation {s op t p} (wt : WT s) (step : Step s op t)
    (judgement : Derives (signature s.heap) (slots s.heap) s.owner op s.regs p) :
    Certifies (signature t.heap) p ∧ Formation t.heap p := by
  obtain ⟨_,out⟩ := step_output step judgement
  have next := step_wt step judgement.1 wt
  have valid := valid_ptr.mp (all_cons.mp (out ▸ next.roots.1)).1
  exact ⟨certifies_iff.mpr valid,formation next valid⟩

theorem reachable_pointer_rule {pol m ops s op t p xs} (reach : Checked pol (initial m) ops s)
    (step : Step s op t) (typed : Operands s op) (out : t.regs = .ptr p::xs) :
    Derives (signature s.heap) (slots s.heap) s.owner op s.regs p ∧
    Certifies (signature t.heap) p ∧ Formation t.heap p := by
  have rule := step_derives step typed out
  exact ⟨rule,derived_formation (t1a (fragment_trustedWT pol) reach).1 step rule⟩

end Sounio.ModulePrivacy.Regions
