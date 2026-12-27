import Realize
namespace Objects
open MO

structure Ready (u : UnitAST) (bs : List Nat) : Prop where
  nonempty : 0 < u.caller.ps.length
  bound : u.caller.ps.length ≤ 8
  copy : MO.copyOK u = true
  args : u.call.args.mapM (bindArg u) = some bs

theorem prepared (h : resolve u = some b) :
    Ready u b.bs ∧ u.arms.mapM (lower u b.bs) = some b.rows ∧
    b.rows.getLast?.map Row.guardSlot = some 0 := by
  unfold resolve at h
  simp only [bind,Option.bind_eq_some_iff,pure,Option.some.injEq] at h
  obtain ⟨_,hg,bs,hb,rows,hr,_,last,e⟩ := h
  subst b
  simp only [guard,valid,Bool.and_eq_true] at hg last
  split at hg <;> try contradiction
  split at last <;> try contradiction
  rename_i good tailOK
  simp only [decide_eq_true_eq,beq_iff_eq] at good tailOK
  have arity := good.1.1.1.1.1.1.1.1.2.1.1
  exact ⟨⟨arity.1,arity.2,good.1.1.2,hb⟩,hr,tailOK.1.2⟩

theorem unique_mem {xs : List α} {p : α → Bool} (e : OP.unique xs p = some a) :
    a ∈ xs ∧ p a = true := by
  unfold OP.unique at e
  split at e
  · rename_i h
    cases e
    apply List.mem_filter.mp
    rw [h]
    exact List.mem_cons_self
  · contradiction

theorem index_bound (e : indexOf ps n = some i) : i < ps.length := by
  simp only [indexOf,bind,Option.bind_eq_some_iff,pure,Option.some.injEq] at e
  obtain ⟨⟨p,j⟩,h,rfl⟩ := e
  simpa using (List.mem_zipIdx (unique_mem h).1).2.1

theorem field_slot {r : OP.Record} (e : OP.lookup [r] r.name f = some (s,t)) :
    0 < s ∧ s-1 < r.fields.length ∧
      ∃ field, r.fields[s-1]? = some field ∧ field.name = f := by
  have recOk : OP.record [r] r.name = some r := by simp [OP.record,OP.unique]
  simp only [OP.lookup,recOk,bind,Option.bind_eq_some_iff,pure,Option.some.injEq,
    Prod.mk.injEq] at e
  obtain ⟨_,rfl,⟨d,j⟩,h,rfl,rfl⟩ := e
  obtain ⟨mem,test⟩ := unique_mem h
  obtain ⟨_,hj,ed⟩ := List.mem_zipIdx mem
  simp at hj ed test
  exact ⟨by omega,by omega,d,List.getElem?_eq_some_iff.mpr ⟨hj,ed.symm⟩,test⟩

theorem copied (ok : MO.copyOK u = true) (present : u.call.tmp.isEmpty = false)
    (hf : OP.lookup [u.recd] u.recd.name f = some (s,t)) (w : World) :
    initSlot u w (s-1) = some (w.heap (w.addr 0) (s-1)) := by
  obtain ⟨_,hs,d,hd,hn⟩ := field_slot hf
  simp only [MO.copyOK,present,Bool.false_eq_true,↓reduceIte,Bool.and_eq_true,
    beq_iff_eq,List.all_eq_true] at ok
  have len := ok.1.2
  have hc : s-1 < u.call.copies.length := len.symm ▸ hs
  have hz : s-1 < (u.call.copies.zip u.recd.fields).length := by
    rw [List.length_zip]; omega
  have hz' := ok.2 _ (List.getElem_mem hz)
  rw [List.getElem_zip] at hz'
  obtain ⟨_,hsrc,hbase⟩ := show _ ∧ _ ∧ _ from ⟨hz'.1.1,hz'.1.2,hz'.2⟩
  have src : u.call.copies[s-1].src = f :=
    hsrc.trans ((List.getElem?_eq_some_iff.mp hd).choose_spec ▸ hn)
  cases he : u.caller.ps.head? with
  | none => simp [he] at hbase
  | some p =>
    have base : u.call.copies[s-1].base = p.name := by simpa [he] using hbase
    simp [guard,initSlot,List.getElem?_eq_getElem hc,he,base,src,hf]

theorem map_at {j : Nat} {xs : List α} {f : α → Option β} (h : xs.mapM f = some ys)
    (e : ys[j]? = some y) : ∃ x, xs[j]? = some x ∧ f x = some y := by
  induction xs generalizing j ys with
  | nil => simp at h; subst ys; simp at e
  | cons x xs ih =>
    simp only [List.mapM_cons,bind,Option.bind_eq_some_iff,pure,Option.some.injEq] at h
    obtain ⟨v,hv,z,hz,rfl⟩ := h
    cases j with
    | zero => simp at e; subst v; exact ⟨x,rfl,hv⟩
    | succ i => exact ih hz e

def locate (w : World) (k : Nat) : Obj :=
  if k = 0 then .frame else .external (w.addr (k-1))

theorem binding (ok : Ready u bs) (hi : indexOf u.callee.ps n = some i)
    (hk : bs[i]? = some k) (w : World) :
    object u w n = some (locate w k) ∧
    (k = 0 → u.call.tmp.isEmpty = false) ∧ k-1 < u.caller.ps.length := by
  obtain ⟨a,ha,hb⟩ := map_at ok.args hk
  simp [object,hi,ha]
  unfold bindArg at hb
  split at hb
  · rename_i ref
    simp only [bind,Option.bind_eq_some_iff,pure,Option.some.injEq] at hb
    obtain ⟨_,hh,rfl⟩ := hb
    simp [guard] at hh
    obtain ⟨ht,hn⟩ := hh
    refine ⟨by simp [guard,actual,ref,ht,hn,locate],by simpa using ht,?_⟩
    exact ok.nonempty
  · rename_i ref
    simp only [bind,Option.bind_eq_some_iff,pure,Option.some.injEq] at hb
    obtain ⟨j,hj,rfl⟩ := hb
    exact ⟨by simp [actual,ref,hj,locate],by simp,index_bound hj⟩
end Objects
