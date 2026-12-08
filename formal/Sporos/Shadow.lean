/-
N-21 v3, step 4: data lineage as a SHADOW STATE beside the unchanged machine.

`StL := St × Shadow`. `stepL pr ph s sh` is `step pr ph s` on its first
component and `dStep pr ph s sh` on the second; an error carries no shadow, a
halt carries the shadow of its output. Nothing in `Core`, `Step`, `Labels`,
`LabelsSound` is touched; `Val`, `v.p`, `St.pc` are kept.

The shadow is indexed by the addresses `step` reads:
* `mem : Nat → Prov` — one provenance per byte address (`St.st` writes `n`
  bytes with one provenance);
* `tabs : Nat → Nat → Prov` — by (table, key); `tput` conses and `tfind` returns
  the first match, so the last write wins; `tnew` starts an empty row;
* `ds`, `aux : List Prov` (same length as the stacks), `locs : List (List Prov)`
  (one per frame, as many as its locals), `out : List Prov` (one per byte).

`dStep` is not a second interpreter: it runs the unchanged `Sporos.step` on the
*view* of `(s, sh)` — `s` with every provenance replaced by its shadow and the
context label emptied — and reads the shadow back. So the lineage of a result
is the lineage of its operands followed by `[o]`, the instruction's own origin
(`q = ops ++ pc ++ [o]` with `pc = []`), and `s.pc` never enters. The words of
the next state come only from `step pr ph s`: a `provget` that would read a
lineage instead of a provenance happens only inside the view, whose words are
discarded, and the view is re-projected from the real state at every step.
-/
import Sporos.LabelsSoundGen

namespace Sporos.Shadow

open Sporos Sporos.Labels

structure Shadow where
  ds   : List Prov
  aux  : List Prov
  locs : List (List Prov)
  mem  : Nat → Prov
  tabs : Nat → Nat → Prov
  out  : List Prov

/-- Words of the first list, provenances of the second. -/
def zipP : List Val → List Prov → List Val
  | v :: vs, q :: qs => ⟨v.w, q⟩ :: zipP vs qs
  | _, _ => []

def viewFrames : List Frame → List (List Prov) → List Frame
  | f :: fs, l :: ls => { f with locs := zipP f.locs l } :: viewFrames fs ls
  | _, _ => []

def viewRow (sh : Shadow) (i : Nat) (row : List (Nat × Val)) : List (Nat × Val) :=
  row.map fun kv => (kv.1, ⟨kv.2.w, sh.tabs i kv.1⟩)

def viewOut : List (Nat × Prov) → List Prov → List (Nat × Prov)
  | b :: bs, q :: qs => (b.1, q) :: viewOut bs qs
  | _, _ => []

/-- The real state seen through the shadow: same words, lineage for provenance,
empty context label. -/
def view (s : St) (sh : Shadow) : St :=
  { s with ds := zipP s.ds sh.ds, aux := zipP s.aux sh.aux, rs := viewFrames s.rs sh.locs,
           mem := fun x => ⟨(s.mem x).w, sh.mem x⟩, tabs := s.tabs.mapIdx (viewRow sh),
           out := viewOut s.out sh.out, pc := [] }

/-- Table shadow read back from a list of tables: the provenance `tfind` finds. -/
def tabShadow (tabs : List (List (Nat × Val))) (t k : Nat) : Prov :=
  match tabs[t]? with
  | some row =>
    match tfind row k with
    | some v => v.p
    | none => []
  | none => []

def shadowOf (s : St) : Shadow where
  ds := s.ds.map Val.p
  aux := s.aux.map Val.p
  locs := s.rs.map fun f => f.locs.map Val.p
  mem := fun x => (s.mem x).p
  tabs := tabShadow s.tabs
  out := s.out.map Prod.snd

def wsum (l : List Val) : Nat := l.foldr (fun v a => v.w + a) 0

/-- The physical world of the view: as `ph`, except that `conf` cannot refuse a
`demand` whose threshold is on the data stack (the real run decides `demand`). -/
def physD (ph : Phys) (s : St) : Phys := { ph with conf := fun _ => wsum s.ds }

def dStep (pr : Prog) (ph : Phys) (s : St) (sh : Shadow) : Shadow :=
  match step pr (physD ph s) (view s sh) with
  | .next v => shadowOf v
  | _ => sh

inductive ResL where
  | next (s : St) (sh : Shadow)
  | halt (code : Nat) (out : List (Nat × Prov)) (dout : List Prov)
  | fail (e : Err)

def stepL (pr : Prog) (ph : Phys) (s : St) (sh : Shadow) : ResL :=
  match step pr ph s with
  | .next s' => .next s' (dStep pr ph s sh)
  | .halt c o => .halt c o sh.out
  | .fail e => .fail e

def ResL.erase : ResL → Res
  | .next s _ => .next s
  | .halt c o _ => .halt c o
  | .fail e => .fail e

def runL (pr : Prog) (ph : Phys) : Nat → St → Shadow → ResL
  | 0, s, sh => .next s sh
  | n + 1, s, sh =>
    match stepL pr ph s sh with
    | .next t th => runL pr ph n t th
    | r => r

/-- The shadow of the initial state: every provenance there is empty. -/
def shInit (pr : Prog) (msize : Nat) (inp : List Nat) : Shadow := shadowOf (init pr msize inp)

/-! ### Simulation (P1): erasing the shadow gives back the machine -/

theorem stepL_erase (pr : Prog) (ph : Phys) (s : St) (sh : Shadow) :
    (stepL pr ph s sh).erase = step pr ph s := by
  unfold stepL; cases step pr ph s <;> rfl

theorem runL_erase (pr : Prog) (ph : Phys) :
    ∀ (n : Nat) (s : St) (sh : Shadow), (runL pr ph n s sh).erase = run pr ph n s := by
  intro n
  induction n with
  | zero => intro s sh; rfl
  | succ n ih =>
    intro s sh
    simp only [runL, run]
    unfold stepL
    cases step pr ph s with
    | next t => exact ih t _
    | halt c o => rfl
    | fail e => rfl

/-- First projection, stated on `next`: a lifted step that continues is a step. -/
theorem stepL_next {pr : Prog} {ph : Phys} {s s' : St} {sh sh' : Shadow}
    (h : stepL pr ph s sh = .next s' sh') : step pr ph s = .next s' ∧ sh' = dStep pr ph s sh := by
  unfold stepL at h
  cases hs : step pr ph s with
  | next t => rw [hs] at h; injection h with h1 h2; subst h1; exact ⟨rfl, h2.symm⟩
  | halt c o => rw [hs] at h; cases h
  | fail e => rw [hs] at h; cases h

/-! ### Tables (smoke test of the construction) -/

/-- Looking a key up in a row of the view finds the same entry, with the
table shadow as its provenance. -/
theorem tfind_view (sh : Shadow) (i : Nat) (row : List (Nat × Val)) (k : Nat) :
    tfind (viewRow sh i row) k = (tfind row k).map fun v => ⟨v.w, sh.tabs i k⟩ := by
  induction row with
  | nil => rfl
  | cons kv row ih =>
    obtain ⟨k', v⟩ := kv
    simp only [viewRow, List.map_cons, tfind] at ih ⊢
    by_cases h : k' = k
    · subst h; simp
    · simp [h, ih]

/-- After `tput` writes `(k, v)` into row `t`, the table shadow at `(t, x)` is the
provenance of `v` when `x = k` (last write wins), and unchanged otherwise. -/
theorem tabShadow_tput (tabs : List (List (Nat × Val))) (t k x : Nat) (v : Val)
    (row : List (Nat × Val)) (hr : tabs[t]? = some row) :
    tabShadow (tabs.set t ((k, v) :: row)) t x = if k = x then v.p else tabShadow tabs t x := by
  have ht : t < tabs.length := (List.getElem?_eq_some_iff.mp hr).1
  by_cases h : k = x
  · simp [tabShadow, List.getElem?_set_self ht, tfind, h]
  · simp [tabShadow, List.getElem?_set_self ht, hr, tfind, h]

/-- Other rows are untouched by a `tput`. -/
theorem tabShadow_tput_other (tabs : List (List (Nat × Val))) (t t' k x : Nat) (e : List (Nat × Val))
    (hne : t ≠ t') : tabShadow (tabs.set t e) t' x = tabShadow tabs t' x := by
  simp [tabShadow, List.getElem?_set, hne]

/-- `tnew` appends an empty row: its shadow is empty. -/
theorem tabShadow_tnew (tabs : List (List (Nat × Val))) (x : Nat) :
    tabShadow (tabs ++ [[]]) tabs.length x = [] := by
  simp [tabShadow, tfind]

/-! ### Shape (lengths only) -/

def Shape (s : St) (sh : Shadow) : Prop :=
  sh.ds.length = s.ds.length ∧ sh.aux.length = s.aux.length ∧
    sh.locs.map List.length = s.rs.map (fun f => f.locs.length) ∧ sh.out.length = s.out.length

theorem shape_shadowOf (s : St) : Shape s (shadowOf s) := by
  simp [Shape, shadowOf, Function.comp_def]

theorem zipP_length {a : List Val} {b : List Prov} (h : b.length = a.length) : (zipP a b).length = a.length := by
  induction a generalizing b with
  | nil => cases b <;> rfl
  | cons v a ih =>
    cases b with
    | nil => simp at h
    | cons q b => simp only [zipP, List.length_cons]; rw [ih (by simpa using h)]

theorem zipP_map {a : List Val} {b : List Val} (h : b.length = a.length) :
    (zipP a (b.map Val.p)).map Val.p = b.map Val.p := by
  induction a generalizing b with
  | nil => cases b with
    | nil => rfl
    | cons _ _ => simp at h
  | cons v a ih =>
    cases b with
    | nil => simp at h
    | cons q b => simp only [List.map_cons, zipP]; rw [ih (by simpa using h)]

theorem zipP_self (a : List Val) : zipP a (a.map Val.p) = a := by
  induction a with
  | nil => rfl
  | cons v a ih => simp only [List.map_cons, zipP]; rw [ih]

theorem viewOut_length {a : List (Nat × Prov)} {b : List Prov} (h : b.length = a.length) :
    (viewOut a b).length = a.length := by
  induction a generalizing b with
  | nil => cases b <;> rfl
  | cons v a ih =>
    cases b with
    | nil => simp at h
    | cons q b => simp only [viewOut, List.length_cons]; rw [ih (by simpa using h)]

#print axioms stepL_erase
#print axioms runL_erase
#print axioms stepL_next
#print axioms tfind_view
#print axioms tabShadow_tput
#print axioms tabShadow_tput_other
#print axioms tabShadow_tnew
#print axioms shape_shadowOf
#print axioms zipP_map

end Sporos.Shadow
