/-
N-21 v3, step 6: the lineage is contained in the provenance, slot by slot, at
every step (`lineage_sub_provenance`). Data stack, auxiliary stack, the locals
of every frame, every memory byte, every table entry `tfind` can return, every
output byte.
-/
import Sporos.ShadowLabels

namespace Sporos.Shadow

open Sporos Sporos.Labels

def PSub (a b : Prov) : Prop := ∀ x, x ∈ a → x ∈ b

def SubP : List Prov → List Val → Prop
  | [], [] => True
  | d :: ds, v :: vs => PSub d v.p ∧ SubP ds vs
  | _, _ => False

def SubLocs : List (List Prov) → List Frame → Prop
  | [], [] => True
  | l :: ls, f :: fs => SubP l f.locs ∧ SubLocs ls fs
  | _, _ => False

def SubOut : List Prov → List (Nat × Prov) → Prop
  | [], [] => True
  | d :: ds, b :: bs => PSub d b.2 ∧ SubOut ds bs
  | _, _ => False

def TabSub (tabs : List (List (Nat × Val))) (sht : Nat → Nat → Prov) : Prop :=
  ∀ t k row v, tabs[t]? = some row → tfind row k = some v → PSub (sht t k) v.p

/-- **d ⊆ p**, for every slot the machine has. -/
def DSub (s : St) (sh : Shadow) : Prop :=
  SubP sh.ds s.ds ∧ SubP sh.aux s.aux ∧ SubLocs sh.locs s.rs ∧ (∀ x, PSub (sh.mem x) (s.mem x).p) ∧
    TabSub s.tabs sh.tabs ∧ SubOut sh.out s.out

/-! ### Lists -/

theorem zipP_p : ∀ {a : List Val} {b : List Prov}, b.length = a.length → (zipP a b).map Val.p = b
  | [], [], _ => rfl
  | [], _ :: _, h => by simp at h
  | _ :: _, [], h => by simp at h
  | _ :: a, q :: b, h => by
    simp only [zipP, List.map_cons]; rw [zipP_p (by simpa using h)]

theorem viewFrames_locs : ∀ {rs : List Frame} {ls : List (List Prov)},
    ls.map List.length = rs.map (fun f => f.locs.length) →
    (viewFrames rs ls).map (fun f => f.locs.map Val.p) = ls
  | [], [], _ => rfl
  | [], _ :: _, h => by simp at h
  | _ :: _, [], h => by simp at h
  | f :: rs, l :: ls, h => by
    simp only [List.map_cons, List.cons.injEq] at h
    simp only [viewFrames, List.map_cons]
    rw [zipP_p h.1, viewFrames_locs h.2]

theorem viewOut_snd : ∀ {a : List (Nat × Prov)} {b : List Prov}, b.length = a.length →
    (viewOut a b).map Prod.snd = b
  | [], [], _ => rfl
  | [], _ :: _, h => by simp at h
  | _ :: _, [], h => by simp at h
  | _ :: a, q :: b, h => by
    simp only [viewOut, List.map_cons]; rw [viewOut_snd (by simpa using h)]

theorem subP_get : ∀ {b : List Prov} {a : List Val} {n : Nat} {v v' : Val}, SubP b a → a[n]? = some v →
    (zipP a b)[n]? = some v' → PSub v'.p v.p
  | [], [], _, _, _, _, h, _ => by simp at h
  | [], _ :: _, _, _, _, h, _, _ => h.elim
  | _ :: _, [], _, _, _, h, _, _ => h.elim
  | q :: b, x :: a, 0, v, v', h, h1, h2 => by
    simp [zipP] at h1 h2; subst h1; subst h2; exact h.1
  | q :: b, x :: a, n + 1, v, v', h, h1, h2 => by
    simp [zipP] at h1 h2; exact subP_get h.2 h1 h2

theorem subP_append : ∀ {d : List Prov} {v : List Val} {d' : List Prov} {v' : List Val},
    SubP d v → SubP d' v' → SubP (d ++ d') (v ++ v')
  | [], [], _, _, _, h => by simpa using h
  | [], _ :: _, _, _, h, _ => h.elim
  | _ :: _, [], _, _, h, _ => h.elim
  | _ :: d, _ :: v, _, _, h, h' => ⟨h.1, subP_append h.2 h'⟩

theorem subP_drop : ∀ {d : List Prov} {v : List Val} (k : Nat), SubP d v → SubP (d.drop k) (v.drop k)
  | [], [], k, _ => by cases k <;> exact trivial
  | [], _ :: _, _, h => h.elim
  | _ :: _, [], _, h => h.elim
  | _ :: _, _ :: _, 0, h => h
  | _ :: d, _ :: v, k + 1, h => subP_drop k h.2

theorem subP_take : ∀ {d : List Prov} {v : List Val} (k : Nat), SubP d v → SubP (d.take k) (v.take k)
  | [], [], k, _ => by cases k <;> exact trivial
  | [], _ :: _, _, h => h.elim
  | _ :: _, [], _, h => h.elim
  | _ :: _, _ :: _, 0, _ => trivial
  | _ :: d, _ :: v, k + 1, h => ⟨h.1, subP_take k h.2⟩

theorem subP_set : ∀ {d : List Prov} {v : List Val} (i : Nat) {q : Prov} {x : Val}, SubP d v → PSub q x.p →
    SubP (d.set i q) (v.set i x)
  | [], [], _, _, _, _, _ => trivial
  | [], _ :: _, _, _, _, h, _ => h.elim
  | _ :: _, [], _, _, _, h, _ => h.elim
  | _ :: _, _ :: _, 0, _, _, h, hq => ⟨hq, h.2⟩
  | _ :: d, _ :: v, i + 1, _, _, h, hq => ⟨h.1, subP_set i h.2 hq⟩

theorem subP_replicate {q : Prov} {x : Val} (hq : PSub q x.p) : ∀ n, SubP (List.replicate n q) (List.replicate n x)
  | 0 => trivial
  | n + 1 => ⟨hq, subP_replicate hq n⟩

theorem subP_self : ∀ (a : List Val), SubP (a.map Val.p) a
  | [] => trivial
  | _ :: a => ⟨fun _ h => h, subP_self a⟩

theorem subLocs_self : ∀ (rs : List Frame), SubLocs (rs.map fun f => f.locs.map Val.p) rs
  | [] => trivial
  | f :: rs => ⟨subP_self f.locs, subLocs_self rs⟩

theorem subOut_self : ∀ (a : List (Nat × Prov)), SubOut (a.map Prod.snd) a
  | [] => trivial
  | _ :: a => ⟨fun _ h => h, subOut_self a⟩

theorem subP_length : ∀ {d : List Prov} {v : List Val}, SubP d v → d.length = v.length
  | [], [], _ => rfl
  | [], _ :: _, h => h.elim
  | _ :: _, [], h => h.elim
  | _ :: _, _ :: _, h => by simp [subP_length h.2]

/-! ### Tables -/

theorem tabShadow_view (tabs : List (List (Nat × Val))) (sh : Shadow) (t k : Nat) :
    tabShadow (tabs.mapIdx (viewRow sh)) t k =
      match tabs[t]? with
      | some row => match tfind row k with
        | some _ => sh.tabs t k
        | none => []
      | none => [] := by
  simp only [tabShadow, List.getElem?_mapIdx]
  cases ht : tabs[t]? with
  | none => rfl
  | some row =>
    simp only [Option.map_some, tfind_view]
    cases tfind row k <;> rfl

theorem tabSub_view {tabs : List (List (Nat × Val))} {sh : Shadow} (h : TabSub tabs sh.tabs) :
    TabSub tabs (tabShadow (tabs.mapIdx (viewRow sh))) := by
  intro t k row v ht hf
  rw [tabShadow_view, ht]; simp only [hf]
  exact h t k row v ht hf

theorem tabSub_self (tabs : List (List (Nat × Val))) : TabSub tabs (tabShadow tabs) := by
  intro t k row v ht hf
  simp only [tabShadow, ht, hf]; exact fun _ h => h

theorem dsub_self (s : St) : DSub s (shadowOf s) :=
  ⟨subP_self _, subP_self _, subLocs_self _, fun _ _ h => h, tabSub_self _, subOut_self _⟩

/-! ### One primitive -/

theorem mem_foldr_app {f : Nat → Prov} {x : Origin} :
    ∀ (l : List Nat), x ∈ l.foldr (fun i acc => f i ++ acc) [] ↔ ∃ i ∈ l, x ∈ f i
  | [] => by simp
  | i :: l => by
    rw [List.foldr_cons, List.mem_append, mem_foldr_app l]
    constructor
    · rintro (h | ⟨j, hj, h⟩)
      · exact ⟨i, by simp, h⟩
      · exact ⟨j, by simp [hj], h⟩
    · rintro ⟨j, hj, h⟩
      rcases List.mem_cons.mp hj with rfl | hj
      · exact Or.inl h
      · exact Or.inr ⟨j, hj, h⟩

theorem mem_foldr_app2 {f g : Nat → Prov} {x : Origin} :
    ∀ (l : List Nat), x ∈ l.foldr (fun i acc => f i ++ (g i ++ acc)) [] ↔ ∃ i ∈ l, x ∈ f i ∨ x ∈ g i
  | [] => by simp
  | i :: l => by
    rw [List.foldr_cons, List.mem_append, List.mem_append, mem_foldr_app2 l]
    constructor
    · rintro (h | h | ⟨j, hj, h⟩)
      · exact ⟨i, by simp, Or.inl h⟩
      · exact ⟨i, by simp, Or.inr h⟩
      · exact ⟨j, by simp [hj], h⟩
    · rintro ⟨j, hj, h⟩
      rcases List.mem_cons.mp hj with rfl | hj
      · rcases h with h | h
        · exact Or.inl h
        · exact Or.inr (Or.inl h)
      · exact Or.inr (Or.inr ⟨j, hj, h⟩)

theorem subOut_append : ∀ {a : List Prov} {b : List (Nat × Prov)} {c : List Prov} {d : List (Nat × Prov)},
    SubOut a b → SubOut c d → SubOut (a ++ c) (b ++ d)
  | [], [], _, _, _, h => by simpa using h
  | [], _ :: _, _, _, h, _ => h.elim
  | _ :: _, [], _, _, h, _ => h.elim
  | _ :: _, _ :: _, _, _, h, h' => ⟨h.1, subOut_append h.2 h'⟩

theorem subOut_map {α : Type} {f : α → Prov} {g : α → Nat × Prov} (hfg : ∀ i, PSub (f i) (g i).2) :
    ∀ (l : List α), SubOut (l.map f) (l.map g)
  | [] => trivial
  | i :: l => ⟨hfg i, subOut_map hfg l⟩

theorem subOut_reverse : ∀ {a : List Prov} {b : List (Nat × Prov)}, SubOut a b → SubOut a.reverse b.reverse
  | [], [], _ => trivial
  | [], _ :: _, h => h.elim
  | _ :: _, [], h => h.elim
  | _ :: a, _ :: b, h => by
    simp only [List.reverse_cons]
    exact subOut_append (subOut_reverse h.2) ⟨h.1, trivial⟩

theorem tabSub_tput {tabs : List (List (Nat × Val))} {sh : Shadow} (h : TabSub tabs sh.tabs) {tb k : Nat}
    {v v' : Val} (hb : tb < tabs.length) (hv : PSub v'.p v.p) :
    TabSub (tabs.set tb ((k, v) :: tabs[tb]))
      (tabShadow ((tabs.mapIdx (viewRow sh)).set tb ((k, v') :: viewRow sh tb tabs[tb]))) := by
  intro t x row u ht hf
  have hb' : tb < (tabs.mapIdx (viewRow sh)).length := by simpa using hb
  by_cases e : t = tb
  · subst e
    rw [List.getElem?_set_self hb] at ht
    injection ht with ht; subst ht
    unfold tabShadow
    rw [List.getElem?_set_self hb']
    simp only [tfind] at hf ⊢
    by_cases ek : k = x
    · rw [if_pos ek] at hf ⊢; injection hf with hf; subst hf; exact hv
    · rw [if_neg ek] at hf ⊢
      rw [tfind_view, hf]
      exact h t x _ u (List.getElem?_eq_getElem hb) hf
  · rw [List.getElem?_set_ne (Ne.symm e)] at ht
    have := tabSub_view h t x row u ht hf
    unfold tabShadow at this ⊢
    rwa [List.getElem?_set_ne (Ne.symm e)]

theorem tabSub_tnew {tabs : List (List (Nat × Val))} {sh : Shadow} (h : TabSub tabs sh.tabs) :
    TabSub (tabs ++ [[]]) (tabShadow (tabs.mapIdx (viewRow sh) ++ [[]])) := by
  intro t x row u ht hf
  by_cases e : t < tabs.length
  · rw [List.getElem?_append_left e] at ht
    have := tabSub_view h t x row u ht hf
    simp only [tabShadow] at this ⊢
    rwa [List.getElem?_append_left (by simpa using e)]
  · rw [List.getElem?_append_right (by omega)] at ht
    cases hk : t - tabs.length with
    | zero => rw [hk] at ht; simp at ht; subst ht; simp [tfind] at hf
    | succ j => rw [hk] at ht; simp at ht

/-- A primitive that succeeds on both: the view's results and its writes are
contained in the real ones. -/
theorem execPrim_sub {ph ph' : Phys} {p : Prim} {args args' : List Val} {qs : List Prov} {s S' : St}
    {sh : Shadow} {o o' : Origin} {res res' : List Val} {s2 s2' : St}
    (h : execPrim ph p args s o = .ok res s2) (h' : execPrim ph' p args' S' o' = .ok res' s2')
    (hS' : S' = view s sh) (hargs : args' = zipP args qs) (ho : o' = o)
    (hl : args.length = p.eff.1) (hq : SubP qs args) (hout : sh.out.length = s.out.length)
    (hmem : ∀ x, PSub (sh.mem x) (s.mem x).p) (htab : TabSub s.tabs sh.tabs) (hso : SubOut sh.out s.out) :
    SubP (res'.map Val.p) res ∧ (∀ x, PSub (s2'.mem x).p (s2.mem x).p) ∧
      TabSub s2.tabs (tabShadow s2'.tabs) ∧ SubOut (s2'.out.map Prod.snd) s2.out := by
  subst hS' hargs ho
  have hvt := tabSub_view htab
  have hvo : SubOut ((viewOut s.out sh.out).map Prod.snd) s.out := by rw [viewOut_snd hout]; exact hso
  have htab' : ∀ t k (ht : t < s.tabs.length) v, tfind s.tabs[t] k = some v → PSub (sh.tabs t k) v.p :=
    fun t k ht v hf => htab t k _ v (List.getElem?_eq_getElem ht) hf
  cases p <;> simp only [Prim.eff] at hl <;>
    rcases args with _ | ⟨a, _ | ⟨b, _ | ⟨c, _ | ⟨d, _ | ⟨e, _⟩⟩⟩⟩⟩ <;> simp at hl <;>
    rcases qs with _ | ⟨qa, _ | ⟨qb, _ | ⟨qc, _ | ⟨qd, _ | ⟨qe, _⟩⟩⟩⟩⟩ <;> simp [SubP] at hq <;>
    simp only [zipP] at h' <;>
    simp only [execPrim, St.ld, St.st] at h h' <;>
    (try simp only [view, List.getElem_mapIdx, tfind_view] at h') <;>
    (repeat' split at h) <;> (try cases h) <;>
    (repeat' split at h') <;> (try cases h') <;>
    (try subst_vars) <;>
    simp_all [PSub, tag, mem_foldr_app, mem_foldr_app2, SubOut, SubP] <;>
    first
      | grind
      | exact tabSub_tput htab (by assumption) (by simp only [PSub]; grind)
      | exact tabSub_tnew htab
      | exact subOut_append (subOut_reverse (subOut_map (fun _ => by simp only [PSub]; grind) _)) hvo
      | (refine ⟨?_, ?_⟩ <;> grind)

#print axioms execPrim_sub
#print axioms tabSub_tput
#print axioms dsub_self

end Sporos.Shadow
