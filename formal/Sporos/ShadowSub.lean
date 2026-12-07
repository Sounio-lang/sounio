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

set_option maxHeartbeats 4000000 in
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
    (try simp only [Option.ite_none_right_eq_some, Option.some.injEq, Prod.mk.injEq, PR.ok.injEq] at *) <;>
    (repeat' (obtain ⟨_, _⟩ := ‹_ ∧ _›)) <;>
    (try subst_vars) <;>
    simp_all [PSub, tag, mem_foldr_app, mem_foldr_app2, SubOut, SubP] <;>
    (repeat' (obtain ⟨_, _⟩ := ‹_ ∧ _›)) <;>
    (try subst_vars) <;>
    (try simp_all [PSub, tag, mem_foldr_app, mem_foldr_app2, SubOut, SubP]) <;>
    first
      | grind
      | exact tabSub_tput htab (by assumption) (by simp only [PSub]; grind)
      | exact tabSub_tnew htab
      | exact subOut_append (subOut_reverse (subOut_map (fun _ => by simp only [PSub]; grind) _)) hvo
      | (refine ⟨?_, ?_⟩ <;> grind)
      | (refine ⟨?_, ?_, ?_⟩ <;>
          first
            | exact hvt
            | exact hvo
            | grind
            | (intro x y hy; split at hy <;> (try split) <;> simp_all <;> grind))
      | (intro x y hy; split at hy <;> (try split) <;> simp_all <;> grind)

/-! ### One step -/

theorem psub_o {pc : Prov} {o : Origin} : PSub ([] ++ [o]) (pc ++ [o]) := by
  intro x hx; simp at hx ⊢; exact Or.inr hx

theorem psub_tag {q p pc : Prov} {o : Origin} (h : PSub q p) : PSub (q ++ [] ++ [o]) (p ++ pc ++ [o]) := by
  intro x hx; simp only [List.append_nil, List.mem_append, List.mem_singleton] at hx ⊢
  rcases hx with hx | hx
  · exact Or.inl (Or.inl (h x hx))
  · exact Or.inr hx

theorem dsub_close {X Y : St} {f fV g g' : Frame} {rest : List Frame} {ls : List (List Prov)}
    (hX : X.rs = f :: rest) (hY : Y.rs = fV :: viewFrames rest ls)
    (hls : ls.map List.length = rest.map (fun f => f.locs.length))
    (hloc : SubP (g'.locs.map Val.p) g.locs) (hrest : SubLocs ls rest)
    (hd : SubP (Y.ds.map Val.p) X.ds) (ha : SubP (Y.aux.map Val.p) X.aux)
    (hm : ∀ x, PSub (Y.mem x).p (X.mem x).p) (ht : TabSub X.tabs (tabShadow Y.tabs))
    (ho : SubOut (Y.out.map Prod.snd) X.out) : DSub (X.setTop g) (shadowOf (Y.setTop g')) := by
  simp only [St.setTop, hX, hY]
  refine ⟨hd, ha, ?_, hm, ht, ho⟩
  simp only [shadowOf, List.map_cons, viewFrames_locs hls]
  exact ⟨hloc, hrest⟩

theorem step_sub {pr : Prog} {ph : Phys} {s s' v : St} {sh : Shadow} (hS : Shape s sh) (hD : DSub s sh)
    (hst : step pr ph s = .next s') (hv : step pr (physD ph s) (view s sh) = .next v) :
    DSub s' (shadowOf v) := by
  obtain ⟨ds0, aux0, rs0, mem0, msize0, hp0, tabs0, inp0, ipos0, out0, pc0, step0⟩ := s
  obtain ⟨sds, saux, slocs, smem, stabs, sout⟩ := sh
  obtain ⟨hds, hax, hlocs, hout⟩ := hS
  obtain ⟨hDd, hDa, hDl, hDm, hDt, hDo⟩ := hD
  dsimp only at hds hax hlocs hout hDd hDa hDl hDm hDt hDo
  have hvt := tabSub_view (sh := ⟨sds, saux, slocs, smem, stabs, sout⟩) hDt
  have hvo : SubOut ((viewOut out0 sout).map Prod.snd) out0 := by rw [viewOut_snd hout]; exact hDo
  have hds0 : SubP ((zipP ds0 sds).map Val.p) ds0 := by rw [zipP_p hds]; exact hDd
  have hax0 : SubP ((zipP aux0 saux).map Val.p) aux0 := by rw [zipP_p hax]; exact hDa
  rcases rs0 with _ | ⟨f, rest⟩
  · unfold step at hst; dsimp only at hst; cases hst
  rcases slocs with _ | ⟨l, ls⟩
  · simp at hlocs
  simp only [List.map_cons, List.cons.injEq] at hlocs
  obtain ⟨hl1, hls⟩ := hlocs
  obtain ⟨hDl1, hDls⟩ := hDl
  have hloc0 : SubP ((zipP f.locs l).map Val.p) f.locs := by rw [zipP_p hl1]; exact hDl1
  unfold step at hst hv
  unfold view at hv
  dsimp only [viewFrames] at hst hv
  cases hf : fetch pr f.word f.pc with
  | none => rw [hf] at hst; cases hst
  | some ins =>
    rw [hf] at hst hv
    dsimp only at hst hv
    cases ins with
    | prim p =>
      dsimp only at hst hv
      split at hst
      · cases hst
      · rename_i hk
        split at hst
        · rename_i res s2 he
          injection hst with hst; subst hst
          split at hv
          · cases hv
          · split at hv
            · rename_i res' s2' he'
              injection hv with hv; subst hv
              have hlen : (ds0.take p.eff.1).length = p.eff.1 := by simp; omega
              have hlen' : ((zipP ds0 sds).take p.eff.1).length = p.eff.1 := by
                rw [List.length_take, zipP_length hds]; omega
              obtain ⟨hres, hrs2, hax2, _⟩ := execPrim_ok hlen he
              obtain ⟨hres', hrs3, hax3, _⟩ := execPrim_ok hlen' he'
              obtain ⟨hr, hm, ht, ho⟩ := execPrim_sub (sh := ⟨sds, saux, l :: ls, smem, stabs, sout⟩) he he' rfl
                (zipP_take _ _ _) rfl hlen (subP_take _ hDd) hout hDm hDt hDo
              refine dsub_close (f := f) (rest := rest) (by rw [hrs2]) (by rw [hrs3]) hls hloc0 hDls ?_ ?_ hm ht ho
              · show SubP ((res' ++ (zipP ds0 sds).drop p.eff.1).map Val.p) (res ++ ds0.drop p.eff.1)
                rw [List.map_append, zipP_drop, zipP_p (by simp [hds])]
                exact subP_append hr (subP_drop _ hDd)
              · rw [hax2, hax3]; exact hax0
            · cases hv
            · cases hv
        · cases hst
        · cases hst
    | lit n =>
      dsimp only at hst hv
      injection hst with hst; injection hv with hv; subst hst hv
      exact dsub_close rfl rfl hls hloc0 hDls ⟨psub_o, hds0⟩ hax0 hDm hvt hvo
    | str i =>
      dsimp only at hst hv
      cases hd : pr.data[i]? with
      | none => rw [hd] at hst; cases hst
      | some d =>
        rw [hd] at hst hv; dsimp only at hst hv
        injection hst with hst; injection hv with hv; subst hst hv
        exact dsub_close rfl rfl hls hloc0 hDls ⟨psub_o, psub_o, hds0⟩ hax0 hDm hvt hvo
    | pick n =>
      dsimp only at hst hv
      cases hx : ds0[n]? with
      | none => rw [hx] at hst; cases hst
      | some x =>
        rw [hx] at hst
        obtain ⟨q, hq⟩ := zipP_get hx hds
        rw [hq] at hv; dsimp only at hst hv
        injection hst with hst; injection hv with hv; subst hst hv
        exact dsub_close rfl rfl hls hloc0 hDls ⟨psub_tag (subP_get hDd hx hq), hds0⟩ hax0 hDm hvt hvo
    | tor =>
      dsimp only at hst hv
      cases ds0 with
      | nil => dsimp only at hst; cases hst
      | cons x r =>
        cases sds with
        | nil => simp at hds
        | cons q qr =>
          simp only [List.length_cons, Nat.add_right_cancel_iff] at hds
          dsimp only [zipP] at hst hv
          injection hst with hst; injection hv with hv; subst hst hv
          exact dsub_close rfl rfl hls hloc0 hDls (by rw [zipP_p hds]; exact hDd.2)
            ⟨psub_tag hDd.1, hax0⟩ hDm hvt hvo
    | fromr =>
      dsimp only at hst hv
      cases aux0 with
      | nil => dsimp only at hst; cases hst
      | cons x r =>
        cases saux with
        | nil => simp at hax
        | cons q qr =>
          simp only [List.length_cons, Nat.add_right_cancel_iff] at hax
          dsimp only [zipP] at hst hv
          injection hst with hst; injection hv with hv; subst hst hv
          exact dsub_close rfl rfl hls hloc0 hDls ⟨psub_tag hDa.1, hds0⟩
            (by rw [zipP_p hax]; exact hDa.2) hDm hvt hvo
    | rfetch =>
      dsimp only at hst hv
      cases aux0 with
      | nil => dsimp only at hst; cases hst
      | cons x r =>
        cases saux with
        | nil => simp at hax
        | cons q qr =>
          simp only [List.length_cons, Nat.add_right_cancel_iff] at hax
          dsimp only [zipP] at hst hv
          injection hst with hst; injection hv with hv; subst hst hv
          exact dsub_close rfl rfl hls hloc0 hDls ⟨psub_tag hDa.1, hds0⟩
            ⟨hDa.1, by rw [zipP_p hax]; exact hDa.2⟩ hDm hvt hvo
    | locget i =>
      dsimp only at hst hv
      cases hx : f.locs[i]? with
      | none => rw [hx] at hst; cases hst
      | some x =>
        rw [hx] at hst
        obtain ⟨q, hq⟩ := zipP_get hx hl1
        rw [hq] at hv; dsimp only at hst hv
        injection hst with hst; injection hv with hv; subst hst hv
        exact dsub_close rfl rfl hls hloc0 hDls ⟨psub_tag (subP_get hDl1 hx hq), hds0⟩ hax0 hDm hvt hvo
    | locset i =>
      dsimp only at hst hv
      cases ds0 with
      | nil => dsimp only at hst; cases hst
      | cons x r =>
        cases sds with
        | nil => simp at hds
        | cons q qr =>
          simp only [List.length_cons, Nat.add_right_cancel_iff] at hds
          dsimp only [zipP] at hst hv
          split at hst
          · rename_i hi
            injection hst with hst; subst hst
            split at hv
            · injection hv with hv; subst hv
              refine dsub_close rfl rfl hls ?_ hDls (by rw [zipP_p hds]; exact hDd.2) hax0 hDm hvt hvo
              show SubP (((zipP f.locs l).set i _).map Val.p) (f.locs.set i _)
              rw [List.map_set, zipP_p hl1]
              exact subP_set i hDl1 (psub_tag hDd.1)
            · cases hv
          · cases hst
    | jmp t =>
      dsimp only at hst hv
      injection hst with hst; injection hv with hv; subst hst hv
      exact dsub_close rfl rfl hls hloc0 hDls hds0 hax0 hDm hvt hvo
    | jz t =>
      dsimp only at hst hv
      cases ds0 with
      | nil => dsimp only at hst; cases hst
      | cons c r =>
        cases sds with
        | nil => simp at hds
        | cons q qr =>
          simp only [List.length_cons, Nat.add_right_cancel_iff] at hds
          dsimp only [zipP] at hst hv
          injection hst with hst; injection hv with hv; subst hst hv
          exact dsub_close rfl rfl hls hloc0 hDls (by rw [zipP_p hds]; exact hDd.2) hax0 hDm hvt hvo
    | jnz t =>
      dsimp only at hst hv
      cases ds0 with
      | nil => dsimp only at hst; cases hst
      | cons c r =>
        cases sds with
        | nil => simp at hds
        | cons q qr =>
          simp only [List.length_cons, Nat.add_right_cancel_iff] at hds
          dsimp only [zipP] at hst hv
          injection hst with hst; injection hv with hv; subst hst hv
          exact dsub_close rfl rfl hls hloc0 hDls (by rw [zipP_p hds]; exact hDd.2) hax0 hDm hvt hvo
    | call w =>
      dsimp only at hst hv
      cases hw : pr.words[w]? with
      | none => rw [hw] at hst; cases hst
      | some wd =>
        rw [hw] at hst hv; dsimp only at hst hv
        split at hst
        · cases hst
        · injection hst with hst; subst hst
          split at hv
          · cases hv
          · injection hv with hv; subst hv
            refine ⟨hds0, hax0, ?_, hDm, hvt, hvo⟩
            simp only [shadowOf, List.map_cons, viewFrames_locs hls, List.map_replicate]
            exact ⟨subP_replicate psub_o _, hloc0, hDls⟩
    | ret =>
      dsimp only at hst hv
      cases rest with
      | nil => dsimp only at hst; cases hst
      | cons g r' =>
        cases ls with
        | nil => simp at hls
        | cons l' ls' =>
          dsimp only [viewFrames] at hst hv
          injection hst with hst; injection hv with hv; subst hst hv
          refine ⟨hds0, hax0, ?_, hDm, hvt, hvo⟩
          show SubLocs ((viewFrames (g :: r') (l' :: ls')).map fun f => f.locs.map Val.p) (g :: r')
          rw [viewFrames_locs hls]; exact hDls

/-- **d ⊆ p, every step.** -/
theorem dsub_stepL {pr : Prog} {ph : Phys} {s s' : St} {sh sh' : Shadow} (hS : Shape s sh) (hD : DSub s sh)
    (h : stepL pr ph s sh = .next s' sh') : DSub s' sh' := by
  obtain ⟨hst, rfl⟩ := stepL_next h
  obtain ⟨v, hv, _, hd⟩ := dStep_eq hS hst
  rw [hd]; exact step_sub hS hD hst hv

theorem lineage_sub_provenance (pr : Prog) (ph : Phys) (msize : Nat) (inp : List Nat) (n : Nat)
    (s : St) (sh : Shadow) (h : runL pr ph n (init pr msize inp) (shInit pr msize inp) = .next s sh) :
    Shape s sh ∧ DSub s sh := by
  have key : ∀ n (a : St) (ash : Shadow), Shape a ash → DSub a ash → runL pr ph n a ash = .next s sh →
      Shape s sh ∧ DSub s sh := by
    intro n
    induction n with
    | zero =>
      intro a ash hS hD h
      simp only [runL] at h; injection h with h1 h2; subst h1 h2; exact ⟨hS, hD⟩
    | succ n ih =>
      intro a ash hS hD h
      simp only [runL] at h
      cases hs : stepL pr ph a ash with
      | next t th => rw [hs] at h; exact ih t th (shape_stepL hS hs) (dsub_stepL hS hD hs) h
      | halt c o d => rw [hs] at h; cases h
      | fail e => rw [hs] at h; cases h
  exact key n _ _ (shape_shadowOf _) (dsub_self _) h

/-- Per slot, on the data stack: every origin of a slot's lineage is an origin of
its provenance. -/
theorem lineage_sub_provenance_ds (pr : Prog) (ph : Phys) (msize : Nat) (inp : List Nat) (n : Nat)
    (s : St) (sh : Shadow) (h : runL pr ph n (init pr msize inp) (shInit pr msize inp) = .next s sh)
    (i : Nat) (d : Prov) (v : Val) (hd : sh.ds[i]? = some d) (hv : s.ds[i]? = some v) : ∀ x ∈ d, x ∈ v.p := by
  have hD := (lineage_sub_provenance pr ph msize inp n s sh h).2.1
  have gen : ∀ {ds : List Prov} {vs : List Val} {i : Nat} {d : Prov} {v : Val}, SubP ds vs →
      ds[i]? = some d → vs[i]? = some v → PSub d v.p := by
    intro ds vs i d v hs h1 h2
    induction ds generalizing vs i with
    | nil => simp at h1
    | cons d0 ds ih =>
      cases vs with
      | nil => exact hs.elim
      | cons v0 vs =>
        cases i with
        | zero => simp at h1 h2; subst h1 h2; exact hs.1
        | succ i => simp at h1 h2; exact ih hs.2 h1 h2
  exact gen hD hd hv

#print axioms step_sub
#print axioms dsub_stepL
#print axioms lineage_sub_provenance
#print axioms lineage_sub_provenance_ds

#print axioms execPrim_sub
#print axioms tabSub_tput
#print axioms dsub_self

end Sporos.Shadow
