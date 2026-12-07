/-
N-21 v3, step 4 (continued): `step` on the view of `(s, sh)` follows `step` on
`s`. When the real machine continues, so does the view, onto a state with the
same frame skeleton and stack lengths (`Aligned`). This is what makes the
shadow well-formed (`shape_stepL`) and what lets `labels_sound` speak about the
lineage (`Sporos.ShadowLabels`).
-/
import Sporos.Shadow

namespace Sporos.Shadow

open Sporos Sporos.Labels

def key0 (f : Frame) : Nat × Nat × Nat × Nat × Nat := (f.word, f.pc, f.base, f.abase, f.locs.length)

/-- Same stack lengths, same frames (word, pc, bases, number of locals), same
number of output bytes. -/
def Aligned (s v : St) : Prop :=
  s.ds.length = v.ds.length ∧ s.aux.length = v.aux.length ∧ s.rs.map key0 = v.rs.map key0 ∧
    s.out.length = v.out.length

def okLen : PR → Option (Nat × Nat)
  | .ok res s => some (res.length, s.out.length)
  | _ => none

theorem view_ds (s : St) (sh : Shadow) : (view s sh).ds = zipP s.ds sh.ds := rfl
theorem view_aux (s : St) (sh : Shadow) : (view s sh).aux = zipP s.aux sh.aux := rfl

theorem viewFrames_key : ∀ {rs : List Frame} {ls : List (List Prov)},
    ls.map List.length = rs.map (fun f => f.locs.length) → (viewFrames rs ls).map key0 = rs.map key0
  | [], [], _ => rfl
  | [], _ :: _, h => by simp at h
  | _ :: _, [], h => by simp at h
  | f :: rs, l :: ls, h => by
    simp only [List.map_cons, List.cons.injEq] at h
    simp only [viewFrames, List.map_cons]
    rw [viewFrames_key h.2]
    simp only [key0, zipP_length h.1]

theorem zipP_get : ∀ {a : List Val} {b : List Prov} {n : Nat} {v : Val}, a[n]? = some v →
    b.length = a.length → ∃ q, (zipP a b)[n]? = some ⟨v.w, q⟩
  | [], _, _, _, h, _ => by simp at h
  | _ :: _, [], _, _, _, hl => by simp at hl
  | x :: a, q :: b, 0, v, h, _ => by
    simp at h; subst h; exact ⟨q, by simp [zipP]⟩
  | x :: a, q :: b, n + 1, v, h, hl => by
    simp at h hl
    obtain ⟨q', hq'⟩ := zipP_get h hl
    exact ⟨q', by simpa [zipP] using hq'⟩

theorem zipP_take : ∀ (a : List Val) (b : List Prov) (k : Nat),
    (zipP a b).take k = zipP (a.take k) (b.take k)
  | [], _, k => by cases k <;> rfl
  | _ :: _, [], k => by cases k <;> rfl
  | x :: a, q :: b, 0 => rfl
  | x :: a, q :: b, k + 1 => by simp only [zipP, List.take_succ_cons]; rw [zipP_take a b k]

theorem zipP_drop : ∀ (a : List Val) (b : List Prov) (k : Nat),
    (zipP a b).drop k = zipP (a.drop k) (b.drop k)
  | [], _, k => by cases k <;> rfl
  | _ :: _, [], k => by cases k <;> simp [zipP]
  | x :: a, q :: b, 0 => rfl
  | x :: a, q :: b, k + 1 => by simp only [zipP, List.drop_succ_cons]; rw [zipP_drop a b k]

theorem wsum_le : ∀ {l : List Val} {v : Val}, v ∈ l → v.w ≤ wsum l
  | [], _, h => by simp at h
  | x :: l, v, h => by
    simp only [wsum, List.foldr_cons] at *
    rcases List.mem_cons.mp h with e | e
    · subst e; omega
    · have := wsum_le (l := l) e; simp only [wsum] at this; omega

/-! ### One primitive -/

/-- A primitive that succeeds on the real state succeeds on the view, with as
many results and as many output bytes. -/
theorem execPrim_view {ph ph' : Phys} {p : Prim} {args : List Val} {qs : List Prov} {s : St}
    {sh : Shadow} {o : Origin} {res : List Val} {s2 : St}
    (hl : args.length = p.eff.1) (hq : qs.length = args.length) (hout : sh.out.length = s.out.length)
    (hconf : ∀ v ∈ args, ∀ q, v.w ≤ ph'.conf q)
    (h : execPrim ph p args s o = .ok res s2) :
    okLen (execPrim ph' p (zipP args qs) (view s sh) o) = some (res.length, s2.out.length) := by
  have hvo : (view s sh).out.length = s.out.length := viewOut_length hout
  cases p
  case demand =>
    simp only [Prim.eff] at hl
    rcases args with _ | ⟨th, _ | ⟨a, _ | ⟨_, _⟩⟩⟩ <;> simp at hl
    rcases qs with _ | ⟨qt, _ | ⟨qa, _ | ⟨_, _⟩⟩⟩ <;> simp at hq
    have ht : th.w ≤ ph'.conf qa := hconf th (by simp) qa
    simp only [execPrim] at h
    split at h
    · cases h
    · cases h
      simp only [zipP, execPrim]
      rw [if_neg (Nat.not_lt.mpr ht)]
      simp [okLen, hvo]
  all_goals clear hconf
  all_goals
    simp only [Prim.eff] at hl
    rcases args with _ | ⟨a, _ | ⟨b, _ | ⟨c, _ | ⟨d, _ | ⟨e, _⟩⟩⟩⟩⟩ <;> simp at hl <;>
    rcases qs with _ | ⟨qa, _ | ⟨qb, _ | ⟨qc, _ | ⟨qd, _ | ⟨qe, _⟩⟩⟩⟩⟩ <;> simp at hq <;>
    simp only [zipP] <;>
    simp only [execPrim] at h ⊢ <;> (repeat' split at h) <;> (try cases h) <;>
    simp_all [okLen, view, St.ld, St.st, tfind_view, List.getElem_mapIdx]

/-! ### One step -/

theorem aligned_setTop {X Y : St} {f fV g g' : Frame} {rest : List Frame} {ls : List (List Prov)}
    (hX : X.rs = f :: rest) (hY : Y.rs = fV :: viewFrames rest ls) (hk : key0 g = key0 g')
    (hls : ls.map List.length = rest.map (fun f => f.locs.length))
    (hd : X.ds.length = Y.ds.length) (ha : X.aux.length = Y.aux.length) (ho : X.out.length = Y.out.length) :
    Aligned (X.setTop g) (Y.setTop g') := by
  simp only [St.setTop, hX, hY]
  refine ⟨hd, ha, ?_, ho⟩
  simp only [List.map_cons, hk, viewFrames_key hls]

theorem view_step {pr : Prog} {ph : Phys} {s s' : St} {sh : Shadow} (hS : Shape s sh)
    (hst : step pr ph s = .next s') :
    ∃ v, step pr (physD ph s) (view s sh) = .next v ∧ Aligned s' v := by
  obtain ⟨hds, hax, hlocs, hout⟩ := hS
  have hvo : (view s sh).out.length = s.out.length := viewOut_length hout
  have hvd : (view s sh).ds.length = s.ds.length := zipP_length hds
  have hva : (view s sh).aux.length = s.aux.length := zipP_length hax
  unfold step at hst ⊢
  cases hrs : s.rs with
  | nil => rw [hrs] at hst; cases hst
  | cons f rest =>
    rw [hrs] at hst hlocs
    cases hl : sh.locs with
    | nil => rw [hl] at hlocs; simp at hlocs
    | cons l ls =>
      rw [hl] at hlocs
      simp only [List.map_cons, List.cons.injEq] at hlocs
      obtain ⟨hl1, hls⟩ := hlocs
      have hVrs : (view s sh).rs = { f with locs := zipP f.locs l } :: viewFrames rest ls := by
        show viewFrames s.rs sh.locs = _
        rw [hrs, hl]; rfl
      have hk1 : ∀ t, key0 { f with pc := t } = key0 { f with locs := zipP f.locs l, pc := t } := by
        intro t; simp [key0, zipP_length hl1]
      rw [hVrs]
      dsimp only at hst ⊢
      cases hf : fetch pr f.word f.pc with
      | none => rw [hf] at hst; cases hst
      | some ins =>
        rw [hf] at hst
        dsimp only at hst ⊢
        cases ins with
        | prim p =>
          split at hst
          · cases hst
          · rename_i hk
            split at hst
            · rename_i res s2 he
              injection hst with hst; subst hst
              have hlen : (s.ds.take p.eff.1).length = p.eff.1 := by simp; omega
              have hv := execPrim_view (ph' := physD ph s) (qs := sh.ds.take p.eff.1) (sh := sh)
                hlen (by simp; omega) hout
                (fun v hv q => wsum_le (List.mem_of_mem_take hv)) he
              rw [← zipP_take] at hv
              obtain ⟨hres, hrs2, hax2, _⟩ := execPrim_ok hlen he
              split
              · rename_i hk'
                exfalso
                have : (zipP s.ds sh.ds).length < p.eff.1 := hk'
                rw [zipP_length hds] at this; omega
              · split
                · rename_i res' s2' he'
                  have e : execPrim (physD ph s) p ((zipP s.ds sh.ds).take p.eff.1)
                      (view { s with step := s.step + 1 } sh) ⟨none, f.word, f.pc, ph.core s.step⟩
                      = .ok res' s2' := he'
                  rw [e] at hv
                  simp only [okLen, Option.some.injEq, Prod.mk.injEq] at hv
                  have hlen' : ((zipP s.ds sh.ds).take p.eff.1).length = p.eff.1 := by
                    rw [zipP_length hds]; simp; omega
                  obtain ⟨_, hrs3, hax3, _⟩ := execPrim_ok hlen' e
                  refine ⟨_, rfl, aligned_setTop (f := f) (rest := rest) (ls := ls)
                    (by rw [← hrs]; exact hrs2) (by rw [hrs3]; exact hVrs) (hk1 _) hls ?_ ?_ ?_⟩
                  · simp only [List.length_append, List.length_drop, hv.1, zipP_length hds]
                  · rw [hax2, hax3]; exact hva.symm
                  · exact hv.2.symm
                · rename_i c he'
                  have e : execPrim (physD ph s) p ((zipP s.ds sh.ds).take p.eff.1)
                      (view { s with step := s.step + 1 } sh) ⟨none, f.word, f.pc, ph.core s.step⟩
                      = .halt c := he'
                  rw [e] at hv; simp [okLen] at hv
                · rename_i er he'
                  have e : execPrim (physD ph s) p ((zipP s.ds sh.ds).take p.eff.1)
                      (view { s with step := s.step + 1 } sh) ⟨none, f.word, f.pc, ph.core s.step⟩
                      = .fail er := he'
                  rw [e] at hv; simp [okLen] at hv
            · cases hst
            · cases hst
        | lit n =>
          injection hst with hst; subst hst
          exact ⟨_, rfl, aligned_setTop hrs hVrs (hk1 _) hls (by simp [hvd]) hva.symm hvo.symm⟩
        | str i =>
          cases hd : pr.data[i]? with
          | none => rw [hd] at hst; cases hst
          | some d =>
            rw [hd] at hst; dsimp only at hst ⊢
            injection hst with hst; subst hst
            exact ⟨_, rfl, aligned_setTop hrs hVrs (hk1 _) hls (by simp [hvd]) hva.symm hvo.symm⟩
        | pick n =>
          cases hv : s.ds[n]? with
          | none => rw [hv] at hst; cases hst
          | some v =>
            rw [hv] at hst; dsimp only at hst
            obtain ⟨q, hq⟩ := zipP_get hv hds
            rw [view_ds, hq]; dsimp only
            injection hst with hst; subst hst
            exact ⟨_, rfl, aligned_setTop hrs hVrs (hk1 _) hls (by simp [zipP_length hds]) hva.symm hvo.symm⟩
        | tor =>
          cases hd : s.ds with
          | nil => rw [hd] at hst; cases hst
          | cons v r =>
            rw [hd] at hst hds; dsimp only at hst
            cases hq : sh.ds with
            | nil => rw [hq] at hds; simp at hds
            | cons q qr =>
              rw [hq] at hds; simp only [List.length_cons, Nat.add_right_cancel_iff] at hds
              rw [view_ds, hd, hq]; dsimp only [zipP]
              injection hst with hst; subst hst
              exact ⟨_, rfl, aligned_setTop hrs hVrs (hk1 _) hls (by simp [zipP_length hds])
                (by simp [view_aux, zipP_length hax]) hvo.symm⟩
        | fromr =>
          cases hd : s.aux with
          | nil => rw [hd] at hst; cases hst
          | cons v r =>
            rw [hd] at hst hax; dsimp only at hst
            cases hq : sh.aux with
            | nil => rw [hq] at hax; simp at hax
            | cons q qr =>
              rw [hq] at hax; simp only [List.length_cons, Nat.add_right_cancel_iff] at hax
              rw [view_aux, hd, hq]; dsimp only [zipP]
              injection hst with hst; subst hst
              exact ⟨_, rfl, aligned_setTop hrs hVrs (hk1 _) hls (by simp [hvd])
                (by simp [zipP_length hax]) hvo.symm⟩
        | rfetch =>
          cases hd : s.aux with
          | nil => rw [hd] at hst; cases hst
          | cons v r =>
            rw [hd] at hst hax; dsimp only at hst
            cases hq : sh.aux with
            | nil => rw [hq] at hax; simp at hax
            | cons q qr =>
              rw [hq] at hax; simp only [List.length_cons, Nat.add_right_cancel_iff] at hax
              rw [view_aux, hd, hq]; dsimp only [zipP]
              injection hst with hst; subst hst
              exact ⟨_, rfl, aligned_setTop hrs hVrs (hk1 _) hls (by simp [hvd])
                (by simp [zipP_length hax]) hvo.symm⟩
        | locget i =>
          cases hv : f.locs[i]? with
          | none => rw [hv] at hst; cases hst
          | some v =>
            rw [hv] at hst; dsimp only at hst
            obtain ⟨q, hq⟩ := zipP_get hv hl1
            rw [hq]; dsimp only
            injection hst with hst; subst hst
            exact ⟨_, rfl, aligned_setTop hrs hVrs (hk1 _) hls (by simp [hvd]) hva.symm hvo.symm⟩
        | locset i =>
          cases hd : s.ds with
          | nil => rw [hd] at hst; cases hst
          | cons v r =>
            rw [hd] at hst hds; dsimp only at hst
            cases hq : sh.ds with
            | nil => rw [hq] at hds; simp at hds
            | cons q qr =>
              rw [hq] at hds; simp only [List.length_cons, Nat.add_right_cancel_iff] at hds
              rw [view_ds, hd, hq]; dsimp only [zipP]
              split at hst
              · rename_i hi
                injection hst with hst; subst hst
                rw [if_pos (by rw [zipP_length hl1]; exact hi)]
                refine ⟨_, rfl, aligned_setTop hrs hVrs ?_ hls (by simp [zipP_length hds]) hva.symm hvo.symm⟩
                simp [key0, zipP_length hl1]
              · cases hst
        | jmp t =>
          injection hst with hst; subst hst
          exact ⟨_, rfl, aligned_setTop hrs hVrs (hk1 _) hls hvd.symm hva.symm hvo.symm⟩
        | jz t =>
          cases hd : s.ds with
          | nil => rw [hd] at hst; cases hst
          | cons c r =>
            rw [hd] at hst hds; dsimp only at hst
            cases hq : sh.ds with
            | nil => rw [hq] at hds; simp at hds
            | cons q qr =>
              rw [hq] at hds; simp only [List.length_cons, Nat.add_right_cancel_iff] at hds
              rw [view_ds, hd, hq]; dsimp only [zipP]
              injection hst with hst; subst hst
              exact ⟨_, rfl, aligned_setTop hrs hVrs (hk1 _) hls (by simp [zipP_length hds]) hva.symm hvo.symm⟩
        | jnz t =>
          cases hd : s.ds with
          | nil => rw [hd] at hst; cases hst
          | cons c r =>
            rw [hd] at hst hds; dsimp only at hst
            cases hq : sh.ds with
            | nil => rw [hq] at hds; simp at hds
            | cons q qr =>
              rw [hq] at hds; simp only [List.length_cons, Nat.add_right_cancel_iff] at hds
              rw [view_ds, hd, hq]; dsimp only [zipP]
              injection hst with hst; subst hst
              exact ⟨_, rfl, aligned_setTop hrs hVrs (hk1 _) hls (by simp [zipP_length hds]) hva.symm hvo.symm⟩
        | call w =>
          cases hw : pr.words[w]? with
          | none => rw [hw] at hst; cases hst
          | some wd =>
            rw [hw] at hst; dsimp only at hst ⊢
            split at hst
            · cases hst
            · rename_i hin
              injection hst with hst; subst hst
              rw [if_neg (by rw [hvd]; exact hin)]
              refine ⟨_, rfl, hvd.symm, hva.symm, ?_, hvo.symm⟩
              simp only [List.map_cons, viewFrames_key hls]
              simp [key0, hvd, hva]
        | ret =>
          cases rest with
          | nil => cases hst
          | cons g r' =>
            cases ls with
            | nil => simp at hls
            | cons l' ls' =>
              dsimp only [viewFrames] at hst ⊢
              injection hst with hst; subst hst
              refine ⟨_, rfl, hvd.symm, hva.symm, ?_, hvo.symm⟩
              exact (viewFrames_key hls).symm

/-! ### The shadow stays well-formed (shape lemma) -/

theorem shape_of_aligned {s' v : St} (ha : Aligned s' v) : Shape s' (shadowOf v) := by
  obtain ⟨h1, h2, h3, h4⟩ := ha
  have h3' : v.rs.map (fun f => f.locs.length) = s'.rs.map (fun f => f.locs.length) := by
    have := congrArg (List.map (fun k : Nat × Nat × Nat × Nat × Nat => k.2.2.2.2)) h3
    simpa [List.map_map, key0, Function.comp_def] using this.symm
  refine ⟨by simp [shadowOf, h1], by simp [shadowOf, h2], ?_, by simp [shadowOf, h4]⟩
  simpa [shadowOf, List.map_map, Function.comp_def] using h3'

/-- **Shape lemma.** A lifted step that continues keeps the shadow the shape of
the state: one lineage per stack slot, per local of every frame, per output byte. -/
theorem shape_stepL {pr : Prog} {ph : Phys} {s s' : St} {sh sh' : Shadow} (hS : Shape s sh)
    (h : stepL pr ph s sh = .next s' sh') : Shape s' sh' := by
  obtain ⟨hst, rfl⟩ := stepL_next h
  obtain ⟨v, hv, ha⟩ := view_step hS hst
  unfold dStep; rw [hv]
  exact shape_of_aligned ha

/-- `dStep` never falls back: when the machine continues, the view does. -/
theorem dStep_eq {pr : Prog} {ph : Phys} {s s' : St} {sh : Shadow} (hS : Shape s sh)
    (hst : step pr ph s = .next s') :
    ∃ v, step pr (physD ph s) (view s sh) = .next v ∧ Aligned s' v ∧ dStep pr ph s sh = shadowOf v := by
  obtain ⟨v, hv, ha⟩ := view_step hS hst
  exact ⟨v, hv, ha, by unfold dStep; rw [hv]⟩

#print axioms viewFrames_key
#print axioms execPrim_view
#print axioms view_step
#print axioms shape_stepL
#print axioms dStep_eq

end Sporos.Shadow
