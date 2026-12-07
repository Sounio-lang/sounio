/-
Lineage instrumentation alongside Step.

ValL keeps the ordinary value provenance p and adds an invisible data-only
lineage d. Erasure removes d only; it preserves p, St.pc, and every ordinary
state field.
-/
import Sporos.LabelsSound

namespace Sporos

structure ValL where
  w : Nat
  p : Prov
  d : Prov
deriving DecidableEq, Repr

structure FrameL where
  word : Nat
  pc : Nat
  locs : List ValL
  base : Nat
  abase : Nat
deriving Repr

structure StL where
  ds : List ValL
  aux : List ValL
  rs : List FrameL
  mem : Nat → ValL
  msize : Nat
  hp : Nat
  tabs : List (List (Nat × ValL))
  inp : List Nat
  ipos : Nat
  out : List (Nat × Prov)
  pc : Prov
  step : Nat

inductive PRL where
  | ok (res : List ValL) (s : StL)
  | halt (code : Nat)
  | fail (e : Err)

inductive ResL where
  | next (s : StL)
  | halt (code : Nat) (out : List (Nat × Prov))
  | fail (e : Err)

def tagL (pc : Prov) (o : Origin) (v : ValL) : ValL :=
  ⟨v.w, v.p ++ pc ++ [o], v.d ++ [o]⟩

def loadDataL (data : List (List Nat)) : Nat → ValL := fun a =>
  match (data.flatten)[a]? with
  | some b => ⟨b % 256, [], []⟩
  | none => ⟨0, [], []⟩

def StL.ld (s : StL) (a n : Nat) : Option (Nat × Prov × Prov) :=
  if a + n ≤ s.msize then
    some
      ((List.range n).foldr (fun i acc => acc * 256 + (s.mem (a + i)).w % 256) 0,
       (List.range n).foldr (fun i acc => (s.mem (a + i)).p ++ acc) [],
       (List.range n).foldr (fun i acc => (s.mem (a + i)).d ++ acc) [])
  else none

def StL.st (s : StL) (a n v : Nat) (p d : Prov) : Option StL :=
  if a + n ≤ s.msize then
    some { s with mem := (fun x =>
      if a ≤ x ∧ x < a + n then
        ⟨v / 256 ^ (x - a) % 256, p, d⟩
      else s.mem x) }
  else none

def StL.setTop (s : StL) (f : FrameL) : StL :=
  match s.rs with
  | [] => s
  | _ :: r => { s with rs := f :: r }

def initL (pr : Prog) (msize : Nat) (inp : List Nat) : StL :=
  let locals := match pr.words[pr.main]? with | some m => m.locals | none => 0
  { ds := [], aux := [], rs := [⟨pr.main, 0, List.replicate locals ⟨0, [], []⟩, 0, 0⟩],
    mem := loadDataL pr.data, msize := msize, hp := pr.data.flatten.length, tabs := [],
    inp := inp, ipos := 0, out := [], pc := [], step := 0 }

def eraseVal (v : ValL) : Val := ⟨v.w, v.p⟩

def eraseFrame (f : FrameL) : Frame :=
  ⟨f.word, f.pc, f.locs.map eraseVal, f.base, f.abase⟩

def eraseState (s : StL) : St :=
  { ds := s.ds.map eraseVal, aux := s.aux.map eraseVal, rs := s.rs.map eraseFrame,
    mem := fun a => eraseVal (s.mem a), msize := s.msize, hp := s.hp,
    tabs := s.tabs.map (List.map fun (k, v) => (k, eraseVal v)), inp := s.inp,
    ipos := s.ipos, out := s.out, pc := s.pc, step := s.step }

@[simp] theorem eraseVal_tagL (pc : Prov) (o : Origin) (v : ValL) :
    eraseVal (tagL pc o v) = tag pc o (eraseVal v) := by
  simp [eraseVal, tagL, tag]

@[simp] theorem eraseState_pc (s : StL) : (eraseState s).pc = s.pc := rfl

@[simp] theorem eraseState_setMem (s : StL) (mem' : Nat → ValL) :
    eraseState {s with mem := mem'} =
      {eraseState s with mem := fun a => eraseVal (mem' a)} := by
  rfl

@[simp] theorem eraseState_setHp (s : StL) (hp' : Nat) :
    eraseState {s with hp := hp'} = {eraseState s with hp := hp'} := by
  rfl

@[simp] theorem eraseState_setTabs (s : StL) (tabs' : List (List (Nat × ValL))) :
    eraseState {s with tabs := tabs'} =
      {eraseState s with tabs := tabs'.map (List.map fun (k, v) => (k, eraseVal v))} := by
  rfl

@[simp] theorem eraseState_setInpIpos (s : StL) (inp' : List Nat) (ipos' : Nat) :
    eraseState {s with inp := inp', ipos := ipos'} =
      {eraseState s with inp := inp', ipos := ipos'} := by
  rfl

@[simp] theorem eraseState_setOut (s : StL) (out' : List (Nat × Prov)) :
    eraseState {s with out := out'} = {eraseState s with out := out'} := by
  rfl

def erasePRL : PRL → PR
  | .ok res s => .ok (res.map eraseVal) (eraseState s)
  | .halt c => .halt c
  | .fail e => .fail e

def eraseResL : ResL → Res
  | .next s => .next (eraseState s)
  | .halt c out => .halt c out
  | .fail e => .fail e

def wordsL (vs : List ValL) : List Nat := vs.map ValL.w
def words (vs : List Val) : List Nat := vs.map Val.w

def frameShapeL (f : FrameL) : Nat × Nat × List Nat × Nat × Nat :=
  (f.word, f.pc, wordsL f.locs, f.base, f.abase)

def frameShape (f : Frame) : Nat × Nat × List Nat × Nat × Nat :=
  (f.word, f.pc, words f.locs, f.base, f.abase)

def tabWordsL (t : List (Nat × ValL)) : List (Nat × Nat) :=
  t.map fun (k, v) => (k, v.w)

def tabWords (t : List (Nat × Val)) : List (Nat × Nat) :=
  t.map fun (k, v) => (k, v.w)

structure StateObs where
  ds : List Nat
  aux : List Nat
  rs : List (Nat × Nat × List Nat × Nat × Nat)
  mem : Nat → Nat
  msize : Nat
  hp : Nat
  tabs : List (List (Nat × Nat))
  inp : List Nat
  ipos : Nat
  out : List Nat
  pc : Prov
  step : Nat

def observeL (s : StL) : StateObs :=
  { ds := wordsL s.ds, aux := wordsL s.aux, rs := s.rs.map frameShapeL,
    mem := fun a => (s.mem a).w, msize := s.msize, hp := s.hp,
    tabs := s.tabs.map tabWordsL, inp := s.inp, ipos := s.ipos,
    out := s.out.map Prod.fst, pc := s.pc, step := s.step }

def observe (s : St) : StateObs :=
  { ds := words s.ds, aux := words s.aux, rs := s.rs.map frameShape,
    mem := fun a => (s.mem a).w, msize := s.msize, hp := s.hp,
    tabs := s.tabs.map tabWords, inp := s.inp, ipos := s.ipos,
    out := s.out.map Prod.fst, pc := s.pc, step := s.step }

@[simp] theorem observe_eraseState (s : StL) :
    observeL s = observe (eraseState s) := by
  simp [observeL, observe, eraseState, wordsL, words, frameShapeL, frameShape,
    tabWordsL, tabWords, eraseFrame, eraseVal]

@[simp] theorem wordsL_eraseVal (vs : List ValL) :
    wordsL vs = words (vs.map eraseVal) := by
  simp [wordsL, words, eraseVal]

@[simp] theorem frameShapeL_eraseFrame (f : FrameL) :
    frameShapeL f = frameShape (eraseFrame f) := by
  simp [frameShapeL, frameShape, eraseFrame, wordsL, words, eraseVal]

@[simp] theorem tabWordsL_eraseVal (t : List (Nat × ValL)) :
    tabWordsL t = tabWords (t.map fun (k, v) => (k, eraseVal v)) := by
  simp [tabWordsL, tabWords, eraseVal]

def tfindL : List (Nat × ValL) → Nat → Option ValL
  | [], _ => none
  | (k, v) :: r, x => if k = x then some v else tfindL r x

@[simp] theorem tfindL_erase (t : List (Nat × ValL)) (x : Nat) :
    (tfindL t x).map eraseVal =
      tfind (t.map fun (k, v) => (k, eraseVal v)) x := by
  induction t with
  | nil => simp [tfindL, tfind]
  | cons h r ih =>
    rcases h with ⟨k, v⟩
    by_cases h : k = x <;> simp [tfindL, tfind, h, ih]

theorem erase_ld (s : StL) (a n : Nat) :
    (s.ld a n).map (fun (w, p, d) => (w, p)) =
      (eraseState s).ld a n := by
  simp [StL.ld, St.ld, eraseState, eraseVal]

theorem erase_st (s : StL) (a n v : Nat) (p d : Prov) :
    (s.st a n v p d).map eraseState =
      (eraseState s).st a n v p := by
  unfold StL.st St.st
  split
  · simp_all [eraseState, eraseVal]
    congr 1
    funext x
    by_cases h : a ≤ x ∧ x < a + n <;> simp [h]
  · rename_i h
    have h' : (eraseState s).msize < a + n := by simpa [eraseState] using h
    simp [h']

def execPrimL (ph : Phys) (p : Prim) (args : List ValL) (s : StL) (o : Origin) : PRL :=
  let qp : Prov := (args.foldr (fun v acc => v.p ++ acc) []) ++ s.pc ++ [o]
  let qd : Prov := (args.foldr (fun v acc => v.d ++ acc) []) ++ [o]
  let mk (w : Nat) : ValL := ⟨wrap w, qp, qd⟩
  let t := tagL s.pc o
  match p, args with
  | .dup, [a] => .ok [t a, t a] s
  | .drop, [_] => .ok [] s
  | .swap, [b, a] => .ok [t a, t b] s
  | .over, [b, a] => .ok [t a, t b, t a] s
  | .rot, [c, b, a] => .ok [t a, t c, t b] s
  | .nip, [b, _] => .ok [t b] s
  | .tuck, [b, a] => .ok [t b, t a, t b] s
  | .add, [b, a] => .ok [mk (a.w + b.w)] s
  | .sub, [b, a] => .ok [mk (a.w + M - b.w % M)] s
  | .mul, [b, a] => .ok [mk (a.w * b.w)] s
  | .divu, [b, a] => if b.w % M = 0 then .fail .divZero else .ok [mk (a.w / b.w)] s
  | .modu, [b, a] => if b.w % M = 0 then .fail .divZero else .ok [mk (a.w % b.w)] s
  | .divs, [b, a] =>
    if b.w % M = 0 then .fail .divZero else .ok [mk (ofInt (Int.tdiv (toSigned a.w) (toSigned b.w)))] s
  | .mods, [b, a] =>
    if b.w % M = 0 then .fail .divZero else .ok [mk (ofInt (Int.tmod (toSigned a.w) (toSigned b.w)))] s
  | .neg, [a] => .ok [mk (M - a.w % M)] s
  | .band, [b, a] => .ok [mk (Nat.land a.w b.w)] s
  | .bor, [b, a] => .ok [mk (Nat.lor a.w b.w)] s
  | .bxor, [b, a] => .ok [mk (Nat.xor a.w b.w)] s
  | .bnot, [a] => .ok [mk (M - 1 - a.w % M)] s
  | .shl, [b, a] => .ok [mk (a.w * 2 ^ (b.w % 64))] s
  | .shr, [b, a] => .ok [mk (a.w / 2 ^ (b.w % 64))] s
  | .sar, [b, a] => .ok [mk (ofInt (toSigned a.w / (2 ^ (b.w % 64) : Nat)))] s
  | .eq, [b, a] => .ok [mk (bool (a.w = b.w))] s
  | .ne, [b, a] => .ok [mk (bool (a.w ≠ b.w))] s
  | .ltu, [b, a] => .ok [mk (bool (a.w < b.w))] s
  | .lts, [b, a] => .ok [mk (bool (toSigned a.w < toSigned b.w))] s
  | .leu, [b, a] => .ok [mk (bool (a.w ≤ b.w))] s
  | .les, [b, a] => .ok [mk (bool (toSigned a.w ≤ toSigned b.w))] s
  | .ld8, [a] => match s.ld a.w 1 with
    | some (v, pm, dm) => .ok [⟨v, qp ++ pm, qd ++ dm⟩] s
    | none => .fail .bounds
  | .ld16, [a] => match s.ld a.w 2 with
    | some (v, pm, dm) => .ok [⟨v, qp ++ pm, qd ++ dm⟩] s
    | none => .fail .bounds
  | .ld32, [a] => match s.ld a.w 4 with
    | some (v, pm, dm) => .ok [⟨v, qp ++ pm, qd ++ dm⟩] s
    | none => .fail .bounds
  | .ld64, [a] => match s.ld a.w 8 with
    | some (v, pm, dm) => .ok [⟨v, qp ++ pm, qd ++ dm⟩] s
    | none => .fail .bounds
  | .st8, [a, v] => match s.st a.w 1 v.w qp qd with
    | some s' => .ok [] s'
    | none => .fail .bounds
  | .st16, [a, v] => match s.st a.w 2 v.w qp qd with
    | some s' => .ok [] s'
    | none => .fail .bounds
  | .st32, [a, v] => match s.st a.w 4 v.w qp qd with
    | some s' => .ok [] s'
    | none => .fail .bounds
  | .st64, [a, v] => match s.st a.w 8 v.w qp qd with
    | some s' => .ok [] s'
    | none => .fail .bounds
  | .copy, [n, dst, src] =>
    if src.w + n.w ≤ s.msize ∧ dst.w + n.w ≤ s.msize then
      .ok [] { s with mem := (fun x =>
        if dst.w ≤ x ∧ x < dst.w + n.w then
          let v := s.mem (src.w + (x - dst.w))
          ⟨v.w, v.p ++ qp, v.d ++ qd⟩
        else s.mem x) }
    else .fail .bounds
  | .fill, [b, n, dst] =>
    if dst.w + n.w ≤ s.msize then
      .ok [] { s with mem := (fun x =>
        if dst.w ≤ x ∧ x < dst.w + n.w then
          ⟨b.w % 256, qp, qd⟩
        else s.mem x) }
    else .fail .bounds
  | .mcmp, [n, y, x] =>
    if x.w + n.w ≤ s.msize ∧ y.w + n.w ≤ s.msize then
      let eqb := (List.range n.w).all fun i =>
        (s.mem (x.w + i)).w % 256 == (s.mem (y.w + i)).w % 256
      let pm := (List.range n.w).foldr
        (fun i acc => (s.mem (x.w + i)).p ++ (s.mem (y.w + i)).p ++ acc) []
      let dm := (List.range n.w).foldr
        (fun i acc => (s.mem (x.w + i)).d ++ (s.mem (y.w + i)).d ++ acc) []
      .ok [⟨bool eqb, qp ++ pm, qd ++ dm⟩] s
    else .fail .bounds
  | .alloc, [n] =>
    if s.hp + n.w ≤ s.msize then
      .ok [mk s.hp] { s with hp := s.hp + n.w }
    else .fail .bounds
  | .mark, [] => .ok [mk s.hp] s
  | .release, [m] =>
    if m.w ≤ s.hp then .ok [] { s with hp := m.w } else .fail .bounds
  | .streq, [l2, a2, l1, a1] =>
    if a1.w + l1.w ≤ s.msize ∧ a2.w + l2.w ≤ s.msize then
      let eqb := l1.w == l2.w && (List.range l1.w).all fun i =>
        (s.mem (a1.w + i)).w % 256 == (s.mem (a2.w + i)).w % 256
      let pm := if l1.w = l2.w then
        (List.range l1.w).foldr
          (fun i acc => (s.mem (a1.w + i)).p ++ (s.mem (a2.w + i)).p ++ acc) []
      else []
      let dm := if l1.w = l2.w then
        (List.range l1.w).foldr
          (fun i acc => (s.mem (a1.w + i)).d ++ (s.mem (a2.w + i)).d ++ acc) []
      else []
      .ok [⟨bool eqb, qp ++ pm, qd ++ dm⟩] s
    else .fail .bounds
  | .strhash, [l, a] =>
    if a.w + l.w ≤ s.msize then
      let pm := (List.range l.w).foldr
        (fun i acc => (s.mem (a.w + i)).p ++ acc) []
      let dm := (List.range l.w).foldr
        (fun i acc => (s.mem (a.w + i)).d ++ acc) []
      .ok [⟨wrap (fnv ((List.range l.w).map fun i =>
        (s.mem (a.w + i)).w % 256)), qp ++ pm, qd ++ dm⟩] s
    else .fail .bounds
  | .tnew, [] => .ok [mk s.tabs.length] { s with tabs := s.tabs ++ [[]] }
  | .tput, [v, k, tb] =>
    if h : tb.w < s.tabs.length then
      .ok [] { s with tabs := (s.tabs.set tb.w
        ((k.w, ⟨v.w, v.p ++ qp, v.d ++ qd⟩) :: s.tabs[tb.w])) }
    else .fail .badTable
  | .tget, [k, tb] =>
    if h : tb.w < s.tabs.length then
      match tfindL s.tabs[tb.w] k.w with
      | some v => .ok [mk 1, ⟨v.w, v.p ++ qp, v.d ++ qd⟩] s
      | none => .ok [mk 0, mk 0] s
    else .fail .badTable
  | .getb, [] =>
    match s.inp with
    | [] => .ok [mk (M - 1)] s
    | c :: rest =>
      let oi : Origin := { o with inp := some s.ipos }
      .ok [⟨c % 256, s.pc ++ [oi], [oi]⟩]
        { s with inp := rest, ipos := s.ipos + 1 }
  | .putb, [b] => .ok [] { s with out := (b.w % 256, qp) :: s.out }
  | .putn, [n] =>
    .ok [] { s with out :=
      ((List.range 8).map fun i => (n.w / 256 ^ i % 256, qp)).reverse ++ s.out }
  | .exit, [c] => .halt (c.w % 256)
  | .clock, [] => .ok [mk (ph.clock s.step)] s
  | .core, [] => .ok [mk (ph.core s.step)] s
  | .sensor, [i] => .ok [mk (ph.sensor i.w s.step)] s
  | .provget, [a] => .ok [mk a.p.length, tagL s.pc o a] s
  | .confget, [a] => .ok [mk (ph.conf a.p), tagL s.pc o a] s
  | .demand, [th, a] =>
    if ph.conf a.p < th.w then .fail .demand else .ok [tagL s.pc o a] s
  | _, _ => .fail .underflow

def stepL (pr : Prog) (ph : Phys) (s : StL) : ResL :=
  match s.rs with
  | [] => .fail .noFrame
  | f :: rest =>
    match fetch pr f.word f.pc with
    | none => .fail .badJump
    | some ins =>
      let o : Origin := ⟨none, f.word, f.pc, ph.core s.step⟩
      let s := { s with step := s.step + 1 }
      let adv (s : StL) : StL := s.setTop { f with pc := f.pc + 1 }
      match ins with
      | .prim p =>
        let k := p.eff.1
        if s.ds.length < k then .fail .underflow else
        match execPrimL ph p (s.ds.take k) s o with
        | .ok res s' => .next (adv { s' with ds := res ++ s.ds.drop k })
        | .halt c => .halt c s.out
        | .fail e => .fail e
      | .lit n => .next (adv { s with ds := ⟨wrap n, s.pc ++ [o], [o]⟩ :: s.ds })
      | .str i =>
        match pr.data[i]? with
        | none => .fail .bounds
        | some d =>
          let addr := ((pr.data.take i).map List.length).foldl (· + ·) 0
          .next (adv { s with ds :=
            ⟨d.length, s.pc ++ [o], [o]⟩ ::
            ⟨addr, s.pc ++ [o], [o]⟩ :: s.ds })
      | .pick n =>
        match s.ds[n]? with
        | none => .fail .underflow
        | some v => .next (adv { s with ds := tagL s.pc o v :: s.ds })
      | .tor =>
        match s.ds with
        | [] => .fail .underflow
        | v :: r => .next (adv { s with ds := r, aux := tagL s.pc o v :: s.aux })
      | .fromr =>
        match s.aux with
        | [] => .fail .auxUnderflow
        | v :: r => .next (adv { s with aux := r, ds := tagL s.pc o v :: s.ds })
      | .rfetch =>
        match s.aux with
        | [] => .fail .auxUnderflow
        | v :: _ => .next (adv { s with ds := tagL s.pc o v :: s.ds })
      | .locget i =>
        match f.locs[i]? with
        | none => .fail .badLocal
        | some v => .next (adv { s with ds := tagL s.pc o v :: s.ds })
      | .locset i =>
        match s.ds with
        | [] => .fail .underflow
        | v :: r =>
          if i < f.locs.length then
            .next ({ s with ds := r }.setTop
              { f with pc := f.pc + 1, locs := f.locs.set i (tagL s.pc o v) })
          else .fail .badLocal
      | .jmp t => .next (s.setTop { f with pc := t })
      | .jz t =>
        match s.ds with
        | [] => .fail .underflow
        | c :: r =>
          let s := { s with ds := r, pc := s.pc ++ c.p ++ [o] }
          .next (s.setTop { f with pc := if c.w % M = 0 then t else f.pc + 1 })
      | .jnz t =>
        match s.ds with
        | [] => .fail .underflow
        | c :: r =>
          let s := { s with ds := r, pc := s.pc ++ c.p ++ [o] }
          .next (s.setTop { f with pc := if c.w % M = 0 then f.pc + 1 else t })
      | .call w =>
        match pr.words[w]? with
        | none => .fail .badWord
        | some wd =>
          if s.ds.length < wd.ins then .fail .underflow else
          let callee : FrameL :=
            ⟨w, 0, List.replicate wd.locals ⟨0, s.pc ++ [o], [o]⟩,
              s.ds.length - wd.ins, s.aux.length⟩
          .next { s with rs := callee :: { f with pc := f.pc + 1 } :: rest }
      | .ret =>
        match rest with
        | [] => .halt 0 s.out
        | _ => .next { s with rs := rest }

def runL (pr : Prog) (ph : Phys) : Nat → StL → ResL
  | 0, s => .next s
  | n + 1, s =>
    match stepL pr ph s with
    | .next t => runL pr ph n t
    | .halt c o => .halt c o
    | .fail e => .fail e

set_option maxHeartbeats 1000000 in
theorem execPrimL_erase {ph : Phys} {p : Prim} {args : List ValL} {s : StL} {o : Origin} :
    erasePRL (execPrimL ph p args s o) =
      execPrim ph p (args.map eraseVal) (eraseState s) o := by
  cases p <;>
    rcases args with _ | ⟨a, _ | ⟨b, _ | ⟨c, _ | ⟨d, _ | ⟨e, _⟩⟩⟩⟩⟩ <;>
    simp [execPrimL, execPrim, erasePRL, eraseState_pc, eraseVal_tagL, tagL, tag,
      tfindL, tfind, tfindL_erase, erase_ld, erase_st] <;>
    (try split <;> simp_all [erasePRL, eraseVal_tagL, tagL, tag, tfindL_erase,
      erase_ld, erase_st])

set_option maxHeartbeats 1000000 in
theorem stepL_erase (pr : Prog) (ph : Phys) (s : StL) :
    eraseResL (stepL pr ph s) = step pr ph (eraseState s) := by
  cases hrs : s.rs with
  | nil =>
      simp [stepL, step, eraseResL, eraseState, hrs]
  | cons f rest =>
    cases hfetch : fetch pr f.word f.pc with
    | none =>
      have hfetch' : fetch pr (eraseFrame f).word (eraseFrame f).pc = none := by
        simpa [eraseFrame] using hfetch
      simp [stepL, step, eraseResL, eraseState, hrs, hfetch, hfetch']
    | some ins =>
      have hfetch' : fetch pr (eraseFrame f).word (eraseFrame f).pc = some ins := by
        simpa [eraseFrame] using hfetch
      cases ins <;>
        simp [stepL, step, eraseResL, eraseState, eraseVal, eraseFrame,
          StL.setTop, St.setTop, hrs, hfetch, hfetch', execPrimL_erase,
          List.map_append, List.map_drop, List.map_take] <;>
        (try split <;> simp_all [stepL, step, eraseResL, eraseState,
          eraseVal, eraseFrame, StL.setTop, St.setTop, hrs, hfetch, hfetch',
          execPrimL_erase])

theorem runL_erase (pr : Prog) (ph : Phys) (n : Nat) (s : StL) :
    eraseResL (runL pr ph n s) = run pr ph n (eraseState s) := by
  induction n generalizing s with
  | zero => rfl
  | succ n ih =>
    cases hs : stepL pr ph s with
    | next t =>
      have he := stepL_erase pr ph s
      rw [hs] at he
      have he' : step pr ph (eraseState s) = .next (eraseState t) := by
        simpa [eraseResL] using he.symm
      simp [runL, hs, run, he', ih]
    | halt c out =>
      have he := stepL_erase pr ph s
      rw [hs] at he
      have he' : step pr ph (eraseState s) = .halt c out := by
        simpa [eraseResL] using he.symm
      simp [runL, hs, run, he', eraseResL]
    | fail e =>
      have he := stepL_erase pr ph s
      rw [hs] at he
      have he' : step pr ph (eraseState s) = .fail e := by
        simpa [eraseResL] using he.symm
      simp [runL, hs, run, he', eraseResL]

/-! ### The data-only projection used by the label theorem -/

def dVal (v : ValL) : Val := ⟨v.w, v.d⟩

def dFrame (f : FrameL) : Frame :=
  ⟨f.word, f.pc, f.locs.map dVal, f.base, f.abase⟩

def dState (s : StL) : St :=
  { ds := s.ds.map dVal, aux := s.aux.map dVal, rs := s.rs.map dFrame,
    mem := fun a => dVal (s.mem a), msize := s.msize, hp := s.hp,
    tabs := s.tabs.map (List.map fun (k, v) => (k, dVal v)), inp := s.inp,
    ipos := s.ipos, out := s.out, pc := [], step := s.step }

@[simp] theorem dVal_tagL (pc : Prov) (o : Origin) (v : ValL) :
    dVal (tagL pc o v) = tag [] o (dVal v) := by
  simp [dVal, tagL, tag]

@[simp] theorem dState_pc (s : StL) : (dState s).pc = [] := rfl

@[simp] theorem dState_setMem (s : StL) (mem' : Nat → ValL) :
    dState {s with mem := mem'} =
      {dState s with mem := fun a => dVal (mem' a)} := by
  rfl

@[simp] theorem dState_setHp (s : StL) (hp' : Nat) :
    dState {s with hp := hp'} = {dState s with hp := hp'} := by
  rfl

@[simp] theorem dState_setTabs (s : StL) (tabs' : List (List (Nat × ValL))) :
    dState {s with tabs := tabs'} =
      {dState s with tabs := tabs'.map (List.map fun (k, v) => (k, dVal v))} := by
  rfl

@[simp] theorem dState_setInpIpos (s : StL) (inp' : List Nat) (ipos' : Nat) :
    dState {s with inp := inp', ipos := ipos'} =
      {dState s with inp := inp', ipos := ipos'} := by
  rfl

@[simp] theorem dState_setOut (s : StL) (out' : List (Nat × Prov)) :
    dState {s with out := out'} = {dState s with out := out'} := by
  rfl

def resetPc (s : St) : St := { s with pc := [] }

def resetRes : Res → Res
  | .next s => .next (resetPc s)
  | .halt c out => .halt c out
  | .fail e => .fail e

def dPRL : PRL → PR
  | .ok res s => .ok (res.map dVal) (dState s)
  | .halt c => .halt c
  | .fail e => .fail e

def dResL : ResL → Res
  | .next s => .next (dState s)
  | .halt c out => .halt c out
  | .fail e => .fail e

@[simp] theorem dVal_word (v : ValL) : (dVal v).w = v.w := rfl

theorem d_ld (s : StL) (a n : Nat) :
    (s.ld a n).map (fun (w, p, d) => (w, d)) = (dState s).ld a n := by
  simp [StL.ld, St.ld, dState, dVal]

theorem d_st (s : StL) (a n v : Nat) (p d : Prov) :
    (s.st a n v p d).map (dState) = (dState s).st a n v d := by
  unfold StL.st St.st
  split
  · simp_all [dState, dVal]
    congr 1
    funext x
    by_cases h : a ≤ x ∧ x < a + n <;> simp [h]
  · rename_i h
    have h' : (dState s).msize < a + n := by simpa [dState] using h
    simp [h']

set_option maxHeartbeats 10000000 in
theorem execPrimL_dErase {ph : Phys} {p : Prim} {args : List ValL} {s : StL} {o : Origin} :
    dPRL (execPrimL ph p args s o) =
      execPrim ph p (args.map dVal) (dState s) o := by
  cases p <;>
    rcases args with _ | ⟨a, _ | ⟨b, _ | ⟨c, _ | ⟨d, _ | ⟨e, _⟩⟩⟩⟩⟩ <;>
    simp [execPrimL, execPrim, dPRL, dState, dState_pc, dVal_tagL, tagL, tag,
      tfindL, tfind, d_ld, d_st] <;>
    (try split <;> simp_all [dPRL, dState, dVal_tagL, tagL, tag, d_ld, d_st])

set_option maxHeartbeats 10000000 in
theorem stepL_dErase (pr : Prog) (ph : Phys) (s : StL) :
    dResL (stepL pr ph s) = resetRes (step pr ph (dState s)) := by
  cases hrs : s.rs with
  | nil =>
      simp [stepL, step, dResL, resetRes, resetPc, dState, hrs]
  | cons f rest =>
    cases hfetch : fetch pr f.word f.pc with
    | none =>
        have hfetch' : fetch pr (dFrame f).word (dFrame f).pc = none := by
          simpa [dFrame] using hfetch
        simp [stepL, step, dResL, resetRes, resetPc, dState, hrs, hfetch, hfetch']
    | some ins =>
      have hfetch' : fetch pr (dFrame f).word (dFrame f).pc = some ins := by
        simpa [dFrame] using hfetch
      cases ins <;>
        simp [stepL, step, dResL, resetRes, resetPc, dState, dVal, dFrame,
          StL.setTop, St.setTop, hrs, hfetch, hfetch', execPrimL_dErase,
          List.map_append, List.map_drop, List.map_take] <;>
        (try split <;> simp_all [stepL, step, dResL, resetRes, resetPc,
          dState, dVal, dFrame, StL.setTop, St.setTop, hrs, hfetch, hfetch',
          execPrimL_dErase])

@[simp] theorem inv_resetPc (pr : Prog) (s : St) : Inv pr (resetPc s) = Inv pr s := rfl

@[simp] theorem linv_resetPc (sigs : List Labels.Sig) (pr : Prog) (s : St) :
    Labels.LInv sigs pr (resetPc s) = Labels.LInv sigs pr s := rfl

def LineageInv (sigs : List Labels.Sig) (pr : Prog) (s : StL) : Prop :=
  Labels.LInv sigs pr (dState s)

theorem dState_init (pr : Prog) (msize : Nat) (inp : List Nat) :
    dState (initL pr msize inp) = init pr msize inp := by
  apply St.ext <;> simp [dState, initL, init, dVal, dFrame, loadDataL, loadData]

theorem labels_sound_lineage_from {pr : Prog} {ph : Phys} {sigs : List Labels.Sig}
    (hp : checkProg pr = true) (hl : Labels.labelsOk sigs pr = true) :
    ∀ (n : Nat) (s : StL), Inv pr (dState s) → LineageInv sigs pr s →
      ∀ s', runL pr ph n s = .next s' → LineageInv sigs pr s' := by
  intro n
  induction n with
  | zero =>
      intro s _ hL s' h
      simp only [runL] at h
      injection h with h
      subst h
      exact hL
  | succ n ih =>
      intro s hi hL s' h
      simp only [runL] at h
      cases hstL : stepL pr ph s with
      | next t =>
          rw [hstL] at h
          cases hst : step pr ph (dState s) with
          | next u =>
              have hde := stepL_dErase pr ph s
              rw [hstL, hst] at hde
              have htu : dState t = resetPc u := by
                simpa [dResL, resetRes] using hde
              have hsafe := step_safe pr ph hp (dState s) hi
              have hi_u : Inv pr u := by
                simpa [Safe, hst] using hsafe
              have hi' : Inv pr (dState t) := by
                rw [htu]
                simpa [resetPc, Inv] using hi_u
              have hL_u : Labels.LInv sigs pr u :=
                Labels.step_labels ph hp hl hi hL hst
              have hL_reset : Labels.LInv sigs pr (resetPc u) := by
                simpa [resetPc, Labels.LInv] using hL_u
              have hL' : Labels.LInv sigs pr (dState t) := by
                rw [htu]
                exact hL_reset
              exact ih t hi' hL' s' h
          | halt c out =>
              have hde := stepL_dErase pr ph s
              rw [hstL, hst] at hde
              simp [dResL, resetRes] at hde
          | fail e =>
              have hde := stepL_dErase pr ph s
              rw [hstL, hst] at hde
              simp [dResL, resetRes] at hde
      | halt c out => simp [hstL] at h
      | fail e => simp [hstL] at h

theorem labels_sound_lineage (pr : Prog) (ph : Phys) (sigs : List Labels.Sig)
    (hp : checkProg pr = true) (hl : Labels.labelsOk sigs pr = true)
    (msize : Nat) (inp : List Nat) (n : Nat) (s : StL)
    (h : runL pr ph n (initL pr msize inp) = .next s) : LineageInv sigs pr s := by
  have hi : Inv pr (dState (initL pr msize inp)) := by
    rw [dState_init]
    exact init_inv pr hp msize inp
  have hL : LineageInv sigs pr (initL pr msize inp) := by
    unfold LineageInv
    rw [dState_init]
    exact Labels.init_linv hp hl msize inp
  exact labels_sound_lineage_from hp hl n (initL pr msize inp) hi hL s h

/-! ### Lineage is contained in ordinary provenance -/

def ValSub (v : ValL) : Prop := v.d ⊆ v.p

def TableSub (tabs : List (List (Nat × ValL))) : Prop :=
  ∀ row ∈ tabs, ∀ kv ∈ row, ValSub kv.2

def StateSub (s : StL) : Prop :=
  (∀ v ∈ s.ds, ValSub v) ∧
  (∀ v ∈ s.aux, ValSub v) ∧
  (∀ f ∈ s.rs, ∀ v ∈ f.locs, ValSub v) ∧
  (∀ a, ValSub (s.mem a)) ∧
  TableSub s.tabs

theorem subset_append_of_subset {a b c d : Prov} (hab : a ⊆ b) (hcd : c ⊆ d) :
    a ++ c ⊆ b ++ d := by
  intro x hx
  simp only [List.mem_append] at hx ⊢
  cases hx with
  | inl h => exact Or.inl (hab h)
  | inr h => exact Or.inr (hcd h)

theorem foldProvSub (vs : List ValL) (hvs : ∀ v ∈ vs, ValSub v) :
    (vs.foldr (fun v acc => v.d ++ acc) []) ⊆
      (vs.foldr (fun v acc => v.p ++ acc) []) := by
  induction vs with
  | nil => simp
  | cons v vs ih =>
      simp only [List.foldr]
      apply subset_append_of_subset
      · exact hvs v (by simp)
      · apply ih
        intro u hu
        exact hvs u (by simp [hu])

theorem valSub_tag {pc : Prov} {o : Origin} {v : ValL} (hv : ValSub v) :
    ValSub (tagL pc o v) := by
  exact subset_append_of_subset
    (List.Subset.trans hv (List.subset_append_left _ _)) (List.Subset.refl _)

theorem valSub_mk {qp qd pc : Prov} {o : Origin} {w : Nat}
    (hqd : qd ⊆ qp) : ValSub ⟨wrap w, qp ++ pc ++ [o], qd ++ [o]⟩ := by
  apply subset_append_of_subset
  · exact List.Subset.trans hqd (List.subset_append_left _ _)
  · exact List.Subset.refl _

theorem valSub_load {qp qd pm dm : Prov} {w : Nat} (hqd : qd ⊆ qp) (hdm : dm ⊆ pm) :
    ValSub ⟨w, qp ++ pm, qd ++ dm⟩ :=
  subset_append_of_subset hqd hdm

theorem valSub_copy {qp qd vp vd : Prov} {w : Nat} (hvd : vd ⊆ vp) (hqd : qd ⊆ qp) :
    ValSub ⟨w, vp ++ qp, vd ++ qd⟩ :=
  subset_append_of_subset hvd hqd

theorem foldMemSub (s : StL) (is : List Nat) (hs : ∀ a, ValSub (s.mem a)) :
    ((is.foldr (fun i acc => (s.mem i).d ++ acc) [])) ⊆
      (is.foldr (fun i acc => (s.mem i).p ++ acc) []) := by
  induction is with
  | nil => simp
  | cons i is ih =>
      simp only [List.foldr]
      apply subset_append_of_subset (hs i)
      exact ih

theorem qProvSub (args : List ValL) (s : StL) (o : Origin)
    (ha : ∀ v ∈ args, ValSub v) :
    (args.foldr (fun v acc => v.d ++ acc) []) ++ [o] ⊆
      (args.foldr (fun v acc => v.p ++ acc) []) ++ s.pc ++ [o] := by
  apply subset_append_of_subset
  · exact List.Subset.trans (foldProvSub args ha) (List.subset_append_left _ _)
  · exact List.Subset.refl _

theorem stateSub_setMem {s : StL} {mem' : Nat → ValL} (hs : StateSub s)
    (hm : ∀ a, ValSub (mem' a)) : StateSub {s with mem := mem'} := by
  rcases hs with ⟨hds, ha, hloc, _, htab⟩
  exact ⟨hds, ha, hloc, hm, htab⟩

theorem stateSub_memMap {s : StL} (hs : StateSub s) (mem' : Nat → ValL)
    (hm : ∀ a, ValSub (mem' a)) : StateSub {s with mem := mem'} := by
  exact stateSub_setMem hs hm

theorem stateSub_st_some {s s' : StL} {a n v : Nat} {p d : Prov}
    (hs : StateSub s) (hv : ValSub ⟨v, p, d⟩)
    (h : s.st a n v p d = some s') : StateSub s' := by
  unfold StL.st at h
  split at h
  · cases h
    apply stateSub_memMap hs
    intro x
    by_cases hx : a ≤ x ∧ x < a + n
    · simp [hx]
      exact hv
    · simp [hx]
      exact hs.2.2.2.1 x
  · cases h

theorem tableSub_append {tabs : List (List (Nat × ValL))} {row : List (Nat × ValL)}
    (ht : TableSub tabs) (hr : ∀ kv ∈ row, ValSub kv.2) :
    TableSub (tabs ++ [row]) := by
  intro r hr' kv hkv
  simp only [List.mem_append, List.mem_singleton] at hr'
  cases hr' with
  | inl h => exact ht r h kv hkv
  | inr h =>
      subst r
      exact hr kv hkv

theorem tableSub_set_cons {tabs : List (List (Nat × ValL))} {i : Nat}
    (hi : i < tabs.length) {row : List (Nat × ValL)}
    (ht : TableSub tabs) (hr : ∀ kv ∈ row, ValSub kv.2) :
    TableSub (tabs.set i (row ++ tabs[i]'hi)) := by
  intro r hr' kv hkv
  obtain hro | hro := List.mem_or_eq_of_mem_set hr'
  · exact ht r hro kv hkv
  · subst r
    simp only [List.mem_append] at hkv
    cases hkv with
    | inl h => exact hr kv h
    | inr h =>
        exact ht tabs[i]'hi (List.getElem_mem hi) kv h

theorem stateSub_setTabs {s : StL} {tabs' : List (List (Nat × ValL))}
    (hs : StateSub s) (ht : TableSub tabs') : StateSub {s with tabs := tabs'} := by
  rcases hs with ⟨hds, ha, hloc, hm, _⟩
  exact ⟨hds, ha, hloc, hm, ht⟩

theorem stateSub_tput {s : StL} {i k : Nat} {v : ValL} (hs : StateSub s)
    (hi : i < s.tabs.length) (hv : ValSub v) :
    StateSub {s with tabs := s.tabs.set i ((k, v) :: s.tabs[i]'hi)} := by
  apply stateSub_setTabs hs
  apply tableSub_set_cons (row := [(k, v)]) hi
  · exact hs.2.2.2.2
  · intro kv hkv
    simp only [List.mem_cons] at hkv
    cases hkv with
    | inl h => cases h; exact hv
    | inr h => exact hs.2.2.2.2 _ (List.getElem_mem hi) _ h

def PRLSub : PRL → Prop
  | .ok res s => (∀ v ∈ res, ValSub v) ∧ StateSub s
  | .halt _ => True
  | .fail _ => True

theorem init_sub (pr : Prog) (msize : Nat) (inp : List Nat) :
    StateSub (initL pr msize inp) := by
  refine ⟨by simp [initL, ValSub], by simp [initL, ValSub],
    by simp [initL, ValSub], ?_, by simp [initL, ValSub]⟩
  intro a
  simp [initL, ValSub, loadDataL]

set_option maxHeartbeats 10000000 in
theorem execPrimL_sub {ph : Phys} {p : Prim} {args : List ValL} {s : StL} {o : Origin}
    (hs : StateSub s) (ha : ∀ v ∈ args, ValSub v) :
    PRLSub (execPrimL ph p args s o) := by
  have hq := qProvSub args s o ha
  cases p <;>
    rcases args with _ | ⟨a, _ | ⟨b, _ | ⟨c, _ | ⟨d, _ | ⟨e, _⟩⟩⟩⟩⟩ <;>
    simp [execPrimL, PRLSub, StateSub, TableSub, valSub_tag, valSub_mk,
      valSub_load, valSub_copy, qProvSub, foldProvSub, foldMemSub] at *
  all_goals
    try { simp_all }

theorem stepL_sub {pr : Prog} {ph : Phys} {s t : StL} (hs : StateSub s)
    (h : stepL pr ph s = .next t) : StateSub t := by
  cases hrs : s.rs with
  | nil => simp [stepL, hrs] at h
  | cons f rest =>
    cases hfetch : fetch pr f.word f.pc with
    | none => simp [stepL, hrs, hfetch] at h
    | some ins =>
      cases ins <;>
        simp [stepL, hrs, hfetch, StL.setTop, StateSub, ValSub, tagL] at h ⊢ <;>
        try { simp_all [execPrimL_sub] }

theorem runL_sub (pr : Prog) (ph : Phys) :
    ∀ (n : Nat) (s : StL), StateSub s →
      match runL pr ph n s with
      | .next t => StateSub t
      | _ => True := by
  intro n
  induction n with
  | zero => intro s hs; simp [runL]; exact hs
  | succ n ih =>
      intro s hs
      cases hst : stepL pr ph s with
      | next t =>
          simp [runL, hst]
          exact ih t (stepL_sub hs hst)
      | halt c out => simp [runL, hst]
      | fail e => simp [runL, hst]

theorem lineage_sub_blast (pr : Prog) (ph : Phys) (msize : Nat) (inp : List Nat)
    (n : Nat) (s : StL) (h : runL pr ph n (initL pr msize inp) = .next s) :
    StateSub s := by
  have h0 := runL_sub pr ph n (initL pr msize inp) (init_sub pr msize inp)
  rw [h] at h0
  exact h0

end Sporos
