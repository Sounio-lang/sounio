/-
Lineage semantics for N-21.

This file deliberately lives beside `Step`: `Val.p`, `St.pc`, `Step`, `Labels`,
and the DAG semantics are not changed.  A lineage value records the origins
that made the value, without the branch-context may-set carried by `St.pc`.
-/
import Sporos.LabelsSound

namespace Sporos

/-! ### The parallel value and state -/

structure ValL where
  w : Nat
  d : Prov
deriving DecidableEq, Repr

structure FrameL where
  word : Nat
  pc   : Nat
  locs : List ValL
  base : Nat
  abase : Nat
deriving Repr

structure StL where
  ds    : List ValL
  aux   : List ValL
  rs    : List FrameL
  mem   : Nat → ValL
  msize : Nat
  hp    : Nat
  tabs  : List (List (Nat × ValL))
  inp   : List Nat
  ipos  : Nat
  out   : List (Nat × Prov)
  step  : Nat

inductive PRL where
  | ok (res : List ValL) (s : StL)
  | halt (code : Nat)
  | fail (e : Err)

inductive ResL where
  | next (s : StL)
  | halt (code : Nat) (out : List (Nat × Prov))
  | fail (e : Err)

def tagL (o : Origin) (v : ValL) : ValL := ⟨v.w, v.d ++ [o]⟩

def loadDataL (data : List (List Nat)) : Nat → ValL := fun a =>
  match (data.flatten)[a]? with
  | some b => ⟨b % 256, []⟩
  | none => ⟨0, []⟩

def StL.ld (s : StL) (a n : Nat) : Option (Nat × Prov) :=
  if a + n ≤ s.msize then
    some ((List.range n).foldr (fun i acc => acc * 256 + (s.mem (a + i)).w % 256) 0,
      (List.range n).foldr (fun i acc => (s.mem (a + i)).d ++ acc) [])
  else none

def StL.st (s : StL) (a n v : Nat) (d : Prov) : Option StL :=
  if a + n ≤ s.msize then
    some { s with mem := fun x =>
      if a ≤ x ∧ x < a + n then ⟨v / 256 ^ (x - a) % 256, d⟩ else s.mem x }
  else none

def StL.setTop (s : StL) (f : FrameL) : StL :=
  match s.rs with
  | [] => s
  | _ :: r => { s with rs := f :: r }

def initL (pr : Prog) (msize : Nat) (inp : List Nat) : StL :=
  let locals := match pr.words[pr.main]? with | some m => m.locals | none => 0
  { ds := [], aux := [], rs := [⟨pr.main, 0, List.replicate locals ⟨0, []⟩, 0, 0⟩],
    mem := loadDataL pr.data, msize := msize, hp := pr.data.flatten.length, tabs := [],
    inp := inp, ipos := 0, out := [], step := 0 }

/-! ### Erasure and observable projections -/

def eraseVal (v : ValL) : Val := ⟨v.w, v.d⟩

def eraseFrame (f : FrameL) : Frame :=
  ⟨f.word, f.pc, f.locs.map eraseVal, f.base, f.abase⟩

def eraseState (s : StL) : St :=
  { ds := s.ds.map eraseVal, aux := s.aux.map eraseVal, rs := s.rs.map eraseFrame,
    mem := fun a => eraseVal (s.mem a), msize := s.msize, hp := s.hp,
    tabs := s.tabs.map (List.map fun (k, v) => (k, eraseVal v)), inp := s.inp,
    ipos := s.ipos, out := s.out, pc := [], step := s.step }

def wordsL (vs : List ValL) : List Nat := vs.map ValL.w
def words (vs : List Val) : List Nat := vs.map Val.w

def frameShapeL (f : FrameL) : Nat × Nat × List Nat × Nat × Nat :=
  (f.word, f.pc, wordsL f.locs, f.base, f.abase)

def frameShape (f : Frame) : Nat × Nat × List Nat × Nat × Nat :=
  (f.word, f.pc, words f.locs, f.base, f.abase)

def tabWordsL (t : List (Nat × ValL)) : List (Nat × Nat) := t.map fun (k, v) => (k, v.w)
def tabWords (t : List (Nat × Val)) : List (Nat × Nat) := t.map fun (k, v) => (k, v.w)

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
  step : Nat

def observeL (s : StL) : StateObs :=
  { ds := wordsL s.ds, aux := wordsL s.aux, rs := s.rs.map frameShapeL,
    mem := fun a => (s.mem a).w, msize := s.msize, hp := s.hp,
    tabs := s.tabs.map tabWordsL, inp := s.inp, ipos := s.ipos,
    out := s.out.map Prod.fst, step := s.step }

def observe (s : St) : StateObs :=
  { ds := words s.ds, aux := words s.aux, rs := s.rs.map frameShape,
    mem := fun a => (s.mem a).w, msize := s.msize, hp := s.hp,
    tabs := s.tabs.map tabWords, inp := s.inp, ipos := s.ipos,
    out := s.out.map Prod.fst, step := s.step }

def observePRL : PRL → PR
  | .ok res s => .ok (res.map eraseVal) (eraseState s)
  | .halt c => .halt c
  | .fail e => .fail e

def observeResL : ResL → Nat × List Nat ⊕ (StateObs) ⊕ Err
  | .next s => Sum.inr (Sum.inl (observeL s))
  | .halt c out => Sum.inl (c, out.map Prod.fst)
  | .fail e => Sum.inr (Sum.inr e)

def observeRes : Res → Nat × List Nat ⊕ (StateObs) ⊕ Err
  | .next s => Sum.inr (Sum.inl (observe s))
  | .halt c out => Sum.inl (c, out.map Prod.fst)
  | .fail e => Sum.inr (Sum.inr e)

def coreRel (a : StL) (b : St) : Prop :=
  a.ds.map eraseVal = b.ds ∧ a.aux.map eraseVal = b.aux ∧ a.rs.map eraseFrame = b.rs

def stateRel (a : StL) (b : St) : Prop := coreRel a b ∧ observeL a = observe b

def primRel : PRL → PR → Prop
  | .ok res s, .ok res' s' => res.map ValL.w = res'.map Val.w ∧ stateRel s s'
  | .halt c, .halt c' => c = c'
  | .fail e, .fail e' => e = e'
  | _, _ => False

def resRel : ResL → Res → Prop
  | .next s, .next s' => stateRel s s'
  | .halt c out, .halt c' out' => c = c' ∧ out.map Prod.fst = out'.map Prod.fst
  | .fail e, .fail e' => e = e'
  | _, _ => False

@[simp] theorem observe_eraseState (s : StL) : observeL s = observe (eraseState s) := by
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

theorem stateRel_eraseState (s : StL) : stateRel s (eraseState s) := by
  refine ⟨?_, observe_eraseState s⟩
  simp [coreRel, eraseState]

/-! ### Primitive execution without `St.pc` -/

def tfindL : List (Nat × ValL) → Nat → Option ValL
  | [], _ => none
  | (k, v) :: r, x => if k = x then some v else tfindL r x

def execPrimL (ph : Phys) (p : Prim) (args : List ValL) (s : StL) (o : Origin) : PRL :=
  let q : Prov := args.foldr (fun v acc => v.d ++ acc) [] ++ [o]
  let mk (w : Nat) : ValL := ⟨wrap w, q⟩
  let t := tagL o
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
  | .ld8, [a] => match s.ld a.w 1 with | some (v, d) => .ok [⟨v, q ++ d⟩] s | none => .fail .bounds
  | .ld16, [a] => match s.ld a.w 2 with | some (v, d) => .ok [⟨v, q ++ d⟩] s | none => .fail .bounds
  | .ld32, [a] => match s.ld a.w 4 with | some (v, d) => .ok [⟨v, q ++ d⟩] s | none => .fail .bounds
  | .ld64, [a] => match s.ld a.w 8 with | some (v, d) => .ok [⟨v, q ++ d⟩] s | none => .fail .bounds
  | .st8, [a, v] => match s.st a.w 1 v.w q with | some s' => .ok [] s' | none => .fail .bounds
  | .st16, [a, v] => match s.st a.w 2 v.w q with | some s' => .ok [] s' | none => .fail .bounds
  | .st32, [a, v] => match s.st a.w 4 v.w q with | some s' => .ok [] s' | none => .fail .bounds
  | .st64, [a, v] => match s.st a.w 8 v.w q with | some s' => .ok [] s' | none => .fail .bounds
  | .copy, [n, dst, src] =>
    if src.w + n.w ≤ s.msize ∧ dst.w + n.w ≤ s.msize then
      .ok [] { s with mem := (fun x =>
        if dst.w ≤ x ∧ x < dst.w + n.w then
          ⟨(s.mem (src.w + (x - dst.w))).w, (s.mem (src.w + (x - dst.w))).d ++ q⟩
        else s.mem x) }
    else .fail .bounds
  | .fill, [b, n, dst] =>
    if dst.w + n.w ≤ s.msize then
      .ok [] { s with mem := (fun x => if dst.w ≤ x ∧ x < dst.w + n.w then ⟨b.w % 256, q⟩ else s.mem x) }
    else .fail .bounds
  | .mcmp, [n, y, x] =>
    if x.w + n.w ≤ s.msize ∧ y.w + n.w ≤ s.msize then
      let eqb := (List.range n.w).all fun i => (s.mem (x.w + i)).w % 256 == (s.mem (y.w + i)).w % 256
      let d := (List.range n.w).foldr (fun i acc => (s.mem (x.w + i)).d ++ (s.mem (y.w + i)).d ++ acc) []
      .ok [⟨bool eqb, q ++ d⟩] s
    else .fail .bounds
  | .alloc, [n] =>
    if s.hp + n.w ≤ s.msize then .ok [mk s.hp] { s with hp := s.hp + n.w } else .fail .bounds
  | .mark, [] => .ok [mk s.hp] s
  | .release, [m] => if m.w ≤ s.hp then .ok [] { s with hp := m.w } else .fail .bounds
  | .streq, [l2, a2, l1, a1] =>
    if a1.w + l1.w ≤ s.msize ∧ a2.w + l2.w ≤ s.msize then
      let eqb := l1.w == l2.w && (List.range l1.w).all fun i =>
        (s.mem (a1.w + i)).w % 256 == (s.mem (a2.w + i)).w % 256
      let d := if l1.w = l2.w then
        (List.range l1.w).foldr (fun i acc => (s.mem (a1.w + i)).d ++ (s.mem (a2.w + i)).d ++ acc) [] else []
      .ok [⟨bool eqb, q ++ d⟩] s
    else .fail .bounds
  | .strhash, [l, a] =>
    if a.w + l.w ≤ s.msize then
      let d := (List.range l.w).foldr (fun i acc => (s.mem (a.w + i)).d ++ acc) []
      .ok [⟨wrap (fnv ((List.range l.w).map fun i => (s.mem (a.w + i)).w % 256)), q ++ d⟩] s
    else .fail .bounds
  | .tnew, [] => .ok [mk s.tabs.length] { s with tabs := s.tabs ++ [[]] }
  | .tput, [v, k, tb] =>
    if h : tb.w < s.tabs.length then
      .ok [] { s with tabs := s.tabs.set tb.w ((k.w, ⟨v.w, v.d ++ q⟩) :: s.tabs[tb.w]) }
    else .fail .badTable
  | .tget, [k, tb] =>
    if h : tb.w < s.tabs.length then
      match tfindL s.tabs[tb.w] k.w with
      | some v => .ok [mk 1, ⟨v.w, v.d ++ q⟩] s
      | none => .ok [mk 0, mk 0] s
    else .fail .badTable
  | .getb, [] =>
    match s.inp with
    | [] => .ok [mk (M - 1)] s
    | c :: rest =>
      let oi : Origin := { o with inp := some s.ipos }
      .ok [⟨c % 256, [oi]⟩] { s with inp := rest, ipos := s.ipos + 1 }
  | .putb, [b] => .ok [] { s with out := (b.w % 256, q) :: s.out }
  | .putn, [n] =>
    .ok [] { s with out := ((List.range 8).map fun i => (n.w / 256 ^ i % 256, q)).reverse ++ s.out }
  | .exit, [c] => .halt (c.w % 256)
  | .clock, [] => .ok [mk (ph.clock s.step)] s
  | .core, [] => .ok [mk (ph.core s.step)] s
  | .sensor, [i] => .ok [mk (ph.sensor i.w s.step)] s
  | .provget, [a] => .ok [mk a.d.length, t a] s
  | .confget, [a] => .ok [mk (ph.conf a.d), t a] s
  | .demand, [th, a] => if ph.conf a.d < th.w then .fail .demand else .ok [t a] s
  | _, _ => .fail .underflow

set_option maxHeartbeats 1000000 in
theorem execPrimL_erase {ph : Phys} {p : Prim} {args : List ValL} {s : StL} {o : Origin} :
    primRel (execPrimL ph p args s o)
      (execPrim ph p (args.map eraseVal) (eraseState s) o) := by
  cases p <;>
    rcases args with _ | ⟨a, _ | ⟨b, _ | ⟨c, _ | ⟨d, _ | ⟨e, _⟩⟩⟩⟩⟩ <;>
    simp [execPrimL, execPrim, primRel, stateRel_eraseState, coreRel, stateRel,
      observeL, observe, eraseState, eraseVal, tagL, tag, StL.ld, St.ld, StL.st,
      St.st, tfindL, tfind] <;>
    (try split <;>
      simp_all [stateRel_eraseState, observe_eraseState, wordsL_eraseVal,
        frameShapeL_eraseFrame, tabWordsL_eraseVal])
  case divu.cons.cons.nil =>
    by_cases h : a.w % M = 0 <;>
      simp [h, execPrimL, execPrim, primRel, stateRel_eraseState, coreRel, stateRel,
        observeL, observe, eraseState, eraseVal, tagL, tag, StL.ld, St.ld, StL.st,
        St.st, tfindL, tfind]
  case modu.cons.cons.nil =>
    by_cases h : a.w % M = 0 <;>
      simp [h, execPrimL, execPrim, primRel, stateRel_eraseState, coreRel, stateRel,
        observeL, observe, eraseState, eraseVal, tagL, tag, StL.ld, St.ld, StL.st,
        St.st, tfindL, tfind]
  case divs.cons.cons.nil =>
    by_cases h : a.w % M = 0 <;>
      simp [h, execPrimL, execPrim, primRel, stateRel_eraseState, coreRel, stateRel,
        observeL, observe, eraseState, eraseVal, tagL, tag, StL.ld, St.ld, StL.st,
        St.st, tfindL, tfind]
  case mods.cons.cons.nil =>
    by_cases h : a.w % M = 0 <;>
      simp [h, execPrimL, execPrim, primRel, stateRel_eraseState, coreRel, stateRel,
        observeL, observe, eraseState, eraseVal, tagL, tag, StL.ld, St.ld, StL.st,
        St.st, tfindL, tfind]
  all_goals
    (try split) <;>
      (try simp_all [execPrimL, execPrim, primRel, stateRel_eraseState, coreRel, stateRel,
        observeL, observe, eraseState, eraseVal, tagL, tag, StL.ld, St.ld, StL.st,
        St.st, tfindL, tfind])

/-! ### One step and runs -/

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
      | .lit n => .next (adv { s with ds := ⟨wrap n, [o]⟩ :: s.ds })
      | .str i =>
        match pr.data[i]? with
        | none => .fail .bounds
        | some d =>
          let addr := ((pr.data.take i).map List.length).foldl (· + ·) 0
          .next (adv { s with ds := ⟨d.length, [o]⟩ :: ⟨addr, [o]⟩ :: s.ds })
      | .pick n =>
        match s.ds[n]? with
        | none => .fail .underflow
        | some v => .next (adv { s with ds := tagL o v :: s.ds })
      | .tor =>
        match s.ds with
        | [] => .fail .underflow
        | v :: r => .next (adv { s with ds := r, aux := tagL o v :: s.aux })
      | .fromr =>
        match s.aux with
        | [] => .fail .auxUnderflow
        | v :: r => .next (adv { s with aux := r, ds := tagL o v :: s.ds })
      | .rfetch =>
        match s.aux with
        | [] => .fail .auxUnderflow
        | v :: _ => .next (adv { s with ds := tagL o v :: s.ds })
      | .locget i =>
        match f.locs[i]? with
        | none => .fail .badLocal
        | some v => .next (adv { s with ds := tagL o v :: s.ds })
      | .locset i =>
        match s.ds with
        | [] => .fail .underflow
        | v :: r =>
          if i < f.locs.length then
            .next ({ s with ds := r }.setTop { f with pc := f.pc + 1, locs := f.locs.set i (tagL o v) })
          else .fail .badLocal
      | .jmp t => .next (s.setTop { f with pc := t })
      | .jz t =>
        match s.ds with
        | [] => .fail .underflow
        | c :: r => .next ({ s with ds := r }.setTop { f with pc := if c.w % M = 0 then t else f.pc + 1 })
      | .jnz t =>
        match s.ds with
        | [] => .fail .underflow
        | c :: r => .next ({ s with ds := r }.setTop { f with pc := if c.w % M = 0 then f.pc + 1 else t })
      | .call w =>
        match pr.words[w]? with
        | none => .fail .badWord
        | some wd =>
          if s.ds.length < wd.ins then .fail .underflow else
          let callee : FrameL := ⟨w, 0, List.replicate wd.locals ⟨0, [o]⟩,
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

theorem stepL_erase (pr : Prog) (ph : Phys) (s : StL) :
    resRel (stepL pr ph s) (step pr ph (eraseState s)) := by
  cases hrs : s.rs with
  | nil =>
      have hsr : (eraseState s).rs = [] := by simp [eraseState, hrs]
      simp [stepL, step, hrs, hsr, resRel, eraseState]
  | cons f rest =>
    cases hfetch : fetch pr f.word f.pc with
    | none =>
      have hsr : (eraseState s).rs = eraseFrame f :: rest.map eraseFrame := by
        simp [eraseState, hrs]
      have hfetch' : fetch pr (eraseFrame f).word (eraseFrame f).pc = none := by
        simpa [eraseFrame] using hfetch
      simp [stepL, step, hrs, hsr, hfetch, hfetch', resRel]
    | some ins =>
      have hsr : (eraseState s).rs = eraseFrame f :: rest.map eraseFrame := by
        simp [eraseState, hrs]
      have hfetch' : fetch pr (eraseFrame f).word (eraseFrame f).pc = some ins := by
        simpa [eraseFrame] using hfetch
      cases ins <;>
        simp [stepL, step, hrs, hsr, hfetch, hfetch', resRel, primRel, stateRel_eraseState,
          coreRel, stateRel, observeL, observe, eraseState, eraseVal,
          eraseFrame, tagL, tag, execPrimL_erase, StL.ld, St.ld, StL.st, St.st,
          StL.setTop, St.setTop,
          tfindL, tfind]
      case prim p =>
        by_cases hu : s.ds.length < p.eff.1
        · simp [stepL, step, hrs, hsr, hfetch, hfetch', hu, resRel]
        · have hprim := (execPrimL_erase (ph := ph) (p := p)
            (args := s.ds.take p.eff.1) (s := {s with step := s.step + 1})
            (o := ⟨none, f.word, f.pc, ph.core s.step⟩))
          have hnot : ¬ s.ds.length < p.eff.1 := Nat.not_lt.mpr hu
          cases hL : execPrimL ph p (s.ds.take p.eff.1)
              {s with step := s.step + 1} ⟨none, f.word, f.pc, ph.core s.step⟩ <;>
          cases hO : execPrim ph p ((s.ds.take p.eff.1).map eraseVal)
                (eraseState {s with step := s.step + 1})
                ⟨none, f.word, f.pc, ph.core s.step⟩ <;>
            simp_all [stepL, step, hrs, hsr, hfetch, hfetch', hu, hL, hO,
              hnot, hprim, primRel, resRel, stateRel, coreRel, observeL, observe,
              eraseState, eraseVal, eraseFrame, tagL, tag, StL.ld, St.ld,
              StL.st, St.st, StL.setTop, St.setTop, tfindL, tfind]
          case neg.ok.ok resL sL resO sO =>
            cases hrs' : sL.rs <;>
              simp_all [stepL, step, hrs, hsr, hfetch, hfetch', hu, hnot, hL, hO,
                hprim, primRel, resRel, stateRel, coreRel, observeL, observe,
                eraseState, eraseVal, eraseFrame, tagL, tag, StL.ld, St.ld,
                StL.st, St.st, StL.setTop, St.setTop, tfindL, tfind]
      case str i =>
        cases hdata : pr.data[i]? <;>
          simp_all [stepL, step, hrs, hsr, hfetch, hfetch', resRel,
            eraseState, eraseVal, eraseFrame, StL.setTop, St.setTop]

/-! ### Label soundness on lineage states -/

namespace Labels

open Sporos

/-- The existing label invariant read through a lineage state's words, stacks,
    frames and locals.  Since `LInv` never inspects `St.pc`, this is the exact
    invariant needed for the parallel semantics. -/
def LInvL (sigs : List Sig) (pr : Prog) (s : StL) : Prop :=
  LInv sigs pr (eraseState s)

def InvL (pr : Prog) (s : StL) : Prop := Inv pr (eraseState s)

theorem erase_initL (pr : Prog) (msize : Nat) (inp : List Nat) :
    eraseState (initL pr msize inp) = init pr msize inp := by
  cases pr with
  | mk words data main =>
    simp only [eraseState, initL, init, St.mk.injEq]
    have hmem : (fun a => eraseVal (loadDataL data a)) = loadData data := by
      funext a
      unfold loadDataL loadData
      split <;> simp_all [eraseVal]
    rw [hmem]
    simp [eraseFrame, eraseVal]
    all_goals rfl

theorem inv_coreRel_iff {pr : Prog} {s : StL} {t : St}
    (h : coreRel s t) : Inv pr t ↔ InvL pr s := by
  rcases h with ⟨hds, haux, hrs⟩
  unfold Inv InvL eraseState
  rw [hds, haux, hrs]
  rfl

theorem linv_coreRel_iff {sigs : List Sig} {pr : Prog} {s : StL} {t : St}
    (h : coreRel s t) : LInv sigs pr t ↔ LInvL sigs pr s := by
  rcases h with ⟨hds, haux, hrs⟩
  unfold LInv LInvL eraseState
  rw [hds, haux, hrs]
  rfl

theorem stepL_inv {sigs : List Sig} {pr : Prog} (ph : Phys)
    (hp : checkProg pr = true) (hl : labelsOk sigs pr = true)
    {s t : StL} (hi : InvL pr s) (hL : LInvL sigs pr s)
    (hst : stepL pr ph s = .next t) :
    InvL pr t ∧ LInvL sigs pr t := by
  cases hs : step pr ph (eraseState s) with
  | next u =>
    have hr := stepL_erase pr ph s
    rw [hst, hs] at hr
    have hu : Inv pr u := by
      have hsafe := step_safe pr ph hp (eraseState s) hi
      rw [hs] at hsafe
      exact hsafe
    exact ⟨(inv_coreRel_iff hr.1).mp hu,
      (linv_coreRel_iff hr.1).mp (step_labels ph hp hl hi hL hs)⟩
  | halt c out =>
    have hr := stepL_erase pr ph s
    rw [hst, hs] at hr
    cases hr
  | fail e =>
    have hr := stepL_erase pr ph s
    rw [hst, hs] at hr
    cases hr

theorem runL_labels_from {sigs : List Sig} {pr : Prog} (ph : Phys)
    (hp : checkProg pr = true) (hl : labelsOk sigs pr = true) :
    ∀ (n : Nat) (s : StL), InvL pr s → LInvL sigs pr s →
      ∀ s', runL pr ph n s = .next s' → LInvL sigs pr s' := by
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
    cases hs : stepL pr ph s with
    | next t =>
      rw [hs] at h
      have ht := stepL_inv ph hp hl hi hL hs
      exact ih t ht.1 ht.2 s' h
    | halt c out =>
      rw [hs] at h
      cases h
    | fail e =>
      rw [hs] at h
      cases h

/-- **Lineage soundness.**  Every bit of every accepted analysis mask is the
    class of an origin in the slot's lineage list `d`. -/
theorem labels_sound_lineage (pr : Prog) (ph : Phys) (sigs : List Sig)
    (hp : checkProg pr = true) (hl : labelsOk sigs pr = true)
    (msize : Nat) (inp : List Nat) (n : Nat) (s : StL)
    (h : runL pr ph n (initL pr msize inp) = .next s) : LInvL sigs pr s := by
  apply runL_labels_from ph hp hl n (initL pr msize inp)
    (by simpa [InvL, erase_initL] using init_inv pr hp msize inp)
    (by simpa [LInvL, erase_initL] using init_linv hp hl msize inp)
    s h

end Labels

/-!
The one-step erasure theorem above is deliberately stated from
`eraseState s`, whose context label is empty.  It cannot be iterated against
the existing `run`: after a taken branch, `Step` appends the branch label to
`St.pc`, and the epistemic primitives `provget`, `confget`, and `demand` inspect
the resulting provenance.  `Lineage` intentionally does not put that context
label in `ValL.d`.  Thus the requested unconditional all-`n` simulation for
arbitrary `Phys` is not a theorem of these definitions.  `LineageTest` records
a concrete counterexample rather than hiding the gap behind an axiom.
-/

end Sporos
