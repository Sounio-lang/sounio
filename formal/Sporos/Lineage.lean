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

theorem eraseState_setTop (s : StL) (f : FrameL) :
    eraseState (s.setTop f) = (eraseState s).setTop (eraseFrame f) := by
  cases hrs : s.rs <;> simp [StL.setTop, St.setTop, hrs, eraseState, eraseFrame]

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

theorem erase_copy_state (s : StL) (n dst src : Nat) (qp qd : Prov) :
    eraseState {s with mem := (fun x =>
      if dst ≤ x ∧ x < dst + n then
        ⟨(s.mem (src + (x - dst))).w,
          (s.mem (src + (x - dst))).p ++ qp,
          (s.mem (src + (x - dst))).d ++ qd⟩
      else s.mem x)} =
    {eraseState s with mem := (fun x =>
      if dst ≤ x ∧ x < dst + n then
        ⟨((eraseState s).mem (src + (x - dst))).w,
          ((eraseState s).mem (src + (x - dst))).p ++ qp⟩
      else (eraseState s).mem x)} := by
  cases s
  simp only [eraseState, eraseVal]
  congr 1
  funext x
  by_cases h : dst ≤ x ∧ x < dst + n <;> simp [h, eraseVal]

theorem erase_fill_state (s : StL) (n dst : Nat) (w : Nat) (qp qd : Prov) :
    eraseState {s with mem := (fun x =>
      if dst ≤ x ∧ x < dst + n then ⟨w % 256, qp, qd⟩ else s.mem x)} =
    {eraseState s with mem := (fun x =>
      if dst ≤ x ∧ x < dst + n then ⟨w % 256, qp⟩ else (eraseState s).mem x)} := by
  cases s
  simp only [eraseState, eraseVal]
  congr 1
  funext x
  by_cases h : dst ≤ x ∧ x < dst + n <;> simp [h, eraseVal]

def erasePRL : PRL → PR
  | .ok res s => .ok (res.map eraseVal) (eraseState s)
  | .halt c => .halt c
  | .fail e => .fail e

theorem erase_copy_res (s : StL) (n dst src : Nat) (qp qd : Prov) :
    erasePRL (.ok [] {s with mem := (fun x =>
      if dst ≤ x ∧ x < dst + n then
        ⟨(s.mem (src + (x - dst))).w,
          (s.mem (src + (x - dst))).p ++ qp,
          (s.mem (src + (x - dst))).d ++ qd⟩
      else s.mem x)}) =
    .ok [] {eraseState s with mem := (fun x =>
      if dst ≤ x ∧ x < dst + n then
        ⟨((eraseState s).mem (src + (x - dst))).w,
          ((eraseState s).mem (src + (x - dst))).p ++ qp⟩
      else (eraseState s).mem x)} := by
  simpa [erasePRL] using
    congrArg (fun t : St => PR.ok [] t) (erase_copy_state s n dst src qp qd)

theorem erase_fill_res (s : StL) (n dst : Nat) (w : Nat) (qp qd : Prov) :
    erasePRL (.ok [] {s with mem := (fun x =>
      if dst ≤ x ∧ x < dst + n then ⟨w % 256, qp, qd⟩ else s.mem x)}) =
    .ok [] {eraseState s with mem := (fun x =>
      if dst ≤ x ∧ x < dst + n then ⟨w % 256, qp⟩ else (eraseState s).mem x)} := by
  simpa [erasePRL] using
    congrArg (fun t : St => PR.ok [] t) (erase_fill_state s n dst w qp qd)

@[simp] theorem erasePRL_ite (q : Prop) [Decidable q] (x y : PRL) :
    erasePRL (if q then x else y) = if q then erasePRL x else erasePRL y := by
  split <;> rfl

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

theorem erase_tabs_get (s : StL) (i : Nat) (h : i < s.tabs.length) :
    (eraseState s).tabs[i]'(by simpa [eraseState] using h) =
      (s.tabs[i]'h).map (fun (k, v) => (k, eraseVal v)) := by
  simp [eraseState, List.getElem_map]

theorem erase_ld (s : StL) (a n : Nat) :
    (s.ld a n).map (fun (w, p, d) => (w, p)) =
      (eraseState s).ld a n := by
  simp [StL.ld, St.ld, eraseState, eraseVal]

theorem erase_ld_some (s : StL) (a n v : Nat) (p d : Prov)
    (h : s.ld a n = some (v, p, d)) :
    (eraseState s).ld a n = some (v, p) := by
  have h' := congrArg (fun z => z.map (fun (w, p, d) => (w, p))) h
  rw [erase_ld] at h'
  simpa using h'

theorem erase_ld_none (s : StL) (a n : Nat) (h : s.ld a n = none) :
    (eraseState s).ld a n = none := by
  have h' := congrArg (fun z => z.map (fun (w, p, d) => (w, p))) h
  rw [erase_ld] at h'
  simpa using h'

@[simp] theorem erase_ld_rev (s : StL) (a n : Nat) :
    (eraseState s).ld a n =
      (s.ld a n).map (fun (w, p, d) => (w, p)) := by
  symm
  exact erase_ld s a n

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

theorem erase_st_some (s : StL) (a n v : Nat) (p d : Prov) (s' : StL)
    (h : s.st a n v p d = some s') :
    (eraseState s).st a n v p = some (eraseState s') := by
  have h' := congrArg (fun z => z.map eraseState) h
  rw [erase_st] at h'
  simpa using h'

theorem erase_st_none (s : StL) (a n v : Nat) (p d : Prov)
    (h : s.st a n v p d = none) :
    (eraseState s).st a n v p = none := by
  have h' := congrArg (fun z => z.map eraseState) h
  rw [erase_st] at h'
  simpa using h'

@[simp] theorem erase_st_rev (s : StL) (a n v : Nat) (p d : Prov) :
    (eraseState s).st a n v p = (s.st a n v p d).map eraseState := by
  symm
  exact erase_st s a n v p d

theorem erase_st_exec (s : StL) (a n v : Nat) (p d : Prov) :
    erasePRL (match s.st a n v p d with
      | some s' => PRL.ok [] s'
      | none => PRL.fail .bounds) =
      match (eraseState s).st a n v p with
      | some s' => PR.ok [] s'
      | none => PR.fail .bounds := by
  have he := erase_st s a n v p d
  rw [← he]
  cases h : s.st a n v p d <;> simp [h, erasePRL]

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

set_option maxHeartbeats 1000000 in
theorem execPrimL_erase {ph : Phys} {p : Prim} {args : List ValL} {s : StL} {o : Origin} :
    erasePRL (execPrimL ph p args s o) =
      execPrim ph p (args.map eraseVal) (eraseState s) o := by
  have htabs : (eraseState s).tabs.length = s.tabs.length := by
    simp [eraseState]
  cases p <;>
    rcases args with _ | ⟨a, _ | ⟨b, _ | ⟨c, _ | ⟨d, _ | ⟨e, _⟩⟩⟩⟩⟩ <;>
    simp [execPrimL, execPrim, eraseState_pc, eraseVal, eraseVal_tagL, tagL, tag,
      erasePRL_ite, erase_st_exec, erase_copy_state, erase_fill_state,
      erase_copy_res, erase_fill_res,
      tfindL, tfind, tfindL_erase, erase_tabs_get, List.getElem_map, St.mk.injEq,
      htabs] <;>
    (try split) <;>
    simp_all [erasePRL, eraseVal, eraseVal_tagL, tagL, tag, erasePRL_ite,
      tfindL_erase, erase_ld_some, erase_ld_none, erase_st_some,
      erase_st_none, erase_ld_rev, erase_st_rev, erase_copy_state, erase_fill_state,
      erase_copy_res, erase_fill_res]
  all_goals
    try { subst_vars }
    try { rw [erase_copy_state] }
    try { rw [erase_fill_state] }
    try { split }
    try { simp_all [erasePRL, eraseVal, eraseVal_tagL, tagL, tag,
      erasePRL_ite, erase_ld_some, erase_ld_none, erase_st_some, erase_st_none,
      erase_copy_state, erase_fill_state, erase_copy_res, erase_fill_res,
      erase_tabs_get, List.getElem_map, St.mk.injEq, htabs] }
    try { congr 1 <;> simp_all [eraseState, eraseVal, List.map_append,
      List.getElem_map, erase_tabs_get, St.mk.injEq, htabs] }
    try { congr 1; funext x; simp [eraseState, eraseVal]; split <;> rfl }
    try { funext x; simp_all [eraseState, eraseVal] }
  case tget.cons.cons.nil.isTrue =>
    have htab : (eraseState s).tabs[b.w] =
        (s.tabs[b.w]).map (fun (k, v) => (k, eraseVal v)) := by
      simp [eraseState, List.getElem_map]
    have hmap := tfindL_erase (s.tabs[b.w]) a.w
    cases hfind : tfindL s.tabs[b.w] a.w with
    | none =>
        have hfind' : tfind (eraseState s).tabs[b.w] a.w = none := by
          simpa [htab, hfind] using hmap.symm
        simp [hfind, hfind', erasePRL, eraseVal, tagL]
    | some v =>
        have hfind' : tfind (eraseState s).tabs[b.w] a.w = some (eraseVal v) := by
          simpa [htab, hfind] using hmap.symm
        simp [hfind, hfind', erasePRL, eraseVal, tagL]

def primStepL (ph : Phys) (p : Prim) (f : FrameL) (s : StL) (o : Origin) : ResL :=
  let k := p.eff.1
  let adv (s : StL) : StL := s.setTop { f with pc := f.pc + 1 }
  if s.ds.length < k then .fail .underflow else
  match execPrimL ph p (s.ds.take k) s o with
  | .ok res s' => .next (adv { s' with ds := res ++ s.ds.drop k })
  | .halt c => .halt c s.out
  | .fail e => .fail e

def primStep (ph : Phys) (p : Prim) (f : Frame) (s : St) (o : Origin) : Res :=
  let k := p.eff.1
  let adv (s : St) : St := s.setTop { f with pc := f.pc + 1 }
  if s.ds.length < k then .fail .underflow else
  match execPrim ph p (s.ds.take k) s o with
  | .ok res s' => .next (adv { s' with ds := res ++ s.ds.drop k })
  | .halt c => .halt c s.out
  | .fail e => .fail e

theorem primStepL_erase (ph : Phys) (p : Prim) (f : FrameL) (s : StL) (o : Origin) :
    eraseResL (primStepL ph p f s o) =
      primStep ph p (eraseFrame f) (eraseState s) o := by
  by_cases hk : s.ds.length < p.eff.1
  · have hk' : (eraseState s).ds.length < p.eff.1 := by
      simpa [eraseState] using hk
    simp [primStepL, primStep, eraseResL, hk, hk']
  · have hk' : ¬ (eraseState s).ds.length < p.eff.1 := by
      simpa [eraseState] using hk
    have he : execPrim ph p (List.take p.eff.1 (eraseState s).ds) (eraseState s) o =
        erasePRL (execPrimL ph p (s.ds.take p.eff.1) s o) := by
      simpa [eraseState, List.map_take] using
        (execPrimL_erase (ph := ph) (p := p) (args := s.ds.take p.eff.1)
          (s := s) (o := o)).symm
    simp only [primStepL, primStep, hk, hk', if_false]
    rw [he]
    cases h : execPrimL ph p (s.ds.take p.eff.1) s o with
    | ok res s' =>
        cases hrs' : s'.rs <;>
          simp [h, erasePRL, eraseResL, eraseState_setTop, eraseState,
            StL.setTop, St.setTop, hrs', eraseFrame, eraseVal,
            List.map_take, List.map_drop] <;> rfl
    | halt c => simp [h, erasePRL, eraseResL, eraseState]
    | fail e => simp [h, erasePRL, eraseResL]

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
        primStepL ph p f s o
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
      cases ins
      case prim p =>
        let s1 : StL := {s with step := s.step + 1}
        let o : Origin := ⟨none, f.word, f.pc, ph.core s.step⟩
        simp only [stepL, step, eraseResL, eraseState, eraseVal, eraseFrame,
          StL.setTop, St.setTop, hrs, hfetch, hfetch', s1, o,
          List.map, List.map_cons]
        simpa [primStep, eraseResL, eraseState, eraseVal, eraseFrame, List.map, List.map_cons, StL.setTop, St.setTop,
          s1, o, hrs] using primStepL_erase ph p f s1 o
      case str i =>
        cases hdata : pr.data[i]? <;>
          simp [stepL, step, eraseResL, eraseState, eraseVal, eraseFrame,
            StL.setTop, St.setTop, hrs, hfetch, hfetch', hdata,
            List.map_append, List.map_drop, List.map_take]
      case lit n =>
        simp [stepL, step, eraseResL, eraseState, eraseVal, eraseFrame,
          StL.setTop, St.setTop, hrs, hfetch, hfetch', List.map_append]
      case pick n =>
        cases hv : s.ds[n]? <;>
          simp [stepL, step, eraseResL, eraseState, eraseVal, eraseFrame,
            StL.setTop, St.setTop, hrs, hfetch, hfetch', hv,
            List.getElem_map, eraseVal_tagL] <;> rfl
      case tor =>
        cases hds : s.ds <;>
          simp [stepL, step, eraseResL, eraseState, eraseVal, eraseFrame,
            StL.setTop, St.setTop, hrs, hfetch, hfetch', hds, eraseVal_tagL] <;> rfl
      case fromr =>
        cases ha : s.aux <;>
          simp [stepL, step, eraseResL, eraseState, eraseVal, eraseFrame,
            StL.setTop, St.setTop, hrs, hfetch, hfetch', ha, eraseVal_tagL] <;> rfl
      case rfetch =>
        cases ha : s.aux <;>
          simp [stepL, step, eraseResL, eraseState, eraseVal, eraseFrame,
            StL.setTop, St.setTop, hrs, hfetch, hfetch', ha, eraseVal_tagL] <;> rfl
      case locget i =>
        cases hv : f.locs[i]? <;>
          simp [stepL, step, eraseResL, eraseState, eraseVal, eraseFrame,
            StL.setTop, St.setTop, hrs, hfetch, hfetch', hv,
            List.getElem_map, eraseVal_tagL] <;> rfl
      case locset i =>
        cases hds : s.ds with
        | nil => simp [stepL, step, eraseResL, eraseState, eraseVal, eraseFrame,
            StL.setTop, St.setTop, hrs, hfetch, hfetch', hds]
        | cons v r =>
          by_cases hi : i < f.locs.length <;>
            simp [stepL, step, eraseResL, eraseState, eraseVal, eraseFrame,
              StL.setTop, St.setTop, hrs, hfetch, hfetch', hds, hi,
              List.map_set, eraseVal_tagL] <;> rfl
      case jmp t =>
        simp [stepL, step, eraseResL, eraseState, eraseVal, eraseFrame,
          StL.setTop, St.setTop, hrs, hfetch, hfetch']
      case jz t =>
        cases hds : s.ds with
        | nil => simp [stepL, step, eraseResL, eraseState, eraseVal, eraseFrame,
            StL.setTop, St.setTop, hrs, hfetch, hfetch', hds]
        | cons v r =>
          by_cases hz : v.w % M = 0 <;>
            simp [stepL, step, eraseResL, eraseState, eraseVal, eraseFrame,
              StL.setTop, St.setTop, hrs, hfetch, hfetch', hds, hz, eraseVal_tagL]
      case jnz t =>
        cases hds : s.ds with
        | nil => simp [stepL, step, eraseResL, eraseState, eraseVal, eraseFrame,
            StL.setTop, St.setTop, hrs, hfetch, hfetch', hds]
        | cons v r =>
          by_cases hz : v.w % M = 0 <;>
            simp [stepL, step, eraseResL, eraseState, eraseVal, eraseFrame,
              StL.setTop, St.setTop, hrs, hfetch, hfetch', hds, hz, eraseVal_tagL]
      case call w =>
        cases hw : pr.words[w]? with
        | none => simp [stepL, step, eraseResL, eraseState, eraseVal, eraseFrame,
            StL.setTop, St.setTop, hrs, hfetch, hfetch', hw]
        | some wd =>
          by_cases hi : s.ds.length < wd.ins <;>
            simp [stepL, step, eraseResL, eraseState, eraseVal, eraseFrame,
              StL.setTop, St.setTop, hrs, hfetch, hfetch', hw, hi,
              List.map_cons]
      case ret =>
        cases rest <;>
          simp [stepL, step, eraseResL, eraseState, eraseVal, eraseFrame,
            StL.setTop, St.setTop, hrs, hfetch, hfetch']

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

theorem valSub_mk_context {qp qd pc : Prov} {o : Origin} {w : Nat}
    (hqd : qd ++ [o] ⊆ qp ++ pc ++ [o]) :
    ValSub ⟨wrap w, qp ++ pc ++ [o], qd ++ [o]⟩ := hqd

theorem valSub_raw {w : Nat} {qp qd : Prov} (hqd : qd ⊆ qp) :
    ValSub ⟨w, qp, qd⟩ := hqd

theorem valSub_load {qp qd pm dm : Prov} {w : Nat} (hqd : qd ⊆ qp) (hdm : dm ⊆ pm) :
    ValSub ⟨w, qp ++ pm, qd ++ dm⟩ :=
  subset_append_of_subset hqd hdm

theorem valSub_copy {qp qd vp vd : Prov} {w : Nat} (hvd : vd ⊆ vp) (hqd : qd ⊆ qp) :
    ValSub ⟨w, vp ++ qp, vd ++ qd⟩ :=
  subset_append_of_subset hvd hqd

theorem valSub_get {vs : List ValL} {i : Nat} {v : ValL}
    (hvs : ∀ u ∈ vs, ValSub u) (h : vs[i]? = some v) : ValSub v :=
  hvs v (List.mem_of_getElem? h)

theorem valSub_set {vs : List ValL} {i : Nat} {v : ValL}
    (hi : i < vs.length) (hv : ValSub v) (hvs : ∀ u ∈ vs, ValSub u) :
    ∀ u ∈ vs.set i v, ValSub u := by
  intro u hu
  obtain hmem | heq := List.mem_or_eq_of_mem_set hu
  · exact hvs u hmem
  · cases heq
    exact hv

theorem foldMemSub (s : StL) (is : List Nat) (hs : ∀ a, ValSub (s.mem a)) :
    ((is.foldr (fun i acc => (s.mem i).d ++ acc) [])) ⊆
      (is.foldr (fun i acc => (s.mem i).p ++ acc) []) := by
  induction is with
  | nil => simp
  | cons i is ih =>
      simp only [List.foldr]
      apply subset_append_of_subset (hs i)
      exact ih

theorem foldMemSubAt (s : StL) (is : List Nat) (base : Nat)
    (hs : ∀ a, ValSub (s.mem a)) :
    (is.foldr (fun i acc => (s.mem (base + i)).d ++ acc) []) ⊆
      (is.foldr (fun i acc => (s.mem (base + i)).p ++ acc) []) := by
  induction is with
  | nil => simp
  | cons i is ih =>
      simp only [List.foldr]
      apply subset_append_of_subset (hs (base + i))
      exact ih

theorem foldMemFlatD (s : StL) (is : List Nat) (base : Nat) :
    (is.map (fun i => (s.mem (base + i)).d)).flatten =
      is.foldr (fun i acc => (s.mem (base + i)).d ++ acc) [] := by
  induction is with
  | nil => rfl
  | cons i is ih =>
      simp only [List.map, List.flatten, List.foldr, ih]
      rfl

theorem foldMemFlatP (s : StL) (is : List Nat) (base : Nat) :
    (is.map (fun i => (s.mem (base + i)).p)).flatten =
      is.foldr (fun i acc => (s.mem (base + i)).p ++ acc) [] := by
  induction is with
  | nil => rfl
  | cons i is ih =>
      simp only [List.map, List.flatten, List.foldr, ih]
      rfl

theorem foldMemFlatSub (s : StL) (is : List Nat) (base : Nat)
    (hs : ∀ a, ValSub (s.mem a)) :
    (is.map (fun i => (s.mem (base + i)).d)).flatten ⊆
      (is.map (fun i => (s.mem (base + i)).p)).flatten := by
  rw [foldMemFlatD, foldMemFlatP]
  exact foldMemSubAt s is base hs

theorem foldMemPairSub (s : StL) (is : List Nat) (x y : Nat)
    (hs : ∀ a, ValSub (s.mem a)) :
    (is.foldr (fun i acc => (s.mem (x + i)).d ++ (s.mem (y + i)).d ++ acc) []) ⊆
      (is.foldr (fun i acc => (s.mem (x + i)).p ++ (s.mem (y + i)).p ++ acc) []) := by
  induction is with
  | nil => simp
  | cons i is ih =>
      simp only [List.foldr]
      apply subset_append_of_subset
      · exact subset_append_of_subset (hs (x + i)) (hs (y + i))
      · exact ih

theorem tableSub_findL {row : List (Nat × ValL)} (hr : ∀ kv ∈ row, ValSub kv.2)
    {k : Nat} {v : ValL} (h : tfindL row k = some v) : ValSub v := by
  induction row with
  | nil => simp [tfindL] at h
  | cons kv row ih =>
      by_cases hk : kv.1 = k
      · simp [tfindL, hk] at h
        cases h
        exact hr kv (by simp)
      · have h' : tfindL row k = some v := by simpa [tfindL, hk] using h
        exact ih (by
          intro kv hkv
          exact hr kv (by simp [hkv])) h'

theorem qProvSub (args : List ValL) (s : StL) (o : Origin)
    (ha : ∀ v ∈ args, ValSub v) :
    (args.foldr (fun v acc => v.d ++ acc) []) ++ [o] ⊆
      (args.foldr (fun v acc => v.p ++ acc) []) ++ s.pc ++ [o] := by
  apply subset_append_of_subset
  · exact List.Subset.trans (foldProvSub args ha) (List.subset_append_left _ _)
  · exact List.Subset.refl _

theorem primSub (args : List ValL) (s : StL) (o : Origin) (w : Nat)
    (ha : ∀ v ∈ args, ValSub v) (hs : StateSub s) :
    ValSub ⟨wrap w, (args.foldr (fun v acc => v.p ++ acc) []) ++ s.pc ++ [o],
      (args.foldr (fun v acc => v.d ++ acc) []) ++ [o]⟩ ∧ StateSub s := by
  exact ⟨valSub_mk_context (qProvSub args s o ha), hs⟩

theorem primSub2 (a b : ValL) (s : StL) (o : Origin) (w : Nat)
    (ha : ValSub a) (hb : ValSub b) (hs : StateSub s) :
    ValSub ⟨wrap w, a.p ++ (b.p ++ (s.pc ++ [o])), a.d ++ (b.d ++ [o])⟩ ∧
      StateSub s := by
  simpa [List.append_assoc] using primSub [a, b] s o w (by simp [ha, hb]) hs

theorem primSub1 (a : ValL) (s : StL) (o : Origin) (w : Nat)
    (ha : ValSub a) (hs : StateSub s) :
    ValSub ⟨wrap w, a.p ++ (s.pc ++ [o]), a.d ++ [o]⟩ ∧ StateSub s := by
  simpa [List.append_assoc] using primSub [a] s o w (by simp [ha]) hs

theorem primSub0 (s : StL) (o : Origin) (w : Nat) (hs : StateSub s) :
    ValSub ⟨wrap w, s.pc ++ [o], [o]⟩ ∧ StateSub s := by
  simpa [List.append_assoc] using primSub [] s o w (by simp) hs

theorem stateSub_setMem {s : StL} {mem' : Nat → ValL} (hs : StateSub s)
    (hm : ∀ a, ValSub (mem' a)) : StateSub {s with mem := mem'} := by
  rcases hs with ⟨hds, ha, hloc, _, htab⟩
  exact ⟨hds, ha, hloc, hm, htab⟩

theorem stateSub_memMap {s : StL} (hs : StateSub s) (mem' : Nat → ValL)
    (hm : ∀ a, ValSub (mem' a)) : StateSub {s with mem := mem'} := by
  exact stateSub_setMem hs hm

theorem valSub_ld {s : StL} {a : ValL} {n v : Nat} {pm dm : Prov} {o : Origin}
    (ha : ValSub a) (hm : ∀ x, ValSub (s.mem x))
    (h : s.ld a.w n = some (v, pm, dm)) :
    ValSub ⟨v, a.p ++ (s.pc ++ o :: pm), a.d ++ o :: dm⟩ := by
  have hq := qProvSub [a] s o (by simp [ha])
  have hp := foldMemSubAt s (List.range n) a.w hm
  unfold StL.ld at h
  split at h
  · simp only [Option.some.injEq] at h
    rcases h with ⟨rfl, rfl, rfl⟩
    simpa [List.append_assoc] using valSub_load hq hp
  · simp_all

theorem stateSub_copy {s : StL} (hs : StateSub s) {n dst src : Nat}
    {qp qd : Prov} (hqd : qd ⊆ qp) :
    StateSub {s with mem := (fun x =>
      if dst ≤ x ∧ x < dst + n then
        ⟨(s.mem (src + (x - dst))).w,
          (s.mem (src + (x - dst))).p ++ qp,
          (s.mem (src + (x - dst))).d ++ qd⟩
      else s.mem x)} := by
  apply stateSub_memMap hs
  · intro x
    by_cases hx : dst ≤ x ∧ x < dst + n
    · simp [hx]
      exact valSub_copy (hs.2.2.2.1 (src + (x - dst))) hqd
    · simp [hx]
      exact hs.2.2.2.1 x

theorem stateSub_fill {s : StL} (hs : StateSub s) {n dst w : Nat}
    {qp qd : Prov} (hqd : qd ⊆ qp) :
    StateSub {s with mem := (fun x =>
      if dst ≤ x ∧ x < dst + n then ⟨w % 256, qp, qd⟩ else s.mem x)} := by
  apply stateSub_memMap hs
  · intro x
    by_cases hx : dst ≤ x ∧ x < dst + n
    · simp [hx]
      exact valSub_raw hqd
    · simp [hx]
      exact hs.2.2.2.1 x

theorem stateSub_out {s : StL} (hs : StateSub s) (out' : List (Nat × Prov)) :
    StateSub {s with out := out'} := hs

theorem stateSub_ds {s : StL} (hs : StateSub s) (ds' : List ValL)
    (hd' : ∀ v ∈ ds', ValSub v) :
    StateSub {s with ds := ds'} := by
  rcases hs with ⟨_, ha, hl, hm, ht⟩
  exact ⟨hd', ha, hl, hm, ht⟩

theorem stateSub_aux {s : StL} (hs : StateSub s) (aux' : List ValL)
    (ha' : ∀ v ∈ aux', ValSub v) :
    StateSub {s with aux := aux'} := by
  rcases hs with ⟨hd, _, hl, hm, ht⟩
  exact ⟨hd, ha', hl, hm, ht⟩

theorem stateSub_rs {s : StL} (hs : StateSub s) (rs' : List FrameL)
    (hr' : ∀ f ∈ rs', ∀ v ∈ f.locs, ValSub v) :
    StateSub {s with rs := rs'} := by
  rcases hs with ⟨hd, ha, _, hm, ht⟩
  exact ⟨hd, ha, hr', hm, ht⟩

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
        exact ht (tabs[i]'hi) (List.getElem_mem hi) kv h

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
    | inr h => simp at h

def PRLSub : PRL → Prop
  | .ok res s => (∀ v ∈ res, ValSub v) ∧ StateSub s
  | .halt _ => True
  | .fail _ => True

theorem init_sub (pr : Prog) (msize : Nat) (inp : List Nat) :
    StateSub (initL pr msize inp) := by
  refine ⟨by simp [initL, ValSub], by simp [initL, ValSub],
    by simp [initL, ValSub], ?_, by simp [initL, ValSub, TableSub]⟩
  intro a
  change ValSub (loadDataL pr.data a)
  unfold ValSub loadDataL
  split <;> simp

set_option maxHeartbeats 10000000 in
theorem execPrimL_sub {ph : Phys} {p : Prim} {args : List ValL} {s : StL} {o : Origin}
    (hs : StateSub s) (ha : ∀ v ∈ args, ValSub v) :
    PRLSub (execPrimL ph p args s o) := by
  have hq := qProvSub args s o ha
  rcases hs with ⟨hds, haux, hloc, hmem, htab⟩
  have hstate : StateSub s := ⟨hds, haux, hloc, hmem, htab⟩
  cases p <;>
    rcases args with _ | ⟨a, _ | ⟨b, _ | ⟨c, _ | ⟨d, _ | ⟨e, _⟩⟩⟩⟩⟩ <;>
    simp [execPrimL, PRLSub, valSub_tag, valSub_mk,
      valSub_load, valSub_copy, qProvSub, foldProvSub, foldMemSub] at *
  all_goals
    have htab' : TableSub s.tabs := htab
    have hstate' : StateSub s := ⟨hds, haux, hloc, hmem, htab'⟩
    try { simpa using hstate' }
    try { simpa using (show ValSub (tagL s.pc o a) ∧ StateSub s from
      ⟨valSub_tag ha, hstate'⟩) }
    try { simpa using (show ValSub (tagL s.pc o a) ∧ StateSub s from
      ⟨valSub_tag ha.1, hstate'⟩) }
    try { simpa using (show (ValSub (tagL s.pc o a) ∧ ValSub (tagL s.pc o b)) ∧ StateSub s from
      ⟨⟨valSub_tag ha.2, valSub_tag ha.1⟩, hstate'⟩) }
    try { simpa using (show (ValSub (tagL s.pc o a) ∧ (ValSub (tagL s.pc o b) ∧ ValSub (tagL s.pc o a))) ∧ StateSub s from
      ⟨⟨valSub_tag ha.2, ⟨valSub_tag ha.1, valSub_tag ha.2⟩⟩, hstate'⟩) }
    try { simpa using (show (ValSub (tagL s.pc o a) ∧ (ValSub (tagL s.pc o b) ∧ ValSub (tagL s.pc o c))) ∧ StateSub s from
      ⟨⟨valSub_tag ha.2.2, ⟨valSub_tag ha.1, valSub_tag ha.2.1⟩⟩, hstate'⟩) }
    try { simpa using (show (ValSub (tagL s.pc o a) ∧ (ValSub (tagL s.pc o b) ∧ ValSub (tagL s.pc o a))) ∧ StateSub s from
      ⟨⟨valSub_tag ha.1, ⟨valSub_tag ha.2, valSub_tag ha.1⟩⟩, hstate'⟩) }
    try { simpa [StateSub, TableSub] using (primSub2 a b s o _ ha.1 ha.2 hstate') }
    try { simpa [StateSub, TableSub] using (primSub1 a s o _ ha hstate') }
    try { simpa [StateSub, TableSub] using (primSub0 s o _ hstate') }
    try {
      refine ⟨valSub_mk_context ?_, hstate'⟩
      simpa [List.append_assoc] using (qProvSub [a, b] s o (by simp_all)) }
    try {
      refine ⟨valSub_mk_context ?_, hstate'⟩
      simpa [List.append_assoc] using (qProvSub [a] s o (by simp_all)) }
    try {
      refine ⟨valSub_mk_context ?_, hstate'⟩
      simpa [List.append_assoc] using (qProvSub [] s o (by simp_all)) }
    try { simpa [StateSub, List.append_assoc] using
      (primSub [a, b] s o _ (by simp_all) hstate') }
    try { simpa [StateSub, List.append_assoc] using
      (primSub [a] s o _ (by simp_all) hstate') }
    try { simpa [StateSub, List.append_assoc] using
      (primSub [] s o _ (by simp_all) hstate') }
    try { exact ⟨valSub_mk hq, hstate'⟩ }
    try { exact ⟨valSub_mk (by
      simpa [List.foldr, List.append_assoc] using
        (qProvSub [a, b] s o (by simp_all))), hstate'⟩ }
    try { exact ⟨⟨valSub_mk hq, valSub_tag ha⟩, hstate'⟩ }
    try { simp_all [StateSub, TableSub, ValSub, List.Subset, List.mem_append] }
    try { split <;> simp_all [PRLSub, StateSub, TableSub, ValSub, List.Subset,
      List.mem_append, List.append_assoc] }
    try { split <;> simp_all [PRLSub, StateSub, TableSub, ValSub, List.Subset,
      List.mem_append, List.append_assoc] }

  case swap.cons.cons.nil =>
    exact ⟨⟨valSub_tag ha.2, valSub_tag ha.1⟩, hstate'⟩
  case over.cons.cons.nil =>
    exact ⟨⟨valSub_tag ha.2, ⟨valSub_tag ha.1, valSub_tag ha.2⟩⟩, hstate'⟩
  case rot.cons.cons.cons.nil =>
    exact ⟨⟨valSub_tag ha.2.2, ⟨valSub_tag ha.1, valSub_tag ha.2.1⟩⟩, hstate'⟩
  case ld8.cons.nil =>
    cases hld : s.ld a.w 1 with
    | none => simp [hld]
    | some x =>
        rcases x with ⟨v, pm, dm⟩
        have hv := valSub_ld (o := o) ha hmem hld
        simp [hld]
        exact ⟨hv, hstate'⟩
  case ld16.cons.nil =>
    cases hld : s.ld a.w 2 with
    | none => simp [hld]
    | some x =>
        rcases x with ⟨v, pm, dm⟩
        have hv := valSub_ld (o := o) ha hmem hld
        simp [hld]
        exact ⟨hv, hstate'⟩
  case ld32.cons.nil =>
    cases hld : s.ld a.w 4 with
    | none => simp [hld]
    | some x =>
        rcases x with ⟨v, pm, dm⟩
        have hv := valSub_ld (o := o) ha hmem hld
        simp [hld]
        exact ⟨hv, hstate'⟩
  case ld64.cons.nil =>
    cases hld : s.ld a.w 8 with
    | none => simp [hld]
    | some x =>
        rcases x with ⟨v, pm, dm⟩
        have hv := valSub_ld (o := o) ha hmem hld
        simp [hld]
        exact ⟨hv, hstate'⟩
  case st8.cons.cons.nil =>
    cases hst : s.st a.w 1 b.w (a.p ++ (b.p ++ (s.pc ++ [o]))) (a.d ++ (b.d ++ [o])) with
    | none => simp [hst]
    | some s' =>
        have hv : ValSub ⟨b.w, a.p ++ (b.p ++ (s.pc ++ [o])), a.d ++ (b.d ++ [o])⟩ := by
          change a.d ++ (b.d ++ [o]) ⊆ a.p ++ (b.p ++ (s.pc ++ [o]))
          simpa only [List.foldr, List.nil_append, List.append_nil, List.append_assoc] using
            qProvSub [a, b] s o (by simp [ha.1, ha.2])
        exact ⟨by simp, stateSub_st_some hstate' hv hst⟩
  case st16.cons.cons.nil =>
    cases hst : s.st a.w 2 b.w (a.p ++ (b.p ++ (s.pc ++ [o]))) (a.d ++ (b.d ++ [o])) with
    | none => simp [hst]
    | some s' =>
        have hv : ValSub ⟨b.w, a.p ++ (b.p ++ (s.pc ++ [o])), a.d ++ (b.d ++ [o])⟩ := by
          change a.d ++ (b.d ++ [o]) ⊆ a.p ++ (b.p ++ (s.pc ++ [o]))
          simpa only [List.foldr, List.nil_append, List.append_nil, List.append_assoc] using
            qProvSub [a, b] s o (by simp [ha.1, ha.2])
        exact ⟨by simp, stateSub_st_some hstate' hv hst⟩
  case st32.cons.cons.nil =>
    cases hst : s.st a.w 4 b.w (a.p ++ (b.p ++ (s.pc ++ [o]))) (a.d ++ (b.d ++ [o])) with
    | none => simp [hst]
    | some s' =>
        have hv : ValSub ⟨b.w, a.p ++ (b.p ++ (s.pc ++ [o])), a.d ++ (b.d ++ [o])⟩ := by
          change a.d ++ (b.d ++ [o]) ⊆ a.p ++ (b.p ++ (s.pc ++ [o]))
          simpa only [List.foldr, List.nil_append, List.append_nil, List.append_assoc] using
            qProvSub [a, b] s o (by simp [ha.1, ha.2])
        exact ⟨by simp, stateSub_st_some hstate' hv hst⟩
  case st64.cons.cons.nil =>
    cases hst : s.st a.w 8 b.w (a.p ++ (b.p ++ (s.pc ++ [o]))) (a.d ++ (b.d ++ [o])) with
    | none => simp [hst]
    | some s' =>
        have hv : ValSub ⟨b.w, a.p ++ (b.p ++ (s.pc ++ [o])), a.d ++ (b.d ++ [o])⟩ := by
          change a.d ++ (b.d ++ [o]) ⊆ a.p ++ (b.p ++ (s.pc ++ [o]))
          simpa only [List.foldr, List.nil_append, List.append_nil, List.append_assoc] using
            qProvSub [a, b] s o (by simp [ha.1, ha.2])
        exact ⟨by simp, stateSub_st_some hstate' hv hst⟩
  case divu.cons.cons.nil =>
    by_cases hz : a.w % M = 0
    · simp [hz]
    · simp [hz]
      exact ⟨(by
        change a.d ++ (b.d ++ [o]) ⊆ a.p ++ (b.p ++ (s.pc ++ [o]))
        simpa only [List.foldr, List.nil_append, List.append_nil, List.append_assoc] using
          qProvSub [a, b] s o (by simp [ha.1, ha.2])), hstate'⟩
  case modu.cons.cons.nil =>
    by_cases hz : a.w % M = 0
    · simp [hz]
    · simp [hz]
      exact ⟨(by
        change a.d ++ (b.d ++ [o]) ⊆ a.p ++ (b.p ++ (s.pc ++ [o]))
        simpa only [List.foldr, List.nil_append, List.append_nil, List.append_assoc] using
          qProvSub [a, b] s o (by simp [ha.1, ha.2])), hstate'⟩
  case divs.cons.cons.nil =>
    by_cases hz : a.w % M = 0
    · simp [hz]
    · simp [hz]
      exact ⟨(by
        change a.d ++ (b.d ++ [o]) ⊆ a.p ++ (b.p ++ (s.pc ++ [o]))
        simpa only [List.foldr, List.nil_append, List.append_nil, List.append_assoc] using
          qProvSub [a, b] s o (by simp [ha.1, ha.2])), hstate'⟩
  case mods.cons.cons.nil =>
    by_cases hz : a.w % M = 0
    · simp [hz]
    · simp [hz]
      exact ⟨(by
        change a.d ++ (b.d ++ [o]) ⊆ a.p ++ (b.p ++ (s.pc ++ [o]))
        simpa only [List.foldr, List.nil_append, List.append_nil, List.append_assoc] using
          qProvSub [a, b] s o (by simp [ha.1, ha.2])), hstate'⟩
  case copy.cons.cons.cons.nil =>
    by_cases hbnd : c.w + a.w ≤ s.msize ∧ b.w + a.w ≤ s.msize
    · simp [hbnd]
      have hqd : a.d ++ (b.d ++ (c.d ++ [o])) ⊆
          a.p ++ (b.p ++ (c.p ++ (s.pc ++ [o]))) := by
        simpa only [List.foldr, List.nil_append, List.append_nil, List.append_assoc] using
          qProvSub [a, b, c] s o (by simp [ha.1, ha.2.1, ha.2.2])
      exact stateSub_copy hstate' hqd
    · simp [hbnd]
  case fill.cons.cons.cons.nil =>
    by_cases hbnd : c.w + b.w ≤ s.msize
    · simp [hbnd]
      have hqd : a.d ++ (b.d ++ (c.d ++ [o])) ⊆
          a.p ++ (b.p ++ (c.p ++ (s.pc ++ [o]))) := by
        simpa only [List.foldr, List.nil_append, List.append_nil, List.append_assoc] using
          qProvSub [a, b, c] s o (by simp [ha.1, ha.2.1, ha.2.2])
      exact stateSub_fill hstate' hqd
    · simp [hbnd]
  case mcmp.cons.cons.cons.nil =>
    by_cases hbnd : c.w + a.w ≤ s.msize ∧ b.w + a.w ≤ s.msize
    · have hqd : a.d ++ (b.d ++ (c.d ++ [o])) ⊆
          a.p ++ (b.p ++ (c.p ++ (s.pc ++ [o]))) := by
        simpa only [List.foldr, List.nil_append, List.append_nil, List.append_assoc] using
          qProvSub [a, b, c] s o (by simp [ha.1, ha.2.1, ha.2.2])
      have hm := foldMemPairSub s (List.range a.w) c.w b.w hmem
      simp [hbnd, PRLSub]
      exact ⟨by
        simpa only [List.foldr, List.nil_append, List.append_nil, List.cons_append,
          List.append_assoc] using valSub_load hqd hm, hstate'⟩
    · simp [hbnd, PRLSub]
  case alloc.cons.nil =>
    by_cases hbnd : s.hp + a.w ≤ s.msize
    · have hv := (primSub1 a s o s.hp ha hstate').1
      simp [hbnd, PRLSub]
      exact ⟨hv, hstate'⟩
    · simp [hbnd, PRLSub]
  case release.cons.nil =>
    by_cases hbnd : a.w ≤ s.hp
    · simp [hbnd, PRLSub]
      exact hstate'
    · simp [hbnd, PRLSub]
  case streq.cons.cons.cons.cons.nil =>
    by_cases hbnd : d.w + c.w ≤ s.msize ∧ b.w + a.w ≤ s.msize
    · by_cases hlen : c.w = a.w
      · have hqd : a.d ++ (b.d ++ (c.d ++ (d.d ++ [o]))) ⊆
            a.p ++ (b.p ++ (c.p ++ (d.p ++ (s.pc ++ [o])))) := by
          simpa only [List.foldr, List.nil_append, List.append_nil, List.append_assoc] using
            qProvSub [a, b, c, d] s o (by simp [ha.1, ha.2.1, ha.2.2.1, ha.2.2.2])
        have hm := foldMemPairSub s (List.range a.w) d.w b.w hmem
        rw [if_pos hbnd]
        simp [hlen, PRLSub]
        exact ⟨by
          simpa only [List.foldr, List.nil_append, List.append_nil, List.cons_append,
            List.append_assoc] using valSub_load hqd hm, hstate'⟩
      · have hqd : a.d ++ (b.d ++ (c.d ++ (d.d ++ [o]))) ⊆
            a.p ++ (b.p ++ (c.p ++ (d.p ++ (s.pc ++ [o])))) := by
          simpa only [List.foldr, List.nil_append, List.append_nil, List.append_assoc] using
            qProvSub [a, b, c, d] s o (by simp [ha.1, ha.2.1, ha.2.2.1, ha.2.2.2])
        rw [if_pos hbnd]
        simp [hlen, PRLSub]
        exact ⟨by
          change a.d ++ (b.d ++ (c.d ++ (d.d ++ [o]))) ⊆
            a.p ++ (b.p ++ (c.p ++ (d.p ++ (s.pc ++ [o]))))
          exact hqd, hstate'⟩
    · simp [hbnd, PRLSub]
  case strhash.cons.cons.nil =>
    by_cases hbnd : b.w + a.w ≤ s.msize
    · have hqd : a.d ++ (b.d ++ [o]) ⊆ a.p ++ (b.p ++ (s.pc ++ [o])) := by
        simpa only [List.foldr, List.nil_append, List.append_nil, List.append_assoc] using
          qProvSub [a, b] s o (by simp [ha.1, ha.2])
      have hm := foldMemFlatSub s (List.range a.w) b.w hmem
      simp [hbnd, PRLSub]
      exact ⟨by
          simpa only [List.nil_append, List.append_nil, List.cons_append,
            List.append_assoc] using valSub_load hqd hm, hstate'⟩
    · simp [hbnd, PRLSub]
  case tnew.nil =>
    have hv := (primSub0 s o s.tabs.length hstate').1
    exact ⟨hv, stateSub_setTabs hstate' (tableSub_append htab (row := []) (by simp))⟩
  case tput.cons.cons.cons.nil =>
    by_cases hbnd : c.w < s.tabs.length
    · have hqd : a.d ++ (b.d ++ (c.d ++ [o])) ⊆
          a.p ++ (b.p ++ (c.p ++ (s.pc ++ [o]))) := by
        simpa only [List.foldr, List.nil_append, List.append_nil, List.append_assoc] using
          qProvSub [a, b, c] s o (by simp [ha.1, ha.2.1, ha.2.2])
      simp [hbnd, PRLSub]
      exact stateSub_tput hstate' hbnd (valSub_copy ha.1 hqd)
    · simp [hbnd, PRLSub]
  case tget.cons.cons.nil =>
    by_cases hbnd : b.w < s.tabs.length
    · cases hfind : tfindL s.tabs[b.w] a.w with
      | none =>
          have hq' := (primSub2 a b s o 0 ha.1 ha.2 hstate').1
          simp [hbnd, hfind, PRLSub]
          exact ⟨hq', hstate'⟩
      | some v =>
          have hv := tableSub_findL (htab _ (List.getElem_mem hbnd)) hfind
          have hqd : a.d ++ (b.d ++ [o]) ⊆
              a.p ++ (b.p ++ (s.pc ++ [o])) := by
            simpa only [List.foldr, List.nil_append, List.append_nil, List.append_assoc] using
              qProvSub [a, b] s o (by simp [ha.1, ha.2])
          have hq' := (primSub2 a b s o 1 ha.1 ha.2 hstate').1
          simp [hbnd, hfind, PRLSub]
          exact ⟨⟨hq', valSub_copy hv hqd⟩, hstate'⟩
    · simp [hbnd, PRLSub]
  case getb.nil =>
    cases hin : s.inp with
    | nil =>
        have hv := (primSub0 s o (M - 1) hstate').1
        simp [hin, PRLSub]
        exact ⟨hv, hstate'⟩
    | cons c rest =>
        simp [hin, PRLSub]
        exact ⟨by simp [ValSub], hstate'⟩
  case putb.cons.nil => exact stateSub_out hstate' _
  case putn.cons.nil => exact stateSub_out hstate' _
  case provget.cons.nil =>
    have hv := (primSub1 a s o a.p.length ha hstate').1
    exact ⟨⟨hv, valSub_tag ha⟩, hstate'⟩
  case confget.cons.nil =>
    have hv := (primSub1 a s o (ph.conf a.p) ha hstate').1
    exact ⟨⟨hv, valSub_tag ha⟩, hstate'⟩
  case demand.cons.cons.nil =>
    by_cases hdemand : ph.conf b.p < a.w
    · simp [hdemand, PRLSub]
    · simp [hdemand, PRLSub]
      exact ⟨valSub_tag ha.2, hstate'⟩

theorem StL.st_fields {s s' : StL} {a n v : Nat} {p d : Prov}
    (h : s.st a n v p d = some s') : s'.rs = s.rs := by
  unfold StL.st at h
  split at h
  · cases h
    rfl
  · cases h

theorem execPrimL_rs {ph : Phys} {p : Prim} {args : List ValL} {s s' : StL}
    {res : List ValL} {o : Origin}
    (h : execPrimL ph p args s o = .ok res s') : s'.rs = s.rs := by
  cases p <;>
    rcases args with _ | ⟨a, _ | ⟨b, _ | ⟨c, _ | ⟨d, _ | ⟨e, _⟩⟩⟩⟩⟩ <;>
    simp only [execPrimL] at h <;>
    (repeat' split at h)
  all_goals try { cases h <;> rfl }
  all_goals
    cases h
    simp_all [StL.st]
    all_goals
      rcases ‹_ ∧ _› with ⟨_, hstate⟩
      cases hstate
      rfl

theorem stateSub_setTop {s : StL} (hs : StateSub s) (f' : FrameL)
    (hf : ∀ v ∈ f'.locs, ValSub v) : StateSub (s.setTop f') := by
  cases hrs : s.rs with
  | nil => simpa [StL.setTop, hrs] using hs
  | cons g r =>
      have hs' : StateSub {s with rs := f' :: r} := by
        apply stateSub_rs hs
        intro q hq v hv
        simp only [List.mem_cons] at hq
        cases hq with
        | inl hq => cases hq; exact hf v hv
        | inr hq => exact hs.2.2.1 q (by simp [hrs, hq]) v hv
      simpa [StL.setTop, hrs] using hs'

theorem stateSub_step {s : StL} (hs : StateSub s) (k : Nat) :
    StateSub {s with step := k} := by
  simpa [StateSub] using hs

theorem stateSub_ds_setTop {s : StL} (hs : StateSub s) (ds' : List ValL)
    (f' : FrameL) (hd : ∀ v ∈ ds', ValSub v)
    (hf : ∀ v ∈ f'.locs, ValSub v) :
    StateSub (({s with ds := ds'}).setTop f') := by
  exact stateSub_setTop (stateSub_ds hs ds' hd) f' hf

theorem stateSub_drop_setTop {s : StL} {v : ValL} {r : List ValL}
    {f : FrameL} {rest : List FrameL} (hs : StateSub s)
    (hrs : s.rs = f :: rest) (hds : s.ds = v :: r) (f' : FrameL)
    (hf : ∀ u ∈ f'.locs, ValSub u) :
    StateSub (({s with ds := r}).setTop f') := by
  have hr : ∀ u ∈ r, ValSub u := by
    intro u hu
    apply hs.1 u
    rw [hds]
    exact List.mem_cons_of_mem v hu
  simpa [StL.setTop, hrs] using stateSub_setTop (stateSub_ds hs r hr) f' hf

theorem stateSub_aux_setTop {s : StL} (hs : StateSub s) (aux' : List ValL)
    (f' : FrameL) (ha : ∀ v ∈ aux', ValSub v)
    (hf : ∀ v ∈ f'.locs, ValSub v) :
    StateSub (({s with aux := aux'}).setTop f') := by
  exact stateSub_setTop (stateSub_aux hs aux' ha) f' hf

theorem stateSub_ds_aux_setTop {s : StL} (hs : StateSub s) (ds' aux' : List ValL)
    (f' : FrameL) (hd : ∀ v ∈ ds', ValSub v)
    (ha : ∀ v ∈ aux', ValSub v) (hf : ∀ v ∈ f'.locs, ValSub v) :
    StateSub (({s with ds := ds', aux := aux'}).setTop f') := by
  exact stateSub_setTop (stateSub_aux (stateSub_ds hs ds' hd) aux' ha) f' hf

theorem stateSub_rs_update {s : StL} (hs : StateSub s) (rs' : List FrameL)
    (hr : ∀ f ∈ rs', ∀ v ∈ f.locs, ValSub v) :
    StateSub {s with rs := rs'} := stateSub_rs hs rs' hr

theorem valSub_tag_get {pc : Prov} {o : Origin} {vs : List ValL} {i : Nat}
    {v : ValL} (hvs : ∀ u ∈ vs, ValSub u) (h : vs[i]? = some v) :
    ValSub (tagL pc o v) := valSub_tag (valSub_get hvs h)

theorem valSub_set_tag {pc : Prov} {o : Origin} {vs : List ValL} {i : Nat}
    {v : ValL} (hi : i < vs.length) (hv : ValSub v)
    (hvs : ∀ u ∈ vs, ValSub u) :
    ∀ u ∈ vs.set i (tagL pc o v), ValSub u :=
  valSub_set hi (valSub_tag hv) hvs

theorem primStepL_sub (ph : Phys) (p : Prim) (f : FrameL) (s : StL) (o : Origin)
    (rest : List FrameL) (hrs : s.rs = f :: rest) (hs : StateSub s) :
    match primStepL ph p f s o with
    | .next t => StateSub t
    | _ => True := by
  by_cases hk : s.ds.length < p.eff.1
  · simp [primStepL, hk]
  · have ha : ∀ v ∈ s.ds.take p.eff.1, ValSub v := by
      intro v hv
      exact hs.1 v (List.mem_of_mem_take hv)
    cases hprim : execPrimL ph p (s.ds.take p.eff.1) s o with
    | halt c => simp [primStepL, hk, hprim]
    | fail e => simp [primStepL, hk, hprim]
    | ok res s' =>
        have hp := execPrimL_sub (ph := ph) (p := p)
          (args := s.ds.take p.eff.1) (s := s) (o := o) hs ha
        rw [hprim] at hp
        have hres : ∀ v ∈ res, ValSub v := hp.1
        have hs' : StateSub s' := hp.2
        have hds : ∀ v ∈ res ++ s.ds.drop p.eff.1, ValSub v := by
          intro v hv
          simp only [List.mem_append] at hv
          cases hv with
          | inl hv => exact hres v hv
          | inr hv => exact hs.1 v (List.mem_of_mem_drop hv)
        have hmid := stateSub_ds hs' _ hds
        have hloc : ∀ v ∈ f.locs, ValSub v := hs.2.2.1 f (by simpa [hrs])
        have htop := stateSub_setTop hmid {f with pc := f.pc + 1} hloc
        simp [primStepL, hk, hprim]
        exact htop

theorem stepL_sub {pr : Prog} {ph : Phys} {s t : StL} (hs : StateSub s)
    (h : stepL pr ph s = .next t) : StateSub t := by
  cases hrs : s.rs with
  | nil => simp [stepL, hrs] at h
  | cons f rest =>
    cases hfetch : fetch pr f.word f.pc with
    | none => simp [stepL, hrs, hfetch] at h
    | some ins =>
      let s1 : StL := {s with step := s.step + 1}
      let o : Origin := ⟨none, f.word, f.pc, ph.core s.step⟩
      have hs1 : StateSub s1 := by
        change StateSub s
        exact hs
      have hloc : ∀ v ∈ f.locs, ValSub v := hs.2.2.1 f (by simp [hrs])
      have hrest : ∀ a ∈ rest, ∀ v ∈ a.locs, ValSub v := by
        intro a ha
        exact hs.2.2.1 a (by simp [hrs, ha])
      have hds : ∀ v ∈ s.ds, ValSub v := hs.1
      have haux : ∀ v ∈ s.aux, ValSub v := hs.2.1
      cases ins
      case prim p =>
        have hprim : primStepL ph p f s1 o = .next t := by
          simpa [stepL, s1, o, hrs, hfetch] using h
        have hsub := primStepL_sub ph p f s1 o rest (by simp [s1, hrs]) hs1
        rw [hprim] at hsub
        exact hsub
      case lit n =>
        simp [stepL, s1, o, hrs, hfetch, StL.setTop] at h
        cases h
        have htop := stateSub_ds_setTop hs1
          ([⟨wrap n, s.pc ++ [o], [o]⟩] ++ s.ds)
          {f with pc := f.pc + 1}
          (by
            intro v hv
            simp only [List.mem_cons, List.mem_singleton] at hv
            rcases hv with rfl | hv
            · exact valSub_mk_context (by simp)
            · exact hds v hv)
          hloc
        simpa [s1, o, hrs, StL.setTop] using htop
      case str i =>
        cases hd : pr.data[i]? with
        | none => simp [stepL, s1, o, hrs, hfetch, hd] at h
        | some d =>
          simp [stepL, s1, o, hrs, hfetch, hd, StL.setTop] at h
          cases h
          have htop := stateSub_ds_setTop hs1
            ([⟨d.length, s.pc ++ [o], [o]⟩,
              ⟨((pr.data.take i).map List.length).foldl (· + ·) 0,
                s.pc ++ [o], [o]⟩] ++ s.ds)
            {f with pc := f.pc + 1}
            (by
              intro v hv
              simp only [List.mem_cons] at hv
              rcases hv with rfl | hv
              · exact valSub_mk_context (by simp)
              · rcases hv with rfl | hv
                · exact valSub_mk_context (by simp)
                · exact hds v hv)
            hloc
          simpa [s1, o, hrs, StL.setTop] using htop
      case pick n =>
        cases hv : s1.ds[n]? with
        | none => simp [stepL, s1, o, hrs, hfetch, hv] at h
        | some v =>
          simp [stepL, s1, o, hrs, hfetch, hv, StL.setTop] at h
          cases h
          have htop := stateSub_ds_setTop hs1
            (tagL s.pc o v :: s.ds) {f with pc := f.pc + 1}
            (by
              intro u hu
              simp only [List.mem_cons] at hu
              rcases hu with rfl | hu
              · exact valSub_tag_get hds hv
              · exact hds u hu)
            hloc
          simpa [s1, o, hrs, StL.setTop] using htop
      case tor =>
        cases hd : s.ds with
        | nil => simp [stepL, s1, o, hrs, hfetch, hd] at h
        | cons v r =>
          simp [stepL, s1, o, hrs, hfetch, hd, StL.setTop] at h
          cases h
          have htop := stateSub_ds_aux_setTop hs1 r (tagL s.pc o v :: s.aux)
            {f with pc := f.pc + 1}
            (by intro u hu; exact hds u (by simpa [hd] using hu))
            (by
              intro u hu
              simp only [List.mem_cons] at hu
              rcases hu with rfl | hu
              · exact valSub_tag (hds v (by simp [hd]))
              · exact haux u hu)
            hloc
          simpa [s1, o, hrs, StL.setTop] using htop
      case fromr =>
        cases ha : s.aux with
        | nil => simp [stepL, s1, o, hrs, hfetch, ha] at h
        | cons v r =>
          simp [stepL, s1, o, hrs, hfetch, ha, StL.setTop] at h
          cases h
          have htop := stateSub_ds_aux_setTop hs1 (tagL s.pc o v :: s.ds) r
            {f with pc := f.pc + 1}
            (by
              intro u hu
              simp only [List.mem_cons] at hu
              rcases hu with rfl | hu
              · exact valSub_tag (haux v (by simp [ha]))
              · exact hds u hu)
            (by intro u hu; exact haux u (by simpa [ha] using hu))
            hloc
          simpa [s1, o, hrs, StL.setTop] using htop
      case rfetch =>
        cases ha : s.aux with
        | nil => simp [stepL, s1, o, hrs, hfetch, ha] at h
        | cons v r =>
          simp [stepL, s1, o, hrs, hfetch, ha, StL.setTop] at h
          cases h
          have htop := stateSub_ds_aux_setTop hs1 (tagL s.pc o v :: s.ds) (v :: r)
            {f with pc := f.pc + 1}
            (by
              intro u hu
              simp only [List.mem_cons] at hu
              rcases hu with rfl | hu
              · exact valSub_tag (haux v (by simp [ha]))
              · exact hds u hu)
            (by intro u hu; exact haux u (by simpa [ha] using hu))
            hloc
          simpa [s1, o, hrs, StL.setTop] using htop
      case locget i =>
        cases hv : f.locs[i]? with
        | none => simp [stepL, s1, o, hrs, hfetch, hv] at h
        | some v =>
          simp [stepL, s1, o, hrs, hfetch, hv, StL.setTop] at h
          cases h
          have htop := stateSub_ds_setTop hs1
            (tagL s.pc o v :: s.ds) {f with pc := f.pc + 1}
            (by
              intro u hu
              simp only [List.mem_cons] at hu
              rcases hu with rfl | hu
              · exact valSub_tag_get hloc hv
              · exact hds u hu)
            hloc
          simpa [s1, o, hrs, StL.setTop] using htop
      case locset i =>
        cases hd : s.ds with
        | nil => simp [stepL, s1, o, hrs, hfetch, hd] at h
        | cons v r =>
          by_cases hi : i < f.locs.length
          · simp [stepL, s1, o, hrs, hfetch, hd, hi, StL.setTop] at h
            cases h
            have htop := stateSub_drop_setTop hs1 (by simp [hrs]) hd
              {f with pc := f.pc + 1, locs := f.locs.set i (tagL s.pc o v)}
              (by
                intro u hu
                apply valSub_set_tag hi
                · exact valSub_tag (hds v (by simp [hd]))
                · exact hloc)
            simpa [s1, o, hrs, StL.setTop] using htop
          · simp [stepL, s1, o, hrs, hfetch, hd, hi] at h
      case jmp t' =>
        simp [stepL, s1, o, hrs, hfetch, StL.setTop] at h
        cases h
        have htop := stateSub_setTop hs1 {f with pc := t'} hloc
        simpa [s1, o, hrs, StL.setTop] using htop
      case jz t' =>
        cases hd : s.ds with
        | nil => simp [stepL, s1, o, hrs, hfetch, hd] at h
        | cons v r =>
          simp [stepL, s1, o, hrs, hfetch, hd, StL.setTop] at h
          cases h
          have htop := stateSub_drop_setTop hs1 (by simp [hrs]) hd
            {f with pc := if v.w % M = 0 then t' else f.pc + 1} hloc
          simpa [s1, o, hrs, StL.setTop] using htop
      case jnz t' =>
        cases hd : s.ds with
        | nil => simp [stepL, s1, o, hrs, hfetch, hd] at h
        | cons v r =>
          simp [stepL, s1, o, hrs, hfetch, hd, StL.setTop] at h
          cases h
          have htop := stateSub_drop_setTop hs1 (by simp [hrs]) hd
            {f with pc := if v.w % M = 0 then f.pc + 1 else t'} hloc
          simpa [s1, o, hrs, StL.setTop] using htop
      case call w =>
        cases hw : pr.words[w]? with
        | none => simp [stepL, s1, o, hrs, hfetch, hw] at h
        | some wd =>
          by_cases hi : s.ds.length < wd.ins
          · simp [stepL, s1, o, hrs, hfetch, hw, hi] at h
          · simp [stepL, s1, o, hrs, hfetch, hw, hi] at h
            cases h
            have htop := stateSub_rs hs1
              ([⟨w, 0, List.replicate wd.locals ⟨0, s.pc ++ [o], [o]⟩,
                  s.ds.length - wd.ins, s.aux.length⟩,
                {f with pc := f.pc + 1}] ++ rest)
              (by
                intro g hg
                simp only [List.mem_cons] at hg
                rcases hg with rfl | hg
                · intro u hu
                  exact valSub_raw (by simp)
                · rcases hg with rfl | hg
                  · exact hloc
                  · exact hrest _ hg)
            simpa [s1, o, hrs, StL.setTop] using htop
      case ret =>
        cases hr : rest with
        | nil => simp [stepL, s1, o, hrs, hfetch, hr] at h
        | cons g r =>
          simp [stepL, s1, o, hrs, hfetch, hr] at h
          cases h
          have htop := stateSub_rs hs1 (g :: r) (by
            intro q hq
            exact hrest q (by simp [hr, hq]))
          simpa [s1, o, hrs, StL.setTop] using htop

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
