/-
About-Sounio instrumentation for the N-21 lineage sweep.  The evaluator uses
the real Asm1 example programs, calls runL for every seed, and records the
data-only origin classes in the current frame's data stack, auxiliary stack,
and locals.  The output is deliberately tabular so the Slurm wrapper can
compare it with the v2 Codex details file.
-/
import Sporos.Lineage
import Sporos.Asm1Examples

namespace Sporos.LineageEval

open Sporos Sporos.Labels Sporos.Asm Sporos.Asm1

inductive Area where
  | data | aux | local
deriving DecidableEq, Repr

structure Slot where
  word : Nat
  pc : Nat
  area : Area
  index : Nat
deriving DecidableEq, Repr

structure Obs where
  slot : Slot
  mask : Nat
  observations : Nat
deriving DecidableEq, Repr

structure RunSpec where
  word : Nat
  sensor : Nat
  inp : List Nat
  params : List Nat

def classMask (pr : Prog) (o : Origin) : Nat :=
  match fetch pr o.word o.ins with
  | some i => Labels.instrClass i
  | none => 0

def provMask (pr : Prog) (p : Prov) : Nat :=
  p.foldl (fun acc o => acc ||| classMask pr o) 0

def keyString (k : Slot) : String :=
  let a := match k.area with | .data => "D" | .aux => "R" | .local => "L"
  s!"{k.word}:{k.pc}:{a}:{k.index}"

def addObs (xs : List Obs) (slot : Slot) (mask : Nat) : List Obs :=
  match xs with
  | [] => [{ slot := slot, mask := mask, observations := 1 }]
  | x :: rest =>
    if x.slot = slot then
      { x with mask := x.mask &&& mask, observations := x.observations + 1 } :: rest
    else x :: addObs rest slot mask

def addKey (xs : List Slot) (k : Slot) : List Slot :=
  if xs.any (· = k) then xs else xs ++ [k]

def analysisSlotsFor (word pc : Nat) (ls : LS) : List Slot :=
  let ds := (List.range ls.ds.length).map (fun i => ⟨word, pc, .data, i⟩)
  let rs := (List.range ls.rs.length).map (fun i => ⟨word, pc, .aux, i⟩)
  let locs := (List.range ls.locs.length).map (fun i => ⟨word, pc, .local, i⟩)
  ds ++ rs ++ locs

def analysisSlots (sigs : List Labels.Sig) (pr : Prog) : List Slot :=
  (List.range pr.words.length).foldl (fun acc w =>
    (List.range (match pr.words[w]? with | some wd => wd.code.length | none => 0)).foldl
      (fun acc pc =>
        match (Labels.states sigs pr w)[pc]? with
        | some (some ls) => (analysisSlotsFor w pc ls).foldl addKey acc
        | _ => acc) acc) []

def valueAt (s : StL) (k : Slot) (f : FrameL) : Option ValL :=
  match k.area with
  | .data =>
    let below := min f.base s.ds.length
    (s.ds.take (s.ds.length - below))[k.index]?
  | .aux => s.aux[k.index]?
  | .local => f.locs[k.index]?

def recordFrame (pr : Prog) (s : StL) (f : FrameL) (acc : List Obs) : List Obs :=
  let dsLen := s.ds.length - min f.base s.ds.length
  let ds := (List.range dsLen).foldl (fun out i =>
    match s.ds[i]? with
    | some v => addObs out ⟨f.word, f.pc, .data, i⟩ (provMask pr v.d)
    | none => out) acc
  let aux := (List.range s.aux.length).foldl (fun out i =>
    match s.aux[i]? with
    | some v => addObs out ⟨f.word, f.pc, .aux, i⟩ (provMask pr v.d)
    | none => out) ds
  (List.range f.locs.length).foldl (fun out i =>
    match f.locs[i]? with
    | some v => addObs out ⟨f.word, f.pc, .local, i⟩ (provMask pr v.d)
    | none => out) aux

def recordState (pr : Prog) (s : StL) (acc : List Obs) : List Obs :=
  match s.rs with
  | f :: _ => recordFrame pr s f acc
  | [] => acc

def traceL (pr : Prog) (ph : Phys) : Nat → StL → List Obs → List Obs
  | 0, s, acc => recordState pr s acc
  | n + 1, s, acc =>
    let acc := recordState pr s acc
    match stepL pr ph s with
    | .next t => traceL pr ph n t acc
    | .halt _ _ | .fail _ => acc

def analyzerMask (sigs : List Labels.Sig) (pr : Prog) (k : Slot) : Nat :=
  match (Labels.states sigs pr k.word)[k.pc]? with
  | some (some ls) =>
    match k.area with
    | .data => ls.ds[k.index]?.getD 0
    | .aux => ls.rs[k.index]?.getD 0
    | .local => ls.locs[k.index]?.getD 0
  | _ => 0

def mergeSlots (analysis : List Slot) (obs : List Obs) : List Slot :=
  obs.foldl addKey analysis

def obsFor (obs : List Obs) (k : Slot) : Option Obs :=
  obs.find? (·.slot = k)

def mustProg : Option Prog → Prog
  | some p => p
  | none => { words := [], data := [], main := 0 }

def firstClassOriginInCode (pr : Prog) (bit : Nat) : Option Origin :=
  let rec goWord : List Word → Nat → Option Origin
    | [], _ => none
    | wd :: rest, w =>
      let rec goCode : List Instr → Nat → Option Origin
        | [], _ => goWord rest (w + 1)
        | i :: is, pc =>
          if (Labels.instrClass i &&& bit) = bit then some ⟨none, w, pc, 0⟩
          else goCode is (pc + 1)
      goCode wd.code 0
  goWord pr.words 0

def seedVal (pr : Prog) (mask w : Nat) : ValL :=
  match firstClassOriginInCode pr mask with
  | some o => ⟨w, [o], [o]⟩
  | none => ⟨w, [], []⟩

def paramAssignments : Nat → List (List Nat)
  | 0 => [[]]
  | n + 1 => (paramAssignments n).flatMap fun xs => [0, 1, 2].map (fun x => x :: xs)

def sigAt (sigs : List Labels.Sig) (w : Nat) : Labels.Sig := sigs.getD w ([], [])

def seedState (pr : Prog) (sigs : List Labels.Sig) (w : Nat)
    (inp : List Nat) (params : List Nat) : StL :=
  let ps := (sigAt sigs w).1.reverse
  let vals := params.zip ps |>.map (fun (x, m) => seedVal pr m x)
  { ds := ⟨0, [], []⟩ :: vals, aux := [],
    rs := [⟨w, 0, List.replicate (match pr.words[w]? with | some wd => wd.locals | none => 0)
      ⟨0, [], []⟩, 0, 0⟩],
    mem := loadDataL pr.data, msize := max 256 (pr.data.flatten.length + 64),
    hp := pr.data.flatten.length, tabs := [], inp := inp, ipos := 0, out := [], pc := [], step := 0 }

def physFor (sensor : Nat) : Phys :=
  { clock := fun _ => 0, core := fun _ => 0, sensor := fun _ _ => sensor, conf := fun _ => 0 }

def specsFor (pr : Prog) (sigs : List Labels.Sig) : List RunSpec :=
  (List.range pr.words.length).flatMap fun w =>
    (paramAssignments (sigAt sigs w).1.length).flatMap fun params =>
      [0, 1, 2].flatMap fun input =>
        [0, 9, 10].map (fun sensor =>
          { word := w, sensor := sensor, inp := [input], params := params })

def runOne (pr : Prog) (sigs : List Labels.Sig) (r : RunSpec) (fuel : Nat)
    (obs : List Obs) : List Obs :=
  let s := seedState pr sigs r.word r.inp r.params
  let _ := runL pr (physFor r.sensor) fuel s
  traceL pr (physFor r.sensor) fuel s obs

def runAll (pr : Prog) (sigs : List Labels.Sig) (fuel : Nat) : List Obs :=
  (specsFor pr sigs).foldl (fun obs r => runOne pr sigs r fuel obs) []

def renderProgram (name : String) (pr : Prog) (sigs : List Labels.Sig) : String :=
  let obs := runAll pr sigs 200
  let keys := mergeSlots (analysisSlots sigs pr) (obs.map Obs.slot)
  keys.foldl (fun out k =>
    let a := analyzerMask sigs pr k
    match obsFor obs k with
    | some x => out ++ s!"{name}\t{keyString k}\t{a}\t{x.observations}\t{x.mask}\n"
    | none => out ++ s!"{name}\t{keyString k}\t{a}\t0\t0\n") ""

def w1Text : String :=
  "(word r () (((u) measured literal)) (add (sensor 0) 1)) (word main () 0 (drop (r)))"
def w4Text : String :=
  "(word r (c) (((u) measured)) (if c (sensor 0) (sensor 1))) (word main () 0)"
def w5Text : String :=
  "(word f ((x (u) measured)) 0) (word main () 0 (f (sensor 0)))"
def w7Text : String :=
  "(word r () (((u) measured)) (local x) (set x (sensor 0)) (while (ltu x 10) (set x (add x 1))) x) (word main () 0)"
def emptyishText : String := "(word main () 0 1 (drop) 0 (exit))"
def unsignedText : String := "(word main () 0)"

def emit : String :=
  let w1 := mustProg (asm1 (b w1Text))
  let w4 := mustProg (asm1 (b w4Text))
  let w5 := mustProg (asm1 (b w5Text))
  let w7 := mustProg (asm1 (b w7Text))
  let w10 := Asm1.Examples.abiProg 1 [.prim .drop, .ret]
  let emptyish := mustProg (asm1 (b emptyishText))
  let unsigned := mustProg (asm1 (b unsignedText))
  "program\tslot\tanalyzer_mask\tobservations\tlineage_intersection\n" ++
    renderProgram "W1" w1 [([], [9]), ([], [])] ++
    renderProgram "W4" w4 [([0], [1]), ([], [])] ++
    renderProgram "W5" w5 [([1], []) , ([], [])] ++
    renderProgram "W7" w7 [([], [1]), ([], [])] ++
    renderProgram "W10" w10 Asm1.Examples.abiSigs ++
    renderProgram "EMPTYISH" emptyish [] ++
    renderProgram "UNSIGNED" unsigned []

#eval emit

end Sporos.LineageEval
