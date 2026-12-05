/-
L1 of bootstrap root A: L1₀ (`Sporos.Asm`) plus stack slots typed with units and
lower-bound provenance labels. Design: `claude/research/2026-12-03-l1-typed-stack-design.md`
(decisions 20–22); novelty file N-21.

    asm1 t = asm (strip t), when the annotations of t type-check, and none otherwise

* `strip` erases the annotations: a typed parameter `(x UNIT LABEL*)` becomes `x`,
  a list of result types becomes their count, and a unit on a data declaration
  is dropped. On an L1₀ text `strip` is the identity, no unit is known and no
  label is required, so `asm1 t = asm t` (this keeps the fixed point
  L1₀(L1) = L1(L1) of decision 6).
* A unit is `(u BASE EXP …)`, normalised (bases sorted, exponents summed, zeros
  dropped). An unannotated value has the unit `unk`, which unifies with any unit
  (gradual); two known units unify only when equal. The address of a data item
  declared with a unit has type `ptr d`; a load through it gives a value of unit
  `d`, a store through it requires one.
* A label is a lower bound on the run-time provenance of `Sporos.run`: the value
  carries at least one origin at an instruction of that class (`measured`:
  `sensor`; `input`: `getb`; `clock`: `clock`; `literal`: `lit`). A result gets
  the union of its operands' labels plus its own class; stack shuffles, locals
  and calls keep a value's labels; a control-flow merge keeps the intersection.
  A declared parameter type is assumed in the body and required at every call;
  a declared result type is required at every `ret` and at the fall-through end.
* Uncertainty (decision 20) is not checked yet.

This file is the specification. The soundness theorem of the labels against
`Sporos.run` and the L1 program come after it.
-/
import Sporos.Asm
import Sporos.Labels

namespace Sporos.Asm1

open Sporos Sporos.Asm

/-! ## Units -/

abbrev Dim := List (Bytes × Int)

/-- Lexicographic order on names. -/
def bLt : Bytes → Bytes → Bool
  | [], [] => false
  | [], _ :: _ => true
  | _ :: _, [] => false
  | x :: xs, y :: ys => if x < y then true else if y < x then false else bLt xs ys

def addTerm (x : Bytes) (e : Int) : Dim → Dim
  | [] => if e = 0 then [] else [(x, e)]
  | (y, f) :: r =>
    if x = y then (if e + f = 0 then r else (y, e + f) :: r)
    else if bLt x y then (if e = 0 then (y, f) :: r else (x, e) :: (y, f) :: r)
    else (y, f) :: addTerm x e r

def norm (d : Dim) : Dim := d.foldl (fun acc t => addTerm t.1 t.2 acc) []

def Dim.mul (a c : Dim) : Dim := norm (a ++ c)
def Dim.inv (a : Dim) : Dim := a.map fun t => (t.1, -t.2)

inductive UT where
  | unk
  | dim (d : Dim)
  | ptr (d : Dim)
deriving DecidableEq, Repr

/-- Labels as a bit set. -/
def L_MEASURED : Nat := Labels.L_MEASURED
def L_INPUT : Nat := Labels.L_INPUT
def L_CLOCK : Nat := Labels.L_CLOCK
def L_LITERAL : Nat := Labels.L_LITERAL

structure Ty where
  u : UT
  m : Nat
deriving DecidableEq, Repr

def Ty.top : Ty := ⟨.unk, 0⟩

/-! ## Annotations -/

def kU : Bytes := b "u"

/-- A signed exponent: a literal below 2^63 in magnitude. -/
def parseInt (s : Bytes) : Option Int := do
  if !litShaped s then none else
  let v ← litVal s
  if v < 2 ^ 63 then pure (Int.ofNat v)
  else if 2 ^ 64 - 2 ^ 63 ≤ v then pure (Int.ofNat v - 2 ^ 64)
  else none

def parseTerms : List SE → Option Dim
  | [] => some []
  | .atom x :: .atom e :: r => do
    if litShaped x then none else
    let n ← parseInt e
    let rest ← parseTerms r
    pure ((x, n) :: rest)
  | _ => none

def parseDim : SE → Option Dim
  | .list (.atom h :: r) => if h = kU then (parseTerms r).map norm else none
  | _ => none

def parseLabel (s : Bytes) : Option Nat :=
  if s = b "measured" then some L_MEASURED
  else if s = b "input" then some L_INPUT
  else if s = b "clock" then some L_CLOCK
  else if s = b "literal" then some L_LITERAL
  else none

def parseLabels : List SE → Option Nat
  | [] => some 0
  | .atom l :: r => do
    let x ← parseLabel l
    let y ← parseLabels r
    pure (x ||| y)
  | _ => none

/-- A declared type: `(UNIT LABEL*)`. -/
def parseTy : SE → Option Ty
  | .list (d :: ls) => do
    let dd ← parseDim d
    let m ← parseLabels ls
    pure ⟨.dim dd, m⟩
  | _ => none

/-- A parameter: `x`, `(x)` or `(x UNIT LABEL*)`. -/
def parseParam : SE → Option Ty
  | .atom _ => some Ty.top
  | .list [.atom _] => some Ty.top
  | .list (.atom _ :: d :: ls) => parseTy (.list (d :: ls))
  | _ => none

/-- Results: a count (untyped) or a list of types. -/
def parseOuts : SE → Option (List Ty)
  | .atom o => (smallLit o OUTS_CAP).map fun n => List.replicate n Ty.top
  | .list ts => ts.mapM parseTy
  | _ => none

/-! ## Stripping the annotations -/

def decimal (n : Nat) : Bytes := (Nat.toDigits 10 n).map Char.toNat

def stripParam : SE → SE
  | .list (.atom n :: _) => .atom n
  | x => x

def stripOuts : SE → SE
  | .list ts => .atom (decimal ts.length)
  | x => x

def strip : SE → SE
  | .list (.atom k :: .atom n :: .list ps :: o :: body) =>
    if k = kWord ∨ k = kForward then
      .list (.atom k :: .atom n :: .list (ps.map stripParam) :: stripOuts o :: body)
    else .list (.atom k :: .atom n :: .list ps :: o :: body)
  | .list [.atom k, .atom n, .atom ty, .atom c, u] =>
    if k = kData then .list [.atom k, .atom n, .atom ty, .atom c]
    else .list [.atom k, .atom n, .atom ty, .atom c, u]
  | x => x

/-! ## Typing of primitives -/

def unify : UT → UT → Option UT
  | .unk, x => some x
  | x, .unk => some x
  | .dim a, .dim c => if a = c then some (.dim a) else none
  | .ptr a, .ptr c => if a = c then some (.ptr a) else none
  | _, _ => none

/-- Dimensionless or unknown: what may be added to an address. -/
def scalar : UT → Bool
  | .unk => true
  | .dim [] => true
  | _ => false

def asDim : UT → UT
  | .ptr _ => .unk
  | x => x

def cls : Prim → Nat
  | .sensor => L_MEASURED
  | .getb => L_INPUT
  | .clock => L_CLOCK
  | _ => 0

/-- Results of a primitive, top of stack first, from its operands, top first
(the convention of `Sporos.execPrim`). `none` is a type error. -/
def primTy (p : Prim) (args : List Ty) : Option (List Ty) :=
  let m := args.foldl (fun a t => a ||| t.m) 0 ||| cls p
  let one (u : UT) : Option (List Ty) := some [⟨u, m⟩]
  match p, args with
  | .dup, [a] => some [a, a]
  | .drop, [_] => some []
  | .swap, [c, a] => some [a, c]
  | .over, [c, a] => some [a, c, a]
  | .rot, [c, d, a] => some [a, c, d]
  | .nip, [c, _] => some [c]
  | .tuck, [c, a] => some [c, a, c]
  | .add, [c, a] =>
    match a.u, c.u with
    | .ptr d, x => if scalar x then one (.ptr d) else none
    | x, .ptr d => if scalar x then one (.ptr d) else none
    | x, y => (unify x y).bind one
  | .sub, [c, a] =>
    match a.u, c.u with
    | .ptr d, .ptr e => if d = e then one .unk else none
    | .ptr d, x => if scalar x then one (.ptr d) else none
    | x, y => (unify (asDim x) (asDim y)).bind one
  | .mul, [c, a] =>
    match asDim a.u, asDim c.u with
    | .dim x, .dim y => one (.dim (x.mul y))
    | _, _ => one .unk
  | .divu, [c, a] | .divs, [c, a] =>
    match asDim a.u, asDim c.u with
    | .dim x, .dim y => one (.dim (x.mul y.inv))
    | _, _ => one .unk
  | .modu, [c, a] | .mods, [c, a] => (unify (asDim a.u) (asDim c.u)).bind one
  | .neg, [a] => one (asDim a.u)
  | .eq, [c, a] | .ne, [c, a] | .ltu, [c, a] | .lts, [c, a] | .leu, [c, a] | .les, [c, a] =>
    (unify a.u c.u).bind fun _ => one (.dim [])
  | .ld8, [a] | .ld16, [a] | .ld32, [a] | .ld64, [a] =>
    match a.u with
    | .ptr d => one (.dim d)
    | _ => one .unk
  | .st8, [a, v] | .st16, [a, v] | .st32, [a, v] | .st64, [a, v] =>
    match a.u with
    | .ptr d => (unify (.dim d) (asDim v.u)).map fun _ => []
    | _ => some []
  | .provget, [a] | .confget, [a] => some [⟨.unk, m⟩, a]
  | .demand, [_, a] => some [a]
  | .tget, [_, _] => some [⟨.unk, m⟩, ⟨.unk, m⟩]
  | .exit, [_] => some []
  | _, _ =>
    -- every other primitive: its declared number of untyped results
    if args.length = p.eff.1 then some (List.replicate p.eff.2 ⟨.unk, m⟩) else none

/-! ## Flow of types through a word -/

structure TS where
  ds : List Ty
  rs : List Ty
  locs : List Ty
deriving DecidableEq, Repr

def joinU (a c : UT) : Option UT :=
  if a = c then some a else
  match a, c with
  | .unk, _ => some .unk
  | _, .unk => some .unk
  | _, _ => none

def joinT (a c : Ty) : Option Ty := do
  let u ← joinU a.u c.u
  pure ⟨u, a.m &&& c.m⟩

def joinL : List Ty → List Ty → Option (List Ty)
  | [], [] => some []
  | a :: as, c :: cs => do
    let t ← joinT a c
    let r ← joinL as cs
    pure (t :: r)
  | _, _ => none

def joinS (s t : TS) : Option TS := do
  pure ⟨← joinL s.ds t.ds, ← joinL s.rs t.rs, ← joinL s.locs t.locs⟩

/-- `none` = control does not reach here. -/
abbrev Flow := Option TS

def joinF : Flow → Flow → Option Flow
  | none, x => some x
  | x, none => some x
  | some s, some t => (joinS s t).map some

/-- A value meets a requirement: its unit unifies with the declared one, and its
labels contain the declared ones. -/
def meets (v req : Ty) : Bool :=
  (unify (asDim v.u) (asDim req.u)).isSome && (req.m &&& v.m == req.m)

/-- Types of the globals: words (parameter and result types), writable data
(unit, if declared), read-only data. -/
structure TEnv where
  words : List (Bytes × List Ty × List Ty)
  wdata : List (Bytes × Option Dim)
  rdata : List Bytes

def TEnv.empty : TEnv := ⟨[], [], []⟩

def lookup {α : Type} (n : Bytes) : List (Bytes × α) → Option α
  | [] => none
  | (k, v) :: r => if k = n then some v else lookup n r

structure TCx where
  env : TEnv
  locals : List Bytes   -- index 0 is the base, with no name
  outs : List Ty

/-- The results on top of the stack, first result deepest, meet the declared ones. -/
def resultsMeet (ds : List Ty) (outs : List Ty) : Bool :=
  ds.length == outs.length && ((ds.reverse.zip outs).all fun (v, r) => meets v r)

/-- A loop: `step h` gives the state where the condition is false from head `h`,
and the next head (the entry joined with the end of the body); iterate until the
head stops changing. -/
def iterLoop (step : TS → Option (TS × TS)) : TS → Nat → Option Flow
  | _, 0 => none
  | h, k + 1 => do
    let (s1, h') ← step h
    if h' = h then pure (some s1) else iterLoop step h' k

/-- Iterations allowed for a loop to reach its fixed point: each slot can lose
its unit once and each of its four label bits once. -/
def loopBound (s : TS) : Nat := 5 * (s.ds.length + s.rs.length + s.locs.length) + 2

mutual

def tForm (cx : TCx) : Nat → TS → SE → Option Flow
  | 0, _, _ => none
  | _ + 1, s, .atom a =>
    if litShaped a then some (some { s with ds := ⟨.unk, L_LITERAL⟩ :: s.ds }) else
    match findIdx (· == a) cx.locals 0 with
    | some i => do
      let t ← s.locs[i]?
      pure (some { s with ds := t :: s.ds })
    | none =>
      match lookup a cx.env.wdata with
      | some du =>
        let base := (s.locs[0]?).getD Ty.top
        let u : UT := match du with | some d => .ptr d | none => .unk
        some (some { s with ds := ⟨u, base.m ||| L_LITERAL⟩ :: s.ds })
      | none =>
        if cx.env.rdata.contains a then some (some { s with ds := Ty.top :: Ty.top :: s.ds })
        else none
  | _ + 1, _, .str _ => none
  | _ + 1, _, .list [] => none
  | f + 1, s, .list (.atom k :: args) =>
    if k = kDo then tSeq cx f s args
    else if k = kIf then
      match args with
      | [c, t] => do
        let fc ← tForm cx f s c
        let sc ← fc
        let s1 := { sc with ds := sc.ds.drop 1 }
        let ft ← tForm cx f s1 t
        joinF ft (some s1)
      | [c, t, e] => do
        let fc ← tForm cx f s c
        let sc ← fc
        let s1 := { sc with ds := sc.ds.drop 1 }
        let ft ← tForm cx f s1 t
        let fe ← tForm cx f s1 e
        joinF ft fe
      | _ => none
    else if k = kWhile then
      match args with
      | c :: body =>
        let step := fun (h : TS) => do
          let fc ← tForm cx f h c
          let sc ← fc
          let s1 := { sc with ds := sc.ds.drop 1 }
          let fb ← tSeq cx f s1 body
          let back ← joinF (some s) fb
          let h' ← back
          pure (s1, h')
        iterLoop step s (loopBound s)
      | [] => none
    else if k = kRet then do
      let fs ← tSeq cx f s args
      let ss ← fs
      if resultsMeet ss.ds cx.outs then pure none else none
    else if k = kSet then
      match args with
      | .atom x :: es => do
        let i ← findIdx (· == x) cx.locals 0
        let fs ← tSeq cx f s es
        let ss ← fs
        let v ← ss.ds.head?
        pure (some { ss with ds := ss.ds.drop 1, locs := ss.locs.set i v })
      | _ => none
    else if k = kPick then
      match args with
      | [.atom n] => do
        let v ← litVal n
        let t ← s.ds[v]?
        pure (some { s with ds := t :: s.ds })
      | _ => none
    else if k = kTor then do
      let fs ← tSeq cx f s args
      let ss ← fs
      let v ← ss.ds.head?
      pure (some { ss with ds := ss.ds.drop 1, rs := v :: ss.rs })
    else if k = kFromr then do
      let v ← s.rs.head?
      pure (some { s with ds := v :: s.ds, rs := s.rs.drop 1 })
    else if k = kRfetch then do
      let v ← s.rs.head?
      pure (some { s with ds := v :: s.ds })
    else match primOf k with
      | some p => do
        let fs ← tSeq cx f s args
        let ss ← fs
        let n := p.eff.1
        let res ← primTy p (ss.ds.take n)
        if p = .exit then pure none
        else pure (some { ss with ds := res ++ ss.ds.drop n })
      | none => do
        let (ps, os) ← lookup k cx.env.words
        let fs ← tSeq cx f s args
        let ss ← fs
        let n := ps.length
        let given := (ss.ds.take n).reverse
        if given.length = n ∧ (given.zip ps).all (fun (v, r) => meets v r) then
          pure (some { ss with ds := os.reverse ++ ss.ds.drop n })
        else none
  | _ + 1, _, .list (_ :: _) => none

def tSeq (cx : TCx) : Nat → TS → List SE → Option Flow
  | 0, _, _ => none
  | _ + 1, s, [] => some (some s)
  | f + 1, s, e :: es => do
    let fe ← tForm cx f s e
    match fe with
    | none => if es.isEmpty then pure none else none
    | some s' => tSeq cx f s' es

end

/-! ## Top level -/

/-- The types of a word's parameters and results, from its signature. -/
def sigOf (ps : List SE) (o : SE) : Option (List Ty × List Ty) := do
  let pt ← ps.mapM parseParam
  let ot ← parseOuts o
  pure (pt, ot)

def paramName : SE → Option Bytes
  | .atom n => some n
  | .list (.atom n :: _) => some n
  | _ => none

def checkTop (fuel : Nat) (e : TEnv) : SE → Option TEnv
  | .list (.atom k :: rest) =>
    if k = kData then
      match rest with
      | [.atom n, _, _] => some { e with wdata := e.wdata ++ [(n, none)] }
      | [.atom n, _, _, u] => do
        let d ← parseDim u
        pure { e with wdata := e.wdata ++ [(n, some d)] }
      | _ => none
    else if k = kText ∨ k = kTable then
      match rest with
      | .atom n :: _ => some { e with rdata := e.rdata ++ [n] }
      | _ => none
    else if k = kForward then
      match rest with
      | [.atom n, .list ps, o] => do
        let (pt, ot) ← sigOf ps o
        pure { e with words := e.words ++ [(n, pt, ot)] }
      | _ => none
    else if k = kWord then
      match rest with
      | .atom n :: .list ps :: o :: body => do
        let (pt, ot) ← sigOf ps o
        let e1 ← match lookup n e.words with
          | some (pt', ot') => if pt' = pt ∧ ot' = ot then some e else none
          | none => some { e with words := e.words ++ [(n, pt, ot)] }
        let pn ← ps.mapM paramName
        let (decls, forms) ← match body with
          | .list (.atom l :: ds) :: fs => if l = kLocal then (names ds).map (·, fs) else some ([], body)
          | _ => some ([], body)
        let cx : TCx := ⟨e1, [] :: pn ++ decls, ot⟩
        let s0 : TS := ⟨[], [], Ty.top :: pt ++ decls.map fun _ => Ty.top⟩
        let fb ← tSeq cx fuel s0 forms
        match fb with
        | none => pure e1
        | some sf => if resultsMeet sf.ds ot then pure e1 else none
      | _ => none
    else none
  | _ => none

/-- The typing judgement of L1 on the text: every word's annotations hold. Its
environment carries the declared signatures, in word-index order. -/
def checkEnv (n : Nat) (forms : List SE) : Option TEnv :=
  forms.foldlM (checkTop (n + 1)) TEnv.empty

def check1 (n : Nat) (forms : List SE) : Bool := (checkEnv n forms).isSome

/-- The declared label masks of each word, for the bytecode checker. -/
def sigsOf (e : TEnv) : List Labels.Sig :=
  e.words.map fun (_, ps, os) => (ps.map (·.m), os.map (·.m))

/-- L1: the stripped text assembled by L1₀'s rules, when the annotations hold on
the text (`check1`: units and labels) and the labels hold on the bytecode
(`Labels.labelsOk`, the authority for labels, decision 23). -/
def asm1 (t : Bytes) : Option Prog := do
  if CAP ≤ t.length then none else
  let ts ← lex t
  let forms ← read ts
  let p ← asmForms ts.length (forms.map strip)
  let e ← checkEnv ts.length forms
  if Labels.labelsOk (sigsOf e) p then pure p else none

/-- The declared signatures only, in word-index order, without typing any body. -/
def checkTopSigs (e : TEnv) : SE → Option TEnv
  | .list (.atom k :: .atom n :: .list ps :: o :: _) =>
    if k = kWord ∨ k = kForward then do
      let (pt, ot) ← sigOf ps o
      match lookup n e.words with
      | some _ => pure e
      | none => pure { e with words := e.words ++ [(n, pt, ot)] }
    else pure e
  | _ => pure e

/-- The bytecode label checker alone on a text: for comparing it with `check1`. -/
def bytecodeLabelsOk (t : Bytes) : Option Bool := do
  let ts ← lex t
  let forms ← read ts
  let p ← asmForms ts.length (forms.map strip)
  let e ← (forms.foldlM (checkTopSigs) TEnv.empty)
  pure (Labels.labelsOk (sigsOf e) p)

end Sporos.Asm1
