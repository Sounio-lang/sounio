/-
L1₀, the seed assembler of bootstrap root A: what it must do, as a function.

`asm : Bytes → Option Prog` is the specification of the hand-written seed L1₀
(decisions 6–13 of `claude/research/2026-12-01-root-a-l1-decisions.md`, and the
text-format decisions of 2026-12-03: S-expressions, signed decimal and
hexadecimal literals, strings without escapes). The ∀-text theorem about the
L1₀ bytecode states that, for every input text `t`, L1₀ writes exactly
`Prog.enc p` when `asm t = some p`, and refuses (exit 1) when `asm t = none`.
Everything L1₀ accepts is defined here and nowhere else.

The text, informally (`;` starts a comment that runs to the end of the line):

    (data  NAME i64|i8 COUNT)           writable, in the arena
    (text  NAME "bytes")                read-only, in `Prog.data`
    (table NAME i64|i8 LIT*)            read-only, in `Prog.data`
    (forward NAME (PARAM*) OUTS)        reserve a word before it is defined
    (word  NAME (PARAM*) OUTS (local NAME*)? FORM*)

and the forms of a word body:

    LIT                     lit
    NAME                    a local (`locget`), a writable item (its address),
                            or a read-only item (`str`: address and length)
    (do FORM*)              sequence
    (if C T) (if C T E)     structured branch; both arms end at one height
    (while C FORM*)         structured loop; the body returns to the entry height
    (ret FORM*)             the word's results, then `ret`
    (set LOCAL FORM*)       `locset`
    (pick N) (tor FORM*) (fromr) (rfetch)
    (PRIM FORM*)            the forms, then the primitive (`Prim` names)
    (WORD FORM*)            the forms, the arena base, then `call`

A form leaves values on the data stack; L1₀ counts the heights and writes the
annotations the checker requires, so a counting error can only make
`checkProg` refuse. Writable data live in one arena whose base is a hidden
parameter of every word, stored in local 0, allocated by an entry word that L1₀
appends after the user's words and makes `Prog.main`; it calls the user's
`main`, which must be `(word main () 0 …)`. A call pushes the base on top of the
arguments, after they are evaluated, and the callee's prologue stores it first:
the explicit inputs are always the values the program itself left on the stack,
however they got there, and no argument form can see the base.
-/
import Sporos.Check
import Sporos.Bytecode
import Sporos.Run

namespace Sporos.Asm

abbrev Bytes := List Nat

/-- A string as bytes; used only to state and check the byte constants below. -/
def b (s : String) : Bytes := s.toList.map Char.toNat

/-! ## Lexing -/

def isWs (c : Nat) : Bool := c == 32 || c == 10 || c == 9 || c == 13

/-- Atom characters: printable ASCII except `(`, `)`, `"` and `;`. -/
def isAtomCh (c : Nat) : Bool :=
  decide (33 ≤ c) && decide (c ≤ 126) && c != 40 && c != 41 && c != 34 && c != 59

inductive Tok where
  | lp | rp
  | atom (s : Bytes)
  | str (s : Bytes)
deriving DecidableEq, Repr

inductive LS where
  | top
  | atom (acc : Bytes)
  | str (acc : Bytes)
  | cmt

/-- A byte read outside atoms, strings and comments. -/
def lexTop (c : Nat) : Option (LS × List Tok) :=
  if c = 40 then some (.top, [.lp])
  else if c = 41 then some (.top, [.rp])
  else if c = 34 then some (.str [], [])
  else if c = 59 then some (.cmt, [])
  else if isWs c then some (.top, [])
  else if isAtomCh c then some (.atom [c], [])
  else none

/-- One byte: the next state and the tokens it completes. A string holds every
byte up to the closing `"`, with no escapes. -/
def lexStep : LS → Nat → Option (LS × List Tok)
  | .top, c => lexTop c
  | .atom acc, c =>
    if isAtomCh c then some (.atom (c :: acc), [])
    else (lexTop c).map fun x => (x.1, .atom acc.reverse :: x.2)
  | .str acc, c => if c = 34 then some (.top, [.str acc.reverse]) else some (.str (c :: acc), [])
  | .cmt, c => if c = 10 then some (.top, []) else some (.cmt, [])

def lexEnd : LS → Option (List Tok)
  | .top => some []
  | .cmt => some []
  | .atom acc => some [.atom acc.reverse]
  | .str _ => none

def lexGo : LS → Bytes → Option (List Tok)
  | st, [] => lexEnd st
  | st, c :: cs => do
    let (st', ts) ← lexStep st c
    let rest ← lexGo st' cs
    pure (ts ++ rest)

def lex (t : Bytes) : Option (List Tok) := lexGo .top t

/-! ## Reading S-expressions -/

inductive SE where
  | atom (s : Bytes)
  | str (s : Bytes)
  | list (xs : List SE)
deriving Repr

/-- Lists nest at most this deep. -/
def DEPTH_CAP : Nat := 2 ^ 10

/-- A stack of open lists, each kept in reverse; the bottom one is the file, so a
stack of length `n` has `n - 1` lists open. -/
def readStep (st : List (List SE)) : Tok → Option (List (List SE))
  | .lp => if DEPTH_CAP < st.length then none else some ([] :: st)
  | .rp =>
    match st with
    | cur :: par :: rest => some ((SE.list cur.reverse :: par) :: rest)
    | _ => none
  | .atom s =>
    match st with
    | cur :: rest => some ((SE.atom s :: cur) :: rest)
    | [] => none
  | .str s =>
    match st with
    | cur :: rest => some ((SE.str s :: cur) :: rest)
    | [] => none

def read (ts : List Tok) : Option (List SE) :=
  match ts.foldlM readStep [[]] with
  | some [top] => some top.reverse
  | _ => none

/-! ## Literals -/

def digit (c : Nat) : Option Nat := if 48 ≤ c ∧ c ≤ 57 then some (c - 48) else none

/-- Lower-case hexadecimal digits only. -/
def hexDigit (c : Nat) : Option Nat :=
  if 48 ≤ c ∧ c ≤ 57 then some (c - 48) else if 97 ≤ c ∧ c ≤ 102 then some (c - 87) else none

/-- The value of a digit string, most significant first. -/
def digitsVal (d : Nat → Option Nat) (base : Nat) : Bytes → Nat → Option Nat
  | [], acc => some acc
  | c :: cs, acc => do
    let v ← d c
    digitsVal d base cs (acc * base + v)

/-- `0x` followed by at least one hexadecimal digit, or at least one decimal digit. -/
def magnitude : Bytes → Option Nat
  | 48 :: 120 :: h@(_ :: _) => digitsVal hexDigit 16 h 0
  | s@(_ :: _) => digitsVal digit 10 s 0
  | [] => none

/-- An atom is a literal, well formed or not, when it starts with a digit or
with `-` and a digit. Every other atom is a name. -/
def litShaped : Bytes → Bool
  | 45 :: c :: _ => (digit c).isSome
  | c :: _ => (digit c).isSome
  | [] => false

/-- The word a literal denotes: a magnitude below 2^64, or `-` and a magnitude
up to 2^63, taken modulo 2^64. -/
def litVal : Bytes → Option Nat
  | 45 :: s => do
    let m ← magnitude s
    if m ≤ 2 ^ 63 then some ((M - m) % M) else none
  | s => do
    let m ← magnitude s
    if m < M then some m else none

/-! ## Names -/

def kWord : Bytes := [119, 111, 114, 100]
def kForward : Bytes := [102, 111, 114, 119, 97, 114, 100]
def kData : Bytes := [100, 97, 116, 97]
def kText : Bytes := [116, 101, 120, 116]
def kTable : Bytes := [116, 97, 98, 108, 101]
def kLocal : Bytes := [108, 111, 99, 97, 108]
def kDo : Bytes := [100, 111]
def kIf : Bytes := [105, 102]
def kWhile : Bytes := [119, 104, 105, 108, 101]
def kRet : Bytes := [114, 101, 116]
def kSet : Bytes := [115, 101, 116]
def kPick : Bytes := [112, 105, 99, 107]
def kTor : Bytes := [116, 111, 114]
def kFromr : Bytes := [102, 114, 111, 109, 114]
def kRfetch : Bytes := [114, 102, 101, 116, 99, 104]
def kI8 : Bytes := [105, 56]
def kI64 : Bytes := [105, 54, 52]
def kMain : Bytes := [109, 97, 105, 110]

def keywords : List Bytes :=
  [kWord, kForward, kData, kText, kTable, kLocal, kDo, kIf, kWhile, kRet, kSet,
   kPick, kTor, kFromr, kRfetch]

/-- The name of every primitive, in opcode order. -/
def primNames : List (Bytes × Prim) := [
  ([100, 117, 112], .dup),
  ([100, 114, 111, 112], .drop),
  ([115, 119, 97, 112], .swap),
  ([111, 118, 101, 114], .over),
  ([114, 111, 116], .rot),
  ([110, 105, 112], .nip),
  ([116, 117, 99, 107], .tuck),
  ([97, 100, 100], .add),
  ([115, 117, 98], .sub),
  ([109, 117, 108], .mul),
  ([100, 105, 118, 117], .divu),
  ([109, 111, 100, 117], .modu),
  ([100, 105, 118, 115], .divs),
  ([109, 111, 100, 115], .mods),
  ([110, 101, 103], .neg),
  ([98, 97, 110, 100], .band),
  ([98, 111, 114], .bor),
  ([98, 120, 111, 114], .bxor),
  ([98, 110, 111, 116], .bnot),
  ([115, 104, 108], .shl),
  ([115, 104, 114], .shr),
  ([115, 97, 114], .sar),
  ([101, 113], .eq),
  ([110, 101], .ne),
  ([108, 116, 117], .ltu),
  ([108, 116, 115], .lts),
  ([108, 101, 117], .leu),
  ([108, 101, 115], .les),
  ([108, 100, 56], .ld8),
  ([115, 116, 56], .st8),
  ([108, 100, 49, 54], .ld16),
  ([115, 116, 49, 54], .st16),
  ([108, 100, 51, 50], .ld32),
  ([115, 116, 51, 50], .st32),
  ([108, 100, 54, 52], .ld64),
  ([115, 116, 54, 52], .st64),
  ([99, 111, 112, 121], .copy),
  ([102, 105, 108, 108], .fill),
  ([109, 99, 109, 112], .mcmp),
  ([97, 108, 108, 111, 99], .alloc),
  ([109, 97, 114, 107], .mark),
  ([114, 101, 108, 101, 97, 115, 101], .release),
  ([115, 116, 114, 101, 113], .streq),
  ([115, 116, 114, 104, 97, 115, 104], .strhash),
  ([116, 110, 101, 119], .tnew),
  ([116, 112, 117, 116], .tput),
  ([116, 103, 101, 116], .tget),
  ([103, 101, 116, 98], .getb),
  ([112, 117, 116, 98], .putb),
  ([112, 117, 116, 110], .putn),
  ([101, 120, 105, 116], .exit),
  ([99, 108, 111, 99, 107], .clock),
  ([99, 111, 114, 101], .core),
  ([115, 101, 110, 115, 111, 114], .sensor),
  ([112, 114, 111, 118, 103, 101, 116], .provget),
  ([99, 111, 110, 102, 103, 101, 116], .confget),
  ([100, 101, 109, 97, 110, 100], .demand)
]

def primOf (n : Bytes) : Option Prim := (primNames.find? (·.1 == n)).map (·.2)

def reserved (n : Bytes) : Bool := keywords.contains n || (primOf n).isSome

/-! ## The environment of declared names -/

structure WEnt where
  name : Bytes
  /-- inputs, including the hidden arena base -/
  ins  : Nat
  outs : Nat
  body : Option Word

structure Env where
  words : List WEnt
  /-- writable items: name and offset in the arena -/
  wdata : List (Bytes × Nat)
  arena : Nat
  /-- read-only items: name and index in `Prog.data` -/
  rdata : List (Bytes × Nat)
  data  : List (List Nat)

def Env.empty : Env := ⟨[], [], 0, [], []⟩

def findIdx {α : Type} (p : α → Bool) : List α → Nat → Option Nat
  | [], _ => none
  | x :: xs, i => if p x then some i else findIdx p xs (i + 1)

def Env.word? (e : Env) (n : Bytes) : Option (Nat × WEnt) := do
  let i ← findIdx (·.name == n) e.words 0
  let w ← e.words[i]?
  pure (i, w)

def Env.has (e : Env) (n : Bytes) : Bool :=
  e.words.any (·.name == n) || e.wdata.any (·.1 == n) || e.rdata.any (·.1 == n)

/-- A name may be declared when it is not a literal, a keyword, a primitive or
an existing global. -/
def Env.free (e : Env) (n : Bytes) : Bool := !litShaped n && !reserved n && !e.has n

def nodup : List Bytes → Bool
  | [] => true
  | x :: xs => !xs.contains x && nodup xs

/-! ## Compiling a word body -/

/-- What a word body sees: the globals, its locals (index 0 is the arena base,
whose name is empty and so cannot be written), and its result count. -/
structure Ctx where
  env    : Env
  locals : List Bytes
  outs   : Nat

/-- Code, the height after it (`none`: control does not fall through), and the
annotations it places, in the order their positions are reached. -/
structure Out where
  code : List Instr
  h    : Option Height
  ann  : List (Nat × Height)

/-- Where two arms of a branch meet. -/
def join : Option Height → Option Height → Option (Option Height)
  | some x, some y => if x = y then some (some x) else none
  | some x, none => some (some x)
  | none, some y => some (some y)
  | none, none => some none

/-- Append one instruction that needs `k` values on the data stack. -/
def emit1 (o : Out) (i : Instr) (k : Nat) (h' : Height → Option Height) : Option Out := do
  let h ← o.h
  if k ≤ h.d then pure ⟨o.code ++ [i], h' h, o.ann⟩ else none

mutual

/-- One form, starting at instruction index `pos` with heights `h`. `fuel`
bounds the depth; `asm` gives it the token count, which always suffices. -/
def cForm (cx : Ctx) : Nat → Nat → Height → SE → Option Out
  | 0, _, _, _ => none
  | _ + 1, _, h, .atom s =>
    if litShaped s then do
      let v ← litVal s
      pure ⟨[.lit v], some ⟨h.d + 1, h.a⟩, []⟩
    else
      match findIdx (· == s) cx.locals 0 with
      | some i => some ⟨[.locget i], some ⟨h.d + 1, h.a⟩, []⟩
      | none =>
        match cx.env.wdata.find? (·.1 == s) with
        | some (_, off) => some ⟨[.locget 0, .lit off, .prim .add], some ⟨h.d + 1, h.a⟩, []⟩
        | none =>
          match cx.env.rdata.find? (·.1 == s) with
          | some (_, i) => some ⟨[.str i], some ⟨h.d + 2, h.a⟩, []⟩
          | none => none
  | _ + 1, _, _, .str _ => none
  | _ + 1, _, _, .list [] => none
  | f + 1, pos, h, .list (.atom k :: args) =>
    if k = kDo then cSeq cx f pos h args
    else if k = kIf then
      match args with
      | [c, t] => do
        let oc ← cForm cx f pos h c
        let hc ← oc.h
        if hc.d < 1 then none else
        let h1 : Height := ⟨hc.d - 1, hc.a⟩
        let posT := pos + oc.code.length + 1
        let ot ← cForm cx f posT h1 t
        let endPos := posT + ot.code.length
        let hj ← join ot.h (some h1)
        pure ⟨oc.code ++ [.jz endPos] ++ ot.code, hj, oc.ann ++ ot.ann ++ [(endPos, h1)]⟩
      | [c, t, e] => do
        let oc ← cForm cx f pos h c
        let hc ← oc.h
        if hc.d < 1 then none else
        let h1 : Height := ⟨hc.d - 1, hc.a⟩
        let posT := pos + oc.code.length + 1
        let ot ← cForm cx f posT h1 t
        let jmpLen := if ot.h.isSome then 1 else 0
        let elsePos := posT + ot.code.length + jmpLen
        let oe ← cForm cx f elsePos h1 e
        let endPos := elsePos + oe.code.length
        let hj ← join ot.h oe.h
        let jmp : List Instr := if ot.h.isSome then [.jmp endPos] else []
        let endAnn : List (Nat × Height) := match hj with
          | some hh => [(endPos, hh)]
          | none => []
        pure ⟨oc.code ++ [.jz elsePos] ++ ot.code ++ jmp ++ oe.code, hj,
          oc.ann ++ ot.ann ++ [(elsePos, h1)] ++ oe.ann ++ endAnn⟩
      | _ => none
    else if k = kWhile then
      match args with
      | c :: body => do
        let oc ← cForm cx f pos h c
        let hc ← oc.h
        if hc.d < 1 then none else
        let h1 : Height := ⟨hc.d - 1, hc.a⟩
        let posB := pos + oc.code.length + 1
        let ob ← cSeq cx f posB h1 body
        match ob.h with
        | some hb =>
          if hb = h then
            let endPos := posB + ob.code.length + 1
            pure ⟨oc.code ++ [.jz endPos] ++ ob.code ++ [.jmp pos], some h1,
              [(pos, h)] ++ oc.ann ++ ob.ann ++ [(endPos, h1)]⟩
          else none
        | none =>
          let endPos := posB + ob.code.length
          pure ⟨oc.code ++ [.jz endPos] ++ ob.code, some h1,
            [(pos, h)] ++ oc.ann ++ ob.ann ++ [(endPos, h1)]⟩
      | [] => none
    else if k = kRet then do
      let os ← cSeq cx f pos h args
      let hs ← os.h
      if hs = ⟨cx.outs, 0⟩ then pure ⟨os.code ++ [.ret], none, os.ann⟩ else none
    else if k = kSet then
      match args with
      | .atom x :: es => do
        let i ← findIdx (· == x) cx.locals 0
        let os ← cSeq cx f pos h es
        emit1 os (.locset i) 1 fun hs => some ⟨hs.d - 1, hs.a⟩
      | _ => none
    else if k = kPick then
      match args with
      | [.atom n] =>
        if litShaped n then do
          let v ← litVal n
          if v < h.d then pure ⟨[.pick v], some ⟨h.d + 1, h.a⟩, []⟩ else none
        else none
      | _ => none
    else if k = kTor then do
      let os ← cSeq cx f pos h args
      emit1 os .tor 1 fun hs => some ⟨hs.d - 1, hs.a + 1⟩
    else if k = kFromr then
      match args with
      | [] => if 1 ≤ h.a then some ⟨[.fromr], some ⟨h.d + 1, h.a - 1⟩, []⟩ else none
      | _ => none
    else if k = kRfetch then
      match args with
      | [] => if 1 ≤ h.a then some ⟨[.rfetch], some ⟨h.d + 1, h.a⟩, []⟩ else none
      | _ => none
    else
      match primOf k with
      | some p => do
        let os ← cSeq cx f pos h args
        emit1 os (.prim p) p.eff.1 fun hs =>
          if p = .exit then none else some ⟨hs.d - p.eff.1 + p.eff.2, hs.a⟩
      | none =>
        match cx.env.word? k with
        | some (i, w) => do
          let os ← cSeq cx f pos h args
          let hs ← os.h
          let hb : Height := ⟨hs.d + 1, hs.a⟩
          if w.ins ≤ hb.d then
            pure ⟨os.code ++ [.locget 0, .call i], some ⟨hb.d - w.ins + w.outs, hb.a⟩, os.ann⟩
          else none
        | none => none
  | _ + 1, _, _, .list (_ :: _) => none

/-- A sequence of forms. A form after which control does not fall through must
be the last one. -/
def cSeq (cx : Ctx) : Nat → Nat → Height → List SE → Option Out
  | 0, _, _, _ => none
  | _ + 1, _, h, [] => some ⟨[], some h, []⟩
  | f + 1, pos, h, e :: es => do
    let o ← cForm cx f pos h e
    match o.h, es with
    | none, [] => some o
    | none, _ :: _ => none
    | some h', _ => do
      let r ← cSeq cx f (pos + o.code.length) h' es
      some ⟨o.code ++ r.code, r.h, o.ann ++ r.ann⟩

end

/-! ## Top-level forms -/

/-- Limits that keep every count of the bytecode inside its field. -/
def CAP : Nat := 2 ^ 24
def ARENA_CAP : Nat := 2 ^ 40
def OUTS_CAP : Nat := 2 ^ 16

/-- A non-negative literal below `cap`. -/
def smallLit (s : Bytes) (cap : Nat) : Option Nat :=
  if litShaped s then do
    let v ← litVal s
    if v < cap then some v else none
  else none

def width (ty : Bytes) : Option Nat :=
  if ty = kI64 then some 8 else if ty = kI8 then some 1 else none

/-- The bytes of a constant table item. -/
def tableItem (w : Nat) (s : SE) : Option (List Nat) :=
  match s with
  | .atom a =>
    if litShaped a then do
      let v ← litVal a
      if w = 8 then some (leBytes v 8)
      else if v < 256 ∨ M - 128 ≤ v then some [v % 256] else none
    else none
  | _ => none

def names : List SE → Option (List Bytes)
  | [] => some []
  | .atom a :: r => (names r).map (a :: ·)
  | _ :: _ => none

def Env.addWord (e : Env) (w : WEnt) : Env := { e with words := e.words ++ [w] }

def topForm (fuel : Nat) (e : Env) : SE → Option Env
  | .list (.atom k :: rest) =>
    if k = kData then
      match rest with
      | [.atom n, .atom ty, .atom cnt] => do
        let w ← width ty
        let c ← smallLit cnt ARENA_CAP
        if e.free n ∧ e.arena + w * c < ARENA_CAP then
          pure { e with wdata := e.wdata ++ [(n, e.arena)], arena := e.arena + w * c }
        else none
      | _ => none
    else if k = kText then
      match rest with
      | [.atom n, .str s] =>
        if e.free n then
          some { e with rdata := e.rdata ++ [(n, e.data.length)], data := e.data ++ [s] }
        else none
      | _ => none
    else if k = kTable then
      match rest with
      | .atom n :: .atom ty :: vals => do
        let w ← width ty
        let bs ← vals.mapM (tableItem w)
        if e.free n then
          pure { e with rdata := e.rdata ++ [(n, e.data.length)], data := e.data ++ [bs.flatten] }
        else none
      | _ => none
    else if k = kForward then
      match rest with
      | [.atom n, .list ps, .atom o] => do
        let pn ← names ps
        let outs ← smallLit o OUTS_CAP
        if e.free n then pure (e.addWord ⟨n, pn.length + 1, outs, none⟩) else none
      | _ => none
    else if k = kWord then
      match rest with
      | .atom n :: .list ps :: .atom o :: body => do
        let pn ← names ps
        let outs ← smallLit o OUTS_CAP
        let ins := pn.length + 1
        -- a forwarded word keeps its index and must keep its signature; a new
        -- word is registered before its body, so it may call itself
        let (i, e1) ← match e.word? n with
          | some (i, w) =>
            if w.body.isNone ∧ w.ins = ins ∧ w.outs = outs then some (i, e) else none
          | none => if e.free n then some (e.words.length, e.addWord ⟨n, ins, outs, none⟩) else none
        let (decls, forms) ← match body with
          | .list (.atom l :: ds) :: fs => if l = kLocal then (names ds).map (·, fs) else some ([], body)
          | _ => some ([], body)
        let locs := pn ++ decls
        if nodup locs ∧ locs.all e1.free then
          let cx : Ctx := ⟨e1, [] :: locs, outs⟩
          let ob ← cSeq cx fuel ins ⟨0, 0⟩ forms
          let tail ← match ob.h with
            | some h => if h = ⟨outs, 0⟩ then some [Instr.ret] else none
            | none => some []
          -- the base arrives on top: store it in local 0, then the explicit
          -- inputs, last first, in locals `pn.length` down to 1
          let prologue := Instr.locset 0 :: (List.range' 1 pn.length).reverse.map Instr.locset
          let wd : Word := ⟨ins, outs, locs.length + 1, prologue ++ ob.code ++ tail, ob.ann⟩
          pure { e1 with words := e1.words.set i { name := n, ins := ins, outs := outs, body := some wd } }
        else none
      | _ => none
    else none
  | _ => none

/-! ## Field widths

Every immediate and count of the bytecode has a fixed width (`Bytecode.lean`).
These are the bounds `decode_enc` requires (`InstrBound`, `AnnBound`,
`WordBound` and `ProgBound` in `Bootstrap.SporosX1FinalParser` and
`Bootstrap.SporosX1FinalRefuse`), as booleans. The text cap does not imply them:
stack heights grow with every call's results, so a few hundred kilobytes of
text can push a height or a `pick` operand past 2^32. -/

def U32 : Nat := 256 ^ 4

def instrFits : Instr → Bool
  | .lit n => decide (n < 256 ^ 8)
  | .str i | .pick i | .locget i | .locset i | .jmp i | .jz i | .jnz i | .call i => decide (i < U32)
  | _ => true

def annFits (x : Nat × Height) : Bool := decide (x.1 < U32 ∧ x.2.d < U32 ∧ x.2.a < U32)

def wordFits (w : Word) : Bool :=
  decide (w.ins < U32 ∧ w.outs < U32 ∧ w.locals < U32 ∧ w.code.length < U32 ∧ w.ann.length < U32) &&
    w.code.all instrFits && w.ann.all annFits

def progFits (p : Prog) : Bool :=
  decide (p.main < U32 ∧ p.words.length < U32 ∧ p.data.length < U32) &&
    p.data.all (fun d => decide (d.length < U32)) && p.words.all wordFits

/-! ## Capacities

Fixed capacities let the L1₀ bytecode allocate every buffer once, at start, so
its proof never reasons about allocation (the decision of 2026-11-22 for L1). A
text beyond any of them is refused here, and so by L1₀. The nesting depth is
bounded in `readStep` (`DEPTH_CAP`). Each bound is far above what the L1 and L2
texts need. -/

def WORDS_CAP : Nat := 2 ^ 16
def ITEMS_CAP : Nat := 2 ^ 16
def LOCALS_CAP : Nat := 2 ^ 10
def CODE_CAP : Nat := 2 ^ 20
def OUT_CAP : Nat := 2 ^ 26

/-- The length of `Instr.enc`, `Word.enc` and `Prog.enc`, without building the bytes. -/
def instrLen : Instr → Nat
  | .prim _ | .tor | .fromr | .rfetch | .ret => 1
  | .lit _ => 9
  | _ => 5

def wordLen (w : Word) : Nat := 20 + (w.code.map instrLen).sum + 12 * w.ann.length

def progLen (p : Prog) : Nat :=
  16 + (p.data.map (fun d => 4 + d.length)).sum + (p.words.map wordLen).sum

theorem instrLen_eq (i : Instr) : instrLen i = i.enc.length := by
  cases i <;> simp [instrLen, Instr.enc, leBytes]

theorem wordLen_eq (w : Word) : wordLen w = w.enc.length := by
  simp only [wordLen, Word.enc, List.length_append, List.length_flatMap, leBytes, List.length_map,
    List.length_range]
  rw [show w.code.map instrLen = w.code.map (fun i => i.enc.length) from
    List.map_congr_left (fun i _ => instrLen_eq i)]
  simp [List.map_const', List.sum_replicate_nat]
  omega

theorem progLen_eq (p : Prog) : progLen p = p.enc.length := by
  simp only [progLen, Prog.enc, List.length_append, List.length_flatMap, leBytes, List.length_map,
    List.length_range, List.length_cons, List.length_nil]
  rw [show p.words.map wordLen = p.words.map (fun w => w.enc.length) from
    List.map_congr_left (fun w _ => wordLen_eq w)]

def limitsOk (e : Env) (p : Prog) : Bool :=
  decide (p.words.length < WORDS_CAP) &&
  decide (e.wdata.length + e.rdata.length < ITEMS_CAP) &&
  p.words.all (fun w => decide (w.locals ≤ LOCALS_CAP ∧ w.code.length < CODE_CAP ∧ w.ann.length < CODE_CAP)) &&
  decide (progLen p < OUT_CAP)

/-! ## The assembler -/

/-- The program of a list of top-level forms read from a text of `n` tokens (the
fuel bound). Split out of `asm` so that L1 (`Sporos.Asm1`) can assemble the forms
it has stripped of their type annotations. -/
def asmForms (n : Nat) (forms : List SE) : Option Prog := do
  let e ← forms.foldlM (topForm (n + 1)) Env.empty
  let ws ← e.words.mapM (·.body)
  let (mi, mw) ← e.word? kMain
  if mw.ins = 1 ∧ mw.outs = 0 then
    let entry : Word := ⟨0, 0, 0, [.lit e.arena, .prim .alloc, .call mi, .ret], []⟩
    let p : Prog := ⟨ws ++ [entry], e.data, ws.length⟩
    if progFits p ∧ limitsOk e p then pure p else none
  else none

/-- The program a text denotes, or `none` when L1₀ must refuse it. -/
def asm (t : Bytes) : Option Prog := do
  if CAP ≤ t.length then none else
  let ts ← lex t
  let forms ← read ts
  asmForms ts.length forms

/-! ## Sanity of the constants -/

theorem keywords_spelled :
    keywords = ["word", "forward", "data", "text", "table", "local", "do", "if", "while",
      "ret", "set", "pick", "tor", "fromr", "rfetch"].map b ∧
    kI8 = b "i8" ∧ kI64 = b "i64" ∧ kMain = b "main" := by decide

theorem primNames_order : primNames.map (·.2) = Prim.all := by decide

theorem primNames_spelled :
    primNames.map (·.1) = ["dup", "drop", "swap", "over", "rot", "nip", "tuck", "add", "sub", "mul", "divu", "modu",
      "divs", "mods", "neg", "band", "bor", "bxor", "bnot", "shl", "shr", "sar", "eq", "ne",
      "ltu", "lts", "leu", "les", "ld8", "st8", "ld16", "st16", "ld32", "st32", "ld64", "st64",
      "copy", "fill", "mcmp", "alloc", "mark", "release", "streq", "strhash", "tnew", "tput",
      "tget", "getb", "putb", "putn", "exit", "clock", "core", "sensor", "provget", "confget",
      "demand"].map b := by decide

theorem primNames_nodup : nodup (primNames.map (·.1)) = true := by decide

end Sporos.Asm
