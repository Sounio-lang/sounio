/-
`sporos-asm`: the L1₀ specification as a program, the oracle of the L1₀ differential.

    sporos-asm < text > program.spb
    sporos-asm --listing [TITLE] < text > program.hex

It reads the whole text from standard input and writes `Prog.enc p` when
`Sporos.Asm.asm` gives `some p`; otherwise it writes nothing and exits 1. It is
compiled Lean, so it judges nothing by itself: the L1₀ bytecode is compared with
it, and the agreement is a test, not a proof.

With `--listing` it writes the same bytes as an annotated listing in format A
(`bootstrap/roots/a/README.md`), which `seed-a` turns back into exactly
`Prog.enc p`; the comments name every field, instruction and annotation.
-/
import Sporos.Asm

namespace Sporos.Asm.Listing

open Sporos Sporos.Asm

def hex2 (n : Nat) : String :=
  let d := "0123456789abcdef".toList
  String.ofList [d[n / 16 % 16]!, d[n % 16]!]

def hexBytes (bs : List Nat) : String := " ".intercalate (bs.map hex2)

/-- One line: the bytes, padded to a column, then the comment. -/
def line (bs : List Nat) (c : String) : String :=
  let h := hexBytes bs
  h ++ String.ofList (List.replicate (36 - min 35 h.length) ' ') ++ "# " ++ c ++ "\n"

/-- `bs` in pieces of 16 bytes, carrying the rest forward (linear in its length). -/
def chunks16 : List Nat → List (List Nat)
  | [] => []
  | bs@(_ :: _) => bs.take 16 :: chunks16 (bs.drop 16)
termination_by bs => bs.length
decreasing_by simp_all; omega

/-- Printable ASCII of a name or string, other bytes as `.`, for comments. -/
def ascii (bs : List Nat) : String :=
  String.ofList (bs.map fun c => if 32 ≤ c ∧ c < 127 then Char.ofNat c else '.')

def mnemonic : Instr → String
  | .prim p => (primNames.find? (·.2 == p)).elim "prim" (ascii ·.1)
  | .lit n => s!"lit {n}"
  | .str i => s!"str {i}"
  | .pick n => s!"pick {n}"
  | .tor => "tor" | .fromr => "fromr" | .rfetch => "rfetch"
  | .locget i => s!"locget {i}"
  | .locset i => s!"locset {i}"
  | .jmp t => s!"jmp {t}"
  | .jz t => s!"jz {t}"
  | .jnz t => s!"jnz {t}"
  | .call w => s!"call {w}"
  | .ret => "ret"

def wordListing (i : Nat) (name : String) (w : Word) : String :=
  let hdr :=
    s!"\n# ---------------------------------------------------------------- word {i}: {name}\n" ++
    line (leBytes w.ins 4) s!"ins {w.ins}" ++ line (leBytes w.outs 4) s!"outs {w.outs}" ++
    line (leBytes w.locals 4) s!"locals {w.locals}" ++
    line (leBytes w.code.length 4) s!"{w.code.length} instructions" ++
    line (leBytes w.ann.length 4) s!"{w.ann.length} annotations"
  let code := (w.code.zipIdx).foldl (fun acc (ins, k) => acc ++ line ins.enc s!"{k}: {mnemonic ins}") ""
  let anns := w.ann.foldl (fun acc a =>
    acc ++ line (leBytes a.1 4 ++ leBytes a.2.d 4 ++ leBytes a.2.a 4) s!"at {a.1}: height {a.2.d}, aux {a.2.a}") ""
  hdr ++ code ++ anns

/-- The listing of `p`; `names` are the user's word names, in index order. -/
def listing (title : String) (p : Prog) (names : List String) : String :=
  let head :=
    s!"# {ascii (title.toList.map Char.toNat)}\n# Prog.enc (asm source), written by sporos-asm --listing; {progLen p} bytes.\n\n" ++
    line [0x53, 0x50, 0x52, 0x31] "SPR1" ++ line (leBytes p.main 4) s!"main = word {p.main} (the entry word)" ++
    line (leBytes p.words.length 4) s!"{p.words.length} words" ++
    line (leBytes p.data.length 4) s!"{p.data.length} data items"
  let data := (p.data.zipIdx).foldl (fun acc (d, k) =>
    acc ++ s!"\n# ---------------------------------------------------------------- data item {k}\n" ++
      line (leBytes d.length 4) s!"{d.length} bytes" ++
      (chunks16 d).foldl (fun a c => a ++ line c (ascii c)) "") ""
  let words := (p.words.zipIdx).foldl (fun acc (w, k) =>
    acc ++ wordListing k (names.getD k "entry: allocate the arena, call main") w) ""
  head ++ data ++ words

/-- The user's word names, recomputed the way `asm` computes the environment. -/
def wordNames (t : Bytes) : List String := Id.run do
  let some ts := lex t | return []
  let some forms := read ts | return []
  let some e := forms.foldlM (topForm (ts.length + 1)) Env.empty | return []
  return e.words.map (ascii ·.name)

end Sporos.Asm.Listing

open Sporos Sporos.Asm in
def main (args : List String) : IO UInt32 := do
  let stdin ← IO.getStdin
  let input ← stdin.readBinToEnd
  let t := input.toList.map UInt8.toNat
  match asm t with
  | none => return 1
  | some p =>
    let stdout ← IO.getStdout
    if args.head? == some "--listing" then
      let title := if args.length > 1 then " ".intercalate args.tail else "a Sporos program"
      stdout.putStr (Listing.listing title p (Listing.wordNames t))
    else
      stdout.write (ByteArray.mk ((Prog.enc p).map UInt8.ofNat).toArray)
    stdout.flush
    return 0
