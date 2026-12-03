/-
`sporos-asm`: the L1₀ specification as a program, the oracle of the L1₀ differential.

    sporos-asm < text > program.spb

It reads the whole text from standard input and writes `Prog.enc p` when
`Sporos.Asm.asm` gives `some p`; otherwise it writes nothing and exits 1. It is
compiled Lean, so it judges nothing by itself: the L1₀ bytecode is compared with
it, and the agreement is a test, not a proof.
-/
import Sporos.Asm

open Sporos Sporos.Asm in
def main : IO UInt32 := do
  let stdin ← IO.getStdin
  let input ← stdin.readBinToEnd
  match asm (input.toList.map UInt8.toNat) with
  | none => return 1
  | some p =>
    let stdout ← IO.getStdout
    stdout.write (ByteArray.mk ((Prog.enc p).map UInt8.ofNat).toArray)
    stdout.flush
    return 0
