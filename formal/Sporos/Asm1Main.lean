import Sporos.Asm1

open Sporos

/-- Binary oracle for the L1 bootstrap differential. -/
def main : IO UInt32 := do
  let stdin ← IO.getStdin
  let input ← stdin.readBinToEnd
  match Asm1.asm1 (input.toList.map UInt8.toNat) with
  | none => return 1
  | some p =>
    let stdout ← IO.getStdout
    stdout.write (ByteArray.mk ((Prog.enc p).map UInt8.ofNat).toArray)
    stdout.flush
    return 0
