/-
sporos_lrun_verify.lean — Lean 4.33.0 executable runner for SporosProvLen.lrun.

Proved observationally bisimilar to `Sporos.run pr Sporos.noPhys` by
`SporosProvLen.lrun_sim` (`formal/Bootstrap/SporosProvLen.lean`), this runner
verifies programs whose binary provenance DAG represents > 2^64 paths (so
`Sporos/Dag.lean:leaves` cannot materialize `List Origin` in RAM) directly
against the Lean 4 `SporosProvLen` formal semantics.

Usage (from `formal/`):
  SPOROS_SPB=<prog.spb> SPOROS_CERT=<cert_file> SPOROS_OUT=<out_file> lake env lean ../demos/anniversary_year1/sporos_lrun_verify.lean
  (Uses `IO.getEnv` + `#eval` because `Bootstrap.SporosProvLen` transitively imports
  `Sporos.Examples`, which already declares `_root_.main`, and writes raw bytes to
  `SPOROS_OUT` because `lake env lean` intercepts `#eval` stdout before `IO.Process.exit`.)
-/
import Sporos.Bytecode
import Sporos.Check
import Bootstrap.SporosProvLen

namespace SporosLrunVerify

open Sporos SporosProvLen

def main (args : List String) : IO UInt32 := do
  let stderr ← IO.getStderr
  match args with
  | [progPath, certPath] =>
    let progBytes ← IO.FS.readBinFile progPath
    match decode (progBytes.toList.map UInt8.toNat) with
    | none =>
      stderr.putStrLn s!"sporos_lrun_verify: {progPath}: not a Sporos bytecode file"
      return 1
    | some pr =>
      if !checkProg pr then
        stderr.putStrLn s!"sporos_lrun_verify: {progPath}: refused by the checker"
        return 1
      let certBytes ← IO.FS.readBinFile certPath
      let inp := certBytes.toList.map UInt8.toNat
      match lrun pr 50000 (linit pr (1 <<< 24) inp) with
      | .halt code out =>
        let payload := ByteArray.mk (out.reverse.map Nat.toUInt8).toArray
        match (← IO.getEnv "SPOROS_OUT") with
        | some outPath => IO.FS.writeBinFile outPath payload
        | none =>
          let stdout ← IO.getStdout
          stdout.write payload
          stdout.flush
        return code.toUInt32
      | .fail _ =>
        stderr.putStrLn "sporos_lrun_verify: run failed"
        return 1
      | .next _ =>
        stderr.putStrLn "sporos_lrun_verify: out of fuel"
        return 1
  | _ =>
    stderr.putStrLn "usage: sporos_lrun_verify <prog.spb> <cert_file>"
    return 1

end SporosLrunVerify

#eval show IO Unit from do
  let spb ← IO.getEnv "SPOROS_SPB"
  let cert ← IO.getEnv "SPOROS_CERT"
  let code ← match spb, cert with
    | some p, some c => SporosLrunVerify.main [p, c]
    | _, _ =>
      let stderr ← IO.getStderr
      stderr.putStrLn "usage: SPOROS_SPB=<prog.spb> SPOROS_CERT=<cert_file> lake env lean sporos_lrun_verify.lean"
      pure 1
  IO.Process.exit code.toUInt8
