/-
  formal/lean4/det/Det/Binary32Check.lean

  Differential checker: reads `<op> <a> <b> <c> <hw>` lines (hex) produced by
  tests/oracles/binary32_det/x86_ftz_daz_vectors.cpp and compares the silicon
  result with `Det.Binary32` under both tininess rules.

  Counted per op and per rule:
    exact    bit-identical
    nanpay   both NaN, payload differs (the contract canonicalizes NaN)
    nanclass one NaN, the other not
    value    both non-NaN, bits differ
  Exit code 0 iff `nanclass = value = 0` for the rule named in argv[1]
  (`after` or `before`).
-/
import Det.Binary32

open Det.Binary32

namespace Det.Binary32Check

def hexDigit (c : Char) : Option Nat :=
  if '0' ≤ c ∧ c ≤ '9' then some (c.toNat - '0'.toNat)
  else if 'a' ≤ c ∧ c ≤ 'f' then some (c.toNat - 'a'.toNat + 10)
  else if 'A' ≤ c ∧ c ≤ 'F' then some (c.toNat - 'A'.toNat + 10)
  else none

def parseHex (s : String) : Option UInt32 :=
  s.foldl (fun acc c => acc.bind fun v => (hexDigit c).map fun d => v * 16 + d) (some 0)
    |>.map UInt32.ofNat

def isNaN (x : UInt32) : Bool := decode x == .nan

def hex8 (x : UInt32) : String :=
  let s := String.ofList (Nat.toDigits 16 x.toNat)
  "".pushn '0' (8 - s.length) ++ s

structure Tally where
  exact : Nat := 0
  nanpay : Nat := 0
  nanclass : Nat := 0
  value : Nat := 0
  /-- value mismatches where the silicon returned the signed minimum normal and
      the model returned the zero of the same sign: the tininess boundary. -/
  boundary : Nat := 0
  deriving Inhabited

def Tally.add (t : Tally) (model hw : UInt32) : Tally × Bool :=
  if model == hw then ({ t with exact := t.exact + 1 }, false)
  else if isNaN model && isNaN hw then ({ t with nanpay := t.nanpay + 1 }, false)
  else if isNaN model || isNaN hw then ({ t with nanclass := t.nanclass + 1 }, true)
  else
    let bnd := (hw &&& 0x7FFFFFFF) == 0x00800000 && (model &&& 0x7FFFFFFF) == 0 &&
      (hw &&& 0x80000000) == (model &&& 0x80000000)
    ({ t with value := t.value + 1, boundary := t.boundary + (if bnd then 1 else 0) }, true)

def ops : List String := ["add", "sub", "mul", "fma"]

def eval (t : Tininess) (op : String) (a b c : UInt32) : UInt32 :=
  match op with
  | "add" => add t a b
  | "sub" => sub t a b
  | "mul" => mul t a b
  | _ => fma t a b c

def opIdx (op : String) : Nat :=
  match op with
  | "add" => 0 | "sub" => 1 | "mul" => 2 | _ => 3

partial def loop (h : IO.FS.Handle) (after before : Array Tally)
    (shown : Nat) (lines : Nat) : IO (Array Tally × Array Tally × Nat) := do
  let line ← h.getLine
  if line.isEmpty then return (after, before, lines)
  let ws := (line.trimAscii.toString.splitOn " ").filter (· ≠ "")
  match ws with
  | [op, sa, sb, sc, sr] =>
    match parseHex sa, parseHex sb, parseHex sc, parseHex sr with
    | some a, some b, some c, some r =>
      let i := opIdx op
      let ma := eval .afterRounding op a b c
      let mb := eval .beforeRounding op a b c
      let (ta, badA) := after[i]!.add ma r
      let (tb, badB) := before[i]!.add mb r
      let mut shown := shown
      if (badA || badB) && shown < 12 then
        IO.println s!"diff {op} {sa} {sb} {sc} hw={sr} after={hex8 ma} before={hex8 mb}"
        shown := shown + 1
      loop h (after.set! i ta) (before.set! i tb) shown (lines + 1)
    | _, _, _, _ => throw (IO.userError s!"bad hex: {line}")
  | _ => throw (IO.userError s!"bad line: {line}")

def report (name : String) (ts : Array Tally) : IO (Nat × Nat) := do
  let mut bad := 0
  let mut pay := 0
  for (op, i) in ops.zip (List.range 4) do
    let t := ts[i]!
    IO.println s!"{name} {op}: exact={t.exact} nanpay={t.nanpay} nanclass={t.nanclass} value={t.value} boundary={t.boundary}"
    bad := bad + t.nanclass + t.value
    pay := pay + t.nanpay
  return (bad, pay)

end Det.Binary32Check

open Det.Binary32Check in
def main (args : List String) : IO UInt32 := do
  let (mode, path) := match args with
    | [m, p] => (m, p)
    | _ => ("after", "/dev/stdin")
  let h ← IO.FS.Handle.mk path .read
  let z : Array Tally := Array.replicate 4 {}
  let (after, before, n) ← loop h z z 0 0
  IO.println s!"lines={n}"
  let (badA, payA) ← report "after" after
  let (badB, payB) ← report "before" before
  IO.println s!"summary after: mismatches={badA} nanpay={payA}"
  IO.println s!"summary before: mismatches={badB} nanpay={payB}"
  let bad := if mode == "before" then badB else badA
  return if bad == 0 then 0 else 1
