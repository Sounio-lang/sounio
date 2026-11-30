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
  /-- value mismatches in the tininess boundary class: the silicon returned the
      signed minimum normal, the model returned the zero of the same sign, and
      the exact (unrounded) result is nonzero and strictly below 2^-126. -/
  boundary : Nat := 0
  /-- model NaN results that are not the contract literal 0x7FC00000 -/
  badnan : Nat := 0
  deriving Inhabited

def Tally.add (t : Tally) (model hw : UInt32) (exactTiny : Bool) : Tally × Bool :=
  -- The contract fixes the NaN literal; hardware payloads are tolerated, model ones are not.
  if isNaN model && model != canonNaN then ({ t with badnan := t.badnan + 1 }, true)
  else if model == hw then ({ t with exact := t.exact + 1 }, false)
  else if isNaN model && isNaN hw then ({ t with nanpay := t.nanpay + 1 }, false)
  else if isNaN model || isNaN hw then ({ t with nanclass := t.nanclass + 1 }, true)
  else
    let bnd := (hw &&& 0x7FFFFFFF) == 0x00800000 && (model &&& 0x7FFFFFFF) == 0 &&
      (hw &&& 0x80000000) == (model &&& 0x80000000) && exactTiny
    ({ t with value := t.value + 1, boundary := t.boundary + (if bnd then 1 else 0) }, true)

/-- The exact, unrounded result of an op (DAZ applied to the operands). -/
def exactV (op : String) (a b c : UInt32) : V :=
  match op with
  | "add" => sumV (decode a) (decode b)
  | "sub" => sumV (decode a) (decode (negBits b))
  | "mul" => prodV (decode a) (decode b)
  | _ => sumV (prodV (decode a) (decode b)) (decode c)

/-- Nonzero finite exact value strictly below 2^-126 in magnitude. -/
def tinyV : V → Bool
  | .fin _ m e => m != 0 && decide ((Nat.log2 m : Int) + e < -126)
  | _ => false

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
    -- Only the four modelled operations are accepted: an unknown name must not be
    -- evaluated as fma and tallied as a certified match.
    if !ops.contains op then throw (IO.userError s!"unsupported op '{op}': {line}")
    match parseHex sa, parseHex sb, parseHex sc, parseHex sr with
    | some a, some b, some c, some r =>
      let i := opIdx op
      let ma := eval .afterRounding op a b c
      let mb := eval .beforeRounding op a b c
      let tiny := tinyV (exactV op a b c)
      let (ta, badA) := after[i]!.add ma r tiny
      let (tb, badB) := before[i]!.add mb r tiny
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
    IO.println s!"{name} {op}: exact={t.exact} nanpay={t.nanpay} nanclass={t.nanclass} value={t.value} boundary={t.boundary} badnan={t.badnan}"
    bad := bad + t.nanclass + t.value + t.badnan
    pay := pay + t.nanpay
  return (bad, pay)

/-- Negative and positive controls for the tally itself. Each must hold, or the
    checker could pass a model that breaks the contract. -/
def selftest : IO UInt32 := do
  let z : Tally := {}
  let mut fails := 0
  -- C1: a model NaN other than 0x7FC00000 is a violation even when silicon agrees.
  let (t1, b1) := z.add 0xFFC00000 0xFFC00000 false
  if !(t1.badnan == 1 && b1) then
    IO.println "SELFTEST_FAIL C1 noncanonical model NaN accepted"; fails := fails + 1
  -- C2: the canonical model NaN against a different hardware payload is tolerated.
  let (t2, b2) := z.add canonNaN 0xFFC00000 false
  if !(t2.nanpay == 1 && !b2) then
    IO.println "SELFTEST_FAIL C2 hardware payload not tolerated"; fails := fails + 1
  -- C3: an exact result equal to the minimum normal is not in the boundary class.
  let tiny3 := tinyV (exactV "mul" 0x00800000 0x3F800000 0)
  let (t3, _) := z.add 0x00000000 0x00800000 tiny3
  if !(tiny3 == false && t3.value == 1 && t3.boundary == 0) then
    IO.println "SELFTEST_FAIL C3 output-only boundary classification"; fails := fails + 1
  -- C4: (1 + 2^-23)(1 - 2^-23) 2^-126 is strictly below 2^-126: boundary class.
  let tiny4 := tinyV (exactV "mul" 0x00800001 0x3F7FFFFE 0)
  let (t4, _) := z.add 0x00000000 0x00800000 tiny4
  if !(tiny4 && t4.boundary == 1) then
    IO.println "SELFTEST_FAIL C4 true boundary missed"; fails := fails + 1
  -- C5: the model itself emits the contract literal for an invalid operation.
  if add .afterRounding 0x7F800000 0xFF800000 != 0x7FC00000 then
    IO.println "SELFTEST_FAIL C5 model NaN literal"; fails := fails + 1
  -- C6: an unmodelled operation name is not one of the accepted ops.
  if ops.contains "div" || !(ops.contains "fma") then
    IO.println "SELFTEST_FAIL C6 op whitelist"; fails := fails + 1
  if fails == 0 then IO.println "BINARY32_CHECK_SELFTEST_PASS controls=6"
  return (if fails == 0 then 0 else 1)

end Det.Binary32Check

open Det.Binary32Check in
def main (args : List String) : IO UInt32 := do
  if args == ["selftest"] then return (← selftest)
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
