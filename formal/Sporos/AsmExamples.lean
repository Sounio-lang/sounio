/-
Sanity of the L1₀ specification `Sporos.Asm.asm`, checked by the kernel
(`decide`, never `native_decide`).

Predictions, written before the first build of this file (2026-12-03):
* `tiny`: `(word main () 0)` gives two words, `main` = `[locset 0, ret]` and the
  entry word `[lit 0, alloc, call 0, ret]`, with `Prog.main = 1`.
* `hello` passes `checkProg` and, run on the reference semantics, halts with
  exit 0 after printing `Hi L1` and a newline.
* `evenOdd` (forward declaration, mutual recursion, an arena item, a constant
  table, hexadecimal and negative literals) passes `checkProg` and prints
  `112` and a newline.
* Every text in `refused` is refused (`asm = none`), and the two boundary
  literals in `accepted` are accepted.
-/
import Sporos.Asm

namespace Sporos.Asm.Examples

open Sporos Sporos.Asm

/-- A fixed physical world: the examples do not read the clock or sensors. -/
def ph0 : Phys := ⟨fun _ => 0, fun _ => 0, fun _ _ => 0, fun _ => 0⟩

/-- Exit code and output bytes of a run of at most `fuel` steps. -/
def runOut (p : Prog) (inp : List Nat) (fuel : Nat) : Option (Nat × List Nat) :=
  match run p ph0 fuel (init p 4096 inp) with
  | .halt c out => some (c, out.reverse.map (·.1))
  | _ => none

def tiny : String := "(word main () 0)"

theorem tiny_enc :
    (asm (b tiny)).map Prog.enc =
      some (Prog.enc ⟨[⟨1, 0, 1, [.locset 0, .ret], []⟩,
                       ⟨0, 0, 0, [.lit 0, .prim .alloc, .call 0, .ret], []⟩], [], 1⟩) := by
  decide

def hello : String :=
  "; print a string
(text msg \"Hi L1
\")
(word main () 0
  (local a n)
  (set n msg) (set a)
  (while (ne n 0)
    (putb (ld8 a))
    (set a (add a 1))
    (set n (sub n 1))))"

theorem hello_checked : (asm (b hello)).map checkProg = some true := by
  decide +kernel

theorem hello_runs : (asm (b hello)).bind (fun p => runOut p [] 1000) = some (0, b "Hi L1\n") := by
  decide +kernel

def evenOdd : String :=
  "(data cell i64 2)
(table digits i8 48 49 50 51 52 53 54 55 56 57)
(forward odd (n) 1)
(word even (n) 1 (if (eq n 0) 1 (odd (sub n 1))))
(word odd (n) 1 (if (eq n 0) 0 (even (sub n 1))))
(word digit (d) 0 (putb (ld8 (add (drop digits) d))))
(word main () 0
  (st64 0x2a cell)
  (digit (even 10))
  (digit (odd 7))
  (digit (modu (ld64 cell) 10))
  (putb (add -38 48)))"

theorem evenOdd_checked : (asm (b evenOdd)).map checkProg = some true := by
  decide +kernel

theorem evenOdd_runs : (asm (b evenOdd)).bind (fun p => runOut p [] 3000) = some (0, b "112\n") := by
  decide +kernel

def refused : List String :=
  [ "(word main () 0",                                   -- unbalanced
    "(word main () 0 (putb x))",                         -- undefined name
    "(forward f () 0) (word main () 0)",                 -- forward never defined
    "(word main () 0 (if 1 2))",                         -- arms end at different heights
    "(word main () 0 (drop 18446744073709551616))",      -- 2^64
    "(word main () 0 (drop -9223372036854775809))",      -- below -2^63
    "(word main () 0 (drop 0xFF))",                      -- upper-case hexadecimal
    "(text s \"open) (word main () 0)",                  -- unterminated string
    "(word main (x) 0)",                                 -- main takes parameters
    "(data add i8 1) (word main () 0)",                  -- a primitive's name
    "(word main () 0 (ret) (putb 1))",                   -- code after `ret`
    "(word main () 0 (local x x))",                      -- duplicate local
    "(word main () 1 7)",                                -- main returns a value
    "(word f () 0) (word f () 0) (word main () 0)" ]     -- defined twice

theorem refused_all : refused.all (fun s => (asm (b s)).isNone) = true := by decide

def accepted : List String :=
  [ "(word main () 0 (drop 18446744073709551615))",
    "(word main () 0 (drop -9223372036854775808))" ]

theorem accepted_all : accepted.all (fun s => (asm (b s)).isSome) = true := by decide

end Sporos.Asm.Examples
