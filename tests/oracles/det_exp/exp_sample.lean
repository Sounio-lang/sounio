import Det.Exp

open Det.Binary32
open Det.Binary32.Exp

def hex8 (x : UInt32) : String :=
  let s := String.ofList (Nat.toDigits 16 x.toNat)
  "".pushn '0' (8 - s.length) ++ s

def edgeInputs : List UInt32 :=
  [ 0x00000000, 0x80000000, 0x00000001, 0x80000001,
    0x007fffff, 0x807fffff, 0x00800000, 0x80800000,
    0xc2aeac4f, 0xc2aeac50, 0xc2aeac51,
    0x42b17217, 0x42b17218, 0x42b17219,
    0x7f7fffff, 0xff7fffff, 0x7f800000, 0xff800000,
    0x7fc00000, 0x7fc00001, 0x7fffffff, 0xffc00000, 0xffffffff ]

def lcg (s : UInt32) : UInt32 := s * 1664525 + 1013904223

def emit (x : UInt32) : IO Unit :=
  IO.println (hex8 x ++ " " ++ hex8 (expF32 x))

def emitList : List UInt32 → IO Unit
  | [] => pure ()
  | x :: xs => do
      emit x
      emitList xs

def emitRandom : Nat → UInt32 → IO Unit
  | 0, _ => pure ()
  | n + 1, s => do
      let s' := lcg s
      emit s'
      emitRandom n s'

def main : IO Unit := do
  emitList edgeInputs
  emitRandom 1000000 0x12345678

#eval main
