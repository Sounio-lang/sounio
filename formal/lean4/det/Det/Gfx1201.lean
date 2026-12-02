/-
  formal/lean4/det/Det/Gfx1201.lean

  The gfx1201 (AMD RDNA4) instruction encoder used by the Sounio ROCm leg, as a
  Lean specification: formats, opcode tables, an encoder to little-endian dwords,
  a decoder, and the round trip `decode (encode i ++ rest) = some (i, rest)` for
  every well-formed instruction.

  Source of every field position and opcode number: AMD, "RDNA4" Instruction Set
  Architecture Reference Guide, 7 April 2025 (PDF sha256 96dc97df…5e25e0c),
  Chapter 15 "Microcode Formats": Table 82 (SOPP), 84 (SMEM), 86 (VOP2),
  93 (VOP3), 117 (FLAT/GLOBAL/SCRATCH); opcodes from Tables 83, 85, 87, 94, 119.
  The tables are written by hand from the manual. AMD's machine-readable ISA XML
  and `llvm-mc` are measurement oracles only; neither is a source.

  Erratum (2026-11-30): Table 117 of the PDF puts the FLAT/GLOBAL/SCRATCH `OP`
  field at [20:13]. Both oracles disagree, independently: AMD's machine-readable
  `amdgpu_isa_rdna4.xml` (sha256 f8a290c8…) gives `OP` at offset 14, 8 bits, and
  LLVM 20 `llvm-mc -mcpu=gfx1201` encodes `global_load_b32` as `EE050004`. This
  file uses [21:14], and silicon agrees: on a gfx1201 GPU (2026-12-02,
  `scripts/silicon/gfx1201_kfd_witness.sh`) the witness's three GLOBAL
  instructions, encoded this way, loaded and stored 106,992 rows correctly. The XML
  also lists an `NV` bit (SMEM [20], GLOBAL [7]) that the PDF omits; it is 0 here.

  The f32 VALU opcodes take their meaning from `Det.Binary32` (`valu2F32`, `valu3F32`), the same
  reference semantics that `det_agree` quantifies over.

  Scope: the opcode subset of the one-kernel witness `out[i] = fma(a[i], b[i], c[i])`
  plus its neighbours (add/sub/mul f32, shifts, waits). No literal constants, no
  DPP, no VOPD.

  Mathlib-free, no `sorry`, no custom axioms.
-/
import Det.Binary32

namespace Det.Gfx1201

/-! ## Opcode tables (by hand, from the manual) -/

/-- SOPP opcodes (Table 83). -/
inductive SoppOp where
  | nop | roundMode | denormMode | endpgm | waitLoadcnt | waitStorecnt | waitKmcnt
  deriving Repr, DecidableEq

def SoppOp.code : SoppOp → Nat
  | .nop => 0 | .roundMode => 17 | .denormMode => 18 | .endpgm => 48
  | .waitLoadcnt => 64 | .waitStorecnt => 65 | .waitKmcnt => 71

def SoppOp.ofCode (n : Nat) : Option SoppOp :=
  [SoppOp.nop, .roundMode, .denormMode, .endpgm, .waitLoadcnt, .waitStorecnt,
    .waitKmcnt].find? (fun o => o.code == n)

/-- SMEM opcodes (Table 85). -/
inductive SmemOp where
  | loadB32 | loadB64 | loadB128 | loadB256 | loadB512
  deriving Repr, DecidableEq

def SmemOp.code : SmemOp → Nat
  | .loadB32 => 0 | .loadB64 => 1 | .loadB128 => 2 | .loadB256 => 3 | .loadB512 => 4

def SmemOp.ofCode (n : Nat) : Option SmemOp :=
  [SmemOp.loadB32, .loadB64, .loadB128, .loadB256, .loadB512].find? (fun o => o.code == n)

/-- VOP2 opcodes (Table 87). -/
inductive Vop2Op where
  | addF32 | subF32 | mulF32 | lshlrevB32 | addNcU32
  deriving Repr, DecidableEq

def Vop2Op.code : Vop2Op → Nat
  | .addF32 => 3 | .subF32 => 4 | .mulF32 => 8 | .lshlrevB32 => 24 | .addNcU32 => 37

def Vop2Op.ofCode (n : Nat) : Option Vop2Op :=
  [Vop2Op.addF32, .subF32, .mulF32, .lshlrevB32, .addNcU32].find? (fun o => o.code == n)

/-- VOP3 opcodes (Table 94). VOP2 operations promoted to VOP3 sit at 256 + their
    VOP2 number. -/
inductive Vop3Op where
  | addF32 | subF32 | mulF32 | fmaF32
  deriving Repr, DecidableEq

def Vop3Op.code : Vop3Op → Nat
  | .addF32 => 259 | .subF32 => 260 | .mulF32 => 264 | .fmaF32 => 531

def Vop3Op.ofCode (n : Nat) : Option Vop3Op :=
  [Vop3Op.addF32, .subF32, .mulF32, .fmaF32].find? (fun o => o.code == n)

/-- VGLOBAL opcodes (Table 119). -/
inductive GlobalOp where
  | loadB32 | loadB64 | storeB32 | storeB64
  deriving Repr, DecidableEq

def GlobalOp.code : GlobalOp → Nat
  | .loadB32 => 20 | .loadB64 => 21 | .storeB32 => 26 | .storeB64 => 27

def GlobalOp.ofCode (n : Nat) : Option GlobalOp :=
  [GlobalOp.loadB32, .loadB64, .storeB32, .storeB64].find? (fun o => o.code == n)

theorem SoppOp.ofCode_code (o : SoppOp) : SoppOp.ofCode o.code = some o := by cases o <;> rfl
theorem SmemOp.ofCode_code (o : SmemOp) : SmemOp.ofCode o.code = some o := by cases o <;> rfl
theorem Vop2Op.ofCode_code (o : Vop2Op) : Vop2Op.ofCode o.code = some o := by cases o <;> rfl
theorem Vop3Op.ofCode_code (o : Vop3Op) : Vop3Op.ofCode o.code = some o := by cases o <;> rfl
theorem GlobalOp.ofCode_code (o : GlobalOp) : GlobalOp.ofCode o.code = some o := by cases o <;> rfl

theorem SoppOp.code_lt (o : SoppOp) : o.code < 128 := by cases o <;> decide
theorem SmemOp.code_lt (o : SmemOp) : o.code < 64 := by cases o <;> decide
theorem Vop2Op.code_lt (o : Vop2Op) : o.code < 64 := by cases o <;> decide
theorem Vop3Op.code_lt (o : Vop3Op) : o.code < 1024 := by cases o <;> decide
theorem GlobalOp.code_lt (o : GlobalOp) : o.code < 256 := by cases o <;> decide

/-! ## Operands -/

/-- 9-bit source operand codes (Table 86): SGPR n is n, VGPR n is 256 + n, an
    inline integer k in 1..64 is 128 + k, NULL is 124. -/
def vgpr (n : Nat) : Nat := 256 + n
def sgpr (n : Nat) : Nat := n
def inlineInt (k : Nat) : Nat := 128 + k
def nullReg : Nat := 124

/-- Source codes a single-instruction encoding of this subset may carry (Table 86):
    SGPRs, VCC, TTMPs, NULL, M0, EXEC (0..127), the inline integers 0..64 and
    -1..-16 (128..208), the inline floats (240..248), SCC (253) and VGPRs (256..511).
    Refused: reserved codes (209..232, 239, 249, 251, 252), the aperture registers
    (235..238), and every code that needs a further dword — DPP8/DPP8FI/DPP16
    (233, 234, 250) and the literal constants (254, 255). -/
def srcOk (c : Nat) : Bool :=
  c ≤ 208 || (240 ≤ c && c ≤ 248) || c == 253 || (256 ≤ c && c < 512)

/-! ## Instructions -/

/-- One instruction, every field as the unsigned value of its bit range.
    Signed offsets (`SIMM16`, `IOFFSET`) are carried as their two's-complement
    bit pattern. -/
inductive Instr where
  | sopp (op : SoppOp) (simm16 : Nat)
  | smem (op : SmemOp) (sdata sbase scope th ioffset soffset : Nat)
  | vop2 (op : Vop2Op) (vdst src0 vsrc1 : Nat)
  | vop3 (op : Vop3Op) (vdst abs opsel clamp src0 src1 src2 omod neg : Nat)
  | vglobal (op : GlobalOp) (vdst vaddr vsrc saddr sve scope th ioffset : Nat)
  deriving Repr, DecidableEq

/-- Every field fits its bit range, and every source operand is a code a
    single-instruction encoding may carry (`srcOk`). VOP3 `OPSEL` and GLOBAL `SVE`
    must be 0: `llvm-mc -mcpu=gfx1201` accepts neither on these opcodes, so no
    oracle could check a nonzero value; the subset does not admit one. -/
def Instr.WF : Instr → Prop
  | .sopp _ simm16 => simm16 < 65536
  | .smem _ sdata sbase scope th ioffset soffset =>
      sdata < 128 ∧ sbase < 64 ∧ scope < 4 ∧ th < 4 ∧ ioffset < 16777216 ∧ soffset < 128
  | .vop2 _ vdst src0 vsrc1 => vdst < 256 ∧ src0 < 512 ∧ srcOk src0 = true ∧ vsrc1 < 256
  | .vop3 _ vdst abs opsel clamp src0 src1 src2 omod neg =>
      vdst < 256 ∧ abs < 8 ∧ opsel = 0 ∧ clamp < 2 ∧ src0 < 512 ∧ src1 < 512 ∧
      src2 < 512 ∧ omod < 4 ∧ neg < 8 ∧
      srcOk src0 = true ∧ srcOk src1 = true ∧ srcOk src2 = true
  | .vglobal _ vdst vaddr vsrc saddr sve scope th ioffset =>
      vdst < 256 ∧ vaddr < 256 ∧ vsrc < 256 ∧ saddr < 128 ∧ sve = 0 ∧ scope < 4 ∧
      th < 8 ∧ ioffset < 16777216

/-! ## Encoder -/

/-- Fixed `ENCODING` field values (Tables 82, 84, 93, 117), read as the number in
    the top bits: SOPP `'b10_1111111` = 383 at [31:23], SMEM `'b111101` = 61 at
    [31:26], VOP3 `'b110101` = 53 at [31:26], GLOBAL `'b11101110` = 238 at [31:24],
    VOP2 `'b0` at [31]. -/
def encode : Instr → List UInt32
  | .sopp op simm16 =>
      [UInt32.ofNat (simm16 + op.code * 65536 + 383 * 8388608)]
  | .smem op sdata sbase scope th ioffset soffset =>
      [UInt32.ofNat (sbase + sdata * 64 + op.code * 8192 + scope * 2097152 + th * 8388608 +
          61 * 67108864),
       UInt32.ofNat (ioffset + soffset * 33554432)]
  | .vop2 op vdst src0 vsrc1 =>
      [UInt32.ofNat (src0 + vsrc1 * 512 + vdst * 131072 + op.code * 33554432)]
  | .vop3 op vdst abs opsel clamp src0 src1 src2 omod neg =>
      [UInt32.ofNat (vdst + abs * 256 + opsel * 2048 + clamp * 32768 + op.code * 65536 +
          53 * 67108864),
       UInt32.ofNat (src0 + src1 * 512 + src2 * 262144 + omod * 134217728 + neg * 536870912)]
  | .vglobal op vdst vaddr vsrc saddr sve scope th ioffset =>
      [UInt32.ofNat (saddr + op.code * 16384 + 238 * 16777216),
       UInt32.ofNat (vdst + sve * 131072 + scope * 262144 + th * 1048576 + vsrc * 8388608),
       UInt32.ofNat (vaddr + ioffset * 256)]

/-! ## Decoder -/

/-- SOPP body, given the first dword `n`. -/
def decSopp (n : Nat) (ws : List UInt32) : Option (Instr × List UInt32) :=
  match SoppOp.ofCode (n / 65536 % 128) with
  | some op => some (.sopp op (n % 65536), ws)
  | none => none

/-- SMEM body (two dwords). -/
def decSmem (n : Nat) : List UInt32 → Option (Instr × List UInt32)
  | w1 :: ws =>
    match SmemOp.ofCode (n / 8192 % 64) with
    | some op =>
      some (.smem op (n / 64 % 128) (n % 64) (n / 2097152 % 4) (n / 8388608 % 4)
        (w1.toNat % 16777216) (w1.toNat / 33554432), ws)
    | none => none
  | [] => none

/-- VOP3 body (two dwords). -/
def decVop3 (n : Nat) : List UInt32 → Option (Instr × List UInt32)
  | w1 :: ws =>
    match Vop3Op.ofCode (n / 65536 % 1024) with
    | some op =>
      some (.vop3 op (n % 256) (n / 256 % 8) (n / 2048 % 16) (n / 32768 % 2)
        (w1.toNat % 512) (w1.toNat / 512 % 512) (w1.toNat / 262144 % 512)
        (w1.toNat / 134217728 % 4) (w1.toNat / 536870912 % 8), ws)
    | none => none
  | [] => none

/-- GLOBAL body (three dwords). -/
def decGlobal (n : Nat) : List UInt32 → Option (Instr × List UInt32)
  | w1 :: w2 :: ws =>
    match GlobalOp.ofCode (n / 16384 % 256) with
    | some op =>
      some (.vglobal op (w1.toNat % 256) (w2.toNat % 256) (w1.toNat / 8388608 % 256) (n % 128)
        (w1.toNat / 131072 % 2) (w1.toNat / 262144 % 4) (w1.toNat / 1048576 % 8)
        (w2.toNat / 256), ws)
    | none => none
  | _ => none

/-- VOP2 body (one dword). -/
def decVop2 (n : Nat) (ws : List UInt32) : Option (Instr × List UInt32) :=
  match Vop2Op.ofCode (n / 33554432 % 64) with
  | some op => some (.vop2 op (n / 131072 % 256) (n % 512) (n / 512 % 256), ws)
  | none => none

/-- The format is chosen by the fixed `ENCODING` bits of the first dword. -/
def decodeWord (n : Nat) (ws : List UInt32) : Option (Instr × List UInt32) :=
  if n / 8388608 = 383 then decSopp n ws
  else if n / 67108864 = 61 then decSmem n ws
  else if n / 67108864 = 53 then decVop3 n ws
  else if n / 16777216 = 238 then decGlobal n ws
  else if n / 2147483648 = 0 then decVop2 n ws
  else none

/-- Decode one instruction from the front of a dword stream; an opcode outside
    the subset decodes to `none`. -/
def decode : List UInt32 → Option (Instr × List UInt32)
  | [] => none
  | w0 :: ws => decodeWord w0.toNat ws

/-! ## Round trip -/

theorem toNat_ofNat_lt (n : Nat) (h : n < 4294967296) : (UInt32.ofNat n).toNat = n := by
  simp only [UInt32.toNat_ofNat', Nat.mod_eq_of_lt (show n < 2 ^ 32 from h)]

theorem rt_sopp (op : SoppOp) (simm16 : Nat) (hs : simm16 < 65536) (rest : List UInt32) :
    decode (encode (.sopp op simm16) ++ rest) = some (.sopp op simm16, rest) := by
  have hc := op.code_lt
  simp only [encode, List.cons_append, List.nil_append]
  generalize hN : simm16 + op.code * 65536 + 383 * 8388608 = N
  have hN' : N < 4294967296 := by omega
  show decodeWord (UInt32.ofNat N).toNat rest = _
  rw [toNat_ofNat_lt N hN']
  unfold decodeWord
  rw [if_pos (by omega)]
  rw [decSopp]
  rw [show N / 65536 % 128 = op.code by omega, SoppOp.ofCode_code,
    show N % 65536 = simm16 by omega]

theorem rt_smem (op : SmemOp) (sdata sbase scope th ioffset soffset : Nat)
    (h1 : sdata < 128) (h2 : sbase < 64) (h3 : scope < 4) (h4 : th < 4)
    (h5 : ioffset < 16777216) (h6 : soffset < 128) (rest : List UInt32) :
    decode (encode (.smem op sdata sbase scope th ioffset soffset) ++ rest) =
      some (.smem op sdata sbase scope th ioffset soffset, rest) := by
  have hc := op.code_lt
  simp only [encode, List.cons_append, List.nil_append]
  generalize hN : sbase + sdata * 64 + op.code * 8192 + scope * 2097152 + th * 8388608 +
    61 * 67108864 = N
  generalize hM : ioffset + soffset * 33554432 = M
  have hN' : N < 4294967296 := by omega
  have hM' : M < 4294967296 := by omega
  show decodeWord (UInt32.ofNat N).toNat (UInt32.ofNat M :: rest) = _
  rw [toNat_ofNat_lt N hN']
  unfold decodeWord
  rw [if_neg (by omega), if_pos (by omega)]
  rw [decSmem]
  rw [toNat_ofNat_lt M hM', show N / 8192 % 64 = op.code by omega, SmemOp.ofCode_code,
    show N / 64 % 128 = sdata by omega, show N % 64 = sbase by omega,
    show N / 2097152 % 4 = scope by omega, show N / 8388608 % 4 = th by omega,
    show M % 16777216 = ioffset by omega, show M / 33554432 = soffset by omega]

theorem rt_vop3 (op : Vop3Op) (vdst abs opsel clamp src0 src1 src2 omod neg : Nat)
    (h1 : vdst < 256) (h2 : abs < 8) (h3 : opsel < 16) (h4 : clamp < 2) (h5 : src0 < 512)
    (h6 : src1 < 512) (h7 : src2 < 512) (h8 : omod < 4) (h9 : neg < 8) (rest : List UInt32) :
    decode (encode (.vop3 op vdst abs opsel clamp src0 src1 src2 omod neg) ++ rest) =
      some (.vop3 op vdst abs opsel clamp src0 src1 src2 omod neg, rest) := by
  have hc := op.code_lt
  simp only [encode, List.cons_append, List.nil_append]
  generalize hN : vdst + abs * 256 + opsel * 2048 + clamp * 32768 + op.code * 65536 +
    53 * 67108864 = N
  generalize hM : src0 + src1 * 512 + src2 * 262144 + omod * 134217728 + neg * 536870912 = M
  have hN' : N < 4294967296 := by omega
  have hM' : M < 4294967296 := by omega
  show decodeWord (UInt32.ofNat N).toNat (UInt32.ofNat M :: rest) = _
  rw [toNat_ofNat_lt N hN']
  unfold decodeWord
  rw [if_neg (by omega), if_neg (by omega), if_pos (by omega)]
  rw [decVop3]
  rw [toNat_ofNat_lt M hM', show N / 65536 % 1024 = op.code by omega, Vop3Op.ofCode_code,
    show N % 256 = vdst by omega, show N / 256 % 8 = abs by omega,
    show N / 2048 % 16 = opsel by omega, show N / 32768 % 2 = clamp by omega,
    show M % 512 = src0 by omega, show M / 512 % 512 = src1 by omega,
    show M / 262144 % 512 = src2 by omega, show M / 134217728 % 4 = omod by omega,
    show M / 536870912 % 8 = neg by omega]

theorem rt_global (op : GlobalOp) (vdst vaddr vsrc saddr sve scope th ioffset : Nat)
    (h1 : vdst < 256) (h2 : vaddr < 256) (h3 : vsrc < 256) (h4 : saddr < 128) (h5 : sve < 2)
    (h6 : scope < 4) (h7 : th < 8) (h8 : ioffset < 16777216) (rest : List UInt32) :
    decode (encode (.vglobal op vdst vaddr vsrc saddr sve scope th ioffset) ++ rest) =
      some (.vglobal op vdst vaddr vsrc saddr sve scope th ioffset, rest) := by
  have hc := op.code_lt
  simp only [encode, List.cons_append, List.nil_append]
  generalize hN : saddr + op.code * 16384 + 238 * 16777216 = N
  generalize hM : vdst + sve * 131072 + scope * 262144 + th * 1048576 + vsrc * 8388608 = M
  generalize hK : vaddr + ioffset * 256 = K
  have hN' : N < 4294967296 := by omega
  have hM' : M < 4294967296 := by omega
  have hK' : K < 4294967296 := by omega
  show decodeWord (UInt32.ofNat N).toNat (UInt32.ofNat M :: UInt32.ofNat K :: rest) = _
  rw [toNat_ofNat_lt N hN']
  unfold decodeWord
  rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), if_pos (by omega)]
  rw [decGlobal]
  rw [toNat_ofNat_lt M hM', toNat_ofNat_lt K hK', show N / 16384 % 256 = op.code by omega,
    GlobalOp.ofCode_code,
    show M % 256 = vdst by omega, show K % 256 = vaddr by omega,
    show M / 8388608 % 256 = vsrc by omega, show N % 128 = saddr by omega,
    show M / 131072 % 2 = sve by omega, show M / 262144 % 4 = scope by omega,
    show M / 1048576 % 8 = th by omega, show K / 256 = ioffset by omega]

theorem rt_vop2 (op : Vop2Op) (vdst src0 vsrc1 : Nat)
    (h1 : vdst < 256) (h2 : src0 < 512) (h4 : vsrc1 < 256) (rest : List UInt32) :
    decode (encode (.vop2 op vdst src0 vsrc1) ++ rest) = some (.vop2 op vdst src0 vsrc1, rest) := by
  have hc := op.code_lt
  simp only [encode, List.cons_append, List.nil_append]
  generalize hN : src0 + vsrc1 * 512 + vdst * 131072 + op.code * 33554432 = N
  have hN' : N < 4294967296 := by omega
  show decodeWord (UInt32.ofNat N).toNat rest = _
  rw [toNat_ofNat_lt N hN']
  unfold decodeWord
  rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega),
    if_pos (by omega)]
  rw [decVop2]
  rw [show N / 33554432 % 64 = op.code by omega, Vop2Op.ofCode_code,
    show N / 131072 % 256 = vdst by omega, show N % 512 = src0 by omega,
    show N / 512 % 256 = vsrc1 by omega]

/-- **Round trip.** Decoding the encoding of a well-formed instruction, followed by
    any further dwords, gives back the instruction and the rest of the stream. -/
theorem decode_encode (i : Instr) (hi : i.WF) (rest : List UInt32) :
    decode (encode i ++ rest) = some (i, rest) := by
  cases i with
  | sopp op simm16 => exact rt_sopp op simm16 hi rest
  | smem op sdata sbase scope th ioffset soffset =>
    obtain ⟨h1, h2, h3, h4, h5, h6⟩ := hi
    exact rt_smem op sdata sbase scope th ioffset soffset h1 h2 h3 h4 h5 h6 rest
  | vop2 op vdst src0 vsrc1 =>
    obtain ⟨h1, h2, _, h4⟩ := hi
    exact rt_vop2 op vdst src0 vsrc1 h1 h2 h4 rest
  | vop3 op vdst abs opsel clamp src0 src1 src2 omod neg =>
    obtain ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, _, _, _⟩ := hi
    exact rt_vop3 op vdst abs opsel clamp src0 src1 src2 omod neg h1 h2 (by omega) h4 h5 h6 h7 h8 h9 rest
  | vglobal op vdst vaddr vsrc saddr sve scope th ioffset =>
    obtain ⟨h1, h2, h3, h4, h5, h6, h7, h8⟩ := hi
    exact rt_global op vdst vaddr vsrc saddr sve scope th ioffset h1 h2 h3 h4 (by omega) h6 h7 h8 rest

/-- Encoding is injective on well-formed instructions (a corollary of the round trip). -/
theorem encode_injective (i j : Instr) (hi : i.WF) (hj : j.WF) (h : encode i = encode j) :
    i = j := by
  have a := decode_encode i hi []
  have b := decode_encode j hj []
  rw [h] at a
  rw [a] at b
  exact (Prod.mk.inj (Option.some.inj b)).1

/-- A program is the concatenation of its instructions' encodings. -/
def assemble (p : List Instr) : List UInt32 := p.flatMap encode

/-- Decode a whole stream, one instruction at a time (fuel = number of dwords). -/
def disassemble : Nat → List UInt32 → Option (List Instr)
  | _, [] => some []
  | 0, _ :: _ => none
  | fuel + 1, ws =>
    match decode ws with
    | some (i, rest) => (disassemble fuel rest).map (i :: ·)
    | none => none

/-- **Program round trip.** A list of well-formed instructions disassembles back
    from its assembly. -/
theorem disassemble_assemble (p : List Instr) (hp : ∀ i ∈ p, i.WF) (fuel : Nat)
    (hf : p.length ≤ fuel) : disassemble fuel (assemble p) = some p := by
  induction p generalizing fuel with
  | nil => cases fuel <;> rfl
  | cons i is ih =>
    cases fuel with
    | zero => simp at hf
    | succ f =>
      have hne : encode i ≠ [] := by cases i <;> simp [encode]
      have hwf : i.WF := hp i (List.mem_cons_self ..)
      simp only [assemble, List.flatMap_cons] at *
      obtain ⟨w, ws, hw⟩ := List.exists_cons_of_ne_nil hne
      rw [hw, List.cons_append]
      simp only [disassemble]
      rw [← List.cons_append, ← hw, decode_encode i hwf]
      show Option.map (fun x => i :: x) (disassemble f (List.flatMap encode is)) = _
      rw [ih (fun j hj => hp j (List.mem_cons_of_mem _ hj)) f (by simp at hf; omega)]
      rfl

/-! ## Semantics of the f32 VALU opcodes: `Det.Binary32` -/

/-- Per-lane meaning of the f32 VALU opcodes of the subset, under the f32@Det
    contract (RNE, FP32 denormals flushed on input and output, canonical NaN).
    `v_fma_f32` is `D = S0 · S1 + S2` with one rounding (Table 94, Chapter 16). -/
def valu2F32 (t : Binary32.Tininess) : Vop2Op → Option (UInt32 → UInt32 → UInt32)
  | .addF32 => some (Binary32.add t)
  | .subF32 => some (Binary32.sub t)
  | .mulF32 => some (Binary32.mul t)
  | _ => none

def valu3F32 (t : Binary32.Tininess) : Vop3Op → UInt32 → UInt32 → UInt32 → UInt32
  | .addF32 => fun a b _ => Binary32.add t a b
  | .subF32 => fun a b _ => Binary32.sub t a b
  | .mulF32 => fun a b _ => Binary32.mul t a b
  | .fmaF32 => fun a b c => Binary32.fma t a b c

/-- The encoder's f32 opcodes compute exactly the contract primitives of the
    reference semantics `refSemWith` that `det_agree` quantifies over. -/
theorem valu_refSem (t : Binary32.Tininess) (rest : RefSem) (a b c : UInt32) :
    valu3F32 t .addF32 a b c = Binary32.refSemWith t rest .add [a, b] ∧
    valu3F32 t .subF32 a b c = Binary32.refSemWith t rest .sub [a, b] ∧
    valu3F32 t .mulF32 a b c = Binary32.refSemWith t rest .mul [a, b] ∧
    valu3F32 t .fmaF32 a b c = Binary32.refSemWith t rest .fma [a, b, c] :=
  ⟨rfl, rfl, rfl, rfl⟩

/-! ## The witness kernel -/

/-- `out[i] = fma(a[i], b[i], c[i])`. Kernel arguments: four 64-bit pointers at
    the kernarg segment, whose address arrives in `s[0:1]`; the lane id in `v0`. -/
def witness : List Instr :=
  [ .smem .loadB256 4 0 0 0 0 nullReg,                                  -- s_load_b256 s[4:11], s[0:1], 0x0
    .sopp .waitKmcnt 0,                                                 -- s_wait_kmcnt 0x0
    .vop2 .lshlrevB32 0 (inlineInt 2) 0,                                -- v_lshlrev_b32 v0, 2, v0
    .vglobal .loadB32 1 0 0 4 0 0 0 0,                                  -- global_load_b32 v1, v0, s[4:5]
    .vglobal .loadB32 2 0 0 6 0 0 0 0,                                  -- global_load_b32 v2, v0, s[6:7]
    .vglobal .loadB32 3 0 0 8 0 0 0 0,                                  -- global_load_b32 v3, v0, s[8:9]
    .sopp .waitLoadcnt 0,                                               -- s_wait_loadcnt 0x0
    .vop3 .fmaF32 1 0 0 0 (vgpr 1) (vgpr 2) (vgpr 3) 0 0,               -- v_fma_f32 v1, v1, v2, v3
    .vglobal .storeB32 0 0 1 10 0 0 0 0,                                -- global_store_b32 v0, v1, s[10:11]
    .sopp .endpgm 0 ]                                                   -- s_endpgm

/-- The witness assembles to the words `llvm-mc` (LLVM 20, gfx1201) emits. The hand
    prediction (sha256 db766ca4…) matched on 7 of 10 instructions; the three GLOBAL
    instructions differed by the `OP` field position (erratum above). -/
theorem witness_words : assemble witness =
    [0xF4006100, 0xF8000000, 0xBFC70000, 0x30000082,
     0xEE050004, 0x00000001, 0x00000000,
     0xEE050006, 0x00000002, 0x00000000,
     0xEE050008, 0x00000003, 0x00000000,
     0xBFC00000, 0xD6130001, 0x040E0501,
     0xEE06800A, 0x00800000, 0x00000000,
     0xBFB00000] := by decide

theorem witness_wf : ∀ i ∈ witness, i.WF := by
  intro i hi
  simp only [witness, List.mem_cons, List.not_mem_nil, or_false] at hi
  rcases hi with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
    simp only [Instr.WF, nullReg, inlineInt, vgpr, srcOk] <;> decide

theorem witness_roundtrip : disassemble 20 (assemble witness) = some witness :=
  disassemble_assemble witness witness_wf 20 (by decide)


/-! ## Oracle corpus

30 instructions, every field the subset admits nonzero somewhere, generated from
`tests/oracles/gfx1201/corpus.tsv`. The expected words are the bytes LLVM 20
`llvm-mc -mcpu=gfx1201` emits (`tests/oracles/gfx1201/expected_llvm20.txt`); the
C++23 twin and the Sounio emitter are held to the same file by
`scripts/ci/gfx1201_encoder_gate.sh`. -/
def oracleCorpus : List Instr :=
  [
    Instr.sopp SoppOp.nop 5,  -- s_nop 0x5
    Instr.sopp SoppOp.waitLoadcnt 63,  -- s_wait_loadcnt 0x3f
    Instr.sopp SoppOp.waitStorecnt 1,  -- s_wait_storecnt 0x1
    Instr.sopp SoppOp.waitKmcnt 2,  -- s_wait_kmcnt 0x2
    Instr.sopp SoppOp.denormMode 3,  -- s_denorm_mode 0x3
    Instr.sopp SoppOp.roundMode 5,  -- s_round_mode 0x5
    Instr.sopp SoppOp.endpgm 0,  -- s_endpgm
    Instr.smem SmemOp.loadB32 7 1 0 0 16 124,  -- s_load_b32 s7, s[2:3], 0x10
    Instr.smem SmemOp.loadB64 8 2 0 0 16777208 124,  -- s_load_b64 s[8:9], s[4:5], -0x8
    Instr.smem SmemOp.loadB128 12 0 0 0 0 124,  -- s_load_b128 s[12:15], s[0:1], 0x0
    Instr.smem SmemOp.loadB512 16 3 0 0 64 124,  -- s_load_b512 s[16:31], s[6:7], 0x40
    Instr.smem SmemOp.loadB256 4 0 0 0 0 124,  -- s_load_b256 s[4:11], s[0:1], 0x0
    Instr.smem SmemOp.loadB32 7 1 0 0 4 5,  -- s_load_b32 s7, s[2:3], s5 offset:0x4
    Instr.smem SmemOp.loadB32 7 1 3 1 0 124,  -- s_load_b32 s7, s[2:3], 0x0 scope:SCOPE_SYS th:TH_LOAD_NT
    Instr.vop2 Vop2Op.addF32 1 258 3,  -- v_add_f32 v1, v2, v3
    Instr.vop2 Vop2Op.subF32 255 10 0,  -- v_sub_f32 v255, s10, v0
    Instr.vop2 Vop2Op.mulF32 4 242 5,  -- v_mul_f32 v4, 1.0, v5
    Instr.vop2 Vop2Op.lshlrevB32 7 192 8,  -- v_lshlrev_b32 v7, 64, v8
    Instr.vop2 Vop2Op.addNcU32 9 208 10,  -- v_add_nc_u32 v9, -16, v10
    Instr.vop2 Vop2Op.addF32 1 106 3,  -- v_add_f32 v1, vcc_lo, v3
    Instr.vop3 Vop3Op.fmaF32 5 5 0 1 257 258 259 1 1,  -- v_fma_f32 v5, -|v1|, v2, |v3| clamp mul:2
    Instr.vop3 Vop3Op.fmaF32 0 0 0 0 1 244 511 3 0,  -- v_fma_f32 v0, s1, 2.0, v255 div:2
    Instr.vop3 Vop3Op.addF32 1 0 0 0 258 259 0 2 3,  -- v_add_f32_e64 v1, -v2, -v3 mul:4
    Instr.vop3 Vop3Op.mulF32 6 1 0 0 3 263 0 0 0,  -- v_mul_f32_e64 v6, |s3|, v7
    Instr.vop3 Vop3Op.subF32 8 0 0 0 265 240 0 0 0,  -- v_sub_f32_e64 v8, v9, 0.5
    Instr.vglobal GlobalOp.loadB32 1 2 0 4 0 0 0 16,  -- global_load_b32 v1, v2, s[4:5] offset:0x10
    Instr.vglobal GlobalOp.loadB64 10 2 0 124 0 0 0 16777212,  -- global_load_b64 v[10:11], v[2:3], off offset:-0x4
    Instr.vglobal GlobalOp.storeB32 0 3 4 6 0 0 0 2047,  -- global_store_b32 v3, v4, s[6:7] offset:0x7ff
    Instr.vglobal GlobalOp.storeB64 0 0 6 124 0 0 0 0,  -- global_store_b64 v[0:1], v[6:7], off
    Instr.vglobal GlobalOp.loadB32 1 2 0 4 0 3 1 0   -- global_load_b32 v1, v2, s[4:5] scope:SCOPE_SYS th:TH_LOAD_NT
  ]

theorem oracle_corpus_words : assemble oracleCorpus =
    [0xBF800005, 0xBFC0003F, 0xBFC10001, 0xBFC70002, 0xBF920003, 0xBF910005, 0xBFB00000,
     0xF40001C1, 0xF8000010, 0xF4002202, 0xF8FFFFF8, 0xF4004300, 0xF8000000, 0xF4008403,
     0xF8000040, 0xF4006100, 0xF8000000, 0xF40001C1, 0x0A000004, 0xF4E001C1, 0xF8000000, 0x06020702, 0x09FE000A,
     0x10080AF2, 0x300E10C0, 0x4A1214D0, 0x0602066A, 0xD6138505, 0x2C0E0501, 0xD6130000,
     0x1FFDE801, 0xD5030001, 0x70020702, 0xD5080106, 0x00020E03, 0xD5040008, 0x0001E109,
     0xEE050004, 0x00000001, 0x00001002, 0xEE05407C, 0x0000000A, 0xFFFFFC02, 0xEE068006,
     0x02000000, 0x0007FF03, 0xEE06C07C, 0x03000000, 0x00000000, 0xEE050004, 0x001C0001,
     0x00000002] := by
  decide

-- Refusals: codes that need a further dword or are reserved are not well formed.
example : ¬ (Instr.vop2 .addF32 1 255 3).WF := by simp [Instr.WF, srcOk]
example : ¬ (Instr.vop3 .fmaF32 1 0 0 0 257 254 259 0 0).WF := by simp [Instr.WF, srcOk]
example : ¬ (Instr.vop2 .addF32 1 233 3).WF := by simp [Instr.WF, srcOk]
example : ¬ (Instr.vop3 .fmaF32 5 0 1 0 257 258 259 0 0).WF := by simp [Instr.WF, srcOk]
example : ¬ (Instr.vglobal .loadB32 1 2 0 4 1 0 0 0).WF := by simp [Instr.WF]

end Det.Gfx1201
