/-
  formal/lean4/det/Det/Gfx1201.lean

  The gfx1201 (AMD RDNA4) instruction encoder used by the Sounio ROCm leg, as a
  Lean specification: formats, opcode tables, an encoder to little-endian dwords,
  a decoder, and the round trip `decode (encode i ++ rest) = some (i, rest)` for
  every well-formed instruction.

  Source of every field position and opcode number: AMD, "RDNA4" Instruction Set
  Architecture Reference Guide, 7 April 2025 (PDF sha256 96dc97df…5e25e0c),
  Chapter 15 "Microcode Formats": Tables 74 (SOP2), 78 (SOP1), 80 (SOPC),
  82 (SOPP), 84 (SMEM), 86 (VOP2), 88 (VOP1), 91 (VOPC), 93 (VOP3), 95 (VOP3SD),
  109 (DS), 117 (FLAT/GLOBAL/SCRATCH); opcodes from Tables 75, 79, 81, 83, 85, 87,
  89, 92, 94, 96, 110, 119. The tables are written by hand from the manual. AMD's
  machine-readable ISA XML and `llvm-mc` are measurement oracles only; neither is
  a source.

  Erratum (2026-11-30): Table 117 of the PDF puts the FLAT/GLOBAL/SCRATCH `OP`
  field at [20:13]. Both oracles disagree, independently: AMD's machine-readable
  `amdgpu_isa_rdna4.xml` (sha256 f8a290c8…) gives `OP` at offset 14, 8 bits, and
  LLVM 20 `llvm-mc -mcpu=gfx1201` encodes `global_load_b32` as `EE050004`. This
  file uses [21:14], and silicon agrees: on a gfx1201 GPU (2026-12-02,
  `scripts/silicon/gfx1201_kfd_witness.sh`) the witness's three GLOBAL
  instructions, encoded this way, loaded and stored 106,992 rows correctly. The XML
  also lists an `NV` bit (SMEM [20], GLOBAL [7]) that the PDF omits; it is 0 here.
  Table 109 leaves DS bits [17:16] undescribed; they are 0 here.

  The f32 VALU opcodes take their meaning from `Det.Binary32` (`valu2F32`, `valu3F32`,
  `fmacF32`), the same reference semantics that `det_agree` quantifies over.

  Scope (2026-12-02): the witness kernel `out[i] = fma(a[i], b[i], c[i])`, and the
  instructions of the rmsnorm slice of the N-15 decode: scalar control (SOP1, SOP2,
  SOPC, branches), the VOP1/VOPC/VOP3SD opcodes of the f32 division and square-root
  sequences, the DS lane permute of the butterfly reduction, and the 16-bit global
  load of bf16 weights. One 32-bit literal constant may follow an instruction of
  the SOP1, SOP2, SOPC, VOP1, VOP2, VOPC, VOP3 and VOP3SD formats (source code 255).
  No 64-bit literals, no DPP, no VOPD, no SOPK.

  Mathlib-free, no `sorry`, no custom axioms.
-/
import Det.Binary32

namespace Det.Gfx1201

/-! ## Opcode tables (by hand, from the manual) -/

/-- SOPP opcodes (Table 83). -/
inductive SoppOp where
  | nop | roundMode | denormMode | branch | cbranchScc0 | cbranchScc1 | cbranchVccz
  | cbranchVccnz | cbranchExecz | cbranchExecnz | endpgm | waitLoadcnt | waitStorecnt
  | waitDscnt | waitKmcnt
  deriving Repr, DecidableEq

def SoppOp.code : SoppOp → Nat
  | .nop => 0 | .roundMode => 17 | .denormMode => 18 | .branch => 32 | .cbranchScc0 => 33
  | .cbranchScc1 => 34 | .cbranchVccz => 35 | .cbranchVccnz => 36 | .cbranchExecz => 37
  | .cbranchExecnz => 38 | .endpgm => 48 | .waitLoadcnt => 64 | .waitStorecnt => 65
  | .waitDscnt => 70 | .waitKmcnt => 71

def SoppOp.ofCode (n : Nat) : Option SoppOp :=
  [SoppOp.nop, .roundMode, .denormMode, .branch, .cbranchScc0, .cbranchScc1, .cbranchVccz,
    .cbranchVccnz, .cbranchExecz, .cbranchExecnz, .endpgm, .waitLoadcnt, .waitStorecnt,
    .waitDscnt, .waitKmcnt].find? (fun o => o.code == n)

/-- SOP1 opcodes (Table 79). -/
inductive Sop1Op where
  | movB32 | andSaveexecB32
  deriving Repr, DecidableEq

def Sop1Op.code : Sop1Op → Nat
  | .movB32 => 0 | .andSaveexecB32 => 32

def Sop1Op.ofCode (n : Nat) : Option Sop1Op :=
  [Sop1Op.movB32, .andSaveexecB32].find? (fun o => o.code == n)

/-- SOP2 opcodes (Table 75). -/
inductive Sop2Op where
  | addCoU32 | subCoU32 | addCoCiU32 | lshlB32 | lshlB64 | andB32 | orB32 | mulI32 | mulHiU32
  deriving Repr, DecidableEq

def Sop2Op.code : Sop2Op → Nat
  | .addCoU32 => 0 | .subCoU32 => 1 | .addCoCiU32 => 4 | .lshlB32 => 8 | .lshlB64 => 9
  | .andB32 => 22 | .orB32 => 24 | .mulI32 => 44 | .mulHiU32 => 45

def Sop2Op.ofCode (n : Nat) : Option Sop2Op :=
  [Sop2Op.addCoU32, .subCoU32, .addCoCiU32, .lshlB32, .lshlB64, .andB32, .orB32, .mulI32,
    .mulHiU32].find? (fun o => o.code == n)

/-- SOPC opcodes (Table 81). -/
inductive SopcOp where
  | cmpEqU32 | cmpLgU32 | cmpGtU32 | cmpGeU32 | cmpLtU32 | cmpLgU64
  deriving Repr, DecidableEq

def SopcOp.code : SopcOp → Nat
  | .cmpEqU32 => 6 | .cmpLgU32 => 7 | .cmpGtU32 => 8 | .cmpGeU32 => 9 | .cmpLtU32 => 10
  | .cmpLgU64 => 17

def SopcOp.ofCode (n : Nat) : Option SopcOp :=
  [SopcOp.cmpEqU32, .cmpLgU32, .cmpGtU32, .cmpGeU32, .cmpLtU32, .cmpLgU64].find?
    (fun o => o.code == n)

/-- SMEM opcodes (Table 85). -/
inductive SmemOp where
  | loadB32 | loadB64 | loadB128 | loadB256 | loadB512
  deriving Repr, DecidableEq

def SmemOp.code : SmemOp → Nat
  | .loadB32 => 0 | .loadB64 => 1 | .loadB128 => 2 | .loadB256 => 3 | .loadB512 => 4

def SmemOp.ofCode (n : Nat) : Option SmemOp :=
  [SmemOp.loadB32, .loadB64, .loadB128, .loadB256, .loadB512].find? (fun o => o.code == n)

/-- VOP1 opcodes (Table 89). -/
inductive Vop1Op where
  | movB32 | cvtF32U32 | rcpF32 | rsqF32 | sqrtF32
  deriving Repr, DecidableEq

def Vop1Op.code : Vop1Op → Nat
  | .movB32 => 1 | .cvtF32U32 => 6 | .rcpF32 => 42 | .rsqF32 => 46 | .sqrtF32 => 51

def Vop1Op.ofCode (n : Nat) : Option Vop1Op :=
  [Vop1Op.movB32, .cvtF32U32, .rcpF32, .rsqF32, .sqrtF32].find? (fun o => o.code == n)

/-- VOP2 opcodes (Table 87). -/
inductive Vop2Op where
  | cndmaskB32 | addF32 | subF32 | mulF32 | lshlrevB32 | ashrrevI32 | andB32 | xorB32 | addNcU32 | fmacF32
  deriving Repr, DecidableEq

def Vop2Op.code : Vop2Op → Nat
  | .cndmaskB32 => 1 | .addF32 => 3 | .subF32 => 4 | .mulF32 => 8 | .lshlrevB32 => 24
  | .ashrrevI32 => 26 | .andB32 => 27 | .xorB32 => 29 | .addNcU32 => 37 | .fmacF32 => 43

def Vop2Op.ofCode (n : Nat) : Option Vop2Op :=
  [Vop2Op.cndmaskB32, .addF32, .subF32, .mulF32, .lshlrevB32, .ashrrevI32, .andB32, .xorB32, .addNcU32,
    .fmacF32].find? (fun o => o.code == n)

/-- VOPC opcodes (Table 92). -/
inductive VopcOp where
  | cmpGtF32 | cmpGtU32 | cmpClassF32 | cmpxGtU32
  deriving Repr, DecidableEq

def VopcOp.code : VopcOp → Nat
  | .cmpGtF32 => 20 | .cmpGtU32 => 76 | .cmpClassF32 => 126 | .cmpxGtU32 => 204

def VopcOp.ofCode (n : Nat) : Option VopcOp :=
  [VopcOp.cmpGtF32, .cmpGtU32, .cmpClassF32, .cmpxGtU32].find? (fun o => o.code == n)

/-- VOP3 opcodes (Table 94). VOPC operations encoded as VOP3 keep their VOPC number
    (the VDST field then names the scalar destination); VOP2 operations promoted to
    VOP3 sit at 256 + their VOP2 number. -/
inductive Vop3Op where
  | cmpGtF32 | cmpGtU32 | cmpClassF32 | cmpxGtU32 | addF32 | subF32 | mulF32 | fmaF32
  | divFixupF32 | divFmasF32
  deriving Repr, DecidableEq

def Vop3Op.code : Vop3Op → Nat
  | .cmpGtF32 => 20 | .cmpGtU32 => 76 | .cmpClassF32 => 126 | .cmpxGtU32 => 204
  | .addF32 => 259 | .subF32 => 260 | .mulF32 => 264 | .fmaF32 => 531 | .divFixupF32 => 551
  | .divFmasF32 => 567

def Vop3Op.ofCode (n : Nat) : Option Vop3Op :=
  [Vop3Op.cmpGtF32, .cmpGtU32, .cmpClassF32, .cmpxGtU32, .addF32, .subF32, .mulF32, .fmaF32,
    .divFixupF32, .divFmasF32].find? (fun o => o.code == n)

/-- VOP3SD opcodes (Table 96): VOP3 encodings with a scalar destination. -/
inductive Vop3sdOp where
  | divScaleF32
  deriving Repr, DecidableEq

def Vop3sdOp.code : Vop3sdOp → Nat
  | .divScaleF32 => 764

def Vop3sdOp.ofCode (n : Nat) : Option Vop3sdOp :=
  [Vop3sdOp.divScaleF32].find? (fun o => o.code == n)

/-- DS opcodes (Table 110). -/
inductive DsOp where
  | bpermuteB32
  deriving Repr, DecidableEq

def DsOp.code : DsOp → Nat
  | .bpermuteB32 => 179

def DsOp.ofCode (n : Nat) : Option DsOp :=
  [DsOp.bpermuteB32].find? (fun o => o.code == n)

/-- VGLOBAL opcodes (Table 119). -/
inductive GlobalOp where
  | loadU16 | loadB32 | loadB64 | storeB32 | storeB64
  deriving Repr, DecidableEq

def GlobalOp.code : GlobalOp → Nat
  | .loadU16 => 18 | .loadB32 => 20 | .loadB64 => 21 | .storeB32 => 26 | .storeB64 => 27

def GlobalOp.ofCode (n : Nat) : Option GlobalOp :=
  [GlobalOp.loadU16, .loadB32, .loadB64, .storeB32, .storeB64].find? (fun o => o.code == n)

theorem SoppOp.ofCode_code (o : SoppOp) : SoppOp.ofCode o.code = some o := by cases o <;> rfl
theorem Sop1Op.ofCode_code (o : Sop1Op) : Sop1Op.ofCode o.code = some o := by cases o <;> rfl
theorem Sop2Op.ofCode_code (o : Sop2Op) : Sop2Op.ofCode o.code = some o := by cases o <;> rfl
theorem SopcOp.ofCode_code (o : SopcOp) : SopcOp.ofCode o.code = some o := by cases o <;> rfl
theorem SmemOp.ofCode_code (o : SmemOp) : SmemOp.ofCode o.code = some o := by cases o <;> rfl
theorem Vop1Op.ofCode_code (o : Vop1Op) : Vop1Op.ofCode o.code = some o := by cases o <;> rfl
theorem Vop2Op.ofCode_code (o : Vop2Op) : Vop2Op.ofCode o.code = some o := by cases o <;> rfl
theorem VopcOp.ofCode_code (o : VopcOp) : VopcOp.ofCode o.code = some o := by cases o <;> rfl
theorem Vop3Op.ofCode_code (o : Vop3Op) : Vop3Op.ofCode o.code = some o := by cases o <;> rfl
theorem Vop3sdOp.ofCode_code (o : Vop3sdOp) : Vop3sdOp.ofCode o.code = some o := by
  cases o <;> rfl
theorem DsOp.ofCode_code (o : DsOp) : DsOp.ofCode o.code = some o := by cases o <;> rfl
theorem GlobalOp.ofCode_code (o : GlobalOp) : GlobalOp.ofCode o.code = some o := by
  cases o <;> rfl

/-- VOP3 and VOP3SD share the `ENCODING` value; the opcode tells them apart. -/
theorem Vop3Op.not_sd (o : Vop3Op) : Vop3sdOp.ofCode o.code = none := by cases o <;> rfl

theorem SoppOp.code_lt (o : SoppOp) : o.code < 128 := by cases o <;> decide
theorem Sop1Op.code_lt (o : Sop1Op) : o.code < 256 := by cases o <;> decide
/-- SOP2 opcodes stay below 96, so a SOP2 word never carries the SOPK, SOP1, SOPC or
    SOPP prefix in its top bits. -/
theorem Sop2Op.code_lt (o : Sop2Op) : o.code < 96 := by cases o <;> decide
theorem SopcOp.code_lt (o : SopcOp) : o.code < 128 := by cases o <;> decide
theorem SmemOp.code_lt (o : SmemOp) : o.code < 64 := by cases o <;> decide
theorem Vop1Op.code_lt (o : Vop1Op) : o.code < 128 := by cases o <;> decide
/-- VOP2 opcodes stay below 62, so a VOP2 word never carries the VOPC or VOP1 prefix. -/
theorem Vop2Op.code_lt (o : Vop2Op) : o.code < 62 := by cases o <;> decide
theorem VopcOp.code_lt (o : VopcOp) : o.code < 256 := by cases o <;> decide
theorem Vop3Op.code_lt (o : Vop3Op) : o.code < 1024 := by cases o <;> decide
theorem Vop3sdOp.code_lt (o : Vop3sdOp) : o.code < 1024 := by cases o <;> decide
theorem DsOp.code_lt (o : DsOp) : o.code < 256 := by cases o <;> decide
theorem GlobalOp.code_lt (o : GlobalOp) : o.code < 256 := by cases o <;> decide

/-! ## Operands -/

/-- 9-bit source operand codes (Table 86): SGPR n is n, VGPR n is 256 + n, an
    inline integer k in 1..64 is 128 + k, NULL is 124, EXEC_LO 126, VCC_LO 106. -/
def vgpr (n : Nat) : Nat := 256 + n
def sgpr (n : Nat) : Nat := n
def inlineInt (k : Nat) : Nat := 128 + k
def nullReg : Nat := 124
def vccLo : Nat := 106
def execLo : Nat := 126
/-- The source code that announces a 32-bit literal constant in the next dword. -/
def litCode : Nat := 255

/-- Source codes a single-instruction encoding may carry with no further dword
    (Table 86): SGPRs, VCC, TTMPs, NULL, M0, EXEC (0..127), the inline integers 0..64
    and -1..-16 (128..208), the inline floats (240..248), SCC (253) and VGPRs
    (256..511). Refused: reserved codes (209..232, 239, 249, 251, 252), the aperture
    registers (235..238), and the codes that need a further dword: DPP8/DPP8FI/DPP16
    (233, 234, 250) and the literal constants (254, 255). -/
def srcOk (c : Nat) : Bool :=
  c ≤ 208 || (240 ≤ c && c ≤ 248) || c == 253 || (256 ≤ c && c < 512)

/-- A vector source of an instruction that may be followed by a 32-bit literal:
    `srcOk`, or the 32-bit literal marker 255. The 64-bit literal (254) stays refused. -/
def vsrcOk (c : Nat) : Bool := srcOk c || c == 255

/-- An 8-bit scalar source (Tables 74, 78, 80): the same codes below 256, with the
    32-bit literal marker 255 allowed. -/
def ssrcOk (c : Nat) : Bool :=
  c ≤ 208 || (240 ≤ c && c ≤ 248) || c == 253 || c == 255

/-- The literal dword is present exactly when some source is 255; when present it
    fits 32 bits, when absent the field is 0. -/
def LitOk (use : Bool) (lit : Nat) : Prop :=
  (use = true → lit < 4294967296) ∧ (use = false → lit = 0)

instance (use : Bool) (lit : Nat) : Decidable (LitOk use lit) := by
  unfold LitOk; exact inferInstance

/-! ## Instructions -/

/-- One instruction, every field as the unsigned value of its bit range.
    Signed offsets (`SIMM16`, `IOFFSET`) are carried as their two's-complement
    bit pattern. `lit` is the 32-bit literal constant, 0 when there is none. -/
inductive Instr where
  | sopp (op : SoppOp) (simm16 : Nat)
  | sop1 (op : Sop1Op) (sdst ssrc0 lit : Nat)
  | sop2 (op : Sop2Op) (sdst ssrc0 ssrc1 lit : Nat)
  | sopc (op : SopcOp) (ssrc0 ssrc1 lit : Nat)
  | smem (op : SmemOp) (sdata sbase scope th ioffset soffset : Nat)
  | vop1 (op : Vop1Op) (vdst src0 lit : Nat)
  | vop2 (op : Vop2Op) (vdst src0 vsrc1 lit : Nat)
  | vopc (op : VopcOp) (src0 vsrc1 lit : Nat)
  | vop3 (op : Vop3Op) (vdst abs opsel clamp src0 src1 src2 omod neg lit : Nat)
  | vop3sd (op : Vop3sdOp) (vdst sdst clamp src0 src1 src2 omod neg lit : Nat)
  | ds (op : DsOp) (offset0 offset1 addr data0 data1 vdst : Nat)
  | vglobal (op : GlobalOp) (vdst vaddr vsrc saddr sve scope th ioffset : Nat)
  deriving Repr, DecidableEq

/-- Every field fits its bit range, every source operand is a code the format may
    carry, and the literal is present exactly when announced. VOP3 `OPSEL` and
    GLOBAL `SVE` must be 0: `llvm-mc -mcpu=gfx1201` accepts neither on these
    opcodes, so no oracle could check a nonzero value; the subset does not admit one.
    Scalar destinations are below 128 (Tables 74, 78, 95). DS `DATA1` must be 0: `ds_bpermute_b32` reads one data operand, and no oracle can check a nonzero value. -/
def Instr.WF : Instr → Prop
  | .sopp _ simm16 => simm16 < 65536
  | .sop1 _ sdst ssrc0 lit =>
      sdst < 128 ∧ ssrc0 < 256 ∧ ssrcOk ssrc0 = true ∧ LitOk (ssrc0 == 255) lit
  | .sop2 _ sdst ssrc0 ssrc1 lit =>
      sdst < 128 ∧ ssrc0 < 256 ∧ ssrc1 < 256 ∧ ssrcOk ssrc0 = true ∧ ssrcOk ssrc1 = true ∧
      LitOk (ssrc0 == 255 || ssrc1 == 255) lit
  | .sopc _ ssrc0 ssrc1 lit =>
      ssrc0 < 256 ∧ ssrc1 < 256 ∧ ssrcOk ssrc0 = true ∧ ssrcOk ssrc1 = true ∧
      LitOk (ssrc0 == 255 || ssrc1 == 255) lit
  | .smem _ sdata sbase scope th ioffset soffset =>
      sdata < 128 ∧ sbase < 64 ∧ scope < 4 ∧ th < 4 ∧ ioffset < 16777216 ∧ soffset < 128
  | .vop1 _ vdst src0 lit =>
      vdst < 256 ∧ src0 < 512 ∧ vsrcOk src0 = true ∧ LitOk (src0 == 255) lit
  | .vop2 _ vdst src0 vsrc1 lit =>
      vdst < 256 ∧ src0 < 512 ∧ vsrcOk src0 = true ∧ vsrc1 < 256 ∧ LitOk (src0 == 255) lit
  | .vopc _ src0 vsrc1 lit =>
      src0 < 512 ∧ vsrcOk src0 = true ∧ vsrc1 < 256 ∧ LitOk (src0 == 255) lit
  | .vop3 _ vdst abs opsel clamp src0 src1 src2 omod neg lit =>
      vdst < 256 ∧ abs < 8 ∧ opsel = 0 ∧ clamp < 2 ∧ src0 < 512 ∧ src1 < 512 ∧
      src2 < 512 ∧ omod < 4 ∧ neg < 8 ∧
      vsrcOk src0 = true ∧ vsrcOk src1 = true ∧ vsrcOk src2 = true ∧
      LitOk (src0 == 255 || src1 == 255 || src2 == 255) lit
  | .vop3sd _ vdst sdst clamp src0 src1 src2 omod neg lit =>
      vdst < 256 ∧ sdst < 128 ∧ clamp < 2 ∧ src0 < 512 ∧ src1 < 512 ∧ src2 < 512 ∧
      omod < 4 ∧ neg < 8 ∧ vsrcOk src0 = true ∧ vsrcOk src1 = true ∧ vsrcOk src2 = true ∧
      LitOk (src0 == 255 || src1 == 255 || src2 == 255) lit
  | .ds _ offset0 offset1 addr data0 data1 vdst =>
      offset0 < 256 ∧ offset1 < 256 ∧ addr < 256 ∧ data0 < 256 ∧ data1 = 0 ∧ vdst < 256
  | .vglobal _ vdst vaddr vsrc saddr sve scope th ioffset =>
      vdst < 256 ∧ vaddr < 256 ∧ vsrc < 256 ∧ saddr < 128 ∧ sve = 0 ∧ scope < 4 ∧
      th < 8 ∧ ioffset < 16777216

instance (i : Instr) : Decidable i.WF := by
  cases i <;> unfold Instr.WF <;> exact inferInstance

/-! ## Encoder -/

/-- The literal dword, when announced. -/
def litW (use : Bool) (lit : Nat) : List UInt32 := if use then [UInt32.ofNat lit] else []

/-- Fixed `ENCODING` field values (Tables 74–117), read as the number in the top
    bits: SOPP `'b10_1111111` = 383, SOPC `'b10_1111110` = 382, SOP1 `'b10_1111101` =
    381 at [31:23]; SOP2 `'b10` = 2 at [31:30]; SMEM `'b111101` = 61, VOP3/VOP3SD
    `'b110101` = 53, DS `'b110110` = 54 at [31:26]; GLOBAL `'b11101110` = 238 at
    [31:24]; VOP1 `'b0_111111` = 63, VOPC `'b0_111110` = 62 at [31:25]; VOP2 `'b0` at [31]. -/
def encode : Instr → List UInt32
  | .sopp op simm16 =>
      [UInt32.ofNat (simm16 + op.code * 65536 + 383 * 8388608)]
  | .sop1 op sdst ssrc0 lit =>
      UInt32.ofNat (ssrc0 + op.code * 256 + sdst * 65536 + 381 * 8388608) ::
        litW (ssrc0 == 255) lit
  | .sop2 op sdst ssrc0 ssrc1 lit =>
      UInt32.ofNat (ssrc0 + ssrc1 * 256 + sdst * 65536 + op.code * 8388608 + 2 * 1073741824) ::
        litW (ssrc0 == 255 || ssrc1 == 255) lit
  | .sopc op ssrc0 ssrc1 lit =>
      UInt32.ofNat (ssrc0 + ssrc1 * 256 + op.code * 65536 + 382 * 8388608) ::
        litW (ssrc0 == 255 || ssrc1 == 255) lit
  | .smem op sdata sbase scope th ioffset soffset =>
      [UInt32.ofNat (sbase + sdata * 64 + op.code * 8192 + scope * 2097152 + th * 8388608 +
          61 * 67108864),
       UInt32.ofNat (ioffset + soffset * 33554432)]
  | .vop1 op vdst src0 lit =>
      UInt32.ofNat (src0 + op.code * 512 + vdst * 131072 + 63 * 33554432) ::
        litW (src0 == 255) lit
  | .vop2 op vdst src0 vsrc1 lit =>
      UInt32.ofNat (src0 + vsrc1 * 512 + vdst * 131072 + op.code * 33554432) ::
        litW (src0 == 255) lit
  | .vopc op src0 vsrc1 lit =>
      UInt32.ofNat (src0 + vsrc1 * 512 + op.code * 131072 + 62 * 33554432) ::
        litW (src0 == 255) lit
  | .vop3 op vdst abs opsel clamp src0 src1 src2 omod neg lit =>
      UInt32.ofNat (vdst + abs * 256 + opsel * 2048 + clamp * 32768 + op.code * 65536 +
          53 * 67108864) ::
      UInt32.ofNat (src0 + src1 * 512 + src2 * 262144 + omod * 134217728 + neg * 536870912) ::
        litW (src0 == 255 || src1 == 255 || src2 == 255) lit
  | .vop3sd op vdst sdst clamp src0 src1 src2 omod neg lit =>
      UInt32.ofNat (vdst + sdst * 256 + clamp * 32768 + op.code * 65536 + 53 * 67108864) ::
      UInt32.ofNat (src0 + src1 * 512 + src2 * 262144 + omod * 134217728 + neg * 536870912) ::
        litW (src0 == 255 || src1 == 255 || src2 == 255) lit
  | .ds op offset0 offset1 addr data0 data1 vdst =>
      [UInt32.ofNat (offset0 + offset1 * 256 + op.code * 262144 + 54 * 67108864),
       UInt32.ofNat (addr + data0 * 256 + data1 * 65536 + vdst * 16777216)]
  | .vglobal op vdst vaddr vsrc saddr sve scope th ioffset =>
      [UInt32.ofNat (saddr + op.code * 16384 + 238 * 16777216),
       UInt32.ofNat (vdst + sve * 131072 + scope * 262144 + th * 1048576 + vsrc * 8388608),
       UInt32.ofNat (vaddr + ioffset * 256)]

/-! ## Decoder -/

/-- Read the literal dword when announced. -/
def takeLit (use : Bool) (ws : List UInt32) : Option (Nat × List UInt32) :=
  if use then
    match ws with
    | w :: r => some (w.toNat, r)
    | [] => none
  else some (0, ws)

/-- SOPP body, given the first dword `n`. -/
def decSopp (n : Nat) (ws : List UInt32) : Option (Instr × List UInt32) :=
  match SoppOp.ofCode (n / 65536 % 128) with
  | some op => some (.sopp op (n % 65536), ws)
  | none => none

/-- SOP1 body. -/
def decSop1 (n : Nat) (ws : List UInt32) : Option (Instr × List UInt32) :=
  match Sop1Op.ofCode (n / 256 % 256) with
  | some op =>
    match takeLit (n % 256 == 255) ws with
    | some (l, r) => some (.sop1 op (n / 65536 % 128) (n % 256) l, r)
    | none => none
  | none => none

/-- SOPC body. -/
def decSopc (n : Nat) (ws : List UInt32) : Option (Instr × List UInt32) :=
  match SopcOp.ofCode (n / 65536 % 128) with
  | some op =>
    match takeLit (n % 256 == 255 || n / 256 % 256 == 255) ws with
    | some (l, r) => some (.sopc op (n % 256) (n / 256 % 256) l, r)
    | none => none
  | none => none

/-- SOP2 body. -/
def decSop2 (n : Nat) (ws : List UInt32) : Option (Instr × List UInt32) :=
  match Sop2Op.ofCode (n / 8388608 % 128) with
  | some op =>
    match takeLit (n % 256 == 255 || n / 256 % 256 == 255) ws with
    | some (l, r) => some (.sop2 op (n / 65536 % 128) (n % 256) (n / 256 % 256) l, r)
    | none => none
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

/-- VOP3 body (two dwords, then the literal if announced). -/
def decVop3 (n : Nat) : List UInt32 → Option (Instr × List UInt32)
  | w1 :: ws =>
    match Vop3Op.ofCode (n / 65536 % 1024) with
    | some op =>
      match takeLit (w1.toNat % 512 == 255 || w1.toNat / 512 % 512 == 255 ||
          w1.toNat / 262144 % 512 == 255) ws with
      | some (l, r) =>
        some (.vop3 op (n % 256) (n / 256 % 8) (n / 2048 % 16) (n / 32768 % 2)
          (w1.toNat % 512) (w1.toNat / 512 % 512) (w1.toNat / 262144 % 512)
          (w1.toNat / 134217728 % 4) (w1.toNat / 536870912 % 8) l, r)
      | none => none
    | none => none
  | [] => none

/-- VOP3SD body (two dwords, then the literal if announced). -/
def decVop3sd (op : Vop3sdOp) (n : Nat) : List UInt32 → Option (Instr × List UInt32)
  | w1 :: ws =>
    match takeLit (w1.toNat % 512 == 255 || w1.toNat / 512 % 512 == 255 ||
        w1.toNat / 262144 % 512 == 255) ws with
    | some (l, r) =>
      some (.vop3sd op (n % 256) (n / 256 % 128) (n / 32768 % 2)
        (w1.toNat % 512) (w1.toNat / 512 % 512) (w1.toNat / 262144 % 512)
        (w1.toNat / 134217728 % 4) (w1.toNat / 536870912 % 8) l, r)
    | none => none
  | [] => none

/-- The VOP3 `ENCODING` covers VOP3 and VOP3SD; the opcode chooses. -/
def decVop3Any (n : Nat) (ws : List UInt32) : Option (Instr × List UInt32) :=
  match Vop3sdOp.ofCode (n / 65536 % 1024) with
  | some op => decVop3sd op n ws
  | none => decVop3 n ws

/-- DS body (two dwords). -/
def decDs (n : Nat) : List UInt32 → Option (Instr × List UInt32)
  | w1 :: ws =>
    match DsOp.ofCode (n / 262144 % 256) with
    | some op =>
      some (.ds op (n % 256) (n / 256 % 256) (w1.toNat % 256) (w1.toNat / 256 % 256)
        (w1.toNat / 65536 % 256) (w1.toNat / 16777216), ws)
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

/-- VOP1 body. -/
def decVop1 (n : Nat) (ws : List UInt32) : Option (Instr × List UInt32) :=
  match Vop1Op.ofCode (n / 512 % 128) with
  | some op =>
    match takeLit (n % 512 == 255) ws with
    | some (l, r) => some (.vop1 op (n / 131072 % 256) (n % 512) l, r)
    | none => none
  | none => none

/-- VOPC body. -/
def decVopc (n : Nat) (ws : List UInt32) : Option (Instr × List UInt32) :=
  match VopcOp.ofCode (n / 131072 % 256) with
  | some op =>
    match takeLit (n % 512 == 255) ws with
    | some (l, r) => some (.vopc op (n % 512) (n / 512 % 256) l, r)
    | none => none
  | none => none

/-- VOP2 body. -/
def decVop2 (n : Nat) (ws : List UInt32) : Option (Instr × List UInt32) :=
  match Vop2Op.ofCode (n / 33554432 % 64) with
  | some op =>
    match takeLit (n % 512 == 255) ws with
    | some (l, r) => some (.vop2 op (n / 131072 % 256) (n % 512) (n / 512 % 256) l, r)
    | none => none
  | none => none

/-- The format is chosen by the fixed `ENCODING` bits of the first dword. -/
def decodeWord (n : Nat) (ws : List UInt32) : Option (Instr × List UInt32) :=
  if n / 8388608 = 383 then decSopp n ws
  else if n / 8388608 = 381 then decSop1 n ws
  else if n / 8388608 = 382 then decSopc n ws
  else if n / 1073741824 = 2 then decSop2 n ws
  else if n / 67108864 = 61 then decSmem n ws
  else if n / 67108864 = 53 then decVop3Any n ws
  else if n / 67108864 = 54 then decDs n ws
  else if n / 16777216 = 238 then decGlobal n ws
  else if n / 33554432 = 63 then decVop1 n ws
  else if n / 33554432 = 62 then decVopc n ws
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

theorem takeLit_litW (use : Bool) (lit : Nat) (h : LitOk use lit) (rest : List UInt32) :
    takeLit use (litW use lit ++ rest) = some (lit, rest) := by
  cases use with
  | false =>
    have h0 : lit = 0 := h.2 rfl
    subst h0
    rfl
  | true =>
    simp only [takeLit, litW, if_true, List.cons_append, List.nil_append]
    rw [toNat_ofNat_lt lit (h.1 rfl)]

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

theorem rt_sop1 (op : Sop1Op) (sdst ssrc0 lit : Nat) (h1 : sdst < 128) (h2 : ssrc0 < 256)
    (hl : LitOk (ssrc0 == 255) lit) (rest : List UInt32) :
    decode (encode (.sop1 op sdst ssrc0 lit) ++ rest) = some (.sop1 op sdst ssrc0 lit, rest) := by
  have hc := op.code_lt
  simp only [encode, List.cons_append]
  generalize hN : ssrc0 + op.code * 256 + sdst * 65536 + 381 * 8388608 = N
  have hN' : N < 4294967296 := by omega
  show decodeWord (UInt32.ofNat N).toNat (litW (ssrc0 == 255) lit ++ rest) = _
  rw [toNat_ofNat_lt N hN']
  unfold decodeWord
  rw [if_neg (by omega), if_pos (by omega)]
  rw [decSop1]
  rw [show N / 256 % 256 = op.code by omega, Sop1Op.ofCode_code,
    show N % 256 = ssrc0 by omega, show N / 65536 % 128 = sdst by omega, takeLit_litW _ _ hl]

theorem rt_sopc (op : SopcOp) (ssrc0 ssrc1 lit : Nat) (h1 : ssrc0 < 256) (h2 : ssrc1 < 256)
    (hl : LitOk (ssrc0 == 255 || ssrc1 == 255) lit) (rest : List UInt32) :
    decode (encode (.sopc op ssrc0 ssrc1 lit) ++ rest) = some (.sopc op ssrc0 ssrc1 lit, rest) := by
  have hc := op.code_lt
  simp only [encode, List.cons_append]
  generalize hN : ssrc0 + ssrc1 * 256 + op.code * 65536 + 382 * 8388608 = N
  have hN' : N < 4294967296 := by omega
  show decodeWord (UInt32.ofNat N).toNat (litW (ssrc0 == 255 || ssrc1 == 255) lit ++ rest) = _
  rw [toNat_ofNat_lt N hN']
  unfold decodeWord
  rw [if_neg (by omega), if_neg (by omega), if_pos (by omega)]
  rw [decSopc]
  rw [show N / 65536 % 128 = op.code by omega, SopcOp.ofCode_code,
    show N % 256 = ssrc0 by omega, show N / 256 % 256 = ssrc1 by omega, takeLit_litW _ _ hl]

theorem rt_sop2 (op : Sop2Op) (sdst ssrc0 ssrc1 lit : Nat) (h1 : sdst < 128) (h2 : ssrc0 < 256)
    (h3 : ssrc1 < 256) (hl : LitOk (ssrc0 == 255 || ssrc1 == 255) lit) (rest : List UInt32) :
    decode (encode (.sop2 op sdst ssrc0 ssrc1 lit) ++ rest) =
      some (.sop2 op sdst ssrc0 ssrc1 lit, rest) := by
  have hc := op.code_lt
  simp only [encode, List.cons_append]
  generalize hN : ssrc0 + ssrc1 * 256 + sdst * 65536 + op.code * 8388608 + 2 * 1073741824 = N
  have hN' : N < 4294967296 := by omega
  show decodeWord (UInt32.ofNat N).toNat (litW (ssrc0 == 255 || ssrc1 == 255) lit ++ rest) = _
  rw [toNat_ofNat_lt N hN']
  unfold decodeWord
  rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), if_pos (by omega)]
  rw [decSop2]
  rw [show N / 8388608 % 128 = op.code by omega, Sop2Op.ofCode_code,
    show N % 256 = ssrc0 by omega, show N / 256 % 256 = ssrc1 by omega,
    show N / 65536 % 128 = sdst by omega, takeLit_litW _ _ hl]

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
  rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega), if_pos (by omega)]
  rw [decSmem]
  rw [toNat_ofNat_lt M hM', show N / 8192 % 64 = op.code by omega, SmemOp.ofCode_code,
    show N / 64 % 128 = sdata by omega, show N % 64 = sbase by omega,
    show N / 2097152 % 4 = scope by omega, show N / 8388608 % 4 = th by omega,
    show M % 16777216 = ioffset by omega, show M / 33554432 = soffset by omega]

theorem rt_vop3 (op : Vop3Op) (vdst abs opsel clamp src0 src1 src2 omod neg lit : Nat)
    (h1 : vdst < 256) (h2 : abs < 8) (h3 : opsel < 16) (h4 : clamp < 2) (h5 : src0 < 512)
    (h6 : src1 < 512) (h7 : src2 < 512) (h8 : omod < 4) (h9 : neg < 8)
    (hl : LitOk (src0 == 255 || src1 == 255 || src2 == 255) lit) (rest : List UInt32) :
    decode (encode (.vop3 op vdst abs opsel clamp src0 src1 src2 omod neg lit) ++ rest) =
      some (.vop3 op vdst abs opsel clamp src0 src1 src2 omod neg lit, rest) := by
  have hc := op.code_lt
  simp only [encode, List.cons_append]
  generalize hN : vdst + abs * 256 + opsel * 2048 + clamp * 32768 + op.code * 65536 +
    53 * 67108864 = N
  generalize hM : src0 + src1 * 512 + src2 * 262144 + omod * 134217728 + neg * 536870912 = M
  have hN' : N < 4294967296 := by omega
  have hM' : M < 4294967296 := by omega
  show decodeWord (UInt32.ofNat N).toNat
    (UInt32.ofNat M :: (litW (src0 == 255 || src1 == 255 || src2 == 255) lit ++ rest)) = _
  rw [toNat_ofNat_lt N hN']
  unfold decodeWord
  rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega),
    if_neg (by omega), if_pos (by omega)]
  rw [decVop3Any, show N / 65536 % 1024 = op.code by omega, Vop3Op.not_sd]
  dsimp only
  rw [decVop3]
  rw [toNat_ofNat_lt M hM', show N / 65536 % 1024 = op.code by omega, Vop3Op.ofCode_code,
    show M % 512 = src0 by omega, show M / 512 % 512 = src1 by omega,
    show M / 262144 % 512 = src2 by omega, takeLit_litW _ _ hl,
    show N % 256 = vdst by omega, show N / 256 % 8 = abs by omega,
    show N / 2048 % 16 = opsel by omega, show N / 32768 % 2 = clamp by omega,
    show M / 134217728 % 4 = omod by omega, show M / 536870912 % 8 = neg by omega]

theorem rt_vop3sd (op : Vop3sdOp) (vdst sdst clamp src0 src1 src2 omod neg lit : Nat)
    (h1 : vdst < 256) (h2 : sdst < 128) (h4 : clamp < 2) (h5 : src0 < 512)
    (h6 : src1 < 512) (h7 : src2 < 512) (h8 : omod < 4) (h9 : neg < 8)
    (hl : LitOk (src0 == 255 || src1 == 255 || src2 == 255) lit) (rest : List UInt32) :
    decode (encode (.vop3sd op vdst sdst clamp src0 src1 src2 omod neg lit) ++ rest) =
      some (.vop3sd op vdst sdst clamp src0 src1 src2 omod neg lit, rest) := by
  have hc := op.code_lt
  simp only [encode, List.cons_append]
  generalize hN : vdst + sdst * 256 + clamp * 32768 + op.code * 65536 + 53 * 67108864 = N
  generalize hM : src0 + src1 * 512 + src2 * 262144 + omod * 134217728 + neg * 536870912 = M
  have hN' : N < 4294967296 := by omega
  have hM' : M < 4294967296 := by omega
  show decodeWord (UInt32.ofNat N).toNat
    (UInt32.ofNat M :: (litW (src0 == 255 || src1 == 255 || src2 == 255) lit ++ rest)) = _
  rw [toNat_ofNat_lt N hN']
  unfold decodeWord
  rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega),
    if_neg (by omega), if_pos (by omega)]
  rw [decVop3Any, show N / 65536 % 1024 = op.code by omega, Vop3sdOp.ofCode_code]
  dsimp only
  rw [decVop3sd]
  rw [toNat_ofNat_lt M hM',
    show M % 512 = src0 by omega, show M / 512 % 512 = src1 by omega,
    show M / 262144 % 512 = src2 by omega, takeLit_litW _ _ hl,
    show N % 256 = vdst by omega, show N / 256 % 128 = sdst by omega,
    show N / 32768 % 2 = clamp by omega,
    show M / 134217728 % 4 = omod by omega, show M / 536870912 % 8 = neg by omega]

theorem rt_ds (op : DsOp) (offset0 offset1 addr data0 data1 vdst : Nat)
    (h1 : offset0 < 256) (h2 : offset1 < 256) (h3 : addr < 256) (h4 : data0 < 256)
    (h5 : data1 < 256) (h6 : vdst < 256) (rest : List UInt32) :
    decode (encode (.ds op offset0 offset1 addr data0 data1 vdst) ++ rest) =
      some (.ds op offset0 offset1 addr data0 data1 vdst, rest) := by
  have hc := op.code_lt
  simp only [encode, List.cons_append, List.nil_append]
  generalize hN : offset0 + offset1 * 256 + op.code * 262144 + 54 * 67108864 = N
  generalize hM : addr + data0 * 256 + data1 * 65536 + vdst * 16777216 = M
  have hN' : N < 4294967296 := by omega
  have hM' : M < 4294967296 := by omega
  show decodeWord (UInt32.ofNat N).toNat (UInt32.ofNat M :: rest) = _
  rw [toNat_ofNat_lt N hN']
  unfold decodeWord
  rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega),
    if_neg (by omega), if_neg (by omega), if_pos (by omega)]
  rw [decDs]
  rw [toNat_ofNat_lt M hM', show N / 262144 % 256 = op.code by omega, DsOp.ofCode_code,
    show N % 256 = offset0 by omega, show N / 256 % 256 = offset1 by omega,
    show M % 256 = addr by omega, show M / 256 % 256 = data0 by omega,
    show M / 65536 % 256 = data1 by omega, show M / 16777216 = vdst by omega]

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
  rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega),
    if_neg (by omega), if_neg (by omega), if_neg (by omega), if_pos (by omega)]
  rw [decGlobal]
  rw [toNat_ofNat_lt M hM', toNat_ofNat_lt K hK', show N / 16384 % 256 = op.code by omega,
    GlobalOp.ofCode_code,
    show M % 256 = vdst by omega, show K % 256 = vaddr by omega,
    show M / 8388608 % 256 = vsrc by omega, show N % 128 = saddr by omega,
    show M / 131072 % 2 = sve by omega, show M / 262144 % 4 = scope by omega,
    show M / 1048576 % 8 = th by omega, show K / 256 = ioffset by omega]

theorem rt_vop1 (op : Vop1Op) (vdst src0 lit : Nat) (h1 : vdst < 256) (h2 : src0 < 512)
    (hl : LitOk (src0 == 255) lit) (rest : List UInt32) :
    decode (encode (.vop1 op vdst src0 lit) ++ rest) = some (.vop1 op vdst src0 lit, rest) := by
  have hc := op.code_lt
  simp only [encode, List.cons_append]
  generalize hN : src0 + op.code * 512 + vdst * 131072 + 63 * 33554432 = N
  have hN' : N < 4294967296 := by omega
  show decodeWord (UInt32.ofNat N).toNat (litW (src0 == 255) lit ++ rest) = _
  rw [toNat_ofNat_lt N hN']
  unfold decodeWord
  rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega),
    if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega), if_pos (by omega)]
  rw [decVop1]
  rw [show N / 512 % 128 = op.code by omega, Vop1Op.ofCode_code,
    show N % 512 = src0 by omega, show N / 131072 % 256 = vdst by omega, takeLit_litW _ _ hl]

theorem rt_vopc (op : VopcOp) (src0 vsrc1 lit : Nat) (h1 : src0 < 512) (h2 : vsrc1 < 256)
    (hl : LitOk (src0 == 255) lit) (rest : List UInt32) :
    decode (encode (.vopc op src0 vsrc1 lit) ++ rest) = some (.vopc op src0 vsrc1 lit, rest) := by
  have hc := op.code_lt
  simp only [encode, List.cons_append]
  generalize hN : src0 + vsrc1 * 512 + op.code * 131072 + 62 * 33554432 = N
  have hN' : N < 4294967296 := by omega
  show decodeWord (UInt32.ofNat N).toNat (litW (src0 == 255) lit ++ rest) = _
  rw [toNat_ofNat_lt N hN']
  unfold decodeWord
  rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega),
    if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega),
    if_neg (by omega), if_pos (by omega)]
  rw [decVopc]
  rw [show N / 131072 % 256 = op.code by omega, VopcOp.ofCode_code,
    show N % 512 = src0 by omega, show N / 512 % 256 = vsrc1 by omega, takeLit_litW _ _ hl]

theorem rt_vop2 (op : Vop2Op) (vdst src0 vsrc1 lit : Nat)
    (h1 : vdst < 256) (h2 : src0 < 512) (h4 : vsrc1 < 256) (hl : LitOk (src0 == 255) lit)
    (rest : List UInt32) :
    decode (encode (.vop2 op vdst src0 vsrc1 lit) ++ rest) =
      some (.vop2 op vdst src0 vsrc1 lit, rest) := by
  have hc := op.code_lt
  simp only [encode, List.cons_append]
  generalize hN : src0 + vsrc1 * 512 + vdst * 131072 + op.code * 33554432 = N
  have hN' : N < 4294967296 := by omega
  show decodeWord (UInt32.ofNat N).toNat (litW (src0 == 255) lit ++ rest) = _
  rw [toNat_ofNat_lt N hN']
  unfold decodeWord
  rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega),
    if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega),
    if_neg (by omega), if_neg (by omega), if_pos (by omega)]
  rw [decVop2]
  rw [show N / 33554432 % 64 = op.code by omega, Vop2Op.ofCode_code,
    show N % 512 = src0 by omega, show N / 131072 % 256 = vdst by omega,
    show N / 512 % 256 = vsrc1 by omega, takeLit_litW _ _ hl]

/-- **Round trip.** Decoding the encoding of a well-formed instruction, followed by
    any further dwords, gives back the instruction and the rest of the stream. -/
theorem decode_encode (i : Instr) (hi : i.WF) (rest : List UInt32) :
    decode (encode i ++ rest) = some (i, rest) := by
  cases i with
  | sopp op simm16 => exact rt_sopp op simm16 hi rest
  | sop1 op sdst ssrc0 lit =>
    obtain ⟨h1, h2, _, hl⟩ := hi
    exact rt_sop1 op sdst ssrc0 lit h1 h2 hl rest
  | sop2 op sdst ssrc0 ssrc1 lit =>
    obtain ⟨h1, h2, h3, _, _, hl⟩ := hi
    exact rt_sop2 op sdst ssrc0 ssrc1 lit h1 h2 h3 hl rest
  | sopc op ssrc0 ssrc1 lit =>
    obtain ⟨h1, h2, _, _, hl⟩ := hi
    exact rt_sopc op ssrc0 ssrc1 lit h1 h2 hl rest
  | smem op sdata sbase scope th ioffset soffset =>
    obtain ⟨h1, h2, h3, h4, h5, h6⟩ := hi
    exact rt_smem op sdata sbase scope th ioffset soffset h1 h2 h3 h4 h5 h6 rest
  | vop1 op vdst src0 lit =>
    obtain ⟨h1, h2, _, hl⟩ := hi
    exact rt_vop1 op vdst src0 lit h1 h2 hl rest
  | vop2 op vdst src0 vsrc1 lit =>
    obtain ⟨h1, h2, _, h4, hl⟩ := hi
    exact rt_vop2 op vdst src0 vsrc1 lit h1 h2 h4 hl rest
  | vopc op src0 vsrc1 lit =>
    obtain ⟨h1, _, h2, hl⟩ := hi
    exact rt_vopc op src0 vsrc1 lit h1 h2 hl rest
  | vop3 op vdst abs opsel clamp src0 src1 src2 omod neg lit =>
    obtain ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, _, _, _, hl⟩ := hi
    exact rt_vop3 op vdst abs opsel clamp src0 src1 src2 omod neg lit h1 h2 (by omega) h4 h5 h6
      h7 h8 h9 hl rest
  | vop3sd op vdst sdst clamp src0 src1 src2 omod neg lit =>
    obtain ⟨h1, h2, h4, h5, h6, h7, h8, h9, _, _, _, hl⟩ := hi
    exact rt_vop3sd op vdst sdst clamp src0 src1 src2 omod neg lit h1 h2 h4 h5 h6 h7 h8 h9 hl rest
  | ds op offset0 offset1 addr data0 data1 vdst =>
    obtain ⟨h1, h2, h3, h4, h5, h6⟩ := hi
    exact rt_ds op offset0 offset1 addr data0 data1 vdst h1 h2 h3 h4 (by omega) h6 rest
  | vglobal op vdst vaddr vsrc saddr sve scope th ioffset =>
    obtain ⟨h1, h2, h3, h4, h5, h6, h7, h8⟩ := hi
    exact rt_global op vdst vaddr vsrc saddr sve scope th ioffset h1 h2 h3 h4 (by omega) h6 h7 h8 rest

theorem ashrrev_i32_decode_encode (rest : List UInt32) :
    decode (encode (.vop2 .ashrrevI32 0 257 2 0) ++ rest) =
      some (.vop2 .ashrrevI32 0 257 2 0, rest) :=
  decode_encode _ (by decide) rest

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
    `v_fma_f32` is `D = S0 · S1 + S2` with one rounding (Table 94, Chapter 16);
    `v_fmac_f32` is the same with the destination as addend. The division and
    square-root building blocks (`v_rcp_f32`, `v_rsq_f32`, `v_div_scale_f32`,
    `v_div_fmas_f32`, `v_div_fixup_f32`) have no `Det.Binary32` meaning here: their
    composition is measured against x86 (2026-12-02, sampled), not yet proved. -/
def valu2F32 (t : Binary32.Tininess) : Vop2Op → Option (UInt32 → UInt32 → UInt32)
  | .addF32 => some (Binary32.add t)
  | .subF32 => some (Binary32.sub t)
  | .mulF32 => some (Binary32.mul t)
  | _ => none

def valu3F32 (t : Binary32.Tininess) : Vop3Op → Option (UInt32 → UInt32 → UInt32 → UInt32)
  | .addF32 => some (fun a b _ => Binary32.add t a b)
  | .subF32 => some (fun a b _ => Binary32.sub t a b)
  | .mulF32 => some (fun a b _ => Binary32.mul t a b)
  | .fmaF32 => some (fun a b c => Binary32.fma t a b c)
  | _ => none

/-- `v_fmac_f32 D, S0, S1`: `D ← fma(S0, S1, D)`. -/
def fmacF32 (t : Binary32.Tininess) (s0 s1 d : UInt32) : UInt32 := Binary32.fma t s0 s1 d

/-- The encoder's f32 opcodes compute exactly the contract primitives of the
    reference semantics `refSemWith` that `det_agree` quantifies over. -/
theorem valu_refSem (t : Binary32.Tininess) (rest : RefSem) (a b c : UInt32) :
    valu3F32 t .addF32 = some (fun a b _ => Binary32.refSemWith t rest .add [a, b]) ∧
    valu3F32 t .subF32 = some (fun a b _ => Binary32.refSemWith t rest .sub [a, b]) ∧
    valu3F32 t .mulF32 = some (fun a b _ => Binary32.refSemWith t rest .mul [a, b]) ∧
    valu3F32 t .fmaF32 = some (fun a b c => Binary32.refSemWith t rest .fma [a, b, c]) ∧
    fmacF32 t a b c = Binary32.refSemWith t rest .fma [a, b, c] :=
  ⟨rfl, rfl, rfl, rfl, rfl⟩

/-! ## The witness kernel -/

/-- `out[i] = fma(a[i], b[i], c[i])`. Kernel arguments: four 64-bit pointers at
    the kernarg segment, whose address arrives in `s[0:1]`; the lane id in `v0`. -/
def witness : List Instr :=
  [ .smem .loadB256 4 0 0 0 0 nullReg,                                  -- s_load_b256 s[4:11], s[0:1], 0x0
    .sopp .waitKmcnt 0,                                                 -- s_wait_kmcnt 0x0
    .vop2 .lshlrevB32 0 (inlineInt 2) 0 0,                              -- v_lshlrev_b32 v0, 2, v0
    .vglobal .loadB32 1 0 0 4 0 0 0 0,                                  -- global_load_b32 v1, v0, s[4:5]
    .vglobal .loadB32 2 0 0 6 0 0 0 0,                                  -- global_load_b32 v2, v0, s[6:7]
    .vglobal .loadB32 3 0 0 8 0 0 0 0,                                  -- global_load_b32 v3, v0, s[8:9]
    .sopp .waitLoadcnt 0,                                               -- s_wait_loadcnt 0x0
    .vop3 .fmaF32 1 0 0 0 (vgpr 1) (vgpr 2) (vgpr 3) 0 0 0,             -- v_fma_f32 v1, v1, v2, v3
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

theorem witness_wf : ∀ i ∈ witness, i.WF := by decide

theorem witness_roundtrip : disassemble 20 (assemble witness) = some witness :=
  disassemble_assemble witness witness_wf 20 (by decide)

/-! ## Oracle corpus

Every format, opcode and field the subset admits, nonzero somewhere, and the literal
constant on every format that takes one: `tests/oracles/gfx1201/corpus.tsv` (93
instructions). The expected words are the bytes LLVM 20.1.2
`llvm-mc -mcpu=gfx1201` emits (`tests/oracles/gfx1201/expected_llvm20.txt`); the C++23
twin and the Sounio emitter are held to the same file by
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
    Instr.vop2 Vop2Op.addF32 1 258 3 0,  -- v_add_f32 v1, v2, v3
    Instr.vop2 Vop2Op.subF32 255 10 0 0,  -- v_sub_f32 v255, s10, v0
    Instr.vop2 Vop2Op.mulF32 4 242 5 0,  -- v_mul_f32 v4, 1.0, v5
    Instr.vop2 Vop2Op.lshlrevB32 7 192 8 0,  -- v_lshlrev_b32 v7, 64, v8
    Instr.vop2 Vop2Op.addNcU32 9 208 10 0,  -- v_add_nc_u32 v9, -16, v10
    Instr.vop2 Vop2Op.addF32 1 106 3 0,  -- v_add_f32 v1, vcc_lo, v3
    Instr.vop3 Vop3Op.fmaF32 5 5 0 1 257 258 259 1 1 0,  -- v_fma_f32 v5, -|v1|, v2, |v3| clamp mul:2
    Instr.vop3 Vop3Op.fmaF32 0 0 0 0 1 244 511 3 0 0,  -- v_fma_f32 v0, s1, 2.0, v255 div:2
    Instr.vop3 Vop3Op.addF32 1 0 0 0 258 259 0 2 3 0,  -- v_add_f32_e64 v1, -v2, -v3 mul:4
    Instr.vop3 Vop3Op.mulF32 6 1 0 0 3 263 0 0 0 0,  -- v_mul_f32_e64 v6, |s3|, v7
    Instr.vop3 Vop3Op.subF32 8 0 0 0 265 240 0 0 0 0,  -- v_sub_f32_e64 v8, v9, 0.5
    Instr.vglobal GlobalOp.loadB32 1 2 0 4 0 0 0 16,  -- global_load_b32 v1, v2, s[4:5] offset:0x10
    Instr.vglobal GlobalOp.loadB64 10 2 0 124 0 0 0 16777212,  -- global_load_b64 v[10:11], v[2:3], off offset:-0x4
    Instr.vglobal GlobalOp.storeB32 0 3 4 6 0 0 0 2047,  -- global_store_b32 v3, v4, s[6:7] offset:0x7ff
    Instr.vglobal GlobalOp.storeB64 0 0 6 124 0 0 0 0,  -- global_store_b64 v[0:1], v[6:7], off
    Instr.vglobal GlobalOp.loadB32 1 2 0 4 0 3 1 0,  -- global_load_b32 v1, v2, s[4:5] scope:SCOPE_SYS th:TH_LOAD_NT
    Instr.sopp SoppOp.branch 65534,  -- s_branch 0xfffe
    Instr.sopp SoppOp.cbranchScc0 3,  -- s_cbranch_scc0 3
    Instr.sopp SoppOp.cbranchScc1 16,  -- s_cbranch_scc1 16
    Instr.sopp SoppOp.cbranchVccz 1,  -- s_cbranch_vccz 1
    Instr.sopp SoppOp.cbranchVccnz 2,  -- s_cbranch_vccnz 2
    Instr.sopp SoppOp.cbranchExecz 7,  -- s_cbranch_execz 7
    Instr.sopp SoppOp.cbranchExecnz 8,  -- s_cbranch_execnz 8
    Instr.sopp SoppOp.waitDscnt 0,  -- s_wait_dscnt 0x0
    Instr.sop1 Sop1Op.movB32 26 126 0,  -- s_mov_b32 s26, exec_lo
    Instr.sop1 Sop1Op.movB32 126 26 0,  -- s_mov_b32 exec_lo, s26
    Instr.sop1 Sop1Op.movB32 5 255 608,  -- s_mov_b32 s5, 0x260
    Instr.sop1 Sop1Op.movB32 5 193 0,  -- s_mov_b32 s5, -1
    Instr.sop1 Sop1Op.andSaveexecB32 3 106 0,  -- s_and_saveexec_b32 s3, vcc_lo
    Instr.sop2 Sop2Op.addCoU32 22 4 20 0,  -- s_add_co_u32 s22, s4, s20
    Instr.sop2 Sop2Op.addCoCiU32 23 5 21 0,  -- s_add_co_ci_u32 s23, s5, s21
    Instr.sop2 Sop2Op.subCoU32 1 2 133 0,  -- s_sub_co_u32 s1, s2, 5
    Instr.sop2 Sop2Op.lshlB32 3 3 130 0,  -- s_lshl_b32 s3, s3, 2
    Instr.sop2 Sop2Op.lshlB64 20 20 130 0,  -- s_lshl_b64 s[20:21], s[20:21], 2
    Instr.sop2 Sop2Op.andB32 1 2 255 1023,  -- s_and_b32 s1, s2, 0x3ff
    Instr.sop2 Sop2Op.orB32 1 2 3 0,  -- s_or_b32 s1, s2, s3
    Instr.sop2 Sop2Op.mulI32 20 2 12 0,  -- s_mul_i32 s20, s2, s12
    Instr.sop2 Sop2Op.mulHiU32 21 2 12 0,  -- s_mul_hi_u32 s21, s2, s12
    Instr.sopc SopcOp.cmpEqU32 12 128 0,  -- s_cmp_eq_u32 s12, 0
    Instr.sopc SopcOp.cmpLgU32 11 128 0,  -- s_cmp_lg_u32 s11, 0
    Instr.sopc SopcOp.cmpGtU32 1 2 0,  -- s_cmp_gt_u32 s1, s2
    Instr.sopc SopcOp.cmpGeU32 2 10 0,  -- s_cmp_ge_u32 s2, s10
    Instr.sopc SopcOp.cmpLtU32 1 255 4096,  -- s_cmp_lt_u32 s1, 0x1000
    Instr.sopc SopcOp.cmpLgU64 16 128 0,  -- s_cmp_lg_u64 s[16:17], 0
    Instr.vop1 Vop1Op.movB32 2 128 0,  -- v_mov_b32_e32 v2, 0
    Instr.vop1 Vop1Op.movB32 1 256 0,  -- v_mov_b32_e32 v1, v0
    Instr.vop1 Vop1Op.movB32 3 255 305419896,  -- v_mov_b32_e32 v3, 0x12345678
    Instr.vop1 Vop1Op.cvtF32U32 7 12 0,  -- v_cvt_f32_u32_e32 v7, s12
    Instr.vop1 Vop1Op.rcpF32 13 268 0,  -- v_rcp_f32_e32 v13, v12
    Instr.vop1 Vop1Op.rsqF32 12 265 0,  -- v_rsq_f32_e32 v12, v9
    Instr.vop1 Vop1Op.sqrtF32 1 258 0,  -- v_sqrt_f32_e32 v1, v2
    Instr.vop2 Vop2Op.cndmaskB32 9 265 12 0,  -- v_cndmask_b32_e32 v9, v9, v12, vcc_lo
    Instr.vop2 Vop2Op.xorB32 5 144 0 0,  -- v_xor_b32_e32 v5, 16, v0
    Instr.vop2 Vop2Op.andB32 1 255 0 1023,  -- v_and_b32_e32 v1, 0x3ff, v0
    Instr.vop2 Vop2Op.fmacF32 2 260 4 0,  -- v_fmac_f32_e32 v2, v4, v4
    Instr.vop2 Vop2Op.mulF32 12 255 9 1333788672,  -- v_mul_f32_e32 v12, 0x4f800000, v9
    Instr.vopc VopcOp.cmpGtF32 255 9 260046848,  -- v_cmp_gt_f32_e32 vcc_lo, 0xf800000, v9
    Instr.vopc VopcOp.cmpGtU32 12 1 0,  -- v_cmp_gt_u32_e32 vcc_lo, s12, v1
    Instr.vopc VopcOp.cmpClassF32 257 2 0,  -- v_cmp_class_f32_e32 vcc_lo, v1, v2
    Instr.vopc VopcOp.cmpxGtU32 12 1 0,  -- v_cmpx_gt_u32_e32 s12, v1
    Instr.vop3 Vop3Op.cmpxGtU32 126 0 0 0 12 257 0 0 0 0,  -- v_cmpx_gt_u32_e64 s12, v1
    Instr.vop3 Vop3Op.cmpClassF32 106 0 0 0 265 255 0 0 0 608,  -- v_cmp_class_f32_e64 vcc_lo, v9, 0x260
    Instr.vop3 Vop3Op.cmpGtU32 5 0 0 0 257 3 0 0 0 0,  -- v_cmp_gt_u32_e64 s5, v1, s3
    Instr.vop3 Vop3Op.cmpGtF32 4 2 0 0 257 258 0 0 1 0,  -- v_cmp_gt_f32_e64 s4, -v1, |v2|
    Instr.vop3 Vop3Op.divFmasF32 12 0 0 0 268 269 271 0 0 0,  -- v_div_fmas_f32 v12, v12, v13, v15
    Instr.vop3 Vop3Op.divFixupF32 8 0 0 0 268 263 258 0 0 0,  -- v_div_fixup_f32 v8, v12, v7, v2
    Instr.vop3 Vop3Op.fmaF32 15 0 0 0 268 269 242 0 1 0,  -- v_fma_f32 v15, -v12, v13, 1.0
    Instr.vop3 Vop3Op.fmaF32 1 0 0 0 258 255 259 0 0 1078530011,  -- v_fma_f32 v1, v2, 0x40490fdb, v3
    Instr.vop3sd Vop3sdOp.divScaleF32 12 124 0 263 263 258 0 0 0,  -- v_div_scale_f32 v12, null, v7, v7, v2
    Instr.vop3sd Vop3sdOp.divScaleF32 14 106 0 258 263 258 0 0 0,  -- v_div_scale_f32 v14, vcc_lo, v2, v7, v2
    Instr.vop3sd Vop3sdOp.divScaleF32 12 124 0 266 266 242 0 0 0,  -- v_div_scale_f32 v12, null, v10, v10, 1.0
    Instr.ds DsOp.bpermuteB32 0 0 5 2 0 6,  -- ds_bpermute_b32 v6, v5, v2
    Instr.ds DsOp.bpermuteB32 16 0 5 2 0 6,  -- ds_bpermute_b32 v6, v5, v2 offset:16
    Instr.vglobal GlobalOp.loadU16 5 6 0 6 0 0 0 0,  -- global_load_u16 v5, v6, s[6:7]
    Instr.vop3sd Vop3sdOp.divScaleF32 12 5 0 255 258 259 0 0 1069547520,  -- v_div_scale_f32 v12, s5, 0x3fc00000, v2, v3
    Instr.vop3sd Vop3sdOp.divScaleF32 12 5 0 257 255 259 0 0 1069547520,  -- v_div_scale_f32 v12, s5, v1, 0x3fc00000, v3
    Instr.vop3sd Vop3sdOp.divScaleF32 12 7 1 257 258 259 2 7 0,  -- v_div_scale_f32 v12, s7, -v1, -v2, -v3 clamp mul:4
    Instr.vop3sd Vop3sdOp.divScaleF32 12 106 1 257 258 259 3 0 0,  -- v_div_scale_f32 v12, vcc_lo, v1, v2, v3 clamp div:2
    Instr.ds DsOp.bpermuteB32 52 18 2 3 0 1  -- ds_bpermute_b32 v1, v2, v3 offset:4660
  ]

theorem oracle_corpus_wf : ∀ i ∈ oracleCorpus, i.WF := by decide

theorem oracle_corpus_words : assemble oracleCorpus =
    [0xBF800005, 0xBFC0003F, 0xBFC10001, 0xBFC70002, 0xBF920003, 0xBF910005, 0xBFB00000, 0xF40001C1, 0xF8000010, 0xF4002202, 0xF8FFFFF8, 0xF4004300, 0xF8000000, 0xF4008403, 0xF8000040, 0xF4006100, 0xF8000000, 0xF40001C1, 0x0A000004, 0xF4E001C1, 0xF8000000, 0x06020702, 0x09FE000A, 0x10080AF2, 0x300E10C0, 0x4A1214D0, 0x0602066A, 0xD6138505, 0x2C0E0501, 0xD6130000, 0x1FFDE801, 0xD5030001, 0x70020702, 0xD5080106, 0x00020E03, 0xD5040008, 0x0001E109, 0xEE050004, 0x00000001, 0x00001002, 0xEE05407C, 0x0000000A, 0xFFFFFC02, 0xEE068006, 0x02000000, 0x0007FF03, 0xEE06C07C, 0x03000000, 0x00000000, 0xEE050004, 0x001C0001, 0x00000002, 0xBFA0FFFE, 0xBFA10003, 0xBFA20010, 0xBFA30001, 0xBFA40002, 0xBFA50007, 0xBFA60008, 0xBFC60000, 0xBE9A007E, 0xBEFE001A, 0xBE8500FF, 0x00000260, 0xBE8500C1, 0xBE83206A, 0x80161404, 0x82171505, 0x80818502, 0x84038203, 0x84948214, 0x8B01FF02, 0x000003FF, 0x8C010302, 0x96140C02, 0x96950C02, 0xBF06800C, 0xBF07800B, 0xBF080201, 0xBF090A02, 0xBF0AFF01, 0x00001000, 0xBF118010, 0x7E040280, 0x7E020300, 0x7E0602FF, 0x12345678, 0x7E0E0C0C, 0x7E1A550C, 0x7E185D09, 0x7E026702, 0x02121909, 0x3A0A0090, 0x360200FF, 0x000003FF, 0x56040904, 0x101812FF, 0x4F800000, 0x7C2812FF, 0x0F800000, 0x7C98020C, 0x7CFC0501, 0x7D98020C, 0xD4CC007E, 0x0002020C, 0xD47E006A, 0x0001FF09, 0x00000260, 0xD44C0005, 0x00000701, 0xD4140204, 0x20020501, 0xD637000C, 0x043E1B0C, 0xD6270008, 0x040A0F0C, 0xD613000F, 0x23CA1B0C, 0xD6130001, 0x040DFF02, 0x40490FDB, 0xD6FC7C0C, 0x040A0F07, 0xD6FC6A0E, 0x040A0F02, 0xD6FC7C0C, 0x03CA150A, 0xDACC0000, 0x06000205, 0xDACC0010, 0x06000205, 0xEE048006, 0x00000005, 0x00000006, 0xD6FC050C, 0x040E04FF, 0x3FC00000, 0xD6FC050C, 0x040DFF01, 0x3FC00000, 0xD6FC870C, 0xF40E0501, 0xD6FCEA0C, 0x1C0E0501, 0xDACC1234, 0x01000302] := by
  decide

-- Refusals: codes that need a further dword the subset does not read, reserved
-- codes, nonzero OPSEL/SVE, out-of-range scalar destinations, and a literal field
-- that disagrees with the operands.
example : ¬ (Instr.vop2 .addF32 1 254 3 0).WF := by decide
example : ¬ (Instr.vop3 .fmaF32 1 0 0 0 257 254 259 0 0 0).WF := by decide
example : ¬ (Instr.vop2 .addF32 1 233 3 0).WF := by decide
example : ¬ (Instr.vop3 .fmaF32 5 0 1 0 257 258 259 0 0 0).WF := by decide
example : ¬ (Instr.vglobal .loadB32 1 2 0 4 1 0 0 0).WF := by decide
example : ¬ (Instr.vop1 .movB32 1 256 7).WF := by decide
example : ¬ (Instr.vop2 .mulF32 1 255 3 4294967296).WF := by decide
example : ¬ (Instr.sop1 .movB32 128 1 0).WF := by decide
example : ¬ (Instr.sop2 .addCoU32 1 2 254 0).WF := by decide
example : ¬ (Instr.vop3sd .divScaleF32 12 128 0 263 263 258 0 0 0).WF := by decide
example : ¬ (Instr.ds .bpermuteB32 0 0 5 2 1 6).WF := by decide
example : (Instr.vop2 .mulF32 12 255 9 1333788672).WF := by decide

end Det.Gfx1201
