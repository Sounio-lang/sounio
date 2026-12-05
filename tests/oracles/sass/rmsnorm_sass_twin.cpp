// tests/oracles/sass/rmsnorm_sass_twin.cpp -- independent C++23 twin of the rmsnorm SASS lowering
// self-hosted/gpu/kir/kir0_sass.sio (Madaros). Both print the same program as encoder input
// (tests/oracles/sass/corpus.tsv grammar: "<arch>\t<FORM>\t<fields>"); the gate compares them.
//
//   rmsnorm_sass_twin emit <75|89>     the program for that arch
//   rmsnorm_sass_twin sim-div <a> <b>  run the emitted div routine on one pair (hex bits)
//   rmsnorm_sass_twin sim-sqrt <a>     run the emitted sqrt routine on one input
//   rmsnorm_sass_twin check[-full] [n] MEASUREMENT: the emitted div/sqrt routines, executed by
//                                      the small interpreter below, against (1) a transliteration
//                                      of Det/Binary32DivSqrt.lean (`div`, `sqrt`, afterRounding)
//                                      and (2) x86 divss/sqrtss under FTZ|DAZ, on edge cases plus
//                                      n pseudo-random pairs; with check-full also the reference
//                                      against x86 on all 2^32 sqrt inputs.
//
// The interpreter gives the meaning the lowering intends for each form; it is not evidence about
// the silicon (that is the job of the silicon run). Its value is to catch algorithm and
// register-allocation mistakes before anything is launched.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <xmmintrin.h>
#include <pmmintrin.h>

// ------------------------------------------------------------------ control words
// Every control value comes from this closed set; each was observed in ptxas 12.9 output
// (tests/oracles/sass/ctrl_allowlist.txt). Layout (bits of the 23-bit field): stall[0:3]
// yield[4] write-barrier[5:7] read-barrier[8:10] wait-mask[11:16] reuse[17:20].
enum Ctl : unsigned {
  C_ALU = 0x7ed,    // stall 13, no barrier: every fixed-latency op (covers the predicate latency)
  C_VAR = 0x033,    // stall 3, yield, write barrier 1, read barrier 0: LDG, S2R, SHFL, I2F (sm_75)
  C_STG = 0x0f2,    // stall 2, yield, read barrier 0: STG
  C_DRAIN = 0x1ff2, // stall 2, yield, wait on barriers 0 and 1: NOP after every C_VAR / C_STG
  C_BR = 0x7f5,     // stall 5, yield: BRA, EXIT
};

struct Ins { std::string form; std::vector<long long> f; std::string label_ref; };
static int ARCH = 89;
static std::vector<Ins> P;
static std::vector<std::pair<std::string, int>> LABELS;

static const int PT = 7, RZ = 255;
// guard: g (0..7), gn
static void E(const char* form, std::vector<long long> f) { P.push_back({form, f, ""}); }
static void label(const std::string& n) { LABELS.push_back({n, (int)P.size()}); }

// helpers, all unguarded unless noted; G = {g, gn}
struct G { int g = PT, n = 0; };
static G al;
static G on(int p) { return G{p, 0}; }
static G off(int p) { return G{p, 1}; }

static void alu3(const char* fm, G g, int d, int a, int b) { E(fm, {g.g, g.n, d, a, b, C_ALU}); }
static void iadd3(G g, int d, int a, int b, int c) { E("IADD3_RRR", {g.g, g.n, d, a, b, c, C_ALU}); }
static void isub(G g, int d, int a, int c) { E("IADD3_RRR_NC", {g.g, g.n, d, a, RZ, c, C_ALU}); } // a - c
static void addi(G g, int d, int a, long long i) { E("IADD3_RIR", {g.g, g.n, d, a, i & 0xffffffffLL, RZ, C_ALU}); }
static void lop_i(G g, int d, int a, long long i, int lut) { E("LOP3_RIR", {g.g, g.n, d, a, i & 0xffffffffLL, RZ, lut, C_ALU}); }
static void lop_r(G g, int d, int a, int b, int lut) { E("LOP3_RRR", {g.g, g.n, d, a, b, RZ, lut, C_ALU}); }
static void shr(G g, int d, int a, int s) { E("SHF_R_U32_HI", {g.g, g.n, d, RZ, s, a, C_ALU}); }
static void shl(G g, int d, int a, int s) { E("IMAD_SHL_U32", {g.g, g.n, d, a, 1LL << s, C_ALU}); }
static void geu_r(G g, int p, int a, int b) { E("ISETP_GE_U32_RR", {g.g, g.n, p, a, b, C_ALU}); }
static void geu_i(G g, int p, int a, long long i) { E("ISETP_GE_U32_RI", {g.g, g.n, p, a, i & 0xffffffffLL, C_ALU}); }
// SEL d = (P xor pn) ? a : b
static void sel_r(G g, int d, int a, int b, int p, int pn) { E("SEL_RRR", {g.g, g.n, d, a, b, p, pn, C_ALU}); }
static void sel_i(G g, int d, int a, long long i, int p, int pn) { E("SEL_RIR", {g.g, g.n, d, a, i & 0xffffffffLL, p, pn, C_ALU}); }
static void movi(G g, int d, long long i) { E("MOV_I", {g.g, g.n, d, i & 0xffffffffLL, C_ALU}); }
static void movr(G g, int d, int c) { E("MOV_R", {g.g, g.n, d, c, C_ALU}); }
static void movk(G g, int d, int k) { E("MOVK", {g.g, g.n, d, k, C_ALU}); }
static void drain() { E("NOP", {PT, 0, C_DRAIN}); }

// ------------------------------------------------------------------ div / sqrt (Det/Binary32DivSqrt.lean)
static const long long NAN_BITS = 0x7fc00000;

// rne of M at k in {k0, k0+1}, selected by predicate pk (true -> k0+1); writes q to Q.
// up iff low + (q & 1) >= 2^(k-1) + 1. Uses temps t0..t3, predicate pt.
static void rne2(int Q, int M, int k0, int pk, int t0, int t1, int t2, int t3, int pt) {
  for (int v = 0; v < 2; ++v) {
    int k = k0 + v, q = v ? t2 : t0, low = v ? t3 : t1;
    shr(al, q, M, k);
    lop_i(al, low, M, (1LL << k) - 1, 0xc0);
    lop_i(al, Q, q, 1, 0xc0);              // Q used as scratch: q & 1
    iadd3(al, low, low, Q, RZ);
    geu_i(al, pt, low, (1LL << (k - 1)) + 1);
    addi(on(pt), q, q, 1);
  }
  sel_r(al, Q, t2, t0, pk, 0);
}

// r[] = 24 scratch registers starting at base; predicates p0..p2 scratch.
static void emit_div(int D, int A, int B, int base) {
  int X = base, Y = base + 1, S = base + 2, EX = base + 3, EY = base + 4, MX = base + 5, MY = base + 6,
      R = base + 7, Q = base + 8, M = base + 9, BE = base + 10, T = base + 11, INF = base + 12,
      t0 = base + 13, t1 = base + 14, t2 = base + 15, t3 = base + 16, RES = base + 17;
  int p0 = 4, p1 = 5;
  lop_i(al, X, A, 0x7fffffff, 0xc0);
  lop_i(al, Y, B, 0x7fffffff, 0xc0);
  lop_r(al, T, A, B, 0x3c);
  lop_i(al, S, T, 0x80000000LL, 0xc0);
  geu_i(al, p0, X, 0x800000); sel_i(al, X, X, 0, p0, 0);   // DAZ
  geu_i(al, p0, Y, 0x800000); sel_i(al, Y, Y, 0, p0, 0);
  shr(al, EX, X, 23);
  shr(al, EY, Y, 23);
  lop_i(al, MX, X, 0x7fffff, 0xc0); lop_i(al, MX, MX, 0x800000, 0xfc);
  lop_i(al, MY, Y, 0x7fffff, 0xc0); lop_i(al, MY, MY, 0x800000, 0xfc);
  // q = floor(MX*2^26 / MY), restoring, bits 26..0; R = remainder
  movr(al, R, MX);
  movi(al, Q, 0);
  for (int bit = 26; bit >= 0; --bit) {
    geu_r(al, p0, R, MY);
    isub(on(p0), R, R, MY);
    lop_i(on(p0), Q, Q, 1LL << bit, 0xfc);
    if (bit > 0) iadd3(al, R, R, R, RZ);
  }
  geu_i(al, p0, R, 1);                     // sticky: remainder != 0
  iadd3(al, M, Q, Q, RZ);
  addi(on(p0), M, M, 1);                   // M = divSig in [2^26, 2^28)
  geu_i(al, p1, M, 1LL << 27);             // k = 4 if M >= 2^27 else 3
  rne2(Q, M, 3, p1, t0, t1, t2, t3, p0);
  // be + 256 = EX - EY - 27 + 150 + 256 + k  (k = 3 + p1)
  E("IADD3_RIR_NC", {PT, 0, BE, EX, 382, EY, C_ALU});
  addi(on(p1), BE, BE, 1);
  geu_i(al, p0, Q, 1LL << 24);             // rne carried to 2^24
  movi(on(p0), Q, 0x800000);
  addi(on(p0), BE, BE, 1);
  // pack: frac + ((be) << 23) + sign
  lop_i(al, t0, Q, 0x7fffff, 0xc0);
  addi(al, t1, BE, -256);
  shl(al, t1, t1, 23);
  iadd3(al, RES, t0, t1, S);
  lop_i(al, INF, S, 0x7f800000, 0xfc);
  geu_i(al, p0, BE, 511); sel_r(al, RES, INF, RES, p0, 0);  // overflow -> inf
  geu_i(al, p0, BE, 257); sel_r(al, RES, RES, S, p0, 0);    // be <= 0 -> zero (FTZ after rounding)
  // special operands, lowest Lean match priority first
  geu_i(al, p0, Y, 0x800000); sel_r(al, RES, RES, INF, p0, 0);         // fin|inf / zero: inf   (inf/zero too)
  geu_i(al, p0, X, 0x800000); sel_r(al, RES, RES, S, p0, 0);           // zero / x: zero
  geu_i(al, p0, Y, 0x7f800000); sel_r(al, RES, S, RES, p0, 0);         // x / inf: zero
  geu_i(al, p0, X, 0x7f800000); sel_r(al, RES, INF, RES, p0, 0);       // inf / x: inf
  lop_r(al, T, X, Y, 0xfc);
  geu_i(al, p0, T, 0x800000); sel_i(al, RES, RES, NAN_BITS, p0, 0);    // zero / zero: NaN
  lop_r(al, T, X, Y, 0xc0);
  geu_i(al, p0, T, 0x7f800000); sel_i(al, RES, RES, NAN_BITS, p0, 1);  // inf / inf: NaN
  geu_i(al, p0, Y, 0x7f800001); sel_i(al, RES, RES, NAN_BITS, p0, 1);  // NaN operand
  geu_i(al, p0, X, 0x7f800001); sel_i(al, RES, RES, NAN_BITS, p0, 1);
  movr(al, D, RES);
}

static void emit_sqrt(int D, int A, int base) {
  int X = base, S = base + 1, E_ = base + 2, M = base + 3, ODD = base + 4, MP = base + 5, B = base + 6,
      R = base + 7, ROOT = base + 8, T = base + 9, U = base + 10, MS = base + 11, Q = base + 12, BE = base + 13,
      t0 = base + 14, t1 = base + 15, t2 = base + 16, t3 = base + 17, RES = base + 18;
  int p0 = 4, p1 = 5;
  lop_i(al, X, A, 0x7fffffff, 0xc0);
  lop_i(al, S, A, 0x80000000LL, 0xc0);
  geu_i(al, p0, X, 0x800000); sel_i(al, X, X, 0, p0, 0);   // DAZ
  shr(al, E_, X, 23);
  lop_i(al, M, X, 0x7fffff, 0xc0); lop_i(al, M, M, 0x800000, 0xfc);
  lop_i(al, ODD, E_, 1, 0xc0);
  iadd3(al, T, M, M, RZ);
  geu_i(al, p0, ODD, 1); sel_r(al, MP, T, M, p0, 0);     // m' = 2m when the exponent is odd
  E("IADD3_RRR_NC", {PT, 0, B, E_, RZ, ODD, C_ALU});
  shr(al, B, B, 1);                                       // B = (E - odd) / 2
  // isqrt(MP * 2^26) by bit pairs: 13 pairs from MP (bits 25..0), then 13 zero pairs
  movi(al, R, 0);
  movi(al, ROOT, 0);
  for (int i = 0; i < 26; ++i) {
    shl(al, R, R, 2);
    if (i < 13) {
      shr(al, T, MP, 24 - 2 * i);
      lop_i(al, T, T, 3, 0xc0);
      iadd3(al, R, R, T, RZ);
    }
    shl(al, U, ROOT, 2);
    addi(al, U, U, 1);
    geu_r(al, p0, R, U);
    isub(on(p0), R, R, U);
    iadd3(al, ROOT, ROOT, ROOT, RZ);
    addi(on(p0), ROOT, ROOT, 1);
  }
  geu_i(al, p0, R, 1);                     // sticky: not a perfect square
  iadd3(al, MS, ROOT, ROOT, RZ);
  addi(on(p0), MS, MS, 1);                 // sqrtSig in [2^25, 2^27)
  geu_i(al, p1, MS, 1LL << 26);            // k = 3 if MS >= 2^26 else 2
  rne2(Q, MS, 2, p1, t0, t1, t2, t3, p0);
  addi(al, BE, B, 319);                    // be + 256 = B - 75 - 14 + 150 + 256 + k, k = 2 + p1
  addi(on(p1), BE, BE, 1);
  geu_i(al, p0, Q, 1LL << 24);
  movi(on(p0), Q, 0x800000);
  addi(on(p0), BE, BE, 1);
  lop_i(al, t0, Q, 0x7fffff, 0xc0);
  addi(al, t1, BE, -256);
  shl(al, t1, t1, 23);
  iadd3(al, RES, t0, t1, RZ);
  geu_i(al, p0, BE, 511); movi(on(p0), RES, 0x7f800000);
  geu_i(al, p0, BE, 257); movi(off(p0), RES, 0);
  geu_i(al, p0, X, 0x7f800000); movi(on(p0), RES, 0x7f800000);      // +inf (and NaN, fixed below)
  geu_i(al, p0, A, 0x80000000LL); movi(on(p0), RES, NAN_BITS);       // any negative: NaN
  geu_i(al, p0, X, 0x800000); sel_r(al, RES, RES, S, p0, 0);         // zero (DAZ'd): signed zero
  geu_i(al, p0, X, 0x7f800001); movi(on(p0), RES, NAN_BITS);        // NaN
  movr(al, D, RES);
}

// ------------------------------------------------------------------ the kernel
// Constant bank 0, parameters from 0x160 (word index k = byte / 4):
//   x 0x58  w 0x5a  out 0x5c  ng 0x5e  dim 0x60  eps 0x62  wfmt 0x64
static void ldg(G g, int d, int a, bool u16) {
  const char* f = ARCH == 89 ? (u16 ? "LDG_E_U16" : "LDG_E") : (u16 ? "LDG_E_U16_SYS" : "LDG_E_SYS");
  E(f, {g.g, g.n, d, a, 0, C_VAR});
  drain();
}
static void stg(G g, int a, int b) {
  E(ARCH == 89 ? "STG_E" : "STG_E_SYS", {g.g, g.n, a, b, 0, C_STG});
  drain();
}
static void exit_if(G g) { E("EXIT", {g.g, g.n, PT, 0, C_BR}); }
static void bra(G g, const std::string& l) { P.push_back({"BRA", {g.g, g.n, 0, PT, 0, C_BR}, l}); }

static void emit_kernel() {
  P.clear(); LABELS.clear();
  enum { NGHI = 2, DIMHI = 3, DIM = 4, ROW = 5, NG = 6, TID = 7, DIM4 = 8, B0 = 10, B1 = 11,
         XR = 12, OR_ = 14, WB = 16, TRIP = 18, FOUR = 19, TWO = 20, ACC = 21, IDX = 22, J = 23,
         AD = 24, XV = 26, SH = 27, FD = 28, MEAN = 29, VAR = 30, RT = 31, INV = 32, OPA = 33,
         OPB = 34, WF = 35, WF1 = 36, WV = 37, T_ = 38, Y = 39, SCR = 40 };
  if (ARCH == 89) E("ULDC64", {PT, 0, 4, 0x46, C_ALU});   // UR4 = global memory descriptor c[0x0][0x118]
  movk(al, NGHI, 0x5f);  geu_i(al, 0, NGHI, 1);  exit_if(on(0));        // requires ng < 2^32
  movk(al, DIMHI, 0x61); geu_i(al, 0, DIMHI, 1); exit_if(on(0));        // requires dim < 2^30
  movk(al, DIM, 0x60);   geu_i(al, 0, DIM, 0x40000000); exit_if(on(0));
  E("S2R", {PT, 0, ROW, 0x25, C_VAR}); drain();                          // row = ctaid.x
  movk(al, NG, 0x5e);    geu_r(al, 0, ROW, NG); exit_if(on(0));          // grid row < ng
  geu_i(al, 0, DIM, 1);  exit_if(off(0));                                // guard dim != 0
  E("S2R", {PT, 0, TID, 0x21, C_VAR}); drain();                          // lane = tid.x
  shl(al, DIM4, DIM, 2);
  movk(al, B0, 0x58); movk(al, B1, 0x59);
  E("IMAD_WIDE_U32_RRR", {PT, 0, XR, ROW, DIM4, B0, C_ALU});            // x row = x + row*dim*4
  movk(al, B0, 0x5c); movk(al, B1, 0x5d);
  E("IMAD_WIDE_U32_RRR", {PT, 0, OR_, ROW, DIM4, B0, C_ALU});           // out row
  movk(al, WB, 0x5a); movk(al, WB + 1, 0x5b);                           // w
  addi(al, TRIP, DIM, 31); shr(al, TRIP, TRIP, 5);                      // uniform trip count ceil(dim/32)
  movi(al, FOUR, 4); movi(al, TWO, 2);
  // reduction: acc = +0; for i = lane, lane+32, ... < dim: acc = fma(x[i], x[i], acc)
  movi(al, ACC, 0); movr(al, IDX, TID); movi(al, J, 0);
  label("red");
  geu_r(al, 1, IDX, DIM);
  E("IMAD_WIDE_U32_RRR", {PT, 0, AD, IDX, FOUR, XR, C_ALU});
  ldg(off(1), XV, AD, false);
  E("FFMA_FTZ_RRRR", {1, 1, ACC, XV, XV, ACC, C_ALU});
  addi(al, IDX, IDX, 32); addi(al, J, J, 1);
  geu_r(al, 2, J, TRIP); bra(off(2), "red");
  // butterfly 16 8 4 2 1
  for (int s = 16; s >= 1; s /= 2) {
    E("SHFL_BFLY", {PT, 0, SH, ACC, s, C_VAR}); drain();
    alu3("FADD_FTZ_RRR", al, ACC, ACC, SH);
  }
  if (ARCH == 89) E("I2FP_F32_U32", {PT, 0, FD, DIM, C_ALU});
  else { E("I2F_U32", {PT, 0, FD, DIM, C_VAR}); drain(); }
  emit_div(MEAN, ACC, FD, SCR);
  movk(al, OPB, 0x62);                                                   // eps (:lo32)
  alu3("FADD_FTZ_RRR", al, VAR, MEAN, OPB);
  emit_sqrt(RT, VAR, SCR);
  movi(al, OPA, 0x3f800000);
  emit_div(INV, OPA, RT, SCR);
  // map: out[i] = (x[i] * inv) * w[i], NaN canonical before the store
  movk(al, WF, 0x64); movk(al, WF1, 0x65); lop_r(al, WF, WF, WF1, 0xfc);
  for (int m = 0; m < 2; ++m) {
    if (m == 0) { geu_i(al, 0, WF, 1); bra(on(0), "map1"); } else label("map1");
    movr(al, IDX, TID); movi(al, J, 0);
    label(m ? "m1" : "m0");
    geu_r(al, 1, IDX, DIM);
    E("IMAD_WIDE_U32_RRR", {PT, 0, AD, IDX, FOUR, XR, C_ALU});
    ldg(off(1), XV, AD, false);
    E("IMAD_WIDE_U32_RRR", {PT, 0, AD, IDX, m ? TWO : FOUR, WB, C_ALU});
    ldg(off(1), WV, AD, m == 1);
    if (m == 1) shl(off(1), WV, WV, 16);                                // bf16 -> f32
    alu3("FMUL_FTZ_RRR", off(1), T_, XV, INV);
    alu3("FMUL_FTZ_RRR", off(1), Y, T_, WV);
    E("FSETP_NAN", {PT, 0, 3, Y, Y, C_ALU});
    sel_i(al, Y, Y, NAN_BITS, 3, 1);
    E("IMAD_WIDE_U32_RRR", {PT, 0, AD, IDX, FOUR, OR_, C_ALU});
    stg(off(1), AD, Y);
    addi(al, IDX, IDX, 32); addi(al, J, J, 1);
    geu_r(al, 2, J, TRIP); bra(off(2), m ? "m1" : "m0");
    exit_if(al);
  }
}

static void print_program() {
  for (size_t i = 0; i < P.size(); ++i) {
    auto ins = P[i];
    if (!ins.label_ref.empty()) {
      int tgt = -1;
      for (auto& l : LABELS) if (l.first == ins.label_ref) tgt = l.second;
      if (tgt < 0) { std::fprintf(stderr, "unknown label %s\n", ins.label_ref.c_str()); std::exit(1); }
      ins.f[2] = (long long)(tgt - (long long)(i + 1)) * 16;
    }
    std::printf("%d\t%s\t", ARCH, ins.form.c_str());
    for (size_t k = 0; k < ins.f.size(); ++k) {
      long long v = ins.f[k];
      if (k) std::printf(" ");
      if (v < 0) std::printf("%lld", v);
      else if (v > 9) std::printf("0x%llx", v);
      else std::printf("%lld", v);
    }
    std::printf("\n");
  }
}

// ------------------------------------------------------------------ MEASUREMENT: interpreter
struct St { uint32_t r[256]; bool p[8]; };
static bool guard(const St& s, long long g, long long gn) { bool v = g == PT ? true : s.p[g]; return gn ? !v : v; }
static uint32_t R(const St& s, long long i) { return i == RZ ? 0u : s.r[i]; }
static void W(St& s, long long i, uint32_t v) { if (i != RZ) s.r[i] = v; }
static void run(St& s, size_t from, size_t to) {
  for (size_t pc = from; pc < to; ++pc) {
    const Ins& in = P[pc]; const auto& f = in.f;
    if (!guard(s, f[0], f[1])) continue;
    const std::string& m = in.form;
    if (m == "IADD3_RRR") W(s, f[2], R(s, f[3]) + R(s, f[4]) + R(s, f[5]));
    else if (m == "IADD3_RRR_NC") W(s, f[2], R(s, f[3]) + R(s, f[4]) - R(s, f[5]));
    else if (m == "IADD3_RIR") W(s, f[2], R(s, f[3]) + uint32_t(f[4]) + R(s, f[5]));
    else if (m == "IADD3_RIR_NC") W(s, f[2], R(s, f[3]) + uint32_t(f[4]) - R(s, f[5]));
    else if (m == "LOP3_RIR" || m == "LOP3_RRR") {
      uint32_t a = R(s, f[3]), b = m == "LOP3_RIR" ? uint32_t(f[4]) : R(s, f[4]), c = R(s, f[5]), lut = uint32_t(f[6]), o = 0;
      for (int i = 0; i < 32; ++i) { int idx = ((a >> i) & 1) * 4 + ((b >> i) & 1) * 2 + ((c >> i) & 1); o |= ((lut >> idx) & 1u) << i; }
      W(s, f[2], o);
    } else if (m == "SHF_R_U32_HI") W(s, f[2], uint32_t((((uint64_t)R(s, f[5]) << 32) | R(s, f[3])) >> (f[4] + 32)));
    else if (m == "IMAD_SHL_U32") W(s, f[2], R(s, f[3]) * uint32_t(f[4]));
    else if (m == "ISETP_GE_U32_RR") s.p[f[2]] = R(s, f[3]) >= R(s, f[4]);
    else if (m == "ISETP_GE_U32_RI") s.p[f[2]] = R(s, f[3]) >= uint32_t(f[4]);
    else if (m == "SEL_RRR") W(s, f[2], (s.p[f[5]] != (f[6] != 0)) ? R(s, f[3]) : R(s, f[4]));
    else if (m == "SEL_RIR") W(s, f[2], (s.p[f[5]] != (f[6] != 0)) ? R(s, f[3]) : uint32_t(f[4]));
    else if (m == "MOV_I") W(s, f[2], uint32_t(f[3]));
    else if (m == "MOV_R") W(s, f[2], R(s, f[3]));
    else { std::fprintf(stderr, "interpreter: no semantics for %s\n", m.c_str()); std::exit(3); }
  }
}

// routine boundaries in a standalone program
static size_t DIV_LO, DIV_HI, SQRT_LO, SQRT_HI;
static void build_routines() {
  P.clear(); LABELS.clear();
  DIV_LO = P.size(); emit_div(3, 1, 2, 40); DIV_HI = P.size();
  SQRT_LO = P.size(); emit_sqrt(3, 1, 40); SQRT_HI = P.size();
}
static uint32_t sim_div(uint32_t a, uint32_t b) { St s{}; s.r[1] = a; s.r[2] = b; run(s, DIV_LO, DIV_HI); return s.r[3]; }
static uint32_t sim_sqrt(uint32_t a) { St s{}; s.r[1] = a; run(s, SQRT_LO, SQRT_HI); return s.r[3]; }

// transliteration of Det/Binary32.lean roundFin (afterRounding) and Det/Binary32DivSqrt.lean
static uint64_t rne(uint64_t M, int k) {
  uint64_t P2 = 1ull << k, q = M >> k, r = M & (P2 - 1);
  if (2 * r > P2) return q + 1;
  if (2 * r < P2) return q;
  return (q % 2 == 0) ? q : q + 1;
}
static uint32_t finish(bool neg, uint64_t q, long long e2) {
  long long be = e2 + 150;
  uint32_t s = neg ? 0x80000000u : 0;
  if (be >= 255) return s | 0x7f800000u;
  if (be <= 0) return s;
  return s | (uint32_t(be) << 23) | uint32_t(q - 8388608);
}
static uint32_t roundFin(bool neg, uint64_t M, long long E) {
  int n = 64 - __builtin_clzll(M);
  if (n <= 24) return finish(neg, M << (24 - n), E - (24 - n));
  int k = n - 24; uint64_t q = rne(M, k);
  if (q == 16777216) return finish(neg, 8388608, E + k + 1);
  return finish(neg, q, E + k);
}
enum Cls { NAN_, INF_, ZERO_, FIN_ };
static Cls cls(uint32_t x, bool& neg, uint64_t& m, long long& e) {
  neg = x >> 31; uint32_t be = (x >> 23) & 255, f = x & 0x7fffff;
  if (be == 255) return f ? NAN_ : INF_;
  if (be == 0) return ZERO_;
  m = f + 8388608; e = (long long)be - 150; return FIN_;
}
static uint32_t ref_div(uint32_t a, uint32_t b) {
  bool p, q; uint64_t ma = 0, mb = 0; long long ea = 0, eb = 0;
  Cls ca = cls(a, p, ma, ea), cb = cls(b, q, mb, eb);
  bool s = p != q; uint32_t S = s ? 0x80000000u : 0;
  if (ca == NAN_ || cb == NAN_) return 0x7fc00000;
  if (ca == INF_ && cb == INF_) return 0x7fc00000;
  if (ca == ZERO_ && cb == ZERO_) return 0x7fc00000;
  if (ca == INF_) return S | 0x7f800000;
  if (cb == INF_) return S;
  if (ca == ZERO_) return S;
  if (cb == ZERO_) return S | 0x7f800000;
  unsigned __int128 N = (unsigned __int128)ma << 26;
  uint64_t qq = uint64_t(N / mb), rr = uint64_t(N % mb);
  return roundFin(s, 2 * qq + (rr ? 1 : 0), ea - eb - 27);
}
static uint64_t isqrt(uint64_t n) { uint64_t r = (uint64_t)__builtin_sqrtl((long double)n); while (r * r > n) --r; while ((r + 1) * (r + 1) <= n) ++r; return r; }
static uint32_t ref_sqrt(uint32_t a) {
  bool p; uint64_t m = 0; long long e = 0;
  Cls c = cls(a, p, m, e);
  if (c == NAN_) return 0x7fc00000;
  if (c == INF_) return p ? 0x7fc00000 : 0x7f800000;
  if (c == ZERO_) return p ? 0x80000000u : 0;
  if (p) return 0x7fc00000;
  auto sig = [](uint64_t mm) { uint64_t N = mm << 26, r = isqrt(N); return 2 * r + (r * r == N ? 0 : 1); };
  long long ee = ((e % 2) + 2) % 2;
  if (ee == 0) return roundFin(false, sig(m), e / 2 - 14);
  return roundFin(false, sig(2 * m), (e - 1) / 2 - 14);
}
// x86 under FTZ|DAZ; NaN results compared after canonicalisation (det@0 canonicalises at observation)
static uint32_t canon(uint32_t x) { return ((x & 0x7f800000) == 0x7f800000 && (x & 0x7fffff)) ? 0x7fc00000u : x; }
static uint32_t hw_div(uint32_t a, uint32_t b) { float fa, fb; std::memcpy(&fa, &a, 4); std::memcpy(&fb, &b, 4);
  __m128 r = _mm_div_ss(_mm_set_ss(fa), _mm_set_ss(fb)); float o = _mm_cvtss_f32(r); uint32_t u; std::memcpy(&u, &o, 4); return canon(u); }
static uint32_t hw_sqrt(uint32_t a) { float fa; std::memcpy(&fa, &a, 4);
  __m128 r = _mm_sqrt_ss(_mm_set_ss(fa)); float o = _mm_cvtss_f32(r); uint32_t u; std::memcpy(&u, &o, 4); return canon(u); }

static uint64_t rng = 0x9e3779b97f4a7c15ull;
static uint32_t nxt() { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return uint32_t(rng >> 11); }
static uint32_t pick() {
  static const uint32_t edge[] = {0, 0x80000000u, 1, 0x807fffffu, 0x00800000u, 0x80800000u, 0x7f7fffffu, 0xff7fffffu,
    0x7f800000u, 0xff800000u, 0x7fc00000u, 0x7f800001u, 0xffffffffu, 0x3f800000u, 0x3f7fffffu, 0x3f800001u, 0x40000000u,
    0x00ffffffu, 0x01000000u, 0x7effffffu, 0x34000000u, 0x4b000000u, 0x3fffffffu};
  uint32_t k = nxt();
  if (k % 8 == 0) return edge[nxt() % (sizeof edge / sizeof edge[0])];
  if (k % 8 == 1) return (nxt() & 0x807fffffu) | (((nxt() % 6) < 3 ? (nxt() % 4) : 250 + nxt() % 5) << 23); // near the exponent ends
  return nxt() ^ (nxt() << 21);
}

int main(int argc, char** argv) {
  _mm_setcsr(_mm_getcsr() | 0x8040);  // FTZ | DAZ
  std::string mode = argc > 1 ? argv[1] : "";
  if (mode == "emit" && argc == 3) {
    ARCH = std::atoi(argv[2]);
    if (ARCH != 75 && ARCH != 89) return 2;
    emit_kernel(); print_program(); return 0;
  }
  build_routines();
  if (mode == "sim-div" && argc == 4) { std::printf("%08x\n", sim_div(std::strtoul(argv[2], 0, 16), std::strtoul(argv[3], 0, 16))); return 0; }
  if (mode == "sim-sqrt" && argc == 3) { std::printf("%08x\n", sim_sqrt(std::strtoul(argv[2], 0, 16))); return 0; }
  if (mode == "check" || mode == "check-full") {
    long n = argc > 2 ? std::atol(argv[2]) : 1000000;
    bool full = mode == "check-full";
    long bad_sim = 0, bad_hw = 0;
    for (long i = 0; i < n; ++i) {
      uint32_t a = pick(), b = pick();
      uint32_t r = ref_div(a, b), si = sim_div(a, b), hw = hw_div(a, b);
      if (si != r && bad_sim++ < 5) std::printf("div sim %08x/%08x: sim %08x ref %08x\n", a, b, si, r);
      if (hw != r && bad_hw++ < 5) std::printf("div hw  %08x/%08x: hw %08x ref %08x\n", a, b, hw, r);
      uint32_t rs = ref_sqrt(a), ss = sim_sqrt(a), hs = hw_sqrt(a);
      if (ss != rs && bad_sim++ < 10) std::printf("sqrt sim %08x: sim %08x ref %08x\n", a, ss, rs);
      if (hs != rs && bad_hw++ < 10) std::printf("sqrt hw  %08x: hw %08x ref %08x\n", a, hs, rs);
    }
    long bad_sq = 0;
    for (uint64_t a = 0; full && a < (1ull << 32); ++a) {
      uint32_t r = ref_sqrt(uint32_t(a)), h = hw_sqrt(uint32_t(a));
      if (r != h && bad_sq++ < 5) std::printf("sqrt all %08x: hw %08x ref %08x\n", uint32_t(a), h, r);
    }
    std::printf("check: %ld pairs; interpreter vs Lean reference mismatches %ld; x86 vs reference mismatches %ld;"
                " %s x86 vs reference mismatches %ld\n", n, bad_sim, bad_hw, full ? "all 2^32 sqrt inputs," : "(full sqrt sweep skipped: check-full),", bad_sq);
    std::printf("routines: div %zu instructions, sqrt %zu instructions\n", DIV_HI - DIV_LO, SQRT_HI - SQRT_LO);
    return (bad_sim || bad_hw || bad_sq) ? 1 : 0;
  }
  std::fprintf(stderr, "usage: rmsnorm_sass_twin emit <75|89> | check [n] | sim-div a b | sim-sqrt a\n");
  return 2;
}
