// tests/oracles/sass/measure.cpp -- MEASUREMENT ONLY (needs NVIDIA nvdisasm, never run in CI's build chain).
// `measure gen` writes the encoder corpus (deterministic LCG) to stdout.
// `measure render <arch>` reads the corpus and prints, for each line of that arch, the
// instruction text the fields are meant to denote, in nvdisasm's raw-mode syntax (address
// = 16 * index within that arch, as nvdisasm numbers a raw stream).
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
static uint64_t st = 0x5eed2026120400ull;
static uint64_t rnd() { st = st * 6364136223846793005ull + 1442695040888963407ull; return st >> 33; }
static int reg() { int r = rnd() % 40; return r == 39 ? 255 : r; }
static std::string R(long v) { return v == 255 ? "RZ" : "R" + std::to_string(v); }
static std::string hx(unsigned long long v) { char b[32]; std::snprintf(b, sizeof b, "0x%llx", v); return b; }
static std::string shx(long long v) { return v < 0 ? "-" + hx((unsigned long long)(-v)) : hx(v); }
static std::string s32(unsigned long long v) { return v >= 0x80000000ull ? shx((long long)v - 0x100000000ll) : hx(v); }
static std::string P(long p, long n) { return std::string(n ? "!" : "") + (p == 7 ? "PT" : "P" + std::to_string(p)); }
int main(int argc, char** argv) {
  std::string mode = argc > 1 ? argv[1] : "";
  const unsigned ctrl_alu = 0x7f1, ctrl_bra = 0x7f5, ctrl_ld = 0x711 /* stall 1, wbar 0 */, ctrl_st = 0xf2;
  if (mode == "gen") {
    const char* forms[] = {"FADD_FTZ_RRR","FMUL_FTZ_RRR","FFMA_FTZ_RRRR","IADD3_RIR","LOP3_RIR",
      "ISETP_GE_U32_RR","ISETP_GE_U32_RI","ISETP_GE_U32_RK","SEL_RRR","SEL_RIR","SHF_R_U32_HI",
      "MOV_I","MOVK","S2R","SHFL_BFLY","BRA","EXIT","NOP","ULDC64","LDG_E","STG_E","LDG_E_SYS","STG_E_SYS_UR"};
    std::printf("# corpus for self-hosted/gpu/sass_encode.sio: <arch>\\t<FORM>\\t<fields in the form's order>\n");
    for (int arch : {75, 89}) for (auto f : forms) {
      std::string n = f;
      if ((n == "LDG_E" || n == "STG_E") && arch != 89) continue;
      if ((n == "LDG_E_SYS" || n == "STG_E_SYS_UR") && arch != 75) continue;
      for (int rep = 0; rep < 6; ++rep) {
        int g = rep == 0 ? 7 : rnd() % 8, gn = g == 7 ? 0 : rnd() % 2;
        std::ostringstream o; o << arch << "\t" << n << "\t" << g << " " << gn;
        auto I = [&]() { unsigned long long v = rnd() | (rnd() << 31); return v & 0xffffffffull; };
        if (n == "FADD_FTZ_RRR" || n == "FMUL_FTZ_RRR") o << " " << reg() << " " << reg() << " " << reg() << " " << hx(ctrl_alu);
        else if (n == "FFMA_FTZ_RRRR") o << " " << reg() << " " << reg() << " " << reg() << " " << reg() << " " << hx(ctrl_alu);
        else if (n == "IADD3_RIR" || n == "SHF_R_U32_HI") { unsigned long long i = n == "SHF_R_U32_HI" ? rnd() % 32 : I(); o << " " << reg() << " " << reg() << " " << hx(i) << " " << reg() << " " << hx(ctrl_alu); }
        else if (n == "LOP3_RIR") o << " " << reg() << " " << reg() << " " << hx(I()) << " " << reg() << " " << hx(rnd() % 256) << " " << hx(ctrl_alu);
        else if (n == "ISETP_GE_U32_RR") o << " " << rnd() % 7 << " " << reg() << " " << reg() << " " << hx(ctrl_alu);
        else if (n == "ISETP_GE_U32_RI") o << " " << rnd() % 7 << " " << reg() << " " << hx(I()) << " " << hx(ctrl_alu);
        else if (n == "ISETP_GE_U32_RK") o << " " << rnd() % 7 << " " << reg() << " " << hx(0x58 + rnd() % 16) << " " << hx(ctrl_alu);
        else if (n == "SEL_RRR") o << " " << reg() << " " << reg() << " " << reg() << " " << rnd() % 8 << " " << rnd() % 2 << " " << hx(ctrl_alu);
        else if (n == "SEL_RIR") o << " " << reg() << " " << reg() << " " << hx(I()) << " " << rnd() % 8 << " " << rnd() % 2 << " " << hx(ctrl_alu);
        else if (n == "MOV_I") o << " " << reg() << " " << hx(I()) << " " << hx(ctrl_alu);
        else if (n == "MOVK" ) o << " " << reg() << " " << hx(0x0a + rnd() % 0x60) << " " << hx(ctrl_alu);
        else if (n == "S2R") o << " " << reg() << " " << (rnd() % 2 ? "0x21" : "0x25") << " " << hx(ctrl_ld);
        else if (n == "SHFL_BFLY") o << " " << reg() << " " << reg() << " " << (1u << (rnd() % 5)) << " " << hx(ctrl_ld);
        else if (n == "BRA") { long long rel = (long long)(rnd() % 64) * 16 - 512; int pp = rnd() % 8; o << " " << shx(rel) << " " << pp << " " << (pp == 7 ? 0 : rnd() % 2) << " " << hx(ctrl_bra); }
        else if (n == "EXIT") { int pp = 7; o << " " << pp << " 0 " << hx(ctrl_bra); }
        else if (n == "NOP") o << " " << hx(ctrl_alu);
        else if (n == "ULDC64") o << " " << 2 * (rnd() % 30) << " " << hx(0x46 + rnd() % 24) << " " << hx(ctrl_alu);
        else if (n == "LDG_E" || n == "LDG_E_SYS") { long long off = ((long long)(rnd() % 4096) - 2048) * 4; o << " " << reg() % 254 << " " << 2 * (rnd() % 60) << " " << shx(off) << " " << hx(ctrl_ld); }
        else if (n == "STG_E" || n == "STG_E_SYS_UR") { long long off = ((long long)(rnd() % 4096) - 2048) * 4; o << " " << 2 * (rnd() % 60) << " " << reg() << " " << shx(off) << " " << hx(ctrl_st); }
        std::printf("%s\n", o.str().c_str());
      }
    }
    return 0;
  }
  if (mode == "render") {
    int want = std::stoi(argv[2]); std::string line; long idx = 0;
    while (std::getline(std::cin, line)) {
      if (line.empty() || line[0] == '#') continue;
      std::istringstream s(line); int arch; std::string n; s >> arch >> n; if (arch != want) continue;
      std::vector<long long> v; std::string t; while (s >> t) v.push_back(std::stoll(t, nullptr, 0));
      long long g = v[0], gn = v[1]; std::string pre = g == 7 && !gn ? "" : "@" + (n == "ULDC64" ? std::string(gn ? "!" : "") + (g == 7 ? "UPT" : "UP" + std::to_string(g)) : P(g, gn)) + " ";
      std::string a; auto& x = v;
      if (n == "FADD_FTZ_RRR") a = "FADD.FTZ " + R(x[2]) + ", " + R(x[3]) + ", " + R(x[4]);
      else if (n == "FMUL_FTZ_RRR") a = "FMUL.FTZ " + R(x[2]) + ", " + R(x[3]) + ", " + R(x[4]);
      else if (n == "FFMA_FTZ_RRRR") a = "FFMA.FTZ " + R(x[2]) + ", " + R(x[3]) + ", " + R(x[4]) + ", " + R(x[5]);
      else if (n == "IADD3_RIR") a = "IADD3 " + R(x[2]) + ", " + R(x[3]) + ", " + s32(x[4]) + ", " + R(x[5]);
      else if (n == "LOP3_RIR") a = "LOP3.LUT " + R(x[2]) + ", " + R(x[3]) + ", " + hx(x[4]) + ", " + R(x[5]) + ", " + hx(x[6]) + ", !PT";
      else if (n == "ISETP_GE_U32_RR") a = "ISETP.GE.U32.AND " + P(x[2], 0) + ", PT, " + R(x[3]) + ", " + R(x[4]) + ", PT";
      else if (n == "ISETP_GE_U32_RI") a = "ISETP.GE.U32.AND " + P(x[2], 0) + ", PT, " + R(x[3]) + ", " + s32(x[4]) + ", PT";
      else if (n == "ISETP_GE_U32_RK") a = "ISETP.GE.U32.AND " + P(x[2], 0) + ", PT, " + R(x[3]) + ", c[0x0][" + hx(x[4] * 4) + "], PT";
      else if (n == "SEL_RRR") a = "SEL " + R(x[2]) + ", " + R(x[3]) + ", " + R(x[4]) + ", " + P(x[5], x[6]);
      else if (n == "SEL_RIR") a = "SEL " + R(x[2]) + ", " + R(x[3]) + ", " + hx(x[4]) + ", " + P(x[5], x[6]);
      else if (n == "SHF_R_U32_HI") a = "SHF.R.U32.HI " + R(x[2]) + ", " + R(x[3]) + ", " + hx(x[4]) + ", " + R(x[5]);
      else if (n == "MOV_I") a = "MOV " + R(x[2]) + ", " + hx(x[3]);
      else if (n == "MOVK") a = "IMAD.MOV.U32 " + R(x[2]) + ", RZ, RZ, c[0x0][" + hx(x[3] * 4) + "]";
      else if (n == "S2R") a = "S2R " + R(x[2]) + ", " + (x[3] == 0x21 ? "SR_TID.X" : "SR_CTAID.X");
      else if (n == "SHFL_BFLY") a = "SHFL.BFLY PT, " + R(x[2]) + ", " + R(x[3]) + ", " + hx(x[4]) + ", 0x1f";
      else if (n == "BRA") a = "BRA " + std::string(x[3] == 7 && !x[4] ? "" : P(x[3], x[4]) + ", ") + shx(idx * 16 + 16 + x[2]);
      else if (n == "EXIT") a = "EXIT";
      else if (n == "NOP") a = "NOP";
      else if (n == "ULDC64") a = "ULDC.64 UR" + std::to_string(x[2]) + ", c[0x0][" + hx(x[3] * 4) + "]";
      else if (n == "LDG_E") a = "LDG.E " + R(x[2]) + ", [" + R(x[3]) + ".64" + (x[4] ? (x[4] > 0 ? "+" : "+") + shx(x[4]) : "") + "]";
      else if (n == "STG_E") a = "STG.E [" + R(x[2]) + ".64" + (x[3 + 1] ? "+" + shx(x[4]) : "") + "], " + R(x[3]);
      else if (n == "LDG_E_SYS") a = "LDG.E.SYS " + R(x[2]) + ", [" + R(x[3]) + (x[4] ? "+" + shx(x[4]) : "") + "]";
      else if (n == "STG_E_SYS_UR") a = "STG.E.SYS [" + R(x[2]) + ".64+UR4" + (x[4] ? "+" + shx(x[4]) : "") + "], " + R(x[3]);
      else if (n == "IADD3_RRR") a = "IADD3 " + R(x[2]) + ", " + R(x[3]) + ", " + R(x[4]) + ", " + R(x[5]);
      else if (n == "IADD3_RRR_NC") a = "IADD3 " + R(x[2]) + ", " + R(x[3]) + ", " + R(x[4]) + ", -" + R(x[5]);
      else if (n == "IADD3_RIR_NC") a = "IADD3 " + R(x[2]) + ", " + R(x[3]) + ", " + s32(x[4]) + ", -" + R(x[5]);
      else if (n == "LOP3_RRR") a = "LOP3.LUT " + R(x[2]) + ", " + R(x[3]) + ", " + R(x[4]) + ", " + R(x[5]) + ", " + hx(x[6]) + ", !PT";
      else if (n == "IMAD_SHL_U32") a = "IMAD.SHL.U32 " + R(x[2]) + ", " + R(x[3]) + ", " + hx(x[4]) + ", RZ";
      else if (n == "MOV_R") a = "IMAD.MOV.U32 " + R(x[2]) + ", RZ, RZ, " + R(x[3]);
      else if (n == "IMAD_WIDE_U32_RRR") a = "IMAD.WIDE.U32 " + R(x[2]) + ", " + R(x[3]) + ", " + R(x[4]) + ", " + R(x[5]);
      else if (n == "FSETP_NAN") a = "FSETP.NAN.AND " + P(x[2], 0) + ", PT, " + R(x[3]) + ", " + R(x[4]) + ", PT";
      else if (n == "I2FP_F32_U32") a = "I2FP.F32.U32 " + R(x[2]) + ", " + R(x[3]);
      else if (n == "I2F_U32") a = "I2F.U32 " + R(x[2]) + ", " + R(x[3]);
      else if (n == "LDG_E_U16") a = "LDG.E.U16 " + R(x[2]) + ", [" + R(x[3]) + ".64" + (x[4] ? "+" + shx(x[4]) : "") + "]";
      else if (n == "LDG_E_U16_SYS") a = "LDG.E.U16.SYS " + R(x[2]) + ", [" + R(x[3]) + (x[4] ? "+" + shx(x[4]) : "") + "]";
      else if (n == "STG_E_SYS") a = "STG.E.SYS [" + R(x[2]) + (x[4] ? "+" + shx(x[4]) : "") + "], " + R(x[3]);
      std::printf("%s%s\n", pre.c_str(), a.c_str());
      ++idx;
    }
    return 0;
  }
  std::fprintf(stderr, "usage: measure gen | measure render <75|89>\n"); return 2;
}
