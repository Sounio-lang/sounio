// tests/oracles/sass/encode_twin.cpp -- independent C++23 twin of self-hosted/gpu/sass_encode.sio
// Usage: encode_twin <corpus.tsv>. Lines: "<arch>\t<FORM>\t<v1> <v2> ..." (arch 75, 89 or 90a;
// values decimal or 0x lowercase hex, leading 0 decimal; off and rel may be negative). Output: "<lo> <hi>" as 16 hex digits
// each. Exit 1 on a refused line, 2 when the input cannot be read (same rule as the Sounio
// encoder: missing, not a regular file, empty, or fewer bytes read than its size).
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <cstdio>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
struct Pos { const char* n; int lo; int w; bool sgn; };
static const Pos POS[] = {
  {"a4",26,6,false},{"ur4",34,4,false},{"g",12,3,false},{"gn",15,1,false},{"d",16,8,false},{"a",24,8,false},{"b",32,8,false},
  {"c",64,8,false},{"i",32,32,false},{"k",40,14,false},{"pd",81,3,false},{"pp",87,3,false},
  {"ppn",90,1,false},{"lut",72,8,false},{"sr",72,8,false},{"lane",53,5,false},
  {"off",40,24,true},{"rel",32,50,true},{"ctrl",105,23,false}};
struct Form { const char* name; int arch; uint64_t lo, hi; const char* fields; };
static const Form FORMS[] = {
{"HGMMA_64X128X16_F32_BF16_R24_TNSPB_GSB0", 90, 0x41e0000000187df0ull, 0x08001818, "a4 ur4 ctrl"},
{"HGMMA_64X16X16_F32_BF16_R24_TNSPB_RZ_UPT", 90, 0x4020000000187df0ull, 0x0c7018ff, "a4 ur4 ctrl"},
{"HGMMA_64X16X16_F32_BF16_R24_TNSPB_ACC_R24", 90, 0x4020000000187df0ull, 0x08701818, "a4 ur4 ctrl"},
{"HGMMA_64X16X16_F32_BF16_R24_TNSPB_ACC_R24_GSB0", 90, 0x4020000000187df0ull, 0x08001818, "a4 ur4 ctrl"},
{"WARPGROUP_ARRIVE", 90, 0x79c5ull, 0, "ctrl"},
{"WARPGROUP_DEPBAR_LE_GSB0_0", 90, 0x00008000000079c5ull, 0x10000, "ctrl"},
{"FADD_FTZ_RRR",   0, 0x0000000000000221ull, 0x0000000000010000ull, "g gn d a b ctrl"},
{"FMUL_FTZ_RRR",   0, 0x0000000000000220ull, 0x0000000000410000ull, "g gn d a b ctrl"},
{"FFMA_FTZ_RRRR",  0, 0x0000000000000223ull, 0x0000000000010000ull, "g gn d a b c ctrl"},
{"IADD3_RIR",      0, 0x0000000000000810ull, 0x0000000007ffe000ull, "g gn d a i c ctrl"},
{"LOP3_RIR",       0, 0x0000000000000812ull, 0x00000000078e0000ull, "g gn d a i c lut ctrl"},
{"ISETP_GE_U32_RR",0, 0x000000000000020cull, 0x0000000003f06070ull, "g gn pd a b ctrl"},
{"ISETP_GE_U32_RI",0, 0x000000000000080cull, 0x0000000003f06070ull, "g gn pd a i ctrl"},
{"ISETP_GE_U32_RK",0, 0x0000000000000a0cull, 0x0000000003f06070ull, "g gn pd a k ctrl"},
{"SEL_RRR",        0, 0x0000000000000207ull, 0x0000000000000000ull, "g gn d a b pp ppn ctrl"},
{"SEL_RIR",        0, 0x0000000000000807ull, 0x0000000000000000ull, "g gn d a i pp ppn ctrl"},
{"SHF_R_U32_HI",   0, 0x0000000000000819ull, 0x0000000000011600ull, "g gn d a i c ctrl"},
{"MOV_I",          0, 0x0000000000000802ull, 0x0000000000000f00ull, "g gn d i ctrl"},
{"MOVK",           0, 0x00000000ff000624ull, 0x00000000078e00ffull, "g gn d k ctrl"},
{"S2R",            0, 0x0000000000000919ull, 0x0000000000000000ull, "g gn d sr ctrl"},
{"SHFL_BFLY",      0, 0x0c001f0000000f89ull, 0x00000000000e0000ull, "g gn d a lane ctrl"},
{"BRA",            0, 0x0000000000000947ull, 0x0000000000000000ull, "g gn rel pp ppn ctrl"},
{"EXIT",           0, 0x000000000000094dull, 0x0000000000000000ull, "g gn pp ppn ctrl"},
{"NOP",            0, 0x0000000000000918ull, 0x0000000000000000ull, "g gn ctrl"},
{"ULDC64",         0, 0x0000000000000ab9ull, 0x0000000000000a00ull, "g gn d k ctrl"},
{"LDG_E",         89, 0x0000000400000981ull, 0x000000000c1e1900ull, "g gn d a off ctrl"},
{"STG_E",         89, 0x0000000000000986ull, 0x000000000c101904ull, "g gn a b off ctrl"},
{"LDG_E_SYS",     75, 0x0000000000000381ull, 0x00000000001ee900ull, "g gn d a off ctrl"},
{"STG_E_SYS_UR",  75, 0x0000000000000986ull, 0x000000000c10e904ull, "g gn a b off ctrl"},
{"IADD3_RRR", 0, 0x0000000000000210ull, 0x0000000007ffe000ull, "g gn d a b c ctrl"},
{"IADD3_RRR_NC", 0, 0x0000000000000210ull, 0x0000000007ffe800ull, "g gn d a b c ctrl"},
{"IADD3_RIR_NC", 0, 0x0000000000000810ull, 0x0000000007ffe800ull, "g gn d a i c ctrl"},
{"LOP3_RRR", 0, 0x0000000000000212ull, 0x00000000078e0000ull, "g gn d a b c lut ctrl"},
{"IMAD_SHL_U32", 0, 0x0000000000000824ull, 0x00000000078e00ffull, "g gn d a i ctrl"},
{"MOV_R", 0, 0x000000ffff000224ull, 0x00000000078e0000ull, "g gn d c ctrl"},
{"IMAD_WIDE_U32_RRR", 0, 0x0000000000000225ull, 0x00000000078e0000ull, "g gn d a b c ctrl"},
{"FSETP_NAN", 0, 0x000000000000020bull, 0x0000000003f08000ull, "g gn pd a b ctrl"},
{"I2FP_F32_U32", 89, 0x0000000000000245ull, 0x0000000000201000ull, "g gn d b ctrl"},
{"I2F_U32", 75, 0x0000000000000306ull, 0x0000000000201000ull, "g gn d b ctrl"},
{"LDG_E_U16", 89, 0x0000000400000981ull, 0x000000000c1e1500ull, "g gn d a off ctrl"},
{"LDG_E_U16_SYS", 75, 0x0000000000000381ull, 0x00000000001ee500ull, "g gn d a off ctrl"},
{"STG_E_SYS", 75, 0x0000000000000386ull, 0x000000000010e900ull, "g gn a b off ctrl"},
};
// The shared input grammar, written out independently of the Sounio encoder: both must accept
// and refuse exactly the same lines. A line is exactly three TAB-separated columns; the values
// column is single-SPACE-separated (an empty token is malformed); an integer is an optional
// '-', then either "0x" and 1..15 lowercase hex digits, or 1..15 decimal digits. A leading 0
// is still decimal (010 == 10), never octal.
static std::vector<std::string> split_exact(const std::string& s, char d) {
  std::vector<std::string> out; size_t st = 0;
  for (size_t i = 0; i <= s.size(); ++i)
    if (i == s.size() || s[i] == d) { out.push_back(s.substr(st, i - st)); st = i + 1; }
  return out;
}
static bool parse_int(const std::string& s, long long& out) {
  size_t i = 0; bool neg = false;
  if (!s.empty() && s[0] == '-') { neg = true; i = 1; }
  int base = 10;
  if (s.size() > i + 2 && s[i] == '0' && s[i + 1] == 'x') { base = 16; i += 2; }
  size_t nd = s.size() - i;
  if (nd < 1 || nd > 15) return false;
  long long v = 0;
  for (; i < s.size(); ++i) {
    char c = s[i]; int dv;
    if (c >= '0' && c <= '9') dv = c - '0';
    else if (c >= 'a' && c <= 'f') dv = c - 'a' + 10;
    else return false;
    if (dv >= base) return false;
    v = v * base + dv;
  }
  out = neg ? -v : v;
  return true;
}
int main(int argc, char** argv) {
  if (argc < 2) { std::fprintf(stderr, "encode_twin: expected <corpus.tsv>\n"); return 2; }
  std::error_code ec;
  if (!std::filesystem::is_regular_file(argv[1], ec)) return 2;
  auto size = std::filesystem::file_size(argv[1], ec);
  if (ec || size == 0) return 2;
  std::ifstream in(argv[1], std::ios::binary);
  if (!in) return 2;
  std::string all((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  if (all.size() != size) return 2;
  std::istringstream input(all);
  std::string line; int ln = 0;
  while (std::getline(input, line)) {
    ++ln; if (line.empty() || line[0] == '#') continue;
    auto cols = split_exact(line, '\t');
    long long arch = 0;
    if (cols.size() != 3 || (cols[0] != "90a" && (!parse_int(cols[0], arch) || arch == 90))) { std::fprintf(stderr, "line %d: malformed line\n", ln); return 1; }
    const std::string& name = cols[1];
    auto vals = split_exact(cols[2], ' ');
    const Form* f = nullptr;
    if (cols[0] == "90a") arch = 90;
    for (auto& x : FORMS) if (name == x.name && ((x.arch == 0 && arch != 90) || x.arch == arch)) f = &x;
    if (!f || (arch != 75 && arch != 89 && arch != 90)) { std::fprintf(stderr, "line %d: unknown form/arch\n", ln); return 1; }
    uint64_t lo = f->lo, hi = f->hi;
    auto fns = split_exact(f->fields, ' ');
    if (vals.size() != fns.size()) { std::fprintf(stderr, "line %d: wrong number of fields\n", ln); return 1; }
    for (size_t k = 0; k < fns.size(); ++k) {
      const std::string& fn = fns[k];
      long long v = 0;
      if (!parse_int(vals[k], v)) { std::fprintf(stderr, "line %d: malformed %s\n", ln, fn.c_str()); return 1; }
      const Pos* p = nullptr; for (auto& q : POS) if (fn == q.n) p = &q;
      long long lim = 1ll << p->w;
      if (p->sgn) { if (v < -(lim / 2) || v >= lim / 2) { std::fprintf(stderr, "line %d: %s out of range\n", ln, fn.c_str()); return 1; } if (v < 0) v += lim; }
      else if (v < 0 || v >= lim) { std::fprintf(stderr, "line %d: %s out of range\n", ln, fn.c_str()); return 1; }
      for (int i = 0; i < p->w; ++i) { uint64_t bit = (uint64_t(v) >> i) & 1; int b = p->lo + i;
        if (b < 64) lo |= bit << b; else hi |= bit << (b - 64); }
    }
    std::printf("%016llx %016llx\n", (unsigned long long)lo, (unsigned long long)hi);
  }
  return 0;
}
