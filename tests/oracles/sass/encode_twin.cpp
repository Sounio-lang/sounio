// tests/oracles/sass/encode_twin.cpp -- independent C++23 twin of self-hosted/gpu/sass_encode.sio
// Usage: encode_twin <corpus.tsv>. Lines: "<arch>\t<FORM>\t<v1> <v2> ..." (arch 75 or 89;
// values decimal or 0x hex; off and rel may be negative). Output: "<lo> <hi>" as 16 hex digits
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
  {"g",12,3,false},{"gn",15,1,false},{"d",16,8,false},{"a",24,8,false},{"b",32,8,false},
  {"c",64,8,false},{"i",32,32,false},{"k",40,14,false},{"pd",81,3,false},{"pp",87,3,false},
  {"ppn",90,1,false},{"lut",72,8,false},{"sr",72,8,false},{"lane",53,5,false},
  {"off",40,24,true},{"rel",32,50,true},{"ctrl",105,23,false}};
struct Form { const char* name; int arch; uint64_t lo, hi; const char* fields; };
static const Form FORMS[] = {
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
};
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
    std::istringstream s(line); int arch; std::string name; s >> arch >> name;
    const Form* f = nullptr;
    for (auto& x : FORMS) if (name == x.name && (x.arch == 0 || x.arch == arch)) f = &x;
    if (!f || (arch != 75 && arch != 89)) { std::fprintf(stderr, "line %d: unknown form/arch\n", ln); return 1; }
    uint64_t lo = f->lo, hi = f->hi;
    std::istringstream fs(f->fields); std::string fn;
    while (fs >> fn) {
      std::string tok; if (!(s >> tok)) { std::fprintf(stderr, "line %d: missing %s\n", ln, fn.c_str()); return 1; }
      long long v = 0; size_t used = 0;
      try { v = std::stoll(tok, &used, 0); } catch (...) { used = 0; }
      if (used == 0 || used != tok.size()) { std::fprintf(stderr, "line %d: malformed %s\n", ln, fn.c_str()); return 1; }
      const Pos* p = nullptr; for (auto& q : POS) if (fn == q.n) p = &q;
      long long lim = 1ll << p->w;
      if (p->sgn) { if (v < -(lim / 2) || v >= lim / 2) { std::fprintf(stderr, "line %d: %s out of range\n", ln, fn.c_str()); return 1; } if (v < 0) v += lim; }
      else if (v < 0 || v >= lim) { std::fprintf(stderr, "line %d: %s out of range\n", ln, fn.c_str()); return 1; }
      for (int i = 0; i < p->w; ++i) { uint64_t bit = (uint64_t(v) >> i) & 1; int b = p->lo + i;
        if (b < 64) lo |= bit << b; else hi |= bit << (b - 64); }
    }
    std::string extra; if (s >> extra) { std::fprintf(stderr, "line %d: extra field\n", ln); return 1; }
    std::printf("%016llx %016llx\n", (unsigned long long)lo, (unsigned long long)hi);
  }
  return 0;
}
