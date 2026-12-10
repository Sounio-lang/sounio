// tests/oracles/gfx1201/encode_twin.cpp
//
// Independent C++23 twin of the gfx1201 encoder specified in
// formal/lean4/det/Det/Gfx1201.lean (diversity rule: the Sounio emitter, the
// Lean specification and this twin must agree; llvm-mc and AMD's ISA XML are
// measurement oracles only).
//
// Field layout: AMD "RDNA4" ISA Reference Guide, 7-Apr-2025, Chapter 15
// (Tables 74, 78, 80, 82, 84, 86, 88, 91, 93, 95, 109, 117), with the GLOBAL OP field at [21:14]
// (erratum to Table 117: AMD amdgpu_isa_rdna4.xml and llvm-mc agree).
//
// Input: corpus.tsv lines "asm<TAB>format<TAB>opcode<TAB>f1 f2 ...".
// Output: one line per instruction, little-endian dwords as 8 hex digits.
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <filesystem>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

namespace {

using u32 = std::uint32_t;
using u64 = std::uint64_t;

struct Field { unsigned lo, width; };

// Place `v` at bits [lo + width - 1 : lo] of a little-endian bit vector, refusing
// any value that does not fit (the twin never truncates silently).
void put(std::vector<u32>& w, Field f, u64 v) {
  if (f.width < 64 && (v >> f.width) != 0) throw std::runtime_error("field overflow");
  for (unsigned b = 0; b < f.width; ++b)
    if ((v >> b) & 1u) w[(f.lo + b) / 32] |= (u32{1} << ((f.lo + b) % 32));
}

const std::map<std::string, u64> kSopp = {{"nop", 0}, {"roundMode", 17}, {"denormMode", 18},
    {"branch", 32}, {"cbranchScc0", 33}, {"cbranchScc1", 34}, {"cbranchVccz", 35},
    {"cbranchVccnz", 36}, {"cbranchExecz", 37}, {"cbranchExecnz", 38}, {"endpgm", 48},
    {"waitLoadcnt", 64}, {"waitStorecnt", 65}, {"waitDscnt", 70}, {"waitKmcnt", 71}};
const std::map<std::string, u64> kSop1 = {{"movB32", 0}, {"andSaveexecB32", 32}};
const std::map<std::string, u64> kSop2 = {{"addCoU32", 0}, {"subCoU32", 1}, {"addCoCiU32", 4},
    {"lshlB32", 8}, {"lshlB64", 9}, {"andB32", 22}, {"orB32", 24}, {"mulI32", 44},
    {"mulHiU32", 45}};
const std::map<std::string, u64> kSopc = {{"cmpEqU32", 6}, {"cmpLgU32", 7}, {"cmpGtU32", 8},
    {"cmpGeU32", 9}, {"cmpLtU32", 10}, {"cmpLgU64", 17}};
const std::map<std::string, u64> kSmem = {{"loadB32", 0}, {"loadB64", 1}, {"loadB128", 2},
    {"loadB256", 3}, {"loadB512", 4}};
const std::map<std::string, u64> kVop1 = {{"movB32", 1}, {"cvtF32U32", 6}, {"rcpF32", 42},
    {"rsqF32", 46}, {"sqrtF32", 51}};
const std::map<std::string, u64> kVop2 = {{"cndmaskB32", 1}, {"addF32", 3}, {"subF32", 4},
    {"mulF32", 8}, {"lshlrevB32", 24}, {"andB32", 27}, {"xorB32", 29}, {"addNcU32", 37},
    {"ashrrevI32", 26}, {"fmacF32", 43}};
const std::map<std::string, u64> kVopc = {{"cmpGtF32", 20}, {"cmpGtU32", 76},
    {"cmpClassF32", 126}, {"cmpxGtU32", 204}};
const std::map<std::string, u64> kVop3 = {{"cmpGtF32", 20}, {"cmpGtU32", 76},
    {"cmpClassF32", 126}, {"cmpxGtU32", 204}, {"addF32", 259}, {"subF32", 260}, {"mulF32", 264},
    {"fmaF32", 531}, {"divFixupF32", 551}, {"divFmasF32", 567}};
const std::map<std::string, u64> kVop3sd = {{"divScaleF32", 764}};
const std::map<std::string, u64> kDs = {{"bpermuteB32", 179}};
const std::map<std::string, u64> kGlobal = {{"loadU16", 18}, {"loadB32", 20}, {"loadB64", 21},
    {"storeB32", 26}, {"storeB64", 27}};

// Source codes a single-instruction encoding may carry (Det.Gfx1201.srcOk).
bool src_ok(u64 c) {
  return c <= 208 || (c >= 240 && c <= 248) || c == 253 || (c >= 256 && c < 512);
}
// A vector source that may announce a 32-bit literal (Det.Gfx1201.vsrcOk).
bool vsrc_ok(u64 c) { return src_ok(c) || c == 255; }
// An 8-bit scalar source (Det.Gfx1201.ssrcOk).
bool ssrc_ok(u64 c) { return c <= 208 || (c >= 240 && c <= 248) || c == 253 || c == 255; }

// Append the 32-bit literal dword when announced; refuse a literal that is set but
// not announced, or announced but wider than 32 bits (Det.Gfx1201.LitOk).
void lit(std::vector<u32>& w, bool used, u64 v) {
  if (!used) {
    if (v != 0) throw std::runtime_error("literal without a 255 source");
    return;
  }
  if (v >> 32) throw std::runtime_error("literal wider than 32 bits");
  w.push_back(static_cast<u32>(v));
}

std::vector<u32> encode(const std::string& fmt, const std::string& op, const std::vector<u64>& f) {
  auto need = [&](std::size_t n) { if (f.size() != n) throw std::runtime_error("arity"); };
  if (fmt == "sopp") {
    need(1);
    std::vector<u32> w(1, 0);
    put(w, {0, 16}, f[0]); put(w, {16, 7}, kSopp.at(op)); put(w, {23, 9}, 0b101111111);
    return w;
  }
  if (fmt == "sop1") {  // sdst ssrc0 lit
    need(3);
    if (!ssrc_ok(f[1])) throw std::runtime_error("source code");
    std::vector<u32> w(1, 0);
    put(w, {0, 8}, f[1]); put(w, {8, 8}, kSop1.at(op)); put(w, {16, 7}, f[0]);
    put(w, {23, 9}, 0b101111101);
    lit(w, f[1] == 255, f[2]);
    return w;
  }
  if (fmt == "sop2") {  // sdst ssrc0 ssrc1 lit
    need(4);
    if (!ssrc_ok(f[1]) || !ssrc_ok(f[2])) throw std::runtime_error("source code");
    std::vector<u32> w(1, 0);
    put(w, {0, 8}, f[1]); put(w, {8, 8}, f[2]); put(w, {16, 7}, f[0]);
    put(w, {23, 7}, kSop2.at(op)); put(w, {30, 2}, 0b10);
    lit(w, f[1] == 255 || f[2] == 255, f[3]);
    return w;
  }
  if (fmt == "sopc") {  // ssrc0 ssrc1 lit
    need(3);
    if (!ssrc_ok(f[0]) || !ssrc_ok(f[1])) throw std::runtime_error("source code");
    std::vector<u32> w(1, 0);
    put(w, {0, 8}, f[0]); put(w, {8, 8}, f[1]); put(w, {16, 7}, kSopc.at(op));
    put(w, {23, 9}, 0b101111110);
    lit(w, f[0] == 255 || f[1] == 255, f[2]);
    return w;
  }
  if (fmt == "smem") {  // sdata sbase scope th ioffset soffset
    need(6);
    std::vector<u32> w(2, 0);
    put(w, {0, 6}, f[1]); put(w, {6, 7}, f[0]); put(w, {13, 6}, kSmem.at(op));
    put(w, {21, 2}, f[2]); put(w, {23, 2}, f[3]); put(w, {26, 6}, 0b111101);
    put(w, {32, 24}, f[4]); put(w, {57, 7}, f[5]);
    return w;
  }
  if (fmt == "vop1") {  // vdst src0 lit
    need(3);
    if (!vsrc_ok(f[1])) throw std::runtime_error("source code");
    std::vector<u32> w(1, 0);
    put(w, {0, 9}, f[1]); put(w, {9, 8}, kVop1.at(op)); put(w, {17, 8}, f[0]);
    put(w, {25, 7}, 0b0111111);
    lit(w, f[1] == 255, f[2]);
    return w;
  }
  if (fmt == "vop2") {  // vdst src0 vsrc1 lit
    need(4);
    if (!vsrc_ok(f[1])) throw std::runtime_error("source code");
    std::vector<u32> w(1, 0);
    put(w, {0, 9}, f[1]); put(w, {9, 8}, f[2]); put(w, {17, 8}, f[0]);
    put(w, {25, 6}, kVop2.at(op)); put(w, {31, 1}, 0);
    lit(w, f[1] == 255, f[3]);
    return w;
  }
  if (fmt == "vopc") {  // src0 vsrc1 lit
    need(3);
    if (!vsrc_ok(f[0])) throw std::runtime_error("source code");
    std::vector<u32> w(1, 0);
    put(w, {0, 9}, f[0]); put(w, {9, 8}, f[1]); put(w, {17, 8}, kVopc.at(op));
    put(w, {25, 7}, 0b0111110);
    lit(w, f[0] == 255, f[2]);
    return w;
  }
  if (fmt == "vop3") {  // vdst abs opsel clamp src0 src1 src2 omod neg lit
    need(10);
    if (!vsrc_ok(f[4]) || !vsrc_ok(f[5]) || !vsrc_ok(f[6])) throw std::runtime_error("source code");
    std::vector<u32> w(2, 0);
    // OPSEL must be 0: llvm-mc -mcpu=gfx1201 admits no op_sel on these opcodes.
    if (f[2] != 0) throw std::runtime_error("opsel must be 0");
    put(w, {0, 8}, f[0]); put(w, {8, 3}, f[1]); put(w, {11, 4}, f[2]); put(w, {15, 1}, f[3]);
    put(w, {16, 10}, kVop3.at(op)); put(w, {26, 6}, 0b110101);
    put(w, {32, 9}, f[4]); put(w, {41, 9}, f[5]); put(w, {50, 9}, f[6]);
    put(w, {59, 2}, f[7]); put(w, {61, 3}, f[8]);
    lit(w, f[4] == 255 || f[5] == 255 || f[6] == 255, f[9]);
    return w;
  }
  if (fmt == "vop3sd") {  // vdst sdst clamp src0 src1 src2 omod neg lit
    need(9);
    if (!vsrc_ok(f[3]) || !vsrc_ok(f[4]) || !vsrc_ok(f[5])) throw std::runtime_error("source code");
    std::vector<u32> w(2, 0);
    put(w, {0, 8}, f[0]); put(w, {8, 7}, f[1]); put(w, {15, 1}, f[2]);
    put(w, {16, 10}, kVop3sd.at(op)); put(w, {26, 6}, 0b110101);
    put(w, {32, 9}, f[3]); put(w, {41, 9}, f[4]); put(w, {50, 9}, f[5]);
    put(w, {59, 2}, f[6]); put(w, {61, 3}, f[7]);
    lit(w, f[3] == 255 || f[4] == 255 || f[5] == 255, f[8]);
    return w;
  }
  if (fmt == "ds") {  // offset0 offset1 addr data0 data1 vdst
    need(6);
    // DATA1 must be 0: ds_bpermute_b32 reads one data operand; no oracle checks a nonzero value.
    if (f[4] != 0) throw std::runtime_error("data1 must be 0");
    std::vector<u32> w(2, 0);
    put(w, {0, 8}, f[0]); put(w, {8, 8}, f[1]); put(w, {18, 8}, kDs.at(op));
    put(w, {26, 6}, 0b110110);
    put(w, {32, 8}, f[2]); put(w, {40, 8}, f[3]); put(w, {48, 8}, f[4]); put(w, {56, 8}, f[5]);
    return w;
  }
  if (fmt == "global") {  // vdst vaddr vsrc saddr sve scope th ioffset
    need(8);
    std::vector<u32> w(3, 0);
    put(w, {0, 7}, f[3]); put(w, {14, 8}, kGlobal.at(op)); put(w, {24, 8}, 0b11101110);
    // SVE must be 0: it is a SCRATCH field; llvm-mc admits no sve on GLOBAL.
    if (f[4] != 0) throw std::runtime_error("sve must be 0");
    put(w, {32, 8}, f[0]); put(w, {49, 1}, f[4]); put(w, {50, 2}, f[5]); put(w, {52, 3}, f[6]);
    put(w, {55, 8}, f[2]); put(w, {64, 8}, f[1]); put(w, {72, 24}, f[7]);
    return w;
  }
  throw std::runtime_error("unknown format " + fmt);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) { std::fprintf(stderr, "usage: encode_twin corpus.tsv\n"); return 2; }
  // Same refusal set as the emitter: missing path, not a regular file (a FIFO
  // or device is checked before opening, since opening a FIFO with no writer
  // blocks), an empty file (an empty corpus encodes nothing), or no read
  // permission (the open fails).
  std::error_code ec;
  if (!std::filesystem::is_regular_file(argv[1], ec) || ec ||
      std::filesystem::file_size(argv[1], ec) == 0 || ec) {
    std::fprintf(stderr, "encode_twin: cannot read %s\n", argv[1]);
    return 2;
  }
  std::ifstream in(argv[1]);
  if (!in) {
    std::fprintf(stderr, "encode_twin: cannot read %s\n", argv[1]);
    return 2;
  }
  std::string line;
  int bad = 0;
  while (std::getline(in, line)) {
    if (line.empty()) continue;
    std::vector<std::string> col;
    std::stringstream ss(line);
    for (std::string c; std::getline(ss, c, '\t');) col.push_back(c);
    try {
      // getline drops an empty token after a final tab; count that column too.
      if (col.size() != 4 || line.back() == '\t') throw std::runtime_error("columns");
      std::vector<u64> f;
      std::stringstream fs(col[3]);
      for (std::string tok; fs >> tok;) {
        // Whole-token decimal only: "5junk", "-1", "" and overflow are refused.
        if (tok.empty() || tok.size() > 18 || tok.find_first_not_of("0123456789") != std::string::npos)
          throw std::runtime_error("field token '" + tok + "'");
        f.push_back(std::stoull(tok));
      }
      auto w = encode(col[1], col[2], f);
      for (std::size_t i = 0; i < w.size(); ++i) std::printf(i ? " %08X" : "%08X", w[i]);
      std::printf("\n");
    } catch (const std::exception& e) {
      std::printf("ERROR %s: %s\n", e.what(), line.c_str());
      ++bad;
    }
  }
  return bad ? 1 : 0;
}
