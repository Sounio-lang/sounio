// demos/eeg_octonion_verdict/sporos_oct_assoc_gen.cpp
//
// Emits demos/eeg_octonion_verdict/octonion_assoc_verify.spb — a checker-valid
// SPR1 Sporos bytecode verifier (formal/Sporos/Bytecode.lean, Check.lean,
// Step.lean) that executes FULL 8D INTEGER CAYLEY-DICKSON OCTONION
// MULTIPLICATION inside Sporos:
//   L = (A * B) * C
//   R = A * (B * C)
//   norm_sq = sum_{k=0}^7 (L_k - R_k)^2
//
// Wire format on stdin (26 ASCII unsigned decimal integers):
//   A[0..7] encoded as a_k + 120   (guard: 0 <= enc <= 240 -> |a_k| <= 120)
//   B[0..7] encoded as b_k + 120   (overflow-free Euclidean norm_sq <= 3.9e17)
//   C[0..7] encoded as c_k + 120
//   claimed_assoc_sq
//   noise_bound_sq
//
// Exit codes & stdout:
//   0: AUTHORIZED prov_len=<P>\n               (exact norm_sq && norm_sq > noise_bound_sq)
//   2: ABSTAIN_COLLINEAR_OR_NOISE prov_len=<P>\n (exact norm_sq && norm_sq <= noise_bound_sq)
//   1: INVALID_ENCLOSURE\n                     (range, parse, or forged/reassociated norm_sq)

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace {

using u64 = std::uint64_t;
using u32 = std::uint32_t;
using u8 = std::uint8_t;

enum class Prim : u8 {
  dup, drop, swap, over, rot, nip, tuck,
  add, sub, mul, divu, modu, divs, mods, neg,
  band, bor, bxor, bnot, shl, shr, sar,
  eq, ne, ltu, lts, leu, les,
  ld8, st8, ld16, st16, ld32, st32, ld64, st64,
  copy, fill, mcmp,
  alloc, mark, release,
  streq, strhash,
  tnew, tput, tget,
  getb, putb, putn, exit_,
  clock, core, sensor,
  provget, confget, demand,
  count_
};

struct Eff { int in, out; };

constexpr Eff prim_eff(Prim p) {
  switch (p) {
    case Prim::dup: return {1, 2}; case Prim::drop: return {1, 0}; case Prim::swap: return {2, 2};
    case Prim::over: return {2, 3}; case Prim::rot: return {3, 3}; case Prim::nip: return {2, 1};
    case Prim::tuck: return {2, 3};
    case Prim::add: case Prim::sub: case Prim::mul: case Prim::divu: case Prim::modu:
    case Prim::divs: case Prim::mods: return {2, 1};
    case Prim::neg: return {1, 1};
    case Prim::band: case Prim::bor: case Prim::bxor: case Prim::shl: case Prim::shr:
    case Prim::sar: return {2, 1};
    case Prim::bnot: return {1, 1};
    case Prim::eq: case Prim::ne: case Prim::ltu: case Prim::lts: case Prim::leu:
    case Prim::les: return {2, 1};
    case Prim::ld8: case Prim::ld16: case Prim::ld32: case Prim::ld64: return {1, 1};
    case Prim::st8: case Prim::st16: case Prim::st32: case Prim::st64: return {2, 0};
    case Prim::copy: return {3, 0}; case Prim::fill: return {3, 0}; case Prim::mcmp: return {3, 1};
    case Prim::alloc: return {1, 1}; case Prim::mark: return {0, 1}; case Prim::release: return {1, 0};
    case Prim::streq: return {4, 1}; case Prim::strhash: return {2, 1};
    case Prim::tnew: return {0, 1}; case Prim::tput: return {3, 0}; case Prim::tget: return {2, 2};
    case Prim::getb: return {0, 1}; case Prim::putb: return {1, 0}; case Prim::putn: return {1, 0};
    case Prim::exit_: return {1, 0};
    case Prim::clock: case Prim::core: return {0, 1}; case Prim::sensor: return {1, 1};
    case Prim::provget: return {1, 2}; case Prim::confget: return {1, 2}; case Prim::demand: return {2, 1};
    default: return {0, 0};
  }
}

enum class Op : u8 {
  prim, lit, str, pick, tor, fromr, rfetch, locget, locset, jmp, jz, jnz, call, ret
};

struct Instr { Op op; Prim p = Prim::dup; u64 n = 0; std::string label_ref; };
struct Height { u32 d = 0, a = 0; bool operator==(const Height&) const = default; };
struct Word {
  u32 ins = 0, outs = 0, locals = 0;
  std::vector<Instr> code;
  std::vector<std::pair<u32, Height>> ann;
  std::optional<Height> lookup(u32 i) const {
    for (const auto& [k, h] : ann) if (k == i) return h;
    return std::nullopt;
  }
};
struct Prog { std::vector<Word> words; std::vector<std::vector<u8>> data; u32 main = 0; };

std::optional<std::optional<Height>> hstep(const Prog& pr, const Word& wd, Height h, const Instr& in) {
  using R = std::optional<std::optional<Height>>;
  std::optional<Height> none;
  switch (in.op) {
    case Op::prim: {
      auto e = prim_eff(in.p);
      if (static_cast<u32>(e.in) > h.d) return std::nullopt;
      if (in.p == Prim::exit_) return R{none};
      return R{Height{h.d - static_cast<u32>(e.in) + static_cast<u32>(e.out), h.a}};
    }
    case Op::lit: return R{Height{h.d + 1, h.a}};
    case Op::str: return R{Height{h.d + 2, h.a}};
    case Op::pick: return in.n < h.d ? R{Height{h.d + 1, h.a}} : std::nullopt;
    case Op::tor: return h.d >= 1 ? R{Height{h.d - 1, h.a + 1}} : std::nullopt;
    case Op::fromr: return h.a >= 1 ? R{Height{h.d + 1, h.a - 1}} : std::nullopt;
    case Op::rfetch: return h.a >= 1 ? R{Height{h.d + 1, h.a}} : std::nullopt;
    case Op::locget: return in.n < wd.locals ? R{Height{h.d + 1, h.a}} : std::nullopt;
    case Op::locset: return (in.n < wd.locals && h.d >= 1) ? R{Height{h.d - 1, h.a}} : std::nullopt;
    case Op::jmp: case Op::jz: case Op::jnz:
      return (in.op == Op::jmp || h.d >= 1)
          ? R{Height{h.d - (in.op == Op::jmp ? 0u : 1u), h.a}} : std::nullopt;
    case Op::call: {
      if (in.n >= pr.words.size()) return std::nullopt;
      const auto& cal = pr.words[in.n];
      if (h.d < cal.ins) return std::nullopt;
      return R{Height{h.d - cal.ins + cal.outs, h.a}};
    }
    case Op::ret: return R{none};
  }
  return std::nullopt;
}

bool self_check(const Prog& pr) {
  if (pr.main >= pr.words.size()) return false;
  if (pr.words[pr.main].ins != 0 || pr.words[pr.main].outs != 0) return false;
  for (u32 wi = 0; wi < pr.words.size(); ++wi) {
    const auto& wd = pr.words[wi];
    std::optional<Height> h = Height{wd.ins, 0};
    for (u32 pc = 0; pc < wd.code.size(); ++pc) {
      const auto& in = wd.code[pc];
      auto a = wd.lookup(pc);
      if (a) { if (h && *h != *a) return false; h = *a; }
      if (!h) return false;
      auto r = hstep(pr, wd, *h, in);
      if (!r) return false;
      auto nh = *r;
      if (in.op == Op::ret && (h->a != 0 || h->d != wd.outs)) return false;
      if (in.op == Op::jmp || in.op == Op::jz || in.op == Op::jnz) {
        if (in.n >= wd.code.size()) return false;
        auto ta = wd.lookup(static_cast<u32>(in.n));
        if (!ta || *ta != *nh) return false;
      }
      if (in.op == Op::str && in.n >= pr.data.size()) return false;
      h = nh;
    }
    if (h) return false;
  }
  return true;
}

struct Builder {
  Word w;
  std::map<std::string, u32> labels;
  void begin(u32 ins, u32 outs, u32 locals) { w = Word{ins, outs, locals, {}, {}}; labels.clear(); }
  void label(const std::string& name, Height h) {
    u32 pc = static_cast<u32>(w.code.size());
    labels[name] = pc;
    w.ann.push_back({pc, h});
  }
  void prim(Prim p) { w.code.push_back({Op::prim, p, 0, ""}); }
  void lit(u64 n) { w.code.push_back({Op::lit, Prim::dup, n, ""}); }
  void str(u32 idx) { w.code.push_back({Op::str, Prim::dup, idx, ""}); }
  void locget(u32 i) { w.code.push_back({Op::locget, Prim::dup, i, ""}); }
  void locset(u32 i) { w.code.push_back({Op::locset, Prim::dup, i, ""}); }
  void jmp(const std::string& l) { w.code.push_back({Op::jmp, Prim::dup, 0, l}); }
  void jz(const std::string& l) { w.code.push_back({Op::jz, Prim::dup, 0, l}); }
  void jnz(const std::string& l) { w.code.push_back({Op::jnz, Prim::dup, 0, l}); }
  void call(u32 wi) { w.code.push_back({Op::call, Prim::dup, wi, ""}); }
  void ret() { w.code.push_back({Op::ret, Prim::dup, 0, ""}); }
  Word finish() {
    for (auto& in : w.code) {
      if (!in.label_ref.empty()) {
        auto it = labels.find(in.label_ref);
        if (it == labels.end()) { std::fprintf(stderr, "missing label %s\n", in.label_ref.c_str()); std::exit(2); }
        in.n = it->second; in.label_ref.clear();
      }
    }
    return w;
  }
};

void put_u32(std::vector<u8>& out, u32 v) { for (int i = 0; i < 4; ++i) out.push_back(static_cast<u8>((v >> (8 * i)) & 0xff)); }
void put_u64(std::vector<u8>& out, u64 v) { for (int i = 0; i < 8; ++i) out.push_back(static_cast<u8>((v >> (8 * i)) & 0xff)); }

std::vector<u8> encode(const Prog& p) {
  std::vector<u8> b = {'S', 'P', 'R', '1'};
  put_u32(b, p.main); put_u32(b, static_cast<u32>(p.words.size())); put_u32(b, static_cast<u32>(p.data.size()));
  for (const auto& d : p.data) { put_u32(b, static_cast<u32>(d.size())); b.insert(b.end(), d.begin(), d.end()); }
  for (const auto& w : p.words) {
    put_u32(b, w.ins); put_u32(b, w.outs); put_u32(b, w.locals);
    put_u32(b, static_cast<u32>(w.code.size())); put_u32(b, static_cast<u32>(w.ann.size()));
    for (const auto& ins : w.code) {
      switch (ins.op) {
        case Op::prim: b.push_back(static_cast<u8>(ins.p)); break;
        case Op::lit: b.push_back(0x80); put_u64(b, ins.n); break;
        case Op::str: b.push_back(0x81); put_u32(b, static_cast<u32>(ins.n)); break;
        case Op::pick: b.push_back(0x82); put_u32(b, static_cast<u32>(ins.n)); break;
        case Op::tor: b.push_back(0x83); break; case Op::fromr: b.push_back(0x84); break;
        case Op::rfetch: b.push_back(0x85); break;
        case Op::locget: b.push_back(0x86); put_u32(b, static_cast<u32>(ins.n)); break;
        case Op::locset: b.push_back(0x87); put_u32(b, static_cast<u32>(ins.n)); break;
        case Op::jmp: b.push_back(0x88); put_u32(b, static_cast<u32>(ins.n)); break;
        case Op::jz: b.push_back(0x89); put_u32(b, static_cast<u32>(ins.n)); break;
        case Op::jnz: b.push_back(0x8a); put_u32(b, static_cast<u32>(ins.n)); break;
        case Op::call: b.push_back(0x8b); put_u32(b, static_cast<u32>(ins.n)); break;
        case Op::ret: b.push_back(0x8c); break;
      }
    }
    for (const auto& [idx, h] : w.ann) { put_u32(b, idx); put_u32(b, h.d); put_u32(b, h.a); }
  }
  return b;
}

u32 add_str(Prog& pr, const std::string& s) {
  u32 idx = static_cast<u32>(pr.data.size());
  pr.data.emplace_back(s.begin(), s.end());
  return idx;
}

Word make_puts() {
  Builder b;
  b.begin(2, 0, 2);
  b.locset(1); b.locset(0);
  b.label("loop", {0, 0});
  b.locget(1); b.jz("done");
  b.locget(0); b.prim(Prim::ld8); b.prim(Prim::putb);
  b.locget(0); b.lit(1); b.prim(Prim::add); b.locset(0);
  b.locget(1); b.lit(1); b.prim(Prim::sub); b.locset(1);
  b.jmp("loop");
  b.label("done", {0, 0});
  b.ret();
  return b.finish();
}

Word make_fail(u32 s_inv) {
  Builder b;
  b.begin(0, 0, 0);
  b.str(s_inv); b.call(0); b.lit(1); b.prim(Prim::exit_);
  return b.finish();
}

Word make_read_u64(u32 w_fail) {
  Builder b;
  b.begin(0, 1, 3);
  b.lit(0); b.locset(0); b.lit(0); b.locset(2);
  b.label("skip", {0, 0});
  b.prim(Prim::getb); b.prim(Prim::dup); b.locset(1);
  b.lit(u64(-1)); b.prim(Prim::eq); b.jnz("eof");
  b.locget(1); b.lit(32); b.prim(Prim::eq); b.jnz("skip");
  b.locget(1); b.lit(9); b.prim(Prim::eq); b.jnz("skip");
  b.locget(1); b.lit(10); b.prim(Prim::eq); b.jnz("skip");
  b.locget(1); b.lit(13); b.prim(Prim::eq); b.jnz("skip");
  b.jmp("digit");
  b.label("loop", {0, 0});
  b.prim(Prim::getb); b.prim(Prim::dup); b.locset(1);
  b.lit(u64(-1)); b.prim(Prim::eq); b.jnz("done");
  b.locget(1); b.lit(32); b.prim(Prim::eq); b.jnz("done");
  b.locget(1); b.lit(9); b.prim(Prim::eq); b.jnz("done");
  b.locget(1); b.lit(10); b.prim(Prim::eq); b.jnz("done");
  b.locget(1); b.lit(13); b.prim(Prim::eq); b.jnz("done");
  b.label("digit", {0, 0});
  b.locget(1); b.lit(48); b.prim(Prim::ltu); b.jnz("bad");
  b.locget(1); b.lit(57); b.prim(Prim::swap); b.prim(Prim::ltu); b.jnz("bad");
  b.locget(0); b.lit(10); b.prim(Prim::mul);
  b.locget(1); b.lit(48); b.prim(Prim::sub); b.prim(Prim::add); b.locset(0);
  b.locget(2); b.lit(1); b.prim(Prim::add); b.locset(2);
  b.jmp("loop");
  b.label("eof", {0, 0}); b.call(w_fail); b.lit(0); b.ret();
  b.label("bad", {0, 0}); b.call(w_fail); b.lit(0); b.ret();
  b.label("done", {0, 0}); b.locget(2); b.jz("bad"); b.locget(0); b.ret();
  return b.finish();
}

// Word 3: oct_mul(a_ptr b_ptr out_ptr -- )
// Uses exact Cayley-Dickson sign table on 8 x 8-byte slots in memory.
Word make_oct_mul() {
  struct Term { int i, j, s; };
  static const Term tbl[8][8] = {
    {{0,0,1},{1,1,-1},{2,2,-1},{3,3,-1},{4,4,-1},{5,5,-1},{6,6,-1},{7,7,-1}},
    {{0,1,1},{1,0,1},{2,3,1},{3,2,-1},{4,5,1},{5,4,-1},{6,7,-1},{7,6,1}},
    {{0,2,1},{2,0,1},{1,3,-1},{3,1,1},{4,6,1},{6,4,-1},{5,7,1},{7,5,-1}},
    {{0,3,1},{3,0,1},{1,2,1},{2,1,-1},{4,7,1},{7,4,-1},{5,6,-1},{6,5,1}},
    {{0,4,1},{4,0,1},{1,5,-1},{5,1,1},{2,6,-1},{6,2,1},{3,7,-1},{7,3,1}},
    {{0,5,1},{5,0,1},{1,4,1},{4,1,-1},{2,7,-1},{7,2,1},{3,6,1},{6,3,-1}},
    {{0,6,1},{6,0,1},{1,7,1},{7,1,-1},{2,4,1},{4,2,-1},{3,5,-1},{5,3,1}},
    {{0,7,1},{7,0,1},{1,6,-1},{6,1,1},{2,5,1},{5,2,-1},{3,4,1},{4,3,-1}},
  };
  // locals: 0=a, 1=b, 2=out
  Builder b;
  b.begin(3, 0, 3);
  b.locset(2); b.locset(1); b.locset(0);
  auto load = [&](u32 loc, int idx) {
    b.locget(loc);
    if (idx > 0) { b.lit(static_cast<u64>(idx * 8)); b.prim(Prim::add); }
    b.prim(Prim::ld64);
  };
  for (int k = 0; k < 8; ++k) {
    // Store value FIRST, then address for st64 (val addr -- )
    for (int t = 0; t < 8; ++t) {
      load(0, tbl[k][t].i);
      load(1, tbl[k][t].j);
      b.prim(Prim::mul);
      if (t == 0) {
        if (tbl[k][t].s < 0) b.prim(Prim::neg);
      } else {
        b.prim(tbl[k][t].s > 0 ? Prim::add : Prim::sub);
      }
    }
    b.locget(2);
    if (k > 0) { b.lit(static_cast<u64>(k * 8)); b.prim(Prim::add); }
    b.prim(Prim::st64);
  }
  b.ret();
  return b.finish();
}

// Word 4: put_u64_dec(x -- ) prints unsigned 64-bit integer as ASCII decimal.
Word make_put_u64_dec() {
  // locals: 0=x, 1=buf, 2=idx, 3=mark
  Builder b;
  b.begin(1, 0, 4);
  b.locset(0);
  b.locget(0); b.jz("zero");
  b.prim(Prim::mark); b.locset(3);
  b.lit(32); b.prim(Prim::alloc); b.locset(1);
  b.lit(0); b.locset(2);
  b.label("extract", {0, 0});
  b.locget(0); b.jz("emit");
  b.locget(0); b.lit(10); b.prim(Prim::modu); b.lit(48); b.prim(Prim::add);
  b.locget(1); b.locget(2); b.prim(Prim::add);
  b.prim(Prim::st8);
  b.locget(0); b.lit(10); b.prim(Prim::divu); b.locset(0);
  b.locget(2); b.lit(1); b.prim(Prim::add); b.locset(2);
  b.jmp("extract");
  b.label("emit", {0, 0});
  b.locget(2); b.jz("done");
  b.locget(2); b.lit(1); b.prim(Prim::sub); b.locset(2);
  b.locget(1); b.locget(2); b.prim(Prim::add); b.prim(Prim::ld8); b.prim(Prim::putb);
  b.jmp("emit");
  b.label("done", {0, 0});
  b.locget(3); b.prim(Prim::release);
  b.ret();
  b.label("zero", {0, 0});
  b.lit(48); b.prim(Prim::putb);
  b.ret();
  return b.finish();
}

Word make_main(u32 s_auth, u32 s_abst, u32 s_nl, u32 w_puts, u32 w_fail, u32 w_read, u32 w_omul, u32 w_putu) {
  constexpr u64 OCT_OFF = 120ULL;
  // Allocate 7 * 64 = 448 bytes for: A, B, C, AB, L, BC, R
  // locals: 0=A, 1=B, 2=C, 3=AB, 4=L, 5=BC, 6=R, 7=i, 8=v, 9=claimed, 10=noise, 11=acc, 12=prov_len, 13=prov_xor
  Builder b;
  b.begin(0, 0, 14);
  b.lit(64); b.prim(Prim::alloc); b.locset(0);
  b.lit(64); b.prim(Prim::alloc); b.locset(1);
  b.lit(64); b.prim(Prim::alloc); b.locset(2);
  b.lit(64); b.prim(Prim::alloc); b.locset(3);
  b.lit(64); b.prim(Prim::alloc); b.locset(4);
  b.lit(64); b.prim(Prim::alloc); b.locset(5);
  b.lit(64); b.prim(Prim::alloc); b.locset(6);
  b.lit(0); b.locset(13);

  auto read_vec = [&](u32 dst_loc, const std::string& lname) {
    b.lit(0); b.locset(7);
    b.label(lname, {0, 0});
    b.locget(7); b.lit(8); b.prim(Prim::eq); b.jnz(lname + "_done");
    b.call(w_read); b.locset(8);
    // Overflow guard: 0 <= enc <= 240  (|v_k| <= 120)
    b.lit(240); b.locget(8); b.prim(Prim::ltu); b.jnz("bad");
    // Mix provenance across all input coordinates
    b.locget(13); b.locget(8); b.prim(Prim::bxor); b.locset(13);
    // Store signed value (enc - 120) at dst[i]
    b.locget(8); b.lit(OCT_OFF); b.prim(Prim::sub);
    b.locget(dst_loc); b.locget(7); b.lit(8); b.prim(Prim::mul); b.prim(Prim::add);
    b.prim(Prim::st64);
    b.locget(7); b.lit(1); b.prim(Prim::add); b.locset(7);
    b.jmp(lname);
    b.label(lname + "_done", {0, 0});
  };
  read_vec(0, "rd_a");
  read_vec(1, "rd_b");
  read_vec(2, "rd_c");

  b.call(w_read); b.locset(9);  // claimed_assoc_sq
  b.call(w_read); b.locset(10); // noise_bound_sq
  b.locget(13); b.locget(9); b.prim(Prim::bxor); b.locget(10); b.prim(Prim::bxor);
  b.prim(Prim::provget); b.locset(12); b.prim(Prim::drop);

  // L = (A * B) * C
  b.locget(0); b.locget(1); b.locget(3); b.call(w_omul);
  b.locget(3); b.locget(2); b.locget(4); b.call(w_omul);
  // R = A * (B * C)
  b.locget(1); b.locget(2); b.locget(5); b.call(w_omul);
  b.locget(0); b.locget(5); b.locget(6); b.call(w_omul);

  // acc = sum_{k=0}^7 (L[k] - R[k])^2
  b.lit(0); b.locset(11);
  b.lit(0); b.locset(7);
  b.label("sum_loop", {0, 0});
  b.locget(7); b.lit(8); b.prim(Prim::eq); b.jnz("sum_done");
  b.locget(4); b.locget(7); b.lit(8); b.prim(Prim::mul); b.prim(Prim::add); b.prim(Prim::ld64);
  b.locget(6); b.locget(7); b.lit(8); b.prim(Prim::mul); b.prim(Prim::add); b.prim(Prim::ld64);
  b.prim(Prim::sub); b.prim(Prim::dup); b.prim(Prim::mul);
  b.locget(11); b.prim(Prim::add); b.locset(11);
  b.locget(7); b.lit(1); b.prim(Prim::add); b.locset(7);
  b.jmp("sum_loop");
  b.label("sum_done", {0, 0});

  // Verify exact associator squared norm
  b.locget(11); b.locget(9); b.prim(Prim::ne); b.jnz("bad");
  // Authorize iff noise_bound_sq < norm_sq (unsigned, both >= 0 and <= 3.9e17)
  b.locget(10); b.locget(11); b.prim(Prim::ltu); b.jnz("auth");
  b.jmp("abstain");

  b.label("auth", {0, 0});
  b.str(s_auth); b.call(w_puts);
  b.locget(12); b.call(w_putu);
  b.str(s_nl); b.call(w_puts);
  b.lit(0); b.prim(Prim::exit_);

  b.label("abstain", {0, 0});
  b.str(s_abst); b.call(w_puts);
  b.locget(12); b.call(w_putu);
  b.str(s_nl); b.call(w_puts);
  b.lit(2); b.prim(Prim::exit_);

  b.label("bad", {0, 0});
  b.call(w_fail); b.lit(1); b.prim(Prim::exit_);
  return b.finish();
}

} // namespace

int main(int argc, char** argv) {
  std::string out_path = (argc > 1) ? argv[1] : "demos/eeg_octonion_verdict/octonion_assoc_verify.spb";
  Prog pr;
  u32 s_inv = add_str(pr, "INVALID_ENCLOSURE\n");
  u32 s_auth = add_str(pr, "AUTHORIZED prov_len=");
  u32 s_abst = add_str(pr, "ABSTAIN_COLLINEAR_OR_NOISE prov_len=");
  u32 s_nl = add_str(pr, "\n");
  pr.words.push_back(make_puts());
  pr.words.push_back(make_fail(s_inv));
  pr.words.push_back(make_read_u64(1));
  pr.words.push_back(make_oct_mul());
  pr.words.push_back(make_put_u64_dec());
  pr.words.push_back(make_main(s_auth, s_abst, s_nl, 0, 1, 2, 3, 4));
  pr.main = 5;

  if (!self_check(pr)) {
    std::fprintf(stderr, "sporos_oct_assoc_gen: self_check FAILED\n");
    return 1;
  }
  auto bytes = encode(pr);
  FILE* f = std::fopen(out_path.c_str(), "wb");
  if (!f) { std::fprintf(stderr, "cannot write %s\n", out_path.c_str()); return 1; }
  std::fwrite(bytes.data(), 1, bytes.size(), f);
  std::fclose(f);
  std::printf("wrote %s (%zu bytes, self_check=OK)\n", out_path.c_str(), bytes.size());
  return 0;
}
