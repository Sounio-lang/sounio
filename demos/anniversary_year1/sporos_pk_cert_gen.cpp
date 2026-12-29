// sporos_pk_cert_gen.cpp: emits demos/anniversary_year1/pk_cert_verify.spb
//
// Generates a checker-valid Sporos bytecode verifier (SPR1 format,
// formal/Sporos/Bytecode.lean, Check.lean, Step.lean) for fixed-point
// Vancomycin PK interval certificates (micro-units S = 1_000_000, except
// age_yr which is unscaled).
//
// Locked PK formula (matching papers/vancomycin-epistemic-tdm/paper.md:87,
// examples/vancomycin_auc_epistemic.sio:52-57, and
// examples/vancomycin_auc_affine.sio:38-41):
//   Cockcroft-Gault: CrCl = (140 - age_yr) * weight / (72 * SCr)   [mL/min]
//   Matzke CL:       CL   = 0.695 * (CrCl * 0.06) + 0.05
//                         = (417 * CrCl + 500) / 10000             [L/h]
//   Steady-state:    AUC  = Dose24 / CL                            [mg*h/L]
//
// Wire format on stdin (15 ASCII unsigned decimal integers separated by
// whitespace, optional trailing whitespace, then EOF):
//   age_yr weight_u scr_lo_u scr_hi_u dose24_u
//   crcl_lo_u crcl_hi_u cl_lo_u cl_hi_u auc_lo_u auc_hi_u
//   ep_k_u al_95_u win_lo_u win_hi_u
//
// Exit codes & stdout:
//   0: AUTHORIZED prov_len=<P>\n
//   2: ABSTAIN_UNSAFE_WINDOW prov_len=<P>\n
//   1: INVALID_ENCLOSURE\n  or  INVALID_PROVENANCE\n
//
// Usage:
//   sporos_pk_cert_gen [output_path]
// Defaults to demos/anniversary_year1/pk_cert_verify.spb.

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

// Must match formal/Sporos/Bytecode.lean Prim.all in exact order.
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

struct Instr {
  Op op;
  Prim p = Prim::dup;
  u64 n = 0;
  std::string label_ref;
};

struct Height {
  u32 d = 0, a = 0;
  bool operator==(const Height&) const = default;
};

struct Word {
  u32 ins = 0, outs = 0, locals = 0;
  std::vector<Instr> code;
  std::vector<std::pair<u32, Height>> ann;
  std::optional<Height> lookup(u32 i) const {
    for (const auto& [k, h] : ann) if (k == i) return h;
    return std::nullopt;
  }
};

struct Prog {
  std::vector<Word> words;
  std::vector<std::vector<u8>> data;
  u32 main = 0;
};

// Independent self-check matching formal/Sporos/Check.lean.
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
    case Op::locset: return (h.d >= 1 && in.n < wd.locals) ? R{Height{h.d - 1, h.a}} : std::nullopt;
    case Op::jmp: {
      auto t = wd.lookup(static_cast<u32>(in.n));
      return (t && *t == h) ? R{none} : std::nullopt;
    }
    case Op::jz:
    case Op::jnz: {
      if (h.d < 1) return std::nullopt;
      auto t = wd.lookup(static_cast<u32>(in.n));
      Height h2{h.d - 1, h.a};
      return (t && *t == h2) ? R{h2} : std::nullopt;
    }
    case Op::call: {
      if (in.n >= pr.words.size()) return std::nullopt;
      const auto& c = pr.words[in.n];
      return c.ins <= h.d ? R{Height{h.d - c.ins + c.outs, h.a}} : std::nullopt;
    }
    case Op::ret: return (h == Height{wd.outs, 0}) ? R{none} : std::nullopt;
  }
  return std::nullopt;
}

std::vector<Height> infer(const Prog& pr, const Word& wd) {
  std::vector<Height> H;
  Height cur{wd.ins, 0};
  for (u32 i = 0; i < wd.code.size(); ++i) {
    Height h = wd.lookup(i).value_or(cur);
    auto r = hstep(pr, wd, h, wd.code[i]);
    Height nxt = (r && *r) ? **r : wd.lookup(i + 1).value_or(Height{0, 0});
    H.push_back(h);
    cur = nxt;
  }
  return H;
}

bool check_prog(const Prog& pr) {
  for (const auto& wd : pr.words) {
    auto H = infer(pr, wd);
    if (H.size() != wd.code.size() || wd.code.empty() || !(H[0] == Height{wd.ins, 0})) return false;
    for (u32 i = 0; i < wd.code.size(); ++i) {
      auto r = hstep(pr, wd, H[i], wd.code[i]);
      if (!r) return false;
      if (*r && !(i + 1 < wd.code.size() && H[i + 1] == **r)) return false;
    }
    for (const auto& [t, a] : wd.ann) {
      if (!(t < wd.code.size() && H[t] == a)) return false;
    }
  }
  return pr.main < pr.words.size() && pr.words[pr.main].ins == 0;
}

void push_le(std::vector<u8>& out, u64 v, int k) {
  for (int i = 0; i < k; ++i) out.push_back(static_cast<u8>((v >> (8 * i)) & 0xff));
}

std::vector<u8> encode(const Prog& p) {
  std::vector<u8> b = {'S', 'P', 'R', '1'};
  push_le(b, p.main, 4);
  push_le(b, p.words.size(), 4);
  push_le(b, p.data.size(), 4);
  for (const auto& d : p.data) {
    push_le(b, d.size(), 4);
    b.insert(b.end(), d.begin(), d.end());
  }
  for (const auto& w : p.words) {
    push_le(b, w.ins, 4);
    push_le(b, w.outs, 4);
    push_le(b, w.locals, 4);
    push_le(b, w.code.size(), 4);
    push_le(b, w.ann.size(), 4);
    for (const auto& ins : w.code) {
      switch (ins.op) {
        case Op::prim: b.push_back(static_cast<u8>(ins.p)); break;
        case Op::lit: b.push_back(0x80); push_le(b, ins.n, 8); break;
        case Op::str: b.push_back(0x81); push_le(b, ins.n, 4); break;
        case Op::pick: b.push_back(0x82); push_le(b, ins.n, 4); break;
        case Op::tor: b.push_back(0x83); break;
        case Op::fromr: b.push_back(0x84); break;
        case Op::rfetch: b.push_back(0x85); break;
        case Op::locget: b.push_back(0x86); push_le(b, ins.n, 4); break;
        case Op::locset: b.push_back(0x87); push_le(b, ins.n, 4); break;
        case Op::jmp: b.push_back(0x88); push_le(b, ins.n, 4); break;
        case Op::jz: b.push_back(0x89); push_le(b, ins.n, 4); break;
        case Op::jnz: b.push_back(0x8a); push_le(b, ins.n, 4); break;
        case Op::call: b.push_back(0x8b); push_le(b, ins.n, 4); break;
        case Op::ret: b.push_back(0x8c); break;
      }
    }
    for (const auto& [idx, h] : w.ann) {
      push_le(b, idx, 4);
      push_le(b, h.d, 4);
      push_le(b, h.a, 4);
    }
  }
  return b;
}

class WordBuilder {
 public:
  WordBuilder(u32 ins, u32 outs, u32 locals) : wd_{ins, outs, locals, {}, {}} {}

  void prim(Prim p) { wd_.code.push_back({Op::prim, p, 0, {}}); }
  void lit(u64 v) { wd_.code.push_back({Op::lit, Prim::dup, v, {}}); }
  void str(u32 i) { wd_.code.push_back({Op::str, Prim::dup, i, {}}); }
  void locget(u32 i) { wd_.code.push_back({Op::locget, Prim::dup, i, {}}); }
  void locset(u32 i) { wd_.code.push_back({Op::locset, Prim::dup, i, {}}); }
  void call(u32 w) { wd_.code.push_back({Op::call, Prim::dup, w, {}}); }
  void ret() { wd_.code.push_back({Op::ret, Prim::dup, 0, {}}); }

  void jmp(const std::string& lbl) {
    used_labels_.insert({lbl, true});
    wd_.code.push_back({Op::jmp, Prim::dup, 0, lbl});
  }
  void jz(const std::string& lbl) {
    used_labels_.insert({lbl, true});
    wd_.code.push_back({Op::jz, Prim::dup, 0, lbl});
  }
  void jnz(const std::string& lbl) {
    used_labels_.insert({lbl, true});
    wd_.code.push_back({Op::jnz, Prim::dup, 0, lbl});
  }

  // Defines a label at the next instruction index with its declared height.
  void label(const std::string& name, u32 d, u32 a = 0) {
    u32 idx = static_cast<u32>(wd_.code.size());
    if (labels_.contains(name)) {
      std::fprintf(stderr, "duplicate label: %s\n", name.c_str());
      std::exit(1);
    }
    labels_[name] = {idx, Height{d, a}};
    wd_.ann.push_back({idx, Height{d, a}});
  }

  Word finish() {
    for (auto& ins : wd_.code) {
      if (!ins.label_ref.empty()) {
        auto it = labels_.find(ins.label_ref);
        if (it == labels_.end()) {
          std::fprintf(stderr, "unresolved label: %s\n", ins.label_ref.c_str());
          std::exit(1);
        }
        ins.n = it->second.first;
      }
    }
    return std::move(wd_);
  }

 private:
  Word wd_;
  std::map<std::string, std::pair<u32, Height>> labels_;
  std::map<std::string, bool> used_labels_;
};

void add_data(Prog& pr, const std::string& s) {
  pr.data.emplace_back(s.begin(), s.end());
}

// Guard constants (all micro-units S = 1_000_000, except age_yr unscaled).
constexpr u64 kScale = 1'000'000ULL;
constexpr u64 kMaxField = 10'000'000'000ULL;   // 10^10 general field cap
constexpr u64 kMaxAge = 140ULL;                // age_yr < 140
constexpr u64 kMaxWeight = 500'000'000ULL;     // 500 kg
constexpr u64 kMaxScr = 100'000'000ULL;        // 100 mg/dL
constexpr u64 kMaxCrcl = 1'000'000'000ULL;     // 1000 mL/min (72*1e8*1e9 = 7.2e18 < 2^63)
constexpr u64 kMaxCl = 500'000'000ULL;         // 500 L/h (1e10*5e8 = 5e18 < 2^63)
constexpr u64 kEof = ~0ULL;

// Locked Matzke CL = 0.695 * (CrCl * 0.06) + 0.05 = (417 * CrCl + 500) / 10000 [L/h].
constexpr u64 kMatzkeSlope = 417ULL;
constexpr u64 kMatzkeInterceptU = 500'000'000ULL;  // 500 * S
constexpr u64 kMatzkeDenom = 10'000ULL;

Prog build_prog() {
  Prog pr;
  // Data items:
  //   0: "INVALID_ENCLOSURE\n"
  //   1: "INVALID_PROVENANCE\n"
  //   2: "AUTHORIZED prov_len="
  //   3: "ABSTAIN_UNSAFE_WINDOW prov_len="
  add_data(pr, "INVALID_ENCLOSURE\n");
  add_data(pr, "INVALID_PROVENANCE\n");
  add_data(pr, "AUTHORIZED prov_len=");
  add_data(pr, "ABSTAIN_UNSAFE_WINDOW prov_len=");

  constexpr u32 W_PUT_STR = 0;
  constexpr u32 W_PUT_DEC = 1;
  constexpr u32 W_IS_WS = 2;
  constexpr u32 W_IS_DIGIT = 3;
  constexpr u32 W_PARSE_FIELD = 4;
  constexpr u32 W_SKIP_EOF = 5;
  constexpr u32 W_MAIN = 6;

  // Word 0: put_str ( addr len -- )
  {
    WordBuilder b(2, 0, 3);  // locals: 0=addr, 1=len, 2=i
    b.locset(1);
    b.locset(0);
    b.lit(0);
    b.locset(2);
    b.label("loop", 0);
    b.locget(2);
    b.locget(1);
    b.prim(Prim::ltu);
    b.jz("done");
    b.locget(0);
    b.locget(2);
    b.prim(Prim::add);
    b.prim(Prim::ld8);
    b.prim(Prim::putb);
    b.locget(2);
    b.lit(1);
    b.prim(Prim::add);
    b.locset(2);
    b.jmp("loop");
    b.label("done", 0);
    b.ret();
    pr.words.push_back(b.finish());
  }

  // Word 1: put_dec_rec ( n -- ) prints unsigned 64-bit integer in ASCII decimal.
  // Recursion depth is bounded by 20 (digits of UINT64_MAX); uses zero heap memory.
  {
    WordBuilder b(1, 0, 1);  // local: 0=n
    b.locset(0);
    b.locget(0);
    b.lit(10);
    b.prim(Prim::ltu);
    b.jnz("base");
    b.locget(0);
    b.lit(10);
    b.prim(Prim::divu);
    b.call(W_PUT_DEC);
    b.label("base", 0);
    b.locget(0);
    b.lit(10);
    b.prim(Prim::modu);
    b.lit(48);
    b.prim(Prim::add);
    b.prim(Prim::putb);
    b.ret();
    pr.words.push_back(b.finish());
  }

  // Word 2: is_ws ( ch -- flag ), branchless check for ' ', '\n', '\t', '\r'.
  {
    WordBuilder b(1, 1, 1);  // local: 0=ch
    b.locset(0);
    b.locget(0); b.lit(32); b.prim(Prim::eq);
    b.locget(0); b.lit(10); b.prim(Prim::eq); b.prim(Prim::bor);
    b.locget(0); b.lit(9);  b.prim(Prim::eq); b.prim(Prim::bor);
    b.locget(0); b.lit(13); b.prim(Prim::eq); b.prim(Prim::bor);
    b.ret();
    pr.words.push_back(b.finish());
  }

  // Word 3: is_digit ( ch -- flag ), branchless check for '0' <= ch <= '9'.
  {
    WordBuilder b(1, 1, 0);
    b.prim(Prim::dup);
    b.lit(48);
    b.prim(Prim::swap);
    b.prim(Prim::leu);   // 48 <= ch
    b.prim(Prim::swap);
    b.lit(57);
    b.prim(Prim::leu);   // ch <= 57
    b.prim(Prim::band);
    b.ret();
    pr.words.push_back(b.finish());
  }

  // Word 4: parse_field ( -- val ok )
  // Skips leading whitespace, reads 1+ ASCII digits terminated by whitespace
  // or EOF, rejects non-digit/non-ws bytes, empty field, or value > 10^10.
  {
    WordBuilder b(0, 2, 2);  // locals: 0=acc, 1=ch
    b.label("skip_ws", 0);
    b.prim(Prim::getb);
    b.locset(1);
    b.locget(1);
    b.call(W_IS_WS);
    b.jnz("skip_ws");

    // First non-whitespace byte must be a digit (rejects EOF, '-', '.', letters, etc.).
    b.locget(1);
    b.call(W_IS_DIGIT);
    b.jz("fail");
    b.locget(1);
    b.lit(48);
    b.prim(Prim::sub);
    b.locset(0);

    b.label("loop_dig", 0);
    b.prim(Prim::getb);
    b.locset(1);
    b.locget(1);
    b.lit(kEof);
    b.prim(Prim::eq);
    b.jnz("ok");
    b.locget(1);
    b.call(W_IS_WS);
    b.jnz("ok");
    b.locget(1);
    b.call(W_IS_DIGIT);
    b.jz("fail");
    // Before this step acc <= 10^10, so acc * 10 + digit <= 10^11 + 9 << 2^64.
    b.locget(0);
    b.lit(10);
    b.prim(Prim::mul);
    b.locget(1);
    b.lit(48);
    b.prim(Prim::sub);
    b.prim(Prim::add);
    b.locset(0);
    // Reject if acc > kMaxField (i.e., kMaxField < acc).
    b.lit(kMaxField);
    b.locget(0);
    b.prim(Prim::ltu);
    b.jnz("fail");
    b.jmp("loop_dig");

    b.label("ok", 0);
    b.locget(0);
    b.lit(1);
    b.ret();

    b.label("fail", 0);
    b.lit(0);
    b.lit(0);
    b.ret();
    pr.words.push_back(b.finish());
  }

  // Word 5: skip_ws_expect_eof ( -- ok )
  {
    WordBuilder b(0, 1, 1);  // local: 0=ch
    b.label("loop", 0);
    b.prim(Prim::getb);
    b.locset(0);
    b.locget(0);
    b.lit(kEof);
    b.prim(Prim::eq);
    b.jnz("ok");
    b.locget(0);
    b.call(W_IS_WS);
    b.jz("fail");
    b.jmp("loop");
    b.label("ok", 0);
    b.lit(1);
    b.ret();
    b.label("fail", 0);
    b.lit(0);
    b.ret();
    pr.words.push_back(b.finish());
  }

  // Word 6: main ( -- )
  // Locals:
  //   0: age_yr     1: weight_u   2: scr_lo_u   3: scr_hi_u   4: dose24_u
  //   5: crcl_lo_u  6: crcl_hi_u  7: cl_lo_u    8: cl_hi_u    9: auc_lo_u
  //  10: auc_hi_u  11: ep_k_u    12: al_95_u   13: win_lo_u  14: win_hi_u
  //  15: rad_u     16: prov_len  17: in_win    18: margin_u  19: tmp_num
  {
    WordBuilder b(0, 0, 20);

    // 1. Parse all 15 unsigned decimal fields.
    for (u32 k = 0; k < 15; ++k) {
      b.call(W_PARSE_FIELD);
      b.jz("invalid_d1");
      b.locset(k);
    }
    b.call(W_SKIP_EOF);
    b.jz("invalid");

    // 2. Range, ordering, positivity, and overflow guards.
    // age_yr < 140
    b.locget(0); b.lit(kMaxAge); b.prim(Prim::ltu); b.jz("invalid");
    // 0 < weight_u <= 500_000_000
    b.locget(1); b.jz("invalid");
    b.locget(1); b.lit(kMaxWeight); b.prim(Prim::leu); b.jz("invalid");
    // 0 < scr_lo_u <= scr_hi_u <= 100_000_000
    b.locget(2); b.jz("invalid");
    b.locget(2); b.locget(3); b.prim(Prim::leu); b.jz("invalid");
    b.locget(3); b.lit(kMaxScr); b.prim(Prim::leu); b.jz("invalid");
    // 0 < dose24_u <= 10_000_000_000
    b.locget(4); b.jz("invalid");
    b.locget(4); b.lit(kMaxField); b.prim(Prim::leu); b.jz("invalid");
    // crcl_lo_u <= crcl_hi_u <= 1_000_000_000
    b.locget(5); b.locget(6); b.prim(Prim::leu); b.jz("invalid");
    b.locget(6); b.lit(kMaxCrcl); b.prim(Prim::leu); b.jz("invalid");
    // 0 < cl_lo_u <= cl_hi_u <= 500_000_000
    b.locget(7); b.jz("invalid");
    b.locget(7); b.locget(8); b.prim(Prim::leu); b.jz("invalid");
    b.locget(8); b.lit(kMaxCl); b.prim(Prim::leu); b.jz("invalid");
    // auc_lo_u <= auc_hi_u <= 10_000_000_000
    b.locget(9); b.locget(10); b.prim(Prim::leu); b.jz("invalid");
    b.locget(10); b.lit(kMaxField); b.prim(Prim::leu); b.jz("invalid");
    // ep_k_u <= 10_000_000_000, al_95_u <= 10_000_000_000
    b.locget(11); b.lit(kMaxField); b.prim(Prim::leu); b.jz("invalid");
    b.locget(12); b.lit(kMaxField); b.prim(Prim::leu); b.jz("invalid");
    // win_lo_u <= win_hi_u <= 10_000_000_000
    b.locget(13); b.locget(14); b.prim(Prim::leu); b.jz("invalid");
    b.locget(14); b.lit(kMaxField); b.prim(Prim::leu); b.jz("invalid");

    // 3a. Cockcroft-Gault cross-multiplication:
    //   cg_num = (140 - age_yr) * weight_u * 1_000_000  (<= 7e16)
    //   crcl_lo_u * (72 * scr_hi_u) <= cg_num           (<= 7.2e18 < 2^63)
    //   cg_num <= crcl_hi_u * (72 * scr_lo_u)           (<= 7.2e18 < 2^63)
    b.lit(kMaxAge); b.locget(0); b.prim(Prim::sub);
    b.locget(1); b.prim(Prim::mul);
    b.lit(kScale); b.prim(Prim::mul);
    b.locset(19);

    b.locget(5);
    b.lit(72); b.locget(3); b.prim(Prim::mul);
    b.prim(Prim::mul);
    b.locget(19);
    b.prim(Prim::leu);
    b.jz("invalid");

    b.locget(19);
    b.locget(6);
    b.lit(72); b.locget(2); b.prim(Prim::mul);
    b.prim(Prim::mul);
    b.prim(Prim::leu);
    b.jz("invalid");

    // 3b. Matzke clearance cross-multiplication (Option 1):
    //   CL = (417 * CrCl + 500) / 10000 [L/h]
    //   cl_lo_u * 10000 <= 417 * crcl_lo_u + 500_000_000   (<= 5e12)
    //   417 * crcl_hi_u + 500_000_000 <= cl_hi_u * 10000   (<= 5e12)
    b.locget(7); b.lit(kMatzkeDenom); b.prim(Prim::mul);
    b.lit(kMatzkeSlope); b.locget(5); b.prim(Prim::mul);
    b.lit(kMatzkeInterceptU); b.prim(Prim::add);
    b.prim(Prim::leu);
    b.jz("invalid");

    b.lit(kMatzkeSlope); b.locget(6); b.prim(Prim::mul);
    b.lit(kMatzkeInterceptU); b.prim(Prim::add);
    b.locget(8); b.lit(kMatzkeDenom); b.prim(Prim::mul);
    b.prim(Prim::leu);
    b.jz("invalid");

    // 3c. Steady-state AUC0-24 cross-multiplication:
    //   auc_num = dose24_u * 1_000_000     (<= 1e16)
    //   auc_lo_u * cl_hi_u <= auc_num      (<= 5e18 < 2^63)
    //   auc_num <= auc_hi_u * cl_lo_u      (<= 5e18 < 2^63)
    b.locget(4); b.lit(kScale); b.prim(Prim::mul);
    b.locset(19);

    b.locget(9); b.locget(8); b.prim(Prim::mul);
    b.locget(19);
    b.prim(Prim::leu);
    b.jz("invalid");

    b.locget(19);
    b.locget(10); b.locget(7); b.prim(Prim::mul);
    b.prim(Prim::leu);
    b.jz("invalid");

    // 4. Window authorization check:
    //   rad = ep_k_u + al_95_u   (<= 2e10)
    //   if rad <= auc_lo_u:
    //     margin = auc_lo_u - rad
    //     in_win = (win_lo_u <= margin) && (auc_hi_u + rad <= win_hi_u)
    b.locget(11); b.locget(12); b.prim(Prim::add);
    b.locset(15);
    b.lit(0); b.locset(17);
    b.lit(0); b.locset(18);

    b.locget(15); b.locget(9); b.prim(Prim::leu);
    b.jz("after_win");
    b.locget(9); b.locget(15); b.prim(Prim::sub);
    b.locset(18);
    b.locget(13); b.locget(18); b.prim(Prim::leu);
    b.locget(10); b.locget(15); b.prim(Prim::add);
    b.locget(14); b.prim(Prim::leu);
    b.prim(Prim::band);
    b.locset(17);

    // 5. Runtime provenance verification via provget: ( a -- a prov_len ).
    b.label("after_win", 0);
    b.locget(18);
    b.prim(Prim::provget);
    b.locset(16);
    b.prim(Prim::drop);
    b.locget(16);
    b.jz("invalid_prov");

    b.locget(17);
    b.jz("abstain");
    b.str(2);
    b.call(W_PUT_STR);
    b.locget(16);
    b.call(W_PUT_DEC);
    b.lit(10);
    b.prim(Prim::putb);
    b.lit(0);
    b.prim(Prim::exit_);

    b.label("abstain", 0);
    b.str(3);
    b.call(W_PUT_STR);
    b.locget(16);
    b.call(W_PUT_DEC);
    b.lit(10);
    b.prim(Prim::putb);
    b.lit(2);
    b.prim(Prim::exit_);

    b.label("invalid_prov", 0);
    b.str(1);
    b.call(W_PUT_STR);
    b.lit(1);
    b.prim(Prim::exit_);

    b.label("invalid_d1", 1);
    b.prim(Prim::drop);
    b.jmp("invalid");

    b.label("invalid", 0);
    b.str(0);
    b.call(W_PUT_STR);
    b.lit(1);
    b.prim(Prim::exit_);

    pr.words.push_back(b.finish());
  }

  pr.main = W_MAIN;
  return pr;
}

}  // namespace

int main(int argc, char** argv) {
  const char* out_path = argc >= 2 ? argv[1] : "demos/anniversary_year1/pk_cert_verify.spb";
  Prog pr = build_prog();
  if (!check_prog(pr)) {
    std::fputs("sporos_pk_cert_gen: internal error: generated program failed checkProg\n", stderr);
    return 1;
  }
  auto bytes = encode(pr);
  std::FILE* fp = std::fopen(out_path, "wb");
  if (!fp) {
    std::fprintf(stderr, "sporos_pk_cert_gen: cannot open %s for writing\n", out_path);
    return 1;
  }
  if (std::fwrite(bytes.data(), 1, bytes.size(), fp) != bytes.size()) {
    std::fprintf(stderr, "sporos_pk_cert_gen: short write to %s\n", out_path);
    std::fclose(fp);
    return 1;
  }
  std::fclose(fp);
  std::printf("wrote %s (%zu bytes, %zu words, %zu data items, checkProg=PASS)\n",
              out_path, bytes.size(), pr.words.size(), pr.data.size());
  return 0;
}
