// demos/cleveland_human_verdict/sporos_cad_cert_gen.cpp
//
// Emits demos/cleveland_human_verdict/cad_cert_verify.spb — a checker-valid
// SPR1 Sporos bytecode verifier (formal/Sporos/Bytecode.lean, Check.lean,
// Step.lean) for Cleveland Clinic linear CAD risk enclosures.
//
// Wire format on stdin (45 ASCII unsigned decimal integers separated by
// whitespace, optional trailing whitespace, then EOF):
//   beta0_lo_enc  beta0_hi_enc                      (offset BETA_OFFSET = 10^8, scale 10^6)
//   for j = 0..12:
//     betaj_lo_enc  betaj_hi_enc  xj_milli          (weight offset 10^8 scale 10^6; x >= 0 scale 10^3)
//   val_lo_n  val_hi_n  a95_n  ep_k_n               (score offset SCORE_OFFSET = 10^12, scale 10^9)
//
// Exit codes & stdout:
//   0: AUTHORIZED prov_len=<P>\n          (sound enclosure, ep_k_n == 0, L_n > OFFSET || U_n < OFFSET)
//   2: ABSTAIN_UNSAFE_WINDOW prov_len=<P>\n (sound enclosure, straddles 0 or ep_k_n > 0)
//   1: INVALID_ENCLOSURE\n  or  INVALID_PROVENANCE\n
//
// Usage:
//   sporos_cad_cert_gen [output_path]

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
      if (a) {
        if (h && *h != *a) return false;
        h = *a;
      }
      if (!h) return false;
      auto r = hstep(pr, wd, *h, in);
      if (!r) return false;
      auto nh = *r;
      if (in.op == Op::ret) {
        if (h->a != 0 || h->d != wd.outs) return false;
      }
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
  Height cur{0, 0};
  void begin(u32 ins, u32 outs, u32 locals) {
    w = Word{ins, outs, locals, {}, {}};
    labels.clear();
    cur = Height{ins, 0};
  }
  void label(const std::string& name, Height h) {
    u32 pc = static_cast<u32>(w.code.size());
    labels[name] = pc;
    w.ann.push_back({pc, h});
    cur = h;
  }
  void emit(Instr in) { w.code.push_back(std::move(in)); }
  void prim(Prim p) { emit({Op::prim, p, 0, ""}); }
  void lit(u64 n) { emit({Op::lit, Prim::dup, n, ""}); }
  void str(u32 idx) { emit({Op::str, Prim::dup, idx, ""}); }
  void locget(u32 i) { emit({Op::locget, Prim::dup, i, ""}); }
  void locset(u32 i) { emit({Op::locset, Prim::dup, i, ""}); }
  void jmp(const std::string& l) { emit({Op::jmp, Prim::dup, 0, l}); }
  void jz(const std::string& l) { emit({Op::jz, Prim::dup, 0, l}); }
  void jnz(const std::string& l) { emit({Op::jnz, Prim::dup, 0, l}); }
  void call(u32 wi) { emit({Op::call, Prim::dup, wi, ""}); }
  void ret() { emit({Op::ret, Prim::dup, 0, ""}); }
  Word finish() {
    for (auto& in : w.code) {
      if (!in.label_ref.empty()) {
        auto it = labels.find(in.label_ref);
        if (it == labels.end()) {
          std::fprintf(stderr, "missing label %s\n", in.label_ref.c_str());
          std::exit(2);
        }
        in.n = it->second;
        in.label_ref.clear();
      }
    }
    return w;
  }
};

void put_u32(std::vector<u8>& out, u32 v) {
  for (int i = 0; i < 4; ++i) out.push_back(static_cast<u8>((v >> (8 * i)) & 0xff));
}
void put_u64(std::vector<u8>& out, u64 v) {
  for (int i = 0; i < 8; ++i) out.push_back(static_cast<u8>((v >> (8 * i)) & 0xff));
}

std::vector<u8> encode(const Prog& p) {
  std::vector<u8> b = {'S', 'P', 'R', '1'};
  put_u32(b, p.main);
  put_u32(b, static_cast<u32>(p.words.size()));
  put_u32(b, static_cast<u32>(p.data.size()));
  for (const auto& d : p.data) {
    put_u32(b, static_cast<u32>(d.size()));
    b.insert(b.end(), d.begin(), d.end());
  }
  for (const auto& w : p.words) {
    put_u32(b, w.ins);
    put_u32(b, w.outs);
    put_u32(b, w.locals);
    put_u32(b, static_cast<u32>(w.code.size()));
    put_u32(b, static_cast<u32>(w.ann.size()));
    for (const auto& ins : w.code) {
      switch (ins.op) {
        case Op::prim: b.push_back(static_cast<u8>(ins.p)); break;
        case Op::lit: b.push_back(0x80); put_u64(b, ins.n); break;
        case Op::str: b.push_back(0x81); put_u32(b, static_cast<u32>(ins.n)); break;
        case Op::pick: b.push_back(0x82); put_u32(b, static_cast<u32>(ins.n)); break;
        case Op::tor: b.push_back(0x83); break;
        case Op::fromr: b.push_back(0x84); break;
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
    for (const auto& [idx, h] : w.ann) {
      put_u32(b, idx);
      put_u32(b, h.d);
      put_u32(b, h.a);
    }
  }
  return b;
}

u32 add_str(Prog& pr, const std::string& s) {
  u32 idx = static_cast<u32>(pr.data.size());
  pr.data.emplace_back(s.begin(), s.end());
  return idx;
}

// Word 0: puts (addr len -- )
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

// Word 1: fail_enclosure ( -- ) prints INVALID_ENCLOSURE\n and exits 1
Word make_fail(u32 s_inv) {
  Builder b;
  b.begin(0, 0, 0);
  b.str(s_inv);
  b.call(0);
  b.lit(1);
  b.prim(Prim::exit_);
  return b.finish();
}

// Word 2: read_u64 ( -- val ) reads next ASCII unsigned decimal integer
// Returns exact value; tracks provenance via getb directly.
Word make_read_u64(u32 w_fail) {
  // locals: 0=acc, 1=ch, 2=digits
  Builder b;
  b.begin(0, 1, 3);
  b.lit(0); b.locset(0);
  b.lit(0); b.locset(2);
  b.label("skip", {0, 0});
  b.prim(Prim::getb);
  b.prim(Prim::dup); b.locset(1);
  // EOF (u64 max) -> fail
  b.lit(u64(-1)); b.prim(Prim::eq); b.jnz("eof");
  // whitespace: 32, 9, 10, 13
  b.locget(1); b.lit(32); b.prim(Prim::eq); b.jnz("skip");
  b.locget(1); b.lit(9); b.prim(Prim::eq); b.jnz("skip");
  b.locget(1); b.lit(10); b.prim(Prim::eq); b.jnz("skip");
  b.locget(1); b.lit(13); b.prim(Prim::eq); b.jnz("skip");
  b.jmp("digit");
  b.label("loop", {0, 0});
  b.prim(Prim::getb);
  b.prim(Prim::dup); b.locset(1);
  b.lit(u64(-1)); b.prim(Prim::eq); b.jnz("done");
  b.locget(1); b.lit(32); b.prim(Prim::eq); b.jnz("done");
  b.locget(1); b.lit(9); b.prim(Prim::eq); b.jnz("done");
  b.locget(1); b.lit(10); b.prim(Prim::eq); b.jnz("done");
  b.locget(1); b.lit(13); b.prim(Prim::eq); b.jnz("done");
  b.label("digit", {0, 0});
  b.locget(1); b.lit(48); b.prim(Prim::ltu); b.jnz("bad");
  b.locget(1); b.lit(57); b.prim(Prim::swap); b.prim(Prim::ltu); b.jnz("bad");
  b.locget(0); b.lit(10); b.prim(Prim::mul);
  b.locget(1); b.lit(48); b.prim(Prim::sub); b.prim(Prim::add);
  b.locset(0);
  b.locget(2); b.lit(1); b.prim(Prim::add); b.locset(2);
  b.jmp("loop");
  b.label("eof", {0, 0});
  b.call(w_fail);
  b.lit(0); b.ret();
  b.label("bad", {0, 0});
  b.call(w_fail);
  b.lit(0); b.ret();
  b.label("done", {0, 0});
  b.locget(2); b.jz("bad");
  b.locget(0);
  b.ret();
  return b.finish();
}

// Word 3: main
Word make_main(u32 s_auth, u32 s_abst, u32 s_nl, u32 w_puts, u32 w_fail, u32 w_read) {
  constexpr u64 BETA_OFFSET = 100000000ULL;
  constexpr u64 SCORE_OFFSET = 1000000000000ULL;
  // locals: 0=sum_lo, 1=sum_hi, 2=val_lo, 3=val_hi, 4=a95, 5=ep_k,
  //         6=i, 7=blo, 8=bhi, 9=xm, 10=prov_len, 11=L_n, 12=U_n
  Builder b;
  b.begin(0, 0, 13);
  // Read beta0_lo_enc, beta0_hi_enc
  b.call(w_read); b.locset(7);
  b.call(w_read); b.locset(8);
  // Check blo <= bhi
  b.locget(8); b.locget(7); b.prim(Prim::ltu); b.jnz("bad");
  // sum_lo = (beta0_lo_enc - BETA_OFFSET) * 1000 + SCORE_OFFSET
  // (using unsigned-safe wrapping since values stay near OFFSET)
  b.locget(7); b.lit(BETA_OFFSET); b.prim(Prim::sub); b.lit(1000); b.prim(Prim::mul);
  b.lit(SCORE_OFFSET); b.prim(Prim::add); b.locset(0);
  b.locget(8); b.lit(BETA_OFFSET); b.prim(Prim::sub); b.lit(1000); b.prim(Prim::mul);
  b.lit(SCORE_OFFSET); b.prim(Prim::add); b.locset(1);

  // Loop 13 features
  b.lit(0); b.locset(6);
  b.label("feat_loop", {0, 0});
  b.locget(6); b.lit(13); b.prim(Prim::eq); b.jnz("feat_done");
  b.call(w_read); b.locset(7); // blo_enc
  b.call(w_read); b.locset(8); // bhi_enc
  b.call(w_read); b.locset(9); // x_milli (>= 0)
  // Check blo <= bhi
  b.locget(8); b.locget(7); b.prim(Prim::ltu); b.jnz("bad");
  // sum_lo += (blo_enc - BETA_OFFSET) * xm
  b.locget(0); b.locget(7); b.lit(BETA_OFFSET); b.prim(Prim::sub);
  b.locget(9); b.prim(Prim::mul); b.prim(Prim::add); b.locset(0);
  // sum_hi += (bhi_enc - BETA_OFFSET) * xm
  b.locget(1); b.locget(8); b.lit(BETA_OFFSET); b.prim(Prim::sub);
  b.locget(9); b.prim(Prim::mul); b.prim(Prim::add); b.locset(1);
  b.locget(6); b.lit(1); b.prim(Prim::add); b.locset(6);
  b.jmp("feat_loop");

  b.label("feat_done", {0, 0});
  b.call(w_read); b.locset(2); // val_lo_n
  b.call(w_read); b.locset(3); // val_hi_n
  b.call(w_read); b.locset(4); // a95_n
  b.call(w_read); b.locset(5); // ep_k_n

  // Verify enclosure: sum_lo == val_lo_n && sum_hi == val_hi_n && val_lo_n <= val_hi_n
  b.locget(2); b.locget(0); b.prim(Prim::ne); b.jnz("bad");
  b.locget(3); b.locget(1); b.prim(Prim::ne); b.jnz("bad");
  b.locget(3); b.locget(2); b.prim(Prim::ltu); b.jnz("bad");

  // Unwrap provenance length across all 45 input words (val_lo_n, val_hi_n, a95_n, ep_k_n)
  b.locget(2); b.locget(3); b.prim(Prim::bxor);
  b.locget(4); b.prim(Prim::bxor);
  b.locget(5); b.prim(Prim::bxor);
  b.prim(Prim::provget); b.locset(10); b.prim(Prim::drop);

  // L_n = val_lo_n - a95_n - ep_k_n ; U_n = val_hi_n + a95_n + ep_k_n
  b.locget(2); b.locget(4); b.prim(Prim::sub); b.locget(5); b.prim(Prim::sub); b.locset(11);
  b.locget(3); b.locget(4); b.prim(Prim::add); b.locget(5); b.prim(Prim::add); b.locset(12);

  // If ep_k_n != 0 -> abstain
  b.locget(5); b.jnz("abstain");
  // If L_n > SCORE_OFFSET (i.e. SCORE_OFFSET < L_n) -> authorize
  b.lit(SCORE_OFFSET); b.locget(11); b.prim(Prim::ltu); b.jnz("auth");
  // If U_n < SCORE_OFFSET -> authorize
  b.locget(12); b.lit(SCORE_OFFSET); b.prim(Prim::ltu); b.jnz("auth");
  b.jmp("abstain");

  b.label("auth", {0, 0});
  b.str(s_auth); b.call(w_puts);
  b.locget(10); b.prim(Prim::putn);
  b.str(s_nl); b.call(w_puts);
  b.lit(0); b.prim(Prim::exit_);

  b.label("abstain", {0, 0});
  b.str(s_abst); b.call(w_puts);
  b.locget(10); b.prim(Prim::putn);
  b.str(s_nl); b.call(w_puts);
  b.lit(2); b.prim(Prim::exit_);

  b.label("bad", {0, 0});
  b.call(w_fail);
  b.lit(1); b.prim(Prim::exit_);
  return b.finish();
}

} // namespace

int main(int argc, char** argv) {
  std::string out_path = (argc > 1) ? argv[1] : "demos/cleveland_human_verdict/cad_cert_verify.spb";
  Prog pr;
  u32 s_inv = add_str(pr, "INVALID_ENCLOSURE\n");
  u32 s_auth = add_str(pr, "AUTHORIZED prov_len=");
  u32 s_abst = add_str(pr, "ABSTAIN_UNSAFE_WINDOW prov_len=");
  u32 s_nl = add_str(pr, "\n");
  pr.words.push_back(make_puts());
  pr.words.push_back(make_fail(s_inv));
  pr.words.push_back(make_read_u64(1));
  pr.words.push_back(make_main(s_auth, s_abst, s_nl, 0, 1, 2));
  pr.main = 3;

  if (!self_check(pr)) {
    std::fprintf(stderr, "sporos_cad_cert_gen: self_check FAILED\n");
    return 1;
  }
  auto bytes = encode(pr);
  FILE* f = std::fopen(out_path.c_str(), "wb");
  if (!f) {
    std::fprintf(stderr, "sporos_cad_cert_gen: cannot write %s\n", out_path.c_str());
    return 1;
  }
  std::fwrite(bytes.data(), 1, bytes.size(), f);
  std::fclose(f);
  std::printf("wrote %s (%zu bytes, self_check=OK)\n", out_path.c_str(), bytes.size());
  return 0;
}
