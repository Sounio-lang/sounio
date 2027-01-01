// sporos_step_audit.cpp: independent Sporos checker, step-counting interpreter,
// and exact rational physical silicon bit-upset auditor.
//
// Follows formal/Sporos/{Bytecode,Check,Step}.lean (noPhys semantics, where
// provget observes a.p.length mod 2^64 and confget/demand observe confidence 0),
// and computes exact reduced rational bounds (using unsigned __int128 GCD) from:
//   - formal/Bootstrap/PDist.lean  (`p7 = [1/20000000, 1/5000000] = [5e-8, 2e-7]`)
//   - formal/Bootstrap/X86Int.lean (`baseline`: n * (cf.hi + cr.hi + cm.hi + cl.hi))
//   - formal/Bootstrap/TMR.lean    (`trun_err`: n * 3 * q^2; `witness`: n=1e6 -> 3/25000000)
//   - formal/Sporos/ShadowSub.lean (`lineage_sub_provenance`: d subseteq p)
//
// Usage:
//   sporos_step_audit <prog.spb> [cert_file ...]
//   sporos_step_audit --selftest [prog.spb]
//   sporos_step_audit --stdout-only <prog.spb> < cert_file
//   sporos_step_audit <prog.spb> < cert_file

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <optional>
#include <string>
#include <sys/ptrace.h>
#include <sys/user.h>
#include <sys/wait.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace {

using u8 = std::uint8_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using i64 = std::int64_t;
using u128 = unsigned __int128;

// ------------------------------------------------------------ exact rats ----

u128 gcd128(u128 a, u128 b) {
  while (b != 0) {
    u128 t = a % b;
    a = b;
    b = t;
  }
  return a;
}

std::string u128_str(u128 v) {
  if (v == 0) return "0";
  std::string s;
  while (v > 0) {
    s.push_back(static_cast<char>('0' + static_cast<int>(v % 10)));
    v /= 10;
  }
  std::reverse(s.begin(), s.end());
  return s;
}

struct Rat {
  u128 num;
  u128 den;
  Rat(u128 n, u128 d) {
    u128 g = gcd128(n, d);
    num = n / g;
    den = d / g;
  }
  std::string frac() const { return u128_str(num) + "/" + u128_str(den); }
  double approx() const { return static_cast<double>(num) / static_cast<double>(den); }
};

// Calibration interval p7 from formal/Bootstrap/PDist.lean:
//   def p7 : Iv := <1 / 20000000, 1 / 5000000>   ([5e-8, 2e-7])
constexpr u128 kQMaxDen = 5'000'000ULL;                     // q_max = 1 / 5_000_000 = 2e-7
constexpr u128 kTmrCoeffNum = 3ULL;
constexpr u128 kTmrCoeffDen = 25'000'000'000'000ULL;        // 3 * q_max^2 = 3 / (2.5e13) = 1.2e-13

// ---------------------------------------------------------------- syntax ----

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

constexpr int kPrims = static_cast<int>(Prim::count_);
struct Eff { int in, out; };

constexpr Eff eff(Prim p) {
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

enum class Op : u8 { prim, lit, str, pick, tor, fromr, rfetch, locget, locset, jmp, jz, jnz, call, ret };

struct Instr { Op op; Prim p; u64 n; };
struct Height { u64 d, a; bool operator==(const Height&) const = default; };
struct Word {
  u64 ins, outs, locals;
  std::vector<Instr> code;
  std::vector<std::pair<u64, Height>> ann;
  std::optional<Height> lookup(u64 i) const {
    for (const auto& [k, h] : ann) if (k == i) return h;
    return std::nullopt;
  }
};
struct Prog {
  std::vector<Word> words;
  std::vector<std::vector<u8>> data;
  u64 main = 0;
};

// -------------------------------------------------------------- decoding ----

struct Reader {
  const std::vector<u8>& b;
  std::size_t i = 0;
  bool le(int k, u64& out) {
    if (b.size() - i < static_cast<std::size_t>(k)) return false;
    out = 0;
    for (int j = 0; j < k; ++j) out |= static_cast<u64>(b[i + j]) << (8 * j);
    i += k;
    return true;
  }
};

bool dec_instr(Reader& r, Instr& out) {
  if (r.i >= r.b.size()) return false;
  u8 op = r.b[r.i++];
  if (op < kPrims) { out = {Op::prim, static_cast<Prim>(op), 0}; return true; }
  auto imm = [&](Op o, int k) { out = {o, Prim::dup, 0}; return r.le(k, out.n); };
  switch (op) {
    case 0x80: return imm(Op::lit, 8);
    case 0x81: return imm(Op::str, 4);
    case 0x82: return imm(Op::pick, 4);
    case 0x83: out = {Op::tor, Prim::dup, 0}; return true;
    case 0x84: out = {Op::fromr, Prim::dup, 0}; return true;
    case 0x85: out = {Op::rfetch, Prim::dup, 0}; return true;
    case 0x86: return imm(Op::locget, 4);
    case 0x87: return imm(Op::locset, 4);
    case 0x88: return imm(Op::jmp, 4);
    case 0x89: return imm(Op::jz, 4);
    case 0x8a: return imm(Op::jnz, 4);
    case 0x8b: return imm(Op::call, 4);
    case 0x8c: out = {Op::ret, Prim::dup, 0}; return true;
    default: return false;
  }
}

std::optional<Prog> decode(const std::vector<u8>& b) {
  if (b.size() < 4 || b[0] != 'S' || b[1] != 'P' || b[2] != 'R' || b[3] != '1') return std::nullopt;
  Reader r{b, 4};
  Prog p;
  u64 nw = 0, nd = 0;
  if (!r.le(4, p.main) || !r.le(4, nw) || !r.le(4, nd)) return std::nullopt;
  for (u64 k = 0; k < nd; ++k) {
    u64 len = 0;
    if (!r.le(4, len) || b.size() - r.i < len) return std::nullopt;
    p.data.emplace_back(b.begin() + r.i, b.begin() + r.i + len);
    r.i += len;
  }
  for (u64 k = 0; k < nw; ++k) {
    Word w;
    u64 nc = 0, na = 0;
    if (!r.le(4, w.ins) || !r.le(4, w.outs) || !r.le(4, w.locals) || !r.le(4, nc) || !r.le(4, na))
      return std::nullopt;
    for (u64 j = 0; j < nc; ++j) {
      Instr in{};
      if (!dec_instr(r, in)) return std::nullopt;
      w.code.push_back(in);
    }
    for (u64 j = 0; j < na; ++j) {
      u64 idx = 0, d = 0, a = 0;
      if (!r.le(4, idx) || !r.le(4, d) || !r.le(4, a)) return std::nullopt;
      w.ann.push_back({idx, {d, a}});
    }
    p.words.push_back(std::move(w));
  }
  if (r.i != b.size()) return std::nullopt;
  return p;
}

// --------------------------------------------------------------- checker ----

std::optional<std::optional<Height>> hstep(const Prog& pr, const Word& wd, Height h, const Instr& in) {
  using R = std::optional<std::optional<Height>>;
  std::optional<Height> none;
  switch (in.op) {
    case Op::prim: {
      auto e = eff(in.p);
      if (static_cast<u64>(e.in) > h.d) return std::nullopt;
      if (in.p == Prim::exit_) return R{none};
      return R{Height{h.d - e.in + e.out, h.a}};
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
      auto t = wd.lookup(in.n);
      return (t && *t == h) ? R{none} : std::nullopt;
    }
    case Op::jz:
    case Op::jnz: {
      if (h.d < 1) return std::nullopt;
      auto t = wd.lookup(in.n);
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
  for (u64 i = 0; i < wd.code.size(); ++i) {
    Height h = wd.lookup(i).value_or(cur);
    auto r = hstep(pr, wd, h, wd.code[i]);
    Height nxt = (r && *r) ? **r : wd.lookup(i + 1).value_or(Height{0, 0});
    H.push_back(h);
    cur = nxt;
  }
  return H;
}

bool check_word(const Prog& pr, const Word& wd, const std::vector<Height>& H) {
  if (H.size() != wd.code.size() || wd.code.empty() || !(H[0] == Height{wd.ins, 0})) return false;
  for (u64 i = 0; i < wd.code.size(); ++i) {
    auto r = hstep(pr, wd, H[i], wd.code[i]);
    if (!r) return false;
    if (*r && !(i + 1 < wd.code.size() && H[i + 1] == **r)) return false;
  }
  for (const auto& [t, a] : wd.ann) {
    if (!(t < wd.code.size() && H[t] == a)) return false;
  }
  return true;
}

bool check_prog(const Prog& pr) {
  for (const auto& wd : pr.words) {
    if (!check_word(pr, wd, infer(pr, wd))) return false;
  }
  return pr.main < pr.words.size() && pr.words[pr.main].ins == 0;
}

// ------------------------------------------------------------- semantics ----

// Exact deduplicated Origin set (mirrors formal/Sporos/Core.lean:Origin under noPhys, core=0).
struct OriginKey {
  int32_t inp;   // -1 for none, >= 0 for input byte index
  uint32_t word;
  uint32_t ins;
  bool operator==(const OriginKey& o) const {
    return inp == o.inp && word == o.word && ins == o.ins;
  }
};

struct OrigSet {
  std::vector<u64> words;
  void or_with(const OrigSet& o) {
    if (o.words.size() > words.size()) words.resize(o.words.size(), 0);
    for (std::size_t i = 0; i < o.words.size(); ++i) words[i] |= o.words[i];
  }
  void set_bit(std::size_t id) {
    std::size_t w = id >> 6;
    if (w >= words.size()) words.resize(w + 1, 0);
    words[w] |= (u64{1} << (id & 63));
  }
  std::size_t count() const {
    std::size_t total = 0;
    for (u64 v : words) total += static_cast<std::size_t>(__builtin_popcountll(v));
    return total;
  }
};

struct Val {
  u64 w;
  u64 p;        // provenance list length mod 2^64 (matches SporosProvLen / sporos_fast / sporos_vm)
  u32 oid = 0;  // index into OriginPool (0 = empty set)
};
struct Frame { u64 word, pc; std::vector<Val> locs; };

enum class Err { underflow, auxUnderflow, badLocal, badJump, badWord, noFrame, bounds, divZero, badTable, demand };

const char* err_name(Err e) {
  switch (e) {
    case Err::underflow: return "underflow"; case Err::auxUnderflow: return "aux-underflow";
    case Err::badLocal: return "bad-local"; case Err::badJump: return "bad-jump";
    case Err::badWord: return "bad-word"; case Err::noFrame: return "no-frame";
    case Err::bounds: return "bounds"; case Err::divZero: return "div-zero";
    case Err::badTable: return "bad-table"; case Err::demand: return "demand";
  }
  return "?";
}

struct RunResult {
  bool ok = false;
  int exit_code = 1;
  Err err = Err::underflow;
  u64 steps = 0;
  u64 provget_calls = 0;
  u64 last_prov_len = 0;
  u64 distinct_origins = 0;
  u64 distinct_input_bytes = 0;
  u64 total_input_bytes = 0;
  bool saw_provget = false;
  std::vector<u8> out;
};

static inline i64 sgn(u64 x) { return static_cast<i64>(x); }

// Exact entry address of the 38-byte TMR majority voter in bootstrap/model/sporos_vm
// (formal/Bootstrap/SporosVmBinData.lean:2760).
constexpr u64 kLVmVoteRip = 0x40024aULL;

RunResult run_prog(const Prog& pr, const std::vector<u8>& input, u64 msize = (1ull << 24)) {
  RunResult rr;
  rr.total_input_bytes = input.size();
  std::vector<Val> ds, aux;
  std::vector<Frame> rs;
  std::vector<u8> memw(static_cast<std::size_t>(msize), 0);
  std::vector<u64> memp(static_cast<std::size_t>(msize), 0);
  std::vector<u32> mem_oid(static_cast<std::size_t>(msize), 0);
  std::vector<OrigSet> pool;
  pool.emplace_back();  // 0 = empty set
  std::vector<OriginKey> origins;
  auto intern_origin = [&](int32_t inp, uint32_t word, uint32_t ins) -> std::size_t {
    for (std::size_t i = 0; i < origins.size(); ++i) {
      if (origins[i].inp == inp && origins[i].word == word && origins[i].ins == ins) {
        return i;
      }
    }
    std::size_t id = origins.size();
    origins.push_back({inp, word, ins});
    return id;
  };
  auto make_oid = [&](const OrigSet& s) -> u32 {
    u32 id = static_cast<u32>(pool.size());
    pool.push_back(s);
    return id;
  };
  auto merge_oid = [&](u32 a, u32 b) -> u32 {
    if (a == 0) return b;
    if (b == 0 || a == b) return a;
    OrigSet s = pool[a];
    s.or_with(pool[b]);
    return make_oid(s);
  };
  auto add_bit_oid = [&](u32 base, std::size_t bit) -> u32 {
    OrigSet s = pool[base];
    s.set_bit(bit);
    return make_oid(s);
  };
  auto count_input_bytes = [&](u32 oid) -> u64 {
    u64 c = 0;
    const auto& ws = pool[oid].words;
    for (std::size_t wi = 0; wi < ws.size(); ++wi) {
      u64 v = ws[wi];
      while (v != 0) {
        int b = __builtin_ctzll(v);
        std::size_t idx = (wi << 6) + static_cast<std::size_t>(b);
        if (idx < origins.size() && origins[idx].inp >= 0) ++c;
        v &= (v - 1);
      }
    }
    return c;
  };

  std::vector<std::vector<std::pair<u64, Val>>> tabs;
  u64 hp = 0;
  for (const auto& d : pr.data) {
    for (u8 b : d) {
      if (hp < msize) memw[static_cast<std::size_t>(hp)] = b;
      ++hp;
    }
  }
  std::size_t ipos = 0;
  u64 pc_prov = 0;
  u32 pc_oid = 0;
  rs.push_back({pr.main, 0, std::vector<Val>(pr.words[pr.main].locals, Val{0, 0, 0})});

  auto inb = [&](u64 a, u64 n) { return a <= msize && n <= msize - a; };

  for (;;) {
    if (rs.empty()) { rr.err = Err::noFrame; return rr; }
    Frame& f = rs.back();
    if (f.word >= pr.words.size()) { rr.err = Err::badJump; return rr; }
    const Word& wd = pr.words[f.word];
    if (f.pc >= wd.code.size()) { rr.err = Err::badJump; return rr; }
    const Instr& in = wd.code[f.pc];
    ++rr.steps;
    const u32 cur_word = static_cast<u32>(f.word);
    const u32 cur_ins = static_cast<u32>(f.pc);
    std::size_t o_id = intern_origin(-1, cur_word, cur_ins);
    u32 pc_plus_o = add_bit_oid(pc_oid, o_id);
    auto tag = [&](Val v) { return Val{v.w, v.p + pc_prov + 1, merge_oid(v.oid, pc_plus_o)}; };

    switch (in.op) {
      case Op::prim: {
        auto e = eff(in.p);
        if (ds.size() < static_cast<std::size_t>(e.in)) { rr.err = Err::underflow; return rr; }
        Val a0{}, a1{}, a2{}, a3{};
        std::size_t n = ds.size();
        if (e.in > 0) a0 = ds[n - 1];
        if (e.in > 1) a1 = ds[n - 2];
        if (e.in > 2) a2 = ds[n - 3];
        if (e.in > 3) a3 = ds[n - 4];
        const u64 q = (e.in > 0 ? a0.p : 0) + (e.in > 1 ? a1.p : 0) +
                      (e.in > 2 ? a2.p : 0) + (e.in > 3 ? a3.p : 0) + pc_prov + 1;
        OrigSet qs = pool[pc_plus_o];
        if (e.in > 0) qs.or_with(pool[a0.oid]);
        if (e.in > 1) qs.or_with(pool[a1.oid]);
        if (e.in > 2) qs.or_with(pool[a2.oid]);
        if (e.in > 3) qs.or_with(pool[a3.oid]);
        const u32 q_oid = make_oid(qs);
        auto mk = [&](u64 w) { return Val{w, q, q_oid}; };
        std::vector<Val> res;

        auto ld = [&](u64 addr, int k, Val& out) -> bool {
          if (!inb(addr, k)) return false;
          u64 v = 0, pm = 0;
          OrigSet os = qs;
          for (int i = k - 1; i >= 0; --i) v = v * 256 + memw[addr + i];
          for (int i = 0; i < k; ++i) {
            pm += memp[addr + i];
            if (mem_oid[addr + i] != 0) os.or_with(pool[mem_oid[addr + i]]);
          }
          out = Val{v, q + pm, make_oid(os)};
          return true;
        };
        auto st = [&](u64 addr, int k, u64 v) -> bool {
          if (!inb(addr, k)) return false;
          for (int i = 0; i < k; ++i) {
            memw[addr + i] = static_cast<u8>(v >> (8 * i));
            memp[addr + i] = q;
            mem_oid[addr + i] = q_oid;
          }
          return true;
        };

        switch (in.p) {
          case Prim::dup: res = {tag(a0), tag(a0)}; break;
          case Prim::drop: break;
          case Prim::swap: res = {tag(a1), tag(a0)}; break;
          case Prim::over: res = {tag(a1), tag(a0), tag(a1)}; break;
          case Prim::rot: res = {tag(a2), tag(a0), tag(a1)}; break;
          case Prim::nip: res = {tag(a0)}; break;
          case Prim::tuck: res = {tag(a0), tag(a1), tag(a0)}; break;
          case Prim::add: res = {mk(a1.w + a0.w)}; break;
          case Prim::sub: res = {mk(a1.w - a0.w)}; break;
          case Prim::mul: res = {mk(a1.w * a0.w)}; break;
          case Prim::divu: if (a0.w == 0) { rr.err = Err::divZero; return rr; } res = {mk(a1.w / a0.w)}; break;
          case Prim::modu: if (a0.w == 0) { rr.err = Err::divZero; return rr; } res = {mk(a1.w % a0.w)}; break;
          case Prim::divs:
            if (a0.w == 0) { rr.err = Err::divZero; return rr; }
            res = {mk((sgn(a1.w) == INT64_MIN && sgn(a0.w) == -1) ? a1.w : static_cast<u64>(sgn(a1.w) / sgn(a0.w)))};
            break;
          case Prim::mods:
            if (a0.w == 0) { rr.err = Err::divZero; return rr; }
            res = {mk((sgn(a0.w) == -1) ? 0 : static_cast<u64>(sgn(a1.w) % sgn(a0.w)))};
            break;
          case Prim::neg: res = {mk(0 - a0.w)}; break;
          case Prim::band: res = {mk(a1.w & a0.w)}; break;
          case Prim::bor: res = {mk(a1.w | a0.w)}; break;
          case Prim::bxor: res = {mk(a1.w ^ a0.w)}; break;
          case Prim::bnot: res = {mk(~a0.w)}; break;
          case Prim::shl: res = {mk(a1.w << (a0.w % 64))}; break;
          case Prim::shr: res = {mk(a1.w >> (a0.w % 64))}; break;
          case Prim::sar: res = {mk(static_cast<u64>(sgn(a1.w) >> (a0.w % 64)))}; break;
          case Prim::eq: res = {mk(a1.w == a0.w)}; break;
          case Prim::ne: res = {mk(a1.w != a0.w)}; break;
          case Prim::ltu: res = {mk(a1.w < a0.w)}; break;
          case Prim::lts: res = {mk(sgn(a1.w) < sgn(a0.w))}; break;
          case Prim::leu: res = {mk(a1.w <= a0.w)}; break;
          case Prim::les: res = {mk(sgn(a1.w) <= sgn(a0.w))}; break;
          case Prim::ld8: case Prim::ld16: case Prim::ld32: case Prim::ld64: {
            int k = in.p == Prim::ld8 ? 1 : in.p == Prim::ld16 ? 2 : in.p == Prim::ld32 ? 4 : 8;
            Val v{};
            if (!ld(a0.w, k, v)) { rr.err = Err::bounds; return rr; }
            res = {v};
            break;
          }
          case Prim::st8: case Prim::st16: case Prim::st32: case Prim::st64: {
            int k = in.p == Prim::st8 ? 1 : in.p == Prim::st16 ? 2 : in.p == Prim::st32 ? 4 : 8;
            if (!st(a0.w, k, a1.w)) { rr.err = Err::bounds; return rr; }
            break;
          }
          case Prim::copy: {
            u64 nn = a0.w, dst = a1.w, src = a2.w;
            if (!(inb(src, nn) && inb(dst, nn))) { rr.err = Err::bounds; return rr; }
            std::vector<u8> tw(memw.begin() + src, memw.begin() + src + nn);
            std::vector<u64> tp(memp.begin() + src, memp.begin() + src + nn);
            std::vector<u32> to(mem_oid.begin() + src, mem_oid.begin() + src + nn);
            for (u64 i = 0; i < nn; ++i) {
              memw[dst + i] = tw[i];
              memp[dst + i] = tp[i] + q;
              mem_oid[dst + i] = merge_oid(to[i], q_oid);
            }
            break;
          }
          case Prim::fill: {
            u64 b = a0.w, nn = a1.w, dst = a2.w;
            if (!inb(dst, nn)) { rr.err = Err::bounds; return rr; }
            for (u64 i = 0; i < nn; ++i) {
              memw[dst + i] = static_cast<u8>(b);
              memp[dst + i] = q;
              mem_oid[dst + i] = q_oid;
            }
            break;
          }
          case Prim::mcmp: {
            u64 nn = a0.w, y = a1.w, x = a2.w;
            if (!(inb(x, nn) && inb(y, nn))) { rr.err = Err::bounds; return rr; }
            bool eq = true;
            u64 pm = 0;
            OrigSet os = qs;
            for (u64 i = 0; i < nn; ++i) {
              eq = eq && memw[x + i] == memw[y + i];
              pm += memp[x + i] + memp[y + i];
              if (mem_oid[x + i] != 0) os.or_with(pool[mem_oid[x + i]]);
              if (mem_oid[y + i] != 0) os.or_with(pool[mem_oid[y + i]]);
            }
            res = {Val{eq, q + pm, make_oid(os)}};
            break;
          }
          case Prim::alloc:
            if (!inb(hp, a0.w)) { rr.err = Err::bounds; return rr; }
            res = {mk(hp)};
            hp += a0.w;
            break;
          case Prim::mark: res = {mk(hp)}; break;
          case Prim::release:
            if (a0.w > hp) { rr.err = Err::bounds; return rr; }
            hp = a0.w;
            break;
          case Prim::streq: {
            u64 l2 = a0.w, ad2 = a1.w, l1 = a2.w, ad1 = a3.w;
            if (!(inb(ad1, l1) && inb(ad2, l2))) { rr.err = Err::bounds; return rr; }
            bool eq = l1 == l2;
            u64 pm = 0;
            OrigSet os = qs;
            if (l1 == l2) {
              for (u64 i = 0; i < l1; ++i) {
                eq = eq && memw[ad1 + i] == memw[ad2 + i];
                pm += memp[ad1 + i] + memp[ad2 + i];
                if (mem_oid[ad1 + i] != 0) os.or_with(pool[mem_oid[ad1 + i]]);
                if (mem_oid[ad2 + i] != 0) os.or_with(pool[mem_oid[ad2 + i]]);
              }
            }
            res = {Val{eq, q + pm, make_oid(os)}};
            break;
          }
          case Prim::strhash: {
            u64 l = a0.w, ad = a1.w;
            if (!inb(ad, l)) { rr.err = Err::bounds; return rr; }
            u64 h = 14695981039346656037ull, pm = 0;
            OrigSet os = qs;
            for (u64 i = 0; i < l; ++i) {
              h = (h ^ memw[ad + i]) * 1099511628211ull;
              pm += memp[ad + i];
              if (mem_oid[ad + i] != 0) os.or_with(pool[mem_oid[ad + i]]);
            }
            res = {Val{h, q + pm, make_oid(os)}};
            break;
          }
          case Prim::tnew: res = {mk(tabs.size())}; tabs.emplace_back(); break;
          case Prim::tput: {
            Val v = a0;
            u64 k = a1.w, tb = a2.w;
            if (tb >= tabs.size()) { rr.err = Err::badTable; return rr; }
            tabs[tb].push_back({k, Val{v.w, v.p + q, merge_oid(v.oid, q_oid)}});
            break;
          }
          case Prim::tget: {
            u64 k = a0.w, tb = a1.w;
            if (tb >= tabs.size()) { rr.err = Err::badTable; return rr; }
            bool found = false;
            for (auto it = tabs[tb].rbegin(); it != tabs[tb].rend(); ++it) {
              if (it->first == k) {
                res = {mk(1), Val{it->second.w, it->second.p + q, merge_oid(it->second.oid, q_oid)}};
                found = true;
                break;
              }
            }
            if (!found) res = {mk(0), mk(0)};
            break;
          }
          case Prim::getb:
            if (ipos >= input.size()) res = {mk(~0ull)};
            else {
              std::size_t oi = intern_origin(static_cast<int32_t>(ipos), cur_word, cur_ins);
              res = {Val{input[ipos++], pc_prov + 1, add_bit_oid(pc_oid, oi)}};
            }
            break;
          case Prim::putb: rr.out.push_back(static_cast<u8>(a0.w)); break;
          case Prim::putn:
            for (int i = 0; i < 8; ++i) rr.out.push_back(static_cast<u8>(a0.w >> (8 * i)));
            break;
          case Prim::exit_:
            rr.ok = true;
            rr.exit_code = static_cast<int>(a0.w % 256);
            return rr;
          case Prim::clock:
          case Prim::core:
          case Prim::sensor:
            res = {mk(0)};
            break;
          case Prim::provget:
            rr.saw_provget = true;
            ++rr.provget_calls;
            rr.last_prov_len = a0.p;
            rr.distinct_origins = static_cast<u64>(pool[a0.oid].count());
            rr.distinct_input_bytes = count_input_bytes(a0.oid);
            res = {mk(a0.p), tag(a0)};
            break;
          case Prim::confget:
            res = {mk(0), tag(a0)};
            break;
          case Prim::demand:
            if (0 < a0.w) { rr.err = Err::demand; return rr; }
            res = {tag(a1)};
            break;
          default: rr.err = Err::underflow; return rr;
        }
        ds.resize(n - e.in);
        for (auto it = res.rbegin(); it != res.rend(); ++it) ds.push_back(*it);
        f.pc += 1;
        break;
      }
      case Op::lit:
        ds.push_back({in.n, pc_prov + 1, pc_plus_o});
        f.pc += 1;
        break;
      case Op::str: {
        if (in.n >= pr.data.size()) { rr.err = Err::bounds; return rr; }
        u64 addr = 0;
        for (u64 i = 0; i < in.n; ++i) addr += pr.data[i].size();
        ds.push_back({addr, pc_prov + 1, pc_plus_o});
        ds.push_back({pr.data[in.n].size(), pc_prov + 1, pc_plus_o});
        f.pc += 1;
        break;
      }
      case Op::pick:
        if (in.n >= ds.size()) { rr.err = Err::underflow; return rr; }
        ds.push_back(tag(ds[ds.size() - 1 - in.n]));
        f.pc += 1;
        break;
      case Op::tor:
        if (ds.empty()) { rr.err = Err::underflow; return rr; }
        aux.push_back(tag(ds.back()));
        ds.pop_back();
        f.pc += 1;
        break;
      case Op::fromr:
        if (aux.empty()) { rr.err = Err::auxUnderflow; return rr; }
        ds.push_back(tag(aux.back()));
        aux.pop_back();
        f.pc += 1;
        break;
      case Op::rfetch:
        if (aux.empty()) { rr.err = Err::auxUnderflow; return rr; }
        ds.push_back(tag(aux.back()));
        f.pc += 1;
        break;
      case Op::locget:
        if (in.n >= f.locs.size()) { rr.err = Err::badLocal; return rr; }
        ds.push_back(tag(f.locs[in.n]));
        f.pc += 1;
        break;
      case Op::locset:
        if (ds.empty()) { rr.err = Err::underflow; return rr; }
        if (in.n >= f.locs.size()) { rr.err = Err::badLocal; return rr; }
        f.locs[in.n] = tag(ds.back());
        ds.pop_back();
        f.pc += 1;
        break;
      case Op::jmp:
        f.pc = in.n;
        break;
      case Op::jz:
      case Op::jnz: {
        if (ds.empty()) { rr.err = Err::underflow; return rr; }
        Val c = ds.back();
        ds.pop_back();
        pc_prov = pc_prov + c.p + 1;
        pc_oid = merge_oid(pc_plus_o, c.oid);
        bool zero = (c.w == 0);
        f.pc = ((in.op == Op::jz) == zero) ? in.n : f.pc + 1;
        break;
      }
      case Op::call: {
        if (in.n >= pr.words.size()) { rr.err = Err::badWord; return rr; }
        const Word& c = pr.words[in.n];
        if (ds.size() < c.ins) { rr.err = Err::underflow; return rr; }
        f.pc += 1;
        rs.push_back({in.n, 0, std::vector<Val>(c.locals, Val{0, pc_prov + 1, pc_plus_o})});
        break;
      }
      case Op::ret:
        if (rs.size() <= 1) {
          rr.ok = true;
          rr.exit_code = 0;
          return rr;
        }
        rs.pop_back();
        break;
    }
  }
}

// ------------------------------------------------------------------- I/O ----

std::vector<u8> read_all(std::FILE* fp) {
  std::vector<u8> v;
  u8 buf[1 << 16];
  std::size_t k;
  while ((k = std::fread(buf, 1, sizeof buf, fp)) > 0) v.insert(v.end(), buf, buf + k);
  return v;
}

std::string escape_stdout(const std::vector<u8>& out) {
  std::string s;
  for (u8 c : out) {
    if (c == '\n') s += "\\n";
    else if (c == '\r') s += "\\r";
    else if (c == '\t') s += "\\t";
    else if (c >= 32 && c <= 126) s.push_back(static_cast<char>(c));
    else {
      char tmp[8];
      std::snprintf(tmp, sizeof tmp, "\\x%02x", c);
      s += tmp;
    }
  }
  return s;
}

struct X86Trace {
  bool ok = false;
  int exit_code = -1;
  u64 x86_steps_total = 0;
  u64 x86_steps_post_first_vote = 0;
  u64 l_vm_vote_calls = 0;
  std::vector<u8> out;
};

X86Trace trace_x86_vm(const char* vm_elf, const char* prog_path, const char* cert_path) {
  X86Trace tr;
  int out_pipe[2];
  if (pipe(out_pipe) != 0) return tr;
  int in_fd = open(cert_path, O_RDONLY);
  if (in_fd < 0) {
    close(out_pipe[0]);
    close(out_pipe[1]);
    return tr;
  }

  pid_t pid = fork();
  if (pid < 0) {
    close(in_fd);
    close(out_pipe[0]);
    close(out_pipe[1]);
    return tr;
  }
  if (pid == 0) {
    dup2(in_fd, STDIN_FILENO);
    dup2(out_pipe[1], STDOUT_FILENO);
    close(in_fd);
    close(out_pipe[0]);
    close(out_pipe[1]);
    ptrace(PTRACE_TRACEME, 0, nullptr, nullptr);
    char* args[] = {const_cast<char*>(vm_elf), const_cast<char*>(prog_path), nullptr};
    execv(vm_elf, args);
    _exit(127);
  }
  close(in_fd);
  close(out_pipe[1]);

  int status = 0;
  if (waitpid(pid, &status, 0) != pid || !WIFSTOPPED(status)) {
    close(out_pipe[0]);
    return tr;
  }

  bool saw_vote = false;
  struct user_regs_struct regs{};
  for (;;) {
    if (ptrace(PTRACE_GETREGS, pid, nullptr, &regs) != 0) break;
    ++tr.x86_steps_total;
    if (regs.rip == kLVmVoteRip) {
      ++tr.l_vm_vote_calls;
      saw_vote = true;
    }
    if (saw_vote) ++tr.x86_steps_post_first_vote;

    if (ptrace(PTRACE_SINGLESTEP, pid, nullptr, nullptr) != 0) break;
    if (waitpid(pid, &status, 0) != pid) break;
    if (WIFEXITED(status)) {
      tr.exit_code = WEXITSTATUS(status);
      tr.ok = true;
      break;
    }
    if (WIFSIGNALED(status)) break;
    if (!WIFSTOPPED(status)) break;
    int sig = WSTOPSIG(status);
    if (sig != SIGTRAP) {
      if (ptrace(PTRACE_CONT, pid, nullptr, sig) != 0) break;
      if (waitpid(pid, &status, 0) != pid) break;
      if (WIFEXITED(status)) {
        tr.exit_code = WEXITSTATUS(status);
        tr.ok = true;
      }
      break;
    }
  }

  u8 buf[4096];
  ssize_t r;
  while ((r = read(out_pipe[0], buf, sizeof buf)) > 0) {
    tr.out.insert(tr.out.end(), buf, buf + r);
  }
  close(out_pipe[0]);
  return tr;
}

void print_bounds_block(const char* prefix, u64 n) {
  Rat p1(static_cast<u128>(n), kQMaxDen);
  Rat p4(static_cast<u128>(n) * 4, kQMaxDen);
  Rat pt(static_cast<u128>(n) * kTmrCoeffNum, kTmrCoeffDen);
  std::printf("%s_STEPS=%" PRIu64 " (status=MEASURED)\n", prefix, n);
  std::printf("%s_P_UNHARDENED_SINGLE <= %s (approx %.6e) [N * q_max; status=DERIVED]\n",
              prefix, p1.frac().c_str(), p1.approx());
  std::printf("%s_P_UNHARDENED_X86INT_4PLACE <= %s (approx %.6e) [N * 4 * q_max; status=DERIVED]\n",
              prefix, p4.frac().c_str(), p4.approx());
  std::printf("%s_P_TMR <= %s (approx %.6e) [N * 3 * q_max^2; status=DERIVED]\n",
              prefix, pt.frac().c_str(), pt.approx());
}

void print_audit_report(const std::string& label, const RunResult& rr, const X86Trace* tr = nullptr) {
  std::printf("CERT=%s\n", label.c_str());
  std::printf("CHECK_PROG=PASS\n");
  if (!rr.ok) {
    std::printf("RUN_ERROR=%s\n", err_name(rr.err));
    std::printf("STEPS=%" PRIu64 "\n\n", rr.steps);
    return;
  }
  std::printf("EXIT=%d\n", rr.exit_code);
  std::printf("STDOUT=%s\n", escape_stdout(rr.out).c_str());
  if (rr.saw_provget) {
    std::printf("PROV_LEN_MOD64=%" PRIu64 " (mod 2^64; status=MEASURED; provget_calls=%" PRIu64
                "; matches SporosProvLen / sporos_vm)\n",
                rr.last_prov_len, rr.provget_calls);
    std::printf("DISTINCT_ORIGINS=%" PRIu64 " (exact unwrapped Finset cardinality; status=MEASURED; "
                "backed by formal/Sporos/ShadowSub.lean:lineage_sub_provenance d<=p)\n",
                rr.distinct_origins);
    std::printf("DISTINCT_INPUT_BYTES=%" PRIu64 "/%" PRIu64 " (exact .cert input bytes in Origin set; status=MEASURED)\n",
                rr.distinct_input_bytes, rr.total_input_bytes);
  } else {
    std::printf("PROV_LEN_MOD64=N/A (provget not reached)\n");
  }
  std::printf("CALIBRATION_P7=[1/20000000, 1/5000000] ([5e-8, 2e-7]; status=ASSUMED; formal/Bootstrap/PDist.lean:p7)\n");
  print_bounds_block("SPOROS", rr.steps);
  if (tr != nullptr) {
    std::printf("L_VM_VOTE_CALLS=%" PRIu64 " (entries at rip=0x%" PRIx64 "; status=MEASURED)\n",
                tr->l_vm_vote_calls, kLVmVoteRip);
    print_bounds_block("X86_TOTAL", tr->x86_steps_total);
    print_bounds_block("X86_POST_FIRST_VOTE", tr->x86_steps_post_first_vote);
    std::printf("MODEL_ASSUMPTIONS=whole-state exact voter; independent copy faults; single-step fault model "
                "(formal/Bootstrap/TMR.lean:22-30); X86_TOTAL covers _start..exit including pre-triplication loader; "
                "X86_POST_FIRST_VOTE covers from first L_vm_vote (0x40024a) to exit\n\n");
  } else {
    std::printf("MODEL_ASSUMPTIONS=whole-state exact voter; independent copy faults; single-step fault model "
                "(formal/Bootstrap/TMR.lean:22-30); SPOROS_STEPS counts bytecode instructions (pass --trace-x86 for retired x86-64 instructions)\n\n");
  }
}

struct SelfTestCase {
  const char* name;
  const char* input;
  int expected_exit;
  const char* expected_prefix;
};

// Built-in 6-case clinical & adversarial suite (Option 1 locked Matzke formula:
// CL = (417 * CrCl + 500) / 10000).
// Patient B: age=65, wt=70 kg, SCr=1.32 mg/dL, dose24=1200 mg/24h
//   CrCl = 5250 / 95.04 = 55.239898989... -> [55239898, 55239899]
//   CL   = (417 * CrCl + 500) / 10000   -> [2353503, 2353504]
//   AUC  = 1200e6 / CL                  -> [509878037, 509878254]
//   ep_k = 5e6, al_95 = 18851677, win = [400e6, 600e6] -> AUTHORIZED (exit 0)
// Patient A: age=65, wt=70 kg, SCr=1.40 mg/dL, dose24=1000 mg/24h
//   CrCl = 5250 / 100.8 = 52.083333333... -> [52083333, 52083334]
//   CL   = (417 * CrCl + 500) / 10000     -> [2221874, 2221876]
//   AUC  = 1000e6 / CL                    -> [450070120, 450070527]
//   ep_k = 15e6, al_95 = 87104103, win = [400e6, 600e6] -> ABSTAIN_UNSAFE_WINDOW (exit 2)
int run_selftest(const Prog& pr) {
  const std::vector<SelfTestCase> cases = {
      {"1_patient_b_safe",
       "65 70000000 1320000 1320000 1200000000 55239898 55239899 2353503 2353504 "
       "509878037 509878254 5000000 18851677 400000000 600000000\n",
       0, "AUTHORIZED prov_len="},
      {"2_patient_a_unsafe_mirage",
       "65 70000000 1400000 1400000 1000000000 52083333 52083334 2221874 2221876 "
       "450070120 450070527 15000000 87104103 400000000 600000000\n",
       2, "ABSTAIN_UNSAFE_WINDOW prov_len="},
      {"3_sabotaged_shrunk_auc_hi",
       "65 70000000 1320000 1320000 1200000000 55239898 55239899 2353503 2353504 "
       "509878037 509878038 5000000 18851677 400000000 600000000\n",
       1, "INVALID_ENCLOSURE\n"},
      {"4_sabotaged_tampered_cl_lo",
       "65 70000000 1320000 1320000 1200000000 55239898 55239899 2353505 2353506 "
       "509878037 509878254 5000000 18851677 400000000 600000000\n",
       1, "INVALID_ENCLOSURE\n"},
      {"5_sabotaged_crcl_hi_minus_1",
       "65 70000000 1320000 1320000 1200000000 55239898 55239898 2353503 2353504 "
       "509878037 509878254 5000000 18851677 400000000 600000000\n",
       1, "INVALID_ENCLOSURE\n"},
      {"6_malformed_non_numeric",
       "65 70000000 1.32 1320000 1200000000\n",
       1, "INVALID_ENCLOSURE\n"},
  };

  int failures = 0;
  for (const auto& tc : cases) {
    std::vector<u8> inp(tc.input, tc.input + std::strlen(tc.input));
    RunResult rr = run_prog(pr, inp);
    print_audit_report(tc.name, rr);
    std::string out_str(rr.out.begin(), rr.out.end());
    bool pass = rr.ok && rr.exit_code == tc.expected_exit &&
                out_str.rfind(tc.expected_prefix, 0) == 0 &&
                !out_str.empty() && out_str.back() == '\n';
    if (!pass) {
      std::fprintf(stderr, "SELFTEST FAIL %s: expected exit=%d prefix=%s, got exit=%d out=%s\n",
                   tc.name, tc.expected_exit, tc.expected_prefix, rr.exit_code,
                   escape_stdout(rr.out).c_str());
      ++failures;
    }
  }
  // Case 7: loop origin deduplication (formal/Sporos/Core.lean:25-34 set semantics).
  // Executes word 0 instructions across 4 loop iterations and checks distinct_origins
  // does not grow with iteration count (stays bounded by static bytecode instructions).
  Prog loop_pr;
  loop_pr.main = 0;
  Word lw;
  lw.ins = 0;
  lw.outs = 0;
  lw.locals = 0;
  lw.code = {
      {Op::lit, Prim::dup, 4},       // 0: counter = 4
      {Op::prim, Prim::dup, 0},      // 1: dup counter
      {Op::jz, Prim::dup, 6},        // 2: if 0 -> exit block
      {Op::lit, Prim::dup, 1},       // 3: 1
      {Op::prim, Prim::sub, 0},      // 4: counter - 1
      {Op::jmp, Prim::dup, 1},       // 5: loop back to pc=1
      {Op::prim, Prim::provget, 0},  // 6: capture final provenance & len
      {Op::prim, Prim::drop, 0},     // 7: drop value
      {Op::prim, Prim::drop, 0},     // 8: drop prov_len
      {Op::lit, Prim::dup, 0},       // 9: exit 0
      {Op::prim, Prim::exit_, 0},    // 10: exit
  };
  loop_pr.words.push_back(lw);
  RunResult lrr = run_prog(loop_pr, {});
  loop_pr.words[0].code[0].n = 8;
  RunResult lrr8 = run_prog(loop_pr, {});
  // Only pc=0..4 (lit 4/8, dup, jz, lit 1, sub) contribute origins to a0.oid;
  // pc=5 (jmp) adds no origin and pc=6 (provget) reads pool[a0.oid] before tagging.
  const bool dedup_ok = lrr.ok && lrr.exit_code == 0 && lrr.saw_provget &&
                        lrr.distinct_origins == 5 && lrr.last_prov_len > lrr.distinct_origins &&
                        lrr8.ok && lrr8.exit_code == 0 && lrr8.saw_provget &&
                        lrr8.distinct_origins == 5 && lrr8.last_prov_len > lrr.last_prov_len;
  if (!dedup_ok) {
    std::fprintf(stderr,
                 "SELFTEST FAIL 7_loop_origin_dedup: iter4(ok=%d exit=%d distinct=%" PRIu64 " prov_len=%" PRIu64
                 ") iter8(ok=%d exit=%d distinct=%" PRIu64 " prov_len=%" PRIu64 ")\n",
                 lrr.ok, lrr.exit_code, lrr.distinct_origins, lrr.last_prov_len,
                 lrr8.ok, lrr8.exit_code, lrr8.distinct_origins, lrr8.last_prov_len);
    ++failures;
  } else {
    std::printf("SELFTEST PASS 7_loop_origin_dedup: iter4(distinct_origins=%" PRIu64 ", prov_len=%" PRIu64
                ") iter8(distinct_origins=%" PRIu64 ", prov_len=%" PRIu64 ")\n",
                lrr.distinct_origins, lrr.last_prov_len, lrr8.distinct_origins, lrr8.last_prov_len);
  }
  std::printf("SELFTEST_SUMMARY=%d/%zu passed\n",
              static_cast<int>(cases.size()) + 1 - failures, cases.size() + 1);
  return failures == 0 ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fputs("usage: sporos_step_audit <prog.spb> [cert_file ...]\n"
               "       sporos_step_audit --selftest [prog.spb]\n"
               "       sporos_step_audit --stdout-only <prog.spb> < cert_file\n"
               "       sporos_step_audit --trace-x86 <sporos_vm_elf> <prog.spb> <cert_file ...>\n",
               stderr);
    return 1;
  }

  bool selftest = false;
  bool stdout_only = false;
  const char* trace_vm_elf = nullptr;
  int idx = 1;
  if (std::strcmp(argv[idx], "--selftest") == 0) {
    selftest = true;
    ++idx;
  } else if (std::strcmp(argv[idx], "--stdout-only") == 0) {
    stdout_only = true;
    ++idx;
  } else if (std::strcmp(argv[idx], "--trace-x86") == 0) {
    if (idx + 2 >= argc) {
      std::fputs("sporos_step_audit: --trace-x86 requires <sporos_vm_elf> <prog.spb> <cert_file ...>\n", stderr);
      return 1;
    }
    trace_vm_elf = argv[idx + 1];
    idx += 2;
  }

  const char* prog_path = nullptr;
  if (idx < argc) {
    prog_path = argv[idx++];
  } else if (selftest) {
    prog_path = "demos/anniversary_year1/pk_cert_verify.spb";
  } else {
    std::fputs("sporos_step_audit: missing program path\n", stderr);
    return 1;
  }

  std::FILE* fp = std::fopen(prog_path, "rb");
  if (!fp) {
    std::fprintf(stderr, "sporos_step_audit: %s: cannot open\n", prog_path);
    return 1;
  }
  auto bytes = read_all(fp);
  std::fclose(fp);

  auto pr = decode(bytes);
  if (!pr) {
    std::fprintf(stderr, "sporos_step_audit: %s: not a Sporos bytecode file\n", prog_path);
    return 1;
  }
  if (!check_prog(*pr)) {
    std::fprintf(stderr, "sporos_step_audit: %s: refused by the checker\n", prog_path);
    return 1;
  }

  if (selftest) return run_selftest(*pr);

  if (stdout_only) {
    RunResult rr = run_prog(*pr, read_all(stdin));
    if (!rr.ok) {
      std::fprintf(stderr, "sporos: run failed: %s\n", err_name(rr.err));
      return 1;
    }
    std::fwrite(rr.out.data(), 1, rr.out.size(), stdout);
    std::fflush(stdout);
    return rr.exit_code;
  }

  if (idx >= argc) {
    RunResult rr = run_prog(*pr, read_all(stdin));
    print_audit_report("<stdin>", rr);
    return rr.ok ? rr.exit_code : 1;
  }

  if (trace_vm_elf != nullptr) {
    if (idx >= argc) {
      std::fputs("sporos_step_audit: --trace-x86 requires at least one cert_file\n", stderr);
      return 1;
    }
    for (int i = idx; i < argc; ++i) {
      std::FILE* cfp = std::fopen(argv[i], "rb");
      if (!cfp) {
        std::fprintf(stderr, "sporos_step_audit: %s: cannot open\n", argv[i]);
        return 1;
      }
      auto inp = read_all(cfp);
      std::fclose(cfp);
      RunResult rr = run_prog(*pr, inp);
      X86Trace tr = trace_x86_vm(trace_vm_elf, prog_path, argv[i]);
      if (!tr.ok) {
        std::fprintf(stderr, "sporos_step_audit: x86 ptrace failed on %s\n", argv[i]);
        return 1;
      }
      if (!rr.ok || tr.exit_code != rr.exit_code || tr.out != rr.out) {
        std::fprintf(stderr, "sporos_step_audit: TRACE MISMATCH on %s (audit exit=%d out=%s vs vm exit=%d out=%s)\n",
                     argv[i], rr.exit_code, escape_stdout(rr.out).c_str(),
                     tr.exit_code, escape_stdout(tr.out).c_str());
        return 1;
      }
      print_audit_report(argv[i], rr, &tr);
    }
    return 0;
  }

  for (int i = idx; i < argc; ++i) {
    std::FILE* cfp = std::fopen(argv[i], "rb");
    if (!cfp) {
      std::fprintf(stderr, "sporos_step_audit: %s: cannot open\n", argv[i]);
      return 1;
    }
    auto inp = read_all(cfp);
    std::fclose(cfp);
    RunResult rr = run_prog(*pr, inp);
    print_audit_report(argv[i], rr);
  }
  return 0;
}
