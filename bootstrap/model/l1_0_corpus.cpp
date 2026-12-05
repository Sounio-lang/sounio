// Corpus generator for the L1₀ differential (bootstrap root A, stage 2).
//
//   l1_0_corpus OUTDIR SEED N_GEN N_MUT [BASE...]
//
// Writes texts OUTDIR/NNNNN.txt for `bootstrap/model/l1_0_diff.sh`, which runs
// each through the L1₀ bytecode on `sporos_vm` and through `sporos-asm` (the
// specification `formal/Sporos/Asm.lean`, compiled) and requires the same exit
// code and the same bytes. The generator judges nothing: it only has to reach
// both the accepting and the refusing paths of `asm`.
//
// Families:
//   * fixed texts: literal, lexer and depth boundaries;
//   * one word per primitive with every push/drop count in 0..4 x 0..3, so the
//     spec accepts exactly the counts that match the primitive's effect;
//   * N_GEN generated programs that are height-correct by construction (data,
//     text, table, forward, words with parameters and locals, if/while/ret/
//     set/pick/tor/fromr/rfetch, calls, primitives);
//   * N_MUT byte mutations of generated programs and of each BASE file.
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <random>
#include <string>
#include <vector>

namespace {

std::mt19937_64 rng;

std::uint64_t rnd(std::uint64_t n) { return n == 0 ? 0 : rng() % n; }
bool coin(int pct) { return static_cast<int>(rnd(100)) < pct; }

std::filesystem::path outdir;
int counter = 0;

void emit(const std::string& text) {
  char name[32];
  std::snprintf(name, sizeof name, "%05d.txt", counter++);
  std::ofstream f(outdir / name, std::ios::binary);
  f << text;
}

// The verdict the specification must give the text just emitted, checked by the
// gate on its own, apart from the agreement of the two sides: OUTDIR/expect.tsv.
void expect(const char* verdict) {
  std::ofstream f(outdir / "expect.tsv", std::ios::app);
  char name[32];
  std::snprintf(name, sizeof name, "%05d.txt", counter - 1);
  f << name << '\t' << verdict << '\n';
}

const char* kPrims[] = {
    "dup", "drop", "swap", "over", "rot", "nip", "tuck", "add", "sub", "mul", "divu", "modu",
    "divs", "mods", "neg", "band", "bor", "bxor", "bnot", "shl", "shr", "sar", "eq", "ne",
    "ltu", "lts", "leu", "les", "ld8", "st8", "ld16", "st16", "ld32", "st32", "ld64", "st64",
    "copy", "fill", "mcmp", "alloc", "mark", "release", "streq", "strhash", "tnew", "tput",
    "tget", "getb", "putb", "putn", "exit", "clock", "core", "sensor", "provget", "confget",
    "demand"};

const char* kBin[] = {"add", "sub", "mul", "band", "bor", "bxor", "shl", "shr", "sar",
                      "eq", "ne", "ltu", "lts", "leu", "les", "divu", "modu"};

std::string literal() {
  switch (rnd(9)) {
    case 0: return std::to_string(rnd(10));
    case 1: return std::to_string(rng());
    case 2: return "-" + std::to_string(rnd(1000));
    case 3: { char b[24]; std::snprintf(b, sizeof b, "0x%llx", static_cast<unsigned long long>(rng() >> rnd(64))); return b; }
    case 4: return "-9223372036854775808";
    case 5: return "18446744073709551615";
    case 6: return "-0";
    case 7: return "007";
    default: return std::to_string(rnd(300));
  }
}

struct WordSig {
  std::string name;
  int params;
  int outs;
};

struct Gen {
  std::vector<std::string> wdata, rdata, locals;
  std::vector<WordSig> words;  // callable from the current body
  int outs = 0;
  int depth = 0;

  std::string expr();
  std::string stmt();

  std::string call(int wantOuts) {
    std::vector<const WordSig*> ok;
    for (const auto& w : words)
      if (w.outs == wantOuts) ok.push_back(&w);
    if (ok.empty()) return "";
    const WordSig* w = ok[rnd(ok.size())];
    std::string s = "(" + w->name;
    for (int i = 0; i < w->params; ++i) s += " " + expr();
    return s + ")";
  }
};

std::string Gen::expr() {
  ++depth;
  std::string r;
  int k = depth > 4 ? static_cast<int>(rnd(3)) : static_cast<int>(rnd(11));
  switch (k) {
    case 0: r = literal(); break;
    case 1: r = locals.empty() ? literal() : locals[rnd(locals.size())]; break;
    case 2: r = wdata.empty() ? literal() : wdata[rnd(wdata.size())]; break;
    case 3: r = "(" + std::string(kBin[rnd(std::size(kBin))]) + " " + expr() + " " + expr() + ")"; break;
    case 4: r = "(if " + expr() + " " + expr() + " " + expr() + ")"; break;
    case 5: r = rdata.empty() ? literal() : "(drop " + rdata[rnd(rdata.size())] + ")"; break;
    case 6: r = "(do " + expr() + " (pick 0) (nip))"; break;
    case 7: r = "(do (tor " + expr() + ") (rfetch) (fromr) (drop))"; break;
    case 8: { std::string c = call(1); r = c.empty() ? literal() : c; break; }
    case 9: r = "(ld8 " + expr() + ")"; break;
    default: r = "(neg " + expr() + ")"; break;
  }
  --depth;
  return r;
}

std::string Gen::stmt() {
  ++depth;
  std::string r;
  int k = depth > 4 ? 0 : static_cast<int>(rnd(10));
  switch (k) {
    case 0: r = "(drop " + expr() + ")"; break;
    case 1: r = locals.empty() ? "(putb " + expr() + ")" : "(set " + locals[rnd(locals.size())] + " " + expr() + ")"; break;
    case 2: r = wdata.empty() ? "(putb 1)" : "(st64 " + expr() + " " + wdata[rnd(wdata.size())] + ")"; break;
    case 3: r = "(if " + expr() + " " + stmt() + ")"; break;
    case 4: r = "(if " + expr() + " " + stmt() + " " + stmt() + ")"; break;
    case 5: r = "(while " + expr() + " " + stmt() + " " + stmt() + ")"; break;
    case 6: {
      std::string s = "(if " + expr() + " (ret";
      for (int i = 0; i < outs; ++i) s += " " + expr();
      r = s + "))";
      break;
    }
    case 7: { std::string c = call(0); r = c.empty() ? "(putb 2)" : c; break; }
    case 8: r = "(do " + stmt() + " " + stmt() + ")"; break;
    default: r = "(if " + expr() + " (exit 3) " + stmt() + ")"; break;
  }
  --depth;
  return r;
}

std::string program() {
  Gen g;
  std::string t;
  int nItems = static_cast<int>(rnd(5));
  for (int i = 0; i < nItems; ++i) {
    std::string n = "d" + std::to_string(i);
    switch (rnd(3)) {
      case 0:
        t += "(data " + n + (coin(50) ? " i8 " : " i64 ") + std::to_string(rnd(100)) + ")\n";
        g.wdata.push_back(n);
        break;
      case 1:
        t += "(text " + n + " \"" + (coin(50) ? "hi;(x)" : "") + "\")\n";
        g.rdata.push_back(n);
        break;
      default: {
        bool i8 = coin(50);
        t += "(table " + n + (i8 ? " i8" : " i64");
        int m = static_cast<int>(rnd(5));
        for (int j = 0; j < m; ++j) t += " " + (i8 ? std::to_string(static_cast<int>(rnd(384)) - 128) : literal());
        t += ")\n";
        g.rdata.push_back(n);
      }
    }
  }
  int nWords = 1 + static_cast<int>(rnd(5));
  std::vector<WordSig> sigs;
  for (int i = 0; i < nWords; ++i)
    sigs.push_back({"w" + std::to_string(i), static_cast<int>(rnd(3)), static_cast<int>(rnd(3))});
  // forward-declare some, so earlier words may call later ones
  std::vector<bool> fwd(nWords);
  for (int i = 0; i < nWords; ++i)
    if (coin(30)) {
      fwd[i] = true;
      t += "(forward " + sigs[i].name + " (";
      for (int p = 0; p < sigs[i].params; ++p) t += (p ? " p" : "p") + std::to_string(p);
      t += ") " + std::to_string(sigs[i].outs) + ")\n";
    }
  for (int i = 0; i < nWords; ++i) {
    g.words.clear();
    for (int j = 0; j < nWords; ++j)
      if (j <= i || fwd[j]) g.words.push_back(sigs[j]);
    g.locals.clear();
    t += "(word " + sigs[i].name + " (";
    for (int p = 0; p < sigs[i].params; ++p) {
      std::string n = "a" + std::to_string(p);
      t += (p ? " " : "") + n;
      g.locals.push_back(n);
    }
    t += ") " + std::to_string(sigs[i].outs);
    if (coin(60)) {
      t += "\n  (local";
      int m = 1 + static_cast<int>(rnd(3));
      for (int j = 0; j < m; ++j) {
        std::string n = "x" + std::to_string(j);
        t += " " + n;
        g.locals.push_back(n);
      }
      t += ")";
    }
    g.outs = sigs[i].outs;
    int nStmt = static_cast<int>(rnd(5));
    for (int j = 0; j < nStmt; ++j) t += "\n  " + g.stmt();
    for (int j = 0; j < sigs[i].outs; ++j) t += "\n  " + g.expr();
    t += ")\n";
  }
  g.words.assign(sigs.begin(), sigs.end());
  g.locals.clear();
  g.outs = 0;
  t += "(word main () 0";
  for (int j = 0; j < 3; ++j) t += "\n  " + g.stmt();
  t += ")\n";
  return t;
}

std::string mutate(std::string s) {
  static const std::string alpha = "() \";-0x9az\n\t\x7f\x01\xc3";
  int n = 1 + static_cast<int>(rnd(3));
  for (int i = 0; i < n && !s.empty(); ++i) {
    std::size_t at = rnd(s.size());
    switch (rnd(4)) {
      case 0: s.erase(at, 1); break;
      case 1: s.insert(s.begin() + static_cast<long>(at), alpha[rnd(alpha.size())]); break;
      case 2: s[at] = alpha[rnd(alpha.size())]; break;
      default: {
        std::size_t len = 1 + rnd(12);
        std::size_t to = rnd(s.size());
        s.insert(to, s.substr(at, len));
      }
    }
  }
  return s;
}

void fixed() {
  const char* texts[] = {
      "", " ", "; only a comment", "(word main () 0)", "(word main () 0) ; trailing",
      "(word main () 0);x", "(word main () 0)\"", "(word main () 0)x",
      "(word main()0)", "(word\tmain\r()\n0)", "(word main () 0 (ret))", "(word main () 0 (ret 1))",
      "(text s \"\") (word main () 0 (drop (drop s)))",
      "(text s \"a\"b) (word main () 0)",
      "(table t i8 -128 255 -0) (word main () 0)", "(table t i8 -129) (word main () 0)",
      "(table t i8 256) (word main () 0)", "(table t i64) (word main () 0)",
      "(table t i64 -9223372036854775808 18446744073709551615 0xffffffffffffffff) (word main () 0)",
      "(table t i64 0x10000000000000000) (word main () 0)", "(table t i64 0x) (word main () 0)",
      "(table t i64 x) (word main () 0)", "(table t i16 1) (word main () 0)",
      "(data d i8 1099511627775) (word main () 0)", "(data d i8 1099511627776) (word main () 0)",
      "(data d i64 137438953471) (word main () 0)", "(data d i64 137438953472) (word main () 0)",
      "(data d i8 -0) (word main () 0)", "(data d i8 1) (data e i8 1) (word main () 0 (st8 1 e))",
      "(data i8 i8 1) (word main () 0 (drop i8))", "(data main i8 1)",
      "(data - i8 1) (word main () 0 (drop -))", "(data -1 i8 1) (word main () 0)",
      "(word f (x) 1 (pick 0)) (word main () 0 (drop (f 1)))",
      "(word f (x) 1 x (pick 1) (drop)) (word main () 0 (drop (f 1)))",
      "(word main () 0 1 (pick 4294967296) (drop) (drop))",
      "(word main () 0 (tor 1) (rfetch) (drop) (fromr) (drop))", "(word main () 0 (fromr))",
      "(word main () 0 (tor 1) (fromr 1))", "(word main () 0 (rfetch) (drop))",
      "(word main () 0 (tor 1))", "(word main () 0 (if 1 (exit 0) (exit 1)))",
      "(word main () 0 (if 1 (exit 0) (exit 1)) (putb 1))",
      "(word main () 0 (if 1 (do) (exit 1)))", "(word main () 0 (if 1 (exit 0) (do)))",
      "(word main () 0 (if 1 2 (exit 1)) (drop))", "(word main () 0 (if 1 (exit 0) 2) (drop))",
      "(word main () 0 (while 1 (exit 0)))", "(word main () 0 (while 1 (putb 1) (exit 0)))",
      "(word main () 0 (while (tor 1) 1))", "(word main () 0 (while 1 (tor 1) (fromr) (drop)))",
      "(word main () 0 (while 1 (tor 1)))", "(word main () 0 (if 1 (tor 2) (tor 3)) (fromr) (drop))",
      "(word main () 0 (if (tor 1) 2 (fromr)) (drop))",
      "(word main () 0 (do (do (do))))", "(word main () 0 ())", "(word main () 0 (\"s\"))",
      "(word main () 0 ((add)))", "(word main () 0 (local))", "(word main () 0 (local) (local))",
      "(word main () 0 (local x) (set x 1))", "(word main () 0 (local x) (set x))",
      "(word main () 0 (local x) (set y 1))", "(word main () 0 (local 1))", "(word main () 0 (local dup))",
      "(word main () 0 (local main))", "(word main (x) 0)", "(word main () 1 0)",
      "(forward main () 0) (word main () 0)", "(forward main () 1) (word main () 0)",
      "(forward f (1 (2)) 0) (word main () 0)", "(forward f (1 2) 0) (word f (a b) 0) (word main () 0 (f 1 2))",
      "(forward f () 0) (forward f () 0) (word main () 0)",
      "(word f () 1 (f)) (word main () 0)", "(word f () 0 (g)) (word g () 0) (word main () 0)",
      "(word main () 0 (main))", "(word main () 0 main)", "(word main () 0 dup)",
      "(word main () 0 (word))", "(word main () 0 (data x i8 1))",
      "(word main () 0 (putb \"x\"))", "(word main () 0 \"x\")",
      "(word main () 0 (putb 0X1))", "(word main () 0 (putb 0x1F))", "(word main () 0 (putb 0x1f))",
      "(word main () 0 (putb 00x1))", "(word main () 0 (putb 1a))", "(word main () 0 (putb -))",
      "(word main () 0 (putb --1))", "(word main () 0 (putb -0x10))", "(word main () 0 (putb -0x8000000000000000))",
      "(word main () 0 (putb -0x8000000000000001))", "(word main () 0 (putb 99999999999999999999))",
      "(word main () 0 (putb 18446744073709551616))", "(word main () 0 (exit 0) (exit 1))",
      "(word main () 0 (exit 0))", "(word main () 0 (exit))", "(word main () 0 1 (exit))",
      "(text s \"\xff\x02\n\") (word main () 0)", "(word main () 0 \x01)", "(word main () 0 \x7f)",
      "(word main () 0 (putb 1))\xc3\xa9", "; \xc3\xa9\n(word main () 0)",
      "(word f (a b c) 2 a b) (word main () 0 (drop (drop (f 1 2 3))))",
      "(word f (a b c) 2 a b) (word main () 0 1 2 (f 3) (drop) (drop))",
      "(word f (a b c) 2 a b) (word main () 0 (f 1 2 3 4) (drop) (drop) (drop))",
      "(word f (a a) 0) (word main () 0)", "(word f (a) 0 (local a)) (word main () 0)",
      "(word f (f) 0) (word main () 0)", "(data x i8 1) (word f (x) 0) (word main () 0)",
      "(word f (x) 0) (data x i8 1) (word main () 0)",
      // the texts of formal/Sporos/AsmExamples.lean
      "(word main () 0)",
      "; print a string\n(text msg \"Hi L1\n\")\n(word main () 0\n  (local a n)\n  (set n msg) (set a)\n"
      "  (while (ne n 0)\n    (putb (ld8 a))\n    (set a (add a 1))\n    (set n (sub n 1))))",
      "(data cell i64 2)\n(table digits i8 48 49 50 51 52 53 54 55 56 57)\n(forward odd (n) 1)\n"
      "(word even (n) 1 (if (eq n 0) 1 (odd (sub n 1))))\n(word odd (n) 1 (if (eq n 0) 0 (even (sub n 1))))\n"
      "(word digit (d) 0 (putb (ld8 (add (drop digits) d))))\n(word main () 0\n  (st64 0x2a cell)\n"
      "  (digit (even 10))\n  (digit (odd 7))\n  (digit (modu (ld64 cell) 10))\n  (putb (add -38 48)))",
      "(word f (x) 0 (putb x)) (word main () 0 65 (f))",
      "(word g (a b) 0 (putb a) (putb b)) (word main () 0 66 (g 67))",
      "(word main () 0", "(word main () 0 (putb x))", "(forward f () 0) (word main () 0)",
      "(word main () 0 (if 1 2))", "(word main () 0 (drop 0xFF))", "(text s \"open) (word main () 0)",
      "(data add i8 1) (word main () 0)", "(word main () 0 (ret) (putb 1))", "(word main () 0 (local x x))",
      "(word f () 0) (word f () 0) (word main () 0)", "(word f (x) 0) (word main () 0 (f (dup)))",
  };
  for (const char* t : texts) emit(t);
  // nesting depth around the cap
  for (int d : {1023, 1024, 1025}) {
    std::string s = "(word main () 0 ";
    for (int i = 0; i < d - 1; ++i) s += "(do ";
    for (int i = 0; i < d - 1; ++i) s += ")";
    s += ")";
    emit(s);
    expect(d <= 1024 ? "accept" : "refuse");
  }
}

// texts at the capacities of locals per word (1024 with the base) and
// instructions per word (fewer than 2^20)
void caps() {
  for (int n : {1023, 1024}) {
    std::string s = "(word main () 0 (local";
    for (int i = 0; i < n; ++i) s += " x" + std::to_string(i);
    emit(s + "))");
    expect(n == 1023 ? "accept" : "refuse");  // with the base: 1024 or 1025 locals
  }
  // (word f (x) 0 ...): prologue 2, each `1 (drop)` 2, `ret` 1 -> 2k + 3
  // (word main () 0 ...): prologue 1, `ret` 1 -> 2k + 2
  for (int code : {(1 << 20) - 1, 1 << 20}) {
    bool odd = code % 2 == 1;
    int k = odd ? (code - 3) / 2 : (code - 2) / 2;
    std::string s = odd ? "(word f (x) 0" : "(word main () 0";
    s.reserve(static_cast<std::size_t>(k) * 9 + 64);
    for (int i = 0; i < k; ++i) s += " 1 (drop)";
    s += ")";
    if (odd) s += " (word main () 0 (f 1))";
    emit(s);
    expect(odd ? "accept" : "refuse");
  }
}

void primitives() {
  for (const char* p : kPrims)
    for (int push = 0; push <= 4; ++push)
      for (int drop = 0; drop <= 3; ++drop) {
        std::string s = "(word main () 0";
        for (int i = 0; i < push; ++i) s += " 0";
        s += " (" + std::string(p) + ")";
        for (int i = 0; i < drop; ++i) s += " (drop)";
        emit(s + ")");
      }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 5) {
    std::fprintf(stderr, "usage: l1_0_corpus OUTDIR SEED N_GEN N_MUT [BASE...]\n");
    return 2;
  }
  outdir = argv[1];
  std::filesystem::create_directories(outdir);
  std::filesystem::remove(outdir / "expect.tsv");
  rng.seed(std::stoull(argv[2]));
  int nGen = std::stoi(argv[3]);
  int nMut = std::stoi(argv[4]);
  fixed();
  caps();
  primitives();
  std::vector<std::string> pool;
  for (int i = 0; i < nGen; ++i) {
    std::string t = program();
    emit(t);
    pool.push_back(t);
  }
  for (int a = 5; a < argc; ++a) {
    std::ifstream f(argv[a], std::ios::binary);
    std::string t((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    emit(t);
    pool.push_back(t);
  }
  for (int i = 0; i < nMut && !pool.empty(); ++i) emit(mutate(pool[rnd(pool.size())]));
  std::fprintf(stderr, "l1_0_corpus: %d texts\n", counter);
  return 0;
}
