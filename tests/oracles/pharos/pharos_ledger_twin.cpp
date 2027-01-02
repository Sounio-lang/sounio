// tests/oracles/pharos/pharos_ledger_twin.cpp
//
// C++23 twin of tools/pharos/pharos_ledger.sio: the checker for the loss ledger
// the compiler writes.
//
//   pharos_ledger_twin verify-ledger <ledger> <elf> [budget]
//
// Stdout and exit code are byte-identical to the Sounio tool on every input:
//   0 = ADMITTED
//   1 = REFUSED_BUDGET   the recomputed grade is not within [budget]
//   2 = REFUSED_SILENCE  the recomputed grade is unaccounted-silence, or the
//                        weakest basis is none; reported whatever the budget
//   3 = MALFORMED        a rule is violated, the digest does not match, or the
//                        command line is wrong
//
// The rules and their numbers are listed at the top of the Sounio tool. Both
// programs apply them in the same order, so the first violation they report is
// the same one.

#include <algorithm>
#include <array>
#include <compare>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace {

// LossGrade ranks (matching formal/SCPharosLossLedger.lean)
constexpr int kLossFree = 0;
constexpr int kRoundingShift = 1;
constexpr int kReassociation = 2;
constexpr int kPrecisionDemotion = 3;
constexpr int kProvenanceCollapse = 4;
constexpr int kUnaccountedSilence = 5;

// Basis ranks: none < census < event.
constexpr int kBasisNone = 0;
constexpr int kBasisCensus = 1;
constexpr int kBasisEvent = 2;

constexpr std::int64_t kLiteralLineCap = 65536;

struct LossGrade {
  int rank = kLossFree;
  std::int64_t bits = 53;

  bool operator==(const LossGrade&) const = default;
};

std::string grade_name(int rank) {
  switch (rank) {
    case kLossFree: return "loss-free";
    case kRoundingShift: return "rounding-shift";
    case kReassociation: return "reassociation";
    case kPrecisionDemotion: return "precision-demotion";
    case kProvenanceCollapse: return "provenance-collapse";
    default: return "unaccounted-silence";
  }
}

// Digits only, with the same overflow guard as the Sounio parse_decimal.
std::optional<std::int64_t> parse_decimal(std::string_view s) {
  if (s.empty()) return std::nullopt;
  std::int64_t acc = 0;
  for (char ch : s) {
    const int d = ch - '0';
    if (d < 0 || d > 9 || acc > 214748364) return std::nullopt;
    acc = acc * 10 + d;
  }
  return acc;
}

// A grade as a budget is written: a name, or precision-demotion:<bits>. The
// bare name precision-demotion carries no bits and is not a budget.
std::optional<LossGrade> parse_grade(std::string_view s) {
  if (s == "loss-free") return LossGrade{kLossFree, 53};
  if (s == "rounding-shift") return LossGrade{kRoundingShift, 53};
  if (s == "reassociation") return LossGrade{kReassociation, 53};
  constexpr std::string_view kDemotion = "precision-demotion:";
  if (s.size() > kDemotion.size() && s.substr(0, kDemotion.size()) == kDemotion) {
    const auto v = parse_decimal(s.substr(kDemotion.size()));
    if (!v.has_value() || *v <= 0 || *v > 113) return std::nullopt;
    return LossGrade{kPrecisionDemotion, *v};
  }
  if (s == "provenance-collapse") return LossGrade{kProvenanceCollapse, 0};
  if (s == "unaccounted-silence") return LossGrade{kUnaccountedSilence, 0};
  return std::nullopt;
}

bool loss_le(const LossGrade& a, const LossGrade& b) {
  if (a.rank == kPrecisionDemotion && b.rank == kPrecisionDemotion) {
    return b.bits <= a.bits;
  }
  return a.rank <= b.rank;
}

LossGrade loss_compose(const LossGrade& a, const LossGrade& b) {
  if (a.rank == kUnaccountedSilence || b.rank == kUnaccountedSilence) {
    return LossGrade{kUnaccountedSilence, 0};
  }
  if (a.rank == kProvenanceCollapse || b.rank == kProvenanceCollapse) {
    return LossGrade{kProvenanceCollapse, 0};
  }
  if (a.rank == kPrecisionDemotion && b.rank == kPrecisionDemotion) {
    return LossGrade{kPrecisionDemotion, std::min(a.bits, b.bits)};
  }
  if (a.rank == kPrecisionDemotion) return a;
  if (b.rank == kPrecisionDemotion) return b;
  if (a.rank == kReassociation || b.rank == kReassociation) return LossGrade{kReassociation, 53};
  if (a.rank == kRoundingShift || b.rank == kRoundingShift) return LossGrade{kRoundingShift, 53};
  return LossGrade{kLossFree, 53};
}

// Names only: the ledger writes the bits of a grade in a column of their own.
int grade_rank_of_name(std::string_view s) {
  for (int r = kLossFree; r <= kUnaccountedSilence; ++r) {
    if (s == grade_name(r)) return r;
  }
  return -1;
}

bool grade_bits_ok(int rank, std::int64_t bits) {
  if (rank <= kReassociation) return bits == 53;
  if (rank == kPrecisionDemotion) return bits >= 1 && bits <= 113;
  return bits == 0;
}

int basis_rank_of_name(std::string_view s) {
  if (s == "none") return kBasisNone;
  if (s == "census") return kBasisCensus;
  if (s == "event") return kBasisEvent;
  return -1;
}

std::string_view basis_name(int b) {
  if (b == kBasisNone) return "none";
  if (b == kBasisCensus) return "census";
  return "event";
}

// ---------------------------------------------------------------------------
// Identifier tables: the plan's "Pass and stage identifiers" and the
// ceiling_grade column of tests/pharos_live/route_census.tsv. Ids 20, 21, 22
// and 30 are reserved for routes that are not instrumented and are absent.
// ---------------------------------------------------------------------------

// `basis` is the basis the compiler has for the stage. Schema 2 fixes it by
// what is instrumented: the optimizer reports events for every pass it runs;
// the front end, lowering and code generation are argued by the route census.
// A stage line carries this basis or none, nothing else: a census stage
// rewritten to `event` is not a ledger the compiler wrote.
struct StageDef {
  std::int64_t id;
  std::string_view name;
  int basis;
};

constexpr auto kStages = std::to_array<StageDef>({
    {100, "frontend", kBasisCensus},
    {110, "lowering", kBasisCensus},
    {120, "optimizer", kBasisEvent},
    {130, "codegen", kBasisCensus},
});

constexpr int kSlotLowering = 1;
constexpr int kSlotOptimizer = 2;

int stage_slot(std::int64_t id) {
  for (std::size_t i = 0; i < kStages.size(); ++i) {
    if (kStages[i].id == id) return static_cast<int>(i);
  }
  return -1;
}

struct PassDef {
  std::int64_t id;
  std::string_view name;
  int stage_slot;
  int ceiling_rank;
};

// Pass 10 (cse) may merge a floating-point + or * with one whose operands are
// in the other order, which can change a NaN payload: rounding-shift. The other
// peels 2..13 are bit-exact.
constexpr auto kPasses = std::to_array<PassDef>({
    {1, "integral_center", kSlotOptimizer, kReassociation},
    {2, "dedup_imm", kSlotOptimizer, kLossFree},
    {3, "const_fold", kSlotOptimizer, kLossFree},
    {4, "copy_prop", kSlotOptimizer, kLossFree},
    {5, "dse", kSlotOptimizer, kLossFree},
    {6, "redundant_jump", kSlotOptimizer, kLossFree},
    {7, "jump_to_return", kSlotOptimizer, kLossFree},
    {8, "dead_after_jump", kSlotOptimizer, kLossFree},
    {9, "dead_label", kSlotOptimizer, kLossFree},
    {10, "cse", kSlotOptimizer, kRoundingShift},
    {11, "dce", kSlotOptimizer, kLossFree},
    {12, "sccp", kSlotOptimizer, kLossFree},
    {13, "compact_nops", kSlotOptimizer, kLossFree},
    {111, "f32_carried_as_f64", kSlotLowering, kRoundingShift},
    {112, "knowledge_binop_provenance_dropped", kSlotLowering, kProvenanceCollapse},
    {113, "knowledge_ctor_prov_discarded", kSlotLowering, kProvenanceCollapse},
});

const PassDef* find_pass(std::int64_t id) {
  for (const auto& p : kPasses) {
    if (p.id == id) return &p;
  }
  return nullptr;
}

// No ceiling is a demotion, so its bits are 53 (ranks 0..2) or 0 (rank 4).
LossGrade ceiling_of(const PassDef& p) {
  return LossGrade{p.ceiling_rank, p.ceiling_rank >= kProvenanceCollapse ? 0 : 53};
}

// ---------------------------------------------------------------------------
// Reading
// ---------------------------------------------------------------------------

// Contents of a file, or nothing when it cannot be opened.
std::optional<std::string> read_file_all(const std::string& path) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) return std::nullopt;
  std::ostringstream oss;
  oss << ifs.rdbuf();
  if (ifs.bad()) return std::nullopt;
  return oss.str();
}

std::vector<std::string_view> split_tab(std::string_view line) {
  std::vector<std::string_view> cols;
  std::size_t start = 0;
  while (true) {
    const std::size_t pos = line.find('\t', start);
    if (pos == std::string_view::npos) {
      cols.push_back(line.substr(start));
      break;
    }
    cols.push_back(line.substr(start, pos - start));
    start = pos + 1;
  }
  return cols;
}

bool is_hex64(std::string_view s) {
  if (s.size() != 64) return false;
  for (char c : s) {
    if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
  }
  return true;
}

// A decimal integer exactly as the renderer writes one: an optional '-', no
// leading zero, no "-0", at most 18 digits.
std::optional<std::int64_t> parse_int_canon(std::string_view s) {
  if (s.empty()) return std::nullopt;
  const bool neg = s.front() == '-';
  const std::string_view digits = neg ? s.substr(1) : s;
  if (digits.empty() || digits.size() > 18) return std::nullopt;
  if (digits.front() == '0' && (digits.size() > 1 || neg)) return std::nullopt;
  std::int64_t acc = 0;
  for (char ch : digits) {
    if (ch < '0' || ch > '9') return std::nullopt;
    acc = acc * 10 + (ch - '0');
  }
  return neg ? -acc : acc;
}

// `<key><non-negative integer>`, for the fields of the literals line.
std::optional<std::int64_t> keyed_count(std::string_view field, std::string_view key) {
  if (!field.starts_with(key)) return std::nullopt;
  const auto v = parse_int_canon(field.substr(key.size()));
  if (!v.has_value() || *v < 0) return std::nullopt;
  return v;
}

// A budget as the renderer writes one: the bits of a demotion in canonical
// decimal.
std::optional<LossGrade> parse_budget_field(std::string_view s) {
  const auto g = parse_grade(s);
  if (!g.has_value()) return std::nullopt;
  if (g->rank == kPrecisionDemotion && !parse_int_canon(s.substr(19)).has_value()) return std::nullopt;
  return g;
}

std::string budget_text(const std::optional<LossGrade>& b) {
  if (!b.has_value()) return "none";
  std::string out = grade_name(b->rank);
  if (b->rank == kPrecisionDemotion) out += ":" + std::to_string(b->bits);
  return out;
}

// The key of the renderer's order on events (ll_ev_less): fn, pass, site. The
// renderer keeps one summary line (site -1) per (pass, fn) and a lossy rewrite
// has its own instruction index, so a key never occurs twice in a ledger it
// writes.
struct EventKey {
  std::int64_t fn = 0;
  std::int64_t pass = 0;
  std::int64_t site = 0;

  auto operator<=>(const EventKey&) const = default;
};

// File names as the renderer orders them (ll_lf_less): by unsigned bytes, a
// prefix before the longer name.
std::strong_ordering bytes_cmp(std::string_view a, std::string_view b) {
  const std::size_t n = std::min(a.size(), b.size());
  for (std::size_t i = 0; i < n; ++i) {
    const auto x = static_cast<unsigned char>(a[i]);
    const auto y = static_cast<unsigned char>(b[i]);
    if (x != y) return x <=> y;
  }
  return a.size() <=> b.size();
}

// Positions the compiler counts once per note instead of once per position
// (ll_lit_count): a file it does not know, written `<unknown>`, and a line or
// column outside 1..2^25-1 and 0..2^25-1. Only there can two literal lines
// have the same file, line and column.
bool literal_position_unmerged(std::string_view file, std::int64_t line, std::int64_t col) {
  constexpr std::int64_t kPositionLimit = 33554432;
  return file == "<unknown>" || line < 1 || line >= kPositionLimit || col >= kPositionLimit;
}

struct LiteralLine {
  std::string_view file;
  std::int64_t line = 0;
  std::int64_t col = 0;
  int cls = 0;  // 1 inexact, 2 undetermined
};

// SHA-256 (FIPS 180-4) of a byte string, as 64 lowercase hex digits.
std::string sha256_hex(std::string_view msg) {
  static constexpr std::array<uint32_t, 64> K = {
      0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
      0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
      0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
      0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
      0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
      0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
      0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
      0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
  };
  auto rotr = [](uint32_t x, int n) { return (x >> n) | (x << (32 - n)); };
  std::array<uint32_t, 8> H = {
      0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
      0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
  };
  std::vector<uint8_t> data(msg.begin(), msg.end());
  uint64_t bit_len = static_cast<uint64_t>(data.size()) * 8ULL;
  data.push_back(0x80u);
  while ((data.size() % 64) != 56) data.push_back(0);
  for (int i = 7; i >= 0; --i) data.push_back(static_cast<uint8_t>((bit_len >> (i * 8)) & 0xffu));

  for (size_t off = 0; off < data.size(); off += 64) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
      w[i] = (static_cast<uint32_t>(data[off + i * 4 + 0]) << 24) |
             (static_cast<uint32_t>(data[off + i * 4 + 1]) << 16) |
             (static_cast<uint32_t>(data[off + i * 4 + 2]) << 8) |
             (static_cast<uint32_t>(data[off + i * 4 + 3]));
    }
    for (int i = 16; i < 64; ++i) {
      uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = H[0], b = H[1], c = H[2], d = H[3];
    uint32_t e = H[4], f = H[5], g = H[6], h = H[7];
    for (int i = 0; i < 64; ++i) {
      uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      uint32_t ch = (e & f) ^ ((~e) & g);
      uint32_t t1 = h + S1 + ch + K[i] + w[i];
      uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      uint32_t t2 = S0 + maj;
      h = g; g = f; f = e; e = d + t1;
      d = c; c = b; b = a; a = t1 + t2;
    }
    H[0] += a; H[1] += b; H[2] += c; H[3] += d;
    H[4] += e; H[5] += f; H[6] += g; H[7] += h;
  }
  std::ostringstream oss;
  for (uint32_t v : H) oss << std::hex << std::setfill('0') << std::setw(8) << v;
  return oss.str();
}

// ---------------------------------------------------------------------------
// Report
// ---------------------------------------------------------------------------

int fail(int rule, std::int64_t line, std::string_view reason) {
  std::cout << "PHAROS_LEDGER_VERIFY_V2\nfailed\trule=" << rule << "\tline=" << line << "\t" << reason
            << "\nverdict\tMALFORMED\n";
  return 3;
}

struct Stage {
  std::int64_t line = 0;  // 0: no stage line
  int basis = kBasisNone;
  LossGrade grade{};
  LossGrade events{kLossFree, 53};  // composition of the events of this stage
};

enum Kind { kNoLine = 0, kStageLine = 1, kEventLine = 2, kLiteralLine = 3, kLiteralsLine = 4, kVerdictLine = 5 };

int line_kind(std::string_view f0) {
  if (f0 == "stage") return kStageLine;
  if (f0 == "event") return kEventLine;
  if (f0 == "literal") return kLiteralLine;
  if (f0 == "literals") return kLiteralsLine;
  if (f0 == "verdict") return kVerdictLine;
  return kNoLine;
}

// ---------------------------------------------------------------------------
// verify-ledger
// ---------------------------------------------------------------------------

int cmd_verify_ledger(const std::string& ledger_path, const std::string& elf_path,
                      const std::optional<std::string>& budget_arg) {
  std::optional<LossGrade> arg_budget;
  if (budget_arg.has_value()) {
    arg_budget = parse_grade(*budget_arg);
    if (!arg_budget.has_value()) {
      std::cout << "PHAROS_LEDGER_VERIFY_V2\nfailed\trule=0\tline=0\tbad-budget-argument\nverdict\tUSAGE\n";
      return 3;
    }
  }

  const auto ledger = read_file_all(ledger_path);
  if (!ledger.has_value() || ledger->empty()) return fail(1, 0, "ledger-empty-or-unreadable");
  const std::string_view data = *ledger;

  std::string_view version;
  int optimize = 0;
  std::string_view elf_hex;

  std::array<Stage, 4> stages{};
  std::int64_t last_stage_id = 0;
  std::int64_t stage_count = 0;

  std::int64_t event_count = 0;
  EventKey prev{};

  std::int64_t lit_lines = 0, lit_inexact_lines = 0, lit_undet_lines = 0;
  std::int64_t lit_exact = 0, lit_inexact = 0, lit_undet = 0, lit_listed = 0;
  LiteralLine prev_lit{};

  std::int64_t v_line = 0;
  LossGrade v_grade{};
  int v_basis = kBasisNone;
  std::optional<LossGrade> ledger_budget;

  int sec = kNoLine;
  bool done = false;
  std::int64_t line_no = 0;
  std::size_t pos = 0;

  while (pos < data.size()) {
    ++line_no;
    const std::size_t eol = data.find('\n', pos);
    if (eol == std::string_view::npos) return fail(1, line_no, "missing-final-newline");
    const std::string_view line = data.substr(pos, eol - pos);
    for (char ch : line) {
      const auto c = static_cast<unsigned char>(ch);
      if ((c < 32 && c != '\t') || c == 127) return fail(1, line_no, "control-byte");
    }
    if (line.empty()) return fail(1, line_no, "blank-line");
    if (done) return fail(1, line_no, "trailing-bytes");
    const auto f = split_tab(line);

    if (line_no == 1) {
      if (line != "pharos-ledger\t2") return fail(1, line_no, "bad-magic");
    } else if (line_no == 2) {
      if (f.size() != 2 || f[0] != "compiler" || f[1].empty()) return fail(1, line_no, "bad-compiler-line");
      version = f[1];
    } else if (line_no == 3) {
      if (line == "optimize\t0") {
        optimize = 0;
      } else if (line == "optimize\t1") {
        optimize = 1;
      } else {
        return fail(1, line_no, "bad-optimize-line");
      }
    } else if (line_no == 4) {
      if (line != "cache\tbypassed") return fail(1, line_no, "bad-cache-line");
    } else if (line_no == 5) {
      if (f.size() != 2 || f[0] != "elf_sha256" || !is_hex64(f[1])) return fail(1, line_no, "bad-elf-sha256-line");
      elf_hex = f[1];
    } else {
      const int kind = line_kind(f[0]);
      if (kind == kNoLine) return fail(1, line_no, "unknown-line-kind");
      if (kind < sec || (kind == sec && kind >= kLiteralsLine)) return fail(1, line_no, "line-out-of-order");
      if (sec <= kStageLine && kind >= kEventLine) {
        // The stage section ends here.
        if (stages[0].line == 0 || stages[1].line == 0 || stages[3].line == 0) {
          return fail(2, line_no, "required-stage-missing");
        }
        if (optimize == 1 && stages[kSlotOptimizer].line == 0) return fail(2, line_no, "optimizer-stage-missing");
      }
      if (kind == kVerdictLine && sec != kLiteralsLine) return fail(1, line_no, "literals-line-missing");

      if (kind == kStageLine) {
        if (f.size() != 6) return fail(1, line_no, "bad-stage-line");
        const auto sid = parse_int_canon(f[1]);
        if (!sid.has_value() || stage_slot(*sid) < 0) return fail(2, line_no, "unknown-stage-id");
        const int slot = stage_slot(*sid);
        if (f[2] != kStages[static_cast<std::size_t>(slot)].name) return fail(2, line_no, "stage-name-mismatch");
        if (*sid <= last_stage_id) return fail(2, line_no, "stage-ids-not-ascending");
        if (*sid == 120 && optimize == 0) return fail(2, line_no, "optimizer-stage-without-optimize");
        const int basis = basis_rank_of_name(f[3]);
        if (basis < 0) return fail(3, line_no, "bad-basis");
        if (basis != kBasisNone && basis != kStages[static_cast<std::size_t>(slot)].basis) {
          return fail(3, line_no, "basis-not-allowed-for-stage");
        }
        const int rank = grade_rank_of_name(f[4]);
        if (rank < 0) return fail(4, line_no, "bad-grade");
        const auto bits = parse_int_canon(f[5]);
        if (!bits.has_value() || !grade_bits_ok(rank, *bits)) return fail(4, line_no, "bad-grade-bits");
        if (basis == kBasisNone && rank != kUnaccountedSilence) return fail(3, line_no, "none-basis-not-silence");
        Stage& st = stages[static_cast<std::size_t>(slot)];
        st.line = line_no;
        st.basis = basis;
        st.grade = LossGrade{rank, *bits};
        last_stage_id = *sid;
        ++stage_count;
      } else if (kind == kEventLine) {
        if (f.size() != 8) return fail(1, line_no, "bad-event-line");
        const auto pid = parse_int_canon(f[1]);
        const PassDef* pass = pid.has_value() ? find_pass(*pid) : nullptr;
        if (pass == nullptr) return fail(5, line_no, "unknown-pass-id");
        if (f[2] != pass->name) return fail(5, line_no, "pass-name-mismatch");
        Stage& st = stages[static_cast<std::size_t>(pass->stage_slot)];
        if (st.line == 0) return fail(5, line_no, "event-stage-missing");
        const auto fn = parse_int_canon(f[3]);
        if (!fn.has_value() || *fn < -1) return fail(5, line_no, "bad-fn-index");
        const auto site = parse_int_canon(f[4]);
        if (!site.has_value() || *site < -1) return fail(5, line_no, "bad-site");
        if (pass->stage_slot == kSlotOptimizer) {
          // The optimizer brackets every pass per function.
          if (*fn < 0) return fail(5, line_no, "optimizer-event-without-function");
        } else if (*fn != -1 || *site != -1) {
          // Lowering reports without a function or a site; the renderer merges
          // its reports into one line per pass.
          return fail(5, line_no, "lowering-event-with-function-or-site");
        }
        const auto count = parse_int_canon(f[5]);
        if (!count.has_value() || *count < 0) return fail(5, line_no, "bad-count");
        const int rank = grade_rank_of_name(f[6]);
        if (rank < 0) return fail(4, line_no, "bad-grade");
        const auto bits = parse_int_canon(f[7]);
        if (!bits.has_value() || !grade_bits_ok(rank, *bits)) return fail(4, line_no, "bad-grade-bits");
        const LossGrade grade{rank, *bits};
        if (rank != kUnaccountedSilence) {
          if (*count < 1) return fail(5, line_no, "zero-count");
          if (!loss_le(grade, ceiling_of(*pass))) return fail(5, line_no, "above-pass-ceiling");
        }
        const EventKey key{*fn, *pid, *site};
        if (event_count > 0) {
          if (key < prev) return fail(5, line_no, "events-not-sorted");
          if (key == prev) return fail(5, line_no, "duplicate-event-key");
        }
        prev = key;
        st.events = loss_compose(st.events, grade);
        ++event_count;
      } else if (kind == kLiteralLine) {
        if (f.size() != 5) return fail(7, line_no, "bad-literal-line");
        int cls = 1;
        if (f[1] == "inexact") {
          ++lit_inexact_lines;
        } else if (f[1] == "undetermined") {
          ++lit_undet_lines;
          cls = 2;
        } else {
          return fail(7, line_no, "bad-literal-class");
        }
        if (f[2].empty()) return fail(7, line_no, "bad-literal-file");
        const auto lline = parse_int_canon(f[3]);
        const auto lcol = parse_int_canon(f[4]);
        if (!lline.has_value() || *lline < 0 || !lcol.has_value() || *lcol < 0) {
          return fail(7, line_no, "bad-literal-position");
        }
        const LiteralLine lit{f[2], *lline, *lcol, cls};
        if (lit_lines > 0) {
          // The renderer's order (ll_lit_less): file, line, column, class.
          auto order = bytes_cmp(lit.file, prev_lit.file);
          if (order == 0) order = lit.line <=> prev_lit.line;
          if (order == 0) order = lit.col <=> prev_lit.col;
          if (order < 0) return fail(7, line_no, "literals-not-sorted");
          if (order == 0) {
            if (!literal_position_unmerged(lit.file, lit.line, lit.col)) {
              return fail(7, line_no, "duplicate-literal-position");
            }
            if (lit.cls < prev_lit.cls) return fail(7, line_no, "literals-not-sorted");
          }
        }
        prev_lit = lit;
        ++lit_lines;
      } else if (kind == kLiteralsLine) {
        if (f.size() != 5) return fail(7, line_no, "bad-literals-line");
        const auto le = keyed_count(f[1], "exact=");
        const auto li = keyed_count(f[2], "inexact=");
        const auto lu = keyed_count(f[3], "undetermined=");
        const auto ll = keyed_count(f[4], "listed=");
        if (!le.has_value() || !li.has_value() || !lu.has_value() || !ll.has_value()) {
          return fail(7, line_no, "bad-literals-line");
        }
        lit_exact = *le;
        lit_inexact = *li;
        lit_undet = *lu;
        lit_listed = *ll;
        if (lit_listed != lit_lines) return fail(7, line_no, "listed-is-not-the-number-of-literal-lines");
        if (lit_listed != std::min(lit_inexact + lit_undet, kLiteralLineCap)) {
          return fail(7, line_no, "listed-is-not-min-of-total-and-cap");
        }
        if (lit_inexact_lines > lit_inexact || lit_undet_lines > lit_undet) {
          return fail(7, line_no, "more-literal-lines-than-counted");
        }
      } else {
        if (f.size() != 6) return fail(1, line_no, "bad-verdict-line");
        const int rank = grade_rank_of_name(f[1]);
        if (rank < 0) return fail(4, line_no, "bad-grade");
        const auto bits = parse_int_canon(f[2]);
        if (!bits.has_value() || !grade_bits_ok(rank, *bits)) return fail(4, line_no, "bad-grade-bits");
        constexpr std::string_view kBasisKey = "basis=";
        if (!f[3].starts_with(kBasisKey)) return fail(3, line_no, "bad-basis");
        const int basis = basis_rank_of_name(f[3].substr(kBasisKey.size()));
        if (basis < 0) return fail(3, line_no, "bad-basis");
        constexpr std::string_view kBudgetKey = "budget=";
        if (!f[4].starts_with(kBudgetKey)) return fail(8, line_no, "bad-budget-field");
        const std::string_view bud_text = f[4].substr(kBudgetKey.size());
        if (bud_text != "none") {
          ledger_budget = parse_budget_field(bud_text);
          if (!ledger_budget.has_value()) return fail(8, line_no, "bad-budget-field");
        }
        if (f[5] != "ADMITTED") return fail(8, line_no, "verdict-not-admitted");
        v_line = line_no;
        v_grade = LossGrade{rank, *bits};
        v_basis = basis;
        done = true;
      }
      sec = kind;
    }
    pos = eol + 1;
  }
  if (!done) return fail(1, line_no + 1, "unexpected-end-of-file");

  // Rule 6: recompute. A stage with basis none composes to silence; any other
  // stage composes its events, starting from loss-free.
  LossGrade total{kLossFree, 53};
  int weakest = kBasisEvent;
  for (const Stage& st : stages) {
    if (st.line == 0) continue;
    const LossGrade want = st.basis == kBasisNone ? LossGrade{kUnaccountedSilence, 0} : st.events;
    if (!(st.grade == want)) return fail(6, st.line, "stage-grade-is-not-the-composition-of-its-events");
    total = loss_compose(total, want);
    weakest = std::min(weakest, st.basis);
  }
  if (!(v_grade == total)) return fail(6, v_line, "verdict-grade-is-not-the-composition-of-the-stages");
  if (v_basis != weakest) return fail(6, v_line, "verdict-basis-is-not-the-weakest-stage-basis");

  // Rule 8: a ledger that says ADMITTED under a budget must be within it.
  if (ledger_budget.has_value() && !loss_le(total, *ledger_budget)) {
    return fail(8, v_line, "admitted-over-its-own-budget");
  }

  // Rule 9: the ELF the ledger names is the ELF on disk.
  const auto elf = read_file_all(elf_path);
  if (!elf.has_value() || elf->empty()) return fail(9, 5, "elf-empty-or-unreadable");
  const std::string elf_actual = sha256_hex(*elf);
  if (elf_actual != elf_hex) {
    std::cout << "PHAROS_LEDGER_VERIFY_V2\nfailed\trule=9\tline=5\telf-digest-mismatch\tledger=" << elf_hex
              << "\tfile=" << elf_actual << "\nverdict\tMALFORMED\n";
    return 3;
  }

  std::string_view verdict = "ADMITTED";
  int rc = 0;
  if (total.rank == kUnaccountedSilence || weakest == kBasisNone) {
    verdict = "REFUSED_SILENCE";
    rc = 2;
  } else if (arg_budget.has_value() && !loss_le(total, *arg_budget)) {
    verdict = "REFUSED_BUDGET";
    rc = 1;
  }

  std::cout << "PHAROS_LEDGER_VERIFY_V2\n"
            << "ledger_sha256\t" << sha256_hex(data) << "\n"
            << "compiler\t" << version << "\n"
            << "optimize\t" << optimize << "\n"
            << "elf_sha256\t" << elf_hex << "\n"
            << "stages\t" << stage_count << "\n"
            << "events\t" << event_count << "\n"
            << "literals\texact=" << lit_exact << "\tinexact=" << lit_inexact << "\tundetermined=" << lit_undet
            << "\tlisted=" << lit_listed << "\n"
            << "recomputed\t" << grade_name(total.rank) << "\t" << total.bits << "\tbasis=" << basis_name(weakest)
            << "\n"
            << "ledger_budget\t" << budget_text(ledger_budget) << "\n"
            << "checker_budget\t" << budget_text(arg_budget) << "\n"
            << "verdict\t" << verdict << "\n";
  return rc;
}

}  // namespace

int main(int argc, char** argv) {
  if ((argc == 4 || argc == 5) && std::string_view(argv[1]) == "verify-ledger") {
    std::optional<std::string> budget;
    if (argc == 5) budget = argv[4];
    return cmd_verify_ledger(argv[2], argv[3], budget);
  }
  return 3;
}
