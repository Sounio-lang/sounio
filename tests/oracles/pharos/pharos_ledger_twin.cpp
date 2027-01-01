// tests/oracles/pharos/pharos_ledger_twin.cpp
// Independent C++23 oracle for Pillar I (Pharos Loss Ledger).
// Matches tools/pharos/pharos_ledger.sio byte-for-byte on certificates and exit codes.

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace {

// LossGrade ranks (matching formal/SCPharosLossLedger.lean)
constexpr int kLossFree = 0;
constexpr int kRoundingShift = 1;
constexpr int kReassociation = 2;
constexpr int kPrecisionDemotion = 3;
constexpr int kProvenanceCollapse = 4;
constexpr int kUnaccountedSilence = 5;

struct LossGrade {
  int rank = kLossFree;
  int mantissa_bits = 53;  // meaningful only when rank == kPrecisionDemotion

  bool operator==(const LossGrade& o) const {
    if (rank != o.rank) return false;
    if (rank == kPrecisionDemotion) return mantissa_bits == o.mantissa_bits;
    return true;
  }
};

std::string grade_name(const LossGrade& g) {
  switch (g.rank) {
    case kLossFree: return "loss-free";
    case kRoundingShift: return "rounding-shift";
    case kReassociation: return "reassociation";
    case kPrecisionDemotion: return "precision-demotion";
    case kProvenanceCollapse: return "provenance-collapse";
    default: return "unaccounted-silence";
  }
}

std::optional<LossGrade> parse_grade(std::string_view s, int bits_override = 24) {
  if (s == "loss-free") return LossGrade{kLossFree, 53};
  if (s == "rounding-shift") return LossGrade{kRoundingShift, 53};
  if (s == "reassociation") return LossGrade{kReassociation, 53};
  if (s == "precision-demotion") {
    if (bits_override <= 0 || bits_override > 113) return std::nullopt;
    return LossGrade{kPrecisionDemotion, bits_override};
  }
  if (s.rfind("precision-demotion:", 0) == 0) {
    std::string tail(s.substr(19));
    char* end = nullptr;
    long v = std::strtol(tail.c_str(), &end, 10);
    if (end == tail.c_str() || *end != '\0' || v <= 0 || v > 113) return std::nullopt;
    return LossGrade{kPrecisionDemotion, static_cast<int>(v)};
  }
  if (s == "provenance-collapse") return LossGrade{kProvenanceCollapse, 0};
  if (s == "unaccounted-silence") return LossGrade{kUnaccountedSilence, 0};
  return std::nullopt;
}

bool loss_le(const LossGrade& a, const LossGrade& b) {
  if (a.rank == kPrecisionDemotion && b.rank == kPrecisionDemotion) {
    return b.mantissa_bits <= a.mantissa_bits;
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
    return LossGrade{kPrecisionDemotion, std::min(a.mantissa_bits, b.mantissa_bits)};
  }
  if (a.rank == kPrecisionDemotion) return a;
  if (b.rank == kPrecisionDemotion) return b;
  if (a.rank == kReassociation || b.rank == kReassociation) return LossGrade{kReassociation, 53};
  if (a.rank == kRoundingShift || b.rank == kRoundingShift) return LossGrade{kRoundingShift, 53};
  return LossGrade{kLossFree, 53};
}

// Factual closed-world census of all 52 self-hosted/ir/*.sio modules (50 on origin/main 9304ba4433, plus the two loss_ledger files; temporary until the checker moves to pass ids).
struct CensusEntry {
  const char* path;
  int max_rank;
  int min_bits;
};

constexpr auto kIrCensus = std::to_array<CensusEntry>({
    {"self-hosted/ir/algebra.sio", kLossFree, 53},
    {"self-hosted/ir/alias_analysis.sio", kLossFree, 53},
    {"self-hosted/ir/arena_v2_shadow.sio", kLossFree, 53},
    {"self-hosted/ir/arena_v2_soir_bridge.sio", kLossFree, 53},
    {"self-hosted/ir/async_lower.sio", kLossFree, 53},
    {"self-hosted/ir/auto_vectorize.sio", kReassociation, 53},
    {"self-hosted/ir/cfg.sio", kLossFree, 53},
    {"self-hosted/ir/closure.sio", kLossFree, 53},
    {"self-hosted/ir/const_prop.sio", kRoundingShift, 53},
    {"self-hosted/ir/constant_fold.sio", kRoundingShift, 53},
    {"self-hosted/ir/dce.sio", kLossFree, 53},
    {"self-hosted/ir/dead_code.sio", kLossFree, 53},
    {"self-hosted/ir/dep_graph.sio", kLossFree, 53},
    {"self-hosted/ir/disasm.sio", kLossFree, 53},
    {"self-hosted/ir/effects.sio", kLossFree, 53},
    {"self-hosted/ir/effects_self_test_runner.sio", kLossFree, 53},
    {"self-hosted/ir/effects_t03_probe.sio", kLossFree, 53},
    {"self-hosted/ir/egraph.sio", kReassociation, 53},
    {"self-hosted/ir/incremental.sio", kLossFree, 53},
    {"self-hosted/ir/inline.sio", kLossFree, 53},
    {"self-hosted/ir/ir.sio", kLossFree, 53},
    {"self-hosted/ir/knight_ir.sio", kLossFree, 53},
    {"self-hosted/ir/layout.sio", kLossFree, 53},
    {"self-hosted/ir/locality.sio", kLossFree, 53},
    {"self-hosted/ir/loop_opt.sio", kReassociation, 53},
    {"self-hosted/ir/loss_ledger.sio", kLossFree, 53},
    {"self-hosted/ir/loss_ledger_self_test_runner.sio", kLossFree, 53},
    {"self-hosted/ir/lower.sio", kLossFree, 53},
    {"self-hosted/ir/memory_analysis.sio", kLossFree, 53},
    {"self-hosted/ir/mod.sio", kLossFree, 53},
    {"self-hosted/ir/module_cache.sio", kLossFree, 53},
    {"self-hosted/ir/normalize.sio", kLossFree, 53},
    {"self-hosted/ir/numeric_payload.sio", kLossFree, 53},
    {"self-hosted/ir/numeric_payload_wire.sio", kLossFree, 53},
    {"self-hosted/ir/opt_cleanup.sio", kReassociation, 53},
    {"self-hosted/ir/opt_strategy.sio", kLossFree, 53},
    {"self-hosted/ir/optimize.sio", kLossFree, 53},
    {"self-hosted/ir/profile.sio", kLossFree, 53},
    {"self-hosted/ir/reach_probe_runner.sio", kLossFree, 53},
    {"self-hosted/ir/reach_self_test_runner.sio", kLossFree, 53},
    {"self-hosted/ir/reachability.sio", kLossFree, 53},
    {"self-hosted/ir/rebracket_authority_self_test_runner.sio", kReassociation, 53},
    {"self-hosted/ir/serialize.sio", kLossFree, 53},
    {"self-hosted/ir/soir_reader.sio", kLossFree, 53},
    {"self-hosted/ir/soir_v6_reader.sio", kLossFree, 53},
    {"self-hosted/ir/soir_v6_writer.sio", kLossFree, 53},
    {"self-hosted/ir/soir_writer.sio", kLossFree, 53},
    {"self-hosted/ir/ssa.sio", kLossFree, 53},
    {"self-hosted/ir/stream_reach.sio", kLossFree, 53},
    {"self-hosted/ir/stream_reach_self_test_runner.sio", kLossFree, 53},
    {"self-hosted/ir/tailcall.sio", kLossFree, 53},
    {"self-hosted/ir/verify.sio", kLossFree, 53},
});

std::unordered_map<std::string, LossGrade> build_registry() {
  std::unordered_map<std::string, LossGrade> reg;
  for (const auto& e : kIrCensus) {
    reg.emplace(e.path, LossGrade{e.max_rank, e.min_bits});
  }
  return reg;
}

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

std::vector<std::string> split_lines(const std::string& content) {
  std::vector<std::string> lines;
  std::string cur;
  for (char ch : content) {
    if (ch == '\r') continue;
    if (ch == '\n') {
      if (!cur.empty()) lines.push_back(cur);
      cur.clear();
    } else {
      cur.push_back(ch);
    }
  }
  if (!cur.empty()) lines.push_back(cur);
  return lines;
}

std::vector<std::string> split_tab(const std::string& line) {
  std::vector<std::string> cols;
  size_t start = 0;
  while (true) {
    size_t pos = line.find('\t', start);
    if (pos == std::string::npos) {
      cols.push_back(line.substr(start));
      break;
    }
    cols.push_back(line.substr(start, pos - start));
    start = pos + 1;
  }
  return cols;
}

bool read_file_all(const std::string& path, std::string& out) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) return false;
  std::ostringstream oss;
  oss << ifs.rdbuf();
  out = oss.str();
  return true;
}

bool is_hex64(std::string_view s) {
  if (s.size() != 64) return false;
  for (char c : s) {
    if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
  }
  return true;
}

struct TraceStep {
  std::string pass_path;
  int site_id = 0;
  LossGrade effective{};
};

bool parse_int(std::string_view s, int& out) {
  if (s.empty()) return false;
  std::string tmp(s);
  char* end = nullptr;
  long v = std::strtol(tmp.c_str(), &end, 10);
  if (end == tmp.c_str() || *end != '\0' || v < 0 || v > 1000000000L) return false;
  out = static_cast<int>(v);
  return true;
}

int cmd_census(const std::string& list_path) {
  std::string content;
  if (!read_file_all(list_path, content)) return 3;
  auto reg = build_registry();
  auto lines = split_lines(content);
  if (lines.empty()) return 3;
  int unaccounted = 0;
  int counted = 0;
  for (const auto& p : lines) {
    if (reg.find(p) == reg.end()) {
      ++unaccounted;
      std::cout << "UNACCOUNTED\t" << p << "\n";
    }
    ++counted;
  }
  if (unaccounted > 0) {
    std::cout << "PHAROS_CENSUS\tREFUSED_SILENCE\ttotal=" << counted << "\tregistered=" << reg.size()
              << "\tunaccounted=" << unaccounted << "\n";
    return 2;
  }
  std::cout << "PHAROS_CENSUS\tOK\ttotal=" << counted << "\tregistered=" << reg.size() << "\tunaccounted=0\n";
  return 0;
}

bool load_trace(const std::string& path, const std::unordered_map<std::string, LossGrade>& reg,
                std::vector<TraceStep>& steps) {
  std::string content;
  if (!read_file_all(path, content)) return false;
  auto lines = split_lines(content);
  for (const auto& line : lines) {
    auto cols = split_tab(line);
    if (cols.size() != 4) return false;
    int site = 0, bits = 0;
    if (!parse_int(cols[1], site) || !parse_int(cols[3], bits)) return false;
    auto obs = parse_grade(cols[2], bits);
    if (!obs.has_value()) return false;
    auto it = reg.find(cols[0]);
    LossGrade eff{kUnaccountedSilence, 0};
    if (it != reg.end() && loss_le(*obs, it->second)) {
      eff = *obs;
    }
    steps.push_back(TraceStep{cols[0], site, eff});
  }
  return true;
}

int cmd_verify(const std::string& trace_path, const std::string& budget_str, const std::string& elf_sha) {
  if (!is_hex64(elf_sha)) return 3;
  auto budget = parse_grade(budget_str, 53);
  if (!budget.has_value()) return 3;
  auto reg = build_registry();
  std::vector<TraceStep> steps;
  if (!load_trace(trace_path, reg, steps)) return 3;

  LossGrade total{kLossFree, 53};
  int first_breach = -1;
  LossGrade breach_grade{kLossFree, 53};
  for (size_t i = 0; i < steps.size(); ++i) {
    total = loss_compose(total, steps[i].effective);
    if (first_breach < 0 && !loss_le(steps[i].effective, *budget)) {
      first_breach = static_cast<int>(i);
      breach_grade = steps[i].effective;
    }
  }

  std::string verdict = "ADMITTED";
  int rc = 0;
  if (budget->rank >= kUnaccountedSilence || total.rank == kUnaccountedSilence) {
    verdict = "REFUSED_SILENCE";
    rc = 2;
  } else if (!loss_le(total, *budget)) {
    verdict = "REFUSED_BUDGET";
    rc = 1;
  }

  std::ostringstream body;
  body << "PHAROS_CERT_V1\n";
  body << "elf_sha256\t" << elf_sha << "\n";
  body << "pass_count\t" << steps.size() << "\n";
  body << "max_budget\t" << grade_name(*budget) << "\n";
  body << "accumulated_loss\t" << grade_name(total) << "\n";
  body << "dominant_mantissa_bits\t" << (total.rank == kPrecisionDemotion ? total.mantissa_bits : 53) << "\n";
  body << "breach_index\t" << (rc == 1 ? first_breach : -1) << "\n";
  body << "breach_grade\t" << (rc == 1 ? grade_name(breach_grade) : "none") << "\n";
  body << "verdict\t" << verdict << "\n";
  std::string body_str = body.str();
  std::cout << body_str << "cert_sha256\t" << sha256_hex(body_str) << "\n";
  return rc;
}

int cmd_diff(const std::string& clean_path, const std::string& planted_path) {
  auto reg = build_registry();
  std::vector<TraceStep> a, b;
  if (!load_trace(clean_path, reg, a) || !load_trace(planted_path, reg, b)) return 3;
  if (a.size() != b.size()) return 3;
  int diffs = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    if (!(a[i].effective == b[i].effective)) {
      ++diffs;
      std::cout << "DIFF\tindex=" << i << "\tsite=" << b[i].site_id << "\tpass=" << b[i].pass_path
                << "\tclean=" << grade_name(a[i].effective)
                << "\tplanted=" << grade_name(b[i].effective) << "\n";
    }
  }
  std::cout << "PHAROS_DIFF_COUNT\t" << diffs << "\n";
  return (diffs == 0) ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 3 && std::string_view(argv[1]) == "census") {
    return cmd_census(argv[2]);
  }
  if (argc == 5 && std::string_view(argv[1]) == "verify") {
    return cmd_verify(argv[2], argv[3], argv[4]);
  }
  if (argc == 4 && std::string_view(argv[1]) == "diff") {
    return cmd_diff(argv[2], argv[3]);
  }
  return 3;
}
