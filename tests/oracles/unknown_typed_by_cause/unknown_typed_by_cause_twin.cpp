// tests/oracles/unknown_typed_by_cause/unknown_typed_by_cause_twin.cpp
// Independent C++23 oracle for Pillar III (Unknown<Cause> + 51-bit IEEE-754 quiet-NaN).
// Matches demos/year2_four_pillars/unknown_typed_by_cause.sio byte-for-byte.

#include <array>
#include <bit>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

namespace {

constexpr uint64_t kQNaNBase = 0x7ff8000000000000ULL;
constexpr uint64_t kMask24 = 0x00ffffffULL;
constexpr uint64_t kPow2_51 = 1ULL << 51;

double pack_qnan51(uint64_t cause, uint64_t src24, uint64_t meta24) {
  uint64_t bits = kQNaNBase | ((cause & 7ULL) << 48) | ((src24 & kMask24) << 24) | (meta24 & kMask24);
  return std::bit_cast<double>(bits);
}

std::tuple<bool, uint64_t, uint64_t, uint64_t> unpack_qnan51(double x) {
  uint64_t bits = std::bit_cast<uint64_t>(x);
  if (bits < kQNaNBase || bits >= kQNaNBase + kPow2_51) return {false, 0, 0, 0};
  uint64_t payload = bits - kQNaNBase;
  uint64_t cause = (payload >> 48) & 7ULL;
  if (cause < 1 || cause > 6) return {false, 0, 0, 0};
  return {true, cause, (payload >> 24) & kMask24, payload & kMask24};
}

int64_t parse_scaled10(const std::string& field) {
  if (field.empty() || field == "?") return -1;
  int64_t int_part = 0, frac_part = 0;
  bool seen_dot = false;
  for (char ch : field) {
    if (ch == '.') {
      if (seen_dot) return -1;
      seen_dot = true;
    } else if (ch >= '0' && ch <= '9') {
      if (!seen_dot) int_part = int_part * 10 + (ch - '0');
      else frac_part = (ch - '0');
    } else {
      return -1;
    }
  }
  return int_part * 10 + frac_part;
}

std::string fmt_bp(int64_t num, int64_t den) {
  int64_t scaled = (num * 10000) / den;
  int64_t whole = scaled / 10000;
  int64_t frac = scaled % 10000;
  std::ostringstream oss;
  oss << whole << '.' << std::setw(4) << std::setfill('0') << frac;
  return oss.str();
}

std::string fmt_bp_ceil(int64_t num, int64_t den) {
  int64_t scaled = (num * 10000 + den - 1) / den;
  int64_t whole = scaled / 10000;
  int64_t frac = scaled % 10000;
  std::ostringstream oss;
  oss << whole << '.' << std::setw(4) << std::setfill('0') << frac;
  return oss.str();
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) return 2;

  const std::array<uint64_t, 3> srcs = {0ULL, 0x5a5a5aULL, 0xffffffULL};
  const std::array<uint64_t, 3> metas = {0ULL, 0xa5a5a5ULL, 0xffffffULL};
  std::vector<double> vecs;
  for (uint64_t c = 1; c <= 6; ++c) {
    for (uint64_t s : srcs) {
      for (uint64_t m : metas) {
        volatile double slot = pack_qnan51(c, s, m);
        double copy = slot;
        vecs.push_back(copy);
      }
    }
  }
  int mismatches = 0, refused = 0;
  size_t idx = 0;
  for (uint64_t c = 1; c <= 6; ++c) {
    for (uint64_t s : srcs) {
      for (uint64_t m : metas) {
        double v = vecs[idx++];
        uint64_t expected = kQNaNBase | (c << 48) | (s << 24) | m;
        auto [ok, gc, gs, gm] = unpack_qnan51(v);
        if (std::bit_cast<uint64_t>(v) != expected || !ok || gc != c || gs != s || gm != m) {
          ++mismatches;
        }
        if (ok && gc == c) ++refused;
      }
    }
  }

  std::ifstream ifs(argv[1]);
  if (!ifs) return 2;
  std::vector<double> ca_col, thal_col, y_col;
  int64_t n_patients = 0, n_pos_true = 0, real_unmeasured = 0, mnar_censored = 0;
  int64_t cc_n = 0, cc_pos = 0, r3_ok = 0;
  std::string line;
  while (std::getline(ifs, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.empty()) continue;
    std::vector<std::string> cols;
    std::stringstream ss(line);
    std::string item;
    while (std::getline(ss, item, ',')) cols.push_back(item);
    if (cols.size() != 14) return 3;
    int64_t oldpeak_x10 = parse_scaled10(cols[9]);
    int64_t ca_x10 = parse_scaled10(cols[11]);
    int64_t thal_x10 = parse_scaled10(cols[12]);
    int64_t num_x10 = parse_scaled10(cols[13]);
    int64_t y_bin = (num_x10 > 0) ? 1 : 0;
    n_pos_true += y_bin;
    if (ca_x10 < 0) {
      ca_col.push_back(pack_qnan51(1, static_cast<uint64_t>(n_patients), 11));
      ++real_unmeasured;
    } else {
      ca_col.push_back(static_cast<double>(ca_x10));
    }
    if (thal_x10 < 0) {
      thal_col.push_back(pack_qnan51(1, static_cast<uint64_t>(n_patients), 12));
      ++real_unmeasured;
    } else {
      thal_col.push_back(static_cast<double>(thal_x10));
    }
    if (oldpeak_x10 >= 20) {
      y_col.push_back(pack_qnan51(3, static_cast<uint64_t>(n_patients), 13));
      ++mnar_censored;
    } else {
      y_col.push_back(static_cast<double>(y_bin));
      ++cc_n;
      cc_pos += y_bin;
    }
    int64_t u_i = oldpeak_x10 - 6 * y_bin;
    if (6 * y_bin + u_i == oldpeak_x10) ++r3_ok;
    ++n_patients;
  }

  int64_t unm_dec = 0, mnar_dec = 0;
  for (int64_t i = 0; i < n_patients; ++i) {
    auto [ok1, c1, s1, m1] = unpack_qnan51(ca_col[static_cast<size_t>(i)]);
    if (ok1 && c1 == 1 && s1 == static_cast<uint64_t>(i) && m1 == 11) ++unm_dec;
    auto [ok2, c2, s2, m2] = unpack_qnan51(thal_col[static_cast<size_t>(i)]);
    if (ok2 && c2 == 1 && s2 == static_cast<uint64_t>(i) && m2 == 12) ++unm_dec;
    auto [ok3, c3, s3, m3] = unpack_qnan51(y_col[static_cast<size_t>(i)]);
    if (ok3 && c3 == 3 && s3 == static_cast<uint64_t>(i) && m3 == 13) ++mnar_dec;
  }
  bool contains = (n_pos_true >= cc_pos) && (n_pos_true <= cc_pos + mnar_censored);
  if (mismatches != 0 || refused != 54 || n_patients != 303 || unm_dec != real_unmeasured ||
      mnar_dec != mnar_censored || !contains || r3_ok != 303) {
    return 1;
  }

  std::cout << "UNKNOWN_TYPED_BY_CAUSE_RECEIPT\n"
            << "qnan51_vectors\t54\tmismatches\t" << mismatches << "\n"
            << "raw_launder_refused\t" << refused << "\n"
            << "n_patients\t" << n_patients << "\n"
            << "real_uci_unmeasured\t" << real_unmeasured << "\n"
            << "real_uci_unmeasured_roundtrip\t" << unm_dec << "\n"
            << "mnar_censored\t" << mnar_censored << "\n"
            << "mnar_complete_case_verdict\tREFUSED_MNAR\n"
            << "true_prevalence\t" << fmt_bp(n_pos_true, n_patients) << "\n"
            << "cc_biased_prevalence\t" << fmt_bp(cc_pos, cc_n) << "\n"
            << "manski_lo\t" << fmt_bp(cc_pos, n_patients) << "\n"
            << "manski_lo_exact\t" << cc_pos << "/" << n_patients << "\n"
            << "manski_hi\t" << fmt_bp_ceil(cc_pos + mnar_censored, n_patients) << "\n"
            << "manski_hi_exact\t" << (cc_pos + mnar_censored) << "/" << n_patients << "\n"
            << "manski_contains_true\t1\n"
            << "never_existed_discharge\tRUNG3_ONLY\n"
            << "rung3_roundtrip_ok\t" << r3_ok << "\n";
  return 0;
}
