// tests/oracles/faers_cyp_ddi_verdict_twin.cpp
//
// Clean-room C++23 oracle twin for
// demos/faers_cyp_ddi_verdict/faers_cyp_ddi_verdict.sio.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace {

using i64 = std::int64_t;
constexpr i64 B_PERM = 10000;

inline i64 lcg_next(i64 s) { return (s * 1103515245LL + 12345LL) & 2147483647LL; }

std::vector<std::string> split_csv(const std::string& line) {
  std::vector<std::string> out;
  std::size_t p = 0;
  while (p <= line.size()) {
    auto c = line.find(',', p);
    if (c == std::string::npos) { out.push_back(line.substr(p)); break; }
    out.push_back(line.substr(p, c - p));
    p = c + 1;
  }
  return out;
}

std::vector<std::string> read_lines(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("missing " + path);
  std::string raw((std::istreambuf_iterator<char>(f)), {});
  std::vector<std::string> out;
  std::size_t p = 0;
  while (p < raw.size()) {
    auto nl = raw.find('\n', p);
    if (nl == std::string::npos) nl = raw.size();
    std::string ln = raw.substr(p, nl - p);
    if (!ln.empty() && ln.back() == '\r') ln.pop_back();
    if (!ln.empty()) out.push_back(ln);
    p = nl + 1;
  }
  return out;
}

std::array<i64, 8> oct_mul(const std::array<i64, 8>& a, const std::array<i64, 8>& b) {
  return {
    a[0]*b[0] - a[1]*b[1] - a[2]*b[2] - a[3]*b[3] - a[4]*b[4] - a[5]*b[5] - a[6]*b[6] - a[7]*b[7],
    a[0]*b[1] + a[1]*b[0] + a[2]*b[3] - a[3]*b[2] + a[4]*b[5] - a[5]*b[4] - a[6]*b[7] + a[7]*b[6],
    a[0]*b[2] - a[1]*b[3] + a[2]*b[0] + a[3]*b[1] + a[4]*b[6] + a[5]*b[7] - a[6]*b[4] - a[7]*b[5],
    a[0]*b[3] + a[1]*b[2] - a[2]*b[1] + a[3]*b[0] + a[4]*b[7] - a[5]*b[6] + a[6]*b[5] - a[7]*b[4],
    a[0]*b[4] - a[1]*b[5] - a[2]*b[6] - a[3]*b[7] + a[4]*b[0] + a[5]*b[1] + a[6]*b[2] + a[7]*b[3],
    a[0]*b[5] + a[1]*b[4] - a[2]*b[7] + a[3]*b[6] - a[4]*b[1] + a[5]*b[0] - a[6]*b[3] + a[7]*b[2],
    a[0]*b[6] + a[1]*b[7] + a[2]*b[4] - a[3]*b[5] - a[4]*b[2] + a[5]*b[3] + a[6]*b[0] - a[7]*b[1],
    a[0]*b[7] - a[1]*b[6] + a[2]*b[5] + a[3]*b[4] - a[4]*b[3] - a[5]*b[2] + a[6]*b[1] + a[7]*b[0],
  };
}

i64 assoc_sq(i64 bi, i64 bj, i64 bk) {
  std::array<i64, 8> a{}, b{}, c{};
  a[bi] = b[bj] = c[bk] = 1;
  auto lhs = oct_mul(oct_mul(a, b), c);
  auto rhs = oct_mul(a, oct_mul(b, c));
  i64 s = 0;
  for (int i = 0; i < 8; ++i) s += (lhs[i] - rhs[i]) * (lhs[i] - rhs[i]);
  return s;
}

double diff_means(const std::vector<double>& v, const std::vector<i64>& l) {
  double s0 = 0, s1 = 0; i64 c0 = 0, c1 = 0;
  for (std::size_t i = 0; i < v.size(); ++i) {
    if (l[i]) { s1 += v[i]; c1++; } else { s0 += v[i]; c0++; }
  }
  return (s0 / c0) - (s1 / c1);
}

std::string get_kv(const std::string& line, const std::string& key) {
  std::string pat = key + "=";
  auto p = line.find(pat);
  if (p == std::string::npos) return "";
  p += pat.size();
  auto e = line.find(' ', p);
  return line.substr(p, e == std::string::npos ? std::string::npos : e - p);
}

} // namespace

int main(int argc, char** argv) {
  if (argc != 2) { std::cerr << "usage: faers_cyp_ddi_verdict_twin <report.txt>\n"; return 2; }
  std::map<std::string, i64> cyp;
  auto cm = read_lines("data/cyp_drug_mapping.csv");
  for (std::size_t i = 1; i < cm.size(); ++i) {
    auto cols = split_csv(cm[i]);
    cyp[cols[2]] = std::stoll(cols[4]);
  }
  i64 mismatch = 0, total_cases_db = 0;
  auto check_tbl = [&](const std::string& p, int cc, int ct, int ca) {
    auto ls = read_lines(p);
    std::vector<i64> fano, cases, temp;
    std::vector<double> asym;
    for (std::size_t i = 1; i < ls.size(); ++i) {
      auto c = split_csv(ls[i]);
      i64 isf = (c[3] == "True") ? 1 : 0;
      i64 sq = assoc_sq(cyp[c[0]], cyp[c[1]], cyp[c[2]]);
      if ((isf && sq != 0) || (!isf && sq != 4)) mismatch++;
      fano.push_back(isf);
      cases.push_back(std::stoll(c[cc]));
      temp.push_back(std::stoll(c[ct]));
      asym.push_back(std::stod(c[ca]));
    }
    return std::tuple{fano, cases, temp, asym};
  };
  auto t1 = check_tbl("data/faers_168_results.csv", 5, 8, 9);
  auto t3 = check_tbl("data/faers_expanded.csv", 6, 9, 10);
  auto [fano, cases, temp, asym] = check_tbl("data/faers_drugbank.csv", 6, 9, 10);
  (void)t1; (void)t3;
  for (auto x : cases) total_cases_db += x;

  std::vector<double> va; std::vector<i64> vf;
  for (std::size_t i = 0; i < fano.size(); ++i) {
    if (temp[i] > 0 && asym[i] >= 0.0) { va.push_back(asym[i]); vf.push_back(fano[i]); }
  }
  double obs_da = diff_means(va, vf);
  i64 seed_a = 20270101LL, ge_a = 0;
  for (i64 b = 0; b < B_PERM; ++b) {
    auto pl = vf;
    for (i64 k = static_cast<i64>(pl.size()) - 1; k > 0; --k) {
      seed_a = lcg_next(seed_a);
      std::swap(pl[k], pl[seed_a % (k + 1)]);
    }
    if (diff_means(va, pl) >= obs_da - 1e-12) ge_a++;
  }
  std::vector<double> cf(cases.begin(), cases.end());
  double obs_dc = diff_means(cf, fano);
  i64 seed_c = 20270102LL, ge_c = 0;
  for (i64 b = 0; b < B_PERM; ++b) {
    auto pl = fano;
    for (i64 k = static_cast<i64>(pl.size()) - 1; k > 0; --k) {
      seed_c = lcg_next(seed_c);
      std::swap(pl[k], pl[seed_c % (k + 1)]);
    }
    if (diff_means(cf, pl) >= obs_dc - 1e-12) ge_c++;
  }
  i64 demog_miss = 0;
  auto dl = read_lines("data/faers_demographics.csv");
  for (std::size_t i = 1; i < dl.size(); ++i) {
    auto c = split_csv(dl[i]);
    if (std::stod(c[6]) < 0.0 || std::stod(c[8]) < 0.0) demog_miss++;
  }

  std::ifstream rep(argv[1]);
  std::string ln, line_fp, line_ha, line_hb;
  while (std::getline(rep, ln)) {
    if (ln.rfind("FANO_PARTITION ", 0) == 0) line_fp = ln;
    if (ln.rfind("DRUGBANK_H2a ", 0) == 0) line_ha = ln;
    if (ln.rfind("DRUGBANK_H2b ", 0) == 0) line_hb = ln;
  }
  auto chk_i = [&](const std::string& l, const std::string& k, i64 want) {
    i64 got = std::stoll(get_kv(l, k));
    if (got != want) { std::cerr << "MISMATCH " << k << ": " << got << " vs " << want << "\n"; std::exit(1); }
  };
  double max_diff = 0.0;
  auto chk_d = [&](const std::string& l, const std::string& k, double want) {
    double got = std::stod(get_kv(l, k));
    double d = std::fabs(got - want);
    max_diff = std::max(max_diff, d);
    if (d > 5e-6) { std::cerr << "MISMATCH " << k << ": " << got << " vs " << want << "\n"; std::exit(1); }
  };
  chk_i(line_fp, "mismatch", mismatch);
  chk_i(line_fp, "cases_db", total_cases_db);
  chk_i(line_fp, "demog_miss_refused", demog_miss);
  chk_i(line_ha, "n_valid", static_cast<i64>(va.size()));
  chk_d(line_ha, "diff", obs_da);
  chk_i(line_ha, "ge", ge_a);
  chk_d(line_hb, "diff", obs_dc);
  chk_i(line_hb, "ge", ge_c);
  std::cout << "FAERS_TWIN_PASS cases_db=" << total_cases_db
            << " ge_a=" << ge_a << " ge_c=" << ge_c
            << " max_diff=" << max_diff << "\n";
  return 0;
}
