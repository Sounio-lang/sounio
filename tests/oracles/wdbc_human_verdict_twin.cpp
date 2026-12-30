// tests/oracles/wdbc_human_verdict_twin.cpp
//
// Independent C++23 scientific oracle for the pre-registered Wisconsin Diagnostic
// Breast Cancer (WDBC) Study 303 / Study 404 human cohort verdict.
//
// Recomputes from raw datasets/san_real_patient/wdbc.data:
//   - Diagonal-variance Fisher LDA fitted strictly on Study 303 (rows 1..284)
//   - All 285 Study 404 held-out margins, empirical SE uncertainty u_i,
//     Knightian stain+4sf quantization half-width K_i, [L_i, U_i] enclosures,
//     and tri-valued verdicts
//   - Exact 36-integer Layer-3 Sporos .cert payloads for representative decided
//     and abstained borderline biopsies.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr int N_FEAT = 10;
constexpr int N_TOTAL = 569;
constexpr int N_DISC = 284;
constexpr double EPS_VAR = 1.0e-12;
constexpr double W_SCALE = 10000.0;
constexpr double X_SCALE = 10000.0;
constexpr double S_SCALE = 100000000.0;
constexpr std::int64_t X_SCALE_I = 10000;
constexpr std::int64_t W_OFFSET = 100000000000LL;
constexpr std::int64_t S_OFFSET = 1000000000000000LL;

struct Row {
  int y = 0;
  std::array<double, N_FEAT> x{};
  std::array<double, N_FEAT> se{};
};

double quant_half_ulp_4sf(double v) {
  double av = std::fabs(v);
  if (av == 0.0) return 0.0;
  double p = 1.0;
  int e = 0;
  while (av >= p * 10.0 && e < 20) { p *= 10.0; ++e; }
  while (av < p && e > -20) { p /= 10.0; --e; }
  return 0.5 * p * 0.001;
}

std::string build_cert(double bias, const std::array<double, N_FEAT>& w,
                       const std::array<double, N_FEAT>& x,
                       double u_val, double k_val) {
  auto b_lo = static_cast<std::int64_t>(std::floor(bias * W_SCALE));
  auto b_hi = static_cast<std::int64_t>(std::ceil(bias * W_SCALE));
  std::int64_t sum_lo = b_lo * X_SCALE_I + S_OFFSET;
  std::int64_t sum_hi = b_hi * X_SCALE_I + S_OFFSET;
  std::ostringstream oss;
  oss << (b_lo + W_OFFSET) << " " << (b_hi + W_OFFSET);
  for (int j = 0; j < N_FEAT; ++j) {
    auto wj_lo = static_cast<std::int64_t>(std::floor(w[j] * W_SCALE));
    auto wj_hi = static_cast<std::int64_t>(std::ceil(w[j] * W_SCALE));
    auto xj_s = static_cast<std::int64_t>(std::llround(x[j] * X_SCALE));
    sum_lo += wj_lo * xj_s;
    sum_hi += wj_hi * xj_s;
    oss << " " << (wj_lo + W_OFFSET) << " " << (wj_hi + W_OFFSET) << " " << xj_s;
  }
  auto u_s = static_cast<std::int64_t>(std::ceil(u_val * S_SCALE));
  auto k_s = static_cast<std::int64_t>(std::ceil(k_val * S_SCALE));
  oss << " " << sum_lo << " " << sum_hi << " " << u_s << " " << k_s << "\n";
  return oss.str();
}

std::vector<Row> load_wdbc(const std::string& path) {
  std::ifstream in(path);
  if (!in) {
    std::fprintf(stderr, "cannot open %s\n", path.c_str());
    std::exit(2);
  }
  std::vector<Row> rows;
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty()) continue;
    std::stringstream ss(line);
    std::string tok;
    Row r;
    int col = 0;
    while (std::getline(ss, tok, ',')) {
      if (col == 1) r.y = (tok == "M") ? 1 : 0;
      else if (col >= 2 && col <= 11) r.x[col - 2] = std::stod(tok);
      else if (col >= 12 && col <= 21) r.se[col - 12] = std::stod(tok);
      ++col;
    }
    if (col >= 22) rows.push_back(r);
  }
  if (static_cast<int>(rows.size()) != N_TOTAL) {
    std::fprintf(stderr, "expected %d rows, got %zu\n", N_TOTAL, rows.size());
    std::exit(2);
  }
  return rows;
}

} // namespace

int main(int argc, char** argv) {
  std::string data_path = "datasets/san_real_patient/wdbc.data";
  std::string compare_path;
  std::string cert_dec_path;
  std::string cert_abs_path;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--data" && i + 1 < argc) data_path = argv[++i];
    else if (a == "--compare" && i + 1 < argc) compare_path = argv[++i];
    else if (a == "--cert-decided" && i + 1 < argc) cert_dec_path = argv[++i];
    else if (a == "--cert-abstained" && i + 1 < argc) cert_abs_path = argv[++i];
  }

  auto rows = load_wdbc(data_path);
  std::array<double, N_FEAT> mu_pos{}, mu_neg{}, mu_all{}, var_all{}, w{};
  int n_pos = 0, n_neg = 0;
  for (int i = 0; i < N_DISC; ++i) {
    if (rows[i].y == 1) {
      ++n_pos;
      for (int j = 0; j < N_FEAT; ++j) {
        mu_pos[j] += rows[i].x[j];
        mu_all[j] += rows[i].x[j];
      }
    } else {
      ++n_neg;
      for (int j = 0; j < N_FEAT; ++j) {
        mu_neg[j] += rows[i].x[j];
        mu_all[j] += rows[i].x[j];
      }
    }
  }
  for (int j = 0; j < N_FEAT; ++j) {
    mu_pos[j] /= n_pos;
    mu_neg[j] /= n_neg;
    mu_all[j] /= N_DISC;
  }
  for (int i = 0; i < N_DISC; ++i) {
    for (int j = 0; j < N_FEAT; ++j) {
      double d = rows[i].x[j] - mu_all[j];
      var_all[j] += d * d;
    }
  }
  double bias = 0.0;
  for (int j = 0; j < N_FEAT; ++j) {
    double v = var_all[j] / N_DISC + EPS_VAR;
    w[j] = (mu_pos[j] - mu_neg[j]) / v;
    bias -= 0.5 * w[j] * (mu_pos[j] + mu_neg[j]);
  }

  struct EvalRec {
    int row_1based = 0, naive_pred = 0, verdict = 0;
    double m = 0, u = 0, k = 0, lo = 0, hi = 0;
  };
  std::vector<EvalRec> evals;
  bool rep_d = false, rep_a = false;
  std::string cert_d, cert_a;
  for (int i = N_DISC; i < N_TOTAL; ++i) {
    double m = bias, u2 = 0.0, k = 0.0;
    for (int j = 0; j < N_FEAT; ++j) {
      m += w[j] * rows[i].x[j];
      double ws = w[j] * rows[i].se[j];
      u2 += ws * ws;
      k += std::fabs(w[j]) * (0.10 * rows[i].se[j] + quant_half_ulp_4sf(rows[i].x[j]));
    }
    double u = std::sqrt(u2);
    double rad = u + k;
    double lo = m - rad;
    double hi = m + rad;
    int verdict = (lo > 0.0) ? 1 : (hi < 0.0 ? 2 : 3);
    int naive_pred = (m > 0.0) ? 1 : 0;
    evals.push_back({i + 1, naive_pred, verdict, m, u, k, lo, hi});
    if ((verdict == 1 || verdict == 2) && !rep_d) {
      rep_d = true;
      cert_d = build_cert(bias, w, rows[i].x, u, k);
    }
    if (verdict == 3 && !rep_a) {
      rep_a = true;
      cert_a = build_cert(bias, w, rows[i].x, u, k);
    }
  }

  if (!cert_dec_path.empty()) {
    std::ofstream out(cert_dec_path, std::ios::binary);
    out << cert_d;
  }
  if (!cert_abs_path.empty()) {
    std::ofstream out(cert_abs_path, std::ios::binary);
    out << cert_a;
  }

  if (compare_path.empty()) {
    std::printf("TWIN_ONLY rows=%zu bias=%.15f\n", evals.size(), bias);
    return 0;
  }

  std::ifstream rep(compare_path);
  if (!rep) {
    std::fprintf(stderr, "cannot open %s\n", compare_path.c_str());
    return 2;
  }
  double max_diff = 0.0;
  int seen = 0, cert_exact = 0;
  std::string line;
  while (std::getline(rep, line)) {
    if (line.rfind("BIAS ", 0) == 0) {
      double sb = std::stod(line.substr(5));
      max_diff = std::max(max_diff, std::fabs(sb - bias));
    } else if (line.rfind("WEIGHT ", 0) == 0) {
      std::istringstream iss(line.substr(7));
      int j = 0; double sw = 0.0;
      iss >> j >> sw;
      max_diff = std::max(max_diff, std::fabs(sw - w[j]));
    } else if (line.rfind("ROW ", 0) == 0) {
      std::istringstream iss(line.substr(4));
      int r1 = 0, sn = 0, sv = 0;
      double sm = 0, sel = 0, seh = 0, su = 0, sk = 0, slo = 0, shi = 0;
      iss >> r1 >> sn >> sv >> sm >> sel >> seh >> su >> sk >> slo >> shi;
      const auto& er = evals.at(r1 - (N_DISC + 1));
      if (sn != er.naive_pred || sv != er.verdict) {
        std::fprintf(stderr, "mismatch row %d: sounio=(%d,%d) twin=(%d,%d)\n",
                     r1, sn, sv, er.naive_pred, er.verdict);
        return 1;
      }
      max_diff = std::max(max_diff, std::fabs(sm - er.m));
      max_diff = std::max(max_diff, std::fabs(su - er.u));
      max_diff = std::max(max_diff, std::fabs(sk - er.k));
      max_diff = std::max(max_diff, std::fabs(slo - er.lo));
      max_diff = std::max(max_diff, std::fabs(shi - er.hi));
      ++seen;
    } else if (line.rfind("CERT_DECIDED ", 0) == 0) {
      if (line.substr(13) + "\n" == cert_d) ++cert_exact;
      else { std::fprintf(stderr, "CERT_DECIDED mismatch\n"); return 1; }
    } else if (line.rfind("CERT_ABSTAINED ", 0) == 0) {
      if (line.substr(15) + "\n" == cert_a) ++cert_exact;
      else { std::fprintf(stderr, "CERT_ABSTAINED mismatch\n"); return 1; }
    }
  }

  constexpr double TOL = 1.0e-11;
  if (seen != static_cast<int>(evals.size()) || max_diff >= TOL || cert_exact != 2) {
    std::fprintf(stderr, "TWIN_FAIL rows=%d max_diff=%.3e cert_exact=%d/2\n",
                 seen, max_diff, cert_exact);
    return 1;
  }
  std::printf("TWIN_PASS rows=%d max_diff=%.3e tol=%.3e cert_exact=%d/2\n",
              seen, max_diff, TOL, cert_exact);
  return 0;
}
