// tests/oracles/cleveland_human_verdict_twin.cpp
//
// Independent C++23 scientific reference twin for the pre-registered
// Cleveland Clinic Coronary Angiography verdict
// (demos/cleveland_human_verdict/PREREGISTRATION_2026-12-30.md).
//
// Reads datasets/san_real_patient/processed.cleveland.data directly, fits
// the locked ridge linear discriminant (lambda = 10.0) on complete cases of
// Study 101 (rows 1..151), evaluates locked held-out Study 202 (rows 152..303)
// under both the naive mode-imputed baseline and the 4-channel SoundEnclosure
// (val, err, u, K), prints the summary report, and optionally cross-checks
// Sounio's emitted report and .cert payloads (max_diff < 1e-12).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr int D = 13;
constexpr int P = 14;
constexpr double LAMBDA = 10.0;
constexpr double EPS_F64 = 2.220446049250313e-16;
constexpr double SIGMA_TRESTBPS = 2.0;
constexpr double SIGMA_CHOL = 6.0;
constexpr double SIGMA_THALACH = 2.0;
constexpr double SIGMA_OLDPEAK = 0.10;
constexpr double Z_95 = 1.96;
constexpr std::int64_t BETA_OFFSET = 100000000LL;         // 100 * 10^6
constexpr std::int64_t SCORE_SCALE = 1000000000LL;        // 10^9 (beta 10^6 * x 10^3)
constexpr std::int64_t SCORE_OFFSET = 1000000000000LL;    // 1000 * 10^9

struct Row {
  int row_id = 0; // 1-based
  std::array<double, D> x{};
  bool ca_miss = false;
  bool thal_miss = false;
  int num = 0;
  int y = 0;
};

struct PatientOut {
  int row_id = 0;
  bool ca_miss = false;
  bool thal_miss = false;
  int y = 0;
  int naive_pred = 0;
  double val = 0.0;
  double err_lo = 0.0;
  double err_hi = 0.0;
  double u = 0.0;
  double a95 = 0.0;
  double K = 0.0;
  double L = 0.0;
  double U = 0.0;
  int verdict = 0; // 1=RULE_IN, 2=RULE_OUT, 3=ABSTAIN
  std::array<double, D> x_eval{};
};

std::vector<Row> load_cleveland(const std::string& path) {
  std::ifstream in(path);
  if (!in) {
    std::cerr << "twin error: cannot open " << path << "\n";
    std::exit(2);
  }
  std::vector<Row> rows;
  std::string line;
  int rid = 0;
  while (std::getline(in, line)) {
    if (line.empty()) continue;
    rid++;
    Row r;
    r.row_id = rid;
    std::stringstream ss(line);
    std::string tok;
    int col = 0;
    while (std::getline(ss, tok, ',')) {
      if (!tok.empty() && tok.back() == '\r') tok.pop_back();
      if (col < D) {
        if (tok == "?") {
          if (col == 11) r.ca_miss = true;
          else if (col == 12) r.thal_miss = true;
          else {
            std::cerr << "twin error: unexpected missing col " << col << " row " << rid << "\n";
            std::exit(2);
          }
          r.x[col] = 0.0;
        } else {
          r.x[col] = std::stod(tok);
        }
      } else if (col == D) {
        r.num = std::stoi(tok);
        r.y = (r.num >= 1) ? 1 : 0;
      }
      col++;
    }
    if (col != 14) {
      std::cerr << "twin error: expected 14 cols at row " << rid << ", got " << col << "\n";
      std::exit(2);
    }
    rows.push_back(r);
  }
  return rows;
}

std::array<double, P> solve_linear(std::array<std::array<double, P>, P> A,
                                   std::array<double, P> b) {
  for (int k = 0; k < P; ++k) {
    int piv = k;
    double best = std::fabs(A[k][k]);
    for (int i = k + 1; i < P; ++i) {
      double v = std::fabs(A[i][k]);
      if (v > best) {
        best = v;
        piv = i;
      }
    }
    if (piv != k) {
      std::swap(A[piv], A[k]);
      std::swap(b[piv], b[k]);
    }
    double diag = A[k][k];
    for (int i = k + 1; i < P; ++i) {
      double f = A[i][k] / diag;
      for (int j = k; j < P; ++j) A[i][j] -= f * A[k][j];
      b[i] -= f * b[k];
    }
  }
  std::array<double, P> x{};
  for (int i = P - 1; i >= 0; --i) {
    double s = b[i];
    for (int j = i + 1; j < P; ++j) s -= A[i][j] * x[j];
    x[i] = s / A[i][i];
  }
  return x;
}

std::string build_cert(const std::array<double, P>& beta, const PatientOut& p) {
  // Format: 1 + 13*3 + 4 = 44 integers? Include beta0_lo, beta0_hi, 13*(blo, bhi, xm),
  // val_lo_n, val_hi_n, a95_n, ep_k_n => 45 unsigned decimal integers.
  std::ostringstream os;
  std::int64_t b0_lo = static_cast<std::int64_t>(std::floor(beta[0] * 1e6)) + BETA_OFFSET;
  std::int64_t b0_hi = static_cast<std::int64_t>(std::ceil(beta[0] * 1e6)) + BETA_OFFSET;
  std::int64_t sum_lo = (b0_lo - BETA_OFFSET) * 1000LL + SCORE_OFFSET;
  std::int64_t sum_hi = (b0_hi - BETA_OFFSET) * 1000LL + SCORE_OFFSET;
  os << b0_lo << " " << b0_hi;
  for (int j = 0; j < D; ++j) {
    std::int64_t bj_lo = static_cast<std::int64_t>(std::floor(beta[j + 1] * 1e6));
    std::int64_t bj_hi = static_cast<std::int64_t>(std::ceil(beta[j + 1] * 1e6));
    std::int64_t xj_m = static_cast<std::int64_t>(std::llround(p.x_eval[j] * 1000.0));
    sum_lo += bj_lo * xj_m;
    sum_hi += bj_hi * xj_m;
    os << " " << (bj_lo + BETA_OFFSET) << " " << (bj_hi + BETA_OFFSET) << " " << xj_m;
  }
  std::int64_t a95_n = static_cast<std::int64_t>(std::ceil(p.a95 * static_cast<double>(SCORE_SCALE)));
  std::int64_t ep_k_n = static_cast<std::int64_t>(std::ceil(p.K * static_cast<double>(SCORE_SCALE)));
  os << " " << sum_lo << " " << sum_hi << " " << a95_n << " " << ep_k_n << "\n";
  return os.str();
}

} // namespace

int main(int argc, char** argv) {
  std::string data_path = "datasets/san_real_patient/processed.cleveland.data";
  std::string sounio_report_path;
  std::string cert_decided_path;
  std::string cert_censored_path;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--data" && i + 1 < argc) data_path = argv[++i];
    else if (a == "--compare" && i + 1 < argc) sounio_report_path = argv[++i];
    else if (a == "--cert-decided" && i + 1 < argc) cert_decided_path = argv[++i];
    else if (a == "--cert-censored" && i + 1 < argc) cert_censored_path = argv[++i];
  }

  auto rows = load_cleveland(data_path);
  if (rows.size() != 303) {
    std::cerr << "twin error: expected 303 rows, got " << rows.size() << "\n";
    return 2;
  }

  // Study 101: rows 1..151 (indices 0..150), complete cases only.
  std::vector<const Row*> train;
  int disc_missing = 0;
  for (int i = 0; i < 151; ++i) {
    if (rows[i].ca_miss || rows[i].thal_miss) {
      disc_missing++;
    } else {
      train.push_back(&rows[i]);
    }
  }
  const int nc = static_cast<int>(train.size());

  std::array<double, D> mu{};
  std::array<double, D> sd{};
  for (int j = 0; j < D; ++j) {
    double s = 0.0;
    for (const Row* r : train) s += r->x[j];
    mu[j] = s / static_cast<double>(nc);
    double v = 0.0;
    for (const Row* r : train) {
      double d = r->x[j] - mu[j];
      v += d * d;
    }
    sd[j] = std::sqrt(v / static_cast<double>(nc));
  }

  std::array<std::array<double, P>, P> A{};
  std::array<double, P> rhs{};
  for (int i = 0; i < P; ++i) A[i][i] = LAMBDA;
  for (const Row* r : train) {
    std::array<double, P> z{};
    z[0] = 1.0;
    for (int j = 0; j < D; ++j) z[j + 1] = (r->x[j] - mu[j]) / sd[j];
    double yt = (r->y == 1) ? 1.0 : -1.0;
    for (int a = 0; a < P; ++a) {
      rhs[a] += z[a] * yt;
      for (int b = 0; b < P; ++b) A[a][b] += z[a] * z[b];
    }
  }
  auto w = solve_linear(A, rhs);

  std::array<double, P> beta{};
  double sum_bm = 0.0;
  for (int j = 0; j < D; ++j) {
    beta[j + 1] = w[j + 1] / sd[j];
    sum_bm += beta[j + 1] * mu[j];
  }
  beta[0] = w[0] - sum_bm;

  // Discovery (Study 101) complete-case training accuracy
  int disc_err = 0;
  for (const Row* r : train) {
    double m = beta[0];
    for (int j = 0; j < D; ++j) m += beta[j + 1] * r->x[j];
    int pred = (m > 0.0) ? 1 : 0;
    if (pred != r->y) disc_err++;
  }

  // Aleatory GUM measurement uncertainty (constant across patients)
  double u_sq = 0.0;
  u_sq += (beta[1 + 3] * SIGMA_TRESTBPS) * (beta[1 + 3] * SIGMA_TRESTBPS);
  u_sq += (beta[1 + 4] * SIGMA_CHOL) * (beta[1 + 4] * SIGMA_CHOL);
  u_sq += (beta[1 + 7] * SIGMA_THALACH) * (beta[1 + 7] * SIGMA_THALACH);
  u_sq += (beta[1 + 9] * SIGMA_OLDPEAK) * (beta[1 + 9] * SIGMA_OLDPEAK);
  double u_val = std::sqrt(u_sq);
  double a95_val = Z_95 * u_val;

  // Study 202: locked held-out rows 152..303 (indices 151..302)
  int n_val = 0, naive_err = 0, decided = 0, decided_err = 0, abstained = 0;
  int rule_in = 0, rule_out = 0;
  int censored_total = 0, censored_naive_err = 0, censored_abstain = 0, censored_straddle_decided = 0;
  std::vector<PatientOut> outs;
  int first_decided_idx = -1;
  int first_censored_abstain_idx = -1;

  for (int i = 151; i < 303; ++i) {
    const Row& r = rows[i];
    n_val++;
    // Naive mode imputation
    double m_naive = beta[0];
    for (int j = 0; j < D; ++j) {
      double xv = r.x[j];
      if (j == 11 && r.ca_miss) xv = 0.0;
      if (j == 12 && r.thal_miss) xv = 3.0;
      m_naive += beta[j + 1] * xv;
    }
    int naive_pred = (m_naive > 0.0) ? 1 : 0;
    if (naive_pred != r.y) naive_err++;

    // Certified 4-channel SoundEnclosure
    PatientOut po;
    po.row_id = r.row_id;
    po.ca_miss = r.ca_miss;
    po.thal_miss = r.thal_miss;
    po.y = r.y;
    po.naive_pred = naive_pred;
    double val = beta[0];
    double scale = 1.0 + std::fabs(beta[0]);
    for (int j = 0; j < D; ++j) {
      double xv = r.x[j];
      if (j == 11 && r.ca_miss) xv = 1.5;
      if (j == 12 && r.thal_miss) xv = 5.0;
      po.x_eval[j] = xv;
      double term = beta[j + 1] * xv;
      val += term;
      scale += std::fabs(term);
    }
    double rrad = 64.0 * EPS_F64 * scale;
    po.val = val;
    po.err_lo = val - rrad;
    po.err_hi = val + rrad;
    po.u = u_val;
    po.a95 = a95_val;
    po.K = (r.ca_miss ? std::fabs(beta[1 + 11]) * 1.5 : 0.0) +
           (r.thal_miss ? std::fabs(beta[1 + 12]) * 2.0 : 0.0);
    po.L = po.err_lo - po.a95 - po.K;
    po.U = po.err_hi + po.a95 + po.K;
    if (po.L > 0.0) {
      po.verdict = 1;
      rule_in++;
      decided++;
      if (r.y != 1) decided_err++;
      if (first_decided_idx < 0 && !r.ca_miss && !r.thal_miss) first_decided_idx = static_cast<int>(outs.size());
    } else if (po.U < 0.0) {
      po.verdict = 2;
      rule_out++;
      decided++;
      if (r.y != 0) decided_err++;
      if (first_decided_idx < 0 && !r.ca_miss && !r.thal_miss) first_decided_idx = static_cast<int>(outs.size());
    } else {
      po.verdict = 3;
      abstained++;
      if (first_censored_abstain_idx < 0 && (r.ca_miss || r.thal_miss)) first_censored_abstain_idx = static_cast<int>(outs.size());
    }
    if (r.ca_miss || r.thal_miss) {
      censored_total++;
      if (naive_pred != r.y) censored_naive_err++;
      if (po.verdict == 3) censored_abstain++;
      // Check if Knightian interval alone straddles 0.0
      double kl = po.val - po.K;
      double ku = po.val + po.K;
      if (kl <= 0.0 && ku >= 0.0 && po.verdict != 3) censored_straddle_decided++;
    }
    outs.push_back(po);
  }

  std::cout << std::setprecision(15);
  std::cout << "STUDY101 n_complete=" << nc << " n_missing=" << disc_missing
            << " disc_err=" << disc_err << "\n";
  std::cout << "STUDY202 n_val=" << n_val
            << " naive_err=" << naive_err
            << " decided=" << decided
            << " decided_err=" << decided_err
            << " abstained=" << abstained
            << " rule_in=" << rule_in
            << " rule_out=" << rule_out
            << " u=" << u_val
            << " a95=" << a95_val << "\n";
  std::cout << "CENSORED total=" << censored_total
            << " naive_err=" << censored_naive_err
            << " abstained=" << censored_abstain
            << " straddle_decided=" << censored_straddle_decided << "\n";
  std::cout << "BETA";
  for (int j = 0; j < P; ++j) std::cout << " " << beta[j];
  std::cout << "\n";
  for (const auto& po : outs) {
    if (po.ca_miss || po.thal_miss) {
      std::cout << "CENS_ROW " << po.row_id
                << " ca_miss=" << (po.ca_miss ? 1 : 0)
                << " thal_miss=" << (po.thal_miss ? 1 : 0)
                << " y=" << po.y
                << " naive_pred=" << po.naive_pred
                << " val=" << po.val
                << " K=" << po.K
                << " L=" << po.L
                << " U=" << po.U
                << " verdict=" << po.verdict << "\n";
    }
  }
  if (first_decided_idx >= 0) {
    std::cout << "REP_DECIDED row=" << outs[first_decided_idx].row_id
              << " verdict=" << outs[first_decided_idx].verdict
              << " val=" << outs[first_decided_idx].val
              << " a95=" << outs[first_decided_idx].a95
              << " K=" << outs[first_decided_idx].K << "\n";
    if (!cert_decided_path.empty()) {
      std::ofstream cf(cert_decided_path);
      cf << build_cert(beta, outs[first_decided_idx]);
    }
  }
  if (first_censored_abstain_idx >= 0) {
    std::cout << "REP_CENSORED row=" << outs[first_censored_abstain_idx].row_id
              << " verdict=" << outs[first_censored_abstain_idx].verdict
              << " val=" << outs[first_censored_abstain_idx].val
              << " a95=" << outs[first_censored_abstain_idx].a95
              << " K=" << outs[first_censored_abstain_idx].K << "\n";
    if (!cert_censored_path.empty()) {
      std::ofstream cf(cert_censored_path);
      cf << build_cert(beta, outs[first_censored_abstain_idx]);
    }
  }

  // Optional strict cross-check against Sounio dump file:
  // Expects lines:
  //   BETA b0 b1 ... b13
  //   ROW row_id naive_pred verdict val err_lo err_hi u a95 K
  //   CERT_DECIDED <raw cert line>
  //   CERT_CENSORED <raw cert line>
  if (!sounio_report_path.empty()) {
    std::ifstream sf(sounio_report_path);
    if (!sf) {
      std::cerr << "twin error: cannot open Sounio report " << sounio_report_path << "\n";
      return 2;
    }
    double max_diff = 0.0;
    int seen_beta = 0, seen_rows = 0, mismatches = 0;
    int cert_d_ok = 0, cert_c_ok = 0;
    std::string want_d = (first_decided_idx >= 0) ? build_cert(beta, outs[first_decided_idx]) : "";
    std::string want_c = (first_censored_abstain_idx >= 0) ? build_cert(beta, outs[first_censored_abstain_idx]) : "";
    if (!want_d.empty() && want_d.back() == '\n') want_d.pop_back();
    if (!want_c.empty() && want_c.back() == '\n') want_c.pop_back();

    std::string line;
    while (std::getline(sf, line)) {
      if (line.rfind("BETA ", 0) == 0) {
        std::istringstream ls(line.substr(5));
        for (int j = 0; j < P; ++j) {
          double sb = 0.0;
          ls >> sb;
          max_diff = std::max(max_diff, std::fabs(sb - beta[j]));
        }
        seen_beta = 1;
      } else if (line.rfind("ROW ", 0) == 0) {
        std::istringstream ls(line.substr(4));
        int rid = 0, np = 0, vd = 0;
        double sv = 0, sel = 0, seh = 0, su = 0, sa = 0, sk = 0;
        ls >> rid >> np >> vd >> sv >> sel >> seh >> su >> sa >> sk;
        int idx = rid - 152;
        if (idx < 0 || idx >= static_cast<int>(outs.size())) {
          std::cerr << "TWIN_FAIL bad row_id " << rid << "\n";
          return 1;
        }
        const auto& po = outs[idx];
        if (np != po.naive_pred || vd != po.verdict) {
          std::cerr << "TWIN_FAIL row " << rid << " verdict mismatch\n";
          mismatches++;
        }
        max_diff = std::max(max_diff, std::fabs(sv - po.val));
        max_diff = std::max(max_diff, std::fabs(sel - po.err_lo));
        max_diff = std::max(max_diff, std::fabs(seh - po.err_hi));
        max_diff = std::max(max_diff, std::fabs(su - po.u));
        max_diff = std::max(max_diff, std::fabs(sa - po.a95));
        max_diff = std::max(max_diff, std::fabs(sk - po.K));
        seen_rows++;
      } else if (line.rfind("CERT_DECIDED ", 0) == 0) {
        std::string got = line.substr(13);
        if (got == want_d) cert_d_ok = 1;
        else {
          std::cerr << "TWIN_FAIL CERT_DECIDED mismatch\n  sounio: " << got << "\n  cpp23 : " << want_d << "\n";
          mismatches++;
        }
      } else if (line.rfind("CERT_CENSORED ", 0) == 0) {
        std::string got = line.substr(14);
        if (got == want_c) cert_c_ok = 1;
        else {
          std::cerr << "TWIN_FAIL CERT_CENSORED mismatch\n  sounio: " << got << "\n  cpp23 : " << want_c << "\n";
          mismatches++;
        }
      }
    }
    if (!seen_beta || seen_rows != 152 || mismatches != 0 || max_diff > 1e-12 || !cert_d_ok || !cert_c_ok) {
      std::cerr << "TWIN_FAIL beta=" << seen_beta << " rows=" << seen_rows
                << " mismatches=" << mismatches << " max_diff=" << max_diff
                << " cert_d=" << cert_d_ok << " cert_c=" << cert_c_ok << "\n";
      return 1;
    }
    std::cout << "TWIN_PASS rows=" << seen_rows << " max_diff=" << std::scientific
              << std::setprecision(3) << max_diff << " tol=1.000e-12 cert_exact=2/2\n";
  }

  return 0;
}
