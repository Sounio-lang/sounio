// tests/oracles/haberman_survival_verdict_twin.cpp
//
// Independent C++23 scientific twin for the pre-registered Haberman Survival
// Verdict (Billings Hospital 1958-1970, N = 306, Studies 707/808).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr int N_TOTAL = 306;
constexpr int N_DISC = 153;
constexpr int N_EVAL = 153;
constexpr int N_FEAT = 3;
constexpr double EPS_VAR = 1.0e-9;
constexpr double K_HER2 = 0.25;
constexpr double HALF_Q4 = 0.00005;

double quant4(double x) {
  return std::llround(x * 10000.0) / 10000.0;
}

} // namespace

int main(int argc, char** argv) {
  std::string compare_path;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--compare" && i + 1 < argc) compare_path = argv[++i];
  }
  std::ifstream in("datasets/san_real_patient/haberman.data");
  if (!in) { std::fprintf(stderr, "cannot open haberman.data\n"); return 2; }

  struct Row { int age, yr, nd, y; std::array<double, 3> x; };
  std::vector<Row> rows;
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty()) continue;
    int a = 0, yr = 0, nd = 0, cls = 0;
    if (std::sscanf(line.c_str(), "%d,%d,%d,%d", &a, &yr, &nd, &cls) != 4) return 2;
    rows.push_back({a, yr, nd, cls == 2 ? 1 : 0, {double(a), double(yr), std::log(1.0 + double(nd))}});
  }
  if (int(rows.size()) != N_TOTAL) return 2;

  std::array<double, 3> mu_p{}, mu_n{}, mu_a{}, var_a{};
  int n_p = 0, n_n = 0;
  for (int i = 0; i < N_TOTAL; i += 2) {
    if (rows[i].y == 1) { ++n_p; for (int j = 0; j < N_FEAT; ++j) mu_p[j] += rows[i].x[j]; }
    else { ++n_n; for (int j = 0; j < N_FEAT; ++j) mu_n[j] += rows[i].x[j]; }
    for (int j = 0; j < N_FEAT; ++j) mu_a[j] += rows[i].x[j];
  }
  for (int j = 0; j < N_FEAT; ++j) {
    mu_p[j] /= n_p; mu_n[j] /= n_n; mu_a[j] /= N_DISC;
  }
  for (int i = 0; i < N_TOTAL; i += 2)
    for (int j = 0; j < N_FEAT; ++j) {
      double d = rows[i].x[j] - mu_a[j];
      var_a[j] += d * d;
    }

  std::array<double, 3> w{}, wq{};
  double bias = 0.0;
  for (int j = 0; j < N_FEAT; ++j) {
    w[j] = (mu_p[j] - mu_n[j]) / (var_a[j] / N_DISC + EPS_VAR);
    wq[j] = quant4(w[j]);
    bias -= 0.5 * w[j] * (mu_p[j] + mu_n[j]);
  }
  bias += std::log(double(n_p) / double(n_n));
  double bq = quant4(bias);
  double s_yr = 1.0 / std::sqrt(12.0);

  struct Eval { double m, lo, hi, u; int dec; };
  std::array<Eval, N_TOTAL> ev{};
  for (int i = 1; i < N_TOTAL; i += 2) {
    double m = bias;
    double lo = bq - HALF_Q4, hi = bq + HALF_Q4;
    for (int j = 0; j < N_FEAT; ++j) {
      double xv = rows[i].x[j];
      m += w[j] * xv;
      double c1 = (wq[j] - HALF_Q4) * xv;
      double c2 = (wq[j] + HALF_Q4) * xv;
      lo += std::min(c1, c2);
      hi += std::max(c1, c2);
    }
    double nd = double(rows[i].nd);
    double s2 = std::sqrt(nd + 0.25) / (1.0 + nd);
    double u = std::sqrt((w[0]*s_yr)*(w[0]*s_yr) + (w[1]*s_yr)*(w[1]*s_yr) + (w[2]*s2)*(w[2]*s2));
    double r = K_HER2 + u;
    int dec = (lo - r > 0.0) ? 1 : (hi + r < 0.0 ? 2 : 3);
    ev[i] = {m, lo, hi, u, dec};
  }

  if (compare_path.empty()) { std::puts("TWIN_ONLY OK"); return 0; }
  std::ifstream rep(compare_path);
  int seen = 0;
  double max_diff = 0.0;
  while (std::getline(rep, line)) {
    if (line.rfind("ROW ", 0) == 0) {
      int idx = 0, dec = 0;
      double m = 0, lo = 0, hi = 0, u = 0;
      if (std::sscanf(line.c_str(), "ROW %d m=%lf lo=%lf hi=%lf u=%lf dec=%d",
                      &idx, &m, &lo, &hi, &u, &dec) == 6) {
        const auto& e = ev[idx];
        if (dec != e.dec) { std::fprintf(stderr, "dec mismatch row %d: %d vs %d\n", idx, dec, e.dec); return 1; }
        max_diff = std::max(max_diff, std::fabs(m - e.m));
        max_diff = std::max(max_diff, std::fabs(lo - e.lo));
        max_diff = std::max(max_diff, std::fabs(hi - e.hi));
        max_diff = std::max(max_diff, std::fabs(u - e.u));
        ++seen;
      }
    }
  }
  constexpr double TOL = 1.0e-9;
  if (seen != N_EVAL || max_diff >= TOL) {
    std::fprintf(stderr, "HABERMAN_TWIN_FAIL rows=%d max_diff=%.3e\n", seen, max_diff);
    return 1;
  }
  std::printf("HABERMAN_TWIN_PASS rows=%d max_diff=%.3e tol=%.3e\n", seen, max_diff, TOL);
  return 0;
}
