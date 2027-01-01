// tests/oracles/openesm_population_verdict_twin.cpp
//
// Clean-room C++23 oracle twin for
// demos/openesm_population_verdict/openesm_population_core.sio.
// Directly parses examples/hyperbolic_semantic_networks/openesm_<cohort>_data.sio,
// independently computes Tier 1 Forman-Ricci, Tier 2 log-Sinkhorn Ollivier-Ricci,
// and Tier 2 exhaustive C(K,4) weighted Gromov 4-point delta-hyperbolicity, and
// asserts agreement against the Sounio report.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <regex>
#include <sstream>
#include <string>
#include <vector>

namespace {

using i64 = std::int64_t;

std::string slurp(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot open " + path);
  return std::string((std::istreambuf_iterator<char>(f)), {});
}

i64 parse_fn_i64(const std::string& text, const std::string& name) {
  std::regex re("fn\\s+" + name + "\\s*\\(\\)\\s*->\\s*i64\\s*\\{\\s*(-?[0-9]+)\\s*\\}");
  std::smatch m;
  if (!std::regex_search(text, m, re)) throw std::runtime_error("missing fn " + name);
  return std::stoll(m[1].str());
}

template <typename T>
std::vector<T> parse_loader(const std::string& text, const std::string& name) {
  auto p = text.find("fn " + name + "(");
  if (p == std::string::npos) throw std::runtime_error("missing loader " + name);
  auto lb = text.find("[", text.find("= [", p));
  auto rb = text.find("]", lb);
  std::string body = text.substr(lb + 1, rb - lb - 1);
  std::vector<T> out;
  std::stringstream ss(body);
  std::string tok;
  while (std::getline(ss, tok, ',')) {
    std::stringstream ts(tok);
    T v{};
    if (ts >> v) out.push_back(v);
  }
  return out;
}

double oe_log(double x) {
  return x <= 0.0 ? -1.0e9 : std::log(x);
}

double sinkhorn_w1(const std::vector<double>& a, const std::vector<double>& b,
                   const std::vector<double>& C, i64 n, double eps, i64 iters) {
  std::vector<double> la(n), lb(n), f(n, 0.0), g(n, 0.0);
  for (i64 i = 0; i < n; ++i) { la[i] = oe_log(a[i]); lb[i] = oe_log(b[i]); }
  for (i64 it = 0; it < iters; ++it) {
    for (i64 i = 0; i < n; ++i) {
      double m = -1e30;
      for (i64 j = 0; j < n; ++j) m = std::max(m, -C[i * n + j] / eps + g[j]);
      double s = 0.0;
      for (i64 j = 0; j < n; ++j) s += std::exp((-C[i * n + j] / eps + g[j]) - m);
      f[i] = la[i] - (m + oe_log(s));
    }
    for (i64 j = 0; j < n; ++j) {
      double m = -1e30;
      for (i64 i = 0; i < n; ++i) m = std::max(m, -C[i * n + j] / eps + f[i]);
      double s = 0.0;
      for (i64 i = 0; i < n; ++i) s += std::exp((-C[i * n + j] / eps + f[i]) - m);
      g[j] = lb[j] - (m + oe_log(s));
    }
  }
  double w1 = 0.0;
  for (i64 i = 0; i < n; ++i)
    for (i64 j = 0; j < n; ++j)
      w1 += std::exp(f[i] + (-C[i * n + j]) / eps + g[j]) * C[i * n + j];
  return w1;
}

std::vector<double> rank_vec(const std::vector<double>& x) {
  constexpr double tie_eps = 1.0e-9;
  i64 n = static_cast<i64>(x.size());
  std::vector<double> r(n);
  for (i64 i = 0; i < n; ++i) {
    double less = 0.0, eq = 0.0;
    for (i64 j = 0; j < n; ++j) {
      double diff = x[j] - x[i];
      if (std::fabs(diff) <= tie_eps) eq += 1.0;
      else if (diff < 0.0) less += 1.0;
    }
    r[i] = less + (eq + 1.0) / 2.0;
  }
  return r;
}

double pearson(const std::vector<double>& a, const std::vector<double>& b) {
  i64 n = static_cast<i64>(a.size());
  double sa = 0, sb = 0, saa = 0, sbb = 0, sab = 0;
  for (i64 i = 0; i < n; ++i) {
    sa += a[i]; sb += b[i];
    saa += a[i] * a[i]; sbb += b[i] * b[i]; sab += a[i] * b[i];
  }
  double nf = static_cast<double>(n);
  double da = std::sqrt(nf * saa - sa * sa);
  double db = std::sqrt(nf * sbb - sb * sb);
  if (da <= 0.0 || db <= 0.0) return 0.0;
  return (nf * sab - sa * sb) / (da * db);
}

double spearman(const std::vector<double>& x, const std::vector<double>& y) {
  return pearson(rank_vec(x), rank_vec(y));
}

double partial3(double rxy, double rxz, double ryz) {
  double den = std::sqrt((1.0 - rxz * rxz) * (1.0 - ryz * ryz));
  return den <= 0.0 ? 0.0 : (rxy - rxz * ryz) / den;
}

std::pair<i64, i64> perm_test(const std::vector<double>& x, const std::vector<double>& dep,
                              const std::vector<double>& dens, double r_x_den, double obs_p, i64 seed) {
  i64 n = static_cast<i64>(dep.size());
  i64 ge = 0, ge_one = 0;
  for (i64 bi = 0; bi < 1000; ++bi) {
    auto depp = dep;
    for (i64 k = n - 1; k > 0; --k) {
      seed = (seed * 1103515245LL + 12345LL) & 2147483647LL;
      std::swap(depp[k], depp[seed % (k + 1)]);
    }
    double pp = partial3(spearman(x, depp), r_x_den, spearman(dens, depp));
    if (std::fabs(pp) >= std::fabs(obs_p)) ge++;
    if (pp <= obs_p) ge_one++;
  }
  return {ge, ge_one};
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
  if (argc != 2) {
    std::cerr << "usage: openesm_population_verdict_twin <openesm_summary.txt>\n";
    return 2;
  }
  std::ifstream rep(argv[1]);
  std::vector<std::string> lines;
  std::string ln;
  while (std::getline(rep, ln)) {
    if (ln.rfind("COHORT ", 0) == 0) lines.push_back(ln);
  }
  const std::vector<std::pair<std::string, std::string>> specs = {
    {"geschwind", "examples/hyperbolic_semantic_networks/openesm_geschwind_data.sio"},
    {"fisher", "examples/hyperbolic_semantic_networks/openesm_fisher_data.sio"},
    {"kuczynski", "examples/hyperbolic_semantic_networks/openesm_kuczynski_data.sio"},
  };
  if (lines.size() != 3) { std::cerr << "expected 3 COHORT lines\n"; return 1; }
  double max_diff = 0.0;
  for (std::size_t idx = 0; idx < 3; ++idx) {
    const auto& [name, path] = specs[idx];
    auto txt = slurp(path);
    i64 K = parse_fn_i64(txt, "fx_n_nodes");
    i64 U = parse_fn_i64(txt, "fx_n_units");
    auto us = parse_loader<i64>(txt, "load_u_start");
    auto un = parse_loader<i64>(txt, "load_u_nedge");
    auto ei = parse_loader<i64>(txt, "load_ei");
    auto ej = parse_loader<i64>(txt, "load_ej");
    auto ew = parse_loader<double>(txt, "load_ew");
    auto dep = parse_loader<double>(txt, "load_depression");
    auto dens = parse_loader<double>(txt, "load_density");

    std::vector<double> forman(U, 0.0), orc(U, 0.0), delta4(U, 0.0);
    i64 active = 0, disc_quads = 0, total_quads = 0, zero_q_units = 0;
    for (i64 u = 0; u < U; ++u) {
      i64 s0 = us[u], ne = un[u];
      if (ne > 0) active++;
      std::vector<double> A(K * K, 0.0), deg(K, 0.0), D(K * K, 1e6), Dw(K * K, 1e6);
      for (i64 e = 0; e < ne; ++e) {
        i64 a = ei[s0 + e], b = ej[s0 + e];
        double w = ew[s0 + e];
        A[a * K + b] = A[b * K + a] = w;
      }
      for (i64 i = 0; i < K; ++i) {
        D[i * K + i] = Dw[i * K + i] = 0.0;
        for (i64 j = 0; j < K; ++j) {
          deg[i] += A[i * K + j];
          if (i != j && A[i * K + j] > 0.0) {
            D[i * K + j] = 1.0;
            Dw[i * K + j] = -std::log(std::max(A[i * K + j], 1e-6));
          }
        }
      }
      for (i64 k = 0; k < K; ++k)
        for (i64 i = 0; i < K; ++i)
          for (i64 j = 0; j < K; ++j) {
            D[i * K + j] = std::min(D[i * K + j], D[i * K + k] + D[k * K + j]);
            Dw[i * K + j] = std::min(Dw[i * K + j], Dw[i * K + k] + Dw[k * K + j]);
          }
      double fsum = 0.0, osum = 0.0;
      for (i64 e = 0; e < ne; ++e) {
        i64 a = ei[s0 + e], b = ej[s0 + e];
        double we = ew[s0 + e];
        std::vector<double> mu(K, 0.0), mv(K, 0.0);
        for (i64 y = 0; y < K; ++y) {
          if (deg[a] > 0.0) mu[y] = A[a * K + y] / deg[a];
          if (deg[b] > 0.0) mv[y] = A[b * K + y] / deg[b];
        }
        osum += 1.0 - sinkhorn_w1(mu, mv, D, K, 0.05, 150) / D[a * K + b];
        double acc = 0.0;
        for (i64 x = 0; x < K; ++x) if (x != b && A[a * K + x] > 0.0) acc += std::sqrt(we / A[a * K + x]);
        for (i64 x = 0; x < K; ++x) if (x != a && A[b * K + x] > 0.0) acc += std::sqrt(we / A[b * K + x]);
        fsum += 2.0 - acc;
      }
      forman[u] = ne > 0 ? fsum / ne : 0.0;
      orc[u] = ne > 0 ? osum / ne : 0.0;
      if (K >= 6) {
        double qsum = 0.0;
        i64 qcnt = 0;
        for (i64 a = 0; a < K; ++a)
          for (i64 b = a + 1; b < K; ++b)
            for (i64 c = b + 1; c < K; ++c)
              for (i64 d = c + 1; d < K; ++d) {
                double dab = Dw[a * K + b], dac = Dw[a * K + c], dbc = Dw[b * K + c];
                double dad = Dw[a * K + d], dbd = Dw[b * K + d], dcd = Dw[c * K + d];
                total_quads++;
                if (dab >= 1e5 || dac >= 1e5 || dbc >= 1e5 || dad >= 1e5 || dbd >= 1e5 || dcd >= 1e5) {
                  disc_quads++;
                } else {
                  double s1 = dab + dcd, s2 = dac + dbd, s3 = dad + dbc;
                  if (s1 < s2) std::swap(s1, s2);
                  if (s2 < s3) std::swap(s2, s3);
                  if (s1 < s2) std::swap(s1, s2);
                  qsum += 0.5 * (s1 - s2);
                  qcnt++;
                }
              }
        if (qcnt > 0) delta4[u] = qsum / qcnt;
        else { delta4[u] = 0.0; zero_q_units++; }
      }
    }
    double r_den_dep = spearman(dens, dep);
    double rFden = spearman(forman, dens);
    double pF = partial3(spearman(forman, dep), rFden, r_den_dep);
    auto [f_ge, f_one] = perm_test(forman, dep, dens, rFden, pF, 20260527LL);
    double rOden = spearman(orc, dens);
    double pO = partial3(spearman(orc, dep), rOden, r_den_dep);
    auto [o_ge, o_one] = perm_test(orc, dep, dens, rOden, pO, 20270101LL);

    const auto& s = lines[idx];
    auto chk_i = [&](const std::string& k, i64 want) {
      i64 got = std::stoll(get_kv(s, k));
      if (got != want) {
        std::cerr << "MISMATCH " << name << " " << k << ": sounio=" << got << " twin=" << want << "\n";
        std::exit(1);
      }
    };
    auto chk_d = [&](const std::string& k, double want) {
      double got = std::stod(get_kv(s, k));
      double d = std::fabs(got - want);
      max_diff = std::max(max_diff, d);
      if (d > 5e-5) {
        std::cerr << "MISMATCH " << name << " " << k << ": sounio=" << got << " twin=" << want << " diff=" << d << "\n";
        std::exit(1);
      }
    };
    chk_i("U", U); chk_i("active", active); chk_i("K", K);
    chk_d("pF", pF); chk_i("f_ge", f_ge); chk_i("f_one", f_one);
    chk_d("pO", pO); chk_i("o_ge", o_ge); chk_i("o_one", o_one);
    if (K >= 6) {
      double rDden = spearman(delta4, dens);
      double pD = partial3(spearman(delta4, dep), rDden, r_den_dep);
      auto [d_ge, _d_one] = perm_test(delta4, dep, dens, rDden, pD, 20270102LL);
      chk_d("pD", pD); chk_i("d_ge", d_ge);
      chk_i("disc_quads", disc_quads); chk_i("total_quads", total_quads);
      chk_i("zero_q_units", zero_q_units);
      std::cout << "TWIN_OK " << name << " U=" << U << " active=" << active
                << " pF=" << pF << " f_one=" << f_one
                << " pO=" << pO << " o_one=" << o_one
                << " pD=" << pD << " d_ge=" << d_ge << "\n";
    } else {
      std::cout << "TWIN_OK " << name << " U=" << U << " active=" << active
                << " pF=" << pF << " f_one=" << f_one
                << " pO=" << pO << " o_one=" << o_one << "\n";
    }
  }
  std::cout << "OPENESM_TWIN_PASS max_diff=" << max_diff << "\n";
  return 0;
}
