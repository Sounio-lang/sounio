// Independent C++23 twin of stdlib/fmri/fingerprint.sio (L11/A2).
// Same data generator and random stream, different algorithms, long double throughout:
// FC from raw second moments, label permutations by next_permutation, the bootstrap by
// rebuilding each resampled series instead of adding per-clip moments.
//   twin <sounio log>
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <numbers>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>
using Real = long double;
using Vec = std::vector<Real>;
using Mat = std::vector<Vec>; // [unit][sample]
using u64 = std::uint64_t;

static constexpr int S = 5, P = 10, NIN = 595, R = 4, PERIOD = 150, M = NIN - 3 * PERIOD, E = P * (P - 1) / 2;

static u64 draw(u64 seed, u64 k) {
  u64 z = seed + (k + 1) * 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}
static u64 below(u64 seed, u64 k, u64 n) { return (draw(seed, k) >> 33) % n; }
static double noise(u64 seed, u64 k) {
  double s = -6.0;
  for (u64 i = 0; i < 12; ++i)
    s += double(draw(seed, k * 12 + i) >> 11) * 0x1p-53;
  return s;
}
static Mat make_run(int s, int r) {
  Mat y(P, Vec(NIN));
  std::array<double, 3> z{};
  std::array<double, P> own{};
  for (int t = 0; t < NIN; ++t) {
    for (int f = 0; f < 3; ++f)
      z[f] = 0.5 * z[f] + noise(1000 + s * 10 + r, t * 13 + f);
    for (int u = 0; u < P; ++u) {
      own[u] = 0.5 * own[u] + noise(1000 + s * 10 + r, t * 13 + 3 + u);
      int ph = t % PERIOD;
      double v = noise(7 + r, ph * 10 + u) + 0.5 * noise(500 + s * 10 + r, ph * 10 + u) + 0.8 * own[u];
      for (int f = 0; f < 3; ++f)
        v += noise(90 + s, u * 3 + f) * z[f];
      y[u][t] = v;
    }
  }
  return y;
}
static Real cov(const Vec &a, const Vec &b) {
  Real n = a.size(), sa = 0, sb = 0, sab = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    sa += a[i];
    sb += b[i];
    sab += a[i] * b[i];
  }
  return sab / n - sa / n * (sb / n);
}
static Real corr(const Vec &a, const Vec &b) { return cov(a, b) / sqrtl(cov(a, a) * cov(b, b)); }
static Vec fc(const Mat &y) {
  Vec o;
  for (int i = 0; i < P; ++i)
    for (int j = i + 1; j < P; ++j)
      o.push_back(atanhl(corr(y[i], y[j])));
  return o;
}
static void append(Mat &a, const Mat &b) {
  a.resize(b.size());
  for (std::size_t u = 0; u < b.size(); ++u)
    a[u].insert(a[u].end(), b[u].begin(), b[u].end());
}
// R/(R-1) times the deviation from the repetition mean
static Mat residual(const Mat &y) {
  Mat o(P, Vec(R * M));
  for (int u = 0; u < P; ++u)
    for (int t = 0; t < M; ++t) {
      Real m = 0;
      for (int r = 0; r < R; ++r)
        m += y[u][r * PERIOD + t] / R;
      for (int r = 0; r < R; ++r)
        o[u][r * M + t] = (y[u][r * PERIOD + t] - m) * R / (R - 1);
    }
  return o;
}
static Mat rep_mean(const Mat &y) {
  Mat o(P, Vec(M));
  for (int u = 0; u < P; ++u)
    for (int t = 0; t < M; ++t)
      for (int r = 0; r < R; ++r)
        o[u][t] += y[u][r * PERIOD + t] / R;
  return o;
}
using Sim = std::array<std::array<Real, S>, S>;
static Sim similarity(const std::vector<Vec> &a, const std::vector<Vec> &b) {
  Sim m{};
  for (int i = 0; i < S; ++i)
    for (int j = 0; j < S; ++j)
      m[i][j] = corr(a[i], b[j]);
  return m;
}
static std::array<Real, 3> idiff(const Sim &m, const std::array<int, S> &perm) {
  Real self = 0, all = 0;
  for (int i = 0; i < S; ++i) {
    self += m[i][perm[i]] / S;
    for (int j = 0; j < S; ++j)
      all += m[i][j];
  }
  Real others = (all - self * S) / (S * (S - 1));
  return {self - others, self, others};
}

int main(int argc, char **argv) {
  if (argc != 2) {
    std::cerr << "usage: a2_fingerprint_twin <log>\n";
    return 2;
  }
  std::map<std::string, std::map<int, double>> got;
  std::ifstream in(argv[1]);
  bool marker = false;
  for (std::string line; std::getline(in, line);) {
    if (line == "A2_FINGERPRINT_OK")
      marker = true;
    if (line.rfind("V ", 0) != 0)
      continue;
    std::istringstream is(line.substr(2));
    std::string name;
    int i;
    std::int64_t bits;
    if (!(is >> name >> i >> bits) || got[name].contains(i)) {
      std::cerr << "A2_TWIN FAIL: bad line " << line << '\n';
      return 1;
    }
    got[name][i] = std::bit_cast<double>(bits);
  }
  if (!marker) {
    std::cerr << "A2_TWIN FAIL: no marker\n";
    return 1;
  }
  double worst = 0;
  std::string where;
  std::size_t compared = 0;
  bool ok = true;
  auto check = [&](const std::string &name, const Vec &want, bool exact = false) {
    auto &g = got[name];
    if (g.size() != want.size()) {
      std::cerr << "A2_TWIN FAIL: " << name << " has " << g.size() << " values, expected " << want.size() << '\n';
      ok = false;
      return;
    }
    for (std::size_t i = 0; i < want.size(); ++i) {
      double d = std::fabs(double(g[int(i)] - want[i])) / std::max(1.0, std::fabs(double(want[i])));
      ++compared;
      if (!(d <= worst)) {
        worst = d;
        where = name + "[" + std::to_string(i) + "]";
      }
      if (!(d <= (exact ? 0.0 : 1e-12))) {
        std::cerr << "A2_TWIN MISMATCH " << name << '[' << i << "] sounio=" << g[int(i)] << " twin=" << double(want[i])
                  << '\n';
        ok = false;
      }
    }
    got.erase(name);
  };

  std::vector<Mat> half[2];
  half[0].resize(S);
  half[1].resize(S);
  Mat mean[2][2]; // [half][subject]
  Mat clips[2];
  for (int s = 0; s < S; ++s)
    for (int r = 0; r < 6; ++r) {
      Mat y = make_run(s, r);
      append(half[r / 3][s], residual(y));
      if (s < 2) {
        Mat m = rep_mean(y);
        append(mean[r / 3][s], m);
        if (r < 3) {
          for (auto &row : m)
            row.resize(135);
          append(clips[s], m);
        }
      }
      if (s == 0 && r == 0) { // ceiling from a two-way decomposition
        Vec c(P);
        Real refused = 0;
        for (int u = 0; u < P; ++u) {
          Vec avg(M), one(M);
          Real within = 0;
          for (int k = 0; k < R; ++k) {
            for (int t = 0; t < M; ++t) {
              one[t] = y[u][k * PERIOD + t];
              avg[t] += one[t] / R;
            }
            within += cov(one, one) / R;
          }
          Real vm = cov(avg, avg), sp = (R * vm - within) / (R - 1);
          if (sp > 0)
            c[u] = sqrtl(sp / vm);
          else
            ++refused;
        }
        check("ceiling", c);
        check("ceiling_refused", {refused}, true);
      }
    }

  std::vector<Vec> f[2];
  Vec flat[2];
  for (int h = 0; h < 2; ++h)
    for (int s = 0; s < S; ++s) {
      f[h].push_back(fc(half[h][s]));
      flat[h].insert(flat[h].end(), f[h][s].begin(), f[h][s].end());
    }
  check("fc_a", flat[0]);
  check("fc_b", flat[1]);

  { // standard error: autocorrelations from explicit lag pairs inside each repetition
    const Mat &y = half[0][0];
    const int L = 30, n = int(y[0].size()), G = n / M;
    Mat rho(P, Vec(L + 1));
    for (int u = 0; u < P; ++u) {
      Real mu = std::accumulate(y[u].begin(), y[u].end(), Real(0)) / n, v = cov(y[u], y[u]);
      for (int k = 1; k <= L; ++k) {
        Real acc = 0;
        int pairs = 0;
        for (int t = 0; t + k < n; ++t)
          if (t / M == (t + k) / M) {
            acc += (y[u][t] - mu) * (y[u][t + k] - mu);
            ++pairs;
          }
        rho[u][k] = acc / pairs / v;
      }
    }
    Vec se;
    for (int i = 0; i < P; ++i)
      for (int j = i + 1; j < P; ++j) {
        Real s = 1;
        for (int k = 1; k <= L; ++k)
          s += 2 * powl(cosl(std::numbers::pi_v<Real> * k / (2 * (L + 1))), 2) * (1 - Real(k) / M) * rho[i][k] * rho[j][k];
        se.push_back(1 / sqrtl(Real(G * M) * (R - 1) / R / std::max(s, Real(0.25)) - 3));
      }
    check("fc_se", se);
  }

  Sim m = similarity(f[0], f[1]);
  Vec mv;
  for (auto &row : m)
    mv.insert(mv.end(), row.begin(), row.end());
  check("sim", mv);
  std::array<int, S> id;
  std::iota(id.begin(), id.end(), 0);
  auto obs = idiff(m, id);
  check("idiff", {obs[0], obs[1], obs[2]});
  {
    auto p = id;
    int ge = 0, n = 0;
    do {
      ++n;
      ge += idiff(m, p)[0] >= obs[0] - 1e-13L;
    } while (std::next_permutation(p.begin(), p.end()));
    got["perm_count"][0] = got["perm"][0];
    check("perm_count", {Real(ge)}, true);
    check("perm", {Real(ge), Real(ge) / n});
  }
  { // within-network edges: both units in 5..9
    std::vector<Vec> g[2];
    for (int h = 0; h < 2; ++h)
      for (int s = 0; s < S; ++s) {
        Vec v;
        for (int i = 5; i < P; ++i)
          for (int j = i + 1; j < P; ++j)
            v.push_back(atanhl(corr(half[h][s][i], half[h][s][j])));
        g[h].push_back(v);
      }
    check("net_idiff", {idiff(similarity(g[0], g[1]), id)[0]});
  }

  { // cross-fit: slope per standard deviation of the regressor
    Vec beta[2], res;
    for (int h = 0; h < 2; ++h)
      for (int u = 0; u < P; ++u)
        beta[h].push_back(cov(mean[h][0][u], mean[h][1][u]) / sqrtl(cov(mean[h][1][u], mean[h][1][u])));
    for (int u = 0; u < P; ++u) {
      const Vec &x = mean[0][1][u];
      Real mu = std::accumulate(x.begin(), x.end(), Real(0)) / x.size(), sd = sqrtl(cov(x, x));
      for (std::size_t t = 0; t < x.size(); ++t)
        res.push_back(mean[0][0][u][t] - beta[1][u] * (x[t] - mu) / sd);
    }
    check("beta_a", beta[0]);
    check("beta_b", beta[1]);
    check("resid_a", res);
    Vec er;
    for (int u = 0; u < P; ++u)
      er.push_back(corr(mean[0][1][u], mean[0][0][u]));
    check("enc_r", er);
  }

  { // clip permutation: shuffle the series and recompute r
    const int C = 27, LEN = 15, B = 999;
    auto stat = [&](const std::vector<int> &p) {
      Real s = 0;
      for (int u = 0; u < P; ++u) {
        Vec x(C * LEN);
        for (int c = 0; c < C; ++c)
          std::copy_n(clips[1][u].begin() + p[c] * LEN, LEN, x.begin() + c * LEN);
        s += corr(x, clips[0][u]) / P;
      }
      return s;
    };
    std::vector<int> p(C);
    std::iota(p.begin(), p.end(), 0);
    Real o = stat(p);
    int ge = 1;
    for (int b = 0; b < B; ++b) {
      std::iota(p.begin(), p.end(), 0);
      for (int c = C - 1; c > 0; --c)
        std::swap(p[c], p[below(42, u64(b) * C + c, c + 1)]);
      ge += stat(p) >= o - 1e-12L;
    }
    got["enc_perm_count"][0] = got["enc_perm"][1];
    check("enc_perm_count", {Real(ge)}, true);
    check("enc_perm", {o, Real(ge)});
  }

  { // bootstrap on rebuilt series
    const int C = 30, B = 200;
    auto clip_of = [](int t) { return t / (R * M) * 10 + t % M / 15; };
    std::vector<std::vector<int>> members(C);
    for (int t = 0; t < 3 * R * M; ++t)
      members[clip_of(t)].push_back(t);
    Vec v;
    for (int b = 0; b < B; ++b) {
      std::vector<Vec> g[2];
      for (int h = 0; h < 2; ++h) {
        std::vector<int> idx;
        for (int c = 0; c < C; ++c) {
          auto &q = members[below(99, u64(2 * b + h) * C + c, C)];
          idx.insert(idx.end(), q.begin(), q.end());
        }
        for (int s = 0; s < S; ++s) {
          Mat y(P, Vec(idx.size()));
          for (int u = 0; u < P; ++u)
            for (std::size_t t = 0; t < idx.size(); ++t)
              y[u][t] = half[h][s][u][idx[t]];
          g[h].push_back(fc(y));
        }
      }
      v.push_back(idiff(similarity(g[0], g[1]), id)[0]);
    }
    Real mu = std::accumulate(v.begin(), v.end(), Real(0)) / B;
    check("boot", {obs[0], mu, sqrtl(cov(v, v) * B / (B - 1))});
  }

  for (auto &[name, g] : got)
    if (!g.empty()) {
      std::cerr << "A2_TWIN FAIL: output not compared: " << name << '\n';
      ok = false;
    }
  std::printf("A2_TWIN compared=%zu worst=%.3e at %s %s\n", compared, worst, where.c_str(), ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
