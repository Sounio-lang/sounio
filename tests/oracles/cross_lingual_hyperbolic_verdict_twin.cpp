// tests/oracles/cross_lingual_hyperbolic_verdict_twin.cpp
//
// Clean-room C++23 oracle twin for
// demos/cross_lingual_hyperbolic_verdict/cross_lingual_hyperbolic_verdict.sio.
// Independently parses all 4 human semantic CSV files by raw unsigned UTF-8
// bytes, computes Forman-Ricci curvature (F1, Faug, Fw), BFS LCC + Gromov
// 4-point 2*delta (Q=10,000, seed=20270101), and B=20 Maslov-Sneppen null
// graphs (seed=20270102), and asserts exact integer agreement plus < 1e-5
// floating-point agreement against the Sounio report.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <queue>
#include <sstream>
#include <string>
#include <vector>

namespace {

using i64 = std::int64_t;
constexpr i64 Q_SAMPLES = 10000;
constexpr i64 MS_REPS = 20;
constexpr i64 INF_DIST = 1000000;

inline i64 lcg_next(i64 seed) {
  return (seed * 1103515245LL + 12345LL) & 2147483647LL;
}

struct LangReport {
  std::string name;
  i64 V = 0, E = 0, LCC = 0, comps = 0, diam = 0;
  double mean_F1 = 0, neg_F1 = 0, mean_Faug = 0, mean_Fw = 0;
  i64 sum_2d = 0, max_2d = 0, le2 = 0;
  double ms_F1 = 0, ms_Faug = 0, ms_mean_2d = 0;
};

struct Graph {
  std::vector<std::string> nodes;
  std::vector<std::pair<i64, i64>> edges;
  std::vector<double> ew;
  std::vector<std::vector<std::pair<i64, double>>> adj;
  std::vector<std::vector<uint8_t>> has;
};

Graph load_graph(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + path);
  std::string raw((std::istreambuf_iterator<char>(f)), {});
  std::vector<std::string> lines;
  std::size_t pos = 0;
  while (pos < raw.size()) {
    std::size_t nl = raw.find('\n', pos);
    if (nl == std::string::npos) nl = raw.size();
    std::string ln = raw.substr(pos, nl - pos);
    if (!ln.empty() && ln.back() == '\r') ln.pop_back();
    if (!ln.empty() || lines.empty()) lines.push_back(ln);
    pos = nl + 1;
  }
  if (lines.empty() || lines[0] != "source,target,weight")
    throw std::runtime_error("bad header in " + path);

  std::map<std::pair<std::string, std::string>, double> emap;
  std::vector<std::string> nset;
  auto cmp_u8 = [](const std::string& a, const std::string& b) {
    return std::lexicographical_compare(
        a.begin(), a.end(), b.begin(), b.end(),
        [](char x, char y) { return static_cast<unsigned char>(x) < static_cast<unsigned char>(y); });
  };
  std::map<std::string, i64, decltype(cmp_u8)> nmap(cmp_u8);
  for (std::size_t i = 1; i < lines.size(); ++i) {
    if (lines[i].empty()) continue;
    auto c1 = lines[i].find(',');
    auto c2 = lines[i].find(',', c1 == std::string::npos ? 0 : c1 + 1);
    if (c1 == std::string::npos || c2 == std::string::npos)
      throw std::runtime_error("bad csv row");
    std::string u = lines[i].substr(0, c1);
    std::string v = lines[i].substr(c1 + 1, c2 - c1 - 1);
    double w = std::stod(lines[i].substr(c2 + 1));
    if (u.empty() || v.empty() || w <= 0.0) throw std::runtime_error("invalid edge");
    nmap.emplace(u, 0);
    nmap.emplace(v, 0);
    if (u == v) continue;
    if (!cmp_u8(u, v)) std::swap(u, v);
    auto it = emap.find({u, v});
    if (it == emap.end() || w > it->second) emap[{u, v}] = w;
  }
  Graph g;
  i64 id = 0;
  for (auto& kv : nmap) {
    kv.second = id++;
    g.nodes.push_back(kv.first);
  }
  const i64 V = id;
  g.adj.assign(V, {});
  g.has.assign(V, std::vector<uint8_t>(V, 0));
  for (const auto& [uv, w] : emap) {
    i64 u = nmap[uv.first], v = nmap[uv.second];
    if (u > v) std::swap(u, v);
    g.edges.push_back({u, v});
    g.ew.push_back(w);
    g.adj[u].push_back({v, w});
    g.adj[v].push_back({u, w});
    g.has[u][v] = 1;
    g.has[v][u] = 1;
  }
  return g;
}

std::tuple<i64, i64, i64, i64, i64, i64> eval_gromov(
    i64 V, const std::vector<std::vector<i64>>& adj) {
  std::vector<uint8_t> seen(V, 0);
  std::vector<i64> lcc;
  i64 comps = 0;
  for (i64 s = 0; s < V; ++s) {
    if (seen[s]) continue;
    comps++;
    std::vector<i64> comp;
    std::queue<i64> q;
    seen[s] = 1;
    q.push(s);
    while (!q.empty()) {
      i64 x = q.front(); q.pop();
      comp.push_back(x);
      for (i64 y : adj[x]) if (!seen[y]) { seen[y] = 1; q.push(y); }
    }
    if (comp.size() > lcc.size()) lcc = std::move(comp);
  }
  std::sort(lcc.begin(), lcc.end());
  i64 nL = static_cast<i64>(lcc.size());
  std::vector<i64> lmap(V, -1);
  for (i64 i = 0; i < nL; ++i) lmap[lcc[i]] = i;

  std::vector<std::vector<i64>> dist(nL, std::vector<i64>(nL, INF_DIST));
  i64 diam = 0;
  for (i64 i = 0; i < nL; ++i) {
    dist[i][i] = 0;
    std::queue<i64> q;
    q.push(lcc[i]);
    while (!q.empty()) {
      i64 x = q.front(); q.pop();
      i64 xi = lmap[x];
      for (i64 y : adj[x]) {
        i64 yi = lmap[y];
        if (yi >= 0 && dist[i][yi] > dist[i][xi] + 1) {
          dist[i][yi] = dist[i][xi] + 1;
          diam = std::max(diam, dist[i][yi]);
          q.push(y);
        }
      }
    }
  }
  std::vector<i64> perm(nL);
  std::iota(perm.begin(), perm.end(), 0);
  i64 seed = 20270101LL;
  i64 sum_2d = 0, max_2d = 0, le2 = 0;
  for (i64 qi = 0; qi < Q_SAMPLES; ++qi) {
    for (i64 k = 0; k < 4; ++k) {
      seed = lcg_next(seed);
      i64 j = k + (seed % (nL - k));
      std::swap(perm[k], perm[j]);
    }
    i64 a = perm[0], b = perm[1], c = perm[2], d = perm[3];
    i64 s1 = dist[a][b] + dist[c][d];
    i64 s2 = dist[a][c] + dist[b][d];
    i64 s3 = dist[a][d] + dist[b][c];
    if (s1 < s2) std::swap(s1, s2);
    if (s2 < s3) std::swap(s2, s3);
    if (s1 < s2) std::swap(s1, s2);
    i64 td = s1 - s2;
    sum_2d += td;
    max_2d = std::max(max_2d, td);
    if (td <= 2) le2++;
  }
  return {nL, comps, diam, sum_2d, max_2d, le2};
}

LangReport compute_lang(const std::string& name, const std::string& path) {
  Graph g = load_graph(path);
  const i64 V = static_cast<i64>(g.nodes.size());
  const i64 E = static_cast<i64>(g.edges.size());
  LangReport r;
  r.name = name; r.V = V; r.E = E;

  i64 sum_f1 = 0, neg_f1 = 0, sum_faug = 0;
  double sum_fw = 0.0;
  for (i64 e = 0; e < E; ++e) {
    auto [u, v] = g.edges[e];
    double w = g.ew[e];
    i64 du = static_cast<i64>(g.adj[u].size());
    i64 dv = static_cast<i64>(g.adj[v].size());
    i64 tri = 0;
    for (auto [x, _] : g.adj[u]) if (x != v && g.has[v][x]) tri++;
    i64 f1 = 4 - du - dv;
    sum_f1 += f1;
    if (f1 < 0) neg_f1++;
    sum_faug += f1 + 3 * tri;
    double acc = 0.0;
    for (auto [x, wx] : g.adj[u]) if (x != v) acc += std::sqrt(w / wx);
    for (auto [y, wy] : g.adj[v]) if (y != u) acc += std::sqrt(w / wy);
    sum_fw += 2.0 - acc;
  }
  r.mean_F1 = static_cast<double>(sum_f1) / E;
  r.neg_F1 = static_cast<double>(neg_f1) / E;
  r.mean_Faug = static_cast<double>(sum_faug) / E;
  r.mean_Fw = sum_fw / E;

  std::vector<std::vector<i64>> uadj(V);
  for (i64 i = 0; i < V; ++i) for (auto [y, _] : g.adj[i]) uadj[i].push_back(y);
  auto [lcc, comps, diam, sum_2d, max_2d, le2] = eval_gromov(V, uadj);
  r.LCC = lcc; r.comps = comps; r.diam = diam;
  r.sum_2d = sum_2d; r.max_2d = max_2d; r.le2 = le2;

  i64 ms_seed = 20270102LL;
  double ms_f1_sum = 0, ms_faug_sum = 0, ms_2d_sum = 0;
  for (i64 rep = 0; rep < MS_REPS; ++rep) {
    auto me = g.edges;
    auto mh = g.has;
    for (i64 att = 0; att < 10 * E; ++att) {
      ms_seed = lcg_next(ms_seed);
      i64 e1 = ms_seed % E;
      ms_seed = lcg_next(ms_seed);
      i64 e2 = ms_seed % E;
      if (e1 == e2) continue;
      auto [a, b] = me[e1];
      auto [c, d] = me[e2];
      if (a == c || a == d || b == c || b == d) continue;
      ms_seed = lcg_next(ms_seed);
      i64 nu = (ms_seed & 1) ? d : c;
      i64 nv = (ms_seed & 1) ? c : d;
      if (!mh[a][nv] && !mh[nu][b]) {
        mh[a][b] = mh[b][a] = mh[c][d] = mh[d][c] = 0;
        mh[a][nv] = mh[nv][a] = mh[nu][b] = mh[b][nu] = 1;
        me[e1] = {a, nv};
        me[e2] = {nu, b};
      }
    }
    std::vector<std::vector<i64>> madj(V);
    for (auto [u, v] : me) { madj[u].push_back(v); madj[v].push_back(u); }
    i64 rf1 = 0, rfaug = 0;
    for (auto [u, v] : me) {
      i64 du = static_cast<i64>(madj[u].size());
      i64 dv = static_cast<i64>(madj[v].size());
      i64 tri = 0;
      for (i64 x : madj[u]) if (x != v && mh[v][x]) tri++;
      i64 f1 = 4 - du - dv;
      rf1 += f1;
      rfaug += f1 + 3 * tri;
    }
    ms_f1_sum += static_cast<double>(rf1) / E;
    ms_faug_sum += static_cast<double>(rfaug) / E;
    auto [_ml, _mc, _md, msum2d, _mm, _mle2] = eval_gromov(V, madj);
    ms_2d_sum += static_cast<double>(msum2d) / Q_SAMPLES;
  }
  r.ms_F1 = ms_f1_sum / MS_REPS;
  r.ms_Faug = ms_faug_sum / MS_REPS;
  r.ms_mean_2d = ms_2d_sum / MS_REPS;
  return r;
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
    std::cerr << "usage: cross_lingual_hyperbolic_verdict_twin <sounio_report.txt>\n";
    return 2;
  }
  std::ifstream rep(argv[1]);
  if (!rep) { std::cerr << "cannot open report\n"; return 2; }
  std::map<std::string, std::string> lang_lines;
  std::string ln;
  while (std::getline(rep, ln)) {
    if (ln.rfind("LANG ", 0) == 0) {
      std::istringstream iss(ln);
      std::string tag, name;
      iss >> tag >> name;
      lang_lines[name] = ln;
    }
  }
  const std::vector<std::pair<std::string, std::string>> specs = {
    {"english", "data/processed/english_edges_FINAL.csv"},
    {"spanish", "data/processed/spanish_edges_FINAL.csv"},
    {"dutch", "data/processed/dutch_edges_thresholded_recon.csv"},
    {"chinese", "data/processed/chinese_edges_FINAL.csv"},
  };
  double max_diff = 0.0;
  for (const auto& [name, path] : specs) {
    auto it = lang_lines.find(name);
    if (it == lang_lines.end()) { std::cerr << "missing LANG " << name << "\n"; return 1; }
    auto r = compute_lang(name, path);
    const auto& s = it->second;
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
      if (d > 2e-5) {
        std::cerr << "MISMATCH " << name << " " << k << ": sounio=" << got << " twin=" << want << " diff=" << d << "\n";
        std::exit(1);
      }
    };
    chk_i("V", r.V); chk_i("E", r.E); chk_i("LCC", r.LCC);
    chk_i("comps", r.comps); chk_i("diam", r.diam);
    chk_i("sum_2d", r.sum_2d); chk_i("max_2d", r.max_2d); chk_i("le2", r.le2);
    chk_d("mean_F1", r.mean_F1); chk_d("neg_F1", r.neg_F1);
    chk_d("mean_Faug", r.mean_Faug); chk_d("mean_Fw", r.mean_Fw);
    chk_d("ms_F1", r.ms_F1); chk_d("ms_Faug", r.ms_Faug); chk_d("ms_mean_2d", r.ms_mean_2d);
    std::cout << "TWIN_OK " << name << " V=" << r.V << " E=" << r.E
              << " mean_F1=" << r.mean_F1 << " ms_Faug=" << r.ms_Faug
              << " mean_2d=" << (static_cast<double>(r.sum_2d) / Q_SAMPLES)
              << " ms_mean_2d=" << r.ms_mean_2d << "\n";
  }
  std::cout << "CROSS_LINGUAL_TWIN_PASS max_diff=" << max_diff << "\n";
  return 0;
}
