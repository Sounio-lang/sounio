// tests/oracles/chbmit_epilepsy_verdict_twin.cpp
//
// Clean-room C++23 oracle twin for
// demos/chbmit_epilepsy_verdict/chbmit_epilepsy_verdict.sio.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
#include <queue>
#include <regex>
#include <set>
#include <string>
#include <vector>

namespace {

using i64 = std::int64_t;
constexpr i64 B_MC = 2000;
constexpr i64 INF_D = 1000000;

inline i64 lcg_next(i64 s) { return (s * 1103515245LL + 12345LL) & 2147483647LL; }

double sample_sd(const std::vector<double>& v) {
  if (v.size() <= 1) return 0.0;
  double sum = 0.0;
  for (double x : v) sum += x;
  double mean = sum / v.size(), s2 = 0.0;
  for (double x : v) s2 += (x - mean) * (x - mean);
  return std::sqrt(s2 / (v.size() - 1));
}

struct Pat {
  i64 files = 0, total_sec = 0, seiz = 0, sum_dur = 0, lt300 = 0;
  i64 V = 0, E = 0, max_2d = 0;
  double mean_F1 = 0.0;
  std::vector<i64> ts;
};

Pat parse_pat(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("missing " + path);
  std::string raw((std::istreambuf_iterator<char>(f)), {});
  Pat p;
  auto pos = raw.find("File Name:");
  std::string hdr = (pos == std::string::npos) ? raw : raw.substr(0, pos);
  std::map<std::string, i64> nid;
  std::set<std::pair<i64, i64>> edges;
  std::regex ch_re(R"(Channel\s+\d+:\s*([^\s\r\n]+))");
  for (std::sregex_iterator it(hdr.begin(), hdr.end(), ch_re), end; it != end; ++it) {
    std::string tok = (*it)[1].str();
    auto dp = tok.find('-');
    if (dp == std::string::npos || dp == 0 || dp + 1 >= tok.size() || tok.size() == 1) continue;
    std::string u = tok.substr(0, dp), v = tok.substr(dp + 1);
    if (!nid.count(u)) nid[u] = static_cast<i64>(nid.size());
    if (!nid.count(v)) nid[v] = static_cast<i64>(nid.size());
    i64 a = nid[u], b = nid[v];
    if (a != b) { if (a > b) std::swap(a, b); edges.insert({a, b}); }
  }
  p.V = static_cast<i64>(nid.size());
  p.E = static_cast<i64>(edges.size());
  std::vector<std::vector<i64>> adj(p.V);
  for (auto [a, b] : edges) { adj[a].push_back(b); adj[b].push_back(a); }
  double sf1 = 0.0;
  for (auto [a, b] : edges) sf1 += 4.0 - adj[a].size() - adj[b].size();
  p.mean_F1 = p.E > 0 ? sf1 / p.E : 0.0;
  std::vector<std::vector<i64>> dist(p.V, std::vector<i64>(p.V, INF_D));
  for (i64 i = 0; i < p.V; ++i) {
    dist[i][i] = 0; std::queue<i64> q; q.push(i);
    while (!q.empty()) {
      i64 x = q.front(); q.pop();
      for (i64 y : adj[x]) if (dist[i][y] > dist[i][x] + 1) { dist[i][y] = dist[i][x] + 1; q.push(y); }
    }
  }
  for (i64 a = 0; a < p.V; ++a)
    for (i64 b = a + 1; b < p.V; ++b)
      for (i64 c = b + 1; c < p.V; ++c)
        for (i64 d = c + 1; d < p.V; ++d) {
          i64 dab = dist[a][b], dcd = dist[c][d], dac = dist[a][c], dbd = dist[b][d], dad = dist[a][d], dbc = dist[b][c];
          if (dab < INF_D && dcd < INF_D && dac < INF_D && dbd < INF_D && dad < INF_D && dbc < INF_D) {
            i64 s1 = dab + dcd, s2 = dac + dbd, s3 = dad + dbc;
            if (s1 < s2) std::swap(s1, s2);
            if (s2 < s3) std::swap(s2, s3);
            if (s1 < s2) std::swap(s1, s2);
            p.max_2d = std::max(p.max_2d, s1 - s2);
          }
        }

  std::regex st_re(R"(File Start Time:\s*(\d+):(\d+):(\d+))");
  std::regex en_re(R"(File End Time:\s*(\d+):(\d+):(\d+))");
  std::regex ns_re(R"(Number of Seizures in File:\s*(\d+))");
  std::regex ss_re(R"(Seizure(?:\s+\d+)?\s+Start Time:\s*(\d+)\s*seconds)");
  std::regex se_re(R"(Seizure(?:\s+\d+)?\s+End Time:\s*(\d+)\s*seconds)");
  std::size_t cur = raw.find("File Name:");
  while (cur != std::string::npos) {
    auto nxt = raw.find("File Name:", cur + 10);
    std::string blk = raw.substr(cur, nxt == std::string::npos ? std::string::npos : nxt - cur);
    std::smatch m1, m2, mns;
    i64 fdur = 3600;
    if (std::regex_search(blk, m1, st_re) && std::regex_search(blk, m2, en_re)) {
      i64 s = std::stoll(m1[1])*3600 + std::stoll(m1[2])*60 + std::stoll(m1[3]);
      i64 e = std::stoll(m2[1])*3600 + std::stoll(m2[2])*60 + std::stoll(m2[3]);
      fdur = (e >= s) ? (e - s) : ((e + 86400) - s);
    }
    i64 ns = 0;
    if (std::regex_search(blk, mns, ns_re)) ns = std::stoll(mns[1]);
    std::vector<i64> ss, se;
    for (std::sregex_iterator it(blk.begin(), blk.end(), ss_re), end; it != end; ++it) ss.push_back(std::stoll((*it)[1]));
    for (std::sregex_iterator it(blk.begin(), blk.end(), se_re), end; it != end; ++it) se.push_back(std::stoll((*it)[1]));
    if (static_cast<i64>(ss.size()) != ns || static_cast<i64>(se.size()) != ns)
      throw std::runtime_error("seizure mismatch in " + path);
    for (i64 i = 0; i < ns; ++i) {
      i64 dur = se[i] - ss[i];
      p.ts.push_back(p.total_sec + ss[i]);
      p.sum_dur += dur;
      if (dur < 300) p.lt300++;
      p.seiz++;
    }
    p.total_sec += fdur;
    p.files++;
    cur = nxt;
  }
  return p;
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
  if (argc != 2) { std::cerr << "usage: chbmit_epilepsy_verdict_twin <report.txt>\n"; return 2; }
  std::ifstream rep(argv[1]);
  std::map<std::string, std::string> plines;
  std::string ln, sline;
  while (std::getline(rep, ln)) {
    if (ln.rfind("PATIENT ", 0) == 0) {
      std::istringstream iss(ln); std::string t, nm; iss >> t >> nm; plines[nm] = ln;
    }
    if (ln.rfind("CHBMIT_SUMMARY ", 0) == 0) sline = ln;
  }
  i64 disc_files = 0, disc_seiz = 0, eval_files = 0, eval_seiz = 0, eval_dur = 0, eval_lt300 = 0;
  std::vector<double> norm_isi;
  std::vector<std::pair<i64, i64>> hp;
  double max_diff = 0.0;
  for (int pid = 1; pid <= 11; ++pid) {
    char tag[16], path[64];
    std::snprintf(tag, sizeof(tag), "chb%02d", pid);
    std::snprintf(path, sizeof(path), "data/chbmit/chb%02d-summary.txt", pid);
    auto p = parse_pat(path);
    const auto& s = plines[tag];
    auto chk_i = [&](const std::string& k, i64 want) {
      i64 got = std::stoll(get_kv(s, k));
      if (got != want) { std::cerr << "MISMATCH " << tag << " " << k << ": " << got << " vs " << want << "\n"; std::exit(1); }
    };
    chk_i("files", p.files); chk_i("total_sec", p.total_sec);
    chk_i("seiz", p.seiz); chk_i("sum_dur", p.sum_dur); chk_i("lt300", p.lt300);
    chk_i("V", p.V); chk_i("E", p.E); chk_i("max_2d", p.max_2d);
    double d = std::fabs(std::stod(get_kv(s, "mean_F1")) - p.mean_F1);
    max_diff = std::max(max_diff, d);
    if (d > 5e-6) { std::cerr << "MISMATCH " << tag << " mean_F1\n"; return 1; }
    if (pid <= 5) { disc_files += p.files; disc_seiz += p.seiz; }
    else {
      eval_files += p.files; eval_seiz += p.seiz; eval_dur += p.sum_dur; eval_lt300 += p.lt300;
      if (p.seiz >= 2) {
        hp.push_back({p.total_sec, p.seiz});
        double si = 0.0;
        for (i64 k = 0; k < p.seiz - 1; ++k) si += (p.ts[k + 1] - p.ts[k]);
        double mi = si / (p.seiz - 1);
        for (i64 k = 0; k < p.seiz - 1; ++k) norm_isi.push_back((p.ts[k + 1] - p.ts[k]) / mi);
      }
    }
  }
  double cv_obs = sample_sd(norm_isi);
  i64 seed = 20270101LL, ge_cv = 0;
  for (i64 b = 0; b < B_MC; ++b) {
    std::vector<double> sim;
    for (auto [tp, sp] : hp) {
      std::vector<double> ts(sp);
      for (i64 k = 0; k < sp; ++k) {
        seed = lcg_next(seed);
        ts[k] = (static_cast<double>(seed) / 2147483647.0) * static_cast<double>(tp);
      }
      std::sort(ts.begin(), ts.end());
      double si = 0.0;
      for (i64 k = 0; k < sp - 1; ++k) si += ts[k + 1] - ts[k];
      double mi = si > 0.0 ? si / (sp - 1) : 1.0;
      for (i64 k = 0; k < sp - 1; ++k) sim.push_back((ts[k + 1] - ts[k]) / mi);
    }
    if (sample_sd(sim) >= cv_obs) ge_cv++;
  }
  if (std::stoll(get_kv(sline, "disc_files")) != disc_files ||
      std::stoll(get_kv(sline, "disc_seiz")) != disc_seiz ||
      std::stoll(get_kv(sline, "eval_files")) != eval_files ||
      std::stoll(get_kv(sline, "eval_seiz")) != eval_seiz ||
      std::stoll(get_kv(sline, "eval_lt300")) != eval_lt300 ||
      std::stoll(get_kv(sline, "ge_cv")) != ge_cv) {
    std::cerr << "MISMATCH CHBMIT_SUMMARY\n";
    return 1;
  }
  max_diff = std::max(max_diff, std::fabs(std::stod(get_kv(sline, "cv_norm")) - cv_obs));
  std::cout << "CHBMIT_TWIN_PASS total_seiz=" << (disc_seiz + eval_seiz)
            << " cv_norm=" << cv_obs << " ge_cv=" << ge_cv
            << " max_diff=" << max_diff << "\n";
  return 0;
}
