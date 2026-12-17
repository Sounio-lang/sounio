// L11/A2, predictions P2 and P4.
//   a2_compare <G0 v3 table: full_sio.tsv> <directory with cell-<c>.tsv from g0_sim --a2>
// P2: E_D and T3 from the stdlib against columns 76 and 74 of the G0 code, 150 phases.
// P4: median bias of E_D against T3 in each cell, both cut to 145 phases.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <utility>
#include <vector>
static double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  std::size_t n = v.size();
  return 0.5 * (v[(n - 1) / 2] + v[n / 2]);
}
int main(int argc, char **argv) {
  if (argc != 3)
    return 2;
  std::map<std::pair<int, int>, std::pair<double, double>> g0; // (T3, ED)
  std::ifstream in(argv[1]);
  for (std::string line; std::getline(in, line);) {
    std::istringstream is(line);
    std::vector<double> f;
    for (double x; is >> x;)
      f.push_back(x);
    if (f.size() != 83) {
      std::puts("A2_G0 FAIL: bad row in the G0 table");
      return 1;
    }
    g0[{int(f[0]), int(f[1])}] = {f[74], f[76]};
  }
  double p2 = 0, worst150 = 0, worst145 = 0, loss_lo = 1, loss_hi = -1;
  int rows = 0, smaller = 0, at = -1;
  for (int c = 0; c < 55; ++c) {
    std::ifstream t(std::string(argv[2]) + "/cell-" + std::to_string(c) + ".tsv");
    std::vector<double> b150, b145, loss;
    int cell, rep;
    double ed, t3, ed_cut, t3_cut;
    while (t >> cell >> rep >> ed >> t3 >> ed_cut >> t3_cut) {
      auto it = g0.find({cell, rep});
      if (cell != c || it == g0.end() || rep != int(b150.size()) || std::max({ed, t3, ed_cut, t3_cut}) > 2) {
        std::printf("A2_G0 FAIL: cell %d row %zu\n", c, b150.size());
        return 1;
      }
      p2 = std::max({p2, std::fabs(ed - it->second.second), std::fabs(t3 - it->second.first)});
      b150.push_back((ed - t3) / t3);
      b145.push_back((ed_cut - t3_cut) / t3_cut);
      loss.push_back((ed_cut - ed) / ed);
      ++rows;
    }
    if (b150.size() != 200) {
      std::printf("A2_G0 FAIL: cell %d has %zu rows\n", c, b150.size());
      return 1;
    }
    double m = std::fabs(median(b145)), l = median(loss);
    worst150 = std::max(worst150, std::fabs(median(b150)));
    if (m > worst145) {
      worst145 = m;
      at = c;
    }
    smaller += l < 0;
    loss_lo = std::min(loss_lo, l);
    loss_hi = std::max(loss_hi, l);
  }
  bool ok2 = p2 <= 1e-12, ok4 = worst145 < 0.01;
  std::printf("A2_G0 rows=%d\nP2 max |stdlib - G0| = %.3e %s\n", rows, p2, ok2 ? "PASS" : "FAIL");
  std::printf("P4 worst |median bias| = %.5f at cell %d (145 phases), %.5f (150 phases) %s\n", worst145, at, worst150,
              ok4 ? "PASS" : "FAIL");
  std::printf("P4 I_diff at 145 against 150 phases: median change %.5f to %.5f, smaller in %d/55 cells\n", loss_lo,
              loss_hi, smaller);
  return ok2 && ok4 ? 0 : 1;
}
