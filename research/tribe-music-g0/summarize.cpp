// TRIBE music demo, Station G0. C++23 receipt summarizer.

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

struct Row {
  int cell{}, rep{}, p{};
  double robs{}, tx{}, txi{}, e0{}, et{}, el{}, eo{}, nn{};
};

struct Stat { double median{}, iqr{}; };

std::vector<std::string> split(const std::string& line) {
  std::vector<std::string> out;
  std::stringstream ss(line);
  std::string item;
  while (std::getline(ss, item, '\t')) out.push_back(item);
  return out;
}

Stat stat(std::vector<double> x) {
  if (x.empty()) return {};
  std::sort(x.begin(), x.end());
  auto q = [&](double p) {
    const double pos = p * static_cast<double>(x.size() - 1);
    const auto lo = static_cast<std::size_t>(pos);
    const auto hi = std::min(lo + 1, x.size() - 1);
    return x[lo] + (pos - static_cast<double>(lo)) * (x[hi] - x[lo]);
  };
  return {q(0.5), q(0.75) - q(0.25)};
}

std::vector<Row> read_file(const std::string& path) {
  std::ifstream in(path);
  if (!in) throw std::runtime_error("cannot open " + path);
  std::vector<Row> rows;
  std::string line;
  while (std::getline(in, line)) {
    if (line.rfind("G0ROW\t", 0) != 0) continue;
    const auto f = split(line);
    if (f.size() != 13) throw std::runtime_error("bad G0ROW in " + path);
    Row r;
    r.cell = std::stoi(f[1]); r.rep = std::stoi(f[2]); r.p = std::stoi(f[3]);
    r.robs = std::stod(f[5]); r.tx = std::stod(f[6]); r.txi = std::stod(f[7]);
    r.e0 = std::stod(f[8]); r.et = std::stod(f[9]); r.el = std::stod(f[10]);
    r.eo = std::stod(f[11]); r.nn = std::stod(f[12]);
    rows.push_back(r);
  }
  return rows;
}

std::array<double, 3> solve3(std::array<std::array<double, 4>, 3> a) {
  for (int col = 0; col < 3; ++col) {
    int pivot = col;
    for (int row = col + 1; row < 3; ++row)
      if (std::abs(a[row][col]) > std::abs(a[pivot][col])) pivot = row;
    if (std::abs(a[pivot][col]) < 1e-14) return {0.0, 1.0, 0.0};
    std::swap(a[pivot], a[col]);
    const double d = a[col][col];
    for (int j = col; j < 4; ++j) a[col][j] /= d;
    for (int row = 0; row < 3; ++row) if (row != col) {
      const double m = a[row][col];
      for (int j = col; j < 4; ++j) a[row][j] -= m * a[col][j];
    }
  }
  return {a[0][3], a[1][3], a[2][3]};
}

double corrected(const Row& r, const std::array<double, 3>& b) {
  return b[0] + b[1] * r.el + b[2] * r.robs;
}

int main(int argc, char** argv) {
  try {
    if (argc < 2) throw std::runtime_error("usage: summarize OUTPUT_DIR [G0ROW_FILES...]");
    std::vector<std::string> files;
    for (int i = 2; i < argc; ++i) files.emplace_back(argv[i]);
    if (files.empty()) {
      for (const auto& e : fs::recursive_directory_iterator(argv[1]))
        if (e.is_regular_file() && e.path().extension() == ".tsv") files.push_back(e.path().string());
    }
    std::map<int, std::vector<Row>> by_cell;
    for (const auto& f : files) for (const auto& r : read_file(f)) by_cell[r.cell].push_back(r);
    if (by_cell.empty()) throw std::runtime_error("no G0ROW records");

    std::array<std::array<double, 4>, 3> normal{};
    for (const auto& [cell, rows] : by_cell) if (cell % 2 == 0) {
      for (const auto& r : rows) {
        const double x[3] = {1.0, r.el, r.robs};
        for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) normal[i][j] += x[i] * x[j];
        for (int i = 0; i < 3; ++i) normal[i][3] += x[i] * r.txi;
      }
    }
    const auto beta = solve3(normal);
    std::vector<double> abs_err, sq_err;
    for (const auto& [cell, rows] : by_cell) if (cell % 2 == 1) for (const auto& r : rows) {
      const double e = corrected(r, beta) - r.txi;
      abs_err.push_back(std::abs(e)); sq_err.push_back(e * e);
    }
    const Stat validation_abs = stat(abs_err);
    double rmse = 0.0;
    for (double x : sq_err) rmse += x;
    if (!sq_err.empty()) rmse = std::sqrt(rmse / static_cast<double>(sq_err.size()));

    std::cout << std::setprecision(15) << std::scientific;
    std::cout << "G0CORRECTION\tb0=" << beta[0] << "\tb1=" << beta[1] << "\tb2=" << beta[2]
              << "\tholdout_n=" << abs_err.size() << "\tmedian_abs_error=" << validation_abs.median
              << "\tiqr_abs_error=" << validation_abs.iqr << "\trmse=" << rmse << '\n';
    std::cout << "G0TABLE\tcell\tP\tn\tmethod\tmedian_bias_x\tiqr_bias_x\tmedian_bias_xi\tiqr_bias_xi\n";
    const char* names[] = {"E0", "E_T", "E_L", "E_O", "N"};
    for (const auto& [cell, rows] : by_cell) {
      const int p = rows.front().p;
      for (int m = 0; m < 5; ++m) {
        std::vector<double> bx, bxi;
        for (const auto& r : rows) {
          const double v = m == 0 ? r.e0 : m == 1 ? r.et : m == 2 ? r.el : m == 3 ? r.eo : r.nn;
          bx.push_back(v - r.tx); bxi.push_back(v - r.txi);
        }
        const auto sx = stat(bx), si = stat(bxi);
        std::cout << "G0TABLE\t" << cell << '\t' << p << '\t' << rows.size() << '\t' << names[m]
                  << '\t' << sx.median << '\t' << sx.iqr << '\t' << si.median << '\t' << si.iqr << '\n';
      }
    }

    bool p1 = true;
    for (const auto& [cell, rows] : by_cell) {
      std::vector<double> b;
      for (const auto& r : rows) b.push_back(r.eo - r.tx);
      const double truth = stat([&] { std::vector<double> x; for (const auto& r : rows) x.push_back(r.tx); return x; }()).median;
      const double scale = std::max(std::abs(truth), 1e-12);
      if (std::abs(stat(b).median) / scale > 0.10) p1 = false;
    }
    bool p2 = true;
    std::cout << "G0P2\tcell_base_r_ai_rho\tb_R05\tb_R10\tb_R20\n";
    for (int ri = 0; ri < 3; ++ri) for (int ai = 0; ai < 3; ++ai) for (int rhoi = 0; rhoi < 2; ++rhoi) {
      std::array<double, 3> b{};
      for (int Ri = 0; Ri < 3; ++Ri) {
        const int cell = ((ri * 3 + ai) * 3 + Ri) * 2 + rhoi;
        std::vector<double> v;
        for (const auto& r : by_cell[cell]) v.push_back(r.el - r.txi);
        b[Ri] = stat(v).median;
        if (!(b[Ri] < 0.0)) p2 = false;
      }
      if (!(b[0] >= b[1] && b[1] >= b[2])) p2 = false;
      std::cout << "G0P2\t" << ((ri * 3 + ai) * 2 + rhoi) << '\t' << b[0] << '\t' << b[1] << '\t' << b[2] << '\n';
    }
    bool p3 = true;
    for (const auto& [cell, rows] : by_cell) {
      const int ri = cell / 18, ai = (cell / 6) % 3;
      if (ri != 1 || ai == 0) continue;
      std::vector<double> et, cl;
      for (const auto& r : rows) { et.push_back(r.et); cl.push_back(corrected(r, beta)); }
      if (!(stat(et).median < stat(cl).median)) p3 = false;
    }
    std::cout << "G0PRED\tG-P1\t" << (p1 ? "PASS" : "FAIL") << "\n";
    std::cout << "G0PRED\tG-P2\t" << (p2 ? "PASS" : "FAIL") << "\n";
    std::cout << "G0PRED\tG-P3\t" << (p3 ? "PASS" : "FAIL") << "\n";
    std::cout << "G0PRED\tOVERALL\t" << (p1 && p2 && p3 ? "PASS" : "FAIL") << "\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "G0_ERROR\t" << e.what() << '\n';
    return 2;
  }
}
