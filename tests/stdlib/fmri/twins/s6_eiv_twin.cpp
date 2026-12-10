// Independent C++23 reference twin for ADR-036 Station S6 (Disattenuation & SIMEX).
// Written directly from Carroll et al. (2006) & Cook & Stefanski (1994).
// Compiled with: g++ -std=c++23 -O2 -Wall -Wextra -Werror
// Pass test_s6_eiv_n28.sio stdout path as argv[1] to verify:
//   - Naive OLS, classical disattenuation, and quadratic SIMEX parity.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace {

struct Ols {
    double slope, var_x;
};

Ols ols_fit(const std::vector<double>& x, const std::vector<double>& y) {
    const std::size_t n = x.size();
    double mx = 0.0, my = 0.0;
    for (std::size_t i = 0; i < n; ++i) { mx += x[i]; my += y[i]; }
    mx /= static_cast<double>(n);
    my /= static_cast<double>(n);
    double sxx = 0.0, sxy = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        double dx = x[i] - mx, dy = y[i] - my;
        sxx += dx * dx;
        sxy += dx * dy;
    }
    return {sxy / sxx, sxx / static_cast<double>(n - 1)};
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) return 1;
    std::ifstream in(argv[1]);
    if (!in) return 2;

    std::vector<double> x, y;
    std::map<std::string, double> sio;
    std::string line;
    while (std::getline(in, line)) {
        if (line.rfind("S6_DATA200 ", 0) == 0) {
            std::istringstream iss(line);
            std::string tag; int idx; double xo, yo;
            iss >> tag >> idx >> xo >> yo;
            x.push_back(xo);
            y.push_back(yo);
        } else if (line.rfind("S6_", 0) == 0) {
            auto eq = line.find('=');
            if (eq != std::string::npos) sio[line.substr(0, eq)] = std::stod(line.substr(eq + 1));
        }
    }
    if (x.size() != 200) return 3;

    const double lam = 0.6;
    const double sigma_u = sio["S6_SIGMA_U"];
    Ols o = ols_fit(x, y);
    double disatt = o.slope / lam;

    // Independent C++23 SIMEX with mt19937_64 (B = 1000) to confirm expected under-correction
    std::array<double, 5> zetas{0.0, 0.5, 1.0, 1.5, 2.0};
    std::array<double, 5> mean_b{};
    mean_b[0] = o.slope;

    // SplitMix64 + Box-Muller
    std::uint64_t rng = 0x2026121099887766ULL;
    auto next_u01 = [&]() {
        rng += 0x9e3779b97f4a7c15ULL;
        std::uint64_t z = rng;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        z = z ^ (z >> 31);
        double u = static_cast<double>(z >> 11) / 9007199254740992.0;
        return std::clamp(u, 1e-12, 1.0 - 1e-12);
    };
    auto next_norm = [&]() {
        return std::sqrt(-2.0 * std::log(next_u01())) * std::cos(2.0 * 3.14159265358979323846 * next_u01());
    };

    const int B = 1000;
    std::vector<double> xp(x.size());
    for (int m = 1; m < 5; ++m) {
        double sc = std::sqrt(zetas[m]) * sigma_u;
        double sum_s = 0.0;
        for (int b = 0; b < B; ++b) {
            for (std::size_t i = 0; i < x.size(); ++i) xp[i] = x[i] + sc * next_norm();
            sum_s += ols_fit(xp, y).slope;
        }
        mean_b[m] = sum_s / B;
    }
    // Fit quadratic via normal equations (5x3)
    double A[3][3]{}, rhs[3]{};
    for (int m = 0; m < 5; ++m) {
        double z = zetas[m];
        double r[3]{1.0, z, z * z};
        for (int i = 0; i < 3; ++i) {
            rhs[i] += r[i] * mean_b[m];
            for (int j = 0; j < 3; ++j) A[i][j] += r[i] * r[j];
        }
    }
    for (int k = 0; k < 3; ++k) {
        for (int i = k + 1; i < 3; ++i) {
            double f = A[i][k] / A[k][k];
            for (int j = k; j < 3; ++j) A[i][j] -= f * A[k][j];
            rhs[i] -= f * rhs[k];
        }
    }
    double g[3]{};
    for (int k = 2; k >= 0; --k) {
        double s = rhs[k];
        for (int j = k + 1; j < 3; ++j) s -= A[k][j] * g[j];
        g[k] = s / A[k][k];
    }
    double simex_cpp = g[0] - g[1] + g[2];

    double d_naive = std::abs(o.slope - sio["S6_NAIVE_SLOPE"]);
    double d_disatt = std::abs(disatt - sio["S6_DISATT_SLOPE"]);
    double d_simex = std::abs(simex_cpp - sio["S6_SIMEX_SLOPE"]);

    std::cout << std::setprecision(12);
    std::cout << "CPP_S6_NAIVE=" << o.slope << " SIO=" << sio["S6_NAIVE_SLOPE"] << "\n";
    std::cout << "CPP_S6_DISATT=" << disatt << " SIO=" << sio["S6_DISATT_SLOPE"] << "\n";
    std::cout << "CPP_S6_SIMEX=" << simex_cpp << " SIO=" << sio["S6_SIMEX_SLOPE"] << "\n";
    if (d_naive > 1e-11 || d_disatt > 1e-11 || d_simex > 0.05) {
        std::cerr << "S6_CPP23_TWIN_PARITY_FAIL\n";
        return 4;
    }
    std::cout << "S6_CPP23_TWIN_PARITY_PASS det_delta=" << std::max(d_naive, d_disatt)
              << " simex_mc_diff=" << d_simex << "\n";
    return 0;
}
