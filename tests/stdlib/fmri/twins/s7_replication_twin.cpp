// Independent C++23 reference twin for ADR-036 Station S7 (Replication Compatibility).
// Compiled with: g++ -std=c++23 -O2 -Wall -Wextra -Werror
// Pass test_s7_replication.sio stdout path as argv[1] to verify |delta| < 1e-12.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numbers>
#include <string>
#include <utility>
#include <vector>

namespace {

double norm_sf(double z) {
    return 0.5 * std::erfc(z / std::numbers::sqrt2);
}

// chi2 survival for integer df k=1 or k=2 (exact closed form)
double chi2_sf_k1(double q) {
    return (q <= 0.0) ? 1.0 : std::erfc(std::sqrt(q / 2.0));
}
double chi2_sf_k2(double q) {
    return (q <= 0.0) ? 1.0 : std::exp(-0.5 * q);
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) return 1;
    std::ifstream in(argv[1]);
    if (!in) return 2;

    std::map<std::string, double> sio;
    std::string line;
    while (std::getline(in, line)) {
        if (line.rfind("S7_", 0) == 0) {
            auto eq = line.find('=');
            if (eq != std::string::npos) sio[line.substr(0, eq)] = std::stod(line.substr(eq + 1));
        }
    }

    double diff = 0.42 - 0.45;
    double se_diff = std::sqrt(0.10 * 0.10 + 0.11 * 0.11);
    double z_diff = diff / se_diff;
    double p_diff = 2.0 * norm_sf(std::abs(z_diff));

    auto het = [&](std::vector<double> y, std::vector<double> se) {
        double sw = 0.0, sw2 = 0.0, swy = 0.0;
        for (std::size_t i = 0; i < y.size(); ++i) {
            double w = 1.0 / (se[i] * se[i]);
            sw += w; sw2 += w * w; swy += w * y[i];
        }
        double mu = swy / sw;
        double q = 0.0;
        for (std::size_t i = 0; i < y.size(); ++i) {
            double d = y[i] - mu;
            q += d * d / (se[i] * se[i]);
        }
        double df = static_cast<double>(y.size() - 1);
        double i2 = (q > df && q > 0.0) ? (q - df) / q : 0.0;
        double c = sw - sw2 / sw;
        double tau2 = (q > df && c > 1e-30) ? (q - df) / c : 0.0;
        double pq = (y.size() == 2) ? chi2_sf_k1(q) : chi2_sf_k2(q);
        return std::array<double, 5>{mu, q, pq, i2, tau2};
    };

    auto h1 = het({0.45, 0.42}, {0.10, 0.11});
    auto h2 = het({0.60, -0.15, 0.25}, {0.10, 0.12, 0.15});

    auto bf_norm = [](double y1, double se1, double y2, double se2) {
        double v1 = se1 * se1, v2 = se2 * se2, vs = v1 + v2;
        return std::sqrt(v2 / vs) * std::exp(0.5 * (y2 * y2 / v2 - (y2 - y1) * (y2 - y1) / vs));
    };
    double bf_ok = bf_norm(0.45, 0.10, 0.42, 0.11);
    double bf_fail = bf_norm(0.60, 0.10, -0.15, 0.12);
    double bf_corr = bf_norm(std::atanh(0.55), 1.0 / std::sqrt(57.0), std::atanh(0.50), 1.0 / std::sqrt(77.0));
    double p_tost = std::max(norm_sf((diff + 0.30) / se_diff), norm_sf(-(diff - 0.30) / se_diff));

    std::vector<std::pair<std::string, double>> checks{
        {"S7_SD_ZDIFF", z_diff}, {"S7_SD_PDIFF", p_diff},
        {"S7_HET1_Q", h1[1]}, {"S7_HET1_PQ", h1[2]}, {"S7_HET1_I2", h1[3]}, {"S7_HET1_POOLED", h1[0]},
        {"S7_HET2_Q", h2[1]}, {"S7_HET2_PQ", h2[2]}, {"S7_HET2_I2", h2[3]}, {"S7_HET2_TAU2", h2[4]},
        {"S7_BF_OK", bf_ok}, {"S7_BF_FAIL", bf_fail}, {"S7_BF_CORR", bf_corr}, {"S7_TOST_P", p_tost}
    };

    double max_d = 0.0;
    double max_rel = 0.0;
    for (auto& [k, v] : checks) {
        double d = std::abs(v - sio[k]);
        double rel = d / std::max(1.0, std::abs(v));
        max_d = std::max(max_d, d);
        max_rel = std::max(max_rel, rel);
        if (rel >= 1e-12) {
            std::cerr << "MISMATCH " << k << " cpp=" << v << " sio=" << sio[k]
                      << " abs_diff=" << d << " rel_diff=" << rel << "\n";
        }
    }
    if (max_rel >= 1e-12) return 3;
    std::cout << "S7_CPP23_TWIN_PARITY_PASS max_rel_delta=" << std::scientific << std::setprecision(3)
              << max_rel << " max_abs_delta=" << max_d << "\n";
    return 0;
}
