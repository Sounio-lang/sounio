// Independent C++23 reference twin for ADR-036 Station S1:
// Two-pass Pearson correlation, Fisher z, and SPM12 DCT-II high-pass filter.
// Compiled with: g++ -std=c++23 -O2 -Wall -Wextra -Werror
// Optionally pass path to Sounio stdout log as argv[1] to verify |delta| < 1e-12.

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numbers>
#include <sstream>
#include <string>
#include <vector>

namespace {

double pearson_corr_ref(const std::vector<double>& x, const std::vector<double>& y) {
    const std::size_t n = x.size();
    double sx = 0.0, sy = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        sx += x[i];
        sy += y[i];
    }
    const double mx = sx / static_cast<double>(n);
    const double my = sy / static_cast<double>(n);
    double cov = 0.0, vx = 0.0, vy = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double dx = x[i] - mx;
        const double dy = y[i] - my;
        cov += dx * dy;
        vx += dx * dx;
        vy += dy * dy;
    }
    if (vx <= 0.0 || vy <= 0.0) return 0.0;
    const double denom = std::sqrt(vx) * std::sqrt(vy);
    return std::clamp(cov / denom, -1.0, 1.0);
}

double fisher_z_ref(double r) {
    const double rc = std::clamp(r, -0.999, 0.999);
    return 0.5 * std::log((1.0 + rc) / (1.0 - rc));
}

int dct_highpass_k_ref(int n, double tr, double cutoff_sec) {
    int k = static_cast<int>(std::floor((2.0 * static_cast<double>(n) * tr) / cutoff_sec)) + 1;
    return std::min(k, n);
}

std::vector<double> dct_highpass_filter_ref(const std::vector<double>& ts, double tr, double cutoff_sec) {
    const int n = static_cast<int>(ts.size());
    const int k_max = dct_highpass_k_ref(n, tr, cutoff_sec);
    std::vector<double> out = ts;
    const double nf = static_cast<double>(n);
    const double c0 = std::sqrt(1.0 / nf);
    const double ck = std::sqrt(2.0 / nf);

    double dot0 = 0.0;
    for (int t = 0; t < n; ++t) dot0 += out[t] * c0;
    for (int t = 0; t < n; ++t) out[t] -= dot0 * c0;

    for (int k = 1; k < k_max; ++k) {
        double dot = 0.0;
        for (int t = 0; t < n; ++t) {
            const double arg = std::numbers::pi * static_cast<double>(k) * (2.0 * t + 1.0) / (2.0 * nf);
            dot += out[t] * (ck * std::cos(arg));
        }
        for (int t = 0; t < n; ++t) {
            const double arg = std::numbers::pi * static_cast<double>(k) * (2.0 * t + 1.0) / (2.0 * nf);
            out[t] -= dot * (ck * std::cos(arg));
        }
    }
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<double> x_lin(100), y_lin(100);
    for (int t = 0; t < 100; ++t) {
        x_lin[t] = 1000.0 + 10.0 * t;
        y_lin[t] = 2000.0 + 10.0 * t;
    }
    const double r_lin = pearson_corr_ref(x_lin, y_lin);

    std::vector<double> x_osc(100), y_osc(100);
    for (int t = 0; t < 100; ++t) {
        x_osc[t] = 1000.0 + 2.0 * std::sin(0.1 * t) + 0.3 * std::cos(0.27 * t);
        y_osc[t] = 2500.0 + 1.5 * std::sin(0.1 * t) - 0.7 * std::cos(0.41 * t);
    }
    const double r_osc = pearson_corr_ref(x_osc, y_osc);
    const double z_osc = fisher_z_ref(r_osc);
    const double se_osc = 1.0 / std::sqrt(100.0 - 3.0);

    const int k_spm = dct_highpass_k_ref(180, 2.0, 128.0);
    std::vector<double> ts_mix(180);
    for (int t = 0; t < 180; ++t) {
        ts_mix[t] = 100.0 + 0.5 * t + 3.0 * std::sin(0.45 * t) + 1.2 * std::cos(0.73 * t);
    }
    const std::vector<double> hp_mix = dct_highpass_filter_ref(ts_mix, 2.0, 128.0);

    std::cout << std::setprecision(16)
              << "CPP_SHIFTED_R=" << r_lin << "\n"
              << "CPP_OSC_R=" << r_osc << "\n"
              << "CPP_OSC_Z=" << z_osc << "\n"
              << "CPP_OSC_SE=" << se_osc << "\n"
              << "CPP_DCT_K=" << k_spm << "\n";

    if (argc > 1) {
        std::ifstream ifs(argv[1]);
        if (!ifs) {
            std::cerr << "FAIL: cannot open Sounio output file: " << argv[1] << "\n";
            return 2;
        }
        double sio_shifted_r = 0.0, sio_osc_r = 0.0, sio_osc_z = 0.0, sio_osc_se = 0.0;
        int sio_k = -1;
        std::vector<double> sio_hp(180, 0.0);
        std::vector<bool> seen_hp(180, false);
        bool seen_r = false, seen_or = false, seen_oz = false, seen_ose = false;

        std::string line;
        while (std::getline(ifs, line)) {
            if (line.rfind("S1_SHIFTED_R=", 0) == 0) {
                sio_shifted_r = std::stod(line.substr(13));
                seen_r = true;
            } else if (line.rfind("S1_OSC_R=", 0) == 0) {
                sio_osc_r = std::stod(line.substr(9));
                seen_or = true;
            } else if (line.rfind("S1_OSC_Z=", 0) == 0) {
                sio_osc_z = std::stod(line.substr(9));
                seen_oz = true;
            } else if (line.rfind("S1_OSC_SE=", 0) == 0) {
                sio_osc_se = std::stod(line.substr(10));
                seen_ose = true;
            } else if (line.rfind("S1_DCT_K=", 0) == 0) {
                sio_k = std::stoi(line.substr(9));
            } else if (line.rfind("S1_HP ", 0) == 0) {
                std::istringstream iss(line.substr(6));
                int idx = -1;
                double val = 0.0;
                if (iss >> idx >> val && idx >= 0 && idx < 180) {
                    sio_hp[idx] = val;
                    seen_hp[idx] = true;
                }
            }
        }
        if (!seen_r || !seen_or || !seen_oz || !seen_ose || sio_k != k_spm) {
            std::cerr << "FAIL: missing Sounio outputs or K mismatch\n";
            return 3;
        }
        double max_delta = 0.0;
        auto check_diff = [&](const char* name, double a, double b) {
            const double d = std::abs(a - b);
            max_delta = std::max(max_delta, d);
            if (!(d < 1.0e-12)) {
                std::cerr << "FAIL: " << name << " |delta|=" << d << " >= 1e-12\n";
                std::exit(4);
            }
        };
        check_diff("shifted_r", sio_shifted_r, r_lin);
        check_diff("osc_r", sio_osc_r, r_osc);
        check_diff("osc_z", sio_osc_z, z_osc);
        check_diff("osc_se", sio_osc_se, se_osc);
        for (int t = 0; t < 180; ++t) {
            if (!seen_hp[t]) {
                std::cerr << "FAIL: missing S1_HP index " << t << "\n";
                return 5;
            }
            check_diff("hp_vec", sio_hp[t], hp_mix[t]);
        }
        std::cout << "S1_CPP23_TWIN_PARITY_PASS max_abs_delta=" << std::scientific << std::setprecision(3) << max_delta << "\n";
    }
    return 0;
}
