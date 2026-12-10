// Independent C++23 reference twin for ADR-036 Station S5 (Gamma-log GLM IRLS).
// Written directly from McCullagh & Nelder (1989) IRLS equations.
// Compiled with: g++ -std=c++23 -O2 -Wall -Wextra -Werror
// Pass test_s5_glm_families.sio stdout path as argv[1] to verify:
//   - Gamma-log IRLS beta, SE, dispersion, AIC parity (|delta beta| < 1e-11)

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace {

bool solve_linear(std::vector<double>& A, std::vector<double>& b, int p) {
    for (int k = 0; k < p; ++k) {
        int piv = k;
        double mx = std::abs(A[k * p + k]);
        for (int i = k + 1; i < p; ++i) {
            if (std::abs(A[i * p + k]) > mx) {
                mx = std::abs(A[i * p + k]);
                piv = i;
            }
        }
        if (mx < 1e-15) return false;
        if (piv != k) {
            for (int j = k; j < p; ++j) std::swap(A[k * p + j], A[piv * p + j]);
            std::swap(b[k], b[piv]);
        }
        for (int i = k + 1; i < p; ++i) {
            double f = A[i * p + k] / A[k * p + k];
            for (int j = k; j < p; ++j) A[i * p + j] -= f * A[k * p + j];
            b[i] -= f * b[k];
        }
    }
    for (int k = p - 1; k >= 0; --k) {
        double s = b[k];
        for (int j = k + 1; j < p; ++j) s -= A[k * p + j] * b[j];
        b[k] = s / A[k * p + k];
    }
    return true;
}

bool invert_sym(std::vector<double> M, std::vector<double>& inv, int p) {
    inv.assign(p * p, 0.0);
    for (int c = 0; c < p; ++c) {
        std::vector<double> A = M;
        std::vector<double> rhs(p, 0.0);
        rhs[c] = 1.0;
        if (!solve_linear(A, rhs, p)) return false;
        for (int r = 0; r < p; ++r) inv[r * p + c] = rhs[r];
    }
    return true;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage: " << argv[0] << " <s5_sio_out.txt>\n";
        return 1;
    }
    std::ifstream in(argv[1]);
    if (!in) return 2;

    std::vector<std::array<double, 3>> X;
    std::vector<double> y;
    std::map<std::string, double> sio;
    std::string line;
    while (std::getline(in, line)) {
        if (line.rfind("S5_DATA120 ", 0) == 0) {
            std::istringstream iss(line);
            std::string tag;
            int idx;
            double x1, x2, yi;
            iss >> tag >> idx >> x1 >> x2 >> yi;
            X.push_back({1.0, x1, x2});
            y.push_back(yi);
        } else if (line.rfind("S5_", 0) == 0) {
            auto eq = line.find('=');
            if (eq != std::string::npos) {
                sio[line.substr(0, eq)] = std::stod(line.substr(eq + 1));
            }
        }
    }
    const int n = static_cast<int>(y.size());
    const int p = 3;
    if (n != 120) {
        std::cerr << "expected 120 rows, got " << n << "\n";
        return 3;
    }

    double y_mean = 0.0;
    for (double yi : y) y_mean += yi;
    y_mean /= n;

    std::vector<double> mu(n), eta(n), beta(p, 0.0);
    for (int i = 0; i < n; ++i) {
        mu[i] = 0.5 * (y[i] + y_mean);
        eta[i] = std::log(mu[i]);
    }

    for (int it = 0; it < 64; ++it) {
        std::vector<double> XtWX(p * p, 0.0), XtWz(p, 0.0);
        for (int i = 0; i < n; ++i) {
            // Gamma-log: w_i = (dmu/deta)^2 / V(mu) = mu^2 / mu^2 = 1.0!
            // z_i = eta_i + (y_i - mu_i) / mu_i
            double w = 1.0;
            double z = eta[i] + (y[i] - mu[i]) / mu[i];
            for (int a = 0; a < p; ++a) {
                XtWz[a] += w * X[i][a] * z;
                for (int b = 0; b < p; ++b) {
                    XtWX[a * p + b] += w * X[i][a] * X[i][b];
                }
            }
        }
        std::vector<double> bnew = XtWz;
        if (!solve_linear(XtWX, bnew, p)) return 4;
        double max_db = 0.0;
        for (int a = 0; a < p; ++a) max_db = std::max(max_db, std::abs(bnew[a] - beta[a]));
        beta = bnew;
        for (int i = 0; i < n; ++i) {
            eta[i] = beta[0] * X[i][0] + beta[1] * X[i][1] + beta[2] * X[i][2];
            mu[i] = std::exp(eta[i]);
        }
        if (it >= 2 && max_db < 1e-13) break;
    }

    double chi2 = 0.0;
    std::vector<double> XtWX(p * p, 0.0);
    for (int i = 0; i < n; ++i) {
        double r = (y[i] - mu[i]) / mu[i];
        chi2 += r * r;
        for (int a = 0; a < p; ++a)
            for (int b = 0; b < p; ++b)
                XtWX[a * p + b] += X[i][a] * X[i][b];
    }
    double disp = chi2 / (n - p);
    std::vector<double> inv_xtwx;
    if (!invert_sym(XtWX, inv_xtwx, p)) return 5;
    double shape = 1.0 / disp;
    double ll = 0.0;
    for (int i = 0; i < n; ++i) {
        ll += shape * (std::log(shape) + std::log(y[i] / mu[i]) - y[i] / mu[i]) - std::log(y[i]) - std::lgamma(shape);
    }
    double aic = 2.0 * (p + 1) - 2.0 * ll;

    double max_db = 0.0;
    for (int j = 0; j < p; ++j) {
        double d = std::abs(beta[j] - sio["S5_GL_BETA_" + std::to_string(j)]);
        max_db = std::max(max_db, d);
        double se_cpp = std::sqrt(disp * inv_xtwx[j * p + j]);
        double dse = std::abs(se_cpp - sio["S5_GL_SE_" + std::to_string(j)]);
        max_db = std::max(max_db, dse);
    }
    max_db = std::max(max_db, std::abs(disp - sio["S5_GL_DISP"]));
    max_db = std::max(max_db, std::abs(aic - sio["S5_GL_AIC"]));

    std::cout << std::setprecision(15);
    std::cout << "CPP_S5_BETA=(" << beta[0] << ", " << beta[1] << ", " << beta[2] << ")\n";
    std::cout << "CPP_S5_DISP=" << disp << "\n";
    std::cout << "CPP_S5_AIC=" << aic << "\n";
    if (max_db >= 1e-11) {
        std::cerr << "S5_CPP23_TWIN_PARITY_FAIL max_delta=" << max_db << "\n";
        return 6;
    }
    std::cout << "S5_CPP23_TWIN_PARITY_PASS max_abs_delta=" << std::scientific << std::setprecision(3) << max_db << "\n";
    return 0;
}
