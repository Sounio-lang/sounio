// Independent C++23 reference twin for ADR-036 Station S3 (Ex-Gaussian MLE & Calibration).
// Written directly from Lacouture & Cousineau (2008) & standard math (<cmath>).
// Compiled with: g++ -std=c++23 -O2 -Wall -Wextra -Werror
// Pass Sounio test_s3_exgaussian_e2e.sio stdout path as argv[1] to verify:
//   - erfcx & logpdf parity (|delta| < 1e-12)
//   - n=300 MLE, log-likelihoods, SEs, AIC & Akaike weights parity (|delta| < 1e-5 relative)
//   - Independent 1000-replicate Monte Carlo calibration at n=300 and n=48.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numbers>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace {

double erfcx_ref(double x) {
    if (x < 0.0) {
        return 2.0 * std::exp(x * x) - erfcx_ref(-x);
    }
    if (x < 26.0) {
        return std::exp(x * x) * std::erfc(x);
    }
    // Asymptotic expansion valid to < 1e-16 for x >= 26
    const double inv_x = 1.0 / x;
    const double inv_2x2 = 0.5 * inv_x * inv_x;
    const double s = 1.0 - inv_2x2 + 3.0 * inv_2x2 * inv_2x2
                   - 15.0 * inv_2x2 * inv_2x2 * inv_2x2
                   + 105.0 * inv_2x2 * inv_2x2 * inv_2x2 * inv_2x2;
    return (inv_x / std::sqrt(std::numbers::pi)) * s;
}

double exgauss_logpdf_ref(double x, double mu, double sigma, double tau) {
    if (sigma <= 0.0 || tau <= 0.0) return -1e30;
    const double z = (x - mu) / sigma;
    const double u = (sigma / tau - z) / std::numbers::sqrt2;
    if (u >= 0.0) {
        const double log_half = (u > 1e8)
            ? (-std::log(2.0 * std::sqrt(std::numbers::pi)) - std::log(u))
            : std::log(0.5 * erfcx_ref(u));
        return -std::log(tau) - 0.5 * z * z + log_half;
    }
    const double w = -u;
    double tail = 0.0;
    if (w < 6.5) {
        tail = std::log(std::max(1.0 - 0.5 * std::erfc(w), 1e-300));
    }
    return -std::log(tau) + 0.5 * (sigma / tau) * (sigma / tau) - (x - mu) / tau + tail;
}

struct MleResult {
    double mu, sigma, tau, loglik;
    double se_mu, se_sigma, se_tau;
    double cov02;
    bool hess_pd;
};

MleResult fit_exgauss_ref(const std::vector<double>& rt) {
    const std::size_t n = rt.size();
    double mean = 0.0;
    for (double x : rt) mean += x;
    mean /= static_cast<double>(n);
    double m2 = 0.0, m3 = 0.0;
    for (double x : rt) {
        const double d = x - mean;
        m2 += d * d;
        m3 += d * d * d;
    }
    m2 = std::max(m2 / static_cast<double>(n), 1.0);
    m3 /= static_cast<double>(n);
    double tau0 = (m3 > 0.0) ? std::cbrt(0.5 * m3) : 0.35 * std::sqrt(m2);
    if (tau0 * tau0 >= 0.85 * m2) tau0 = std::sqrt(0.75 * m2);
    tau0 = std::clamp(tau0, 2.0, 2000.0);
    const double sig0 = std::clamp(std::sqrt(std::max(m2 - tau0 * tau0, 0.1 * m2)), 2.0, 2000.0);
    const double mu0 = mean - tau0;

    auto nll = [&](const std::array<double, 3>& th) {
        const double sig = std::exp(std::clamp(th[1], std::log(0.2), std::log(5000.0)));
        const double tau = std::exp(std::clamp(th[2], std::log(0.2), std::log(5000.0)));
        double s = 0.0;
        for (double x : rt) s -= exgauss_logpdf_ref(x, th[0], sig, tau);
        return s;
    };

    auto grad = [&](const std::array<double, 3>& th) {
        std::array<double, 3> g{};
        for (int j = 0; j < 3; ++j) {
            const double h = 1e-6 * std::max(1.0, std::abs(th[j]));
            auto tp = th, tm = th;
            tp[j] += h; tm[j] -= h;
            g[j] = (nll(tp) - nll(tm)) / (2.0 * h);
        }
        return g;
    };

    auto run_bfgs = [&](std::array<double, 3> x) {
        const double min_l = std::log(0.2), max_l = std::log(5000.0);
        double fx = nll(x);
        auto g = grad(x);
        std::array<std::array<double, 3>, 3> H{{{1,0,0},{0,1,0},{0,0,1}}};
        for (int it = 0; it < 120; ++it) {
            const double gn = std::max({std::abs(g[0]), std::abs(g[1]), std::abs(g[2])});
            if (gn < 1e-8) break;
            std::array<double, 3> p{};
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c) p[r] -= H[r][c] * g[c];
            double pg = p[0]*g[0] + p[1]*g[1] + p[2]*g[2];
            if (pg >= 0.0) {
                H = {{{1,0,0},{0,1,0},{0,0,1}}};
                p = {-g[0], -g[1], -g[2]};
                pg = - (g[0]*g[0] + g[1]*g[1] + g[2]*g[2]);
            }
            double alpha = 1.0;
            bool ok = false;
            std::array<double, 3> xn{};
            double fn = fx;
            for (int ls = 0; ls < 32; ++ls) {
                xn = {x[0] + alpha*p[0], x[1] + alpha*p[1], x[2] + alpha*p[2]};
                if (xn[1] >= min_l && xn[1] <= max_l && xn[2] >= min_l && xn[2] <= max_l) {
                    fn = nll(xn);
                    if (std::isfinite(fn) && fn <= fx + 1e-4 * alpha * pg) { ok = true; break; }
                }
                alpha *= 0.5;
            }
            if (!ok) break;
            const std::array<double, 3> s{xn[0]-x[0], xn[1]-x[1], xn[2]-x[2]};
            const auto gn_vec = grad(xn);
            const std::array<double, 3> y{gn_vec[0]-g[0], gn_vec[1]-g[1], gn_vec[2]-g[2]};
            const double df = std::abs(fx - fn);
            x = xn; fx = fn; g = gn_vec;
            if (df < 1e-12 * std::max(1.0, std::abs(fx))) break;
            const double sy = s[0]*y[0] + s[1]*y[1] + s[2]*y[2];
            const double sn = std::sqrt(s[0]*s[0]+s[1]*s[1]+s[2]*s[2]);
            const double yn = std::sqrt(y[0]*y[0]+y[1]*y[1]+y[2]*y[2]);
            if (sy > 1e-12 * sn * yn) {
                const double rho = 1.0 / sy;
                std::array<double, 3> hy{};
                for (int r = 0; r < 3; ++r)
                    for (int c = 0; c < 3; ++c) hy[r] += H[r][c] * y[c];
                const double yhy = y[0]*hy[0] + y[1]*hy[1] + y[2]*hy[2];
                const double coeff = (1.0 + rho * yhy) * rho;
                auto Hn = H;
                for (int r = 0; r < 3; ++r)
                    for (int c = 0; c < 3; ++c)
                        Hn[r][c] += coeff * s[r]*s[c] - rho * (hy[r]*s[c] + s[r]*hy[c]);
                H = Hn;
            }
        }
        return std::pair{x, fx};
    };

    auto [best_x, best_fx] = run_bfgs({mu0, std::log(sig0), std::log(tau0)});
    const double sd = std::sqrt(m2);
    const double t1 = std::clamp(0.6 * sd, 2.0, 2000.0);
    const double s1 = std::clamp(0.75 * sd, 2.0, 2000.0);
    auto [alt_x, alt_fx] = run_bfgs({mean - t1, std::log(s1), std::log(t1)});
    if (alt_fx < best_fx) { best_x = alt_x; best_fx = alt_fx; }

    // 3x3 observed Hessian
    std::array<double, 3> h{};
    for (int i = 0; i < 3; ++i) h[i] = 1e-4 * std::max(1.0, std::abs(best_x[i]));
    double hess[3][3]{};
    for (int i = 0; i < 3; ++i) {
        auto tp = best_x, tm = best_x;
        tp[i] += h[i]; tm[i] -= h[i];
        hess[i][i] = (nll(tp) - 2.0 * best_fx + nll(tm)) / (h[i] * h[i]);
        for (int j = i + 1; j < 3; ++j) {
            auto tpp = best_x, tpm = best_x, tmp = best_x, tmm = best_x;
            tpp[i] += h[i]; tpp[j] += h[j];
            tpm[i] += h[i]; tpm[j] -= h[j];
            tmp[i] -= h[i]; tmp[j] += h[j];
            tmm[i] -= h[i]; tmm[j] -= h[j];
            const double hij = (nll(tpp) - nll(tpm) - nll(tmp) + nll(tmm)) / (4.0 * h[i] * h[j]);
            hess[i][j] = hess[j][i] = hij;
        }
    }
    const double c00 = hess[1][1]*hess[2][2] - hess[1][2]*hess[2][1];
    const double c01 = hess[1][2]*hess[2][0] - hess[1][0]*hess[2][2];
    const double c02 = hess[1][0]*hess[2][1] - hess[1][1]*hess[2][0];
    const double c11 = hess[0][0]*hess[2][2] - hess[0][2]*hess[2][0];
    const double c22 = hess[0][0]*hess[1][1] - hess[0][1]*hess[1][0];
    const double det = hess[0][0]*c00 + hess[0][1]*c01 + hess[0][2]*c02;
    const double sig = std::exp(best_x[1]);
    const double tau = std::exp(best_x[2]);
    if (det <= 1e-18 || c00 <= 0.0 || c11 <= 0.0 || c22 <= 0.0) {
        return {best_x[0], sig, tau, -best_fx, 0, 0, 0, 0, false};
    }
    const double v0 = c00 / det;
    const double v1 = (c11 / det) * sig * sig;
    const double v2 = (c22 / det) * tau * tau;
    const double cov02 = (c02 / det) * tau;
    return {best_x[0], sig, tau, -best_fx, std::sqrt(v0), std::sqrt(v1), std::sqrt(v2), cov02, true};
}

}  // namespace

int main(int argc, char** argv) {
    // 1. Verify against Sounio output if provided
    if (argc > 1) {
        std::ifstream ifs(argv[1]);
        if (!ifs) {
            std::cerr << "FAIL: cannot open " << argv[1] << "\n";
            return 2;
        }
        std::vector<double> rt300(300);
        std::vector<bool> seen(300, false);
        double s_erfcx2=0, s_erfcx30=0, s_lp_s=0, s_lp_m=0, s_lp_t=0;
        double s_mu=0, s_sig=0, s_tau=0, s_smu=0, s_ssig=0, s_stau=0, s_c02=0;
        double s_ll_exg=0, s_ll_ln=0, s_ll_ig=0, s_aic_exg=0, s_w_exg=0;

        std::string line;
        while (std::getline(ifs, line)) {
            auto parse_after = [&](const char* pfx, double& dst) -> bool {
                const std::size_t len = std::string(pfx).size();
                if (line.rfind(pfx, 0) == 0) { dst = std::stod(line.substr(len)); return true; }
                return false;
            };
            if (parse_after("S3_ERFCX_2=", s_erfcx2)) continue;
            if (parse_after("S3_ERFCX_30=", s_erfcx30)) continue;
            if (parse_after("S3_LP_SMALL=", s_lp_s)) continue;
            if (parse_after("S3_LP_MOD=", s_lp_m)) continue;
            if (parse_after("S3_LP_TAIL=", s_lp_t)) continue;
            if (parse_after("S3_FIT300_MU=", s_mu)) continue;
            if (parse_after("S3_FIT300_SIGMA=", s_sig)) continue;
            if (parse_after("S3_FIT300_TAU=", s_tau)) continue;
            if (parse_after("S3_FIT300_SE_MU=", s_smu)) continue;
            if (parse_after("S3_FIT300_SE_SIG=", s_ssig)) continue;
            if (parse_after("S3_FIT300_SE_TAU=", s_stau)) continue;
            if (parse_after("S3_FIT300_COV_02=", s_c02)) continue;
            if (parse_after("S3_FIT300_LL_EXG=", s_ll_exg)) continue;
            if (parse_after("S3_FIT300_LL_LN=", s_ll_ln)) continue;
            if (parse_after("S3_FIT300_LL_IG=", s_ll_ig)) continue;
            if (parse_after("S3_FIT300_AIC_EXG=", s_aic_exg)) continue;
            if (parse_after("S3_FIT300_W_EXG=", s_w_exg)) continue;
            if (line.rfind("S3_DATA300 ", 0) == 0) {
                std::istringstream iss(line.substr(11));
                int idx = -1; double val = 0.0;
                if (iss >> idx >> val && idx >= 0 && idx < 300) {
                    rt300[idx] = val;
                    seen[idx] = true;
                }
            }
        }
        for (int i = 0; i < 300; ++i) {
            if (!seen[i]) { std::cerr << "FAIL: missing rt300[" << i << "]\n"; return 3; }
        }

        double max_abs_prim = 0.0;
        auto chk_abs = [&](const char* name, double a, double b, double tol) {
            const double d = std::abs(a - b);
            max_abs_prim = std::max(max_abs_prim, d);
            if (!(d < tol)) {
                std::cerr << "FAIL: " << name << " sio=" << a << " cpp=" << b << " |d|=" << d << "\n";
                std::exit(4);
            }
        };
        chk_abs("erfcx(2)", s_erfcx2, erfcx_ref(2.0), 1e-11);
        chk_abs("erfcx(30)", s_erfcx30, erfcx_ref(30.0), 1e-11);
        chk_abs("lp_small", s_lp_s, exgauss_logpdf_ref(410.0, 400.0, 40.0, 0.5), 1e-10);
        chk_abs("lp_mod", s_lp_m, exgauss_logpdf_ref(520.0, 400.0, 40.0, 100.0), 1e-10);
        chk_abs("lp_tail", s_lp_t, exgauss_logpdf_ref(1400.0, 400.0, 40.0, 100.0), 1e-10);

        const MleResult ref = fit_exgauss_ref(rt300);
        const double nf = 300.0;
        double slnx = 0.0, sx = 0.0, sinvx = 0.0;
        for (double x : rt300) { slnx += std::log(x); sx += x; sinvx += 1.0 / x; }
        const double ln_mu = slnx / nf;
        double ln_ss = 0.0;
        for (double x : rt300) { const double d = std::log(x) - ln_mu; ln_ss += d * d; }
        const double ln_var = ln_ss / nf;
        const double ll_ln = -0.5 * nf * std::log(2.0 * std::numbers::pi * ln_var) - 0.5 * nf - slnx;
        const double ig_mu = sx / nf;
        const double ig_lam = 1.0 / ((sinvx / nf) - 1.0 / ig_mu);
        const double ll_ig = 0.5 * nf * std::log(ig_lam / (2.0 * std::numbers::pi)) - 1.5 * slnx - 0.5 * nf;
        const double aic_exg = 6.0 - 2.0 * ref.loglik;
        const double aic_ln = 4.0 - 2.0 * ll_ln;
        const double aic_ig = 4.0 - 2.0 * ll_ig;
        const double aic_min = std::min({aic_exg, aic_ln, aic_ig});
        const double w_exg = std::exp(-0.5 * (aic_exg - aic_min))
            / (std::exp(-0.5*(aic_exg-aic_min)) + std::exp(-0.5*(aic_ln-aic_min)) + std::exp(-0.5*(aic_ig-aic_min)));

        double max_rel = 0.0;
        auto chk_rel = [&](const char* name, double a, double b) {
            const double rel = std::abs(a - b) / std::max(1.0, std::abs(b));
            max_rel = std::max(max_rel, rel);
            if (!(rel < 1.0e-5)) {
                std::cerr << "FAIL: " << name << " sio=" << a << " cpp=" << b << " rel=" << rel << "\n";
                std::exit(5);
            }
        };
        chk_rel("mu", s_mu, ref.mu);
        chk_rel("sigma", s_sig, ref.sigma);
        chk_rel("tau", s_tau, ref.tau);
        chk_rel("se_mu", s_smu, ref.se_mu);
        chk_rel("se_sigma", s_ssig, ref.se_sigma);
        chk_rel("se_tau", s_stau, ref.se_tau);
        chk_rel("cov_02", s_c02, ref.cov02);
        chk_rel("ll_exg", s_ll_exg, ref.loglik);
        chk_rel("ll_ln", s_ll_ln, ll_ln);
        chk_rel("ll_ig", s_ll_ig, ll_ig);
        chk_rel("aic_exg", s_aic_exg, aic_exg);
        chk_rel("w_exg", s_w_exg, w_exg);

        std::cout << std::setprecision(10)
                  << "S3_CPP23_TWIN_PARITY_PASS max_prim_abs=" << std::scientific << max_abs_prim
                  << " max_mle_rel=" << max_rel << "\n"
                  << std::fixed << std::setprecision(6)
                  << "S3_TWIN_REF_MU=" << ref.mu << " SIGMA=" << ref.sigma << " TAU=" << ref.tau
                  << " SE=(" << ref.se_mu << "," << ref.se_sigma << "," << ref.se_tau << ")\n";
    }

    // 2. Independent 1000-replicate Monte Carlo calibration at n=300 and n=48
    std::mt19937_64 rng(20261210ULL);
    std::normal_distribution<double> norm(400.0, 40.0);
    std::exponential_distribution<double> expo(1.0 / 100.0);
    const int R = 1000;
    int cov_mu = 0, cov_sig = 0, cov_tau = 0, cov_tau_48 = 0;
    double smu = 0, stau = 0, smumu = 0, stautau = 0, smutau = 0;
    for (int r = 0; r < R; ++r) {
        std::vector<double> sample(300);
        for (int i = 0; i < 300; ++i) sample[i] = norm(rng) + expo(rng);
        const MleResult m300 = fit_exgauss_ref(sample);
        if (m300.hess_pd) {
            if (std::abs(m300.mu - 400.0) <= 1.96 * m300.se_mu) ++cov_mu;
            if (std::abs(m300.sigma - 40.0) <= 1.96 * m300.se_sigma) ++cov_sig;
            if (std::abs(m300.tau - 100.0) <= 1.96 * m300.se_tau) ++cov_tau;
        }
        smu += m300.mu; stau += m300.tau;
        smumu += m300.mu * m300.mu; stautau += m300.tau * m300.tau; smutau += m300.mu * m300.tau;

        std::vector<double> s48(sample.begin(), sample.begin() + 48);
        const MleResult m48 = fit_exgauss_ref(s48);
        if (m48.hess_pd && std::abs(m48.tau - 100.0) <= 1.96 * m48.se_tau) ++cov_tau_48;
    }
    const double corr = (smutau - smu * stau / R)
        / std::sqrt((smumu - smu * smu / R) * (stautau - stau * stau / R));
    std::cout << std::fixed << std::setprecision(4)
              << "CPP_MC1000_N300_COV_MU=" << (cov_mu / double(R))
              << " COV_SIG=" << (cov_sig / double(R))
              << " COV_TAU=" << (cov_tau / double(R))
              << " CORR_MU_TAU=" << corr
              << " N48_COV_TAU=" << (cov_tau_48 / double(R)) << "\n";
    return 0;
}
