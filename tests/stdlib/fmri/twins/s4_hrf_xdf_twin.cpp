// Independent C++23 reference twin for ADR-036 Station S4:
// - SPM12 canonical HRF [6, 16, 1, 1, 6, 0, 32] (microtime = 16)
// - Causal boxcar convolution + rectified task weights
// - CONN task-weighted bivariate Pearson r_w, regression beta_w, Fisher-z
// - Bartlett (1935) & Afyouni et al. (2019) xDF effective degrees of freedom
// Compiled with: g++ -std=c++23 -O2 -Wall -Wextra -Werror
// Pass Sounio stdout log as argv[1] to verify |delta| < 1e-12 across all outputs.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numbers>
#include <sstream>
#include <string>
#include <vector>

namespace {

struct SpmHrfParams {
    double p1 = 6.0;
    double p2 = 16.0;
    double p3 = 1.0;
    double p4 = 1.0;
    double p5 = 6.0;
    double p6 = 0.0;
    double p7 = 32.0;
};

double gamma_pdf(double t, double shape, double scale) {
    if (t <= 0.0) return 0.0;
    const double lp = (shape - 1.0) * std::log(t) - t / scale - std::lgamma(shape) - shape * std::log(scale);
    return (lp < -745.0) ? 0.0 : std::exp(lp);
}

std::vector<double> spm_hrf_ref(double dt, const SpmHrfParams& p) {
    const int n = static_cast<int>(std::floor(p.p7 / dt)) + 1;
    std::vector<double> h(n, 0.0);
    double sum = 0.0;
    for (int k = 0; k < n; ++k) {
        const double t = static_cast<double>(k) * dt - p.p6;
        if (t > 0.0) {
            h[k] = gamma_pdf(t, p.p1 / p.p3, p.p3) - gamma_pdf(t, p.p2 / p.p4, p.p4) / p.p5;
            sum += h[k];
        }
    }
    for (double& v : h) v /= sum;
    return h;
}

std::vector<double> compute_boxcar_hrf_weights_ref(
    int n_tr, double tr, int microtime,
    const std::vector<double>& onsets, const std::vector<double>& durations,
    const SpmHrfParams& p
) {
    const int n_micro = n_tr * microtime;
    const double dt = tr / static_cast<double>(microtime);
    const std::vector<double> hrf = spm_hrf_ref(dt, p);
    const int n_hrf = static_cast<int>(hrf.size());

    std::vector<double> boxcar(n_micro, 0.0);
    for (std::size_t ev = 0; ev < onsets.size(); ++ev) {
        const double ons = onsets[ev];
        const double dur = std::max(durations[ev], dt);
        const double end_s = ons + dur;
        for (int m = 0; m < n_micro; ++m) {
            const double tm = static_cast<double>(m) * dt;
            if (tm >= ons && tm < end_s) boxcar[m] = 1.0;
        }
    }

    std::vector<double> conv(n_micro, 0.0);
    for (int m = 0; m < n_micro; ++m) {
        const int j_max = std::min(m, n_hrf - 1);
        double acc = 0.0;
        for (int j = 0; j <= j_max; ++j) {
            acc += boxcar[m - j] * hrf[j];
        }
        conv[m] = acc;
    }

    std::vector<double> out(n_tr, 0.0);
    for (int t = 0; t < n_tr; ++t) {
        out[t] = std::max(0.0, conv[t * microtime]);
    }
    return out;
}

double fisher_z_ref(double r) {
    const double rc = std::clamp(r, -0.999999, 0.999999);
    return 0.5 * std::log((1.0 + rc) / (1.0 - rc));
}

double bartlett_neff_ref(const std::vector<double>& x, const std::vector<double>& y, int max_lag = 0) {
    const int n = static_cast<int>(x.size());
    const double nf = static_cast<double>(n);
    double sx = 0.0, sy = 0.0;
    for (int i = 0; i < n; ++i) { sx += x[i]; sy += y[i]; }
    const double mx = sx / nf, my = sy / nf;
    std::vector<double> xc(n), yc(n);
    double vx = 0.0, vy = 0.0;
    for (int i = 0; i < n; ++i) {
        xc[i] = x[i] - mx;
        yc[i] = y[i] - my;
        vx += xc[i] * xc[i];
        vy += yc[i] * yc[i];
    }
    vx /= nf; vy /= nf;
    if (vx <= 1e-30 || vy <= 1e-30) return nf;

    const int m = std::clamp(max_lag <= 0 ? (n / 4) : max_lag, 1, n - 2);
    const double mf = static_cast<double>(m);
    double sum_acf = 0.0;
    for (int k = 1; k <= m; ++k) {
        const double wk = 0.5 * (1.0 + std::cos(std::numbers::pi * static_cast<double>(k) / mf));
        double cxx = 0.0, cyy = 0.0;
        const int limit = n - k;
        for (int t = 0; t < limit; ++t) {
            cxx += xc[t] * xc[t + k];
            cyy += yc[t] * yc[t + k];
        }
        const double dk = static_cast<double>(limit);
        const double rx = cxx / (dk * vx);
        const double ry = cyy / (dk * vy);
        sum_acf += 2.0 * wk * rx * ry;
    }
    const double denom = std::max(0.25, 1.0 + sum_acf);
    return std::clamp(nf / denom, 4.0, nf);
}

double xdf_neff_ref(const std::vector<double>& x, const std::vector<double>& y, int max_lag = 0) {
    const int n = static_cast<int>(x.size());
    const double nf = static_cast<double>(n);
    double sx = 0.0, sy = 0.0;
    for (int i = 0; i < n; ++i) { sx += x[i]; sy += y[i]; }
    const double mx = sx / nf, my = sy / nf;
    std::vector<double> xc(n), yc(n);
    double vx = 0.0, vy = 0.0, cxy = 0.0;
    for (int i = 0; i < n; ++i) {
        xc[i] = x[i] - mx;
        yc[i] = y[i] - my;
        vx += xc[i] * xc[i];
        vy += yc[i] * yc[i];
        cxy += xc[i] * yc[i];
    }
    vx /= nf; vy /= nf; cxy /= nf;
    if (vx <= 1e-30 || vy <= 1e-30) return nf;
    const double sxy = std::sqrt(vx * vy);
    const double r = std::clamp(cxy / sxy, -1.0, 1.0);
    const double one_m_r2_sq = (1.0 - r * r) * (1.0 - r * r);
    if (one_m_r2_sq <= 1e-12) return bartlett_neff_ref(x, y, max_lag);

    const int m = std::clamp(max_lag <= 0 ? (n / 4) : max_lag, 1, n - 2);
    const double mf = static_cast<double>(m);
    double s_xdf = one_m_r2_sq;
    const double r2 = r * r;
    for (int k = 1; k <= m; ++k) {
        const double wk = 0.5 * (1.0 + std::cos(std::numbers::pi * static_cast<double>(k) / mf));
        double cxx = 0.0, cyy = 0.0, cxyp = 0.0, cxym = 0.0;
        const int limit = n - k;
        for (int t = 0; t < limit; ++t) {
            cxx += xc[t] * xc[t + k];
            cyy += yc[t] * yc[t + k];
            cxyp += xc[t] * yc[t + k];
            cxym += yc[t] * xc[t + k];
        }
        const double dk = static_cast<double>(limit);
        const double rx = cxx / (dk * vx);
        const double ry = cyy / (dk * vy);
        const double rxyp = cxyp / (dk * sxy);
        const double rxym = cxym / (dk * sxy);
        const double tp = rx * ry + rxyp * rxym - 2.0 * r * (rx * rxyp + ry * rxym) + r2 * (0.5 * rx * rx + 0.5 * ry * ry + rxyp * rxyp);
        const double tm = rx * ry + rxym * rxyp - 2.0 * r * (rx * rxym + ry * rxyp) + r2 * (0.5 * rx * rx + 0.5 * ry * ry + rxym * rxym);
        s_xdf += wk * (tp + tm);
    }
    const double var_r = std::max(1e-12, s_xdf / nf);
    return std::clamp(one_m_r2_sq / var_r, 4.0, nf);
}

struct ConnRes {
    double r_w, beta_w, z_w, neff_b, neff_x, se_b, se_x, se_naive;
};

ConnRes conn_weighted_fc_ref(const std::vector<double>& x, const std::vector<double>& y, const std::vector<double>& w) {
    const int n = static_cast<int>(x.size());
    double sw = 0.0, swx = 0.0, swy = 0.0;
    for (int t = 0; t < n; ++t) {
        const double wt = std::max(0.0, w[t]);
        sw += wt;
        swx += wt * x[t];
        swy += wt * y[t];
    }
    const double mx = swx / sw, my = swy / sw;
    double sxx = 0.0, syy = 0.0, sxy = 0.0;
    std::vector<double> wx(n), wy(n);
    for (int t = 0; t < n; ++t) {
        const double wt = std::max(0.0, w[t]);
        const double dx = x[t] - mx, dy = y[t] - my;
        sxx += wt * dx * dx;
        syy += wt * dy * dy;
        sxy += wt * dx * dy;
        wx[t] = std::sqrt(wt) * dx;
        wy[t] = std::sqrt(wt) * dy;
    }
    const double r_w = std::clamp(sxy / (std::sqrt(sxx) * std::sqrt(syy)), -1.0, 1.0);
    const double beta_w = sxy / sxx;
    const double z_w = fisher_z_ref(r_w);
    const double nb = bartlett_neff_ref(wx, wy, 0);
    const double nx = xdf_neff_ref(wx, wy, 0);
    return ConnRes{
        r_w, beta_w, z_w, nb, nx,
        1.0 / std::sqrt(std::max(1.0, nb - 3.0)),
        1.0 / std::sqrt(std::max(1.0, nx - 3.0)),
        1.0 / std::sqrt(std::max(1.0, static_cast<double>(n - 3)))
    };
}

int64_t xs_next(int64_t& state) {
    uint64_t x = static_cast<uint64_t>(state);
    x ^= (x << 13);
    x ^= static_cast<uint64_t>(static_cast<int64_t>(x) >> 7);
    x ^= (x << 17);
    state = static_cast<int64_t>(x);
    return state;
}

double rng_u01(int64_t& state) {
    const int64_t raw = xs_next(state);
    const int64_t masked = raw & 9007199254740991LL;
    double u = (static_cast<double>(masked) + 0.5) / 9007199254740992.0;
    return std::clamp(u, 1e-15, 1.0 - 1e-15);
}

double rng_norm(int64_t& state) {
    const double u1 = rng_u01(state);
    const double u2 = rng_u01(state);
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * std::numbers::pi * u2);
}

}  // namespace

int main(int argc, char** argv) {
    const SpmHrfParams p;
    const auto h01 = spm_hrf_ref(0.1, p);
    const int peak_k = static_cast<int>(std::max_element(h01.begin(), h01.end()) - h01.begin());
    const double peak_t = peak_k * 0.1;

    const auto h125 = spm_hrf_ref(0.125, p);

    std::vector<double> onsets(12), durs(12, 2.0);
    for (int ev = 0; ev < 12; ++ev) onsets[ev] = 4.0 + 24.0 * ev;
    const auto w = compute_boxcar_hrf_weights_ref(146, 2.0, 16, onsets, durs, p);

    std::vector<double> x_sig(146), y_sig(146);
    for (int t = 0; t < 146; ++t) {
        const double tf = static_cast<double>(t);
        x_sig[t] = 1000.0 + 2.5 * std::sin(0.21 * tf) + 0.8 * std::cos(0.37 * tf);
        y_sig[t] = 2500.0 + 1.9 * std::sin(0.21 * tf) - 0.6 * std::cos(0.53 * tf) + 0.4 * w[t] * 10.0;
    }
    const auto fc = conn_weighted_fc_ref(x_sig, y_sig, w);

    int64_t seed_d = 123456789LL;
    const double innov = std::sqrt(0.75);
    std::vector<double> ax(180), ay(180);
    ax[0] = rng_norm(seed_d);
    ay[0] = 0.5 * ax[0] + std::sqrt(0.75) * rng_norm(seed_d);
    for (int t = 1; t < 180; ++t) {
        const double ex = innov * rng_norm(seed_d);
        const double ez = innov * rng_norm(seed_d);
        const double ey = 0.5 * ex + std::sqrt(0.75) * ez;
        ax[t] = 0.5 * ax[t - 1] + ex;
        ay[t] = 0.5 * ay[t - 1] + ey;
    }
    const double d_nb = bartlett_neff_ref(ax, ay, 0);
    const double d_nx = xdf_neff_ref(ax, ay, 0);

    std::cout << std::setprecision(16)
              << "CPP_S4_PEAK=" << peak_t << "\n"
              << "CPP_S4_RW=" << fc.r_w << "\n"
              << "CPP_S4_BETA_W=" << fc.beta_w << "\n"
              << "CPP_S4_NEFF_B=" << fc.neff_b << "\n"
              << "CPP_S4_NEFF_X=" << fc.neff_x << "\n"
              << "CPP_S4_DIRECT_NB=" << d_nb << "\n"
              << "CPP_S4_DIRECT_NX=" << d_nx << "\n";

    if (argc > 1) {
        std::ifstream ifs(argv[1]);
        if (!ifs) {
            std::cerr << "FAIL: cannot open Sounio output: " << argv[1] << "\n";
            return 2;
        }
        std::vector<double> sio_h125(h125.size(), 0.0), sio_w(146, 0.0);
        std::vector<bool> seen_h(h125.size(), false), seen_w(146, false);
        double sio_peak = 0, sio_rw = 0, sio_bw = 0, sio_zw = 0, sio_nb = 0, sio_nx = 0, sio_seb = 0, sio_sex = 0, sio_sen = 0, sio_dnb = 0, sio_dnx = 0;
        int seen_scalars = 0;
        std::string line;
        while (std::getline(ifs, line)) {
            if (line.rfind("S4_HRF_125 ", 0) == 0) {
                std::istringstream iss(line.substr(11));
                int idx = -1; double val = 0.0;
                if (iss >> idx >> val && idx >= 0 && idx < static_cast<int>(h125.size())) {
                    sio_h125[idx] = val; seen_h[idx] = true;
                }
            } else if (line.rfind("S4_WEIGHT ", 0) == 0) {
                std::istringstream iss(line.substr(10));
                int idx = -1; double val = 0.0;
                if (iss >> idx >> val && idx >= 0 && idx < 146) {
                    sio_w[idx] = val; seen_w[idx] = true;
                }
            } else if (line.rfind("S4_HRF_01_PEAK_SEC=", 0) == 0) { sio_peak = std::stod(line.substr(19)); seen_scalars |= 1; }
            else if (line.rfind("S4_CONN_RW=", 0) == 0) { sio_rw = std::stod(line.substr(11)); seen_scalars |= 2; }
            else if (line.rfind("S4_CONN_BETA_W=", 0) == 0) { sio_bw = std::stod(line.substr(15)); seen_scalars |= 4; }
            else if (line.rfind("S4_CONN_ZW=", 0) == 0) { sio_zw = std::stod(line.substr(11)); seen_scalars |= 8; }
            else if (line.rfind("S4_CONN_NEFF_B=", 0) == 0) { sio_nb = std::stod(line.substr(15)); seen_scalars |= 16; }
            else if (line.rfind("S4_CONN_NEFF_X=", 0) == 0) { sio_nx = std::stod(line.substr(15)); seen_scalars |= 32; }
            else if (line.rfind("S4_CONN_SE_B=", 0) == 0) { sio_seb = std::stod(line.substr(13)); seen_scalars |= 64; }
            else if (line.rfind("S4_CONN_SE_X=", 0) == 0) { sio_sex = std::stod(line.substr(13)); seen_scalars |= 128; }
            else if (line.rfind("S4_CONN_SE_NAIVE=", 0) == 0) { sio_sen = std::stod(line.substr(17)); seen_scalars |= 256; }
            else if (line.rfind("S4_DIRECT_NEFF_B=", 0) == 0) { sio_dnb = std::stod(line.substr(17)); seen_scalars |= 512; }
            else if (line.rfind("S4_DIRECT_NEFF_X=", 0) == 0) { sio_dnx = std::stod(line.substr(17)); seen_scalars |= 1024; }
        }
        if (seen_scalars != 2047) {
            std::cerr << "FAIL: missing scalar outputs mask=" << seen_scalars << "\n";
            return 3;
        }
        double max_delta = 0.0;
        auto chk = [&](const char* name, double a, double b) {
            const double d = std::abs(a - b);
            max_delta = std::max(max_delta, d);
            if (!(d < 1.0e-12)) {
                std::cerr << "FAIL: " << name << " |delta|=" << d << " >= 1e-12 (sio=" << a << " cpp=" << b << ")\n";
                std::exit(4);
            }
        };
        chk("peak_t", sio_peak, peak_t);
        chk("conn_rw", sio_rw, fc.r_w);
        chk("conn_beta_w", sio_bw, fc.beta_w);
        chk("conn_zw", sio_zw, fc.z_w);
        chk("conn_neff_b", sio_nb, fc.neff_b);
        chk("conn_neff_x", sio_nx, fc.neff_x);
        chk("conn_se_b", sio_seb, fc.se_b);
        chk("conn_se_x", sio_sex, fc.se_x);
        chk("conn_se_naive", sio_sen, fc.se_naive);
        chk("direct_neff_b", sio_dnb, d_nb);
        chk("direct_neff_x", sio_dnx, d_nx);
        for (std::size_t k = 0; k < h125.size(); ++k) {
            if (!seen_h[k]) { std::cerr << "FAIL: missing S4_HRF_125 " << k << "\n"; return 5; }
            chk("hrf_125", sio_h125[k], h125[k]);
        }
        for (int t = 0; t < 146; ++t) {
            if (!seen_w[t]) { std::cerr << "FAIL: missing S4_WEIGHT " << t << "\n"; return 6; }
            chk("weight", sio_w[t], w[t]);
        }
        std::cout << "S4_CPP23_TWIN_PARITY_PASS max_abs_delta=" << std::scientific << std::setprecision(3) << max_delta << "\n";
    }
    return 0;
}
