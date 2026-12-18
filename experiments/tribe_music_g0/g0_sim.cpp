// experiments/tribe_music_g0/g0_sim.cpp
// Station G0: Independent C++23 twin of g0_sim.sio (TRIBE music demo).
// Same mathematical specification, xoshiro256** PRNG, seed derivation,
// and exact summation order for <= 1e-9 relative agreement verification.

#include <algorithm>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string_view>
#include <vector>

namespace {

constexpr uint64_t kSm64Gamma = 0x9e3779b97f4a7c15ULL;
constexpr uint64_t kSm64Mul1  = 0xbf58476d1ce4e5b9ULL;
constexpr uint64_t kSm64Mul2  = 0x94d049bb133111ebULL;
constexpr uint64_t kDomainSep = 0x4730545249424530ULL; // "G0TRIBE0"
constexpr uint64_t kDomainSepV3 = 0x4730545249424533ULL;
bool g_v3 = false;

uint64_t splitmix64_mix(uint64_t x) {
    x += kSm64Gamma;
    x = (x ^ (x >> 30)) * kSm64Mul1;
    x = (x ^ (x >> 27)) * kSm64Mul2;
    return x ^ (x >> 31);
}

uint64_t seed_hash(uint64_t cell_id, uint64_t rep_id) {
    uint64_t h0 = splitmix64_mix((g_v3 ? kDomainSepV3 : kDomainSep) ^ (cell_id * kSm64Gamma));
    return splitmix64_mix(h0 ^ rep_id);
}

struct Rng {
    uint64_t s0, s1, s2, s3;
    bool has_spare = false;
    double spare = 0.0;

    explicit Rng(uint64_t seed) {
        uint64_t st = seed;
        auto next_sm = [&]() -> uint64_t {
            st += kSm64Gamma;
            uint64_t z = (st ^ (st >> 30)) * kSm64Mul1;
            z = (z ^ (z >> 27)) * kSm64Mul2;
            return z ^ (z >> 31);
        };
        s0 = next_sm();
        s1 = next_sm();
        s2 = next_sm();
        s3 = next_sm();
    }

    uint64_t next_u64() {
        const uint64_t result = std::rotl(s1 * 5ULL, 7) * 9ULL;
        const uint64_t t = s1 << 17;
        s2 ^= s0;
        s3 ^= s1;
        s1 ^= s2;
        s0 ^= s3;
        s2 ^= t;
        s3 = std::rotl(s3, 45);
        return result;
    }

    double uniform() {
        return static_cast<double>(next_u64() >> 11) * 1.1102230246251565e-16;
    }

    double normal() {
        if (has_spare) {
            has_spare = false;
            return spare;
        }
        double u = 0.0, v = 0.0, s = 0.0;
        while (s <= 0.0 || s >= 1.0) {
            u = 2.0 * uniform() - 1.0;
            v = 2.0 * uniform() - 1.0;
            s = u * u + v * v;
        }
        const double mul = std::sqrt((-2.0 * std::log(s)) / s);
        spare = v * mul;
        has_spare = true;
        return u * mul;
    }
};

struct CellParams {
    int64_t cell_id;
    int64_t p_parcels;
    double r_tribe;
    double a_i;
    double r_ratio;
    double rho;
};

CellParams get_cell_params(int64_t cell_id) {
    if (cell_id == 54) {
        return CellParams{54, 200, 0.3, 0.5, 1.0, 0.3};
    }
    const int64_t irho = cell_id / 27;
    const int64_t rem1 = cell_id % 27;
    const int64_t ir   = rem1 / 9;
    const int64_t rem2 = rem1 % 9;
    const int64_t ia   = rem2 / 3;
    const int64_t i_r  = rem2 % 3;

    constexpr double kR[3]     = {0.1, 0.3, 0.5};
    constexpr double kAi[3]    = {0.0, 0.5, 1.0};
    constexpr double kRatio[3] = {0.5, 1.0, 2.0};
    constexpr double kRho[2]   = {0.3, 0.6};

    return CellParams{cell_id, 100, kR[ir], kAi[ia], kRatio[i_r], kRho[irho]};
}

int64_t parcel_network(int64_t p, int64_t n_parcels) {
    const int64_t base = n_parcels / 7;
    const int64_t rem  = n_parcels % 7;
    int64_t start = 0;
    for (int64_t k = 0; k < 7; ++k) {
        const int64_t sz = base + (k < rem ? 1 : 0);
        if (p < start + sz) return k;
        start += sz;
    }
    return 6;
}

double pow_int(double x, int64_t e) {
    double acc = 1.0;
    for (int64_t i = 0; i < e; ++i) acc *= x;
    return acc;
}

std::vector<double> build_hrf() {
    std::vector<double> h(32, 0.0);
    double ss = 0.0;
    for (int64_t t = 1; t < 32; ++t) {
        const double tf = static_cast<double>(t);
        const double et = std::exp(-tf);
        const double g1 = pow_int(tf, 5) * et / 120.0;
        const double g2 = pow_int(tf, 15) * et / 1307674368000.0;
        h[t] = g1 - g2 / 6.0;
        ss += h[t] * h[t];
    }
    const double inv = 1.0 / std::sqrt(ss);
    for (int64_t t = 0; t < 32; ++t) h[t] *= inv;
    return h;
}

void gen_evoked_series(
    Rng& rng,
    int64_t n_parcels,
    const std::vector<double>& hrf,
    std::vector<double>& out_buf)
{
    std::vector<double> W(static_cast<size_t>(n_parcels * 7));
    for (int64_t p = 0; p < n_parcels; ++p) {
        double row_ss = 0.0;
        for (int64_t k = 0; k < 7; ++k) {
            const double wv = rng.normal();
            W[p * 7 + k] = wv;
            row_ss += wv * wv;
        }
        const double inv_row = 1.0 / std::sqrt(row_ss);
        for (int64_t k = 0; k < 7; ++k) W[p * 7 + k] *= inv_row;
    }

    constexpr double phi_e = 0.5;
    const double phi_e_scale = std::sqrt(1.0 - phi_e * phi_e);
    std::vector<double> ar(47);
    std::vector<double> f_clip(7 * 15);
    std::vector<double> u_clip(static_cast<size_t>(n_parcels * 15));

    for (int64_t run = 0; run < 6; ++run) {
        for (int64_t clip = 0; clip < 10; ++clip) {
            for (int64_t k = 0; k < 7; ++k) {
                ar[0] = rng.normal();
                for (int64_t m = 1; m < 47; ++m) {
                    ar[m] = phi_e * ar[m - 1] + phi_e_scale * rng.normal();
                }
                for (int64_t dt = 0; dt < 15; ++dt) {
                    double conv = 0.0;
                    for (int64_t l = 0; l < 32; ++l) {
                        conv += hrf[l] * ar[31 + dt - l];
                    }
                    f_clip[k * 15 + dt] = conv;
                }
            }
            for (int64_t p = 0; p < n_parcels; ++p) {
                ar[0] = rng.normal();
                for (int64_t m = 1; m < 47; ++m) {
                    ar[m] = phi_e * ar[m - 1] + phi_e_scale * rng.normal();
                }
                for (int64_t dt = 0; dt < 15; ++dt) {
                    double conv = 0.0;
                    for (int64_t l = 0; l < 32; ++l) {
                        conv += hrf[l] * ar[31 + dt - l];
                    }
                    u_clip[p * 15 + dt] = conv;
                }
            }
            const int64_t t_off = run * 150 + clip * 15;
            for (int64_t p = 0; p < n_parcels; ++p) {
                const int64_t obase = p * 900 + t_off;
                const int64_t wbase = p * 7;
                const int64_t ubase = p * 15;
                for (int64_t dt = 0; dt < 15; ++dt) {
                    double val = 0.0;
                    for (int64_t kk = 0; kk < 7; ++kk) {
                        val += W[wbase + kk] * f_clip[kk * 15 + dt];
                    }
                    val += 0.5 * u_clip[ubase + dt];
                    out_buf[obase + dt] = val;
                }
            }
        }
    }

    for (int64_t p = 0; p < n_parcels; ++p) {
        const int64_t base = p * 900;
        double sum = 0.0;
        for (int64_t t = 0; t < 900; ++t) sum += out_buf[base + t];
        const double mean = sum / 900.0;
        double ss = 0.0;
        for (int64_t t = 0; t < 900; ++t) {
            const double d = out_buf[base + t] - mean;
            out_buf[base + t] = d;
            ss += d * d;
        }
        const double sd = std::sqrt(ss / 900.0);
        const double inv_sd = (sd > 1.0e-15) ? (1.0 / sd) : 0.0;
        for (int64_t t = 0; t < 900; ++t) out_buf[base + t] *= inv_sd;
    }
}

void cholesky_lower(const std::vector<double>& A, int64_t n, std::vector<double>& L) {
    // Scaled lower-triangular Cholesky with Kahan summation (matches stdlib/linalg/dynamic_factorize.sio)
    double scale = 0.0;
    for (int64_t i = 0; i < n * n; ++i) {
        scale = std::max(scale, std::abs(A[i]));
    }
    if (scale == 0.0) scale = 1.0;
    std::vector<double> W(static_cast<size_t>(n * n));
    for (int64_t i = 0; i < n * n; ++i) W[i] = A[i] / scale;
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t j = i + 1; j < n; ++j) {
            const double mid = 0.5 * (W[i * n + j] + W[j * n + i]);
            W[i * n + j] = mid;
            W[j * n + i] = mid;
        }
    }
    for (int64_t j = 0; j < n; ++j) {
        double sum = 0.0, corr = 0.0;
        for (int64_t k = 0; k < j; ++k) {
            const double v = W[j * n + k];
            const double term = v * v - corr;
            const double next = sum + term;
            corr = (next - sum) - term;
            sum = next;
        }
        const double diag = W[j * n + j] - sum;
        assert(diag > 0.0);
        const double root = std::sqrt(diag);
        W[j * n + j] = root;
        for (int64_t i = j + 1; i < n; ++i) {
            sum = 0.0; corr = 0.0;
            for (int64_t k = 0; k < j; ++k) {
                const double term = W[i * n + k] * W[j * n + k] - corr;
                const double next = sum + term;
                corr = (next - sum) - term;
                sum = next;
            }
            W[i * n + j] = (W[i * n + j] - sum) / root;
        }
    }
    const double fscale = std::sqrt(scale);
    L.assign(static_cast<size_t>(n * n), 0.0);
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t j = 0; j <= i; ++j) {
            L[i * n + j] = W[i * n + j] * fscale;
        }
    }
}

void compute_fc_half(
    const std::vector<double>& ts,
    std::vector<double>& work_z,
    double* fc_out,
    int64_t n_parcels)
{
    constexpr int64_t t_len = 1800;
    for (int64_t p = 0; p < n_parcels; ++p) {
        const int64_t base = p * t_len;
        double sum = 0.0;
        for (int64_t k = 0; k < t_len; ++k) sum += ts[base + k];
        const double mean = sum / static_cast<double>(t_len);
        double ss = 0.0;
        for (int64_t k = 0; k < t_len; ++k) {
            const double d = ts[base + k] - mean;
            work_z[base + k] = d;
            ss += d * d;
        }
        const double inv = (ss > 1.0e-30) ? (1.0 / std::sqrt(ss)) : 0.0;
        for (int64_t k = 0; k < t_len; ++k) work_z[base + k] *= inv;
    }

    int64_t edge = 0;
    for (int64_t p = 0; p < n_parcels; ++p) {
        const int64_t bp = p * t_len;
        for (int64_t q = p + 1; q < n_parcels; ++q) {
            const int64_t bq = q * t_len;
            double dot = 0.0;
            for (int64_t k = 0; k < t_len; ++k) {
                dot += work_z[bp + k] * work_z[bq + k];
            }
            double rc = dot;
            if (rc > 0.999999999999) rc = 0.999999999999;
            if (rc < -0.999999999999) rc = -0.999999999999;
            fc_out[edge++] = 0.5 * std::log((1.0 + rc) / (1.0 - rc));
        }
    }
}

struct IdiffRes {
    double idiff;
    double diag_mean;
    double offdiag_mean;
};

IdiffRes compute_idiff_subset(
    const std::vector<double>& fc_a,
    const std::vector<double>& fc_b,
    int64_t m_edges,
    const int64_t* edge_idx,
    int64_t n_edges,
    bool use_all,
    std::vector<double>& za,
    std::vector<double>& zb)
{
    for (int64_t s = 0; s < 5; ++s) {
        const int64_t fbase = s * m_edges;
        const int64_t zbase = s * n_edges;
        double sa = 0.0, sb = 0.0;
        for (int64_t i = 0; i < n_edges; ++i) {
            const int64_t e = use_all ? i : edge_idx[i];
            const double va = fc_a[fbase + e];
            const double vb = fc_b[fbase + e];
            za[zbase + i] = va;
            zb[zbase + i] = vb;
            sa += va;
            sb += vb;
        }
        const double ma = sa / static_cast<double>(n_edges);
        const double mb = sb / static_cast<double>(n_edges);
        double ssa = 0.0, ssb = 0.0;
        for (int64_t i = 0; i < n_edges; ++i) {
            const double da = za[zbase + i] - ma;
            const double db = zb[zbase + i] - mb;
            za[zbase + i] = da;
            zb[zbase + i] = db;
            ssa += da * da;
            ssb += db * db;
        }
        const double inva = (ssa > 1.0e-30) ? (1.0 / std::sqrt(ssa)) : 0.0;
        const double invb = (ssb > 1.0e-30) ? (1.0 / std::sqrt(ssb)) : 0.0;
        for (int64_t i = 0; i < n_edges; ++i) {
            za[zbase + i] *= inva;
            zb[zbase + i] *= invb;
        }
    }

    double diag_sum = 0.0, off_sum = 0.0;
    for (int64_t s = 0; s < 5; ++s) {
        const int64_t zba = s * n_edges;
        for (int64_t sp = 0; sp < 5; ++sp) {
            const int64_t zbb = sp * n_edges;
            double dot = 0.0;
            for (int64_t i = 0; i < n_edges; ++i) {
                dot += za[zba + i] * zb[zbb + i];
            }
            if (s == sp) diag_sum += dot;
            else off_sum += dot;
        }
    }
    const double dm = diag_sum / 5.0;
    const double om = off_sum / 20.0;
    return IdiffRes{dm - om, dm, om};
}

IdiffRes evaluate_fc_pair(
    const std::vector<double>& fc_a,
    const std::vector<double>& fc_b,
    int64_t m_edges,
    const std::vector<int64_t>& net_edges,
    const std::vector<int64_t>& net_offsets,
    std::vector<double>& za,
    std::vector<double>& zb,
    double out8[8])
{
    const IdiffRes wb = compute_idiff_subset(fc_a, fc_b, m_edges, nullptr, m_edges, true, za, zb);
    out8[0] = wb.idiff;
    for (int64_t k = 0; k < 7; ++k) {
        const int64_t st = net_offsets[k];
        const int64_t cnt = net_offsets[k + 1] - st;
        const IdiffRes nr = compute_idiff_subset(fc_a, fc_b, m_edges, net_edges.data() + st, cnt, false, za, zb);
        out8[1 + k] = nr.idiff;
    }
    return wb;
}

void crossfit_residualize_subject(
    const double* y_subj,
    std::vector<double>& reg_a,
    std::vector<double>& reg_b,
    std::vector<double>& res_a,
    std::vector<double>& res_b,
    int64_t n_parcels)
{
    constexpr int64_t t_half = 1800;
    for (int64_t p = 0; p < n_parcels; ++p) {
        const int64_t yb_a = p * 3600;
        const int64_t yb_b = p * 3600 + 1800;
        const int64_t rb   = p * 1800;

        double sxa = 0.0, sxb = 0.0, sya = 0.0, syb = 0.0;
        for (int64_t t = 0; t < t_half; ++t) {
            sxa += reg_a[rb + t];
            sxb += reg_b[rb + t];
            sya += y_subj[yb_a + t];
            syb += y_subj[yb_b + t];
        }
        const double mxa = sxa / 1800.0;
        const double mxb = sxb / 1800.0;
        const double mya = sya / 1800.0;
        const double myb = syb / 1800.0;

        double ssxa = 0.0, ssxb = 0.0;
        for (int64_t t = 0; t < t_half; ++t) {
            const double da = reg_a[rb + t] - mxa;
            const double db = reg_b[rb + t] - mxb;
            reg_a[rb + t] = da;
            reg_b[rb + t] = db;
            ssxa += da * da;
            ssxb += db * db;
        }
        const double inv_xa = (ssxa > 1.0e-30) ? (1.0 / std::sqrt(ssxa / 1800.0)) : 0.0;
        const double inv_xb = (ssxb > 1.0e-30) ? (1.0 / std::sqrt(ssxb / 1800.0)) : 0.0;

        double num_a = 0.0, den_a = 0.0, num_b = 0.0, den_b = 0.0;
        for (int64_t t = 0; t < t_half; ++t) {
            const double za = reg_a[rb + t] * inv_xa;
            const double zb = reg_b[rb + t] * inv_xb;
            reg_a[rb + t] = za;
            reg_b[rb + t] = zb;
            num_a += (y_subj[yb_a + t] - mya) * za;
            den_a += za * za;
            num_b += (y_subj[yb_b + t] - myb) * zb;
            den_b += zb * zb;
        }
        const double beta_a = (den_a > 1.0e-30) ? (num_a / den_a) : 0.0;
        const double beta_b = (den_b > 1.0e-30) ? (num_b / den_b) : 0.0;

        for (int64_t t = 0; t < t_half; ++t) {
            res_a[rb + t] = y_subj[yb_a + t] - beta_b * reg_a[rb + t];
            res_b[rb + t] = y_subj[yb_b + t] - beta_a * reg_b[rb + t];
        }
    }
}

// Same cross-fitted leave-one-replicate-out transform, with an arbitrary
// target series.  This is used only by the opt-in v2 truth construction;
// the v1 estimator path above remains unchanged.
void crossfit_residualize_target(
    const double* target_subj,
    std::vector<double>& reg_a,
    std::vector<double>& reg_b,
    std::vector<double>& res_a,
    std::vector<double>& res_b,
    int64_t n_parcels)
{
    constexpr int64_t t_half = 1800;
    for (int64_t p = 0; p < n_parcels; ++p) {
        const int64_t yb_a = p * 3600;
        const int64_t yb_b = p * 3600 + 1800;
        const int64_t rb   = p * 1800;

        double sxa = 0.0, sxb = 0.0, sya = 0.0, syb = 0.0;
        for (int64_t t = 0; t < t_half; ++t) {
            sxa += reg_a[rb + t];
            sxb += reg_b[rb + t];
            sya += target_subj[yb_a + t];
            syb += target_subj[yb_b + t];
        }
        const double mxa = sxa / 1800.0;
        const double mxb = sxb / 1800.0;
        const double mya = sya / 1800.0;
        const double myb = syb / 1800.0;

        double ssxa = 0.0, ssxb = 0.0;
        for (int64_t t = 0; t < t_half; ++t) {
            const double da = reg_a[rb + t] - mxa;
            const double db = reg_b[rb + t] - mxb;
            reg_a[rb + t] = da;
            reg_b[rb + t] = db;
            ssxa += da * da;
            ssxb += db * db;
        }
        const double inv_xa = (ssxa > 1.0e-30) ? (1.0 / std::sqrt(ssxa / 1800.0)) : 0.0;
        const double inv_xb = (ssxb > 1.0e-30) ? (1.0 / std::sqrt(ssxb / 1800.0)) : 0.0;

        double num_a = 0.0, den_a = 0.0, num_b = 0.0, den_b = 0.0;
        for (int64_t t = 0; t < t_half; ++t) {
            const double za = reg_a[rb + t] * inv_xa;
            const double zb = reg_b[rb + t] * inv_xb;
            reg_a[rb + t] = za;
            reg_b[rb + t] = zb;
            num_a += (target_subj[yb_a + t] - mya) * za;
            den_a += za * za;
            num_b += (target_subj[yb_b + t] - myb) * zb;
            den_b += zb * zb;
        }
        const double beta_a = (den_a > 1.0e-30) ? (num_a / den_a) : 0.0;
        const double beta_b = (den_b > 1.0e-30) ? (num_b / den_b) : 0.0;

        for (int64_t t = 0; t < t_half; ++t) {
            res_a[rb + t] = target_subj[yb_a + t] - beta_b * reg_a[rb + t];
            res_b[rb + t] = target_subj[yb_b + t] - beta_a * reg_b[rb + t];
        }
    }
}

void run_replicate(const CellParams& cp, int64_t rep_id, bool v2_mode) {
    const int64_t p_n = cp.p_parcels;
    const int64_t m_edges = p_n * (p_n - 1) / 2;
    Rng rng(seed_hash(static_cast<uint64_t>(cp.cell_id), static_cast<uint64_t>(rep_id)));

    const auto hrf = build_hrf();
    std::vector<int64_t> net_of(static_cast<size_t>(p_n));
    for (int64_t p = 0; p < p_n; ++p) net_of[p] = parcel_network(p, p_n);

    std::vector<int64_t> net_edges;
    net_edges.reserve(static_cast<size_t>(m_edges));
    std::vector<int64_t> net_offsets(8, 0);
    for (int64_t nk = 0; nk < 7; ++nk) {
        net_offsets[nk] = static_cast<int64_t>(net_edges.size());
        int64_t eidx = 0;
        for (int64_t p = 0; p < p_n; ++p) {
            for (int64_t q = p + 1; q < p_n; ++q) {
                if (net_of[p] == nk && net_of[q] == nk) {
                    net_edges.push_back(eidx);
                }
                ++eidx;
            }
        }
    }
    net_offsets[7] = static_cast<int64_t>(net_edges.size());

    std::vector<double> e_buf(static_cast<size_t>(p_n * 900));
    std::vector<double> n_buf(static_cast<size_t>(p_n * 900));
    std::vector<double> ehat_buf(static_cast<size_t>(p_n * 900));
    std::vector<double> is_buf(static_cast<size_t>(5 * p_n * 900));

    gen_evoked_series(rng, p_n, hrf, e_buf);
    gen_evoked_series(rng, p_n, hrf, n_buf);

    const double r_comp = std::sqrt(1.0 - cp.r_tribe * cp.r_tribe);
    for (int64_t idx = 0; idx < p_n * 900; ++idx) {
        ehat_buf[idx] = cp.r_tribe * e_buf[idx] + r_comp * n_buf[idx];
    }

    for (int64_t s = 0; s < 5; ++s) {
        gen_evoked_series(rng, p_n, hrf, n_buf);
        std::copy(n_buf.begin(), n_buf.end(), is_buf.begin() + s * p_n * 900);
    }

    // Spatial covariances
    std::vector<double> F(static_cast<size_t>(p_n * 7));
    std::vector<double> sg(static_cast<size_t>(p_n * p_n), 0.0);
    for (int64_t p = 0; p < p_n; ++p) {
        const int64_t pk = net_of[p];
        for (int64_t k = 0; k < 7; ++k) {
            const double g = rng.normal();
            F[p * 7 + k] = (k == pk) ? (1.0 + 0.2 * g) : (0.2 * g);
        }
    }
    double tr_g = 0.0;
    for (int64_t p = 0; p < p_n; ++p) {
        for (int64_t q = 0; q <= p; ++q) {
            double dot = 0.0;
            for (int64_t k = 0; k < 7; ++k) dot += F[p * 7 + k] * F[q * 7 + k];
            if (p == q) {
                dot += 0.5;
                tr_g += dot;
            }
            sg[p * p_n + q] = dot;
            sg[q * p_n + p] = dot;
        }
    }
    const double sc_g = static_cast<double>(p_n) / tr_g;
    for (double& v : sg) v *= sc_g;

    constexpr double w_ind = 0.3;
    const double cov_scale = cp.r_ratio / (1.0 + w_ind);
    std::vector<std::vector<double>> Ls(5);
    std::vector<double> ind(static_cast<size_t>(p_n * p_n));
    std::vector<double> sig(static_cast<size_t>(p_n * p_n));

    for (int64_t s = 0; s < 5; ++s) {
        for (int64_t p = 0; p < p_n; ++p) {
            for (int64_t k = 0; k < 7; ++k) F[p * 7 + k] = rng.normal();
        }
        double tr_s = 0.0;
        for (int64_t p = 0; p < p_n; ++p) {
            for (int64_t q = 0; q <= p; ++q) {
                double dot = 0.0;
                for (int64_t k = 0; k < 7; ++k) dot += F[p * 7 + k] * F[q * 7 + k];
                if (p == q) tr_s += dot;
                ind[p * p_n + q] = dot;
                ind[q * p_n + p] = dot;
            }
        }
        const double sc_ind = static_cast<double>(p_n) / tr_s;
        for (int64_t i = 0; i < p_n * p_n; ++i) {
            sig[i] = cov_scale * (sg[i] + w_ind * sc_ind * ind[i]);
        }
        cholesky_lower(sig, p_n, Ls[s]);
    }

    // Generate x_s
    std::vector<double> xs(static_cast<size_t>(5 * p_n * 3600));
    std::vector<double> ys(static_cast<size_t>(5 * p_n * 3600));
    std::vector<double> zvec(static_cast<size_t>(p_n));
    std::vector<double> uvec(static_cast<size_t>(p_n));
    const double rho_scale = std::sqrt(1.0 - cp.rho * cp.rho);

    for (int64_t s = 0; s < 5; ++s) {
        const auto& L = Ls[s];
        const int64_t x_soff = s * p_n * 3600;
        for (int64_t run = 0; run < 6; ++run) {
            for (int64_t rep = 0; rep < 4; ++rep) {
                const int64_t t_base = run * 600 + rep * 150;
                for (int64_t tau = 0; tau < 150; ++tau) {
                    for (int64_t p = 0; p < p_n; ++p) zvec[p] = rng.normal();
                    for (int64_t p = 0; p < p_n; ++p) {
                        const int64_t lrow = p * p_n;
                        double acc = 0.0;
                        for (int64_t q = 0; q <= p; ++q) acc += L[lrow + q] * zvec[q];
                        uvec[p] = acc;
                    }
                    const int64_t t_cur = t_base + tau;
                    if (tau == 0) {
                        for (int64_t p = 0; p < p_n; ++p) {
                            xs[x_soff + p * 3600 + t_cur] = uvec[p];
                        }
                    } else {
                        for (int64_t p = 0; p < p_n; ++p) {
                            const int64_t pos = x_soff + p * 3600 + t_cur;
                            xs[pos] = cp.rho * xs[pos - 1] + rho_scale * uvec[p];
                        }
                    }
                }
            }
        }
    }

    // Assemble y_s
    const double eps_sd = std::sqrt(0.25 * (1.0 + cp.a_i * cp.a_i + cp.r_ratio));
    for (int64_t s = 0; s < 5; ++s) {
        const int64_t s_off = s * p_n * 3600;
        const int64_t i_soff = s * p_n * 900;
        for (int64_t p = 0; p < p_n; ++p) {
            const int64_t p_toff = s_off + p * 3600;
            const int64_t p_eoff = p * 900;
            const int64_t p_ioff = i_soff + p * 900;
            for (int64_t run = 0; run < 6; ++run) {
                for (int64_t rep = 0; rep < 4; ++rep) {
                    const int64_t t_base = p_toff + run * 600 + rep * 150;
                    const int64_t e_base = p_eoff + run * 150;
                    const int64_t i_base = p_ioff + run * 150;
                    for (int64_t tau = 0; tau < 150; ++tau) {
                        const double eps = eps_sd * rng.normal();
                        ys[t_base + tau] = e_buf[e_base + tau]
                                         + cp.a_i * is_buf[i_base + tau]
                                         + xs[t_base + tau] + eps;
                    }
                }
            }
        }
    }

    // Observable variance decomposition from y_s alone
    std::vector<double> yc(static_cast<size_t>(5 * p_n * 3600));
    double v_tot_acc = 0.0;
    for (int64_t s = 0; s < 5; ++s) {
        for (int64_t p = 0; p < p_n; ++p) {
            const int64_t base = s * p_n * 3600 + p * 3600;
            double sum = 0.0;
            for (int64_t t = 0; t < 3600; ++t) sum += ys[base + t];
            const double mu = sum / 3600.0;
            double ss = 0.0;
            for (int64_t t = 0; t < 3600; ++t) {
                const double d = ys[base + t] - mu;
                yc[base + t] = d;
                ss += d * d;
            }
            v_tot_acc += ss / 3600.0;
        }
    }
    const double v_tot = v_tot_acc / static_cast<double>(5 * p_n);

    double v_e_acc = 0.0;
    for (int64_t p = 0; p < p_n; ++p) {
        double cross_sum = 0.0;
        for (int64_t t = 0; t < 3600; ++t) {
            double sum_s = 0.0, sum_sq = 0.0;
            for (int64_t s = 0; s < 5; ++s) {
                const double v = yc[s * p_n * 3600 + p * 3600 + t];
                sum_s += v;
                sum_sq += v * v;
            }
            cross_sum += (sum_s * sum_s - sum_sq);
        }
        v_e_acc += cross_sum / (20.0 * 3600.0);
    }
    const double v_e = v_e_acc / static_cast<double>(p_n);

    double v_rep_acc = 0.0;
    for (int64_t s = 0; s < 5; ++s) {
        for (int64_t p = 0; p < p_n; ++p) {
            const int64_t p_off = s * p_n * 3600 + p * 3600;
            double rep_cross = 0.0;
            for (int64_t run = 0; run < 6; ++run) {
                const int64_t r_off = p_off + run * 600;
                for (int64_t tau = 0; tau < 150; ++tau) {
                    const double v0 = yc[r_off + tau];
                    const double v1 = yc[r_off + 150 + tau];
                    const double v2 = yc[r_off + 300 + tau];
                    const double v3 = yc[r_off + 450 + tau];
                    const double sr = v0 + v1 + v2 + v3;
                    const double sq = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
                    rep_cross += (sr * sr - sq);
                }
            }
            v_rep_acc += rep_cross / (12.0 * 900.0);
        }
    }
    const double v_rep = v_rep_acc / static_cast<double>(5 * p_n);
    const double v_i = (v_rep > v_e) ? (v_rep - v_e) : 0.0;
    const double v_w = (v_tot > v_rep) ? (v_tot - v_rep) : 0.0;
    const double v_tot_safe = (v_tot > 1.0e-12) ? v_tot : 1.0e-12;
    const double eta_w = v_w / v_tot_safe;
    const double eta_i = v_i / v_tot_safe;
    const double v_e_pos = (v_e > 1.0e-12) ? v_e : 1.0e-12;
    const double q_leak_num = v_w / 16.0 + v_i / 4.0;
    const double q_leak = q_leak_num / (v_e_pos + q_leak_num);

    // FC and residual buffers
    std::vector<double> fc_a(static_cast<size_t>(5 * m_edges));
    std::vector<double> fc_b(static_cast<size_t>(5 * m_edges));
    std::vector<double> za(static_cast<size_t>(5 * m_edges));
    std::vector<double> zb(static_cast<size_t>(5 * m_edges));
    std::vector<double> work_z(static_cast<size_t>(p_n * 1800));
    std::vector<double> reg_a(static_cast<size_t>(p_n * 1800));
    std::vector<double> reg_b(static_cast<size_t>(p_n * 1800));
    std::vector<double> res_a(static_cast<size_t>(p_n * 1800));
    std::vector<double> res_b(static_cast<size_t>(p_n * 1800));

    double r_tintr[8], r_tidio[8], r_e0[8], r_et[8], r_el[8], r_eo[8], r_null[8];
    double r_ta[8] = {}, r_tb[8] = {};

    // 1. Truth intrinsic (x_s)
    for (int64_t s = 0; s < 5; ++s) {
        const int64_t s_off = s * p_n * 3600;
        for (int64_t p = 0; p < p_n; ++p) {
            const int64_t src_a = s_off + p * 3600;
            const int64_t src_b = src_a + 1800;
            const int64_t dst = p * 1800;
            for (int64_t t = 0; t < 1800; ++t) {
                res_a[dst + t] = xs[src_a + t];
                res_b[dst + t] = xs[src_b + t];
            }
        }
        compute_fc_half(res_a, work_z, fc_a.data() + s * m_edges, p_n);
        compute_fc_half(res_b, work_z, fc_b.data() + s * m_edges, p_n);
    }
    evaluate_fc_pair(fc_a, fc_b, m_edges, net_edges, net_offsets, za, zb, r_tintr);

    // 2. Truth intrinsic + idiosyncratic (x_s + a_i * i_s)
    if (cp.a_i == 0.0) {
        std::memcpy(r_tidio, r_tintr, sizeof(r_tintr));
    } else {
        for (int64_t s = 0; s < 5; ++s) {
            const int64_t x_soff = s * p_n * 3600;
            const int64_t i_soff = s * p_n * 900;
            for (int64_t p = 0; p < p_n; ++p) {
                const int64_t dst = p * 1800;
                const int64_t x_poff = x_soff + p * 3600;
                const int64_t i_poff = i_soff + p * 900;
                for (int64_t run = 0; run < 3; ++run) {
                    for (int64_t rep = 0; rep < 4; ++rep) {
                        const int64_t tb = run * 600 + rep * 150;
                        const int64_t ia_off = i_poff + run * 150;
                        const int64_t ib_off = i_poff + (run + 3) * 150;
                        for (int64_t tau = 0; tau < 150; ++tau) {
                            res_a[dst + tb + tau] = xs[x_poff + tb + tau] + cp.a_i * is_buf[ia_off + tau];
                            res_b[dst + tb + tau] = xs[x_poff + 1800 + tb + tau] + cp.a_i * is_buf[ib_off + tau];
                        }
                    }
                }
            }
            compute_fc_half(res_a, work_z, fc_a.data() + s * m_edges, p_n);
            compute_fc_half(res_b, work_z, fc_b.data() + s * m_edges, p_n);
        }
        evaluate_fc_pair(fc_a, fc_b, m_edges, net_edges, net_offsets, za, zb, r_tidio);
    }

    // 3. E0
    for (int64_t s = 0; s < 5; ++s) {
        const int64_t s_off = s * p_n * 3600;
        for (int64_t p = 0; p < p_n; ++p) {
            const int64_t src_a = s_off + p * 3600;
            const int64_t src_b = src_a + 1800;
            const int64_t dst = p * 1800;
            for (int64_t t = 0; t < 1800; ++t) {
                res_a[dst + t] = ys[src_a + t];
                res_b[dst + t] = ys[src_b + t];
            }
        }
        compute_fc_half(res_a, work_z, fc_a.data() + s * m_edges, p_n);
        compute_fc_half(res_b, work_z, fc_b.data() + s * m_edges, p_n);
    }
    evaluate_fc_pair(fc_a, fc_b, m_edges, net_edges, net_offsets, za, zb, r_e0);

    // 4. E_T
    for (int64_t s = 0; s < 5; ++s) {
        const double* ysub = ys.data() + s * p_n * 3600;
        for (int64_t p = 0; p < p_n; ++p) {
            const int64_t dst = p * 1800;
            const int64_t e_poff = p * 900;
            for (int64_t run = 0; run < 3; ++run) {
                for (int64_t rep = 0; rep < 4; ++rep) {
                    const int64_t tb = run * 600 + rep * 150;
                    const int64_t ea_off = e_poff + run * 150;
                    const int64_t eb_off = e_poff + (run + 3) * 150;
                    for (int64_t tau = 0; tau < 150; ++tau) {
                        reg_a[dst + tb + tau] = ehat_buf[ea_off + tau];
                        reg_b[dst + tb + tau] = ehat_buf[eb_off + tau];
                    }
                }
            }
        }
        crossfit_residualize_subject(ysub, reg_a, reg_b, res_a, res_b, p_n);
        compute_fc_half(res_a, work_z, fc_a.data() + s * m_edges, p_n);
        compute_fc_half(res_b, work_z, fc_b.data() + s * m_edges, p_n);
    }
    evaluate_fc_pair(fc_a, fc_b, m_edges, net_edges, net_offsets, za, zb, r_et);

    // 5. N (null regressor)
    for (int64_t s = 0; s < 5; ++s) {
        const double* ysub = ys.data() + s * p_n * 3600;
        for (int64_t p = 0; p < p_n; ++p) {
            const int64_t dst = p * 1800;
            const int64_t e_poff = p * 900;
            for (int64_t run = 0; run < 3; ++run) {
                const int64_t run_shift = (run == 2) ? 0 : (run + 1);
                for (int64_t rep = 0; rep < 4; ++rep) {
                    const int64_t tb = run * 600 + rep * 150;
                    const int64_t ea_off = e_poff + run_shift * 150;
                    const int64_t eb_off = e_poff + (run_shift + 3) * 150;
                    for (int64_t tau = 0; tau < 150; ++tau) {
                        reg_a[dst + tb + tau] = ehat_buf[ea_off + tau];
                        reg_b[dst + tb + tau] = ehat_buf[eb_off + tau];
                    }
                }
            }
        }
        crossfit_residualize_subject(ysub, reg_a, reg_b, res_a, res_b, p_n);
        compute_fc_half(res_a, work_z, fc_a.data() + s * m_edges, p_n);
        compute_fc_half(res_b, work_z, fc_b.data() + s * m_edges, p_n);
    }
    evaluate_fc_pair(fc_a, fc_b, m_edges, net_edges, net_offsets, za, zb, r_null);

    // Precompute rep sums
    std::vector<double> rsum(static_cast<size_t>(5 * p_n * 900), 0.0);
    std::vector<double> gsum(static_cast<size_t>(p_n * 900), 0.0);
    for (int64_t s = 0; s < 5; ++s) {
        const int64_t s_off = s * p_n * 3600;
        const int64_t rs_off = s * p_n * 900;
        for (int64_t p = 0; p < p_n; ++p) {
            const int64_t p_toff = s_off + p * 3600;
            const int64_t p_roff = rs_off + p * 900;
            const int64_t p_goff = p * 900;
            for (int64_t run = 0; run < 6; ++run) {
                const int64_t tb = p_toff + run * 600;
                const int64_t rb = p_roff + run * 150;
                const int64_t gb = p_goff + run * 150;
                for (int64_t tau = 0; tau < 150; ++tau) {
                    const double sr = ys[tb + tau] + ys[tb + 150 + tau] + ys[tb + 300 + tau] + ys[tb + 450 + tau];
                    rsum[rb + tau] = sr;
                    gsum[gb + tau] += sr;
                }
            }
        }
    }

    // 6. E_L + rho_1
    double rho1_acc = 0.0;
    for (int64_t s = 0; s < 5; ++s) {
        const double* ysub = ys.data() + s * p_n * 3600;
        const int64_t rs_off = s * p_n * 900;
        for (int64_t p = 0; p < p_n; ++p) {
            const int64_t dst = p * 1800;
            const int64_t p_roff = rs_off + p * 900;
            const int64_t p_goff = p * 900;
            for (int64_t run = 0; run < 3; ++run) {
                for (int64_t rep = 0; rep < 4; ++rep) {
                    const int64_t tb = run * 600 + rep * 150;
                    for (int64_t tau = 0; tau < 150; ++tau) {
                        reg_a[dst + tb + tau] = (gsum[p_goff + run * 150 + tau] - rsum[p_roff + run * 150 + tau]) / 16.0;
                        reg_b[dst + tb + tau] = (gsum[p_goff + (run + 3) * 150 + tau] - rsum[p_roff + (run + 3) * 150 + tau]) / 16.0;
                    }
                }
            }
        }
        crossfit_residualize_subject(ysub, reg_a, reg_b, res_a, res_b, p_n);
        for (int64_t p = 0; p < p_n; ++p) {
            const int64_t base = p * 1800;
            double m_a = 0.0, m_b = 0.0;
            for (int64_t t = 0; t < 1800; ++t) {
                m_a += res_a[base + t];
                m_b += res_b[base + t];
            }
            m_a /= 1800.0;
            m_b /= 1800.0;
            double num = 0.0, den = 0.0;
            for (int64_t seg = 0; seg < 12; ++seg) {
                const int64_t sb = base + seg * 150;
                for (int64_t tau = 1; tau < 150; ++tau) {
                    const double a0 = res_a[sb + tau - 1] - m_a;
                    const double a1 = res_a[sb + tau] - m_a;
                    const double b0 = res_b[sb + tau - 1] - m_b;
                    const double b1 = res_b[sb + tau] - m_b;
                    num += a0 * a1 + b0 * b1;
                    den += 0.5 * (a0 * a0 + a1 * a1 + b0 * b0 + b1 * b1);
                }
            }
            if (den > 1.0e-30) rho1_acc += num / den;
        }
        compute_fc_half(res_a, work_z, fc_a.data() + s * m_edges, p_n);
        compute_fc_half(res_b, work_z, fc_b.data() + s * m_edges, p_n);
    }
    const IdiffRes wb_el = evaluate_fc_pair(fc_a, fc_b, m_edges, net_edges, net_offsets, za, zb, r_el);
    const double rho_1 = rho1_acc / static_cast<double>(5 * p_n);

    // 7. E_O
    for (int64_t s = 0; s < 5; ++s) {
        const double* ysub = ys.data() + s * p_n * 3600;
        const int64_t rs_off = s * p_n * 900;
        for (int64_t p = 0; p < p_n; ++p) {
            const int64_t dst = p * 1800;
            const int64_t p_roff = rs_off + p * 900;
            const int64_t p_yoff = p * 3600;
            for (int64_t run = 0; run < 3; ++run) {
                for (int64_t rep = 0; rep < 4; ++rep) {
                    const int64_t tb = run * 600 + rep * 150;
                    for (int64_t tau = 0; tau < 150; ++tau) {
                        reg_a[dst + tb + tau] = (rsum[p_roff + run * 150 + tau] - ysub[p_yoff + tb + tau]) / 3.0;
                        reg_b[dst + tb + tau] = (rsum[p_roff + (run + 3) * 150 + tau] - ysub[p_yoff + 1800 + tb + tau]) / 3.0;
                    }
                }
            }
        }
        crossfit_residualize_subject(ysub, reg_a, reg_b, res_a, res_b, p_n);
        compute_fc_half(res_a, work_z, fc_a.data() + s * m_edges, p_n);
        compute_fc_half(res_b, work_z, fc_b.data() + s * m_edges, p_n);
    }
    evaluate_fc_pair(fc_a, fc_b, m_edges, net_edges, net_offsets, za, zb, r_eo);

    // v2 truths: apply the exact E_O leave-one-replicate-out transform to
    // x_s alone (T_A) and to x_s + eps_s (T_B).  These are opt-in and do not
    // alter any v1 column or random draw.
    if (v2_mode) {
        std::vector<double> xsum(static_cast<size_t>(5 * p_n * 900), 0.0);
        std::vector<double> xeps_sum(static_cast<size_t>(5 * p_n * 900), 0.0);
        std::vector<double> xeps_target(static_cast<size_t>(p_n * 3600), 0.0);
        for (int64_t s = 0; s < 5; ++s) {
            const int64_t s_off = s * p_n * 3600;
            const int64_t rs_off = s * p_n * 900;
            for (int64_t p = 0; p < p_n; ++p) {
                const int64_t xoff = s_off + p * 3600;
                const int64_t eoff = p * 900;
                const int64_t soff = rs_off + p * 900;
                for (int64_t run = 0; run < 6; ++run) {
                    for (int64_t tau = 0; tau < 150; ++tau) {
                        double sx = 0.0, sxeps = 0.0;
                        for (int64_t rep = 0; rep < 4; ++rep) {
                            const int64_t xt = xoff + run * 600 + rep * 150 + tau;
                            const int64_t et = eoff + run * 150 + tau;
                            const double xeps = ys[s_off + p * 3600 + run * 600 + rep * 150 + tau]
                                              - e_buf[et] - cp.a_i * is_buf[s * p_n * 900 + p * 900 + run * 150 + tau];
                            sx += xs[xt];
                            sxeps += xeps;
                        }
                        xsum[soff + run * 150 + tau] = sx;
                        xeps_sum[soff + run * 150 + tau] = sxeps;
                    }
                }
            }
        }

        for (int64_t s = 0; s < 5; ++s) {
            const int64_t s_off = s * p_n * 3600;
            const int64_t rs_off = s * p_n * 900;
            for (int64_t p = 0; p < p_n; ++p) {
                const int64_t xoff = s_off + p * 3600;
                const int64_t roff = rs_off + p * 900;
                const int64_t dst = p * 1800;
                for (int64_t run = 0; run < 3; ++run) {
                    for (int64_t rep = 0; rep < 4; ++rep) {
                        const int64_t tb = run * 600 + rep * 150;
                        for (int64_t tau = 0; tau < 150; ++tau) {
                            reg_a[dst + tb + tau] = (xsum[roff + run * 150 + tau]
                                                     - xs[xoff + tb + tau]) / 3.0;
                            reg_b[dst + tb + tau] = (xsum[roff + (run + 3) * 150 + tau]
                                                     - xs[xoff + 1800 + tb + tau]) / 3.0;
                        }
                    }
                }
            }
            crossfit_residualize_target(xs.data() + s_off, reg_a, reg_b, res_a, res_b, p_n);
            compute_fc_half(res_a, work_z, fc_a.data() + s * m_edges, p_n);
            compute_fc_half(res_b, work_z, fc_b.data() + s * m_edges, p_n);
        }
        evaluate_fc_pair(fc_a, fc_b, m_edges, net_edges, net_offsets, za, zb, r_ta);

        for (int64_t s = 0; s < 5; ++s) {
            const int64_t s_off = s * p_n * 3600;
            const int64_t rs_off = s * p_n * 900;
            for (int64_t p = 0; p < p_n; ++p) {
                const int64_t xoff = s_off + p * 3600;
                const int64_t eoff = p * 900;
                const int64_t roff = rs_off + p * 900;
                const int64_t dst = p * 1800;
                const int64_t target_dst = p * 3600;
                for (int64_t run = 0; run < 3; ++run) {
                    for (int64_t rep = 0; rep < 4; ++rep) {
                        const int64_t tb = run * 600 + rep * 150;
                        for (int64_t tau = 0; tau < 150; ++tau) {
                            const int64_t ta = xoff + tb + tau;
                            const int64_t ea = eoff + run * 150 + tau;
                            const double xa = ys[ta] - e_buf[ea]
                                            - cp.a_i * is_buf[s * p_n * 900 + p * 900 + run * 150 + tau];
                            const double xb = ys[xoff + 1800 + tb + tau] - e_buf[eoff + (run + 3) * 150 + tau]
                                            - cp.a_i * is_buf[s * p_n * 900 + p * 900 + (run + 3) * 150 + tau];
                            xeps_target[target_dst + tb + tau] = xa;
                            reg_a[dst + tb + tau] = (xeps_sum[roff + run * 150 + tau] - xa) / 3.0;
                            reg_b[dst + tb + tau] = (xeps_sum[roff + (run + 3) * 150 + tau] - xb) / 3.0;
                            xeps_target[target_dst + 1800 + tb + tau] = xb;
                        }
                    }
                }
            }
            crossfit_residualize_target(xeps_target.data(), reg_a, reg_b, res_a, res_b, p_n);
            compute_fc_half(res_a, work_z, fc_a.data() + s * m_edges, p_n);
            compute_fc_half(res_b, work_z, fc_b.data() + s * m_edges, p_n);
        }
        evaluate_fc_pair(fc_a, fc_b, m_edges, net_edges, net_offsets, za, zb, r_tb);
    }

    double v3o[9] = {};
    if (g_v3) {
        std::vector<std::vector<double>> fa(9, std::vector<double>(static_cast<size_t>(5 * m_edges)));
        std::vector<std::vector<double>> fb(9, std::vector<double>(static_cast<size_t>(5 * m_edges)));
        const double hs[3] = {0.1, 0.3, 0.5};
        for (int64_t s = 0; s < 5; ++s) {
            auto Y = [&](int64_t p, int64_t t) { return ys[(s * p_n + p) * 3600 + t]; };
            auto Ev = [&](int64_t p, int64_t t) { return e_buf[p * 900 + (t / 600) * 150 + t % 150]; };
            auto Id = [&](int64_t p, int64_t t) { return cp.a_i * is_buf[(s * p_n + p) * 900 + (t / 600) * 150 + t % 150]; };
            auto put = [&](int64_t p, int64_t t, double v) { (t < 1800 ? res_a : res_b)[p * 1800 + t % 1800] = v; };
            auto fc = [&](int k) {
                compute_fc_half(res_a, work_z, fa[k].data() + s * m_edges, p_n);
                compute_fc_half(res_b, work_z, fb[k].data() + s * m_edges, p_n);
            };
            for (int64_t p = 0; p < p_n; ++p) for (int64_t h = 0; h < 2; ++h) {
                double m = 0.0;  // filling rep 3 with this mean gives it zero deviation: Pearson over 1350 samples
                for (int64_t t = h * 1800; t < (h + 1) * 1800; ++t) if (t % 600 < 450) m += Y(p, t) - Ev(p, t) - Id(p, t);
                m /= 1350.0;
                for (int64_t t = h * 1800; t < (h + 1) * 1800; ++t) put(p, t, t % 600 < 450 ? Y(p, t) - Ev(p, t) - Id(p, t) : m);
            }
            fc(0);
            for (int64_t p = 0; p < p_n; ++p) for (int64_t t = 0; t < 3600; ++t) put(p, t, Y(p, t) - Ev(p, t));
            fc(1);
            for (int k = 0; k < 7; ++k) {
                const double hsv = (k >= 1 && k <= 3) ? hs[k - 1] : 0.0, hid = (k >= 4) ? hs[k - 4] : 0.0;
                for (int64_t p = 0; p < p_n; ++p) for (int64_t t = 0; t < 3600; ++t) {
                    const int64_t b = (t / 600) * 600 + t % 150, rep = (t % 600) / 150;
                    double own = 0.0, oth = 0.0;
                    for (int64_t r = 0; r < 4; ++r) {
                        const double g = static_cast<double>(r) / 3.0;
                        const double v = Y(p, b + r * 150) - hsv * g * Ev(p, t) - hid * g * Id(p, t);
                        if (r == rep) own = v; else oth += v;
                    }
                    put(p, t, own - oth / 3.0);
                }
                fc(2 + k);
            }
        }
        double tmp8[8];
        for (int k = 0; k < 9; ++k) { evaluate_fc_pair(fa[k], fb[k], m_edges, net_edges, net_offsets, za, zb, tmp8); v3o[k] = tmp8[0]; }
    }

    // Emit TSV Row (74 columns, 15 significant digits)
    std::printf("%lld\t%lld\t%lld\t%.14e\t%.14e\t%.14e\t%.14e\t",
                static_cast<long long>(cp.cell_id),
                static_cast<long long>(rep_id),
                static_cast<long long>(cp.p_parcels),
                cp.r_tribe, cp.a_i, cp.r_ratio, cp.rho);
    std::printf("%.14e\t%.14e\t%.14e\t%.14e\t%.14e\t%.14e\t%.14e\t",
                r_tintr[0], r_tidio[0], r_e0[0], r_et[0], r_el[0], r_eo[0], r_null[0]);
    std::printf("%.14e\t%.14e\t%.14e\t%.14e\t%.14e\t%.14e\t%.14e\t%.14e\t%.14e\t%.14e\t%.14e",
                wb_el.diag_mean, wb_el.offdiag_mean,
                v_tot, v_e, v_rep, v_i, v_w, eta_w, eta_i, q_leak, rho_1);
    const double* arrs[7] = {r_tintr, r_tidio, r_e0, r_et, r_el, r_eo, r_null};
    for (int m = 0; m < 7; ++m) {
        for (int k = 1; k <= 7; ++k) {
            std::printf("\t%.14e", arrs[m][k]);
        }
    }
    if (v2_mode) {
        std::printf("\t%.14e\t%.14e", r_ta[0], r_tb[0]);
    }
    if (g_v3) for (double v : v3o) std::printf("\t%.14e", v);
    std::printf("\n");
}

void print_header(bool v2_mode) {
    std::printf("cell_id\trep_id\tP\tr\ta_i\tR\trho\t"
                "I_truth_intr\tI_truth_idio\tI_E0\tI_ET\tI_EL\tI_EO\tI_N\t"
                "D_EL\tO_EL\tv_tot\tv_e\tv_rep\tv_i\tv_w\teta_w\teta_i\tq_leak\trho_1");
    const char* names[7] = {"net_tintr_", "net_tidio_", "net_E0_", "net_ET_", "net_EL_", "net_EO_", "net_N_"};
    for (int m = 0; m < 7; ++m) {
        for (int k = 0; k < 7; ++k) {
            std::printf("\t%s%d", names[m], k);
        }
    }
    if (v2_mode) std::printf("\tI_truth_EO_x\tI_truth_EO_xeps");
    std::printf("\n");
}

} // namespace

int main(int argc, char** argv) {
    int64_t cell_start = 0;
    int64_t cell_end = 55;
    int64_t rep_start = 0;
    int64_t rep_end = 200;
    bool no_header = false;
    bool v2_mode = false;

    for (int i = 1; i < argc; ) {
        std::string_view key(argv[i]);
        if (key == "--no-header") {
            no_header = true;
            ++i;
            continue;
        }
        if (key == "--v3") { g_v3 = true; ++i; continue; }
        if (key == "--v2") {
            v2_mode = true;
            ++i;
            continue;
        }
        if (i + 1 >= argc) {
            std::fprintf(stderr, "BAD_ARG\n");
            return 1;
        }
        char* endp = nullptr;
        long long num = std::strtoll(argv[i + 1], &endp, 10);
        if (!endp || *endp != '\0' || num < 0) {
            std::fprintf(stderr, "BAD_ARG\n");
            return 1;
        }
        if (key == "--cell") {
            cell_start = num;
            cell_end = num + 1;
        } else if (key == "--cell-start") {
            cell_start = num;
        } else if (key == "--cell-end") {
            cell_end = num;
        } else if (key == "--rep-start") {
            rep_start = num;
        } else if (key == "--rep-end") {
            rep_end = num;
        } else if (key == "--reps") {
            rep_start = 0;
            rep_end = num;
        } else {
            std::fprintf(stderr, "UNKNOWN_ARG\n");
            return 1;
        }
        i += 2;
    }

    if (cell_start < 0 || cell_end > 55 || cell_start > cell_end || rep_start < 0 || rep_end < rep_start) {
        std::fprintf(stderr, "INVALID_RANGE\n");
        return 1;
    }

    if (!no_header) print_header(v2_mode);

    for (int64_t cid = cell_start; cid < cell_end; ++cid) {
        const CellParams cp = get_cell_params(cid);
        for (int64_t rid = rep_start; rid < rep_end; ++rid) {
            run_replicate(cp, rid, v2_mode);
        }
    }
    return 0;
}
