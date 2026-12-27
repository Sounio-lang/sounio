// [Sato] A3: low-signal gate — C++23 Twin (Lane C)
// Contract: a3-g0low/CONTRACT.md (sha256 e9bac3c87d0d6e1bf3ad846e31e6df28f166aeffc9abefc7e85adad50ac472a0)
// Modes:
//   1) Simulation: g0low <out.tsv> [n_reps]   (or: g0low sim <out.tsv> [n_reps], default n_reps = 200)
//   2) Variance:   g0low vc <BASE> <out.tsv>  (reads Q4 tree variant DT, writes R.s, K.s.u, J.s on AUD)
// Build: g++ -std=c++23 -O2 -ffp-contract=off -pthread -static -Wall -Wextra -Werror g0low.cpp -lz -o g0low

#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <numbers>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>
#include <zlib.h>

namespace fs = std::filesystem;

namespace {

constexpr int64_t kNumSubjects = 5;
constexpr int64_t kNumParcels = 200;
constexpr int64_t kNumRuns = 6;
constexpr int64_t kRunsPerHalf = 3;
constexpr int64_t kNumReps = 4;
constexpr int64_t kRepPeriod = 150;
constexpr int64_t kArBlockLen = 600;
constexpr int64_t kPhasesPerRun = 135;
constexpr int64_t kHalfSamples = 1620; // 3 runs * 4 reps * 135 phases
constexpr int64_t kNumAllEdges = kNumParcels * (kNumParcels - 1) / 2; // 19900
constexpr int64_t kNumAudParcels = 5;
constexpr int64_t kNumAudEdges = 985;
constexpr int64_t kNumCells = 24;
constexpr int64_t kDefaultReplicates = 200;

// GIfTI / surface constants reused from q4.cpp for vc mode
constexpr int64_t kHemiVertices = 10242;
constexpr int64_t kTotalVertices = 20484;
constexpr int64_t kNumVolumes = 410;
constexpr int64_t kAlignedSamples = 585;
constexpr int64_t kNumNetworks = 7;

constexpr uint64_t kMasterSeed = 20261221ULL;
constexpr double kArPhi = 0.92;

// AUD = P015, P016, P044, P116, P117 (0-based indices 14, 15, 43, 115, 116)
constexpr std::array<int, kNumAudParcels> kAudParcels = {14, 15, 43, 115, 116};

constexpr std::array<std::string_view, kNumNetworks> kNetworkNames = {
    "Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont", "Default"
};

enum SimEstimatorIdx : int {
    kEstE0  = 0,
    kEstET  = 1,
    kEstEL  = 2,
    kEstED  = 3,
    kEstN1  = 4,
    kEstN2  = 5,
    kEstN3  = 6,
    kEstN4  = 7,
    kEstN5  = 8,
    kEstTX  = 9,
    kEstTXI = 10,
    kNumSimEstimators = 11
};

[[noreturn]] void refuse(const std::string& msg) {
    std::fprintf(stderr, "REFUSED: %s\n", msg.c_str());
    std::fflush(stderr);
    std::_Exit(2);
}

[[noreturn]] void die(const std::string& msg) {
    std::fprintf(stderr, "ERROR: %s\n", msg.c_str());
    std::fflush(stderr);
    std::_Exit(1);
}

int get_thread_budget() {
    for (const char* var : {"SATO_G0LOW_THREADS", "SATO_Q4_THREADS"}) {
        const char* env = std::getenv(var);
        if (env && *env) {
            char* endp = nullptr;
            long v = std::strtol(env, &endp, 10);
            if (endp && *endp == '\0' && v >= 1 && v <= 128) {
                return static_cast<int>(v);
            }
        }
    }
    unsigned int hc = std::thread::hardware_concurrency();
    if (hc == 0) hc = 8;
    return static_cast<int>(std::clamp<unsigned int>(hc, 1, 16));
}

std::string fmt_f64(double v) {
    if (v == 0.0) v = 0.0; // canonical +0
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.17g", v);
    return std::string(buf);
}

// ---------------------------------------------------------------------------
// SplitMix64 counter-based RNG (stdlib/fmri/fingerprint.sio: fp_draw) & Draws
// ---------------------------------------------------------------------------

inline uint64_t fp_draw(uint64_t seed, uint64_t k) {
    uint64_t x = seed + (k + 1ULL) * 0x9E3779B97F4A7C15ULL;
    uint64_t a = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    uint64_t b = (a ^ (a >> 27)) * 0x94D049BB133111EBULL;
    return b ^ (b >> 31);
}

// Contract §1:
// u1 = (shr(fp_draw(Sa, 2k), 11) + 0.5) * 2^-53, u2 the same with 2k+1;
// z = sqrt(-2 ln u1) * cos(2 pi u2).
inline double normal_draw(uint64_t sa, uint64_t k) {
    const double u1 = (static_cast<double>(fp_draw(sa, 2ULL * k) >> 11) + 0.5) * 0x1.0p-53;
    const double u2 = (static_cast<double>(fp_draw(sa, 2ULL * k + 1ULL) >> 11) + 0.5) * 0x1.0p-53;
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * std::numbers::pi * u2);
}

// Contract §1: "Row-normalised": each row of loadings is divided by its Euclidean norm.
void fill_rownorm_array(uint64_t sa, int64_t n_rows, int64_t n_cols, double* dst) {
    uint64_t k = 0;
    for (int64_t r = 0; r < n_rows; ++r) {
        double* row = dst + r * n_cols;
        double ss = 0.0;
        for (int64_t c = 0; c < n_cols; ++c) {
            const double z = normal_draw(sa, k++);
            row[c] = z;
            ss += z * z;
        }
        const double norm = std::sqrt(ss);
        if (!(norm > 0.0)) die("zero row norm in loading draw");
        for (int64_t c = 0; c < n_cols; ++c) {
            row[c] /= norm;
        }
    }
}

// Contract §1: AR(z_0..z_n-1): v_0 = z_0; v_t = 0.92 v_(t-1) + sqrt(1 - 0.92^2) z_t.
inline void fill_ar_row(uint64_t sa, uint64_t k_base, int64_t n, double ar_scale, double* dst) {
    double v = normal_draw(sa, k_base);
    dst[0] = v;
    for (int64_t t = 1; t < n; ++t) {
        const double z = normal_draw(sa, k_base + static_cast<uint64_t>(t));
        v = kArPhi * v + ar_scale * z;
        dst[t] = v;
    }
}

// ---------------------------------------------------------------------------
// Q4 Fingerprinting Kernels (reused from q4.cpp / stdlib/fmri/fingerprint.sio)
// ---------------------------------------------------------------------------

inline double fisher_z(double r_in) {
    double r = r_in;
    if (r > 0.999999999999) r = 0.999999999999;
    if (r < -0.999999999999) r = -0.999999999999;
    return 0.5 * std::log((1.0 + r) / (1.0 - r));
}

bool unit_rows(const double* x, int64_t rows, int64_t n, double* out) {
    for (int64_t i = 0; i < rows; ++i) {
        const double* b = x + i * n;
        double sum = 0.0, peak = 0.0;
        for (int64_t t = 0; t < n; ++t) {
            double v = b[t];
            sum += v;
            double a = std::abs(v);
            if (a > peak) peak = a;
        }
        const double mean = sum / static_cast<double>(n);
        double ss = 0.0;
        for (int64_t t = 0; t < n; ++t) {
            double d = b[t] - mean;
            ss += d * d;
        }
        const double norm = std::sqrt(ss);
        if (!(norm > 1.0e-12 * peak)) return false;
        double* dst = out + i * n;
        for (int64_t t = 0; t < n; ++t) {
            dst[t] = (b[t] - mean) / norm;
        }
    }
    return true;
}

bool crossfit_residual_200(const double* ya, const double* xa,
                           const double* yb, const double* xb,
                           double* ra, double* rb,
                           std::vector<double>& za, std::vector<double>& zb) {
    za.resize(static_cast<size_t>(kNumParcels * kHalfSamples));
    zb.resize(static_cast<size_t>(kNumParcels * kHalfSamples));
    if (!unit_rows(xa, kNumParcels, kHalfSamples, za.data()) ||
        !unit_rows(xb, kNumParcels, kHalfSamples, zb.data())) {
        return false;
    }
    const double root = std::sqrt(static_cast<double>(kHalfSamples));
    for (int64_t u = 0; u < kNumParcels; ++u) {
        const int64_t off = u * kHalfSamples;
        double sya = 0.0, syb = 0.0;
        for (int64_t t = 0; t < kHalfSamples; ++t) {
            sya += ya[off + t];
            syb += yb[off + t];
        }
        const double mya = sya / static_cast<double>(kHalfSamples);
        const double myb = syb / static_cast<double>(kHalfSamples);

        double numa = 0.0, numb = 0.0;
        for (int64_t t = 0; t < kHalfSamples; ++t) {
            numa += (ya[off + t] - mya) * za[static_cast<size_t>(off + t)];
            numb += (yb[off + t] - myb) * zb[static_cast<size_t>(off + t)];
        }
        const double beta_a = numa / root;
        const double beta_b = numb / root;
        const double scale_for_a = beta_b * root;
        const double scale_for_b = beta_a * root;
        for (int64_t t = 0; t < kHalfSamples; ++t) {
            ra[off + t] = ya[off + t] - scale_for_a * za[static_cast<size_t>(off + t)];
            rb[off + t] = yb[off + t] - scale_for_b * zb[static_cast<size_t>(off + t)];
        }
    }
    return true;
}

bool compute_fc_19900(const double* series_200_1620, double* fc_out, std::vector<double>& w) {
    w.resize(static_cast<size_t>(kNumParcels * kHalfSamples));
    if (!unit_rows(series_200_1620, kNumParcels, kHalfSamples, w.data())) {
        return false;
    }
    int64_t e = 0;
    for (int64_t i = 0; i < kNumParcels; ++i) {
        const double* wi = w.data() + i * kHalfSamples;
        int64_t j = i + 1;
        for (; j + 7 < kNumParcels; j += 8) {
            const double* wj0 = w.data() + (j + 0) * kHalfSamples;
            const double* wj1 = w.data() + (j + 1) * kHalfSamples;
            const double* wj2 = w.data() + (j + 2) * kHalfSamples;
            const double* wj3 = w.data() + (j + 3) * kHalfSamples;
            const double* wj4 = w.data() + (j + 4) * kHalfSamples;
            const double* wj5 = w.data() + (j + 5) * kHalfSamples;
            const double* wj6 = w.data() + (j + 6) * kHalfSamples;
            const double* wj7 = w.data() + (j + 7) * kHalfSamples;
            double d0 = 0.0, d1 = 0.0, d2 = 0.0, d3 = 0.0;
            double d4 = 0.0, d5 = 0.0, d6 = 0.0, d7 = 0.0;
            for (int64_t t = 0; t < kHalfSamples; ++t) {
                const double x = wi[t];
                d0 += x * wj0[t];
                d1 += x * wj1[t];
                d2 += x * wj2[t];
                d3 += x * wj3[t];
                d4 += x * wj4[t];
                d5 += x * wj5[t];
                d6 += x * wj6[t];
                d7 += x * wj7[t];
            }
            fc_out[e++] = fisher_z(d0);
            fc_out[e++] = fisher_z(d1);
            fc_out[e++] = fisher_z(d2);
            fc_out[e++] = fisher_z(d3);
            fc_out[e++] = fisher_z(d4);
            fc_out[e++] = fisher_z(d5);
            fc_out[e++] = fisher_z(d6);
            fc_out[e++] = fisher_z(d7);
        }
        for (; j < kNumParcels; ++j) {
            const double* wj = w.data() + j * kHalfSamples;
            double dot = 0.0;
            for (int64_t t = 0; t < kHalfSamples; ++t) {
                dot += wi[t] * wj[t];
            }
            fc_out[e++] = fisher_z(dot);
        }
    }
    return true;
}

struct IdiffMetrics {
    bool valid = false;
    double idiff = 0.0;
    double iself = 0.0;
    double iothers = 0.0;
};

IdiffMetrics evaluate_idiff_all(const double* fc_a_all, const double* fc_b_all,
                                int64_t n_subj,
                                std::vector<double>& za, std::vector<double>& zb) {
    IdiffMetrics out{};
    za.resize(static_cast<size_t>(n_subj * kNumAllEdges));
    zb.resize(static_cast<size_t>(n_subj * kNumAllEdges));
    if (!unit_rows(fc_a_all, n_subj, kNumAllEdges, za.data()) ||
        !unit_rows(fc_b_all, n_subj, kNumAllEdges, zb.data())) {
        return out;
    }
    double diag = 0.0, off = 0.0;
    for (int64_t a = 0; a < n_subj; ++a) {
        const double* ra = za.data() + a * kNumAllEdges;
        for (int64_t b = 0; b < n_subj; ++b) {
            const double* rb = zb.data() + b * kNumAllEdges;
            double dot = 0.0;
            for (int64_t k = 0; k < kNumAllEdges; ++k) dot += ra[k] * rb[k];
            if (a == b) diag += dot;
            else off += dot;
        }
    }
    out.valid = true;
    out.iself = diag / static_cast<double>(n_subj);
    out.iothers = off / static_cast<double>(n_subj * (n_subj - 1));
    out.idiff = out.iself - out.iothers;
    return out;
}

IdiffMetrics evaluate_idiff_subset(const double* fc_a_all, const double* fc_b_all,
                                   int64_t n_subj, const std::vector<int32_t>& edge_idx,
                                   std::vector<double>& sub_a, std::vector<double>& sub_b,
                                   std::vector<double>& za, std::vector<double>& zb) {
    IdiffMetrics out{};
    const int64_t ne = static_cast<int64_t>(edge_idx.size());
    sub_a.resize(static_cast<size_t>(n_subj * ne));
    sub_b.resize(static_cast<size_t>(n_subj * ne));
    za.resize(static_cast<size_t>(n_subj * ne));
    zb.resize(static_cast<size_t>(n_subj * ne));

    for (int64_t s = 0; s < n_subj; ++s) {
        const double* src_a = fc_a_all + s * kNumAllEdges;
        const double* src_b = fc_b_all + s * kNumAllEdges;
        double* dst_a = sub_a.data() + s * ne;
        double* dst_b = sub_b.data() + s * ne;
        for (int64_t k = 0; k < ne; ++k) {
            int32_t e = edge_idx[static_cast<size_t>(k)];
            dst_a[k] = src_a[e];
            dst_b[k] = src_b[e];
        }
    }

    if (!unit_rows(sub_a.data(), n_subj, ne, za.data()) ||
        !unit_rows(sub_b.data(), n_subj, ne, zb.data())) {
        return out;
    }

    double diag = 0.0, off = 0.0;
    for (int64_t a = 0; a < n_subj; ++a) {
        const double* ra = za.data() + a * ne;
        for (int64_t b = 0; b < n_subj; ++b) {
            const double* rb = zb.data() + b * ne;
            double dot = 0.0;
            for (int64_t k = 0; k < ne; ++k) dot += ra[k] * rb[k];
            if (a == b) diag += dot;
            else off += dot;
        }
    }
    out.valid = true;
    out.iself = diag / static_cast<double>(n_subj);
    out.iothers = off / static_cast<double>(n_subj * (n_subj - 1));
    out.idiff = out.iself - out.iothers;
    return out;
}

std::array<int, kNumParcels> make_aud_slot_table() {
    std::array<int, kNumParcels> slot;
    slot.fill(-1);
    for (size_t ai = 0; ai < kAudParcels.size(); ++ai) {
        slot[static_cast<size_t>(kAudParcels[ai])] = static_cast<int>(ai);
    }
    return slot;
}

std::vector<int32_t> build_aud_edge_indices() {
    const auto aud_slot = make_aud_slot_table();
    std::vector<int32_t> aud_edges;
    aud_edges.reserve(kNumAudEdges);
    int32_t e_idx = 0;
    for (int i = 0; i < kNumParcels; ++i) {
        for (int j = i + 1; j < kNumParcels; ++j) {
            if (aud_slot[static_cast<size_t>(i)] >= 0 ||
                aud_slot[static_cast<size_t>(j)] >= 0) {
                aud_edges.push_back(e_idx);
            }
            ++e_idx;
        }
    }
    if (static_cast<int64_t>(aud_edges.size()) != kNumAudEdges) {
        die("internal AUD edge count mismatch");
    }
    return aud_edges;
}

// ---------------------------------------------------------------------------
// Shared AUD Variance Components (Contract §4 & §6: R_s, K_su, J_s)
// ---------------------------------------------------------------------------

// y_data[S][parcel][run][rep][phase] flattened as in q4.cpp:
//   index(s, p, r, rep, tau) = (((s * 200 + p) * 6 + r) * 4 + rep) * 135 + tau
inline size_t y_idx(int64_t s, int64_t p, int64_t r, int64_t rep, int64_t tau) {
    return static_cast<size_t>(
        (((s * kNumParcels + p) * kNumRuns + r) * kNumReps + rep) * kPhasesPerRun + tau);
}

struct AudVarianceComponents {
    std::array<double, kNumSubjects> R{};
    std::array<std::array<double, kNumSubjects>, kNumSubjects> K{};
    std::array<bool, kNumSubjects> J_valid{};
    std::array<double, kNumSubjects> J{};
    std::array<bool, 4> K4_valid{};
    std::array<double, 4> K4{};
};

AudVarianceComponents compute_aud_vc(const double* y_data, double divisor) {
    AudVarianceComponents vc{};
    const double inv_div = 1.0 / divisor;

    // R_s = (mean over 6 pairs q < q' of sum_{p in AUD, run, t} y[s][q] y[s][q']) / divisor
    for (int64_t s = 0; s < kNumSubjects; ++s) {
        double pair_total = 0.0;
        for (int64_t q1 = 0; q1 < kNumReps; ++q1) {
            for (int64_t q2 = q1 + 1; q2 < kNumReps; ++q2) {
                double s_dot = 0.0;
                for (int p : kAudParcels) {
                    for (int64_t r = 0; r < kNumRuns; ++r) {
                        const size_t b1 = y_idx(s, p, r, q1, 0);
                        const size_t b2 = y_idx(s, p, r, q2, 0);
                        for (int64_t t = 0; t < kPhasesPerRun; ++t) {
                            s_dot += y_data[b1 + static_cast<size_t>(t)] *
                                     y_data[b2 + static_cast<size_t>(t)];
                        }
                    }
                }
                pair_total += s_dot;
            }
        }
        vc.R[static_cast<size_t>(s)] = (pair_total / 6.0) * inv_div;
    }

    // ybar[s][ai][run][t] on the 5 AUD parcels
    std::array<double, kNumSubjects * kNumAudParcels * kNumRuns * kPhasesPerRun> ybar_aud{};
    auto yb_aud_idx = [](int64_t s, size_t ai, int64_t r, int64_t t) -> size_t {
        return static_cast<size_t>(
            ((s * kNumAudParcels + static_cast<int64_t>(ai)) * kNumRuns + r) * kPhasesPerRun + t);
    };
    for (int64_t s = 0; s < kNumSubjects; ++s) {
        for (size_t ai = 0; ai < kAudParcels.size(); ++ai) {
            const int p = kAudParcels[ai];
            for (int64_t r = 0; r < kNumRuns; ++r) {
                for (int64_t t = 0; t < kPhasesPerRun; ++t) {
                    double sum4 = 0.0;
                    for (int64_t q = 0; q < kNumReps; ++q) {
                        sum4 += y_data[y_idx(s, p, r, q, t)];
                    }
                    ybar_aud[yb_aud_idx(s, ai, r, t)] = 0.25 * sum4;
                }
            }
        }
    }

    // K_su = (sum_{p in AUD, run, t} ybar[s] ybar[u]) / divisor
    for (int64_t s = 0; s < kNumSubjects; ++s) {
        for (int64_t u = s + 1; u < kNumSubjects; ++u) {
            double k_dot = 0.0;
            for (size_t ai = 0; ai < kAudParcels.size(); ++ai) {
                for (int64_t r = 0; r < kNumRuns; ++r) {
                    const size_t bs = yb_aud_idx(s, ai, r, 0);
                    const size_t bu = yb_aud_idx(u, ai, r, 0);
                    for (int64_t t = 0; t < kPhasesPerRun; ++t) {
                        k_dot += ybar_aud[bs + static_cast<size_t>(t)] *
                                 ybar_aud[bu + static_cast<size_t>(t)];
                    }
                }
            }
            const double kv = k_dot * inv_div;
            vc.K[static_cast<size_t>(s)][static_cast<size_t>(u)] = kv;
            vc.K[static_cast<size_t>(u)][static_cast<size_t>(s)] = kv;
        }
    }

    // J_s = mean over u != s of K_su / sqrt(R_s R_u).
    // If any R is <= 0, the J values that need it are NA.
    for (int64_t s = 0; s < kNumSubjects; ++s) {
        const double rs = vc.R[static_cast<size_t>(s)];
        if (!(rs > 0.0)) {
            vc.J_valid[static_cast<size_t>(s)] = false;
            vc.J[static_cast<size_t>(s)] = 0.0;
            continue;
        }
        double sum_j = 0.0;
        bool ok = true;
        for (int64_t u = 0; u < kNumSubjects; ++u) {
            if (u == s) continue;
            const double ru = vc.R[static_cast<size_t>(u)];
            if (!(ru > 0.0)) {
                ok = false;
                break;
            }
            sum_j += vc.K[static_cast<size_t>(s)][static_cast<size_t>(u)] / std::sqrt(rs * ru);
        }
        vc.J_valid[static_cast<size_t>(s)] = ok;
        vc.J[static_cast<size_t>(s)] = ok ? (sum_j / static_cast<double>(kNumSubjects - 1)) : 0.0;
    }

    // Amendment 1: K1..K4 = J_s computed with subjects 1 to 4 only (s, u in 0..3).
    // NA only if one of R_1..R_4 is <= 0.
    const bool r14_ok =
        (vc.R[0] > 0.0) && (vc.R[1] > 0.0) && (vc.R[2] > 0.0) && (vc.R[3] > 0.0);
    for (int64_t s = 0; s < 4; ++s) {
        vc.K4_valid[static_cast<size_t>(s)] = r14_ok;
        if (!r14_ok) {
            vc.K4[static_cast<size_t>(s)] = 0.0;
            continue;
        }
        const double rs = vc.R[static_cast<size_t>(s)];
        double sum_k = 0.0;
        for (int64_t u = 0; u < 4; ++u) {
            if (u == s) continue;
            const double ru = vc.R[static_cast<size_t>(u)];
            sum_k += vc.K[static_cast<size_t>(s)][static_cast<size_t>(u)] / std::sqrt(rs * ru);
        }
        vc.K4[static_cast<size_t>(s)] = sum_k / 3.0;
    }

    return vc;
}

// ---------------------------------------------------------------------------
// Mode 1: Simulation Mode (Contract §1..§5)
// ---------------------------------------------------------------------------

struct ReplicateOutput {
    int cell = 0;
    int rep = 0;
    std::array<bool, kNumSimEstimators> all_ok{};
    std::array<double, kNumSimEstimators> all_idiff{};
    std::array<bool, kNumSimEstimators> aud_ok{};
    std::array<double, kNumSimEstimators> aud_idiff{};
    bool all_e0_ok = false;
    double all_iself = 0.0;
    double all_iothers = 0.0;
    bool aud_e0_ok = false;
    double aud_iself = 0.0;
    double aud_iothers = 0.0;
    std::array<bool, kNumSubjects> j_ok{};
    std::array<double, kNumSubjects> j_val{};
    std::array<bool, 4> k4_ok{};
    std::array<double, 4> k4_val{};
};

struct SimWorkerScratch {
    std::vector<double> Wg;      // [200][10]
    std::vector<double> Ws;      // [5][200][10]
    std::vector<double> a_sub;   // [5][6][10][4][135]
    std::vector<double> b_sub;   // [5][6][10][4][135]
    std::array<double, kArBlockLen> ar600{};
    std::array<double, kPhasesPerRun> ar135{};
    std::vector<double> Ve;      // [5][3]
    std::vector<double> h_ar;    // [6][3][135]
    std::vector<double> e_aud;   // [5][6][135]
    std::vector<double> Vi;      // [5][5][3]
    std::vector<double> Vb;      // [5][200][3]
    std::vector<double> j_ar;    // [5][6][3][135]
    std::vector<double> i_phase; // [5][200][6][135]
    std::vector<double> Vm;      // [200][3]
    std::vector<double> m_ar;    // [6][3][135]
    std::vector<double> xT;      // [6][200][135]

    std::vector<double> y_data;  // [5][200][6][4][135]
    std::vector<double> tx_data; // [5][200][6][4][135]
    std::vector<double> txi_data;// [5][200][6][4][135]
    std::vector<double> ybar;    // [5][200][6][135]
    std::vector<double> el_reg;  // [5][200][6][135]

    std::vector<double> ya, yb, xa, xb, ra, rb;
    std::vector<double> za, zb, w_fc, sub_a, sub_b, fz_a, fz_b;
    std::array<std::vector<double>, kNumSimEstimators> fc_a;
    std::array<std::vector<double>, kNumSimEstimators> fc_b;
    std::array<bool, kNumSimEstimators> est_fc_valid{};

    SimWorkerScratch() {
        Wg.resize(200 * 10);
        Ws.resize(5 * 200 * 10);
        a_sub.resize(5 * 6 * 10 * 4 * 135);
        b_sub.resize(5 * 6 * 10 * 4 * 135);
        Ve.resize(5 * 3);
        h_ar.resize(6 * 3 * 135);
        e_aud.resize(5 * 6 * 135);
        Vi.resize(5 * 5 * 3);
        Vb.resize(5 * 200 * 3);
        j_ar.resize(5 * 6 * 3 * 135);
        i_phase.resize(5 * 200 * 6 * 135);
        Vm.resize(200 * 3);
        m_ar.resize(6 * 3 * 135);
        xT.resize(6 * 200 * 135);

        const size_t full_sz = static_cast<size_t>(5 * 200 * 6 * 4 * 135);
        y_data.resize(full_sz);
        tx_data.resize(full_sz);
        txi_data.resize(full_sz);
        const size_t phase_sz = static_cast<size_t>(5 * 200 * 6 * 135);
        ybar.resize(phase_sz);
        el_reg.resize(phase_sz);

        const size_t half_s_sz = static_cast<size_t>(kNumParcels * kHalfSamples);
        ya.resize(half_s_sz);
        yb.resize(half_s_sz);
        xa.resize(half_s_sz);
        xb.resize(half_s_sz);
        ra.resize(half_s_sz);
        rb.resize(half_s_sz);

        for (int e = 0; e < kNumSimEstimators; ++e) {
            fc_a[static_cast<size_t>(e)].resize(static_cast<size_t>(kNumSubjects * kNumAllEdges));
            fc_b[static_cast<size_t>(e)].resize(static_cast<size_t>(kNumSubjects * kNumAllEdges));
        }
    }
};

ReplicateOutput simulate_replicate(int cell, int rep,
                                   const std::array<int, kNumParcels>& aud_slot,
                                   const std::vector<int32_t>& aud_edges,
                                   SimWorkerScratch& sc) {
    // Cell decoding (§3):
    // c = 6 * scenario (N 0, A 1, B 2, C 3) + 3 * iw + irho
    const int scenario = cell / 6;
    const int iw = (cell % 6) / 3;
    const int irho = cell % 3;
    const double w = (iw == 0) ? 0.3 : 1.0;
    constexpr std::array<double, 3> kRhos = {0.0, 0.5, 0.75};
    const double rho = kRhos[static_cast<size_t>(irho)];

    const double ar_scale = std::sqrt(1.0 - kArPhi * kArPhi);
    const double root_w = std::sqrt(w);
    const double root_03 = std::sqrt(0.3);
    const double root_1_w_03 = std::sqrt(1.0 + w + 0.3);

    // Master replicate stream S0 = fp_draw(20261221, c * 100000 + r)
    const uint64_t S0 = fp_draw(
        kMasterSeed, static_cast<uint64_t>(cell) * 100000ULL + static_cast<uint64_t>(rep));
    auto stream_of = [&](uint64_t array_num) -> uint64_t {
        return fp_draw(S0, array_num);
    };

    // Array 1: Wg[p][10], row-normalised
    fill_rownorm_array(stream_of(1), kNumParcels, 10, sc.Wg.data());
    // Array 2: Ws[s][p][10], row-normalised
    fill_rownorm_array(stream_of(2), kNumSubjects * kNumParcels, 10, sc.Ws.data());

    // Array 3: a[s][run][10][600] AR; Array 4: b[s][run][10][600] AR
    // Keep samples 150*q + t (q = 0..3, t = 0..134)
    auto ab_sub_idx = [](int64_t s, int64_t r, int64_t f, int64_t q, int64_t t) -> size_t {
        return static_cast<size_t>((((s * kNumRuns + r) * 10 + f) * kNumReps + q) * kPhasesPerRun + t);
    };
    {
        const uint64_t s3 = stream_of(3);
        const uint64_t s4 = stream_of(4);
        for (int64_t s = 0; s < kNumSubjects; ++s) {
            for (int64_t r = 0; r < kNumRuns; ++r) {
                for (int64_t f = 0; f < 10; ++f) {
                    const uint64_t k_base =
                        static_cast<uint64_t>(((s * kNumRuns + r) * 10 + f) * kArBlockLen);
                    fill_ar_row(s3, k_base, kArBlockLen, ar_scale, sc.ar600.data());
                    for (int64_t q = 0; q < kNumReps; ++q) {
                        for (int64_t t = 0; t < kPhasesPerRun; ++t) {
                            sc.a_sub[ab_sub_idx(s, r, f, q, t)] =
                                sc.ar600[static_cast<size_t>(kRepPeriod * q + t)];
                        }
                    }
                    fill_ar_row(s4, k_base, kArBlockLen, ar_scale, sc.ar600.data());
                    for (int64_t q = 0; q < kNumReps; ++q) {
                        for (int64_t t = 0; t < kPhasesPerRun; ++t) {
                            sc.b_sub[ab_sub_idx(s, r, f, q, t)] =
                                sc.ar600[static_cast<size_t>(kRepPeriod * q + t)];
                        }
                    }
                }
            }
        }
    }

    // Array 6: Ve[5 AUD][3] row-normalised; Array 7: h[run][3][135] AR
    fill_rownorm_array(stream_of(6), kNumAudParcels, 3, sc.Ve.data());
    {
        const uint64_t s7 = stream_of(7);
        for (int64_t r = 0; r < kNumRuns; ++r) {
            for (int64_t k = 0; k < 3; ++k) {
                const uint64_t k_base = static_cast<uint64_t>((r * 3 + k) * kPhasesPerRun);
                fill_ar_row(s7, k_base, kPhasesPerRun, ar_scale,
                            sc.h_ar.data() + (r * 3 + k) * kPhasesPerRun);
            }
        }
        for (int64_t ai = 0; ai < kNumAudParcels; ++ai) {
            const double v0 = sc.Ve[static_cast<size_t>(ai * 3 + 0)];
            const double v1 = sc.Ve[static_cast<size_t>(ai * 3 + 1)];
            const double v2 = sc.Ve[static_cast<size_t>(ai * 3 + 2)];
            for (int64_t r = 0; r < kNumRuns; ++r) {
                const double* h0 = sc.h_ar.data() + (r * 3 + 0) * kPhasesPerRun;
                const double* h1 = sc.h_ar.data() + (r * 3 + 1) * kPhasesPerRun;
                const double* h2 = sc.h_ar.data() + (r * 3 + 2) * kPhasesPerRun;
                double* edst = sc.e_aud.data() + (ai * kNumRuns + r) * kPhasesPerRun;
                for (int64_t t = 0; t < kPhasesPerRun; ++t) {
                    edst[t] = v0 * h0[t] + v1 * h1[t] + v2 * h2[t];
                }
            }
        }
    }

    // Idiosyncratic i[s][p][run][t] by scenario (N=0, A=1, B=2, C=3)
    auto iph_idx = [](int64_t s, int64_t p, int64_t r, int64_t t) -> size_t {
        return static_cast<size_t>(((s * kNumParcels + p) * kNumRuns + r) * kPhasesPerRun + t);
    };
    std::fill(sc.i_phase.begin(), sc.i_phase.end(), 0.0);

    if (scenario == 1 || scenario == 2) {
        // Array 9: j[s][run][3][135] AR
        const uint64_t s9 = stream_of(9);
        for (int64_t s = 0; s < kNumSubjects; ++s) {
            for (int64_t r = 0; r < kNumRuns; ++r) {
                for (int64_t k = 0; k < 3; ++k) {
                    const int64_t row_id = (s * kNumRuns + r) * 3 + k;
                    fill_ar_row(s9, static_cast<uint64_t>(row_id * kPhasesPerRun),
                                kPhasesPerRun, ar_scale,
                                sc.j_ar.data() + row_id * kPhasesPerRun);
                }
            }
        }
        if (scenario == 1) {
            // Scenario A: Array 8 Vi[s][5 AUD][3] row-normalised; i = sum_k Vi j_k in AUD, 0 in REST
            fill_rownorm_array(stream_of(8), kNumSubjects * kNumAudParcels, 3, sc.Vi.data());
            for (int64_t s = 0; s < kNumSubjects; ++s) {
                for (int64_t ai = 0; ai < kNumAudParcels; ++ai) {
                    const int p = kAudParcels[static_cast<size_t>(ai)];
                    const double* vi = sc.Vi.data() + (s * kNumAudParcels + ai) * 3;
                    for (int64_t r = 0; r < kNumRuns; ++r) {
                        const double* j0 = sc.j_ar.data() + ((s * kNumRuns + r) * 3 + 0) * kPhasesPerRun;
                        const double* j1 = sc.j_ar.data() + ((s * kNumRuns + r) * 3 + 1) * kPhasesPerRun;
                        const double* j2 = sc.j_ar.data() + ((s * kNumRuns + r) * 3 + 2) * kPhasesPerRun;
                        double* idst = sc.i_phase.data() + iph_idx(s, p, r, 0);
                        for (int64_t t = 0; t < kPhasesPerRun; ++t) {
                            idst[t] = vi[0] * j0[t] + vi[1] * j1[t] + vi[2] * j2[t];
                        }
                    }
                }
            }
        } else {
            // Scenario B: Array 10 Vb[s][p][3] row-normalised over all 200 parcels; i = sum_k Vb j_k everywhere
            fill_rownorm_array(stream_of(10), kNumSubjects * kNumParcels, 3, sc.Vb.data());
            for (int64_t s = 0; s < kNumSubjects; ++s) {
                for (int64_t p = 0; p < kNumParcels; ++p) {
                    const double* vb = sc.Vb.data() + (s * kNumParcels + p) * 3;
                    for (int64_t r = 0; r < kNumRuns; ++r) {
                        const double* j0 = sc.j_ar.data() + ((s * kNumRuns + r) * 3 + 0) * kPhasesPerRun;
                        const double* j1 = sc.j_ar.data() + ((s * kNumRuns + r) * 3 + 1) * kPhasesPerRun;
                        const double* j2 = sc.j_ar.data() + ((s * kNumRuns + r) * 3 + 2) * kPhasesPerRun;
                        double* idst = sc.i_phase.data() + iph_idx(s, p, r, 0);
                        for (int64_t t = 0; t < kPhasesPerRun; ++t) {
                            idst[t] = vb[0] * j0[t] + vb[1] * j1[t] + vb[2] * j2[t];
                        }
                    }
                }
            }
        }
    } else if (scenario == 3) {
        // Scenario C: Array 11 l[s][run][p][135] AR; i = l_p everywhere
        const uint64_t s11 = stream_of(11);
        for (int64_t s = 0; s < kNumSubjects; ++s) {
            for (int64_t r = 0; r < kNumRuns; ++r) {
                for (int64_t p = 0; p < kNumParcels; ++p) {
                    const uint64_t k_base =
                        static_cast<uint64_t>(((s * kNumRuns + r) * kNumParcels + p) * kPhasesPerRun);
                    fill_ar_row(s11, k_base, kPhasesPerRun, ar_scale,
                                sc.i_phase.data() + iph_idx(s, p, r, 0));
                }
            }
        }
    }

    // Array 5: u[s][run][p][600] AR; assemble x, y, TX, TXI and centre each per (s, p, run, q) over 135 phases
    {
        const uint64_t s5 = stream_of(5);
        std::array<double, kPhasesPerRun> raw_y{};
        std::array<double, kPhasesPerRun> raw_tx{};
        std::array<double, kPhasesPerRun> raw_txi{};

        for (int64_t s = 0; s < kNumSubjects; ++s) {
            for (int64_t r = 0; r < kNumRuns; ++r) {
                for (int64_t p = 0; p < kNumParcels; ++p) {
                    const uint64_t k_base =
                        static_cast<uint64_t>(((s * kNumRuns + r) * kNumParcels + p) * kArBlockLen);
                    fill_ar_row(s5, k_base, kArBlockLen, ar_scale, sc.ar600.data());

                    const int aslot = aud_slot[static_cast<size_t>(p)];
                    double G = 0.0, H = 0.0;
                    if (aslot >= 0) {
                        G = (s < 4) ? 0.20 : 0.06;
                        H = (scenario == 0) ? 0.0 : ((s < 4) ? 0.11 : 0.02);
                    } else {
                        G = 0.0;
                        H = (scenario == 2 || scenario == 3) ? 0.036 : 0.0;
                    }
                    const double root_G = std::sqrt(G);
                    const double root_H = std::sqrt(H);
                    const double root_X = std::sqrt(1.0 - G - H);

                    const double* wg_p = sc.Wg.data() + p * 10;
                    const double* ws_sp = sc.Ws.data() + (s * kNumParcels + p) * 10;
                    const double* e_ptr =
                        (aslot >= 0) ? (sc.e_aud.data() + (aslot * kNumRuns + r) * kPhasesPerRun) : nullptr;
                    const double* i_ptr = sc.i_phase.data() + iph_idx(s, p, r, 0);

                    for (int64_t q = 0; q < kNumReps; ++q) {
                        double sum_y = 0.0, sum_tx = 0.0, sum_txi = 0.0;
                        for (int64_t t = 0; t < kPhasesPerRun; ++t) {
                            double sg = 0.0, ss = 0.0;
                            for (int64_t f = 0; f < 10; ++f) {
                                sg += wg_p[f] * sc.a_sub[ab_sub_idx(s, r, f, q, t)];
                                ss += ws_sp[f] * sc.b_sub[ab_sub_idx(s, r, f, q, t)];
                            }
                            const double u_t = sc.ar600[static_cast<size_t>(kRepPeriod * q + t)];
                            const double x_t = (sg + root_w * ss + root_03 * u_t) / root_1_w_03;
                            const double e_t = (e_ptr != nullptr) ? e_ptr[t] : 0.0;
                            const double i_t = i_ptr[t];

                            const double v_tx = root_X * x_t;
                            const double v_txi = v_tx + root_H * i_t;
                            const double v_y = root_G * e_t + root_H * i_t + v_tx;

                            raw_tx[static_cast<size_t>(t)] = v_tx;
                            raw_txi[static_cast<size_t>(t)] = v_txi;
                            raw_y[static_cast<size_t>(t)] = v_y;

                            sum_tx += v_tx;
                            sum_txi += v_txi;
                            sum_y += v_y;
                        }
                        const double mu_tx = sum_tx / static_cast<double>(kPhasesPerRun);
                        const double mu_txi = sum_txi / static_cast<double>(kPhasesPerRun);
                        const double mu_y = sum_y / static_cast<double>(kPhasesPerRun);
                        const size_t dst_base = y_idx(s, p, r, q, 0);
                        for (int64_t t = 0; t < kPhasesPerRun; ++t) {
                            const size_t ti = static_cast<size_t>(t);
                            sc.tx_data[dst_base + ti] = raw_tx[ti] - mu_tx;
                            sc.txi_data[dst_base + ti] = raw_txi[ti] - mu_txi;
                            sc.y_data[dst_base + ti] = raw_y[ti] - mu_y;
                        }
                    }
                }
            }
        }
    }

    // TRIBE xT: Array 12 Vm[p][3] row-normalised; Array 13 m[run][3][135] AR
    fill_rownorm_array(stream_of(12), kNumParcels, 3, sc.Vm.data());
    {
        const uint64_t s13 = stream_of(13);
        for (int64_t r = 0; r < kNumRuns; ++r) {
            for (int64_t k = 0; k < 3; ++k) {
                const uint64_t k_base = static_cast<uint64_t>((r * 3 + k) * kPhasesPerRun);
                fill_ar_row(s13, k_base, kPhasesPerRun, ar_scale,
                            sc.m_ar.data() + (r * 3 + k) * kPhasesPerRun);
            }
        }
        const double root_1_rho2 = std::sqrt(1.0 - rho * rho);
        for (int64_t r = 0; r < kNumRuns; ++r) {
            const double* m0 = sc.m_ar.data() + (r * 3 + 0) * kPhasesPerRun;
            const double* m1 = sc.m_ar.data() + (r * 3 + 1) * kPhasesPerRun;
            const double* m2 = sc.m_ar.data() + (r * 3 + 2) * kPhasesPerRun;
            for (int64_t p = 0; p < kNumParcels; ++p) {
                const double* vm = sc.Vm.data() + p * 3;
                const int aslot = aud_slot[static_cast<size_t>(p)];
                const double* e_ptr =
                    (aslot >= 0) ? (sc.e_aud.data() + (aslot * kNumRuns + r) * kPhasesPerRun) : nullptr;
                double* xdst = sc.xT.data() + (r * kNumParcels + p) * kPhasesPerRun;
                double sum = 0.0;
                for (int64_t t = 0; t < kPhasesPerRun; ++t) {
                    const double M_t = vm[0] * m0[t] + vm[1] * m1[t] + vm[2] * m2[t];
                    const double val =
                        (e_ptr != nullptr) ? (rho * e_ptr[t] + root_1_rho2 * M_t) : M_t;
                    xdst[t] = val;
                    sum += val;
                }
                const double mu = sum / static_cast<double>(kPhasesPerRun);
                for (int64_t t = 0; t < kPhasesPerRun; ++t) {
                    xdst[t] -= mu;
                }
            }
        }
    }

    // Precompute ybar and EL regressor across all 5 subjects
    for (int64_t s = 0; s < kNumSubjects; ++s) {
        for (int64_t p = 0; p < kNumParcels; ++p) {
            for (int64_t r = 0; r < kNumRuns; ++r) {
                for (int64_t t = 0; t < kPhasesPerRun; ++t) {
                    double sum4 = 0.0;
                    for (int64_t q = 0; q < kNumReps; ++q) {
                        sum4 += sc.y_data[y_idx(s, p, r, q, t)];
                    }
                    sc.ybar[iph_idx(s, p, r, t)] = 0.25 * sum4;
                }
            }
        }
    }
    const double inv_other_s = 1.0 / static_cast<double>(kNumSubjects - 1);
    for (int64_t s = 0; s < kNumSubjects; ++s) {
        for (int64_t p = 0; p < kNumParcels; ++p) {
            for (int64_t r = 0; r < kNumRuns; ++r) {
                for (int64_t t = 0; t < kPhasesPerRun; ++t) {
                    double other_sum = 0.0;
                    for (int64_t sp = 0; sp < kNumSubjects; ++sp) {
                        if (sp != s) other_sum += sc.ybar[iph_idx(sp, p, r, t)];
                    }
                    sc.el_reg[iph_idx(s, p, r, t)] = other_sum * inv_other_s;
                }
            }
        }
    }

    // Pack halves helper for [5][200][6][4][135] buffer
    auto pack_halves = [](const std::vector<double>& src, int64_t s, double* ha, double* hb) {
        for (int64_t p = 0; p < kNumParcels; ++p) {
            for (int64_t rh = 0; rh < kRunsPerHalf; ++rh) {
                for (int64_t q = 0; q < kNumReps; ++q) {
                    const int64_t base_t = (rh * kNumReps + q) * kPhasesPerRun;
                    const size_t ba = y_idx(s, p, rh, q, 0);
                    const size_t bb = y_idx(s, p, rh + 3, q, 0);
                    for (int64_t t = 0; t < kPhasesPerRun; ++t) {
                        ha[p * kHalfSamples + base_t + t] = src[ba + static_cast<size_t>(t)];
                        hb[p * kHalfSamples + base_t + t] = src[bb + static_cast<size_t>(t)];
                    }
                }
            }
        }
    };

    sc.est_fc_valid.fill(true);

    // Compute 19,900-edge FC in Half A and Half B for all 11 estimators across the 5 subjects
    for (int64_t s = 0; s < kNumSubjects; ++s) {
        auto store_fc = [&](int est, const double* sa_buf, const double* sb_buf) {
            if (!sc.est_fc_valid[static_cast<size_t>(est)]) return;
            const bool ok_a = compute_fc_19900(
                sa_buf, sc.fc_a[static_cast<size_t>(est)].data() + s * kNumAllEdges, sc.w_fc);
            const bool ok_b = ok_a && compute_fc_19900(
                sb_buf, sc.fc_b[static_cast<size_t>(est)].data() + s * kNumAllEdges, sc.w_fc);
            if (!ok_b) sc.est_fc_valid[static_cast<size_t>(est)] = false;
        };

        // E0
        pack_halves(sc.y_data, s, sc.ya.data(), sc.yb.data());
        store_fc(kEstE0, sc.ya.data(), sc.yb.data());

        // ED
        for (int64_t p = 0; p < kNumParcels; ++p) {
            for (int64_t rh = 0; rh < kRunsPerHalf; ++rh) {
                for (int64_t t = 0; t < kPhasesPerRun; ++t) {
                    double sa = 0.0, sb = 0.0;
                    for (int64_t q = 0; q < kNumReps; ++q) {
                        sa += sc.y_data[y_idx(s, p, rh, q, t)];
                        sb += sc.y_data[y_idx(s, p, rh + 3, q, t)];
                    }
                    for (int64_t q = 0; q < kNumReps; ++q) {
                        const int64_t ti = (rh * kNumReps + q) * kPhasesPerRun + t;
                        const double va = sc.y_data[y_idx(s, p, rh, q, t)];
                        const double vb = sc.y_data[y_idx(s, p, rh + 3, q, t)];
                        sc.ra[static_cast<size_t>(p * kHalfSamples + ti)] = va - (sa - va) / 3.0;
                        sc.rb[static_cast<size_t>(p * kHalfSamples + ti)] = vb - (sb - vb) / 3.0;
                    }
                }
            }
        }
        store_fc(kEstED, sc.ra.data(), sc.rb.data());

        // EL
        for (int64_t p = 0; p < kNumParcels; ++p) {
            for (int64_t rh = 0; rh < kRunsPerHalf; ++rh) {
                const size_t ba = iph_idx(s, p, rh, 0);
                const size_t bb = iph_idx(s, p, rh + 3, 0);
                for (int64_t q = 0; q < kNumReps; ++q) {
                    const int64_t base_t = (rh * kNumReps + q) * kPhasesPerRun;
                    for (int64_t t = 0; t < kPhasesPerRun; ++t) {
                        sc.xa[static_cast<size_t>(p * kHalfSamples + base_t + t)] =
                            sc.el_reg[ba + static_cast<size_t>(t)];
                        sc.xb[static_cast<size_t>(p * kHalfSamples + base_t + t)] =
                            sc.el_reg[bb + static_cast<size_t>(t)];
                    }
                }
            }
        }
        if (crossfit_residual_200(sc.ya.data(), sc.xa.data(), sc.yb.data(), sc.xb.data(),
                                  sc.ra.data(), sc.rb.data(), sc.za, sc.zb)) {
            store_fc(kEstEL, sc.ra.data(), sc.rb.data());
        } else {
            sc.est_fc_valid[kEstEL] = false;
        }

        // ET (k = 0) and N1..N5 (k = 1..5)
        for (int k = 0; k <= 5; ++k) {
            const int est = (k == 0) ? kEstET : (kEstN1 + (k - 1));
            for (int64_t p = 0; p < kNumParcels; ++p) {
                for (int64_t rh = 0; rh < kRunsPerHalf; ++rh) {
                    const int64_t src_a = (rh + k) % kNumRuns;
                    const int64_t src_b = (rh + 3 + k) % kNumRuns;
                    const double* pa = sc.xT.data() + (src_a * kNumParcels + p) * kPhasesPerRun;
                    const double* pb = sc.xT.data() + (src_b * kNumParcels + p) * kPhasesPerRun;
                    for (int64_t q = 0; q < kNumReps; ++q) {
                        const int64_t base_t = (rh * kNumReps + q) * kPhasesPerRun;
                        for (int64_t t = 0; t < kPhasesPerRun; ++t) {
                            sc.xa[static_cast<size_t>(p * kHalfSamples + base_t + t)] = pa[t];
                            sc.xb[static_cast<size_t>(p * kHalfSamples + base_t + t)] = pb[t];
                        }
                    }
                }
            }
            if (crossfit_residual_200(sc.ya.data(), sc.xa.data(), sc.yb.data(), sc.xb.data(),
                                      sc.ra.data(), sc.rb.data(), sc.za, sc.zb)) {
                store_fc(est, sc.ra.data(), sc.rb.data());
            } else {
                sc.est_fc_valid[static_cast<size_t>(est)] = false;
            }
        }

        // TX (no residual step)
        pack_halves(sc.tx_data, s, sc.ra.data(), sc.rb.data());
        store_fc(kEstTX, sc.ra.data(), sc.rb.data());

        // TXI (no residual step)
        pack_halves(sc.txi_data, s, sc.ra.data(), sc.rb.data());
        store_fc(kEstTXI, sc.ra.data(), sc.rb.data());
    }

    ReplicateOutput out;
    out.cell = cell;
    out.rep = rep;

    for (int est = 0; est < kNumSimEstimators; ++est) {
        if (!sc.est_fc_valid[static_cast<size_t>(est)]) continue;
        const double* fa = sc.fc_a[static_cast<size_t>(est)].data();
        const double* fb = sc.fc_b[static_cast<size_t>(est)].data();

        IdiffMetrics m_all = evaluate_idiff_all(fa, fb, kNumSubjects, sc.fz_a, sc.fz_b);
        if (m_all.valid) {
            out.all_ok[static_cast<size_t>(est)] = true;
            out.all_idiff[static_cast<size_t>(est)] = m_all.idiff;
            if (est == kEstE0) {
                out.all_e0_ok = true;
                out.all_iself = m_all.iself;
                out.all_iothers = m_all.iothers;
            }
        }

        IdiffMetrics m_aud = evaluate_idiff_subset(
            fa, fb, kNumSubjects, aud_edges, sc.sub_a, sc.sub_b, sc.fz_a, sc.fz_b);
        if (m_aud.valid) {
            out.aud_ok[static_cast<size_t>(est)] = true;
            out.aud_idiff[static_cast<size_t>(est)] = m_aud.idiff;
            if (est == kEstE0) {
                out.aud_e0_ok = true;
                out.aud_iself = m_aud.iself;
                out.aud_iothers = m_aud.iothers;
            }
        }
    }

    // J1..J5 and K1..K4 on AUD parcels pooled (§4 + Amendment 1, divisor = 1.0; scale invariant)
    const AudVarianceComponents vc = compute_aud_vc(sc.y_data.data(), 1.0);
    out.j_ok = vc.J_valid;
    out.j_val = vc.J;
    out.k4_ok = vc.K4_valid;
    out.k4_val = vc.K4;

    return out;
}

int run_simulation_mode(const fs::path& out_tsv, int64_t n_reps) {
    if (n_reps < 1 || n_reps > 10000) {
        die("invalid replicate count per cell: " + std::to_string(n_reps));
    }
    const int n_threads = get_thread_budget();
    const int64_t total_tasks = kNumCells * n_reps;

    std::printf("[g0low_cpp] mode=sim out_tsv=%s cells=%lld reps_per_cell=%lld total_rows=%lld threads=%d\n",
                out_tsv.string().c_str(),
                static_cast<long long>(kNumCells),
                static_cast<long long>(n_reps),
                static_cast<long long>(total_tasks),
                n_threads);
    std::fflush(stdout);

    const auto aud_slot = make_aud_slot_table();
    const auto aud_edges = build_aud_edge_indices();
    std::vector<ReplicateOutput> results(static_cast<size_t>(total_tasks));

    int64_t next_task = 0;
    std::mutex mtx;
    auto worker = [&]() {
        SimWorkerScratch scratch;
        while (true) {
            int64_t task = -1;
            {
                std::lock_guard<std::mutex> lk(mtx);
                if (next_task < total_tasks) task = next_task++;
            }
            if (task < 0) break;
            const int cell = static_cast<int>(task / n_reps);
            const int rep = static_cast<int>(task % n_reps);
            results[static_cast<size_t>(task)] =
                simulate_replicate(cell, rep, aud_slot, aud_edges, scratch);
        }
    };

    const int nw = static_cast<int>(std::min<int64_t>(n_threads, total_tasks));
    std::vector<std::thread> pool;
    pool.reserve(static_cast<size_t>(nw));
    for (int t = 0; t < nw; ++t) pool.emplace_back(worker);
    for (auto& th : pool) th.join();

    // Emit TSV sorted by cell then replicate (§5 + Amendment 1: 37 columns)
    std::ostringstream oss;
    oss << "cell\trep"
        << "\tALL.E0\tALL.ET\tALL.EL\tALL.ED\tALL.N1\tALL.N2\tALL.N3\tALL.N4\tALL.N5\tALL.TX\tALL.TXI"
        << "\tAUD.E0\tAUD.ET\tAUD.EL\tAUD.ED\tAUD.N1\tAUD.N2\tAUD.N3\tAUD.N4\tAUD.N5\tAUD.TX\tAUD.TXI"
        << "\tALL.iself\tALL.iothers\tAUD.iself\tAUD.iothers"
        << "\tJ1\tJ2\tJ3\tJ4\tJ5"
        << "\tK1\tK2\tK3\tK4\n";

    auto emit_opt = [&](bool ok, double val) {
        oss << '\t' << (ok ? fmt_f64(val) : "NA");
    };

    for (int64_t idx = 0; idx < total_tasks; ++idx) {
        const auto& r = results[static_cast<size_t>(idx)];
        oss << r.cell << '\t' << r.rep;
        for (int e = 0; e < kNumSimEstimators; ++e) {
            emit_opt(r.all_ok[static_cast<size_t>(e)], r.all_idiff[static_cast<size_t>(e)]);
        }
        for (int e = 0; e < kNumSimEstimators; ++e) {
            emit_opt(r.aud_ok[static_cast<size_t>(e)], r.aud_idiff[static_cast<size_t>(e)]);
        }
        emit_opt(r.all_e0_ok, r.all_iself);
        emit_opt(r.all_e0_ok, r.all_iothers);
        emit_opt(r.aud_e0_ok, r.aud_iself);
        emit_opt(r.aud_e0_ok, r.aud_iothers);
        for (int s = 0; s < kNumSubjects; ++s) {
            emit_opt(r.j_ok[static_cast<size_t>(s)], r.j_val[static_cast<size_t>(s)]);
        }
        for (int s = 0; s < 4; ++s) {
            emit_opt(r.k4_ok[static_cast<size_t>(s)], r.k4_val[static_cast<size_t>(s)]);
        }
        oss << '\n';
    }

    if (out_tsv.has_parent_path() && !out_tsv.parent_path().empty()) {
        fs::create_directories(out_tsv.parent_path());
    }
    std::ofstream ofs(out_tsv, std::ios::binary | std::ios::trunc);
    if (!ofs) die("cannot open output TSV for writing: " + out_tsv.string());
    const std::string payload = oss.str();
    ofs.write(payload.data(), static_cast<std::streamsize>(payload.size()));
    if (!ofs) die("failed writing output TSV: " + out_tsv.string());
    ofs.close();

    std::printf("[g0low_cpp] wrote %lld rows (+ header) to %s\n",
                static_cast<long long>(total_tasks), out_tsv.string().c_str());
    return 0;
}

// ---------------------------------------------------------------------------
// Mode 2: Variance Mode `vc <BASE> <out.tsv>` (Contract §6, reusing q4.cpp DT)
// ---------------------------------------------------------------------------

std::vector<uint8_t> read_binary_file(const fs::path& p) {
    std::ifstream ifs(p, std::ios::binary | std::ios::ate);
    if (!ifs) die("cannot open file: " + p.string());
    std::streamsize sz = ifs.tellg();
    if (sz < 0) die("cannot stat file size: " + p.string());
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    if (sz > 0 && !ifs.read(reinterpret_cast<char*>(buf.data()), sz)) {
        die("failed reading file: " + p.string());
    }
    return buf;
}

std::string read_text_file(const fs::path& p) {
    auto bytes = read_binary_file(p);
    return std::string(reinterpret_cast<const char*>(bytes.data()), bytes.size());
}

inline int32_t be32(const uint8_t* p) {
    uint32_t u = (static_cast<uint32_t>(p[0]) << 24) |
                 (static_cast<uint32_t>(p[1]) << 16) |
                 (static_cast<uint32_t>(p[2]) << 8) |
                 static_cast<uint32_t>(p[3]);
    return static_cast<int32_t>(u);
}

struct AnnotTableEntry {
    int32_t id = 0;
    std::string name;
    int32_t colour = 0;
};

struct ParsedAnnot {
    int64_t n_vertices = 0;
    std::vector<AnnotTableEntry> entries;
    std::vector<int32_t> vertex_label;
};

ParsedAnnot parse_annot_file(const fs::path& path) {
    std::vector<uint8_t> raw = read_binary_file(path);
    const size_t n = raw.size();
    if (n < 4) refuse("annot too short: " + path.string());
    const int32_t nv = be32(raw.data());
    if (nv <= 0 || nv > 1000000) refuse("annot invalid nv: " + path.string());
    const size_t tab = 4 + static_cast<size_t>(nv) * 8;
    if (tab + 16 > n) refuse("annot truncated before table: " + path.string());
    if (be32(raw.data() + tab) != 1 || be32(raw.data() + tab + 4) != -2) {
        refuse("annot unsupported colortable version: " + path.string());
    }
    const int32_t max_struct = be32(raw.data() + tab + 8);
    const int32_t flen = be32(raw.data() + tab + 12);
    if (max_struct <= 0 || max_struct > 4096 || flen < 0 ||
        tab + 16 + static_cast<size_t>(flen) + 4 > n) {
        refuse("annot invalid header fields: " + path.string());
    }
    size_t p = tab + 16 + static_cast<size_t>(flen);
    const int32_t n_entries = be32(raw.data() + p);
    p += 4;
    if (n_entries <= 0 || n_entries > 1024) {
        refuse("annot invalid n_entries: " + path.string());
    }

    ParsedAnnot out;
    out.n_vertices = nv;
    out.entries.reserve(static_cast<size_t>(n_entries));
    for (int32_t e = 0; e < n_entries; ++e) {
        if (p + 8 > n) refuse("annot truncated entry header: " + path.string());
        int32_t id = be32(raw.data() + p);
        int32_t nlen = be32(raw.data() + p + 4);
        if (id < 0 || id >= max_struct || nlen < 0 ||
            p + 8 + static_cast<size_t>(nlen) + 16 > n) {
            refuse("annot invalid entry bounds: " + path.string());
        }
        std::string name(reinterpret_cast<const char*>(raw.data() + p + 8),
                         static_cast<size_t>(nlen));
        while (!name.empty() && name.back() == '\0') name.pop_back();
        p += 8 + static_cast<size_t>(nlen);
        int32_t r = be32(raw.data() + p);
        int32_t g = be32(raw.data() + p + 4);
        int32_t b = be32(raw.data() + p + 8);
        if (r < 0 || r > 255 || g < 0 || g > 255 || b < 0 || b > 255) {
            refuse("annot invalid RGB: " + path.string());
        }
        int32_t colour = r | (g << 8) | (b << 16);
        p += 16;
        out.entries.push_back(AnnotTableEntry{id, std::move(name), colour});
    }
    if (p != n) refuse("annot trailing bytes: " + path.string());

    out.vertex_label.assign(static_cast<size_t>(nv), -2);
    for (int32_t v = 0; v < nv; ++v) {
        int32_t vno = be32(raw.data() + 4 + static_cast<size_t>(v) * 8);
        int32_t code = be32(raw.data() + 8 + static_cast<size_t>(v) * 8);
        if (vno < 0 || vno >= nv) refuse("annot vertex out of range: " + path.string());
        if (out.vertex_label[static_cast<size_t>(vno)] != -2) {
            refuse("annot duplicate vertex: " + path.string());
        }
        int32_t hit = -1;
        int32_t hits = 0;
        for (int32_t e = 0; e < n_entries; ++e) {
            if (out.entries[static_cast<size_t>(e)].colour == code) {
                hit = out.entries[static_cast<size_t>(e)].id;
                ++hits;
            }
        }
        if (hits > 1) hit = -1;
        out.vertex_label[static_cast<size_t>(vno)] = hit;
    }
    return out;
}

struct ParcelDef {
    std::string name;
    int network_idx = -1;
    bool is_aud = false;
    std::vector<int32_t> vertices;
};

int parse_schaefer_network(std::string_view entry_name, const fs::path& path) {
    constexpr std::string_view p_lh = "7Networks_LH_";
    constexpr std::string_view p_rh = "7Networks_RH_";
    std::string_view rest;
    if (entry_name.starts_with(p_lh)) rest = entry_name.substr(p_lh.size());
    else if (entry_name.starts_with(p_rh)) rest = entry_name.substr(p_rh.size());
    else die("unexpected Schaefer parcel name '" + std::string(entry_name) + "' in " + path.string());
    size_t us = rest.find('_');
    std::string_view net = (us == std::string_view::npos) ? rest : rest.substr(0, us);
    for (size_t i = 0; i < kNetworkNames.size(); ++i) {
        if (net == kNetworkNames[i]) return static_cast<int>(i);
    }
    die("unknown Schaefer network '" + std::string(net) + "' in " + path.string());
}

std::vector<ParcelDef> load_atlas_parcels(const fs::path& root) {
    const fs::path label_dir =
        root / "images/fmriprep-25.2.8/opt/freesurfer/subjects/fsaverage5/label";
    const fs::path schaefer_dir = root / "data/schaefer2018-200-fsaverage5";

    ParsedAnnot aparc_lh = parse_annot_file(label_dir / "lh.aparc.a2009s.annot");
    ParsedAnnot aparc_rh = parse_annot_file(label_dir / "rh.aparc.a2009s.annot");
    ParsedAnnot sch_lh =
        parse_annot_file(schaefer_dir / "lh.Schaefer2018_200Parcels_7Networks_order.annot");
    ParsedAnnot sch_rh =
        parse_annot_file(schaefer_dir / "rh.Schaefer2018_200Parcels_7Networks_order.annot");

    if (aparc_lh.n_vertices != kHemiVertices || aparc_rh.n_vertices != kHemiVertices ||
        sch_lh.n_vertices != kHemiVertices || sch_rh.n_vertices != kHemiVertices) {
        refuse("annot vertex count mismatch (expected 10242 per hemisphere)");
    }

    const std::array<std::string_view, 5> stp_names = {
        "G_temp_sup-G_T_transv",
        "S_temporal_transverse",
        "G_temp_sup-Plan_tempo",
        "G_temp_sup-Plan_polar",
        "G_temp_sup-Lateral"
    };
    std::vector<uint8_t> is_stp(kTotalVertices, 0);
    auto mark_stp = [&](const ParsedAnnot& ap, int32_t v_off) {
        std::vector<int32_t> stp_ids;
        for (const auto& e : ap.entries) {
            for (auto nm : stp_names) {
                if (e.name == nm) stp_ids.push_back(e.id);
            }
        }
        if (stp_ids.size() != 5) {
            die("expected 5 superior temporal plane labels in aparc.a2009s.annot");
        }
        for (int32_t v = 0; v < kHemiVertices; ++v) {
            int32_t lab = ap.vertex_label[static_cast<size_t>(v)];
            for (int32_t sid : stp_ids) {
                if (lab == sid) {
                    is_stp[static_cast<size_t>(v_off + v)] = 1;
                    break;
                }
            }
        }
    };
    mark_stp(aparc_lh, 0);
    mark_stp(aparc_rh, static_cast<int32_t>(kHemiVertices));

    std::vector<ParcelDef> parcels;
    parcels.reserve(kNumParcels);

    auto add_schaefer_hemi = [&](const ParsedAnnot& sch, int32_t v_off, const fs::path& p) {
        int added = 0;
        for (const auto& e : sch.entries) {
            if (e.id == 0 || e.name == "Background+FreeSurfer_Defined_Medial_Wall" ||
                e.name == "Unknown" || e.name == "Medial_wall") {
                continue;
            }
            int p_idx = static_cast<int>(parcels.size());
            char buf[16];
            std::snprintf(buf, sizeof(buf), "P%03d", p_idx + 1);
            ParcelDef pd;
            pd.name = buf;
            pd.network_idx = parse_schaefer_network(e.name, p);
            int stp_cnt = 0;
            for (int32_t v = 0; v < kHemiVertices; ++v) {
                if (sch.vertex_label[static_cast<size_t>(v)] == e.id) {
                    int32_t gv = v_off + v;
                    pd.vertices.push_back(gv);
                    stp_cnt += is_stp[static_cast<size_t>(gv)];
                }
            }
            if (pd.vertices.empty()) {
                die("Schaefer parcel " + pd.name + " has zero vertices");
            }
            pd.is_aud = (2 * stp_cnt >= static_cast<int>(pd.vertices.size()));
            parcels.push_back(std::move(pd));
            ++added;
        }
        if (added != 100) {
            die("expected 100 Schaefer parcels in " + p.string() + ", got " + std::to_string(added));
        }
    };

    add_schaefer_hemi(sch_lh, 0,
                      schaefer_dir / "lh.Schaefer2018_200Parcels_7Networks_order.annot");
    add_schaefer_hemi(sch_rh, static_cast<int32_t>(kHemiVertices),
                      schaefer_dir / "rh.Schaefer2018_200Parcels_7Networks_order.annot");

    std::vector<int> detected_aud;
    for (int p = 0; p < kNumParcels; ++p) {
        if (parcels[static_cast<size_t>(p)].is_aud) detected_aud.push_back(p);
    }
    if (detected_aud.size() != kAudParcels.size() ||
        !std::equal(detected_aud.begin(), detected_aud.end(), kAudParcels.begin())) {
        die("AUD parcel set from aparc.a2009s disagrees with {P015, P016, P044, P116, P117}");
    }
    return parcels;
}

inline bool is_xml_json_space(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

struct SurfaceTiming {
    double tr = 0.0;
    double start = 0.0;
};

bool find_json_top_number(std::string_view text, std::string_view key, std::string_view& out_span) {
    const size_t n = text.size();
    size_t i = 0;
    int depth = 0;
    bool have = false;
    while (i < n) {
        char c = text[i];
        if (c == '"') {
            size_t a = i + 1;
            size_t b = a;
            while (b < n && text[b] != '"') {
                if (text[b] == '\\') ++b;
                ++b;
            }
            if (b >= n) return false;
            i = b + 1;
            if (depth == 1 && text.substr(a, b - a) == key) {
                size_t j = i;
                while (j < n && is_xml_json_space(text[j])) ++j;
                if (j < n && text[j] == ':') {
                    ++j;
                    while (j < n && is_xml_json_space(text[j])) ++j;
                    size_t k = j;
                    while (k < n && text[k] != ',' && text[k] != '}' &&
                           !is_xml_json_space(text[k])) {
                        ++k;
                    }
                    if (have) return false;
                    out_span = text.substr(j, k - j);
                    have = true;
                    i = k;
                }
            }
        } else {
            if (c == '{' || c == '[') ++depth;
            else if (c == '}' || c == ']') --depth;
            ++i;
        }
    }
    return have;
}

bool parse_strict_double(std::string_view sp, double& out) {
    if (sp.empty()) return false;
    int digits = 0;
    for (char c : sp) {
        if (c >= '0' && c <= '9') ++digits;
        else if (c != '+' && c != '-' && c != '.' && c != 'e' && c != 'E') return false;
    }
    if (digits == 0) return false;
    std::string tmp(sp);
    char* endp = nullptr;
    errno = 0;
    double v = std::strtod(tmp.c_str(), &endp);
    if (errno != 0 || endp != tmp.c_str() + tmp.size() || !std::isfinite(v)) return false;
    out = v;
    return true;
}

SurfaceTiming parse_sidecar_timing(const fs::path& json_path) {
    std::string text = read_text_file(json_path);
    std::string_view rt_sp, st_sp;
    if (!find_json_top_number(text, "RepetitionTime", rt_sp) ||
        !find_json_top_number(text, "StartTime", st_sp)) {
        refuse("missing RepetitionTime or StartTime in sidecar: " + json_path.string());
    }
    double tr = 0.0, t0 = 0.0;
    if (!parse_strict_double(rt_sp, tr) || !parse_strict_double(st_sp, t0)) {
        refuse("non-numeric RepetitionTime or StartTime in sidecar: " + json_path.string());
    }
    if (!(tr > 0.0) || !(tr < 100.0) || !(t0 >= 0.0) || !(t0 < tr)) {
        refuse("implausible RepetitionTime or StartTime in sidecar: " + json_path.string());
    }
    return SurfaceTiming{tr, t0};
}

inline int b64_val(unsigned char c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
}

bool tag_is(std::string_view text, size_t i, std::string_view open) {
    if (i + open.size() >= text.size()) return false;
    if (text.substr(i, open.size()) != open) return false;
    char c = text[i + open.size()];
    return is_xml_json_space(c) || c == '/' || c == '>';
}

size_t find_tag_end(std::string_view text, size_t from) {
    const size_t n = text.size();
    char quote = 0;
    int bracket_depth = 0;
    bool is_doctype = (from + 9 <= n && text.substr(from, 9) == "<!DOCTYPE");
    for (size_t i = from; i < n; ++i) {
        char c = text[i];
        if (quote != 0) {
            if (c == quote) quote = 0;
        } else if (c == '"' || c == '\'') {
            quote = c;
        } else if (is_doctype && c == '[') {
            ++bracket_depth;
        } else if (is_doctype && c == ']' && bracket_depth > 0) {
            --bracket_depth;
        } else if (c == '>' && bracket_depth == 0) {
            return i;
        }
    }
    return std::string_view::npos;
}

bool attr_value(std::string_view text, size_t from, size_t to,
                std::string_view name, std::string_view& out) {
    size_t i = from;
    while (i < to) {
        char c = text[i];
        if (c == '"' || c == '\'') {
            ++i;
            while (i < to && text[i] != c) ++i;
        } else if (is_xml_json_space(c) &&
                   i + 1 + name.size() <= to &&
                   text.substr(i + 1, name.size()) == name) {
            size_t j = i + 1 + name.size();
            while (j < to && is_xml_json_space(text[j])) ++j;
            if (j < to && text[j] == '=') {
                ++j;
                while (j < to && is_xml_json_space(text[j])) ++j;
                if (j < to && (text[j] == '"' || text[j] == '\'')) {
                    char q = text[j];
                    size_t a = j + 1;
                    size_t b = a;
                    while (b < to && text[b] != q) ++b;
                    if (b < to) {
                        out = text.substr(a, b - a);
                        return true;
                    }
                }
            }
        }
        ++i;
    }
    return false;
}

bool parse_nonneg_int(std::string_view sp, int64_t& out) {
    if (sp.empty() || sp.size() > 12) return false;
    int64_t v = 0;
    for (char c : sp) {
        if (c < '0' || c > '9') return false;
        v = v * 10 + (c - '0');
    }
    out = v;
    return true;
}

size_t decode_base64_until_lt(std::string_view text, size_t from,
                              std::vector<uint8_t>& out, const fs::path& path) {
    out.clear();
    const size_t n = text.size();
    uint32_t acc = 0;
    int nchar = 0;
    int pad = 0;
    for (size_t i = from; i < n; ++i) {
        unsigned char c = static_cast<unsigned char>(text[i]);
        if (c == '<') {
            if (nchar != 0) refuse("malformed base64 length in " + path.string());
            return i;
        }
        if (!is_xml_json_space(static_cast<char>(c))) {
            if (c == '=') {
                if (nchar < 2) refuse("malformed base64 padding in " + path.string());
                ++pad;
                acc <<= 6;
            } else {
                int v = b64_val(c);
                if (v < 0 || pad > 0) refuse("invalid base64 character in " + path.string());
                acc = (acc << 6) | static_cast<uint32_t>(v);
            }
            ++nchar;
            if (nchar == 4) {
                if (pad > 2) refuse("excess base64 padding in " + path.string());
                int take = 3 - pad;
                out.push_back(static_cast<uint8_t>((acc >> 16) & 0xFFu));
                if (take > 1) out.push_back(static_cast<uint8_t>((acc >> 8) & 0xFFu));
                if (take > 2) out.push_back(static_cast<uint8_t>(acc & 0xFFu));
                acc = 0;
                nchar = 0;
            }
        }
    }
    refuse("unterminated <Data> base64 payload in " + path.string());
}

void inflate_exact(const std::vector<uint8_t>& compressed,
                   std::vector<uint8_t>& raw_out,
                   size_t expected_bytes,
                   const fs::path& path) {
    raw_out.resize(expected_bytes);
    z_stream strm{};
    strm.next_in = const_cast<Bytef*>(reinterpret_cast<const Bytef*>(compressed.data()));
    strm.avail_in = static_cast<uInt>(compressed.size());
    if (static_cast<size_t>(strm.avail_in) != compressed.size()) {
        refuse("compressed array exceeds zlib uInt in " + path.string());
    }
    if (inflateInit2(&strm, 15 + 32) != Z_OK) {
        die("inflateInit2 failed for " + path.string());
    }
    strm.next_out = reinterpret_cast<Bytef*>(raw_out.data());
    strm.avail_out = static_cast<uInt>(expected_bytes);

    int ret = inflate(&strm, Z_FINISH);
    size_t produced = expected_bytes - static_cast<size_t>(strm.avail_out);
    uInt leftover_in = strm.avail_in;
    inflateEnd(&strm);

    if (ret != Z_STREAM_END || produced != expected_bytes || leftover_in != 0) {
        refuse("zlib/gzip inflate failed or length mismatch in " + path.string());
    }
}

void parse_gifti_func_into(const fs::path& path, double* dest, int64_t v_offset) {
    std::string text_str = read_text_file(path);
    std::string_view text(text_str);
    const size_t n = text.size();

    int64_t declared = -1;
    int64_t arr = 0;
    bool in_array = false;
    bool have_data = false;
    bool closed = false;

    std::vector<uint8_t> compressed;
    compressed.reserve(65536);
    std::vector<uint8_t> inflated;
    inflated.reserve(static_cast<size_t>(kHemiVertices) * 4);

    size_t i = 0;
    while (i < n && !closed) {
        if (text[i] != '<') {
            ++i;
        } else if (i + 4 <= n && text.substr(i, 4) == "<!--") {
            size_t e = text.find("-->", i + 4);
            if (e == std::string_view::npos) refuse("unterminated XML comment in " + path.string());
            i = e + 3;
        } else if (i + 9 <= n && text.substr(i, 9) == "<![CDATA[") {
            size_t e = text.find("]]>", i + 9);
            if (e == std::string_view::npos) refuse("unterminated CDATA in " + path.string());
            i = e + 3;
        } else {
            size_t e = find_tag_end(text, i);
            if (e == std::string_view::npos) refuse("unterminated XML tag in " + path.string());
            if (tag_is(text, i, "<GIFTI")) {
                if (declared >= 0) refuse("duplicate <GIFTI> tag in " + path.string());
                std::string_view sp;
                if (!attr_value(text, i, e, "NumberOfDataArrays", sp) ||
                    !parse_nonneg_int(sp, declared) || declared != kNumVolumes) {
                    refuse("invalid NumberOfDataArrays (expected 410) in " + path.string());
                }
            } else if (tag_is(text, i, "<DataArray")) {
                if (declared < 0 || in_array || arr >= declared) {
                    refuse("unexpected <DataArray> in " + path.string());
                }
                std::string_view intent, dtype, enc, endian, ndim, dim0_sp;
                int64_t dim0 = -1;
                if (!attr_value(text, i, e, "Intent", intent) ||
                    intent != "NIFTI_INTENT_TIME_SERIES" ||
                    !attr_value(text, i, e, "DataType", dtype) ||
                    dtype != "NIFTI_TYPE_FLOAT32" ||
                    !attr_value(text, i, e, "Encoding", enc) ||
                    enc != "GZipBase64Binary" ||
                    !attr_value(text, i, e, "Endian", endian) ||
                    endian != "LittleEndian" ||
                    !attr_value(text, i, e, "Dimensionality", ndim) ||
                    ndim != "1" ||
                    !attr_value(text, i, e, "Dim0", dim0_sp) ||
                    !parse_nonneg_int(dim0_sp, dim0) ||
                    dim0 != kHemiVertices) {
                    refuse("unsupported DataArray attributes in " + path.string());
                }
                in_array = true;
                have_data = false;
            } else if (tag_is(text, i, "<Data")) {
                if (!in_array || have_data) refuse("unexpected <Data> in " + path.string());
                size_t lt_pos = decode_base64_until_lt(text, e + 1, compressed, path);
                inflate_exact(compressed, inflated,
                              static_cast<size_t>(kHemiVertices) * 4, path);
                for (int64_t v = 0; v < kHemiVertices; ++v) {
                    size_t p = static_cast<size_t>(v) * 4;
                    uint32_t bits = static_cast<uint32_t>(inflated[p]) |
                                    (static_cast<uint32_t>(inflated[p + 1]) << 8) |
                                    (static_cast<uint32_t>(inflated[p + 2]) << 16) |
                                    (static_cast<uint32_t>(inflated[p + 3]) << 24);
                    if (((bits >> 23) & 0xFFu) == 0xFFu) {
                        refuse("non-finite GIfTI value in file: " + path.string() +
                               " (array " + std::to_string(arr) + ", vertex " +
                               std::to_string(v) + ")");
                    }
                    float fv = std::bit_cast<float>(bits);
                    dest[(v_offset + v) * kNumVolumes + arr] = static_cast<double>(fv);
                }
                have_data = true;
                i = lt_pos;
                continue;
            } else if (tag_is(text, i, "</DataArray")) {
                if (!in_array || !have_data) refuse("malformed </DataArray> in " + path.string());
                in_array = false;
                ++arr;
            } else if (tag_is(text, i, "</GIFTI")) {
                closed = true;
            }
            i = e + 1;
        }
    }
    if (!closed || in_array || arr != declared) {
        refuse("incomplete GIfTI structure in " + path.string());
    }
}

void surface_align_585(const double* data, int64_t v_begin, int64_t v_end,
                       int64_t n_samples, double* out_585,
                       double tr, double start, double rate, double offset, double first) {
    const double lag = first + offset - start;
    if (!(tr > 0.0) || !(rate > 0.0) || !(lag >= 0.0)) {
        refuse("invalid surface_align grid parameters");
    }
    const double last = static_cast<double>(n_samples - 1);
    int64_t n_out = 0;
    while ((static_cast<double>(n_out) / rate + lag) / tr <= last) {
        ++n_out;
    }
    if (n_out < kAlignedSamples) {
        refuse("surface_align produced fewer than 585 samples (" + std::to_string(n_out) + ")");
    }
    for (int64_t j = 0; j < kAlignedSamples; ++j) {
        double x = (static_cast<double>(j) / rate + lag) / tr;
        int64_t k = static_cast<int64_t>(x);
        if (k > n_samples - 2) k = n_samples - 2;
        double w = x - static_cast<double>(k);
        double w0 = 1.0 - w;
        for (int64_t v = v_begin; v < v_end; ++v) {
            const double* vrow = data + v * n_samples;
            out_585[v * kAlignedSamples + j] = w0 * vrow[k] + w * vrow[k + 1];
        }
    }
}

int run_vc_mode(const fs::path& root, const fs::path& out_tsv) {
    const int n_threads = get_thread_budget();
    std::printf("[g0low_cpp] mode=vc BASE=%s out_tsv=%s threads=%d\n",
                root.string().c_str(), out_tsv.string().c_str(), n_threads);
    std::fflush(stdout);

    const std::vector<ParcelDef> parcels = load_atlas_parcels(root);

    const size_t y_total_len =
        static_cast<size_t>(kNumSubjects * kNumParcels * kNumRuns * kNumReps * kPhasesPerRun);
    std::vector<double> y_dt(y_total_len, 0.0);
    std::array<std::string, kNumSubjects * kNumRuns> run_logs;

    auto process_subject_run = [&](int64_t s, int64_t r) {
        char sub_tag[32], run_tag[32];
        std::snprintf(sub_tag, sizeof(sub_tag), "sub-00%lld", static_cast<long long>(s + 1));
        std::snprintf(run_tag, sizeof(run_tag), "run-0%lld", static_cast<long long>(r + 1));
        const fs::path func_dir = root / "derivatives/fmriprep-25.2.8" / sub_tag / "func";

        const std::string pfx_l =
            std::string(sub_tag) + "_task-Test_" + run_tag + "_hemi-L_space-fsaverage5_bold";
        const std::string pfx_r =
            std::string(sub_tag) + "_task-Test_" + run_tag + "_hemi-R_space-fsaverage5_bold";

        const fs::path gii_l = func_dir / (pfx_l + ".func.gii");
        const fs::path json_l = func_dir / (pfx_l + ".json");
        const fs::path gii_r = func_dir / (pfx_r + ".func.gii");
        const fs::path json_r = func_dir / (pfx_r + ".json");

        const SurfaceTiming tim_l = parse_sidecar_timing(json_l);
        const SurfaceTiming tim_r = parse_sidecar_timing(json_r);

        std::vector<double> raw_vol(static_cast<size_t>(kTotalVertices * kNumVolumes));
        parse_gifti_func_into(gii_l, raw_vol.data(), 0);
        parse_gifti_func_into(gii_r, raw_vol.data(), kHemiVertices);

        std::vector<uint8_t> is_const(kTotalVertices, 0);
        std::vector<double> raw_mean(kTotalVertices, 0.0);
        std::vector<double> raw_peak(kTotalVertices, 0.0);
        int64_t n_const_l = 0, n_const_r = 0;

        for (int64_t v = 0; v < kTotalVertices; ++v) {
            const double* row = raw_vol.data() + v * kNumVolumes;
            double sum = 0.0, peak = 0.0;
            for (int64_t t = 0; t < kNumVolumes; ++t) {
                double y = row[t];
                sum += y;
                double a = std::abs(y);
                if (a > peak) peak = a;
            }
            const double mu = sum / static_cast<double>(kNumVolumes);
            double ss = 0.0;
            for (int64_t t = 0; t < kNumVolumes; ++t) {
                double d = row[t] - mu;
                ss += d * d;
            }
            const double sd_raw = std::sqrt(ss / static_cast<double>(kNumVolumes - 1));
            raw_mean[static_cast<size_t>(v)] = mu;
            raw_peak[static_cast<size_t>(v)] = peak;
            if (!(sd_raw > 1.0e-12 * peak)) {
                is_const[static_cast<size_t>(v)] = 1;
                if (v < kHemiVertices) ++n_const_l;
                else ++n_const_r;
            }
        }

        std::array<std::vector<int32_t>, kNumParcels> active_verts;
        for (int64_t p = 0; p < kNumParcels; ++p) {
            auto& act = active_verts[static_cast<size_t>(p)];
            act.reserve(parcels[static_cast<size_t>(p)].vertices.size());
            for (int32_t v : parcels[static_cast<size_t>(p)].vertices) {
                if (!is_const[static_cast<size_t>(v)]) act.push_back(v);
            }
            if (act.empty()) {
                refuse("parcel " + parcels[static_cast<size_t>(p)].name +
                       " left with no non-constant vertex in " +
                       std::string(sub_tag) + " " + std::string(run_tag));
            }
        }

        // Clean DT (linear detrend + z-score ddof 1)
        std::vector<double> vol_dt(static_cast<size_t>(kTotalVertices * kNumVolumes), 0.0);
        const double nt = static_cast<double>(kNumVolumes);
        const double mid = (nt - 1.0) / 2.0;
        double skk = 0.0;
        for (int64_t t = 0; t < kNumVolumes; ++t) {
            double k = static_cast<double>(t) - mid;
            skk += k * k;
        }

        for (int64_t v = 0; v < kTotalVertices; ++v) {
            if (is_const[static_cast<size_t>(v)]) continue;

            const double* src = raw_vol.data() + v * kNumVolumes;
            const double mu = raw_mean[static_cast<size_t>(v)];
            const double peak = raw_peak[static_cast<size_t>(v)];
            double* dst = vol_dt.data() + v * kNumVolumes;

            double sky = 0.0;
            for (int64_t t = 0; t < kNumVolumes; ++t) {
                sky += (static_cast<double>(t) - mid) * (src[t] - mu);
            }
            const double slope = sky / skk;
            double rsum = 0.0;
            for (int64_t t = 0; t < kNumVolumes; ++t) {
                double rval = (src[t] - mu) - slope * (static_cast<double>(t) - mid);
                dst[t] = rval;
                rsum += rval;
            }
            const double rmean = rsum / nt;
            double ss = 0.0;
            for (int64_t t = 0; t < kNumVolumes; ++t) {
                double d = dst[t] - rmean;
                ss += d * d;
            }
            const double sd = std::sqrt(ss / (nt - 1.0));
            if (!(sd > 1.0e-12 * peak)) {
                const fs::path& bad_gii = (v < kHemiVertices) ? gii_l : gii_r;
                refuse("vertex " + std::to_string(v) + " in " + bad_gii.string() +
                       " has zero detrend residual variance although raw data vary");
            }
            for (int64_t t = 0; t < kNumVolumes; ++t) {
                dst[t] = (dst[t] - rmean) / sd;
            }
        }

        // Resample to 585 samples (first=15, rate=1, offset=5) and aggregate parcels
        std::vector<double> aligned(static_cast<size_t>(kTotalVertices * kAlignedSamples));
        surface_align_585(vol_dt.data(), 0, kHemiVertices, kNumVolumes,
                          aligned.data(), tim_l.tr, tim_l.start, 1.0, 5.0, 15.0);
        surface_align_585(vol_dt.data(), kHemiVertices, kTotalVertices, kNumVolumes,
                          aligned.data(), tim_r.tr, tim_r.start, 1.0, 5.0, 15.0);

        std::array<double, kAlignedSamples> p585{};
        for (int64_t p = 0; p < kNumParcels; ++p) {
            const auto& act = active_verts[static_cast<size_t>(p)];
            const double inv_m = 1.0 / static_cast<double>(act.size());
            p585.fill(0.0);
            for (int32_t v : act) {
                const double* arow = aligned.data() + static_cast<size_t>(v) * kAlignedSamples;
                for (int64_t j = 0; j < kAlignedSamples; ++j) {
                    p585[static_cast<size_t>(j)] += arow[j];
                }
            }
            for (int64_t j = 0; j < kAlignedSamples; ++j) p585[static_cast<size_t>(j)] *= inv_m;

            for (int64_t rep = 0; rep < kNumReps; ++rep) {
                const double* rep_src = p585.data() + rep * kRepPeriod;
                double sum = 0.0;
                for (int64_t tau = 0; tau < kPhasesPerRun; ++tau) sum += rep_src[tau];
                const double mu = sum / static_cast<double>(kPhasesPerRun);
                for (int64_t tau = 0; tau < kPhasesPerRun; ++tau) {
                    y_dt[y_idx(s, p, r, rep, tau)] = rep_src[tau] - mu;
                }
            }
        }

        char logbuf[256];
        std::snprintf(logbuf, sizeof(logbuf),
                      "[g0low_cpp:vc] %s %s: TR=(%.6g,%.6g) StartTime=(%.6g,%.6g) n_const=(L:%lld,R:%lld)",
                      sub_tag, run_tag, tim_l.tr, tim_r.tr, tim_l.start, tim_r.start,
                      static_cast<long long>(n_const_l), static_cast<long long>(n_const_r));
        run_logs[static_cast<size_t>(s * kNumRuns + r)] = logbuf;
    };

    {
        const int io_workers = std::min<int>(n_threads, 6);
        int next_task = 0;
        std::mutex mtx;
        auto worker = [&]() {
            while (true) {
                int task = -1;
                {
                    std::lock_guard<std::mutex> lk(mtx);
                    if (next_task < kNumSubjects * kNumRuns) task = next_task++;
                }
                if (task < 0) break;
                process_subject_run(task / kNumRuns, task % kNumRuns);
            }
        };
        std::vector<std::thread> pool;
        for (int t = 0; t < io_workers; ++t) pool.emplace_back(worker);
        for (auto& th : pool) th.join();
    }

    for (const auto& line : run_logs) {
        std::printf("%s\n", line.c_str());
    }

    // Contract §6: R_s (divided by 6*135*5), K_su (same divisor) and J_s on AUD
    constexpr double kVcDivisor =
        static_cast<double>(kNumRuns * kPhasesPerRun * kNumAudParcels); // 4050.0
    const AudVarianceComponents vc = compute_aud_vc(y_dt.data(), kVcDivisor);

    std::ostringstream oss;
    oss << "quantity\tvalue\n";
    for (int s = 0; s < kNumSubjects; ++s) {
        oss << "R." << (s + 1) << '\t' << fmt_f64(vc.R[static_cast<size_t>(s)]) << '\n';
    }
    for (int s = 0; s < kNumSubjects; ++s) {
        for (int u = s + 1; u < kNumSubjects; ++u) {
            oss << "K." << (s + 1) << '.' << (u + 1) << '\t'
                << fmt_f64(vc.K[static_cast<size_t>(s)][static_cast<size_t>(u)]) << '\n';
        }
    }
    for (int s = 0; s < kNumSubjects; ++s) {
        oss << "J." << (s + 1) << '\t'
            << (vc.J_valid[static_cast<size_t>(s)] ? fmt_f64(vc.J[static_cast<size_t>(s)]) : "NA")
            << '\n';
    }
    for (int s = 0; s < 4; ++s) {
        oss << "K." << (s + 1) << '\t'
            << (vc.K4_valid[static_cast<size_t>(s)] ? fmt_f64(vc.K4[static_cast<size_t>(s)]) : "NA")
            << '\n';
    }

    if (out_tsv.has_parent_path() && !out_tsv.parent_path().empty()) {
        fs::create_directories(out_tsv.parent_path());
    }
    std::ofstream ofs(out_tsv, std::ios::binary | std::ios::trunc);
    if (!ofs) die("cannot open vc output TSV for writing: " + out_tsv.string());
    const std::string payload = oss.str();
    ofs.write(payload.data(), static_cast<std::streamsize>(payload.size()));
    if (!ofs) die("failed writing vc output TSV: " + out_tsv.string());
    ofs.close();

    std::printf("[g0low_cpp:vc] wrote 24 rows (+ header) to %s\n", out_tsv.string().c_str());
    return 0;
}

int64_t parse_reps_arg(const char* arg) {
    char* endp = nullptr;
    errno = 0;
    long long v = std::strtoll(arg, &endp, 10);
    if (errno != 0 || !endp || *endp != '\0' || v < 1 || v > 10000) {
        die("invalid n_reps argument: " + std::string(arg));
    }
    return static_cast<int64_t>(v);
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr,
                     "Usage:\n"
                     "  %s <out.tsv> [n_reps]\n"
                     "  %s sim <out.tsv> [n_reps]\n"
                     "  %s vc <BASE> <out.tsv>\n",
                     argv[0], argv[0], argv[0]);
        return 1;
    }

    const std::string_view arg1(argv[1]);
    if (arg1 == "vc") {
        if (argc != 4) {
            std::fprintf(stderr, "Usage: %s vc <BASE> <out.tsv>\n", argv[0]);
            return 1;
        }
        return run_vc_mode(fs::path(argv[2]), fs::path(argv[3]));
    }

    if (arg1 == "sim") {
        if (argc != 3 && argc != 4) {
            std::fprintf(stderr, "Usage: %s sim <out.tsv> [n_reps]\n", argv[0]);
            return 1;
        }
        const int64_t n_reps = (argc == 4) ? parse_reps_arg(argv[3]) : kDefaultReplicates;
        return run_simulation_mode(fs::path(argv[2]), n_reps);
    }

    if (argc != 2 && argc != 3) {
        std::fprintf(stderr, "Usage: %s <out.tsv> [n_reps]\n", argv[0]);
        return 1;
    }
    const int64_t n_reps = (argc == 3) ? parse_reps_arg(argv[2]) : kDefaultReplicates;
    return run_simulation_mode(fs::path(argv[1]), n_reps);
}
