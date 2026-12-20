// [Sato] A3 Q4 — Deterministic C++23 synthetic BASE generator (Lane C)
// Generates a3-q4/synthetic/ matching CONTRACT.md, AMENDMENT-1.md, and BRIEF-C.md:
// - Atlases copied from Q1 synthetic tree (lh/rh aparc.a2009s + Schaefer2018_200Parcels_7Networks)
// - 6 TRIBE prediction files: a3-q1/preds/true-run-0{1..6}.f32 ([20484][615] float32 LE)
// - 60 GIfTI functional files (RFC 1950 zlib GZipBase64Binary, 410 volumes, Dim0=10242)
// - 60 BIDS JSON sidecars (RepetitionTime=1.5, StartTime=0.709)
// - 30 fMRIPrep confounds TSVs (14 columns, "n/a" in row 0 of the 6 _derivative1 columns)
// - Exercises Amendment 1: exactly 1 vertex (first vertex of P015, hemi-L) is constant (0.0f)
//   in sub-002 run-03 ONLY; all other vertices in all subjects/runs vary.
// Build: g++ -std=c++23 -O2 -ffp-contract=off -pthread -Wall -Wextra -Werror gen_q4.cpp -lz -o gen_q4

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>
#include <zlib.h>

namespace fs = std::filesystem;

namespace {

constexpr int64_t kNumSubjects = 5;
constexpr int64_t kNumRuns = 6;
constexpr int64_t kHemiVertices = 10242;
constexpr int64_t kTotalVertices = 20484;
constexpr int64_t kNumVolumes = 410;
constexpr int64_t kPredSeconds = 615;
constexpr int64_t kRepPeriod = 150;
constexpr int64_t kNumParcels = 200;
constexpr int64_t kNumNetworks = 7;
constexpr int64_t kNumAudParcels = 5;
constexpr int64_t kNumConfoundCols = 14;

constexpr double kTR = 1.5;
constexpr double kStartTime = 0.709;
constexpr double kHrfOffset = 5.0;
constexpr double kStimFirst = 15.0;

// Five auditory parcels from prereg/parcels.cpp (>= 50% vertices in superior temporal plane):
// P015, P016, P044, P116, P117 -> 0-based indices {14, 15, 43, 115, 116}
constexpr std::array<int, kNumAudParcels> kAudParcels = {14, 15, 43, 115, 116};

// Generative parameters (documented in EXPECTED.md)
constexpr uint64_t kMasterSeed = 0x5341544F41335134ULL; // "SATOA3Q4"
constexpr double kEvokedGainAud = 1.5;   // shared evoked amplitude in the 5 AUD parcels
constexpr double kEvokedGainOther = 0.9; // shared evoked amplitude in the 195 non-AUD parcels
constexpr double kIdioAmp = 0.5;         // idiosyncratic evoked weight in the 5 AUD parcels
constexpr double kTribeCorrAud = 0.5;    // target correlation of x_T with e in the 5 AUD parcels
constexpr double kSubj5EvokedScale = 0.3; // Subject 5 evoked amplitude relative to Subjects 1..4
constexpr double kIntrRatio = 1.0;      // trace(Sigma_x_S) / P
constexpr double kIndCovWeight = 0.40;  // subject-specific weight w_ind in Sigma_x_S
constexpr double kIntrRhoVol = 0.30;    // volume-level AR(1) autocorrelation of x_S (TR = 1.5 s)
constexpr double kMotionWeightSd = 0.10; // per-confound weight SD -> parcel motion var ~ 0.14
constexpr double kVertexNoiseSd = 0.80; // independent per-vertex volume noise SD
constexpr double kPredVertexOffsetSd = 0.20; // zero-sum within-parcel vertex offset SD in .f32

// Amendment 1 single constant vertex target: sub-002 (s_idx = 1), run-03 (r_idx = 2),
// first vertex of P015 (parcel 14, hemi-L).
constexpr int kConstSubjIdx = 1; // sub-002
constexpr int kConstRunIdx = 2;  // run-03
constexpr int kConstParcelIdx = 14; // P015

constexpr std::array<std::string_view, kNumNetworks> kNetworkNames = {
    "Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont", "Default"
};

constexpr std::array<std::string_view, kNumConfoundCols> kConfoundNames = {
    "trans_x", "trans_y", "trans_z",
    "rot_x", "rot_y", "rot_z",
    "trans_x_derivative1", "trans_y_derivative1", "trans_z_derivative1",
    "rot_x_derivative1", "rot_y_derivative1", "rot_z_derivative1",
    "csf", "white_matter"
};

[[noreturn]] void die(const std::string& msg) {
    std::fprintf(stderr, "ERROR [gen_q4]: %s\n", msg.c_str());
    std::fflush(stderr);
    std::_Exit(1);
}

// ---------------------------------------------------------------------------
// Deterministic SplitMix64 + xoshiro256** PRNG (stream-addressable)
// ---------------------------------------------------------------------------

constexpr uint64_t kSm64Gamma = 0x9e3779b97f4a7c15ULL;
constexpr uint64_t kSm64Mul1  = 0xbf58476d1ce4e5b9ULL;
constexpr uint64_t kSm64Mul2  = 0x94d049bb133111ebULL;

inline uint64_t splitmix64_mix(uint64_t x) {
    x += kSm64Gamma;
    x = (x ^ (x >> 30)) * kSm64Mul1;
    x = (x ^ (x >> 27)) * kSm64Mul2;
    return x ^ (x >> 31);
}

inline uint64_t stream_seed(uint64_t tag, uint64_t idx = 0) {
    uint64_t h = splitmix64_mix(kMasterSeed ^ (tag * kSm64Gamma));
    return splitmix64_mix(h ^ idx);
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

// ---------------------------------------------------------------------------
// File I/O & FreeSurfer .annot reader
// ---------------------------------------------------------------------------

std::vector<uint8_t> read_binary_file(const fs::path& p) {
    std::ifstream ifs(p, std::ios::binary | std::ios::ate);
    if (!ifs) die("cannot open file: " + p.string());
    std::streamsize sz = ifs.tellg();
    if (sz < 0) die("cannot stat file: " + p.string());
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    if (sz > 0 && !ifs.read(reinterpret_cast<char*>(buf.data()), sz)) {
        die("failed reading file: " + p.string());
    }
    return buf;
}

void write_binary_file(const fs::path& p, const void* data, size_t n_bytes) {
    if (p.has_parent_path() && !p.parent_path().empty()) {
        fs::create_directories(p.parent_path());
    }
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    if (!ofs) die("cannot open file for writing: " + p.string());
    if (n_bytes > 0) {
        ofs.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(n_bytes));
    }
    if (!ofs) die("failed writing file: " + p.string());
}

inline int32_t be32(const uint8_t* p) {
    uint32_t u = (static_cast<uint32_t>(p[0]) << 24) |
                 (static_cast<uint32_t>(p[1]) << 16) |
                 (static_cast<uint32_t>(p[2]) << 8) |
                 static_cast<uint32_t>(p[3]);
    return static_cast<int32_t>(u);
}

struct AnnotEntry {
    int32_t id = 0;
    std::string name;
    int32_t colour = 0;
};

struct ParsedAnnot {
    int64_t n_vertices = 0;
    std::vector<AnnotEntry> entries;
    std::vector<int32_t> vertex_label;
};

ParsedAnnot parse_annot(const fs::path& path) {
    std::vector<uint8_t> raw = read_binary_file(path);
    const size_t n = raw.size();
    if (n < 4) die("annot too short: " + path.string());
    const int32_t nv = be32(raw.data());
    if (nv != kHemiVertices) die("annot nv != 10242: " + path.string());
    const size_t tab = 4 + static_cast<size_t>(nv) * 8;
    if (tab + 16 > n || be32(raw.data() + tab) != 1 || be32(raw.data() + tab + 4) != -2) {
        die("invalid annot colortable header: " + path.string());
    }
    const int32_t max_struct = be32(raw.data() + tab + 8);
    const int32_t flen = be32(raw.data() + tab + 12);
    if (max_struct <= 0 || flen < 0 || tab + 16 + static_cast<size_t>(flen) + 4 > n) {
        die("invalid annot bounds: " + path.string());
    }
    size_t p = tab + 16 + static_cast<size_t>(flen);
    const int32_t n_entries = be32(raw.data() + p);
    p += 4;
    if (n_entries <= 0 || n_entries > 1024) die("invalid annot n_entries");

    ParsedAnnot out;
    out.n_vertices = nv;
    for (int32_t e = 0; e < n_entries; ++e) {
        if (p + 8 > n) die("truncated annot entry");
        int32_t id = be32(raw.data() + p);
        int32_t nlen = be32(raw.data() + p + 4);
        if (id < 0 || id >= max_struct || nlen < 0 || p + 8 + static_cast<size_t>(nlen) + 16 > n) {
            die("invalid annot entry");
        }
        std::string name(reinterpret_cast<const char*>(raw.data() + p + 8), static_cast<size_t>(nlen));
        while (!name.empty() && name.back() == '\0') name.pop_back();
        p += 8 + static_cast<size_t>(nlen);
        int32_t r = be32(raw.data() + p);
        int32_t g = be32(raw.data() + p + 4);
        int32_t b = be32(raw.data() + p + 8);
        p += 16;
        out.entries.push_back(AnnotEntry{id, std::move(name), r | (g << 8) | (b << 16)});
    }
    if (p != n) die("trailing bytes in annot");

    out.vertex_label.assign(static_cast<size_t>(nv), -2);
    for (int32_t v = 0; v < nv; ++v) {
        int32_t vno = be32(raw.data() + 4 + static_cast<size_t>(v) * 8);
        int32_t code = be32(raw.data() + 8 + static_cast<size_t>(v) * 8);
        if (vno < 0 || vno >= nv || out.vertex_label[static_cast<size_t>(vno)] != -2) {
            die("invalid annot vertex assignment");
        }
        int32_t hit = -1;
        int32_t hits = 0;
        for (const auto& ent : out.entries) {
            if (ent.colour == code) {
                hit = ent.id;
                ++hits;
            }
        }
        out.vertex_label[static_cast<size_t>(vno)] = (hits == 1) ? hit : -1;
    }
    return out;
}

struct ParcelDef {
    std::string code; // P001..P200
    std::string name;
    int network_idx = 0;
    std::vector<int32_t> vertices; // in [0, 20484)
};

int parse_schaefer_net(std::string_view name) {
    constexpr std::string_view pl = "7Networks_LH_";
    constexpr std::string_view pr = "7Networks_RH_";
    std::string_view rest;
    if (name.starts_with(pl)) rest = name.substr(pl.size());
    else if (name.starts_with(pr)) rest = name.substr(pr.size());
    else die("unexpected Schaefer parcel name: " + std::string(name));
    size_t us = rest.find('_');
    std::string_view net = (us == std::string_view::npos) ? rest : rest.substr(0, us);
    for (size_t i = 0; i < kNetworkNames.size(); ++i) {
        if (net == kNetworkNames[i]) return static_cast<int>(i);
    }
    die("unknown Schaefer network: " + std::string(net));
}

struct AtlasMap {
    std::vector<ParcelDef> parcels;        // size 200
    std::vector<int32_t> vertex_to_parcel; // size 20484, -1 for medial wall
    std::array<int, kNumParcels> aud_slot; // -1 if non-AUD, 0..4 if in kAudParcels
};

AtlasMap load_atlas_map(const fs::path& schaefer_dir) {
    ParsedAnnot lh = parse_annot(schaefer_dir / "lh.Schaefer2018_200Parcels_7Networks_order.annot");
    ParsedAnnot rh = parse_annot(schaefer_dir / "rh.Schaefer2018_200Parcels_7Networks_order.annot");

    AtlasMap am;
    am.parcels.reserve(kNumParcels);
    am.vertex_to_parcel.assign(kTotalVertices, -1);
    am.aud_slot.fill(-1);
    for (size_t a = 0; a < kAudParcels.size(); ++a) {
        am.aud_slot[static_cast<size_t>(kAudParcels[a])] = static_cast<int>(a);
    }

    auto add_hemi = [&](const ParsedAnnot& an, int32_t v_off) {
        int added = 0;
        for (const auto& e : an.entries) {
            if (e.id == 0 || e.name == "Background+FreeSurfer_Defined_Medial_Wall" ||
                e.name == "Unknown" || e.name == "Medial_wall") {
                continue;
            }
            int p_idx = static_cast<int>(am.parcels.size());
            char buf[16];
            std::snprintf(buf, sizeof(buf), "P%03d", p_idx + 1);
            ParcelDef pd;
            pd.code = buf;
            pd.name = e.name;
            pd.network_idx = parse_schaefer_net(e.name);
            for (int32_t v = 0; v < kHemiVertices; ++v) {
                if (an.vertex_label[static_cast<size_t>(v)] == e.id) {
                    int32_t gv = v_off + v;
                    pd.vertices.push_back(gv);
                    am.vertex_to_parcel[static_cast<size_t>(gv)] = p_idx;
                }
            }
            if (pd.vertices.empty()) die("empty Schaefer parcel: " + pd.code);
            am.parcels.push_back(std::move(pd));
            ++added;
        }
        if (added != 100) die("expected 100 parcels in hemisphere, got " + std::to_string(added));
    };

    add_hemi(lh, 0);
    add_hemi(rh, static_cast<int32_t>(kHemiVertices));
    return am;
}

// ---------------------------------------------------------------------------
// Math helpers: canonical double-gamma HRF, periodic 150-s evoked series, Cholesky
// ---------------------------------------------------------------------------

std::vector<double> build_hrf_1hz() {
    std::vector<double> h(32, 0.0);
    double ss = 0.0;
    for (int64_t t = 1; t < 32; ++t) {
        const double tf = static_cast<double>(t);
        const double et = std::exp(-tf);
        double t5 = 1.0, t15 = 1.0;
        for (int i = 0; i < 5; ++i) t5 *= tf;
        for (int i = 0; i < 15; ++i) t15 *= tf;
        h[static_cast<size_t>(t)] = (t5 * et) / 120.0 - (t15 * et) / (6.0 * 1307674368000.0);
        ss += h[static_cast<size_t>(t)] * h[static_cast<size_t>(t)];
    }
    const double inv = 1.0 / std::sqrt(ss);
    for (double& v : h) v *= inv;
    return h;
}

// Generates n_units x (6 * 150) smooth 150-s periodic HRF-convolved series, z-scored per unit
// across all 900 phases (mean 0, population SD 1). Within each run R, phase tau in [0, 150)
// wraps smoothly around 150 -> 0 via circular HRF convolution.
void gen_periodic_evoked(Rng& rng, int64_t n_units, int64_t n_factors,
                         const std::vector<double>& hrf, std::vector<double>& out_buf) {
    out_buf.assign(static_cast<size_t>(n_units * kNumRuns * kRepPeriod), 0.0);
    std::vector<double> W(static_cast<size_t>(n_units * std::max<int64_t>(n_factors, 1)), 0.0);
    if (n_factors > 0) {
        for (int64_t u = 0; u < n_units; ++u) {
            double ss = 0.0;
            for (int64_t k = 0; k < n_factors; ++k) {
                double w = rng.normal();
                W[static_cast<size_t>(u * n_factors + k)] = w;
                ss += w * w;
            }
            const double inv = 1.0 / std::sqrt(ss);
            for (int64_t k = 0; k < n_factors; ++k) {
                W[static_cast<size_t>(u * n_factors + k)] *= inv;
            }
        }
    }

    constexpr double phi = 0.5;
    const double phi_sc = std::sqrt(1.0 - phi * phi);
    std::vector<double> raw_seq(kRepPeriod + 32);
    std::vector<double> fac_run(static_cast<size_t>(std::max<int64_t>(n_factors, 1) * kRepPeriod), 0.0);
    std::vector<double> loc_run(static_cast<size_t>(n_units * kRepPeriod));

    auto make_circular_hrf = [&](double* dst) {
        // Burn-in 32 steps, then wrap last 31 samples for exact C^1 150-s periodicity
        double cur = rng.normal();
        for (int i = 0; i < 32; ++i) cur = phi * cur + phi_sc * rng.normal();
        std::array<double, kRepPeriod> drive{};
        for (int64_t t = 0; t < kRepPeriod; ++t) {
            cur = phi * cur + phi_sc * rng.normal();
            drive[static_cast<size_t>(t)] = cur;
        }
        for (int64_t t = 0; t < kRepPeriod; ++t) {
            double acc = 0.0;
            for (int64_t l = 0; l < 32; ++l) {
                int64_t idx = (t - l + kRepPeriod) % kRepPeriod;
                acc += hrf[static_cast<size_t>(l)] * drive[static_cast<size_t>(idx)];
            }
            dst[t] = acc;
        }
    };

    for (int64_t r = 0; r < kNumRuns; ++r) {
        for (int64_t k = 0; k < n_factors; ++k) {
            make_circular_hrf(fac_run.data() + k * kRepPeriod);
        }
        for (int64_t u = 0; u < n_units; ++u) {
            make_circular_hrf(loc_run.data() + u * kRepPeriod);
        }
        for (int64_t u = 0; u < n_units; ++u) {
            double* dst = out_buf.data() + (u * kNumRuns + r) * kRepPeriod;
            const double* wrow = W.data() + u * n_factors;
            const double* lrow = loc_run.data() + u * kRepPeriod;
            for (int64_t t = 0; t < kRepPeriod; ++t) {
                double v = 0.5 * lrow[t];
                for (int64_t k = 0; k < n_factors; ++k) {
                    v += wrow[k] * fac_run[static_cast<size_t>(k * kRepPeriod + t)];
                }
                dst[t] = v;
            }
        }
    }

    const int64_t total_t = kNumRuns * kRepPeriod;
    for (int64_t u = 0; u < n_units; ++u) {
        double* row = out_buf.data() + u * total_t;
        double sum = 0.0;
        for (int64_t t = 0; t < total_t; ++t) sum += row[t];
        const double mu = sum / static_cast<double>(total_t);
        double ss = 0.0;
        for (int64_t t = 0; t < total_t; ++t) {
            double d = row[t] - mu;
            row[t] = d;
            ss += d * d;
        }
        const double inv_sd = 1.0 / std::sqrt(ss / static_cast<double>(total_t));
        for (int64_t t = 0; t < total_t; ++t) row[t] *= inv_sd;
    }
}

// Smooth cubic Catmull-Rom / periodic linear interpolation on [0, 150)
inline double eval_periodic_150(const double* seq150, double phase) {
    double w = std::fmod(phase, 150.0);
    if (w < 0.0) w += 150.0;
    if (w >= 150.0) w -= 150.0;
    int i0 = static_cast<int>(w);
    if (i0 >= 150) i0 = 0;
    int i1 = (i0 + 1 == 150) ? 0 : (i0 + 1);
    double frac = w - static_cast<double>(i0);
    return (1.0 - frac) * seq150[i0] + frac * seq150[i1];
}

void cholesky_lower(const std::vector<double>& A, int64_t n, std::vector<double>& L) {
    L.assign(static_cast<size_t>(n * n), 0.0);
    for (int64_t j = 0; j < n; ++j) {
        double sum = 0.0;
        for (int64_t k = 0; k < j; ++k) {
            double v = L[static_cast<size_t>(j * n + k)];
            sum += v * v;
        }
        double diag = A[static_cast<size_t>(j * n + j)] - sum;
        if (!(diag > 0.0)) die("non-SPD matrix in cholesky_lower");
        double root = std::sqrt(diag);
        L[static_cast<size_t>(j * n + j)] = root;
        for (int64_t i = j + 1; i < n; ++i) {
            double s = 0.0;
            for (int64_t k = 0; k < j; ++k) {
                s += L[static_cast<size_t>(i * n + k)] * L[static_cast<size_t>(j * n + k)];
            }
            L[static_cast<size_t>(i * n + j)] = (A[static_cast<size_t>(i * n + j)] - s) / root;
        }
    }
}

// ---------------------------------------------------------------------------
// Base64 + RFC 1950 zlib GIfTI writer & BIDS sidecar / confounds TSV writers
// ---------------------------------------------------------------------------

std::string base64_encode(const uint8_t* data, size_t len) {
    static constexpr char kTab[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((len + 2) / 3) * 4);
    size_t i = 0;
    while (i + 3 <= len) {
        uint32_t v = (static_cast<uint32_t>(data[i]) << 16) |
                     (static_cast<uint32_t>(data[i + 1]) << 8) |
                     static_cast<uint32_t>(data[i + 2]);
        out.push_back(kTab[(v >> 18) & 63]);
        out.push_back(kTab[(v >> 12) & 63]);
        out.push_back(kTab[(v >> 6) & 63]);
        out.push_back(kTab[v & 63]);
        i += 3;
    }
    if (i < len) {
        uint32_t v = static_cast<uint32_t>(data[i]) << 16;
        if (i + 1 < len) v |= static_cast<uint32_t>(data[i + 1]) << 8;
        out.push_back(kTab[(v >> 18) & 63]);
        out.push_back(kTab[(v >> 12) & 63]);
        out.push_back((i + 1 < len) ? kTab[(v >> 6) & 63] : '=');
        out.push_back('=');
    }
    return out;
}

// Writes one hemisphere functional GIfTI: 410 DataArrays, each Dim0=10242 float32 LE,
// compressed with RFC 1950 zlib (compress2) so both zlib and Sounio sounio_inflate_zlib_limit
// verify Adler-32 cleanly and stay well within INFLATE_IN_CAP = 65536 bytes.
void write_gifti_hemi(const fs::path& path, const float* vol_major_hemi, bool is_left) {
    std::string xml;
    xml.reserve(24 * 1024 * 1024);
    xml += "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n";
    xml += "<!DOCTYPE GIFTI SYSTEM \"http://www.nitrc.org/frs/download.php/115/gifti.dtd\">\n";
    xml += "<GIFTI Version=\"1.0\" NumberOfDataArrays=\"410\">";
    xml += "<MetaData><MD><Name>UserName</Name><Value>sounio</Value></MD>";
    xml += "<MD><Name>AnatomicalStructurePrimary</Name><Value>";
    xml += is_left ? "CortexLeft" : "CortexRight";
    xml += "</Value></MD></MetaData><LabelTable />";

    const size_t raw_bytes = static_cast<size_t>(kHemiVertices) * sizeof(float);
    uLongf comp_bound = compressBound(static_cast<uLong>(raw_bytes));
    std::vector<uint8_t> comp_buf(static_cast<size_t>(comp_bound));

    for (int64_t t = 0; t < kNumVolumes; ++t) {
        const float* slice = vol_major_hemi + t * kHemiVertices;
        uLongf dest_len = comp_bound;
        int rc = compress2(reinterpret_cast<Bytef*>(comp_buf.data()), &dest_len,
                           reinterpret_cast<const Bytef*>(slice),
                           static_cast<uLong>(raw_bytes), 6);
        if (rc != Z_OK) die("zlib compress2 failed while writing " + path.string());
        if (dest_len > 65536) {
            die("compressed GIfTI array exceeds 65536-byte stdlib INFLATE_IN_CAP in " + path.string());
        }

        xml += "<DataArray Intent=\"NIFTI_INTENT_TIME_SERIES\" "
               "DataType=\"NIFTI_TYPE_FLOAT32\" "
               "ArrayIndexingOrder=\"RowMajorOrder\" "
               "Dimensionality=\"1\" "
               "Encoding=\"GZipBase64Binary\" "
               "Endian=\"LittleEndian\" "
               "ExternalFileName=\"\" "
               "ExternalFileOffset=\"0\" "
               "Dim0=\"10242\">"
               "<MetaData><MD><Name>TimeStep</Name><Value>0.000000</Value></MD></MetaData>"
               "<Data>";
        xml += base64_encode(comp_buf.data(), static_cast<size_t>(dest_len));
        xml += "</Data></DataArray>";
    }
    xml += "</GIFTI>\n";
    write_binary_file(path, xml.data(), xml.size());
}

void write_sidecar_json(const fs::path& path, int subj_num, int run_num) {
    char buf[512];
    int n = std::snprintf(
        buf, sizeof(buf),
        "{\n"
        "  \"RepetitionTime\": 1.5,\n"
        "  \"SliceTimingCorrected\": true,\n"
        "  \"Sources\": [\n"
        "    \"bids:raw:sub-00%d/func/sub-00%d_task-Test_run-0%d_bold.nii\"\n"
        "  ],\n"
        "  \"StartTime\": 0.709,\n"
        "  \"TaskName\": \"Test\"\n"
        "}\n",
        subj_num, subj_num, run_num);
    if (n <= 0 || static_cast<size_t>(n) >= sizeof(buf)) die("sidecar format error");
    write_binary_file(path, buf, static_cast<size_t>(n));
}

std::string fmt_f64(double v) {
    if (v == 0.0) v = 0.0;
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.17g", v);
    return std::string(buf);
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "Usage: %s <q1_synthetic_atlas_root> <out_synthetic_root>\n", argv[0]);
        return 1;
    }
    const fs::path q1_synth_root(argv[1]);
    const fs::path out_root(argv[2]);

    std::printf("[gen_q4] q1_atlas_root=%s out_root=%s\n",
                q1_synth_root.string().c_str(), out_root.string().c_str());

    // 1. Copy the 4 FreeSurfer .annot atlas files from Q1 synthetic tree
    const fs::path rel_label = "images/fmriprep-25.2.8/opt/freesurfer/subjects/fsaverage5/label";
    const fs::path rel_sch = "data/schaefer2018-200-fsaverage5";
    const std::array<fs::path, 4> atlas_rels = {
        rel_label / "lh.aparc.a2009s.annot",
        rel_label / "rh.aparc.a2009s.annot",
        rel_sch / "lh.Schaefer2018_200Parcels_7Networks_order.annot",
        rel_sch / "rh.Schaefer2018_200Parcels_7Networks_order.annot"
    };
    for (const auto& rel : atlas_rels) {
        auto bytes = read_binary_file(q1_synth_root / rel);
        write_binary_file(out_root / rel, bytes.data(), bytes.size());
    }

    const AtlasMap atlas = load_atlas_map(out_root / rel_sch);
    const int32_t const_vertex = atlas.parcels[kConstParcelIdx].vertices.front();
    if (const_vertex < 0 || const_vertex >= kHemiVertices) {
        die("expected P015 first vertex to lie in left hemisphere");
    }
    std::printf("[gen_q4] loaded 200 Schaefer parcels; Amendment 1 constant vertex: "
                "sub-00%d run-0%d parcel=%s (%s, total_verts=%zu) global_vertex=%d\n",
                kConstSubjIdx + 1, kConstRunIdx + 1,
                atlas.parcels[kConstParcelIdx].code.c_str(),
                atlas.parcels[kConstParcelIdx].name.c_str(),
                atlas.parcels[kConstParcelIdx].vertices.size(),
                static_cast<int>(const_vertex));

    // 2. Generate 150-s periodic HRF-convolved evoked signals & TRIBE predictions
    const auto hrf = build_hrf_1hz();

    // Shared evoked e: [200][6][150]
    std::vector<double> e_1hz;
    {
        Rng rng(stream_seed(0x01ULL, 0));
        gen_periodic_evoked(rng, kNumParcels, 7, hrf, e_1hz);
    }

    // Idiosyncratic evoked i_S for the 5 AUD parcels: [5][5][6][150]
    std::array<std::vector<double>, kNumSubjects> idio_aud_1hz;
    for (int s = 0; s < kNumSubjects; ++s) {
        Rng rng(stream_seed(0x02ULL, static_cast<uint64_t>(s)));
        gen_periodic_evoked(rng, kNumAudParcels, 3, hrf, idio_aud_1hz[static_cast<size_t>(s)]);
    }

    // TRIBE parcel prediction noise:
    // - Smooth independent HRF-convolved series in the 5 AUD parcels (for 0.5 * e_unit + sqrt(0.75) * n)
    // - Independent 1 Hz Gaussian noise in the 195 non-AUD parcels ("and noise elsewhere")
    std::vector<double> aud_pred_noise_1hz;
    {
        Rng rng(stream_seed(0x03ULL, 0));
        gen_periodic_evoked(rng, kNumAudParcels, 0, hrf, aud_pred_noise_1hz);
    }

    const double w_sig = kTribeCorrAud;
    const double w_noi = std::sqrt(1.0 - w_sig * w_sig);
    std::vector<double> pred_parcel_1hz(static_cast<size_t>(kNumParcels * kNumRuns * kRepPeriod), 0.0);
    {
        Rng rng_nonaud(stream_seed(0x03ULL, 1));
        for (int p = 0; p < kNumParcels; ++p) {
            const int aud_a = atlas.aud_slot[static_cast<size_t>(p)];
            for (int64_t idx = 0; idx < kNumRuns * kRepPeriod; ++idx) {
                const size_t off = static_cast<size_t>(p * kNumRuns * kRepPeriod + idx);
                if (aud_a >= 0) {
                    const size_t aoff = static_cast<size_t>(aud_a * kNumRuns * kRepPeriod + idx);
                    pred_parcel_1hz[off] = w_sig * e_1hz[off] + w_noi * aud_pred_noise_1hz[aoff];
                } else {
                    pred_parcel_1hz[off] = rng_nonaud.normal();
                }
            }
        }
    }

    // Scale shared evoked e_1hz by kEvokedGainAud in AUD parcels and kEvokedGainOther elsewhere
    for (int p = 0; p < kNumParcels; ++p) {
        const double egain = (atlas.aud_slot[static_cast<size_t>(p)] >= 0)
            ? kEvokedGainAud : kEvokedGainOther;
        for (int64_t idx = 0; idx < kNumRuns * kRepPeriod; ++idx) {
            e_1hz[static_cast<size_t>(p * kNumRuns * kRepPeriod + idx)] *= egain;
        }
    }

    // Log realized correlation of pred_parcel_1hz with e_1hz across 6 * 135 = 810 usable phases
    {
        double aud_r_sum = 0.0, non_aud_r_sum = 0.0;
        for (int p = 0; p < kNumParcels; ++p) {
            double sx = 0.0, sy = 0.0;
            constexpr int64_t n_pts = kNumRuns * 135;
            for (int r = 0; r < kNumRuns; ++r) {
                for (int t = 0; t < 135; ++t) {
                    size_t off = static_cast<size_t>((p * kNumRuns + r) * kRepPeriod + t);
                    sx += pred_parcel_1hz[off];
                    sy += e_1hz[off];
                }
            }
            double mx = sx / n_pts, my = sy / n_pts;
            double sxx = 0.0, syy = 0.0, sxy = 0.0;
            for (int r = 0; r < kNumRuns; ++r) {
                for (int t = 0; t < 135; ++t) {
                    size_t off = static_cast<size_t>((p * kNumRuns + r) * kRepPeriod + t);
                    double dx = pred_parcel_1hz[off] - mx;
                    double dy = e_1hz[off] - my;
                    sxx += dx * dx;
                    syy += dy * dy;
                    sxy += dx * dy;
                }
            }
            double r_val = sxy / std::sqrt(sxx * syy);
            if (atlas.aud_slot[static_cast<size_t>(p)] >= 0) aud_r_sum += r_val;
            else non_aud_r_sum += r_val;
        }
        std::printf("[gen_q4] realized mean corr(x_T, e): AUD(5)=%.4f non-AUD(195)=%.4f\n",
                    aud_r_sum / 5.0, non_aud_r_sum / 195.0);
    }

    // 3. Write 6 TRIBE prediction files: a3-q1/preds/true-run-0{1..6}.f32 ([20484][615] float32 LE)
    // Include zero-sum within-parcel per-vertex spatial offset so Amendment 1 exclusion of
    // const_vertex in sub-002 run-03 measurably changes P015's prediction mean.
    const fs::path preds_dir = out_root / "a3-q1/preds";
    fs::create_directories(preds_dir);
    {
        auto write_pred_run = [&](int r) {
            Rng rng(stream_seed(0x04ULL, static_cast<uint64_t>(r)));
            // Draw vertex-by-phase offset [20484][150], zero-centred across vertices of each parcel
            std::vector<double> v_off(static_cast<size_t>(kTotalVertices * kRepPeriod), 0.0);
            for (int64_t v = 0; v < kTotalVertices; ++v) {
                double prev = 0.0;
                for (int64_t t = 0; t < kRepPeriod; ++t) {
                    prev = 0.6 * prev + 0.8 * rng.normal();
                    v_off[static_cast<size_t>(v * kRepPeriod + t)] = kPredVertexOffsetSd * prev;
                }
            }
            for (int p = 0; p < kNumParcels; ++p) {
                const auto& verts = atlas.parcels[static_cast<size_t>(p)].vertices;
                const double inv_m = 1.0 / static_cast<double>(verts.size());
                for (int64_t t = 0; t < kRepPeriod; ++t) {
                    double s = 0.0;
                    for (int32_t v : verts) s += v_off[static_cast<size_t>(v * kRepPeriod + t)];
                    double mu = s * inv_m;
                    for (int32_t v : verts) v_off[static_cast<size_t>(v * kRepPeriod + t)] -= mu;
                }
            }

            std::vector<float> f32_buf(static_cast<size_t>(kTotalVertices * kPredSeconds));
            for (int64_t v = 0; v < kTotalVertices; ++v) {
                const int p = atlas.vertex_to_parcel[static_cast<size_t>(v)];
                float* dst = f32_buf.data() + v * kPredSeconds;
                for (int64_t u = 0; u < kPredSeconds; ++u) {
                    int64_t tau = ((u - 15) % kRepPeriod + kRepPeriod) % kRepPeriod;
                    double base = (p >= 0)
                        ? pred_parcel_1hz[static_cast<size_t>((p * kNumRuns + r) * kRepPeriod + tau)]
                        : 0.0;
                    double val = base + v_off[static_cast<size_t>(v * kRepPeriod + tau)];
                    dst[u] = static_cast<float>(val);
                }
            }

            char fname[64];
            std::snprintf(fname, sizeof(fname), "true-run-0%d.f32", r + 1);
            write_binary_file(preds_dir / fname, f32_buf.data(), f32_buf.size() * sizeof(float));
        };

        std::vector<std::thread> ths;
        for (int r = 0; r < kNumRuns; ++r) ths.emplace_back(write_pred_run, r);
        for (auto& th : ths) th.join();
    }
    std::printf("[gen_q4] wrote 6 TRIBE prediction files in %s\n", preds_dir.string().c_str());

    // 4. Construct subject-specific spatial Cholesky factors L_S (200 x 200) and motion weights B_S
    std::array<std::vector<double>, kNumSubjects> chol_L;
    std::array<std::vector<double>, kNumSubjects> motion_B;
    {
        Rng rng(stream_seed(0x05ULL, 0));
        // Group 7-network spatial covariance Sigma_group
        std::vector<double> Fg(static_cast<size_t>(kNumParcels * kNumNetworks));
        for (int p = 0; p < kNumParcels; ++p) {
            int pk = atlas.parcels[static_cast<size_t>(p)].network_idx;
            for (int k = 0; k < kNumNetworks; ++k) {
                double g = rng.normal();
                Fg[static_cast<size_t>(p * kNumNetworks + k)] =
                    (k == pk) ? (1.0 + 0.2 * g) : (0.2 * g);
            }
        }
        std::vector<double> sg(static_cast<size_t>(kNumParcels * kNumParcels), 0.0);
        double tr_g = 0.0;
        for (int p = 0; p < kNumParcels; ++p) {
            for (int q = 0; q <= p; ++q) {
                double dot = 0.0;
                for (int k = 0; k < kNumNetworks; ++k) {
                    dot += Fg[static_cast<size_t>(p * kNumNetworks + k)] *
                           Fg[static_cast<size_t>(q * kNumNetworks + k)];
                }
                if (p == q) {
                    dot += 0.5;
                    tr_g += dot;
                }
                sg[static_cast<size_t>(p * kNumParcels + q)] = dot;
                sg[static_cast<size_t>(q * kNumParcels + p)] = dot;
            }
        }
        const double sc_g = static_cast<double>(kNumParcels) / tr_g;
        for (double& v : sg) v *= sc_g;

        const double cov_scale = kIntrRatio / (1.0 + kIndCovWeight);
        constexpr int kIndRank = 10;
        std::vector<double> Find(static_cast<size_t>(kNumParcels * kIndRank));
        std::vector<double> ind(static_cast<size_t>(kNumParcels * kNumParcels));
        std::vector<double> sig(static_cast<size_t>(kNumParcels * kNumParcels));

        for (int s = 0; s < kNumSubjects; ++s) {
            for (double& v : Find) v = rng.normal();
            double tr_s = 0.0;
            for (int p = 0; p < kNumParcels; ++p) {
                for (int q = 0; q <= p; ++q) {
                    double dot = 0.0;
                    for (int k = 0; k < kIndRank; ++k) {
                        dot += Find[static_cast<size_t>(p * kIndRank + k)] *
                               Find[static_cast<size_t>(q * kIndRank + k)];
                    }
                    if (p == q) {
                        dot += 0.1;
                        tr_s += dot;
                    }
                    ind[static_cast<size_t>(p * kNumParcels + q)] = dot;
                    ind[static_cast<size_t>(q * kNumParcels + p)] = dot;
                }
            }
            const double sc_ind = static_cast<double>(kNumParcels) / tr_s;
            for (size_t i = 0; i < sig.size(); ++i) {
                sig[i] = cov_scale * (sg[i] + kIndCovWeight * sc_ind * ind[i]);
            }
            cholesky_lower(sig, kNumParcels, chol_L[static_cast<size_t>(s)]);

            motion_B[static_cast<size_t>(s)].resize(
                static_cast<size_t>(kNumParcels * kNumConfoundCols));
            for (double& w : motion_B[static_cast<size_t>(s)]) {
                w = kMotionWeightSd * rng.normal();
            }
        }
    }

    // 5. Generate 30 subject-runs in parallel (each (S, R) uses its own independent stream seed)
    auto gen_subject_run = [&](int s, int r) {
        const uint64_t sr_id = static_cast<uint64_t>(s * kNumRuns + r);
        Rng rng_conf(stream_seed(0x10ULL, sr_id));
        Rng rng_intr(stream_seed(0x20ULL, sr_id));
        Rng rng_vert(stream_seed(0x30ULL, sr_id));

        char sub_tag[32], run_tag[32];
        std::snprintf(sub_tag, sizeof(sub_tag), "sub-00%d", s + 1);
        std::snprintf(run_tag, sizeof(run_tag), "run-0%d", r + 1);
        const fs::path func_dir = out_root / "derivatives/fmriprep-25.2.8" / sub_tag / "func";
        fs::create_directories(func_dir);

        // 5a. Confounds [410][14]
        std::array<std::array<double, kNumVolumes>, kNumConfoundCols> conf_raw{};
        const std::array<double, 6> mot_sd = {0.15, 0.15, 0.18, 0.0025, 0.0025, 0.0020};
        for (int c = 0; c < 6; ++c) {
            double cur = mot_sd[static_cast<size_t>(c)] * rng_conf.normal();
            const double phi = 0.85;
            const double sc = std::sqrt(1.0 - phi * phi) * mot_sd[static_cast<size_t>(c)];
            for (int64_t k = 0; k < kNumVolumes; ++k) {
                if (k > 0) cur = phi * cur + sc * rng_conf.normal();
                conf_raw[static_cast<size_t>(c)][static_cast<size_t>(k)] = cur;
                conf_raw[static_cast<size_t>(c + 6)][static_cast<size_t>(k)] =
                    (k == 0) ? 0.0 : (cur - conf_raw[static_cast<size_t>(c)][static_cast<size_t>(k - 1)]);
            }
        }
        // csf (col 12) and white_matter (col 13)
        for (int phy = 0; phy < 2; ++phy) {
            const double base = (phy == 0) ? 500.0 : 800.0;
            const double sd = 15.0;
            const double phi = 0.70;
            const double sc = std::sqrt(1.0 - phi * phi) * sd;
            double cur = sd * rng_conf.normal();
            for (int64_t k = 0; k < kNumVolumes; ++k) {
                if (k > 0) cur = phi * cur + sc * rng_conf.normal();
                conf_raw[static_cast<size_t>(12 + phy)][static_cast<size_t>(k)] = base + cur;
            }
        }

        // Write confounds TSV (row 0 of cols 6..11 is "n/a")
        {
            std::ostringstream tsv;
            for (size_t c = 0; c < kNumConfoundCols; ++c) {
                if (c > 0) tsv << '\t';
                tsv << kConfoundNames[c];
            }
            tsv << '\n';
            for (int64_t k = 0; k < kNumVolumes; ++k) {
                for (size_t c = 0; c < kNumConfoundCols; ++c) {
                    if (c > 0) tsv << '\t';
                    if (k == 0 && c >= 6 && c < 12) {
                        tsv << "n/a";
                    } else {
                        tsv << fmt_f64(conf_raw[c][static_cast<size_t>(k)]);
                    }
                }
                tsv << '\n';
            }
            const std::string tsv_str = tsv.str();
            const std::string cfname =
                std::string(sub_tag) + "_task-Test_" + run_tag + "_desc-confounds_timeseries.tsv";
            write_binary_file(func_dir / cfname, tsv_str.data(), tsv_str.size());
        }

        // Z-score each confound column (ddof 1, with k=0 derivative = 0) for parcel motion leakage
        std::array<std::array<double, kNumVolumes>, kNumConfoundCols> conf_z{};
        for (size_t c = 0; c < kNumConfoundCols; ++c) {
            double sum = 0.0;
            for (int64_t k = 0; k < kNumVolumes; ++k) sum += conf_raw[c][static_cast<size_t>(k)];
            double mu = sum / static_cast<double>(kNumVolumes);
            double ss = 0.0;
            for (int64_t k = 0; k < kNumVolumes; ++k) {
                double d = conf_raw[c][static_cast<size_t>(k)] - mu;
                conf_z[c][static_cast<size_t>(k)] = d;
                ss += d * d;
            }
            double sd = std::sqrt(ss / static_cast<double>(kNumVolumes - 1));
            for (int64_t k = 0; k < kNumVolumes; ++k) conf_z[c][static_cast<size_t>(k)] /= sd;
        }

        // 5b. Intrinsic AR(1) x_S[200][410]
        const auto& L = chol_L[static_cast<size_t>(s)];
        const double rho_sc = std::sqrt(1.0 - kIntrRhoVol * kIntrRhoVol);
        std::vector<double> x_vol(static_cast<size_t>(kNumParcels * kNumVolumes), 0.0);
        std::array<double, kNumParcels> zvec{}, uvec{};
        for (int64_t k = 0; k < kNumVolumes; ++k) {
            for (int p = 0; p < kNumParcels; ++p) zvec[static_cast<size_t>(p)] = rng_intr.normal();
            for (int p = 0; p < kNumParcels; ++p) {
                double acc = 0.0;
                const double* lrow = L.data() + p * kNumParcels;
                for (int q = 0; q <= p; ++q) acc += lrow[q] * zvec[static_cast<size_t>(q)];
                uvec[static_cast<size_t>(p)] = acc;
            }
            for (int p = 0; p < kNumParcels; ++p) {
                size_t pos = static_cast<size_t>(p * kNumVolumes + k);
                if (k == 0) {
                    x_vol[pos] = uvec[static_cast<size_t>(p)];
                } else {
                    x_vol[pos] = kIntrRhoVol * x_vol[pos - 1] + rho_sc * uvec[static_cast<size_t>(p)];
                }
            }
        }

        // 5c. Assemble total parcel signal [200][410] = evoked + x_S + motion_leakage
        const double evoked_scale = (s == 4) ? kSubj5EvokedScale : 1.0;
        const auto& B = motion_B[static_cast<size_t>(s)];
        std::vector<double> parcel_sig(static_cast<size_t>(kNumParcels * kNumVolumes), 0.0);

        for (int p = 0; p < kNumParcels; ++p) {
            const double* e_seq = e_1hz.data() + (p * kNumRuns + r) * kRepPeriod;
            const int aud_a = atlas.aud_slot[static_cast<size_t>(p)];
            const double* i_seq = (aud_a >= 0)
                ? (idio_aud_1hz[static_cast<size_t>(s)].data() + (aud_a * kNumRuns + r) * kRepPeriod)
                : nullptr;
            const double* brow = B.data() + p * kNumConfoundCols;

            for (int64_t k = 0; k < kNumVolumes; ++k) {
                // Acquisition time t_k = StartTime + k * TR -> stimulus time u_k = t_k - 5.0
                // Phase relative to first = 15.0 s: (u_k - 15.0) mod 150
                const double t_acq = kStartTime + static_cast<double>(k) * kTR;
                const double u_stim = t_acq - kHrfOffset;
                const double phase = u_stim - kStimFirst;

                double ev = eval_periodic_150(e_seq, phase);
                if (i_seq != nullptr) {
                    ev += kIdioAmp * eval_periodic_150(i_seq, phase);
                }
                ev *= evoked_scale;

                double mot = 0.0;
                for (size_t c = 0; c < kNumConfoundCols; ++c) {
                    mot += brow[c] * conf_z[c][static_cast<size_t>(k)];
                }

                parcel_sig[static_cast<size_t>(p * kNumVolumes + k)] =
                    ev + x_vol[static_cast<size_t>(p * kNumVolumes + k)] + mot;
            }
        }

        // 5d. Assemble volume-major float32 buffers for hemi-L and hemi-R ([410][10242])
        std::vector<float> hemi_l(static_cast<size_t>(kNumVolumes * kHemiVertices));
        std::vector<float> hemi_r(static_cast<size_t>(kNumVolumes * kHemiVertices));

        for (int64_t v = 0; v < kTotalVertices; ++v) {
            const bool is_const_target =
                (s == kConstSubjIdx && r == kConstRunIdx && v == const_vertex);
            const int p = atlas.vertex_to_parcel[static_cast<size_t>(v)];
            float* hemi_buf = (v < kHemiVertices) ? hemi_l.data() : hemi_r.data();
            const int64_t lv = (v < kHemiVertices) ? v : (v - kHemiVertices);

            if (is_const_target) {
                for (int64_t k = 0; k < kNumVolumes; ++k) {
                    hemi_buf[k * kHemiVertices + lv] = 0.0f;
                }
            } else {
                for (int64_t k = 0; k < kNumVolumes; ++k) {
                    double base = (p >= 0)
                        ? parcel_sig[static_cast<size_t>(p * kNumVolumes + k)]
                        : 0.0;
                    double val = 1000.0 + 10.0 * (base + kVertexNoiseSd * rng_vert.normal());
                    hemi_buf[k * kHemiVertices + lv] = static_cast<float>(val);
                }
            }
        }

        const std::string pfx_l =
            std::string(sub_tag) + "_task-Test_" + run_tag + "_hemi-L_space-fsaverage5_bold";
        const std::string pfx_r =
            std::string(sub_tag) + "_task-Test_" + run_tag + "_hemi-R_space-fsaverage5_bold";

        write_gifti_hemi(func_dir / (pfx_l + ".func.gii"), hemi_l.data(), true);
        write_sidecar_json(func_dir / (pfx_l + ".json"), s + 1, r + 1);
        write_gifti_hemi(func_dir / (pfx_r + ".func.gii"), hemi_r.data(), false);
        write_sidecar_json(func_dir / (pfx_r + ".json"), s + 1, r + 1);
    };

    // Run up to 10 worker threads across the 30 (subject, run) tasks
    {
        constexpr int kMaxThreads = 10;
        std::vector<std::thread> pool;
        int next_job = 0;
        std::mutex mtx;
        auto worker = [&]() {
            while (true) {
                int job = -1;
                {
                    std::lock_guard<std::mutex> lk(mtx);
                    if (next_job < kNumSubjects * kNumRuns) job = next_job++;
                }
                if (job < 0) break;
                gen_subject_run(job / kNumRuns, job % kNumRuns);
            }
        };
        for (int t = 0; t < kMaxThreads; ++t) pool.emplace_back(worker);
        for (auto& th : pool) th.join();
    }

    // 6. Create Q1-style top-level convenience relative symlinks
    auto force_symlink = [&](const fs::path& target, const fs::path& link_path) {
        std::error_code ec;
        fs::remove(link_path, ec);
        fs::create_symlink(target, link_path, ec);
        if (ec) die("failed creating symlink " + link_path.string() + ": " + ec.message());
    };
    force_symlink("a3-q1/preds", out_root / "preds");
    for (int s = 1; s <= kNumSubjects; ++s) {
        char stag[16];
        std::snprintf(stag, sizeof(stag), "sub-00%d", s);
        force_symlink(fs::path("derivatives/fmriprep-25.2.8") / stag, out_root / stag);
    }

    std::printf("[gen_q4] completed synthetic BASE tree at %s\n", out_root.string().c_str());
    return 0;
}
