// [Sato] A3 Q1 — Lane A, Item 4: Deterministic synthetic fMRI + prediction dataset generator.
// C++23, self-contained (zero external libraries), thread-order-independent counter PRNG.
//
// Generative model:
//   Data_{s,R,v}(t_k) = gain_v * P^{(true)}_{R,v}(t_k - 5 s) + eps_{s,R,v,k},
//   t_k = StartTime + k * TR = 0.709 + 1.5 * k  (k = 0..409),
//   eps_{s,R,v,k} ~ N(0, 1) i.i.d. via counter-based SplitMix64 + Box-Muller.
//
// Smooth prediction P^{(set)}_{R,v}(u) for set in {true, wrongtrack, indexplus1}:
//   q = floor(u / 15), tau = u - 15 * q in [0, 15)
//   P^{(set)}_{R,v}(u) = w_prof(v) * g(tau) + sum_{d=0..3} w_spec(v, d) * c^{(set)}_{R,d}(q, tau)
// where g(tau) is a C^inf 15-s periodic shared profile and c^{(set)}_{R,d}(q, tau) uses
// C^1-boundary-vanishing smooth basis functions sin(pi*tau/15)*sin(m*pi*tau/15) (m = 1..4).

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

namespace {

constexpr int kNSubjects = 5;
constexpr int kNRuns = 6;
constexpr int kNHemiVerts = 10242;
constexpr int kNVerts = 20484;
constexpr int kNVols = 410;
constexpr int kNPredSecs = 615;
constexpr int kNAligned = 585;
constexpr int kNReps = 4;
constexpr int kRepPeriod = 150;
constexpr int kUsablePhases = 135;
constexpr int kClipLen = 15;
constexpr int kClipsPerRunUsed = 9;
constexpr int kTotalClipsUsed = kNRuns * kClipsPerRunUsed;
constexpr int kConcatLen = 810;

constexpr double kTR = 1.5;
constexpr double kStartTime = 0.709;
constexpr double kFirstSec = 15.0;
constexpr double kHrfOffset = 5.0;
constexpr double kPi = 3.141592653589793238462643383279502884;

constexpr uint64_t kClipSeed = 0x20261218A304ULL;
constexpr uint64_t kNoiseSeed = 0x20261218B01DULL;

uint64_t splitmix64(uint64_t seed, uint64_t k) noexcept {
    uint64_t x = seed + (k + 1ULL) * 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

double uniform_pm1(uint64_t seed, uint64_t k) noexcept {
    const double u = static_cast<double>(splitmix64(seed, k) >> 11) * (1.0 / static_cast<double>(1ULL << 53));
    return 2.0 * u - 1.0;
}

double standard_normal(uint64_t seed, uint64_t pair_index) noexcept {
    const uint64_t r0 = splitmix64(seed, pair_index * 2ULL);
    const uint64_t r1 = splitmix64(seed, pair_index * 2ULL + 1ULL);
    const double u1 = static_cast<double>((r0 >> 11) + 1ULL) * (1.0 / static_cast<double>((1ULL << 53) + 1ULL));
    const double u2 = static_cast<double>(r1 >> 11) * (1.0 / static_cast<double>(1ULL << 53));
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * kPi * u2);
}

int32_t read_be32(const std::vector<uint8_t>& buf, size_t pos) {
    if (pos + 4 > buf.size()) {
        throw std::runtime_error("Unexpected EOF in .annot");
    }
    const uint32_t u = (static_cast<uint32_t>(buf[pos]) << 24) |
                       (static_cast<uint32_t>(buf[pos + 1]) << 16) |
                       (static_cast<uint32_t>(buf[pos + 2]) << 8) |
                       static_cast<uint32_t>(buf[pos + 3]);
    return static_cast<int32_t>(u);
}

struct AnnotParsed {
    int n_vertices = 0;
    std::vector<int> vertex_struct_id;
    std::vector<std::pair<int, std::string>> entries;
};

AnnotParsed parse_annot_file(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    if (!in) {
        throw std::runtime_error("Cannot open annot file: " + p.string());
    }
    std::vector<uint8_t> raw((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    const int nv = read_be32(raw, 0);
    if (nv != kNHemiVerts) {
        throw std::runtime_error("Unexpected vertex count in " + p.string());
    }
    const size_t tab = 4 + static_cast<size_t>(nv) * 8;
    const int tag = read_be32(raw, tab);
    const int ver = read_be32(raw, tab + 4);
    const int max_struct = read_be32(raw, tab + 8);
    const int flen = read_be32(raw, tab + 12);
    if (tag != 1 || ver != -2 || max_struct <= 0 || flen < 0) {
        throw std::runtime_error("Unsupported annot table header in " + p.string());
    }
    size_t pos = tab + 16 + static_cast<size_t>(flen);
    const int n_entries = read_be32(raw, pos);
    pos += 4;
    if (n_entries <= 0 || n_entries > 1024) {
        throw std::runtime_error("Invalid n_entries in " + p.string());
    }

    struct Entry {
        int id;
        int code;
        std::string name;
    };
    std::vector<Entry> table;
    table.reserve(static_cast<size_t>(n_entries));
    AnnotParsed out;
    out.n_vertices = nv;

    for (int e = 0; e < n_entries; ++e) {
        const int id = read_be32(raw, pos);
        const int nlen = read_be32(raw, pos + 4);
        pos += 8;
        if (nlen < 0 || pos + static_cast<size_t>(nlen) + 16 > raw.size()) {
            throw std::runtime_error("Truncated annot entry in " + p.string());
        }
        std::string name(reinterpret_cast<const char*>(raw.data() + pos), static_cast<size_t>(nlen));
        while (!name.empty() && name.back() == '\0') {
            name.pop_back();
        }
        pos += static_cast<size_t>(nlen);
        const int r = read_be32(raw, pos);
        const int g = read_be32(raw, pos + 4);
        const int b = read_be32(raw, pos + 8);
        pos += 16;
        const int code = r | (g << 8) | (b << 16);
        table.push_back(Entry{id, code, name});
        out.entries.emplace_back(id, name);
    }
    if (pos != raw.size()) {
        throw std::runtime_error("Trailing bytes in annot file: " + p.string());
    }

    out.vertex_struct_id.assign(static_cast<size_t>(nv), -2);
    for (int i = 0; i < nv; ++i) {
        const int vno = read_be32(raw, 4 + static_cast<size_t>(i) * 8);
        const int code = read_be32(raw, 8 + static_cast<size_t>(i) * 8);
        if (vno < 0 || vno >= nv || out.vertex_struct_id[static_cast<size_t>(vno)] != -2) {
            throw std::runtime_error("Invalid vertex entry in " + p.string());
        }
        int hit = -1;
        int hits = 0;
        for (const auto& ent : table) {
            if (ent.code == code) {
                hit = ent.id;
                ++hits;
            }
        }
        out.vertex_struct_id[static_cast<size_t>(vno)] = (hits == 1) ? hit : -1;
    }
    return out;
}

// RFC 1950 zlib stream with stored DEFLATE block(s) + big-endian Adler-32, then RFC 4648 Base64.
void encode_zlib_stored_base64(const float* vals, size_t n_floats, std::string& b64_out) {
    const size_t raw_len = n_floats * 4;
    // n_floats == 10242 => raw_len == 40968 <= 65535 (fits in 1 stored block; < 65536 inflate cap).
    if (raw_len > 65535) {
        throw std::runtime_error("Array exceeds single stored DEFLATE block");
    }
    std::vector<uint8_t> zbuf(2 + 5 + raw_len + 4);
    zbuf[0] = 0x78;
    zbuf[1] = 0x01; // (0x7801 % 31) == 0, CM=8, CINFO=7, FLEVEL=0
    zbuf[2] = 0x01; // BFINAL=1, BTYPE=00 (stored)
    const uint16_t len16 = static_cast<uint16_t>(raw_len);
    const uint16_t nlen16 = static_cast<uint16_t>(~len16);
    zbuf[3] = static_cast<uint8_t>(len16 & 0xFF);
    zbuf[4] = static_cast<uint8_t>((len16 >> 8) & 0xFF);
    zbuf[5] = static_cast<uint8_t>(nlen16 & 0xFF);
    zbuf[6] = static_cast<uint8_t>((nlen16 >> 8) & 0xFF);

    uint8_t* payload = zbuf.data() + 7;
    for (size_t i = 0; i < n_floats; ++i) {
        const uint32_t bits = std::bit_cast<uint32_t>(vals[i]);
        payload[4 * i + 0] = static_cast<uint8_t>(bits & 0xFF);
        payload[4 * i + 1] = static_cast<uint8_t>((bits >> 8) & 0xFF);
        payload[4 * i + 2] = static_cast<uint8_t>((bits >> 16) & 0xFF);
        payload[4 * i + 3] = static_cast<uint8_t>((bits >> 24) & 0xFF);
    }

    uint32_t s1 = 1;
    uint32_t s2 = 0;
    size_t idx = 0;
    while (idx < raw_len) {
        const size_t chunk = std::min<size_t>(5552, raw_len - idx);
        for (size_t k = 0; k < chunk; ++k) {
            s1 += payload[idx + k];
            s2 += s1;
        }
        s1 %= 65521;
        s2 %= 65521;
        idx += chunk;
    }
    const uint32_t adler = (s2 << 16) | s1;
    const size_t tail = 7 + raw_len;
    zbuf[tail + 0] = static_cast<uint8_t>((adler >> 24) & 0xFF);
    zbuf[tail + 1] = static_cast<uint8_t>((adler >> 16) & 0xFF);
    zbuf[tail + 2] = static_cast<uint8_t>((adler >> 8) & 0xFF);
    zbuf[tail + 3] = static_cast<uint8_t>(adler & 0xFF);

    static constexpr char kB64[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    const size_t zlen = zbuf.size();
    const size_t out_len = ((zlen + 2) / 3) * 4;
    b64_out.resize(out_len);
    size_t o = 0;
    size_t i = 0;
    while (i + 3 <= zlen) {
        const uint32_t acc = (static_cast<uint32_t>(zbuf[i]) << 16) |
                             (static_cast<uint32_t>(zbuf[i + 1]) << 8) |
                             static_cast<uint32_t>(zbuf[i + 2]);
        b64_out[o + 0] = kB64[(acc >> 18) & 63];
        b64_out[o + 1] = kB64[(acc >> 12) & 63];
        b64_out[o + 2] = kB64[(acc >> 6) & 63];
        b64_out[o + 3] = kB64[acc & 63];
        i += 3;
        o += 4;
    }
    if (i < zlen) {
        const size_t rem = zlen - i;
        uint32_t acc = static_cast<uint32_t>(zbuf[i]) << 16;
        if (rem == 2) {
            acc |= static_cast<uint32_t>(zbuf[i + 1]) << 8;
        }
        b64_out[o + 0] = kB64[(acc >> 18) & 63];
        b64_out[o + 1] = kB64[(acc >> 12) & 63];
        b64_out[o + 2] = (rem == 2) ? kB64[(acc >> 6) & 63] : '=';
        b64_out[o + 3] = '=';
    }
}

void write_gifti_func(const fs::path& out_path, bool is_left, const std::vector<float>& vol_major_data) {
    // vol_major_data layout: [kNVols][kNHemiVerts]
    if (vol_major_data.size() != static_cast<size_t>(kNVols * kNHemiVerts)) {
        throw std::runtime_error("Bad volume buffer size for GIFTI write");
    }
    std::ofstream out(out_path, std::ios::binary);
    if (!out) {
        throw std::runtime_error("Cannot open GIFTI output: " + out_path.string());
    }
    const char* anat = is_left ? "CortexLeft" : "CortexRight";
    out << "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
        << "<!DOCTYPE GIFTI SYSTEM \"http://www.nitrc.org/frs/download.php/115/gifti.dtd\">\n"
        << "<GIFTI Version=\"1.0\" NumberOfDataArrays=\"" << kNVols << "\">"
        << "<MetaData>"
        << "<MD><Name>UserName</Name><Value>sounio</Value></MD>"
        << "<MD><Name>Date</Name><Value>Fri Dec 18 14:00:00 2026</Value></MD>"
        << "<MD><Name>gifticlib-version</Name><Value>gifti library version 1.09, 28 June, 2010</Value></MD>"
        << "<MD><Name>AnatomicalStructurePrimary</Name><Value>" << anat << "</Value></MD>"
        << "</MetaData><LabelTable />";

    static const char* kArrayOpen =
        "<DataArray Intent=\"NIFTI_INTENT_TIME_SERIES\" DataType=\"NIFTI_TYPE_FLOAT32\" "
        "ArrayIndexingOrder=\"RowMajorOrder\" Dimensionality=\"1\" "
        "Encoding=\"GZipBase64Binary\" Endian=\"LittleEndian\" "
        "ExternalFileName=\"\" ExternalFileOffset=\"0\" Dim0=\"10242\">"
        "<MetaData><MD><Name>TimeStep</Name><Value>0.000000</Value></MD></MetaData>"
        "<CoordinateSystemTransformMatrix>"
        "<DataSpace>NIFTI_XFORM_UNKNOWN</DataSpace>"
        "<TransformedSpace>NIFTI_XFORM_UNKNOWN</TransformedSpace>"
        "<MatrixData>  1.000000   0.000000   0.000000   0.000000\n"
        "  0.000000   1.000000   0.000000   0.000000\n"
        "  0.000000   0.000000   1.000000   0.000000\n"
        "  0.000000   0.000000   0.000000   1.000000</MatrixData>"
        "</CoordinateSystemTransformMatrix><Data>";

    std::string b64;
    for (int k = 0; k < kNVols; ++k) {
        encode_zlib_stored_base64(vol_major_data.data() + static_cast<size_t>(k * kNHemiVerts),
                                  static_cast<size_t>(kNHemiVerts), b64);
        out << kArrayOpen << b64 << "</Data></DataArray>";
    }
    out << "</GIFTI>";
    out.flush();
    if (!out) {
        throw std::runtime_error("Write error on GIFTI output: " + out_path.string());
    }
}

void write_sidecar_json(const fs::path& out_path, int subj_1based, int run_1based) {
    std::ofstream out(out_path, std::ios::binary);
    if (!out) {
        throw std::runtime_error("Cannot open JSON sidecar: " + out_path.string());
    }
    char sub_buf[16];
    char run_buf[16];
    std::snprintf(sub_buf, sizeof(sub_buf), "sub-%03d", subj_1based);
    std::snprintf(run_buf, sizeof(run_buf), "run-%02d", run_1based);
    out << "{\n"
        << "  \"DelayTime\": 0.08250000002000002,\n"
        << "  \"RepetitionTime\": 1.5,\n"
        << "  \"SliceTimingCorrected\": true,\n"
        << "  \"Sources\": [\n"
        << "    \"bids:raw:" << sub_buf << "/func/" << sub_buf << "_task-Test_" << run_buf << "_bold.nii\"\n"
        << "  ],\n"
        << "  \"StartTime\": 0.709,\n"
        << "  \"TaskName\": \"Test\"\n"
        << "}";
    if (!out) {
        throw std::runtime_error("Write error on JSON sidecar: " + out_path.string());
    }
}

struct SyntheticModel {
    // 180 distinct synthetic clips:
    //   0..59   : true (6 runs x 10 clips)
    //   60..119 : wrongtrack (6 runs x 10 clips, distinct from true and run k+1)
    //   120..179: indexplus1 (6 runs x 10 clips, distinct from true and wrongtrack)
    double coeffs[180][4][4]{};
    std::vector<double> w_prof;              // [kNVerts]
    std::array<std::vector<double>, 4> w_sp; // 4 x [kNVerts]
    std::vector<double> gain;                // [kNVerts]
    std::vector<int> aud_vertices;           // sorted vertex indices in [0, 20484)

    SyntheticModel(const AnnotParsed& lh_a2009, const AnnotParsed& rh_a2009,
                   const AnnotParsed& lh_sch200, const AnnotParsed& rh_sch200) {
        uint64_t idx = 0;
        for (int cid = 0; cid < 180; ++cid) {
            for (int d = 0; d < 4; ++d) {
                for (int m = 0; m < 4; ++m) {
                    coeffs[cid][d][m] = 1.05 * uniform_pm1(kClipSeed, idx++);
                }
            }
        }

        auto find_aud_id = [](const AnnotParsed& a) -> int {
            for (const auto& [id, name] : a.entries) {
                if (name == "G_temp_sup-G_T_transv") {
                    return id;
                }
            }
            throw std::runtime_error("G_temp_sup-G_T_transv not found in aparc.a2009s.annot");
        };
        const int lh_aud_id = find_aud_id(lh_a2009);
        const int rh_aud_id = find_aud_id(rh_a2009);

        std::vector<bool> is_aud(kNVerts, false);
        for (int v = 0; v < kNHemiVerts; ++v) {
            if (lh_a2009.vertex_struct_id[static_cast<size_t>(v)] == lh_aud_id) {
                aud_vertices.push_back(v);
                is_aud[static_cast<size_t>(v)] = true;
            }
        }
        for (int v = 0; v < kNHemiVerts; ++v) {
            if (rh_a2009.vertex_struct_id[static_cast<size_t>(v)] == rh_aud_id) {
                aud_vertices.push_back(kNHemiVerts + v);
                is_aud[static_cast<size_t>(kNHemiVerts + v)] = true;
            }
        }
        if (aud_vertices.empty()) {
            throw std::runtime_error("AUD vertex set is empty");
        }

        w_prof.resize(kNVerts);
        for (int d = 0; d < 4; ++d) {
            w_sp[static_cast<size_t>(d)].resize(kNVerts);
        }
        gain.assign(kNVerts, 0.0);

        for (int v = 0; v < kNVerts; ++v) {
            w_prof[static_cast<size_t>(v)] = 1.0 + 0.25 * std::cos(0.013 * static_cast<double>(v));
            for (int d = 0; d < 4; ++d) {
                w_sp[static_cast<size_t>(d)][static_cast<size_t>(v)] =
                    0.5 * (1.0 + 0.4 * std::cos(0.017 * static_cast<double>(v) + 1.57 * static_cast<double>(d)));
            }

            // Parcel assignment for non-AUD vertices: medial wall (0) and parcels 181..200 have gain 0
            // so both nc >= 0.2 and nc < 0.2 (ratio = NA) are exercised.
            int parcel_1based = 0;
            if (v < kNHemiVerts) {
                const int sid = lh_sch200.vertex_struct_id[static_cast<size_t>(v)];
                parcel_1based = (sid > 0) ? sid : 0;
            } else {
                const int sid = rh_sch200.vertex_struct_id[static_cast<size_t>(v - kNHemiVerts)];
                parcel_1based = (sid > 0) ? (100 + sid) : 0;
            }
            if (parcel_1based >= 1 && parcel_1based <= 180) {
                gain[static_cast<size_t>(v)] =
                    0.045 + 0.030 * (static_cast<double>(parcel_1based % 7) / 6.0) +
                    0.010 * std::cos(0.031 * static_cast<double>(v));
            } else {
                gain[static_cast<size_t>(v)] = 0.0;
            }
        }

        // Explicit AUD gain profile: gain_v = 0.085 + 0.025 * cos(2*pi*m / M_AUD)
        const size_t m_aud = aud_vertices.size();
        for (size_t m = 0; m < m_aud; ++m) {
            const int v = aud_vertices[m];
            gain[static_cast<size_t>(v)] =
                0.085 + 0.025 * std::cos(2.0 * kPi * static_cast<double>(m) / static_cast<double>(m_aud));
        }
    }

    static int slot_clip_id(int set_id, int run_idx, int q) noexcept {
        // q <= 0 uses clip 9 (matching row 0 == row 40 warm-up convention); q in 1..40 repeats 0..9 four times.
        const int c_in_run = (q <= 0) ? 9 : ((q - 1) % 10);
        return set_id * 60 + run_idx * 10 + c_in_run;
    }

    void eval_latent(int set_id, int run_idx, double u, double& g_out, std::array<double, 4>& c_out) const noexcept {
        const int q = static_cast<int>(std::floor(u / 15.0));
        const double tau = u - 15.0 * static_cast<double>(q);
        g_out = 1.15 * std::sin(2.0 * kPi * tau / 15.0) + 0.60 * std::sin(4.0 * kPi * tau / 15.0);
        const double s1 = std::sin(kPi * tau / 15.0);
        const double phi[4] = {
            s1 * s1,
            s1 * std::sin(2.0 * kPi * tau / 15.0),
            s1 * std::sin(3.0 * kPi * tau / 15.0),
            s1 * std::sin(4.0 * kPi * tau / 15.0),
        };
        const int cid = slot_clip_id(set_id, run_idx, q);
        for (int d = 0; d < 4; ++d) {
            c_out[static_cast<size_t>(d)] =
                coeffs[cid][d][0] * phi[0] + coeffs[cid][d][1] * phi[1] +
                coeffs[cid][d][2] * phi[2] + coeffs[cid][d][3] * phi[3];
        }
    }

    double eval_loudness(int run_idx, double u) const noexcept {
        double g = 0.0;
        std::array<double, 4> c{};
        eval_latent(0, run_idx, u, g, c);
        const double mod = 0.020 * std::sin(kPi * (u - 15.0 * std::floor(u / 15.0)) / 15.0) +
                           0.012 * std::tanh(0.5 * c[0]);
        return 0.100 + mod;
    }
};

double pearson_r(const std::vector<double>& x, const std::vector<double>& y) {
    const size_t n = x.size();
    double mx = 0.0, my = 0.0;
    for (size_t i = 0; i < n; ++i) {
        mx += x[i];
        my += y[i];
    }
    mx /= static_cast<double>(n);
    my /= static_cast<double>(n);
    double sxx = 0.0, syy = 0.0, sxy = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double dx = x[i] - mx;
        const double dy = y[i] - my;
        sxx += dx * dx;
        syy += dy * dy;
        sxy += dx * dy;
    }
    return sxy / std::sqrt(sxx * syy);
}

std::vector<double> subtract_clip_profile(const std::vector<double>& s) {
    // s has 54 * 15 = 810 samples
    std::array<double, kClipLen> prof{};
    for (int c = 0; c < kTotalClipsUsed; ++c) {
        for (int tau = 0; tau < kClipLen; ++tau) {
            prof[static_cast<size_t>(tau)] += s[static_cast<size_t>(c * kClipLen + tau)];
        }
    }
    for (int tau = 0; tau < kClipLen; ++tau) {
        prof[static_cast<size_t>(tau)] /= static_cast<double>(kTotalClipsUsed);
    }
    std::vector<double> out(s.size());
    for (int c = 0; c < kTotalClipsUsed; ++c) {
        for (int tau = 0; tau < kClipLen; ++tau) {
            out[static_cast<size_t>(c * kClipLen + tau)] =
                s[static_cast<size_t>(c * kClipLen + tau)] - prof[static_cast<size_t>(tau)];
        }
    }
    return out;
}

std::string fmt17(double v) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.17g", v);
    return std::string(buf);
}

std::string fmt6(double v) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.6f", v);
    return std::string(buf);
}

} // namespace

int main(int argc, char** argv) {
    try {
        fs::path real_base = "/orangefs/training/claude/tribe-music";
        fs::path out_synth = "/orangefs/training/claude/tribe-music/a3-q1/synthetic";
        unsigned n_threads = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));

        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--base" && i + 1 < argc) {
                real_base = argv[++i];
            } else if (arg == "--out" && i + 1 < argc) {
                out_synth = argv[++i];
            } else if (arg == "--threads" && i + 1 < argc) {
                n_threads = static_cast<unsigned>(std::max(1, std::atoi(argv[++i])));
            } else {
                throw std::runtime_error("Unknown argument: " + arg);
            }
        }

        // Read ONLY the 4 fsaverage5 parcellation .annot files (zero real BOLD or real prediction reads).
        const fs::path src_a2009_dir =
            real_base / "images/fmriprep-25.2.8/opt/freesurfer/subjects/fsaverage5/label";
        const fs::path src_sch200_dir = real_base / "data/schaefer2018-200-fsaverage5";

        const AnnotParsed lh_a2009 = parse_annot_file(src_a2009_dir / "lh.aparc.a2009s.annot");
        const AnnotParsed rh_a2009 = parse_annot_file(src_a2009_dir / "rh.aparc.a2009s.annot");
        const AnnotParsed lh_sch200 =
            parse_annot_file(src_sch200_dir / "lh.Schaefer2018_200Parcels_7Networks_order.annot");
        const AnnotParsed rh_sch200 =
            parse_annot_file(src_sch200_dir / "rh.Schaefer2018_200Parcels_7Networks_order.annot");

        const SyntheticModel model(lh_a2009, rh_a2009, lh_sch200, rh_sch200);
        const size_t m_aud = model.aud_vertices.size();
        std::cout << "[synth_gen] AUD vertices: " << m_aud << " (expected 85)\n";

        // Prepare output directory hierarchy matching BASE layout + convenience top-level symlinks.
        const fs::path dst_preds_dir = out_synth / "a3-q1/preds";
        const fs::path dst_loud_dir = out_synth / "a3-q1/loud";
        const fs::path dst_deriv_dir = out_synth / "derivatives/fmriprep-25.2.8";
        const fs::path dst_a2009_dir =
            out_synth / "images/fmriprep-25.2.8/opt/freesurfer/subjects/fsaverage5/label";
        const fs::path dst_sch200_dir = out_synth / "data/schaefer2018-200-fsaverage5";

        fs::create_directories(dst_preds_dir);
        fs::create_directories(dst_loud_dir);
        fs::create_directories(dst_a2009_dir);
        fs::create_directories(dst_sch200_dir);
        for (int s = 1; s <= kNSubjects; ++s) {
            char sub_buf[16];
            std::snprintf(sub_buf, sizeof(sub_buf), "sub-%03d", s);
            fs::create_directories(dst_deriv_dir / sub_buf / "func");
        }

        // Copy the 4 fsaverage5 parcellation .annot files so --base=<out_synth> is 100% self-contained.
        fs::copy_file(src_a2009_dir / "lh.aparc.a2009s.annot",
                      dst_a2009_dir / "lh.aparc.a2009s.annot",
                      fs::copy_options::overwrite_existing);
        fs::copy_file(src_a2009_dir / "rh.aparc.a2009s.annot",
                      dst_a2009_dir / "rh.aparc.a2009s.annot",
                      fs::copy_options::overwrite_existing);
        fs::copy_file(src_sch200_dir / "lh.Schaefer2018_200Parcels_7Networks_order.annot",
                      dst_sch200_dir / "lh.Schaefer2018_200Parcels_7Networks_order.annot",
                      fs::copy_options::overwrite_existing);
        fs::copy_file(src_sch200_dir / "rh.Schaefer2018_200Parcels_7Networks_order.annot",
                      dst_sch200_dir / "rh.Schaefer2018_200Parcels_7Networks_order.annot",
                      fs::copy_options::overwrite_existing);

        auto ensure_rel_symlink = [](const fs::path& target_rel, const fs::path& link_path) {
            std::error_code ec;
            if (fs::is_symlink(link_path, ec) || fs::exists(link_path, ec)) {
                fs::remove(link_path, ec);
            }
            fs::create_symlink(target_rel, link_path);
        };
        ensure_rel_symlink("a3-q1/preds", out_synth / "preds");
        ensure_rel_symlink("a3-q1/loud", out_synth / "loud");
        for (int s = 1; s <= kNSubjects; ++s) {
            char sub_buf[16];
            std::snprintf(sub_buf, sizeof(sub_buf), "sub-%03d", s);
            ensure_rel_symlink(fs::path("derivatives/fmriprep-25.2.8") / sub_buf, out_synth / sub_buf);
        }

        // 1. Write 18 prediction files [20484][615] little-endian float32 (true, wrongtrack, indexplus1)
        //    and keep AUD prediction series in memory for exact reference calculation.
        const std::array<std::string, 3> set_names = {"true", "wrongtrack", "indexplus1"};
        // aud_pred_f32[set][run][m_aud][615]
        std::array<std::array<std::vector<double>, kNRuns>, 3> aud_pred_mean;

        for (int sid = 0; sid < 3; ++sid) {
            for (int r = 0; r < kNRuns; ++r) {
                std::vector<double> g_sec(kNPredSecs);
                std::array<std::vector<double>, 4> c_sec;
                for (int d = 0; d < 4; ++d) {
                    c_sec[static_cast<size_t>(d)].resize(kNPredSecs);
                }
                for (int sec = 0; sec < kNPredSecs; ++sec) {
                    std::array<double, 4> c_tmp{};
                    model.eval_latent(sid, r, static_cast<double>(sec), g_sec[static_cast<size_t>(sec)], c_tmp);
                    for (int d = 0; d < 4; ++d) {
                        c_sec[static_cast<size_t>(d)][static_cast<size_t>(sec)] = c_tmp[static_cast<size_t>(d)];
                    }
                }

                std::vector<float> buf(static_cast<size_t>(kNVerts * kNPredSecs));
                for (int v = 0; v < kNVerts; ++v) {
                    const double wp = model.w_prof[static_cast<size_t>(v)];
                    const double ws0 = model.w_sp[0][static_cast<size_t>(v)];
                    const double ws1 = model.w_sp[1][static_cast<size_t>(v)];
                    const double ws2 = model.w_sp[2][static_cast<size_t>(v)];
                    const double ws3 = model.w_sp[3][static_cast<size_t>(v)];
                    float* row = buf.data() + static_cast<size_t>(v * kNPredSecs);
                    for (int sec = 0; sec < kNPredSecs; ++sec) {
                        const double val = wp * g_sec[static_cast<size_t>(sec)] +
                                           ws0 * c_sec[0][static_cast<size_t>(sec)] +
                                           ws1 * c_sec[1][static_cast<size_t>(sec)] +
                                           ws2 * c_sec[2][static_cast<size_t>(sec)] +
                                           ws3 * c_sec[3][static_cast<size_t>(sec)];
                        row[sec] = static_cast<float>(val);
                    }
                }

                // Store exact float32->float64 AUD region prediction series for seconds 0..614
                aud_pred_mean[static_cast<size_t>(sid)][static_cast<size_t>(r)].assign(kNPredSecs, 0.0);
                for (size_t m = 0; m < m_aud; ++m) {
                    const int v = model.aud_vertices[m];
                    const float* row = buf.data() + static_cast<size_t>(v * kNPredSecs);
                    for (int sec = 0; sec < kNPredSecs; ++sec) {
                        aud_pred_mean[static_cast<size_t>(sid)][static_cast<size_t>(r)][static_cast<size_t>(sec)] +=
                            static_cast<double>(row[sec]);
                    }
                }
                for (int sec = 0; sec < kNPredSecs; ++sec) {
                    aud_pred_mean[static_cast<size_t>(sid)][static_cast<size_t>(r)][static_cast<size_t>(sec)] /=
                        static_cast<double>(m_aud);
                }

                char fname[64];
                std::snprintf(fname, sizeof(fname), "%s-run-%02d.f32", set_names[static_cast<size_t>(sid)].c_str(), r + 1);
                const fs::path fpath = dst_preds_dir / fname;
                std::ofstream out(fpath, std::ios::binary);
                if (!out) {
                    throw std::runtime_error("Cannot open prediction output: " + fpath.string());
                }
                // Little-endian float32 write
                static_assert(std::endian::native == std::endian::little, "Little-endian host required");
                out.write(reinterpret_cast<const char*>(buf.data()),
                          static_cast<std::streamsize>(buf.size() * sizeof(float)));
                if (!out) {
                    throw std::runtime_error("Failed writing prediction output: " + fpath.string());
                }
            }
        }

        // 2. Write 6 loudness files loud/run-0R.txt (615 lines, %.17g)
        std::array<std::vector<double>, kNRuns> loud_runs;
        for (int r = 0; r < kNRuns; ++r) {
            loud_runs[static_cast<size_t>(r)].resize(kNPredSecs);
            char fname[32];
            std::snprintf(fname, sizeof(fname), "run-%02d.txt", r + 1);
            std::ofstream out(dst_loud_dir / fname, std::ios::binary);
            if (!out) {
                throw std::runtime_error("Cannot open loudness output");
            }
            for (int sec = 0; sec < kNPredSecs; ++sec) {
                const double rms = model.eval_loudness(r, static_cast<double>(sec));
                loud_runs[static_cast<size_t>(r)][static_cast<size_t>(sec)] = rms;
                out << fmt17(rms) << "\n";
            }
        }

        // 3. Precompute noiseless BOLD signal gain_v * P^{(true)}_{R,v}(t_k - 5 s) at the 410 volume times
        //    so all 5 subjects share the exact deterministic evoked signal per run.
        //    noiseless[run][v * 410 + k]
        std::array<std::vector<double>, kNRuns> noiseless;
        for (int r = 0; r < kNRuns; ++r) {
            noiseless[static_cast<size_t>(r)].resize(static_cast<size_t>(kNVerts * kNVols));
            std::vector<double> g_vol(kNVols);
            std::array<std::vector<double>, 4> c_vol;
            for (int d = 0; d < 4; ++d) {
                c_vol[static_cast<size_t>(d)].resize(kNVols);
            }
            for (int k = 0; k < kNVols; ++k) {
                const double t_acq = kStartTime + kTR * static_cast<double>(k);
                std::array<double, 4> c_tmp{};
                model.eval_latent(0, r, t_acq - kHrfOffset, g_vol[static_cast<size_t>(k)], c_tmp);
                for (int d = 0; d < 4; ++d) {
                    c_vol[static_cast<size_t>(d)][static_cast<size_t>(k)] = c_tmp[static_cast<size_t>(d)];
                }
            }
            for (int v = 0; v < kNVerts; ++v) {
                const double gv = model.gain[static_cast<size_t>(v)];
                double* dst = noiseless[static_cast<size_t>(r)].data() + static_cast<size_t>(v * kNVols);
                if (gv == 0.0) {
                    std::fill(dst, dst + kNVols, 0.0);
                    continue;
                }
                const double wp = model.w_prof[static_cast<size_t>(v)];
                const double ws0 = model.w_sp[0][static_cast<size_t>(v)];
                const double ws1 = model.w_sp[1][static_cast<size_t>(v)];
                const double ws2 = model.w_sp[2][static_cast<size_t>(v)];
                const double ws3 = model.w_sp[3][static_cast<size_t>(v)];
                for (int k = 0; k < kNVols; ++k) {
                    const double pval = wp * g_vol[static_cast<size_t>(k)] +
                                        ws0 * c_vol[0][static_cast<size_t>(k)] +
                                        ws1 * c_vol[1][static_cast<size_t>(k)] +
                                        ws2 * c_vol[2][static_cast<size_t>(k)] +
                                        ws3 * c_vol[3][static_cast<size_t>(k)];
                    dst[k] = gv * pval;
                }
            }
        }

        // 4. Generate 5 subjects x 6 runs x 2 hemispheres GIFTI + JSON sidecars in parallel,
        //    and keep the exact float32-quantized AUD BOLD volumes [subj][run][m_aud][410] for verification.
        std::array<std::array<std::vector<double>, kNRuns>, kNSubjects> aud_bold_f32;
        for (int s = 0; s < kNSubjects; ++s) {
            for (int r = 0; r < kNRuns; ++r) {
                aud_bold_f32[static_cast<size_t>(s)][static_cast<size_t>(r)].resize(m_aud * kNVols);
            }
        }

        std::vector<int> aud_rank_of_vertex(kNVerts, -1);
        for (size_t m = 0; m < m_aud; ++m) {
            aud_rank_of_vertex[static_cast<size_t>(model.aud_vertices[m])] = static_cast<int>(m);
        }

        std::atomic<int> next_task{0};
        std::atomic<bool> worker_failed{false};
        std::string worker_err;
        std::mutex err_mu;

        auto worker_fn = [&]() {
            std::vector<float> lh_vol_major(static_cast<size_t>(kNVols * kNHemiVerts));
            std::vector<float> rh_vol_major(static_cast<size_t>(kNVols * kNHemiVerts));
            while (true) {
                const int task = next_task.fetch_add(1);
                if (task >= kNSubjects * kNRuns) {
                    break;
                }
                try {
                    const int s = task / kNRuns;
                    const int r = task % kNRuns;
                    const double* sig_run = noiseless[static_cast<size_t>(r)].data();
                    double* aud_dst = aud_bold_f32[static_cast<size_t>(s)][static_cast<size_t>(r)].data();

                    for (int v = 0; v < kNVerts; ++v) {
                        const uint64_t base_counter =
                            ((static_cast<uint64_t>(s) * kNRuns + static_cast<uint64_t>(r)) * kNVerts +
                             static_cast<uint64_t>(v)) *
                            kNVols;
                        const double* sig_v = sig_run + static_cast<size_t>(v * kNVols);
                        const int arank = aud_rank_of_vertex[static_cast<size_t>(v)];
                        const bool is_left = (v < kNHemiVerts);
                        const int hv = is_left ? v : (v - kNHemiVerts);
                        float* hemi_buf = is_left ? lh_vol_major.data() : rh_vol_major.data();

                        for (int k = 0; k < kNVols; ++k) {
                            const double eps = standard_normal(kNoiseSeed, base_counter + static_cast<uint64_t>(k));
                            const float y_f32 = static_cast<float>(sig_v[k] + eps);
                            hemi_buf[static_cast<size_t>(k * kNHemiVerts + hv)] = y_f32;
                            if (arank >= 0) {
                                aud_dst[static_cast<size_t>(arank * kNVols + k)] = static_cast<double>(y_f32);
                            }
                        }
                    }

                    char sub_buf[16];
                    char prefix_L[128];
                    char prefix_R[128];
                    std::snprintf(sub_buf, sizeof(sub_buf), "sub-%03d", s + 1);
                    std::snprintf(prefix_L, sizeof(prefix_L),
                                  "sub-%03d_task-Test_run-%02d_hemi-L_space-fsaverage5_bold", s + 1, r + 1);
                    std::snprintf(prefix_R, sizeof(prefix_R),
                                  "sub-%03d_task-Test_run-%02d_hemi-R_space-fsaverage5_bold", s + 1, r + 1);

                    const fs::path func_dir = dst_deriv_dir / sub_buf / "func";
                    write_gifti_func(func_dir / (std::string(prefix_L) + ".func.gii"), true, lh_vol_major);
                    write_sidecar_json(func_dir / (std::string(prefix_L) + ".json"), s + 1, r + 1);
                    write_gifti_func(func_dir / (std::string(prefix_R) + ".func.gii"), false, rh_vol_major);
                    write_sidecar_json(func_dir / (std::string(prefix_R) + ".json"), s + 1, r + 1);
                } catch (const std::exception& ex) {
                    worker_failed.store(true);
                    std::lock_guard<std::mutex> lk(err_mu);
                    if (worker_err.empty()) {
                        worker_err = ex.what();
                    }
                    return;
                }
            }
        };

        std::vector<std::thread> pool;
        pool.reserve(n_threads);
        for (unsigned t = 0; t < n_threads; ++t) {
            pool.emplace_back(worker_fn);
        }
        for (auto& th : pool) {
            th.join();
        }
        if (worker_failed.load()) {
            throw std::runtime_error("Worker failed: " + worker_err);
        }

        // 5. Compute exact analytical expectation values AND exact 5-subject realizations in AUD,
        //    verify lag peak == 0 for analytical expectation and for every subject 1..5, and write EXPECTED.md.
        // Build centred 810-sample AUD prediction series for sets 0 (true), 1 (wrongtrack), 2 (indexplus1),
        // C1 (run k+1 -> k), and C4 (HRF-convolved loudness).
        auto build_centred_pred_810 = [&](int sid, bool shift_run_c1) {
            std::vector<double> out;
            out.reserve(kConcatLen);
            for (int r = 0; r < kNRuns; ++r) {
                const int src_r = shift_run_c1 ? ((r + 1) % kNRuns) : r;
                const auto& p615 = aud_pred_mean[static_cast<size_t>(sid)][static_cast<size_t>(src_r)];
                std::array<double, kUsablePhases> mean_rep{};
                for (int rep = 0; rep < kNReps; ++rep) {
                    double s_rep = 0.0;
                    for (int p = 0; p < kUsablePhases; ++p) {
                        s_rep += p615[static_cast<size_t>(15 + rep * kRepPeriod + p)];
                    }
                    const double m_rep = s_rep / static_cast<double>(kUsablePhases);
                    for (int p = 0; p < kUsablePhases; ++p) {
                        mean_rep[static_cast<size_t>(p)] +=
                            (p615[static_cast<size_t>(15 + rep * kRepPeriod + p)] - m_rep) /
                            static_cast<double>(kNReps);
                    }
                }
                out.insert(out.end(), mean_rep.begin(), mean_rep.end());
            }
            return out;
        };

        const std::vector<double> X_true = build_centred_pred_810(0, false);
        const std::vector<double> X_c1 = build_centred_pred_810(0, true);
        const std::vector<double> X_c2 = build_centred_pred_810(1, false);
        const std::vector<double> X_c3 = build_centred_pred_810(2, false);
        const std::vector<double> X_true_spec = subtract_clip_profile(X_true);
        const std::vector<double> X_c1_spec = subtract_clip_profile(X_c1);
        const std::vector<double> X_c2_spec = subtract_clip_profile(X_c2);
        const std::vector<double> X_c3_spec = subtract_clip_profile(X_c3);

        // C4 causal HRF h(t) = t^5 e^-t / 120 - t^15 e^-t / (6 * 15!), t = 0..32
        std::array<double, 33> hrf{};
        double fact15 = 1.0;
        for (int i = 2; i <= 15; ++i) {
            fact15 *= static_cast<double>(i);
        }
        for (int t = 0; t <= 32; ++t) {
            const double td = static_cast<double>(t);
            hrf[static_cast<size_t>(t)] =
                (std::pow(td, 5) * std::exp(-td) / 120.0) -
                (std::pow(td, 15) * std::exp(-td) / (6.0 * fact15));
        }
        std::vector<double> X_c4;
        X_c4.reserve(kConcatLen);
        for (int r = 0; r < kNRuns; ++r) {
            std::array<double, kNPredSecs> conv{};
            for (int sec = 0; sec < kNPredSecs; ++sec) {
                double acc = 0.0;
                for (int lag = 0; lag <= 32 && lag <= sec; ++lag) {
                    acc += hrf[static_cast<size_t>(lag)] *
                           loud_runs[static_cast<size_t>(r)][static_cast<size_t>(sec - lag)];
                }
                conv[static_cast<size_t>(sec)] = acc;
            }
            std::array<double, kUsablePhases> mean_rep{};
            for (int rep = 0; rep < kNReps; ++rep) {
                double s_rep = 0.0;
                for (int p = 0; p < kUsablePhases; ++p) {
                    s_rep += conv[static_cast<size_t>(15 + rep * kRepPeriod + p)];
                }
                const double m_rep = s_rep / static_cast<double>(kUsablePhases);
                for (int p = 0; p < kUsablePhases; ++p) {
                    mean_rep[static_cast<size_t>(p)] +=
                        (conv[static_cast<size_t>(15 + rep * kRepPeriod + p)] - m_rep) /
                        static_cast<double>(kNReps);
                }
            }
            X_c4.insert(X_c4.end(), mean_rep.begin(), mean_rep.end());
        }
        const std::vector<double> X_c4_spec = subtract_clip_profile(X_c4);

        // Linear detrend projector P_dt [410 x 410]
        const double mid_k = (static_cast<double>(kNVols) - 1.0) / 2.0;
        double skk = 0.0;
        for (int k = 0; k < kNVols; ++k) {
            const double dk = static_cast<double>(k) - mid_k;
            skk += dk * dk;
        }
        std::vector<double> P_dt(static_cast<size_t>(kNVols * kNVols), 0.0);
        for (int i = 0; i < kNVols; ++i) {
            for (int j = 0; j < kNVols; ++j) {
                const double di = static_cast<double>(i) - mid_k;
                const double dj = static_cast<double>(j) - mid_k;
                P_dt[static_cast<size_t>(i * kNVols + j)] =
                    ((i == j) ? 1.0 : 0.0) - (1.0 / static_cast<double>(kNVols)) - (di * dj / skk);
            }
        }

        // Helper: build linear operator A_rep [4][135 x 410] and A_mean [135 x 410] for a given offset
        auto build_align_ops = [&](double offset,
                                   std::array<std::vector<double>, kNReps>& A_reps,
                                   std::vector<double>& A_mean) {
            // W [585 x 410]
            std::vector<double> WP(static_cast<size_t>(kNAligned * kNVols), 0.0);
            for (int j = 0; j < kNAligned; ++j) {
                const double x = (kFirstSec + static_cast<double>(j) + offset - kStartTime) / kTR;
                int k = static_cast<int>(x);
                if (k > kNVols - 2) {
                    k = kNVols - 2;
                }
                const double w = x - static_cast<double>(k);
                for (int col = 0; col < kNVols; ++col) {
                    WP[static_cast<size_t>(j * kNVols + col)] =
                        (1.0 - w) * P_dt[static_cast<size_t>(k * kNVols + col)] +
                        w * P_dt[static_cast<size_t>((k + 1) * kNVols + col)];
                }
            }
            A_mean.assign(static_cast<size_t>(kUsablePhases * kNVols), 0.0);
            for (int rep = 0; rep < kNReps; ++rep) {
                A_reps[static_cast<size_t>(rep)].assign(static_cast<size_t>(kUsablePhases * kNVols), 0.0);
                for (int col = 0; col < kNVols; ++col) {
                    double mean_col = 0.0;
                    for (int p = 0; p < kUsablePhases; ++p) {
                        mean_col += WP[static_cast<size_t>((rep * kRepPeriod + p) * kNVols + col)];
                    }
                    mean_col /= static_cast<double>(kUsablePhases);
                    for (int p = 0; p < kUsablePhases; ++p) {
                        const double val =
                            WP[static_cast<size_t>((rep * kRepPeriod + p) * kNVols + col)] - mean_col;
                        A_reps[static_cast<size_t>(rep)][static_cast<size_t>(p * kNVols + col)] = val;
                        A_mean[static_cast<size_t>(p * kNVols + col)] += val / static_cast<double>(kNReps);
                    }
                }
            }
        };

        auto frob_sq = [](const std::vector<double>& M) {
            double s = 0.0;
            for (double x : M) {
                s += x * x;
            }
            return s;
        };

        std::array<std::vector<double>, kNReps> A_reps0;
        std::vector<double> A_mean0;
        build_align_ops(kHrfOffset, A_reps0, A_mean0);
        const double tr_mean0 = frob_sq(A_mean0);
        double tr_rep0 = 0.0;
        for (int rep = 0; rep < kNReps; ++rep) {
            tr_rep0 += frob_sq(A_reps0[static_cast<size_t>(rep)]) / static_cast<double>(kNReps);
        }

        // Compute noiseless z-scored AUD signal Z_sig[run][410] (averaged over M_AUD vertices)
        std::array<std::vector<double>, kNRuns> Z_sig_aud;
        double var_mean_sum = 0.0;
        double var_rep_sum = 0.0;
        std::vector<double> mu0;
        mu0.reserve(kConcatLen);

        for (int r = 0; r < kNRuns; ++r) {
            Z_sig_aud[static_cast<size_t>(r)].assign(kNVols, 0.0);
            double sum_alpha2 = 0.0;
            for (size_t m = 0; m < m_aud; ++m) {
                const int v = model.aud_vertices[m];
                const double* s_raw = noiseless[static_cast<size_t>(r)].data() + static_cast<size_t>(v * kNVols);
                std::array<double, kNVols> s_dt{};
                double ss_dt = 0.0;
                for (int i = 0; i < kNVols; ++i) {
                    double acc = 0.0;
                    for (int j = 0; j < kNVols; ++j) {
                        acc += P_dt[static_cast<size_t>(i * kNVols + j)] * s_raw[j];
                    }
                    s_dt[static_cast<size_t>(i)] = acc;
                    ss_dt += acc * acc;
                }
                const double v_prv = ss_dt / static_cast<double>(kNVols - 1);
                const double alpha2 = 1.0 / (v_prv + static_cast<double>(kNVols - 2) / static_cast<double>(kNVols - 1));
                const double alpha = std::sqrt(alpha2);
                sum_alpha2 += alpha2;
                for (int i = 0; i < kNVols; ++i) {
                    Z_sig_aud[static_cast<size_t>(r)][static_cast<size_t>(i)] +=
                        (alpha * s_dt[static_cast<size_t>(i)]) / static_cast<double>(m_aud);
                }
            }
            const double noise_scale = sum_alpha2 / static_cast<double>(m_aud * m_aud);
            var_mean_sum += noise_scale * tr_mean0;
            var_rep_sum += noise_scale * tr_rep0;

            for (int p = 0; p < kUsablePhases; ++p) {
                double acc = 0.0;
                for (int col = 0; col < kNVols; ++col) {
                    acc += A_mean0[static_cast<size_t>(p * kNVols + col)] *
                           Z_sig_aud[static_cast<size_t>(r)][static_cast<size_t>(col)];
                }
                mu0.push_back(acc);
            }
        }

        auto mean_sq = [](const std::vector<double>& v) {
            double s = 0.0;
            for (double x : v) {
                s += x * x;
            }
            return s / static_cast<double>(v.size());
        };
        auto mean_prod = [](const std::vector<double>& a, const std::vector<double>& b) {
            double s = 0.0;
            for (size_t i = 0; i < a.size(); ++i) {
                s += a[i] * b[i];
            }
            return s / static_cast<double>(a.size());
        };

        const double X_pow = mean_sq(X_true);
        const double S_pow = mean_sq(mu0);
        const double C_xy = mean_prod(X_true, mu0);
        const double sigma2_mean = var_mean_sum / static_cast<double>(kConcatLen);
        const double sigma2_rep = var_rep_sum / static_cast<double>(kConcatLen);
        const double sp_exp = (4.0 * (S_pow + sigma2_mean) - (S_pow + sigma2_rep)) / 3.0;
        const double nc_exp = std::sqrt(sp_exp / (S_pow + sigma2_mean));
        const double r_exp = C_xy / std::sqrt(X_pow * (S_pow + sigma2_mean));
        const double ratio_exp = r_exp / nc_exp;

        const std::vector<double> mu0_spec = subtract_clip_profile(mu0);
        const double X_pow_spec = mean_sq(X_true_spec);
        const double S_pow_spec = mean_sq(mu0_spec);
        const double C_xy_spec = mean_prod(X_true_spec, mu0_spec);
        const double sigma2_mean_spec = sigma2_mean * (53.0 / 54.0);
        const double r_spec_exp = C_xy_spec / std::sqrt(X_pow_spec * (S_pow_spec + sigma2_mean_spec));

        const double c1_r_exp = mean_prod(X_c1, mu0) / std::sqrt(mean_sq(X_c1) * (S_pow + sigma2_mean));
        const double c1_rs_exp =
            mean_prod(X_c1_spec, mu0_spec) / std::sqrt(mean_sq(X_c1_spec) * (S_pow_spec + sigma2_mean_spec));
        const double c2_r_exp = mean_prod(X_c2, mu0) / std::sqrt(mean_sq(X_c2) * (S_pow + sigma2_mean));
        const double c2_rs_exp =
            mean_prod(X_c2_spec, mu0_spec) / std::sqrt(mean_sq(X_c2_spec) * (S_pow_spec + sigma2_mean_spec));
        const double c3_r_exp = mean_prod(X_c3, mu0) / std::sqrt(mean_sq(X_c3) * (S_pow + sigma2_mean));
        const double c3_rs_exp =
            mean_prod(X_c3_spec, mu0_spec) / std::sqrt(mean_sq(X_c3_spec) * (S_pow_spec + sigma2_mean_spec));

        // Analytical lag curve L = -10..10
        std::array<double, 21> lag_exp{};
        int best_lag_exp = -10;
        for (int L = -10; L <= 10; ++L) {
            std::array<std::vector<double>, kNReps> ArL;
            std::vector<double> AmL;
            build_align_ops(kHrfOffset + static_cast<double>(L), ArL, AmL);
            std::vector<double> muL;
            muL.reserve(kConcatLen);
            for (int r = 0; r < kNRuns; ++r) {
                for (int p = 0; p < kUsablePhases; ++p) {
                    double acc = 0.0;
                    for (int col = 0; col < kNVols; ++col) {
                        acc += AmL[static_cast<size_t>(p * kNVols + col)] *
                               Z_sig_aud[static_cast<size_t>(r)][static_cast<size_t>(col)];
                    }
                    muL.push_back(acc);
                }
            }
            lag_exp[static_cast<size_t>(L + 10)] =
                mean_prod(X_true, muL) / std::sqrt(X_pow * (mean_sq(muL) + sigma2_mean));
            if (lag_exp[static_cast<size_t>(L + 10)] > lag_exp[static_cast<size_t>(best_lag_exp + 10)]) {
                best_lag_exp = L;
            }
        }
        if (best_lag_exp != 0) {
            throw std::runtime_error("Analytical lag peak is not at L = 0");
        }

        // Exact 5-subject realizations following CONTRACT.md / surface_io.sio / fingerprint.sio
        struct SubjAudRef {
            double r = 0.0;
            double r_spec = 0.0;
            double nc = 0.0;
            double ratio = 0.0;
            double c1_r = 0.0, c1_rs = 0.0;
            double c2_r = 0.0, c2_rs = 0.0;
            double c3_r = 0.0, c3_rs = 0.0;
            double c4_r = 0.0, c4_rs = 0.0;
            std::array<double, 21> lags{};
        };
        std::array<SubjAudRef, kNSubjects> subj_refs{};

        auto run_clean_and_align = [&](const std::vector<double>& bold_aud,
                                       double offset) -> std::vector<double> {
            // 1. surface_detrend_zscore on [m_aud][410]
            std::vector<double> z(bold_aud.size(), 0.0);
            int n_active = 0;
            std::vector<bool> dead(m_aud, false);
            for (size_t m = 0; m < m_aud; ++m) {
                const double* y = bold_aud.data() + m * kNVols;
                double sum = 0.0, peak = 0.0;
                for (int t = 0; t < kNVols; ++t) {
                    sum += y[t];
                    peak = std::max(peak, std::abs(y[t]));
                }
                const double mean = sum / static_cast<double>(kNVols);
                double sky = 0.0;
                for (int t = 0; t < kNVols; ++t) {
                    sky += (static_cast<double>(t) - mid_k) * (y[t] - mean);
                }
                const double slope = sky / skk;
                double rsum = 0.0;
                double* zm = z.data() + m * kNVols;
                for (int t = 0; t < kNVols; ++t) {
                    const double rv = (y[t] - mean) - slope * (static_cast<double>(t) - mid_k);
                    zm[t] = rv;
                    rsum += rv;
                }
                const double rmean = rsum / static_cast<double>(kNVols);
                double ss = 0.0;
                for (int t = 0; t < kNVols; ++t) {
                    const double d = zm[t] - rmean;
                    ss += d * d;
                }
                const double sd = std::sqrt(ss / static_cast<double>(kNVols - 1));
                if (!(sd > 1.0e-12 * peak)) {
                    dead[m] = true;
                    std::fill(zm, zm + kNVols, 0.0);
                } else {
                    ++n_active;
                    for (int t = 0; t < kNVols; ++t) {
                        zm[t] = (zm[t] - rmean) / sd;
                    }
                }
            }
            if (n_active != static_cast<int>(m_aud)) {
                throw std::runtime_error("Unexpected constant AUD vertex in synthetic run");
            }
            // 2. surface_align at offset, keep first 585 samples, average over active AUD vertices
            std::vector<double> reg585(kNAligned, 0.0);
            for (int j = 0; j < kNAligned; ++j) {
                const double x = (kFirstSec + static_cast<double>(j) + offset - kStartTime) / kTR;
                int k = static_cast<int>(x);
                if (k > kNVols - 2) {
                    k = kNVols - 2;
                }
                const double w = x - static_cast<double>(k);
                double s_v = 0.0;
                for (size_t m = 0; m < m_aud; ++m) {
                    if (!dead[m]) {
                        const double* zm = z.data() + m * kNVols;
                        s_v += (1.0 - w) * zm[k] + w * zm[k + 1];
                    }
                }
                reg585[static_cast<size_t>(j)] = s_v / static_cast<double>(n_active);
            }
            return reg585;
        };

        for (int s = 0; s < kNSubjects; ++s) {
            std::vector<double> y_mean_810;
            y_mean_810.reserve(kConcatLen);
            std::array<std::vector<double>, kNReps> pseudo_reps;
            for (int rep = 0; rep < kNReps; ++rep) {
                pseudo_reps[static_cast<size_t>(rep)].reserve(kConcatLen);
            }

            std::array<std::vector<double>, 21> y_lags_810;
            for (auto& v : y_lags_810) {
                v.reserve(kConcatLen);
            }
            std::vector<double> y_off0_810;
            y_off0_810.reserve(kConcatLen);

            for (int r = 0; r < kNRuns; ++r) {
                const auto& bold = aud_bold_f32[static_cast<size_t>(s)][static_cast<size_t>(r)];
                const std::vector<double> reg0 = run_clean_and_align(bold, kHrfOffset);
                std::array<double, kUsablePhases> rm{};
                for (int rep = 0; rep < kNReps; ++rep) {
                    double s_rep = 0.0;
                    for (int p = 0; p < kUsablePhases; ++p) {
                        s_rep += reg0[static_cast<size_t>(rep * kRepPeriod + p)];
                    }
                    const double m_rep = s_rep / static_cast<double>(kUsablePhases);
                    for (int p = 0; p < kUsablePhases; ++p) {
                        const double cv = reg0[static_cast<size_t>(rep * kRepPeriod + p)] - m_rep;
                        pseudo_reps[static_cast<size_t>(rep)].push_back(cv);
                        rm[static_cast<size_t>(p)] += cv / static_cast<double>(kNReps);
                    }
                }
                y_mean_810.insert(y_mean_810.end(), rm.begin(), rm.end());

                for (int L = -10; L <= 10; ++L) {
                    const std::vector<double> regL =
                        run_clean_and_align(bold, kHrfOffset + static_cast<double>(L));
                    std::array<double, kUsablePhases> rmL{};
                    for (int rep = 0; rep < kNReps; ++rep) {
                        double s_rep = 0.0;
                        for (int p = 0; p < kUsablePhases; ++p) {
                            s_rep += regL[static_cast<size_t>(rep * kRepPeriod + p)];
                        }
                        const double m_rep = s_rep / static_cast<double>(kUsablePhases);
                        for (int p = 0; p < kUsablePhases; ++p) {
                            rmL[static_cast<size_t>(p)] +=
                                (regL[static_cast<size_t>(rep * kRepPeriod + p)] - m_rep) /
                                static_cast<double>(kNReps);
                        }
                    }
                    y_lags_810[static_cast<size_t>(L + 10)].insert(
                        y_lags_810[static_cast<size_t>(L + 10)].end(), rmL.begin(), rmL.end());
                }

                // Offset 0 for C4
                const std::vector<double> reg_c4 = run_clean_and_align(bold, 0.0);
                std::array<double, kUsablePhases> rm_c4{};
                for (int rep = 0; rep < kNReps; ++rep) {
                    double s_rep = 0.0;
                    for (int p = 0; p < kUsablePhases; ++p) {
                        s_rep += reg_c4[static_cast<size_t>(rep * kRepPeriod + p)];
                    }
                    const double m_rep = s_rep / static_cast<double>(kUsablePhases);
                    for (int p = 0; p < kUsablePhases; ++p) {
                        rm_c4[static_cast<size_t>(p)] +=
                            (reg_c4[static_cast<size_t>(rep * kRepPeriod + p)] - m_rep) /
                            static_cast<double>(kNReps);
                    }
                }
                y_off0_810.insert(y_off0_810.end(), rm_c4.begin(), rm_c4.end());
            }

            SubjAudRef& ref = subj_refs[static_cast<size_t>(s)];
            ref.r = pearson_r(X_true, y_mean_810);
            const std::vector<double> y_spec = subtract_clip_profile(y_mean_810);
            ref.r_spec = pearson_r(X_true_spec, y_spec);

            // noise_ceiling exactly as stdlib/fmri/fingerprint.sio (n_in=3240, n_reps=4, period=810)
            double within = 0.0;
            double grand = 0.0;
            for (int rep = 0; rep < kNReps; ++rep) {
                double sum = 0.0;
                for (int t = 0; t < kConcatLen; ++t) {
                    sum += pseudo_reps[static_cast<size_t>(rep)][static_cast<size_t>(t)];
                }
                const double mean = sum / static_cast<double>(kConcatLen);
                for (int t = 0; t < kConcatLen; ++t) {
                    const double d = pseudo_reps[static_cast<size_t>(rep)][static_cast<size_t>(t)] - mean;
                    within += d * d;
                }
                grand += mean;
            }
            grand /= static_cast<double>(kNReps);
            double between = 0.0;
            for (int t = 0; t < kConcatLen; ++t) {
                double sum = 0.0;
                for (int rep = 0; rep < kNReps; ++rep) {
                    sum += pseudo_reps[static_cast<size_t>(rep)][static_cast<size_t>(t)];
                }
                const double d = sum / static_cast<double>(kNReps) - grand;
                between += d * d;
            }
            const double sp = (4.0 * between - within / 4.0) / 3.0;
            ref.nc = (sp > 0.0 && between > 0.0) ? std::sqrt(sp / between) : 0.0;
            ref.ratio = ref.r / ref.nc;

            ref.c1_r = pearson_r(X_c1, y_mean_810);
            ref.c1_rs = pearson_r(X_c1_spec, y_spec);
            ref.c2_r = pearson_r(X_c2, y_mean_810);
            ref.c2_rs = pearson_r(X_c2_spec, y_spec);
            ref.c3_r = pearson_r(X_c3, y_mean_810);
            ref.c3_rs = pearson_r(X_c3_spec, y_spec);
            const std::vector<double> y_off0_spec = subtract_clip_profile(y_off0_810);
            ref.c4_r = pearson_r(X_c4, y_off0_810);
            ref.c4_rs = pearson_r(X_c4_spec, y_off0_spec);

            int best_L = -10;
            for (int L = -10; L <= 10; ++L) {
                ref.lags[static_cast<size_t>(L + 10)] = pearson_r(X_true, y_lags_810[static_cast<size_t>(L + 10)]);
                if (ref.lags[static_cast<size_t>(L + 10)] > ref.lags[static_cast<size_t>(best_L + 10)]) {
                    best_L = L;
                }
            }
            if (best_L != 0) {
                throw std::runtime_error("Subject " + std::to_string(s + 1) + " lag peak is not at L = 0");
            }
        }

        // Write EXPECTED.md
        const double w0 = std::fmod(kFirstSec + kHrfOffset - kStartTime, kTR) / kTR;             // u=15 -> 0.860666...
        const double w1 = std::fmod(kFirstSec + 1.0 + kHrfOffset - kStartTime, kTR) / kTR;       // u=16 -> 0.527333...
        const double w2 = std::fmod(kFirstSec + 2.0 + kHrfOffset - kStartTime, kTR) / kTR;       // u=17 -> 0.194000...
        const double kappa_w =
            (((1.0 - w0) * (1.0 - w0) + w0 * w0) + ((1.0 - w1) * (1.0 - w1) + w1 * w1) +
             ((1.0 - w2) * (1.0 - w2) + w2 * w2)) /
            3.0;

        double emp_r_mean = 0.0, emp_rs_mean = 0.0, emp_nc_mean = 0.0;
        for (int s = 0; s < kNSubjects; ++s) {
            emp_r_mean += subj_refs[static_cast<size_t>(s)].r / kNSubjects;
            emp_rs_mean += subj_refs[static_cast<size_t>(s)].r_spec / kNSubjects;
            emp_nc_mean += subj_refs[static_cast<size_t>(s)].nc / kNSubjects;
        }

        std::ofstream md(out_synth / "EXPECTED.md", std::ios::binary);
        if (!md) {
            throw std::runtime_error("Cannot open EXPECTED.md for writing");
        }

        md << "# Synthetic Verification Case (`EXPECTED.md`)\n\n"
           << "Deterministic C++23 synthetic dataset for Station `[Sato] A3 Q1` (`experiments/tribe_music_a3/laneA/synth_gen.cpp`),\n"
           << "matching the exact directory layout, file names, and binary/XML formats of `CONTRACT.md`.\n\n"
           << "## 1. Directory Layout\n\n"
           << "Treating `BASE_SYNTH = .../a3-q1/synthetic` as `BASE` provides every input path specified in `CONTRACT.md`:\n\n"
           << "- `derivatives/fmriprep-25.2.8/sub-00{1..5}/func/sub-00S_task-Test_run-0{1..6}_hemi-{L,R}_space-fsaverage5_bold.func.gii` (`410` float32 `GZipBase64Binary` RFC 1950 zlib arrays per file, `Dim0=10242`) + `.json` sidecars (`RepetitionTime = 1.5`, `StartTime = 0.709`)\n"
           << "- `a3-q1/preds/{true,wrongtrack,indexplus1}-run-0{1..6}.f32` (little-endian `float32`, vertex-major `[20484][615]`, no header, `50,390,640` bytes each)\n"
           << "- `a3-q1/loud/run-0{1..6}.txt` (`615` lines, `%.17g`, synthetic per-second RMS for control `C4`)\n"
           << "- `images/fmriprep-25.2.8/opt/freesurfer/subjects/fsaverage5/label/{lh,rh}.aparc.a2009s.annot` and `data/schaefer2018-200-fsaverage5/{lh,rh}.Schaefer2018_200Parcels_7Networks_order.annot`\n"
           << "- Top-level convenience relative symlinks: `preds -> a3-q1/preds`, `loud -> a3-q1/loud`, `sub-00{1..5} -> derivatives/fmriprep-25.2.8/sub-00{1..5}`\n\n"
           << "All values are finite (`n_nonfinite.R = 0`) and every vertex has $\\sigma_\\varepsilon = 1$ Gaussian noise (`n_constant.R = 0`).\n\n"
           << "## 2. Generative Model & Fixed Seeds\n\n"
           << "- **Seeds (counter-based SplitMix64):** `CLIP_SEED = 0x20261218A304`, `NOISE_SEED = 0x20261218B01D`.\n"
           << "- **Acquisition grid:** $k \\in \\{0, \\dots, 409\\}$, $t_k = 0.709 + 1.5\\,k$ s.\n"
           << "- **Continuous-time smooth predictions ($C^1$ across every 15-s clip boundary):** for slot $q = \\lfloor u / 15 \\rfloor$ and local clip phase $\\tau = u - 15\\,q \\in [0, 15)$,\n"
           << "  $$P^{(\\text{set})}_{R,v}(u) = w^{\\text{prof}}_v\\,g(\\tau) + \\sum_{d=0}^{3} w^{\\text{spec}}_{v,d}\\,c^{(\\text{set})}_{R,d}(q, \\tau)$$\n"
           << "  where:\n"
           << "  - Shared 15-s profile: $g(\\tau) = 1.15\\sin(2\\pi\\tau/15) + 0.60\\sin(4\\pi\\tau/15)$ (15-s periodic, $C^\\infty$, zero mean over $\\tau \\in \\{0,\\dots,14\\}$),\n"
           << "  - Clip-specific basis: $\\phi_m(\\tau) = \\sin(\\pi\\tau/15)\\sin(m\\pi\\tau/15)$ for $m \\in \\{1,2,3,4\\}$ ($\\phi_m(0)=\\phi_m(15)=\\phi'_m(0)=\\phi'_m(15)=0$, bandwidth $\\le 1/6\\text{ Hz} < f_{\\text{Nyq}} = 1/3\\text{ Hz}$),\n"
           << "  - $c^{(\\text{set})}_{R,d}(q, \\tau) = \\sum_{m=1}^{4} \\gamma_{\\text{cid}(\\text{set}, R, q), d, m}\\,\\phi_m(\\tau)$ with $\\gamma \\stackrel{\\text{i.i.d.}}{\\sim} \\text{Uniform}[-1.05, +1.05]$ across 180 distinct clip IDs (`0..59` `true`, `60..119` `wrongtrack`, `120..179` `indexplus1`), repeating the 10-clip run sequence 4 times on $q \\in \\{1..40\\}$ with warm-up slot $q=0$ equal to clip 10 ($q=40$),\n"
           << "  - Vertex spatial weights: $w^{\\text{prof}}_v = 1 + 0.25\\cos(0.013\\,v) > 0$, $w^{\\text{spec}}_{v,d} = \\tfrac{1}{2}(1 + 0.4\\cos(0.017\\,v + 1.57\\,d)) > 0$.\n"
           << "- **Empirical BOLD observation:**\n"
           << "  $$Y_{s,R,v}(t_k) = \\text{gain}_v \\cdot P^{(\\text{true})}_{R,v}(t_k - 5\\text{ s}) + \\varepsilon_{s,R,v,k}, \\qquad \\varepsilon_{s,R,v,k} \\stackrel{\\text{i.i.d.}}{\\sim} \\mathcal{N}(0, 1)$$\n"
           << "  In `AUD` (`G_temp_sup-G_T_transv`, $M_{\\text{AUD}} = " << m_aud << "$ vertices: 46 LH + 39 RH), $\\text{gain}_v = 0.085 + 0.025\\cos(2\\pi m / 85)$ ($m = 0..84$). Parcels `P181..P200` and medial wall have $\\text{gain}_v = 0$ so `nc < 0.2 => ratio = NA` is also exercised.\n\n"
           << "## 3. Analytical Derivation of Expected `r`, `r_spec`, `nc`, and Lag Peak in `AUD`\n\n"
           << "1. **Per-vertex linear detrend & z-score (`surface_detrend_zscore`, $N_{\\text{vol}} = 410$, ddof 1):**\n"
           << "   Let $P_{\\text{dt}} = I_{410} - \\tfrac{1}{410}\\mathbf{1}\\mathbf{1}^\\top - \\tfrac{1}{\\sum (k - 204.5)^2}\\mathbf{k}\\mathbf{k}^\\top$ be the rank-408 orthogonal detrending projector.\n"
           << "   For vertex $v \\in V_{\\text{AUD}}$ in run $R$, the detrended signal sample variance is $V_{P,R,v} = \\tfrac{1}{409}\\|P_{\\text{dt}} (\\text{gain}_v P^{(\\text{true})}_{R,v}(\\mathbf{t} - 5))\\|_2^2$, and white noise contributes $\\tfrac{408}{409}\\sigma_\\varepsilon^2 = \\tfrac{408}{409}$.\n"
           << "   Hence $E[\\text{sd}^2_{s,R,v}] = V_{P,R,v} + \\tfrac{408}{409}$, giving z-score scale factor $\\alpha_{R,v} = (V_{P,R,v} + \\tfrac{408}{409})^{-1/2}$:\n"
           << "   $$Z_{s,R,v} \\approx \\alpha_{R,v}\\,P_{\\text{dt}}\\bigl(\\text{gain}_v P^{(\\text{true})}_{R,v}(\\mathbf{t} - 5)\\bigr) + \\alpha_{R,v}\\,P_{\\text{dt}}\\,\\boldsymbol{\\varepsilon}_{s,R,v}$$\n\n"
           << "2. **Resampling (`surface_align`), linear-interpolation noise factor $\\kappa_w$, and 135-phase centring:**\n"
           << "   At offset $5 + L$ ($L \\in \\mathbb{Z}$), `surface_align` interpolates at $x_j = (15 + j + 5 + L - 0.709)/1.5$ for $j = 0..584$.\n"
           << "   Because $15 + j + 5 + L$ is an integer and $\\text{TR} = 1.5 = 3/2$, the fractional weights $w_j = x_j - \\lfloor x_j \\rfloor$ cycle with period 3 through\n"
           << "   $\\{" << fmt6(w0) << ",\\," << fmt6(w1) << ",\\," << fmt6(w2) << "\\}$, attenuating white-noise variance by:\n"
           << "   $$\\kappa_w = \\frac{1}{3}\\sum_{m=0}^{2}\\bigl[(1 - w_m)^2 + w_m^2\\bigr] = " << fmt17(kappa_w) << "$$\n"
           << "   Let $W_L \\in \\mathbb{R}^{585 \\times 410}$ be the linear interpolation matrix at offset $5 + L$, $S_{\\text{rep}} \\in \\mathbb{R}^{135 \\times 585}$ select repetition $\\text{rep} \\in \\{0..3\\}$ ($[150\\,\\text{rep}, 150\\,\\text{rep}+135)$),\n"
           << "   and $C_{135} = I_{135} - \\tfrac{1}{135}\\mathbf{1}\\mathbf{1}^\\top$ centre over the 135 phases. Defining $A_{\\text{rep}}(L) = C_{135} S_{\\text{rep}} W_L P_{\\text{dt}}$ and $A_{\\text{mean}}(L) = \\tfrac{1}{4}\\sum_{\\text{rep}=0}^{3} A_{\\text{rep}}(L)$:\n"
           << "   - Concatenated 810-sample noiseless `AUD` signal at lag $L$: $\\boldsymbol{\\mu}(L) = \\bigoplus_{R=1}^{6} A_{\\text{mean}}(L)\\,\\bar{Z}_{\\text{sig},R}$, with power $S_{\\text{pow}}(L) = \\tfrac{1}{810}\\|\\boldsymbol{\\mu}(L)\\|_2^2$ ($S_{\\text{pow}}(0) = " << fmt17(S_pow) << "$).\n"
           << "   - Concatenated 810-sample centred `AUD` prediction: $\\mathbf{X}$, with power $X_{\\text{pow}} = \\tfrac{1}{810}\\|\\mathbf{X}\\|_2^2 = " << fmt17(X_pow) << "$ and covariance $C_{XY}(0) = \\tfrac{1}{810}\\langle \\mathbf{X}, \\boldsymbol{\\mu}(0)\\rangle = " << fmt17(C_xy) << "$.\n"
           << "   - Per-repetition and 4-repetition-mean `AUD` noise variances across the 810 concatenated samples:\n"
           << "     $$\\sigma^2_{\\text{rep}} = \\frac{1}{810}\\sum_{R=1}^{6}\\left(\\frac{1}{M_{\\text{AUD}}^2}\\sum_{v \\in V_{\\text{AUD}}} \\alpha_{R,v}^2\\right)\\frac{1}{4}\\sum_{\\text{rep}=0}^{3}\\|A_{\\text{rep}}(0)\\|_F^2 = " << fmt17(sigma2_rep) << "$$\n"
           << "     $$\\sigma^2_{\\text{mean}} = \\frac{1}{810}\\sum_{R=1}^{6}\\left(\\frac{1}{M_{\\text{AUD}}^2}\\sum_{v \\in V_{\\text{AUD}}} \\alpha_{R,v}^2\\right)\\|A_{\\text{mean}}(0)\\|_F^2 = " << fmt17(sigma2_mean) << "$$\n\n"
           << "3. **Closed-form expected `nc`, `r`, `r_spec`, and lag peak at $L = 0$:**\n"
           << "   - **Noise ceiling (`nc`):** in `fingerprint::noise_ceiling` ($R_{\\text{rep}} = 4$, $m = 810$), $E[\\text{between}/810] = S_{\\text{pow}}(0) + \\sigma^2_{\\text{mean}}$ and $E[\\text{within}/810] = 4(S_{\\text{pow}}(0) + \\sigma^2_{\\text{rep}})$, so\n"
           << "     $$E[\\text{sp}/810] = \\frac{4(S_{\\text{pow}}(0) + \\sigma^2_{\\text{mean}}) - (S_{\\text{pow}}(0) + \\sigma^2_{\\text{rep}})}{3} = " << fmt17(sp_exp) << ", \\qquad nc_{\\text{expected}} = \\sqrt{\\frac{E[\\text{sp}]}{E[\\text{between}]}} = " << fmt17(nc_exp) << "$$\n"
           << "   - **Encoding correlation (`r` and `lag.L`):**\n"
           << "     $$r_{\\text{expected}}(L) = \\frac{C_{XY}(L)}{\\sqrt{X_{\\text{pow}}\\,\\bigl(S_{\\text{pow}}(L) + \\sigma^2_{\\text{mean}}\\bigr)}}, \\qquad r_{\\text{expected}}(0) = " << fmt17(r_exp) << " \\quad (\\text{ratio} = r/nc = " << fmt17(ratio_exp) << ")$$\n"
           << "     Because $Y(t) = \\text{gain}_v P^{(\\text{true})}(t - 5) + \\varepsilon(t)$, resampling at `offset = 5 + L` evaluates $P^{(\\text{true})}(u_j + L)$, whose cross-covariance $C_{XY}(L)$ with $P^{(\\text{true})}(u_j)$ is strictly maximized at **$L = 0$**.\n"
           << "   - **Clip-specific correlation (`r_spec`):** subtracting the 54-clip mean 15-s profile $\\mathcal{P}_{\\text{spec}}$ annihilates the shared 15-s profile $g(\\tau)$ ($X_{\\text{pow,spec}} = " << fmt17(X_pow_spec) << "$, $S_{\\text{pow,spec}} = " << fmt17(S_pow_spec) << "$, $C_{XY,\\text{spec}} = " << fmt17(C_xy_spec) << "$) and scales white-noise variance by $53/54$ ($\\sigma^2_{\\text{mean,spec}} = \\tfrac{53}{54}\\sigma^2_{\\text{mean}} = " << fmt17(sigma2_mean_spec) << "$):\n"
           << "     $$r_{\\text{spec,expected}} = \\frac{C_{XY,\\text{spec}}}{\\sqrt{X_{\\text{pow,spec}}\\,\\bigl(S_{\\text{pow,spec}} + \\sigma^2_{\\text{mean,spec}}\\bigr)}} = " << fmt17(r_spec_exp) << "$$\n"
           << "   - **Controls `C1..C3`:** all three share $g(\\tau)$ (`E[C1.r] = " << fmt6(c1_r_exp) << "`, `E[C2.r] = " << fmt6(c2_r_exp) << "`, `E[C3.r] = " << fmt6(c3_r_exp) << "`), while their independent clip-specific parts collapse to zero after profile subtraction (`E[C1.r_spec] = " << fmt6(c1_rs_exp) << "`, `E[C2.r_spec] = " << fmt6(c2_rs_exp) << "`, `E[C3.r_spec] = " << fmt6(c3_rs_exp) << "`).\n\n"
           << "## 4. Analytical Expectation vs Fixed-Seed Per-Subject Reference Values in `AUD`\n\n"
           << "| Quantity | Analytical Expectation | 5-Subject Mean | `sub-001` | `sub-002` | `sub-003` | `sub-004` | `sub-005` |\n"
           << "|---|---:|---:|---:|---:|---:|---:|---:|\n"
           << "| `r` | `" << fmt17(r_exp) << "` | `" << fmt17(emp_r_mean) << "` | `" << fmt17(subj_refs[0].r) << "` | `" << fmt17(subj_refs[1].r) << "` | `" << fmt17(subj_refs[2].r) << "` | `" << fmt17(subj_refs[3].r) << "` | `" << fmt17(subj_refs[4].r) << "` |\n"
           << "| `r_spec` | `" << fmt17(r_spec_exp) << "` | `" << fmt17(emp_rs_mean) << "` | `" << fmt17(subj_refs[0].r_spec) << "` | `" << fmt17(subj_refs[1].r_spec) << "` | `" << fmt17(subj_refs[2].r_spec) << "` | `" << fmt17(subj_refs[3].r_spec) << "` | `" << fmt17(subj_refs[4].r_spec) << "` |\n"
           << "| `nc` | `" << fmt17(nc_exp) << "` | `" << fmt17(emp_nc_mean) << "` | `" << fmt17(subj_refs[0].nc) << "` | `" << fmt17(subj_refs[1].nc) << "` | `" << fmt17(subj_refs[2].nc) << "` | `" << fmt17(subj_refs[3].nc) << "` | `" << fmt17(subj_refs[4].nc) << "` |\n"
           << "| `ratio` | `" << fmt17(ratio_exp) << "` | `" << fmt17(emp_r_mean / emp_nc_mean) << "` | `" << fmt17(subj_refs[0].ratio) << "` | `" << fmt17(subj_refs[1].ratio) << "` | `" << fmt17(subj_refs[2].ratio) << "` | `" << fmt17(subj_refs[3].ratio) << "` | `" << fmt17(subj_refs[4].ratio) << "` |\n"
           << "| `C1.r` | `" << fmt17(c1_r_exp) << "` | — | `" << fmt17(subj_refs[0].c1_r) << "` | `" << fmt17(subj_refs[1].c1_r) << "` | `" << fmt17(subj_refs[2].c1_r) << "` | `" << fmt17(subj_refs[3].c1_r) << "` | `" << fmt17(subj_refs[4].c1_r) << "` |\n"
           << "| `C1.r_spec` | `" << fmt17(c1_rs_exp) << "` | — | `" << fmt17(subj_refs[0].c1_rs) << "` | `" << fmt17(subj_refs[1].c1_rs) << "` | `" << fmt17(subj_refs[2].c1_rs) << "` | `" << fmt17(subj_refs[3].c1_rs) << "` | `" << fmt17(subj_refs[4].c1_rs) << "` |\n"
           << "| `C2.r` | `" << fmt17(c2_r_exp) << "` | — | `" << fmt17(subj_refs[0].c2_r) << "` | `" << fmt17(subj_refs[1].c2_r) << "` | `" << fmt17(subj_refs[2].c2_r) << "` | `" << fmt17(subj_refs[3].c2_r) << "` | `" << fmt17(subj_refs[4].c2_r) << "` |\n"
           << "| `C2.r_spec` | `" << fmt17(c2_rs_exp) << "` | — | `" << fmt17(subj_refs[0].c2_rs) << "` | `" << fmt17(subj_refs[1].c2_rs) << "` | `" << fmt17(subj_refs[2].c2_rs) << "` | `" << fmt17(subj_refs[3].c2_rs) << "` | `" << fmt17(subj_refs[4].c2_rs) << "` |\n"
           << "| `C3.r` | `" << fmt17(c3_r_exp) << "` | — | `" << fmt17(subj_refs[0].c3_r) << "` | `" << fmt17(subj_refs[1].c3_r) << "` | `" << fmt17(subj_refs[2].c3_r) << "` | `" << fmt17(subj_refs[3].c3_r) << "` | `" << fmt17(subj_refs[4].c3_r) << "` |\n"
           << "| `C3.r_spec` | `" << fmt17(c3_rs_exp) << "` | — | `" << fmt17(subj_refs[0].c3_rs) << "` | `" << fmt17(subj_refs[1].c3_rs) << "` | `" << fmt17(subj_refs[2].c3_rs) << "` | `" << fmt17(subj_refs[3].c3_rs) << "` | `" << fmt17(subj_refs[4].c3_rs) << "` |\n"
           << "| `C4.r` | — | — | `" << fmt17(subj_refs[0].c4_r) << "` | `" << fmt17(subj_refs[1].c4_r) << "` | `" << fmt17(subj_refs[2].c4_r) << "` | `" << fmt17(subj_refs[3].c4_r) << "` | `" << fmt17(subj_refs[4].c4_r) << "` |\n"
           << "| `C4.r_spec` | — | — | `" << fmt17(subj_refs[0].c4_rs) << "` | `" << fmt17(subj_refs[1].c4_rs) << "` | `" << fmt17(subj_refs[2].c4_rs) << "` | `" << fmt17(subj_refs[3].c4_rs) << "` | `" << fmt17(subj_refs[4].c4_rs) << "` |\n\n"
           << "## 5. Lag Curve in `AUD` (`L = -10..10`, global peak strictly at `L = 0`)\n\n"
           << "| Lag `L` | Analytical `E[lag.L]` | `sub-001` | `sub-002` | `sub-003` | `sub-004` | `sub-005` |\n"
           << "|---:|---:|---:|---:|---:|---:|---:|\n";

        for (int L = -10; L <= 10; ++L) {
            const size_t idx_L = static_cast<size_t>(L + 10);
            const std::string mark = (L == 0) ? "**" : "";
            md << "| " << mark << L << mark << " | "
               << mark << "`" << fmt17(lag_exp[idx_L]) << "`" << mark << " | "
               << mark << "`" << fmt17(subj_refs[0].lags[idx_L]) << "`" << mark << " | "
               << mark << "`" << fmt17(subj_refs[1].lags[idx_L]) << "`" << mark << " | "
               << mark << "`" << fmt17(subj_refs[2].lags[idx_L]) << "`" << mark << " | "
               << mark << "`" << fmt17(subj_refs[3].lags[idx_L]) << "`" << mark << " | "
               << mark << "`" << fmt17(subj_refs[4].lags[idx_L]) << "`" << mark << " |\n";
        }
        md.flush();
        if (!md) {
            throw std::runtime_error("Failed writing EXPECTED.md");
        }

        std::cout << "[synth_gen] SUCCESS: E[r]=" << fmt6(r_exp)
                  << " (5-subj mean=" << fmt6(emp_r_mean) << ")"
                  << " E[r_spec]=" << fmt6(r_spec_exp)
                  << " (5-subj mean=" << fmt6(emp_rs_mean) << ")"
                  << " E[nc]=" << fmt6(nc_exp)
                  << " (5-subj mean=" << fmt6(emp_nc_mean) << ")"
                  << " lag_peak=0\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "[synth_gen] ERROR: " << ex.what() << "\n";
        return 1;
    }
}
