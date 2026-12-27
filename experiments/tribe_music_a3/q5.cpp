// [Sato] A3 Q5 — Loudness and Spread C++23 Twin (Lane C)
// Contract: a3-q5/CONTRACT.md (sha256 696eba8bc5b111068e1358915a5043367c96de0a5670c92489cc29fb7500b1a2)
//           + a3-q4/CONTRACT.md + a3-q4/AMENDMENT-1.md
// Usage: q5 <BASE> <out.tsv>
// Build: g++ -std=c++23 -O2 -ffp-contract=off -pthread -Wall -Wextra -Werror q5.cpp -lz -o q5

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
#include <numeric>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>
#include <zlib.h>

namespace fs = std::filesystem;

namespace q5 {

constexpr int64_t kMaxSubjects = 5;
constexpr int64_t kNumRuns = 6;
constexpr int64_t kRunsPerHalf = 3;
constexpr int64_t kHemiVertices = 10242;
constexpr int64_t kTotalVertices = 20484;
constexpr int64_t kNumVolumes = 410;
constexpr int64_t kPredSeconds = 615;
constexpr int64_t kAlignedSamples = 585; // stimulus seconds 15..599
constexpr int64_t kNumReps = 4;
constexpr int64_t kRepPeriod = 150;
constexpr int64_t kPhasesPerRun = 135;   // 9 clips * 15 s
constexpr int64_t kClipLen = 15;
constexpr int64_t kClipsPerRun = 9;
constexpr int64_t kClipsPerHalf = 27;    // 3 runs * 9 clips
constexpr int64_t kHalfSamples = 1620;   // 3 runs * 4 reps * 135 phases
constexpr int64_t kSixRunPhaseSamples = 810; // 6 runs * 135 phases
constexpr int64_t kNumParcels = 200;
constexpr int64_t kNumNonAudParcels = 195;
constexpr int64_t kNumTopResponsive = 39;
constexpr int64_t kNumAudEdges = 985;    // edges with >= 1 end in {P015,P016,P044,P116,P117}
constexpr int64_t kNumAudREdges = 195;   // 5 * 39
constexpr int64_t kNumAudQEdges = 780;   // 5 * 156
constexpr int64_t kNumNetworks = 7;
constexpr int64_t kNumEdgeSets = 3;      // AUD, AUDR, AUDQ
constexpr int64_t kNumEstimators = 32;
constexpr int64_t kNumContrasts = 9;     // H1..H9
constexpr int64_t kNumConfoundCols = 14;
constexpr int64_t kNumBoot = 1000;
constexpr uint64_t kBootSeed = 20261220ULL;
constexpr double kCollinearMinRemNorm2Frac = 1.0e-10;

enum EstimatorIdx : int {
    kEstE0 = 0,
    kEstET = 1,
    kEstN1 = 2,
    kEstN2 = 3,
    kEstN3 = 4,
    kEstN4 = 5,
    kEstN5 = 6,
    kEstL1 = 7,
    kEstL = 8,
    kEstLN1 = 9,
    kEstLN2 = 10,
    kEstLN3 = 11,
    kEstLN4 = 12,
    kEstLN5 = 13,
    kEstLT = 14,
    kEstLTN1 = 15,
    kEstLTN2 = 16,
    kEstLTN3 = 17,
    kEstLTN4 = 18,
    kEstLTN5 = 19,
    kEstETo = 20,
    kEstNo1 = 21,
    kEstNo2 = 22,
    kEstNo3 = 23,
    kEstNo4 = 24,
    kEstNo5 = 25,
    kEstETa = 26,
    kEstNa1 = 27,
    kEstNa2 = 28,
    kEstNa3 = 29,
    kEstNa4 = 30,
    kEstNa5 = 31
};

constexpr std::array<std::string_view, kNumEstimators> kEstimatorNames = {
    "E0", "ET", "N1", "N2", "N3", "N4", "N5",
    "L1", "L", "LN1", "LN2", "LN3", "LN4", "LN5",
    "LT", "LTN1", "LTN2", "LTN3", "LTN4", "LTN5",
    "ETo", "No1", "No2", "No3", "No4", "No5",
    "ETa", "Na1", "Na2", "Na3", "Na4", "Na5"
};

constexpr std::array<std::string_view, kNumNetworks> kNetworkNames = {
    "Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont", "Default"
};

constexpr std::array<std::string_view, kNumEdgeSets> kEdgeSetNames = {
    "AUD", "AUDR", "AUDQ"
};

// Expected 5 AUD parcels (>= 50% vertices in superior temporal plane of aparc.a2009s):
// P015, P016, P044, P116, P117 -> 0-based {14, 15, 43, 115, 116}
constexpr std::array<int, 5> kAudParcels = {14, 15, 43, 115, 116};

constexpr std::array<std::string_view, kNumConfoundCols> kConfoundNames = {
    "trans_x", "trans_y", "trans_z",
    "rot_x", "rot_y", "rot_z",
    "trans_x_derivative1", "trans_y_derivative1", "trans_z_derivative1",
    "rot_x_derivative1", "rot_y_derivative1", "rot_z_derivative1",
    "csf", "white_matter"
};

[[noreturn]] inline void refuse(const std::string& msg) {
    std::fprintf(stderr, "REFUSED: %s\n", msg.c_str());
    std::fflush(stderr);
    std::_Exit(2);
}

[[noreturn]] inline void die(const std::string& msg) {
    std::fprintf(stderr, "ERROR: %s\n", msg.c_str());
    std::fflush(stderr);
    std::_Exit(1);
}

inline int get_thread_budget() {
    for (const char* var : {"SATO_Q5_THREADS", "SATO_Q4_THREADS"}) {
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

inline std::vector<uint8_t> read_binary_file(const fs::path& p) {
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

inline std::string read_text_file(const fs::path& p) {
    auto bytes = read_binary_file(p);
    return std::string(reinterpret_cast<const char*>(bytes.data()), bytes.size());
}

inline std::string fmt_f64(double v) {
    if (v == 0.0) v = 0.0; // canonical +0
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.17g", v);
    return std::string(buf);
}

// ---------------------------------------------------------------------------
// Shift rule (CONTRACT.md §3): Shift k = 1..5: run ((R-1+k) mod 6)+1
// ---------------------------------------------------------------------------

inline int64_t shifted_run_1based(int64_t run_1based, int64_t k) {
    if (run_1based < 1 || run_1based > kNumRuns || k < 0 || k >= kNumRuns) {
        die("invalid run or shift index in shifted_run_1based");
    }
    return ((run_1based - 1 + k) % kNumRuns) + 1;
}

inline int64_t shifted_run_0based(int64_t run_0based, int64_t k) {
    return shifted_run_1based(run_0based + 1, k) - 1;
}

// ---------------------------------------------------------------------------
// SplitMix64 counter-based RNG (stdlib/fmri/fingerprint.sio: fp_draw, fp_below)
// ---------------------------------------------------------------------------

inline uint64_t fp_draw(uint64_t seed, uint64_t k) {
    uint64_t x = seed + (k + 1ULL) * 0x9E3779B97F4A7C15ULL;
    uint64_t a = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    uint64_t b = (a ^ (a >> 27)) * 0x94D049BB133111EBULL;
    return b ^ (b >> 31);
}

inline int64_t fp_below(uint64_t seed, int64_t k, int64_t n) {
    uint64_t r = fp_draw(seed, static_cast<uint64_t>(k));
    return static_cast<int64_t>((r >> 33) % static_cast<uint64_t>(n));
}

// ---------------------------------------------------------------------------
// FreeSurfer .annot v2 parser & Atlas (985 AUD edges only, BRIEF-C item 1)
// ---------------------------------------------------------------------------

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

inline ParsedAnnot parse_annot_file(const fs::path& path) {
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
    std::string name; // "P001" .. "P200"
    int network_idx = -1;
    bool is_aud = false;
    std::vector<int32_t> vertices; // in [0, 20484)
};

inline int parse_schaefer_network(std::string_view entry_name, const fs::path& path) {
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

struct AtlasInfo {
    std::vector<ParcelDef> parcels; // size 200
    std::array<uint8_t, kNumParcels> aud_mask{};
    std::array<uint8_t, kNumParcels> non_aud_mask{};
    // Upper-triangle row-major pairs (i, j) for the 985 AUD edges
    std::vector<std::pair<int32_t, int32_t>> aud_edge_pairs;
};

inline AtlasInfo load_atlas(const fs::path& root) {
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

    AtlasInfo info;
    info.parcels.reserve(kNumParcels);

    auto add_schaefer_hemi = [&](const ParsedAnnot& sch, int32_t v_off, const fs::path& p) {
        int added = 0;
        for (const auto& e : sch.entries) {
            if (e.id == 0 || e.name == "Background+FreeSurfer_Defined_Medial_Wall" ||
                e.name == "Unknown" || e.name == "Medial_wall") {
                continue;
            }
            int p_idx = static_cast<int>(info.parcels.size());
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
            info.parcels.push_back(std::move(pd));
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
        bool aud = info.parcels[static_cast<size_t>(p)].is_aud;
        info.aud_mask[static_cast<size_t>(p)] = aud ? 1 : 0;
        info.non_aud_mask[static_cast<size_t>(p)] = aud ? 0 : 1;
        if (aud) detected_aud.push_back(p);
    }
    if (detected_aud.size() != kAudParcels.size() ||
        !std::equal(detected_aud.begin(), detected_aud.end(), kAudParcels.begin())) {
        die("AUD parcel set from aparc.a2009s disagrees with {P015, P016, P044, P116, P117}");
    }

    info.aud_edge_pairs.reserve(kNumAudEdges);
    for (int32_t i = 0; i < kNumParcels; ++i) {
        for (int32_t j = i + 1; j < kNumParcels; ++j) {
            if (info.aud_mask[static_cast<size_t>(i)] || info.aud_mask[static_cast<size_t>(j)]) {
                info.aud_edge_pairs.emplace_back(i, j);
            }
        }
    }
    if (static_cast<int64_t>(info.aud_edge_pairs.size()) != kNumAudEdges) {
        die("unexpected AUD edge count: " + std::to_string(info.aud_edge_pairs.size()));
    }
    return info;
}

// ---------------------------------------------------------------------------
// BIDS sidecar, GIfTI functional, Predictions, Confounds TSV, and Loudness
// ---------------------------------------------------------------------------

inline bool is_xml_json_space(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

struct SurfaceTiming {
    double tr = 0.0;
    double start = 0.0;
};

inline bool find_json_top_number(std::string_view text, std::string_view key, std::string_view& out_span) {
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

inline bool parse_strict_double(std::string_view sp, double& out) {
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

inline SurfaceTiming parse_sidecar_timing(const fs::path& json_path) {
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

inline bool tag_is(std::string_view text, size_t i, std::string_view open) {
    if (i + open.size() >= text.size()) return false;
    if (text.substr(i, open.size()) != open) return false;
    char c = text[i + open.size()];
    return is_xml_json_space(c) || c == '/' || c == '>';
}

inline size_t find_tag_end(std::string_view text, size_t from) {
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

inline bool attr_value(std::string_view text, size_t from, size_t to,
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

inline bool parse_nonneg_int(std::string_view sp, int64_t& out) {
    if (sp.empty() || sp.size() > 12) return false;
    int64_t v = 0;
    for (char c : sp) {
        if (c < '0' || c > '9') return false;
        v = v * 10 + (c - '0');
    }
    out = v;
    return true;
}

inline size_t decode_base64_until_lt(std::string_view text, size_t from,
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

inline void inflate_exact(const std::vector<uint8_t>& compressed,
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

inline void parse_gifti_func_into(const fs::path& path, double* dest, int64_t v_offset) {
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

inline std::vector<double> load_prediction_f32(const fs::path& path) {
    constexpr size_t expected_floats =
        static_cast<size_t>(kTotalVertices) * static_cast<size_t>(kPredSeconds);
    constexpr size_t expected_bytes = expected_floats * 4;
    std::vector<uint8_t> raw = read_binary_file(path);
    if (raw.size() != expected_bytes) {
        refuse("prediction size mismatch in " + path.string() +
               " (expected " + std::to_string(expected_bytes) + ", got " +
               std::to_string(raw.size()) + ")");
    }
    std::vector<double> out(expected_floats);
    for (size_t idx = 0; idx < expected_floats; ++idx) {
        size_t p = idx * 4;
        uint32_t bits = static_cast<uint32_t>(raw[p]) |
                        (static_cast<uint32_t>(raw[p + 1]) << 8) |
                        (static_cast<uint32_t>(raw[p + 2]) << 16) |
                        (static_cast<uint32_t>(raw[p + 3]) << 24);
        if (((bits >> 23) & 0xFFu) == 0xFFu) {
            refuse("non-finite float32 in prediction file: " + path.string());
        }
        out[idx] = static_cast<double>(std::bit_cast<float>(bits));
    }
    return out;
}

inline std::array<std::array<double, kNumVolumes>, kNumConfoundCols> load_confounds_14(
    const fs::path& path) {
    std::string text = read_text_file(path);
    std::string_view sv(text);

    auto split_tabs = [](std::string_view line, std::vector<std::string_view>& fields) {
        fields.clear();
        size_t start = 0;
        while (true) {
            size_t tab = line.find('\t', start);
            if (tab == std::string_view::npos) {
                fields.push_back(line.substr(start));
                break;
            }
            fields.push_back(line.substr(start, tab - start));
            start = tab + 1;
        }
    };

    std::vector<std::string_view> fields;
    std::array<int, kNumConfoundCols> col_idx;
    col_idx.fill(-1);
    size_t n_header_cols = 0;
    bool saw_header = false;
    int64_t row_idx = 0;
    std::array<std::array<double, kNumVolumes>, kNumConfoundCols> out{};

    size_t pos = 0;
    while (pos < sv.size()) {
        size_t nl = sv.find('\n', pos);
        std::string_view line = (nl == std::string_view::npos)
            ? sv.substr(pos)
            : sv.substr(pos, nl - pos);
        if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
        pos = (nl == std::string_view::npos) ? sv.size() : (nl + 1);
        if (line.empty()) continue;

        split_tabs(line, fields);
        if (!saw_header) {
            n_header_cols = fields.size();
            for (size_t fi = 0; fi < fields.size(); ++fi) {
                for (size_t ci = 0; ci < kNumConfoundCols; ++ci) {
                    if (fields[fi] == kConfoundNames[ci]) {
                        if (col_idx[ci] != -1) {
                            refuse("duplicate confound column '" +
                                   std::string(kConfoundNames[ci]) + "' in " + path.string());
                        }
                        col_idx[ci] = static_cast<int>(fi);
                    }
                }
            }
            for (size_t ci = 0; ci < kNumConfoundCols; ++ci) {
                if (col_idx[ci] < 0) {
                    refuse("missing required confound column '" +
                           std::string(kConfoundNames[ci]) + "' in " + path.string());
                }
            }
            saw_header = true;
            continue;
        }

        if (fields.size() != n_header_cols) {
            refuse("inconsistent column count in confounds TSV: " + path.string());
        }
        if (row_idx >= kNumVolumes) {
            refuse("too many data rows (> 410) in confounds TSV: " + path.string());
        }
        for (size_t ci = 0; ci < kNumConfoundCols; ++ci) {
            std::string_view cell = fields[static_cast<size_t>(col_idx[ci])];
            if (cell == "n/a") {
                out[ci][static_cast<size_t>(row_idx)] = 0.0;
            } else {
                double val = 0.0;
                if (!parse_strict_double(cell, val)) {
                    refuse("non-finite or malformed numeric value '" + std::string(cell) +
                           "' in confounds TSV: " + path.string());
                }
                out[ci][static_cast<size_t>(row_idx)] = val;
            }
        }
        ++row_idx;
    }

    if (!saw_header || row_idx != kNumVolumes) {
        refuse("expected 410 rows in confounds TSV " + path.string() +
               ", got " + std::to_string(row_idx));
    }
    return out;
}

// ---------------------------------------------------------------------------
// Section 1: Loudness regressor (per run, the same for all subjects)
// ---------------------------------------------------------------------------

struct LoudnessRunRegressors {
    std::array<double, 33> h{};
    std::array<double, kPredSeconds> g{};
    std::array<double, kPredSeconds> d{};
    std::array<double, kPhasesPerRun> x_g{};
    std::array<double, kPhasesPerRun> x_d{};
};

inline std::array<double, 33> build_loudness_hrf() {
    // h(t) = t^5 e^-t / 120 - t^15 e^-t / (6 * 15!), t = 0..32 s in 1 s steps
    constexpr double kFact5 = 120.0;
    constexpr double kSixFact15 = 6.0 * 1307674368000.0;
    std::array<double, 33> h{};
    for (int tau = 0; tau <= 32; ++tau) {
        double t = static_cast<double>(tau);
        double t2 = t * t;
        double t5 = t2 * t2 * t;
        double t15 = t5 * t5 * t5;
        double et = std::exp(-t);
        h[static_cast<size_t>(tau)] = (t5 * et) / kFact5 - (t15 * et) / kSixFact15;
    }
    return h;
}

inline LoudnessRunRegressors convolve_and_align_loudness(
    const std::array<double, kPredSeconds>& rms) {
    LoudnessRunRegressors out{};
    out.h = build_loudness_hrf();

    // Causal convolution g[0..614]
    for (int64_t i = 0; i < kPredSeconds; ++i) {
        const int64_t max_tau = std::min<int64_t>(32, i);
        double s = 0.0;
        for (int64_t tau = 0; tau <= max_tau; ++tau) {
            s += rms[static_cast<size_t>(i - tau)] * out.h[static_cast<size_t>(tau)];
        }
        out.g[static_cast<size_t>(i)] = s;
    }

    // Derivative d[t] = (g[t+1] - g[t-1]) / 2 for t in 1..613 (accessed for t in 20..604)
    out.d.fill(0.0);
    for (int64_t t = 1; t < kPredSeconds - 1; ++t) {
        out.d[static_cast<size_t>(t)] =
            0.5 * (out.g[static_cast<size_t>(t + 1)] - out.g[static_cast<size_t>(t - 1)]);
    }

    // Phase p of repetition q uses t = 15 + 150*q + p + 5 (p = 0..134, q = 0..3; largest t = 604).
    // Mean over the 4 repetitions at equal phase, then centre over the 135 phases, separately for g and d.
    std::array<double, kPhasesPerRun> mg{};
    std::array<double, kPhasesPerRun> md{};
    double sum_g = 0.0, sum_d = 0.0;
    for (int64_t p = 0; p < kPhasesPerRun; ++p) {
        double sg = 0.0, sd = 0.0;
        for (int64_t q = 0; q < kNumReps; ++q) {
            const int64_t t = 15 + kRepPeriod * q + p + 5;
            sg += out.g[static_cast<size_t>(t)];
            sd += out.d[static_cast<size_t>(t)];
        }
        mg[static_cast<size_t>(p)] = 0.25 * sg;
        md[static_cast<size_t>(p)] = 0.25 * sd;
        sum_g += mg[static_cast<size_t>(p)];
        sum_d += md[static_cast<size_t>(p)];
    }
    const double mu_g = sum_g / static_cast<double>(kPhasesPerRun);
    const double mu_d = sum_d / static_cast<double>(kPhasesPerRun);
    for (int64_t p = 0; p < kPhasesPerRun; ++p) {
        out.x_g[static_cast<size_t>(p)] = mg[static_cast<size_t>(p)] - mu_g;
        out.x_d[static_cast<size_t>(p)] = md[static_cast<size_t>(p)] - mu_d;
    }
    return out;
}

inline LoudnessRunRegressors load_loudness_run(const fs::path& path) {
    std::string text = read_text_file(path);
    std::vector<double> rms_vec;
    rms_vec.reserve(kPredSeconds);
    size_t pos = 0;
    while (pos < text.size()) {
        size_t nl = text.find('\n', pos);
        std::string_view line = (nl == std::string::npos)
            ? std::string_view(text).substr(pos)
            : std::string_view(text).substr(pos, nl - pos);
        if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
        while (!line.empty() && is_xml_json_space(line.front())) line.remove_prefix(1);
        while (!line.empty() && is_xml_json_space(line.back())) line.remove_suffix(1);
        if (!line.empty()) {
            double v = 0.0;
            if (!parse_strict_double(line, v)) {
                refuse("non-finite or malformed number in loudness file: " + path.string());
            }
            rms_vec.push_back(v);
        }
        if (nl == std::string::npos) break;
        pos = nl + 1;
    }
    if (static_cast<int64_t>(rms_vec.size()) != kPredSeconds) {
        refuse("expected 615 lines in loudness file " + path.string() +
               ", got " + std::to_string(rms_vec.size()));
    }
    std::array<double, kPredSeconds> rms{};
    std::copy(rms_vec.begin(), rms_vec.end(), rms.begin());
    return convolve_and_align_loudness(rms);
}

// ---------------------------------------------------------------------------
// Cleaning (DT and 16-column orthogonal NR) & surface_align resampling
// ---------------------------------------------------------------------------

inline std::vector<std::array<double, kNumVolumes>> build_nr_orthonormal_basis(
    const std::array<std::array<double, kNumVolumes>, kNumConfoundCols>& conf14) {
    std::vector<std::array<double, kNumVolumes>> Q;
    Q.reserve(16);

    {
        std::array<double, kNumVolumes> q0{};
        const double v = 1.0 / std::sqrt(static_cast<double>(kNumVolumes));
        q0.fill(v);
        Q.push_back(q0);
    }

    auto zscore_and_append = [&](std::array<double, kNumVolumes> col) {
        double sum = 0.0, peak = 0.0;
        for (int64_t t = 0; t < kNumVolumes; ++t) {
            sum += col[static_cast<size_t>(t)];
            double a = std::abs(col[static_cast<size_t>(t)]);
            if (a > peak) peak = a;
        }
        const double mu = sum / static_cast<double>(kNumVolumes);
        double ss = 0.0;
        for (int64_t t = 0; t < kNumVolumes; ++t) {
            double d = col[static_cast<size_t>(t)] - mu;
            col[static_cast<size_t>(t)] = d;
            ss += d * d;
        }
        const double sd = std::sqrt(ss / static_cast<double>(kNumVolumes - 1));
        if (!(sd > 1.0e-12 * peak)) {
            return;
        }
        for (int64_t t = 0; t < kNumVolumes; ++t) {
            col[static_cast<size_t>(t)] /= sd;
        }

        for (int pass = 0; pass < 2; ++pass) {
            for (const auto& q : Q) {
                double dot = 0.0;
                for (int64_t t = 0; t < kNumVolumes; ++t) {
                    dot += q[static_cast<size_t>(t)] * col[static_cast<size_t>(t)];
                }
                for (int64_t t = 0; t < kNumVolumes; ++t) {
                    col[static_cast<size_t>(t)] -= dot * q[static_cast<size_t>(t)];
                }
            }
        }
        double norm2 = 0.0;
        for (int64_t t = 0; t < kNumVolumes; ++t) {
            norm2 += col[static_cast<size_t>(t)] * col[static_cast<size_t>(t)];
        }
        const double norm = std::sqrt(norm2);
        if (norm > 1.0e-11) {
            for (int64_t t = 0; t < kNumVolumes; ++t) {
                col[static_cast<size_t>(t)] /= norm;
            }
            Q.push_back(col);
        }
    };

    {
        std::array<double, kNumVolumes> lin{};
        const double mid = static_cast<double>(kNumVolumes - 1) / 2.0;
        for (int64_t t = 0; t < kNumVolumes; ++t) {
            lin[static_cast<size_t>(t)] = static_cast<double>(t) - mid;
        }
        zscore_and_append(lin);
    }

    for (size_t ci = 0; ci < kNumConfoundCols; ++ci) {
        zscore_and_append(conf14[ci]);
    }
    return Q;
}

inline void surface_align_585(const double* data, int64_t v_begin, int64_t v_end,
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

// ---------------------------------------------------------------------------
// Section 2: Orthogonal multi-regressor crossfit_residual & Q4 single-regressor
// ---------------------------------------------------------------------------

inline double fisher_z(double r_in) {
    double r = r_in;
    if (r > 0.999999999999) r = 0.999999999999;
    if (r < -0.999999999999) r = -0.999999999999;
    return 0.5 * std::log((1.0 + r) / (1.0 - r));
}

inline bool unit_rows(const double* x, int64_t rows, int64_t n, double* out) {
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

// Verbatim Q4 1-regressor rule on a single series of length n_samples
inline void crossfit_residual_q4_single_1d(const double* ya, const double* xa,
                                           const double* yb, const double* xb,
                                           int64_t n_samples,
                                           double* ra, double* rb) {
    std::vector<double> za(static_cast<size_t>(n_samples));
    std::vector<double> zb(static_cast<size_t>(n_samples));
    if (!unit_rows(xa, 1, n_samples, za.data()) ||
        !unit_rows(xb, 1, n_samples, zb.data())) {
        refuse("constant regressor encountered in Q4 crossfit_residual");
    }
    const double nf = static_cast<double>(n_samples);
    const double root = std::sqrt(nf);
    double sya = 0.0, syb = 0.0;
    for (int64_t t = 0; t < n_samples; ++t) {
        sya += ya[t];
        syb += yb[t];
    }
    const double mya = sya / nf;
    const double myb = syb / nf;
    double numa = 0.0, numb = 0.0;
    for (int64_t t = 0; t < n_samples; ++t) {
        numa += (ya[t] - mya) * za[static_cast<size_t>(t)];
        numb += (yb[t] - myb) * zb[static_cast<size_t>(t)];
    }
    const double beta_a = numa / root;
    const double beta_b = numb / root;
    const double scale_for_a = beta_b * root;
    const double scale_for_b = beta_a * root;
    for (int64_t t = 0; t < n_samples; ++t) {
        ra[t] = ya[t] - scale_for_a * za[static_cast<size_t>(t)];
        rb[t] = yb[t] - scale_for_b * zb[static_cast<size_t>(t)];
    }
}

// Verbatim Q4 1-regressor rule over all 200 parcels (length kHalfSamples)
inline void crossfit_residual_q4_single_200(const double* ya, const double* xa,
                                            const double* yb, const double* xb,
                                            double* ra, double* rb) {
    for (int64_t u = 0; u < kNumParcels; ++u) {
        const int64_t off = u * kHalfSamples;
        crossfit_residual_q4_single_1d(ya + off, xa + off, yb + off, xb + off,
                                       kHalfSamples, ra + off, rb + off);
    }
}

// Section 2: Generalised crossfit_residual for K >= 1 regressors using twice-iterated
// Modified Gram-Schmidt QR decomposition.
// Each regressor is z-scored within its half (population variance).
// If a column is constant/zero or loses more than 1 - 1e-10 of its squared norm
// during orthogonalization, refuses with a non-zero exit and names the column.
inline void crossfit_residual_multi_1d(const double* ya,
                                       const double* const* xa_cols,
                                       const double* yb,
                                       const double* const* xb_cols,
                                       const std::string_view* col_names,
                                       int n_cols,
                                       int64_t n_samples,
                                       double* ra,
                                       double* rb,
                                       std::string_view context = "") {
    if (n_cols <= 0 || n_cols > 8 || n_samples < 2) {
        die("invalid dimensions in crossfit_residual_multi_1d");
    }
    const double nf = static_cast<double>(n_samples);

    auto fit_half = [&](const double* y,
                        const double* const* x_cols,
                        std::string_view half_name,
                        std::vector<std::vector<double>>& Z_out,
                        std::array<double, 8>& b_out) {
        Z_out.assign(static_cast<size_t>(n_cols),
                     std::vector<double>(static_cast<size_t>(n_samples), 0.0));
        std::vector<std::vector<double>> Q(
            static_cast<size_t>(n_cols),
            std::vector<double>(static_cast<size_t>(n_samples), 0.0));
        std::array<std::array<double, 8>, 8> R{};

        for (int k = 0; k < n_cols; ++k) {
            const double* xk = x_cols[k];
            double sum = 0.0, peak = 0.0;
            for (int64_t t = 0; t < n_samples; ++t) {
                double v = xk[t];
                if (!std::isfinite(v)) {
                    refuse("non-finite regressor value in column '" +
                           std::string(col_names[k]) + "'");
                }
                sum += v;
                double a = std::abs(v);
                if (a > peak) peak = a;
            }
            const double mean = sum / nf;
            double ss = 0.0;
            for (int64_t t = 0; t < n_samples; ++t) {
                double d = xk[t] - mean;
                ss += d * d;
            }
            const double norm = std::sqrt(ss);
            if (!(norm > 1.0e-12 * peak) || !(ss > 0.0)) {
                std::string ctx = context.empty() ? "" : (" [" + std::string(context) + "]");
                refuse("collinear/zero-variance regressor column '" +
                       std::string(col_names[k]) + "' in half " + std::string(half_name) + ctx);
            }
            const double pop_sd = std::sqrt(ss / nf);
            auto& zk = Z_out[static_cast<size_t>(k)];
            double init_norm2 = 0.0;
            for (int64_t t = 0; t < n_samples; ++t) {
                double zv = (xk[t] - mean) / pop_sd;
                zk[static_cast<size_t>(t)] = zv;
                init_norm2 += zv * zv;
            }

            // Twice-iterated Modified Gram-Schmidt: Z = Q * R
            std::vector<double> v = zk;
            for (int pass = 0; pass < 2; ++pass) {
                for (int j = 0; j < k; ++j) {
                    const auto& qj = Q[static_cast<size_t>(j)];
                    double dot = 0.0;
                    for (int64_t t = 0; t < n_samples; ++t) {
                        dot += qj[static_cast<size_t>(t)] * v[static_cast<size_t>(t)];
                    }
                    R[static_cast<size_t>(j)][static_cast<size_t>(k)] += dot;
                    for (int64_t t = 0; t < n_samples; ++t) {
                        v[static_cast<size_t>(t)] -= dot * qj[static_cast<size_t>(t)];
                    }
                }
            }

            double rem_norm2 = 0.0;
            for (int64_t t = 0; t < n_samples; ++t) {
                rem_norm2 += v[static_cast<size_t>(t)] * v[static_cast<size_t>(t)];
            }
            if (!(rem_norm2 >= kCollinearMinRemNorm2Frac * init_norm2)) {
                std::string ctx = context.empty() ? "" : (" [" + std::string(context) + "]");
                refuse("collinear regressor column '" + std::string(col_names[k]) +
                       "' lost > 1 - 1e-10 of its squared norm in half " +
                       std::string(half_name) + ctx);
            }

            const double rkk = std::sqrt(rem_norm2);
            R[static_cast<size_t>(k)][static_cast<size_t>(k)] = rkk;
            const double inv_rkk = 1.0 / rkk;
            auto& qk = Q[static_cast<size_t>(k)];
            for (int64_t t = 0; t < n_samples; ++t) {
                qk[static_cast<size_t>(t)] = v[static_cast<size_t>(t)] * inv_rkk;
            }
        }

        double sy = 0.0;
        for (int64_t t = 0; t < n_samples; ++t) sy += y[t];
        const double my = sy / nf;

        std::array<double, 8> c{};
        for (int j = 0; j < n_cols; ++j) {
            const auto& qj = Q[static_cast<size_t>(j)];
            double dot = 0.0;
            for (int64_t t = 0; t < n_samples; ++t) {
                dot += qj[static_cast<size_t>(t)] * (y[t] - my);
            }
            c[static_cast<size_t>(j)] = dot;
        }

        b_out.fill(0.0);
        for (int k = n_cols - 1; k >= 0; --k) {
            double s = c[static_cast<size_t>(k)];
            for (int m = k + 1; m < n_cols; ++m) {
                s -= R[static_cast<size_t>(k)][static_cast<size_t>(m)] *
                     b_out[static_cast<size_t>(m)];
            }
            b_out[static_cast<size_t>(k)] =
                s / R[static_cast<size_t>(k)][static_cast<size_t>(k)];
        }
    };

    std::vector<std::vector<double>> za, zb;
    std::array<double, 8> ba{}, bb{};
    fit_half(ya, xa_cols, "A", za, ba);
    fit_half(yb, xb_cols, "B", zb, bb);

    for (int64_t t = 0; t < n_samples; ++t) {
        double fita = 0.0, fitb = 0.0;
        for (int k = 0; k < n_cols; ++k) {
            fita += bb[static_cast<size_t>(k)] * za[static_cast<size_t>(k)][static_cast<size_t>(t)];
            fitb += ba[static_cast<size_t>(k)] * zb[static_cast<size_t>(k)][static_cast<size_t>(t)];
        }
        ra[t] = ya[t] - fita;
        rb[t] = yb[t] - fitb;
    }
}

// One-sided removal across 200 parcels: removes 1D regressor only where remove_mask[p] != 0;
// parcels with remove_mask[p] == 0 keep y bit-identical.
inline void apply_one_sided_removal_200(const double* ya,
                                        const double* ta,
                                        const double* yb,
                                        const double* tb,
                                        const std::array<uint8_t, kNumParcels>& remove_mask,
                                        std::string_view col_name,
                                        double* ra,
                                        double* rb,
                                        std::string_view est_label = "") {
    for (int64_t p = 0; p < kNumParcels; ++p) {
        const size_t off = static_cast<size_t>(p * kHalfSamples);
        if (remove_mask[static_cast<size_t>(p)] != 0) {
            const double* xa_ptrs[1] = {ta + off};
            const double* xb_ptrs[1] = {tb + off};
            const std::string_view names[1] = {col_name};
            crossfit_residual_multi_1d(ya + off, xa_ptrs, yb + off, xb_ptrs,
                                       names, 1, kHalfSamples, ra + off, rb + off, est_label);
        } else {
            std::memcpy(ra + off, ya + off, static_cast<size_t>(kHalfSamples) * sizeof(double));
            std::memcpy(rb + off, yb + off, static_cast<size_t>(kHalfSamples) * sizeof(double));
        }
    }
}

// ---------------------------------------------------------------------------
// 985-edge AUD FC, Identifiability, and Clip Bootstrap Moments
// ---------------------------------------------------------------------------

inline void compute_fc_aud_985(const double* series_200_1620,
                               const std::vector<std::pair<int32_t, int32_t>>& aud_pairs,
                               double* fc_aud_out) {
    std::vector<double> w(static_cast<size_t>(kNumParcels * kHalfSamples));
    if (!unit_rows(series_200_1620, kNumParcels, kHalfSamples, w.data())) {
        refuse("constant parcel series encountered in compute_fc_aud_985");
    }
    for (size_t e = 0; e < aud_pairs.size(); ++e) {
        const int32_t i = aud_pairs[e].first;
        const int32_t j = aud_pairs[e].second;
        const double* wi = w.data() + static_cast<int64_t>(i) * kHalfSamples;
        const double* wj = w.data() + static_cast<int64_t>(j) * kHalfSamples;
        double dot = 0.0;
        for (int64_t t = 0; t < kHalfSamples; ++t) {
            dot += wi[t] * wj[t];
        }
        fc_aud_out[e] = fisher_z(dot);
    }
}

struct EdgeSetMetrics {
    double idiff = 0.0;
    double iself = 0.0;
    double iothers = 0.0;
    double p = 1.0;
    double acc = 0.0;
    std::array<double, kMaxSubjects * kMaxSubjects> sim{};
    std::array<double, kMaxSubjects> d_subj{};
};

inline bool evaluate_edge_set(const double* fc_a_aud, const double* fc_b_aud,
                              int64_t n_subj, int64_t fc_stride,
                              const std::vector<int32_t>& edge_idx,
                              bool full_metrics, EdgeSetMetrics& out,
                              std::vector<double>& sub_a, std::vector<double>& sub_b,
                              std::vector<double>& za, std::vector<double>& zb) {
    const int64_t ne = static_cast<int64_t>(edge_idx.size());
    sub_a.resize(static_cast<size_t>(n_subj * ne));
    sub_b.resize(static_cast<size_t>(n_subj * ne));
    za.resize(static_cast<size_t>(n_subj * ne));
    zb.resize(static_cast<size_t>(n_subj * ne));

    for (int64_t s = 0; s < n_subj; ++s) {
        const double* src_a = fc_a_aud + s * fc_stride;
        const double* src_b = fc_b_aud + s * fc_stride;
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
        return false;
    }

    double diag = 0.0, off = 0.0;
    for (int64_t a = 0; a < n_subj; ++a) {
        const double* ra = za.data() + a * ne;
        for (int64_t b = 0; b < n_subj; ++b) {
            const double* rb = zb.data() + b * ne;
            double dot = 0.0;
            for (int64_t k = 0; k < ne; ++k) dot += ra[k] * rb[k];
            out.sim[static_cast<size_t>(a * n_subj + b)] = dot;
            if (a == b) diag += dot;
            else off += dot;
        }
    }
    out.iself = diag / static_cast<double>(n_subj);
    out.iothers = off / static_cast<double>(n_subj * (n_subj - 1));
    out.idiff = out.iself - out.iothers;

    if (!full_metrics) return true;

    // Exact label permutation p over all n_subj! permutations (Heap's algorithm)
    double trace_obs = diag;
    std::array<int64_t, 16> perm{};
    std::array<int64_t, 16> c{};
    for (int64_t i = 0; i < n_subj; ++i) perm[static_cast<size_t>(i)] = i;
    int64_t count = 1, ge = 1;
    int64_t i = 0;
    while (i < n_subj) {
        if (c[static_cast<size_t>(i)] < i) {
            int64_t j = (i % 2 == 0) ? 0 : c[static_cast<size_t>(i)];
            std::swap(perm[static_cast<size_t>(j)], perm[static_cast<size_t>(i)]);
            double tr = 0.0;
            for (int64_t a = 0; a < n_subj; ++a) {
                tr += out.sim[static_cast<size_t>(a * n_subj + perm[static_cast<size_t>(a)])];
            }
            ++count;
            if (tr >= trace_obs - 1.0e-12) ++ge;
            c[static_cast<size_t>(i)] += 1;
            i = 0;
        } else {
            c[static_cast<size_t>(i)] = 0;
            ++i;
        }
    }
    out.p = static_cast<double>(ge) / static_cast<double>(count);

    int64_t row_diag_max = 0, col_diag_max = 0;
    for (int64_t a = 0; a < n_subj; ++a) {
        const double dval = out.sim[static_cast<size_t>(a * n_subj + a)];
        bool r_ok = true, c_ok = true;
        for (int64_t b = 0; b < n_subj; ++b) {
            if (b == a) continue;
            if (!(dval > out.sim[static_cast<size_t>(a * n_subj + b)])) r_ok = false;
            if (!(dval > out.sim[static_cast<size_t>(b * n_subj + a)])) c_ok = false;
        }
        if (r_ok) ++row_diag_max;
        if (c_ok) ++col_diag_max;
    }
    out.acc = static_cast<double>(row_diag_max + col_diag_max) / static_cast<double>(2 * n_subj);

    for (int64_t s = 0; s < n_subj; ++s) {
        double off_s = 0.0;
        for (int64_t k = 0; k < n_subj; ++k) {
            if (k == s) continue;
            off_s += out.sim[static_cast<size_t>(s * n_subj + k)] +
                     out.sim[static_cast<size_t>(k * n_subj + s)];
        }
        out.d_subj[static_cast<size_t>(s)] =
            out.sim[static_cast<size_t>(s * n_subj + s)] -
            off_s / static_cast<double>(2 * (n_subj - 1));
    }
    return true;
}

constexpr int64_t kAudMomentWidth = 1 + 2 * kNumParcels + kNumAudEdges; // 1386

inline void compute_clip_moments_aud_half(
    const double* stack_subj_200_1620,
    int64_t n_subj,
    const std::array<int32_t, kHalfSamples>& clip_of,
    const std::vector<std::pair<int32_t, int32_t>>& aud_pairs,
    std::vector<double>& m_out) {
    m_out.assign(static_cast<size_t>(n_subj * kClipsPerHalf * kAudMomentWidth), 0.0);
    for (int64_t s = 0; s < n_subj; ++s) {
        const double* sbase = stack_subj_200_1620 + s * kNumParcels * kHalfSamples;
        for (int64_t t = 0; t < kHalfSamples; ++t) {
            const int32_t c = clip_of[static_cast<size_t>(t)];
            double* b = m_out.data() + (s * kClipsPerHalf + c) * kAudMomentWidth;
            b[0] += 1.0;
            std::array<double, kNumParcels> xt{};
            for (int64_t i = 0; i < kNumParcels; ++i) {
                double x = sbase[i * kHalfSamples + t];
                xt[static_cast<size_t>(i)] = x;
                b[1 + i] += x;
                b[1 + kNumParcels + i] += x * x;
            }
            double* ep = b + 1 + 2 * kNumParcels;
            for (size_t e = 0; e < aud_pairs.size(); ++e) {
                const int32_t i = aud_pairs[e].first;
                const int32_t j = aud_pairs[e].second;
                ep[e] += xt[static_cast<size_t>(i)] * xt[static_cast<size_t>(j)];
            }
        }
    }
}

inline bool fc_from_moments_aud_half(
    const std::vector<double>& m,
    int64_t n_subj,
    const std::array<double, kClipsPerHalf>& weight,
    const std::vector<std::pair<int32_t, int32_t>>& aud_pairs,
    std::vector<double>& acc,
    std::vector<double>& fc_aud_out) {
    acc.resize(kAudMomentWidth);
    fc_aud_out.resize(static_cast<size_t>(n_subj * kNumAudEdges));
    std::array<double, kNumParcels> inv_root_v{};

    for (int64_t s = 0; s < n_subj; ++s) {
        std::fill(acc.begin(), acc.end(), 0.0);
        for (int64_t c = 0; c < kClipsPerHalf; ++c) {
            const double w = weight[static_cast<size_t>(c)];
            if (w > 0.0) {
                const double* b = m.data() + (s * kClipsPerHalf + c) * kAudMomentWidth;
                for (int64_t k = 0; k < kAudMomentWidth; ++k) {
                    acc[static_cast<size_t>(k)] += w * b[k];
                }
            }
        }
        const double n = acc[0];
        const double inv_n = 1.0 / n;
        for (int64_t i = 0; i < kNumParcels; ++i) {
            const double si = acc[static_cast<size_t>(1 + i)];
            const double vi = acc[static_cast<size_t>(1 + kNumParcels + i)] - si * si * inv_n;
            if (!(vi > 0.0)) return false;
            inv_root_v[static_cast<size_t>(i)] = 1.0 / std::sqrt(vi);
        }
        double* fdst = fc_aud_out.data() + s * kNumAudEdges;
        const double* cross = acc.data() + 1 + 2 * kNumParcels;
        for (size_t e = 0; e < aud_pairs.size(); ++e) {
            const int32_t i = aud_pairs[e].first;
            const int32_t j = aud_pairs[e].second;
            const double si = acc[static_cast<size_t>(1 + i)];
            const double sj = acc[static_cast<size_t>(1 + j)];
            const double cov_n = cross[e] - si * sj * inv_n;
            const double r = cov_n * inv_root_v[static_cast<size_t>(i)] *
                             inv_root_v[static_cast<size_t>(j)];
            fdst[e] = fisher_z(r);
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Data indexing, Section 4 responsiveness & edge sets, and Variant evaluation
// ---------------------------------------------------------------------------

inline size_t y_idx(int64_t s, int64_t p, int64_t r, int64_t rep, int64_t tau) {
    return static_cast<size_t>(
        (((s * kNumParcels + p) * kNumRuns + r) * kNumReps + rep) * kPhasesPerRun + tau);
}

inline size_t xpred_idx(int64_t s, int64_t r_tgt, int64_t r_src, int64_t p, int64_t tau) {
    return static_cast<size_t>(
        (((s * kNumRuns + r_tgt) * kNumRuns + r_src) * kNumParcels + p) * kPhasesPerRun + tau);
}

struct ResponsivenessAndSets {
    std::array<double, kNumParcels> c_parcel{};
    std::array<int, kNumParcels> in_r{};
    // Indices into 0..984 (aud_edge_pairs) for AUD (985), AUDR (195), AUDQ (780)
    std::array<std::vector<int32_t>, kNumEdgeSets> edge_sets;
};

// Section 4: c_j = mean over the 10 pairs of subjects of the Pearson correlation of their
// 4-repetition means over 810 samples (6 runs, 135 phases, centred per run). Data DT, 5 subjects.
// AUDR: 5 x 39 = 195 edges from auditory five to 39 parcels with largest c_j (ties: lower index first).
// AUDQ: 5 x 156 = 780 edges to the others. The 10 edges inside the auditory five are in neither.
inline ResponsivenessAndSets compute_responsiveness_and_sets(
    const std::vector<double>& y_dt,
    const AtlasInfo& atlas) {
    ResponsivenessAndSets out{};
    std::vector<int> non_aud_parcels;
    non_aud_parcels.reserve(kNumNonAudParcels);

    std::vector<double> mean810(static_cast<size_t>(5 * kSixRunPhaseSamples), 0.0);
    std::vector<double> unit810(static_cast<size_t>(5 * kSixRunPhaseSamples), 0.0);

    for (int p = 0; p < kNumParcels; ++p) {
        if (atlas.aud_mask[static_cast<size_t>(p)] != 0) continue;
        non_aud_parcels.push_back(p);

        for (int64_t s = 0; s < 5; ++s) {
            double* srow = mean810.data() + s * kSixRunPhaseSamples;
            for (int64_t r = 0; r < kNumRuns; ++r) {
                std::array<double, kPhasesPerRun> m4{};
                double sum_r = 0.0;
                for (int64_t tau = 0; tau < kPhasesPerRun; ++tau) {
                    double s4 = 0.0;
                    for (int64_t rep = 0; rep < kNumReps; ++rep) {
                        s4 += y_dt[y_idx(s, p, r, rep, tau)];
                    }
                    m4[static_cast<size_t>(tau)] = 0.25 * s4;
                    sum_r += m4[static_cast<size_t>(tau)];
                }
                const double mu_r = sum_r / static_cast<double>(kPhasesPerRun);
                for (int64_t tau = 0; tau < kPhasesPerRun; ++tau) {
                    srow[r * kPhasesPerRun + tau] = m4[static_cast<size_t>(tau)] - mu_r;
                }
            }
        }

        if (!unit_rows(mean810.data(), 5, kSixRunPhaseSamples, unit810.data())) {
            refuse("constant 4-repetition mean series in responsiveness c_j for parcel " +
                   atlas.parcels[static_cast<size_t>(p)].name);
        }

        double corr_sum = 0.0;
        for (int64_t a = 0; a < 5; ++a) {
            const double* ua = unit810.data() + a * kSixRunPhaseSamples;
            for (int64_t b = a + 1; b < 5; ++b) {
                const double* ub = unit810.data() + b * kSixRunPhaseSamples;
                double dot = 0.0;
                for (int64_t t = 0; t < kSixRunPhaseSamples; ++t) {
                    dot += ua[t] * ub[t];
                }
                corr_sum += dot;
            }
        }
        out.c_parcel[static_cast<size_t>(p)] = corr_sum / 10.0;
    }

    if (static_cast<int64_t>(non_aud_parcels.size()) != kNumNonAudParcels) {
        die("expected 195 non-AUD parcels");
    }

    std::sort(non_aud_parcels.begin(), non_aud_parcels.end(), [&](int a, int b) {
        const double ca = out.c_parcel[static_cast<size_t>(a)];
        const double cb = out.c_parcel[static_cast<size_t>(b)];
        if (ca != cb) return ca > cb;
        return a < b; // ties: lower index first
    });

    out.in_r.fill(0);
    for (int64_t idx = 0; idx < kNumTopResponsive; ++idx) {
        out.in_r[static_cast<size_t>(non_aud_parcels[static_cast<size_t>(idx)])] = 1;
    }

    out.edge_sets[0].reserve(kNumAudEdges);
    out.edge_sets[1].reserve(kNumAudREdges);
    out.edge_sets[2].reserve(kNumAudQEdges);

    for (int32_t ae = 0; ae < kNumAudEdges; ++ae) {
        out.edge_sets[0].push_back(ae); // AUD
        const auto [i, j] = atlas.aud_edge_pairs[static_cast<size_t>(ae)];
        const bool i_aud = (atlas.aud_mask[static_cast<size_t>(i)] != 0);
        const bool j_aud = (atlas.aud_mask[static_cast<size_t>(j)] != 0);
        if (i_aud != j_aud) {
            const int other = i_aud ? j : i;
            if (out.in_r[static_cast<size_t>(other)] != 0) {
                out.edge_sets[1].push_back(ae); // AUDR
            } else {
                out.edge_sets[2].push_back(ae); // AUDQ
            }
        }
    }

    if (static_cast<int64_t>(out.edge_sets[0].size()) != kNumAudEdges ||
        static_cast<int64_t>(out.edge_sets[1].size()) != kNumAudREdges ||
        static_cast<int64_t>(out.edge_sets[2].size()) != kNumAudQEdges) {
        die("unexpected AUD/AUDR/AUDQ edge counts");
    }
    return out;
}

struct BootWeights {
    std::array<std::array<double, kClipsPerHalf>, kNumBoot> wa{};
    std::array<std::array<double, kClipsPerHalf>, kNumBoot> wb{};
    std::array<int32_t, kHalfSamples> clip_of{};
};

inline BootWeights precompute_boot_weights() {
    BootWeights bw;
    for (int64_t t = 0; t < kHalfSamples; ++t) {
        int64_t run_in_half = t / (kNumReps * kPhasesPerRun); // 0..2
        int64_t phase = t % kPhasesPerRun;                    // 0..134
        bw.clip_of[static_cast<size_t>(t)] =
            static_cast<int32_t>(run_in_half * kClipsPerRun + (phase / kClipLen));
    }
    for (int64_t b = 0; b < kNumBoot; ++b) {
        bw.wa[static_cast<size_t>(b)].fill(0.0);
        bw.wb[static_cast<size_t>(b)].fill(0.0);
        for (int64_t c = 0; c < kClipsPerHalf; ++c) {
            int64_t ia = fp_below(kBootSeed, (2 * b + 0) * kClipsPerHalf + c, kClipsPerHalf);
            int64_t ib = fp_below(kBootSeed, (2 * b + 1) * kClipsPerHalf + c, kClipsPerHalf);
            bw.wa[static_cast<size_t>(b)][static_cast<size_t>(ia)] += 1.0;
            bw.wb[static_cast<size_t>(b)][static_cast<size_t>(ib)] += 1.0;
        }
    }
    return bw;
}

// Section 5: H1..H9 computed from an array of 32 estimator I_diff values
inline void compute_h_contrasts(const std::array<double, kNumEstimators>& id,
                                std::array<double, kNumContrasts>& h_out) {
    const double mean_ln = 0.2 * (id[kEstLN1] + id[kEstLN2] + id[kEstLN3] +
                                  id[kEstLN4] + id[kEstLN5]);
    const double mean_ltn = 0.2 * (id[kEstLTN1] + id[kEstLTN2] + id[kEstLTN3] +
                                   id[kEstLTN4] + id[kEstLTN5]);
    const double mean_n = 0.2 * (id[kEstN1] + id[kEstN2] + id[kEstN3] +
                                 id[kEstN4] + id[kEstN5]);
    const double mean_no = 0.2 * (id[kEstNo1] + id[kEstNo2] + id[kEstNo3] +
                                  id[kEstNo4] + id[kEstNo5]);
    const double mean_na = 0.2 * (id[kEstNa1] + id[kEstNa2] + id[kEstNa3] +
                                  id[kEstNa4] + id[kEstNa5]);

    h_out[0] = id[kEstL] - id[kEstE0];    // H1 = L - E0
    h_out[1] = id[kEstL] - mean_ln;       // H2 = L - mean(LN)
    h_out[2] = id[kEstET] - id[kEstL];    // H3 = ET - L
    h_out[3] = id[kEstLT] - id[kEstL];    // H4 = LT - L
    h_out[4] = id[kEstLT] - mean_ltn;     // H5 = LT - mean(LTN)
    h_out[5] = id[kEstET] - mean_n;       // H6 = ET - mean(N) (= G3 of Q4)
    h_out[6] = id[kEstETo] - mean_no;     // H7 = ETo - mean(No)
    h_out[7] = id[kEstETa] - mean_na;     // H8 = ETa - mean(Na)
    h_out[8] = id[kEstL1] - id[kEstE0];   // H9 = L1 - E0
}

inline std::array<bool, kNumContrasts> compute_h_validity(
    const std::array<bool, kNumEstimators>& vld) {
    const bool ok_ln = vld[kEstLN1] && vld[kEstLN2] && vld[kEstLN3] && vld[kEstLN4] && vld[kEstLN5];
    const bool ok_ltn = vld[kEstLTN1] && vld[kEstLTN2] && vld[kEstLTN3] && vld[kEstLTN4] && vld[kEstLTN5];
    const bool ok_n = vld[kEstN1] && vld[kEstN2] && vld[kEstN3] && vld[kEstN4] && vld[kEstN5];
    const bool ok_no = vld[kEstNo1] && vld[kEstNo2] && vld[kEstNo3] && vld[kEstNo4] && vld[kEstNo5];
    const bool ok_na = vld[kEstNa1] && vld[kEstNa2] && vld[kEstNa3] && vld[kEstNa4] && vld[kEstNa5];

    return {
        vld[kEstL] && vld[kEstE0],
        vld[kEstL] && ok_ln,
        vld[kEstET] && vld[kEstL],
        vld[kEstLT] && vld[kEstL],
        vld[kEstLT] && ok_ltn,
        vld[kEstET] && ok_n,
        vld[kEstETo] && ok_no,
        vld[kEstETa] && ok_na,
        vld[kEstL1] && vld[kEstE0]
    };
}

struct VariantResult {
    std::string name;
    int64_t n_subj = 5;
    bool has_se = false;

    std::array<std::array<EdgeSetMetrics, kNumEstimators>, kNumEdgeSets> metrics{};
    std::array<std::array<double, kNumContrasts>, kNumEdgeSets> contrasts{};
    double d6 = 0.0; // H6(AUDR) - H6(AUDQ)
    double d7 = 0.0; // H7(AUDR) - H7(AUDQ)

    std::array<std::array<bool, kNumEstimators>, kNumEdgeSets> est_se_valid{};
    std::array<std::array<double, kNumEstimators>, kNumEdgeSets> est_se{};
    std::array<std::array<bool, kNumContrasts>, kNumEdgeSets> h_se_valid{};
    std::array<std::array<double, kNumContrasts>, kNumEdgeSets> h_se{};
    bool d6_se_valid = false;
    double d6_se = 0.0;
    bool d7_se_valid = false;
    double d7_se = 0.0;
};

inline double compute_sd_ddof1(const std::array<double, kNumBoot>& vals) {
    double sum = 0.0;
    for (int64_t b = 0; b < kNumBoot; ++b) sum += vals[static_cast<size_t>(b)];
    const double mu = sum / static_cast<double>(kNumBoot);
    double ss = 0.0;
    for (int64_t b = 0; b < kNumBoot; ++b) {
        double d = vals[static_cast<size_t>(b)] - mu;
        ss += d * d;
    }
    return std::sqrt(ss / static_cast<double>(kNumBoot - 1));
}

inline VariantResult run_variant(
    std::string_view vname,
    int64_t n_subj,
    bool compute_se,
    const std::vector<double>& y_data,
    const std::vector<double>& x_pred,
    const std::array<LoudnessRunRegressors, kNumRuns>& loud,
    const AtlasInfo& atlas,
    const ResponsivenessAndSets& rsets,
    const BootWeights& bw,
    int n_threads) {
    VariantResult vr;
    vr.name = std::string(vname);
    vr.n_subj = n_subj;
    vr.has_se = compute_se;

    const size_t half_stack_sz = static_cast<size_t>(n_subj * kNumParcels * kHalfSamples);
    std::array<std::vector<double>, kNumEstimators> res_a;
    std::array<std::vector<double>, kNumEstimators> res_b;
    std::array<std::vector<double>, kNumEstimators> fc_a;
    std::array<std::vector<double>, kNumEstimators> fc_b;

    for (int e = 0; e < kNumEstimators; ++e) {
        res_a[static_cast<size_t>(e)].assign(half_stack_sz, 0.0);
        res_b[static_cast<size_t>(e)].assign(half_stack_sz, 0.0);
        fc_a[static_cast<size_t>(e)].assign(static_cast<size_t>(n_subj * kNumAudEdges), 0.0);
        fc_b[static_cast<size_t>(e)].assign(static_cast<size_t>(n_subj * kNumAudEdges), 0.0);
    }

    // Pre-tile loudness half-vectors [shift k = 0..5][half = A/B][1620] for x_g and x_d
    std::array<std::array<double, kHalfSamples>, kNumRuns> loud_ga{}, loud_gb{};
    std::array<std::array<double, kHalfSamples>, kNumRuns> loud_da{}, loud_db{};
    for (int k = 0; k < kNumRuns; ++k) {
        for (int64_t rh = 0; rh < kRunsPerHalf; ++rh) {
            const int64_t src_a = shifted_run_0based(rh, k);
            const int64_t src_b = shifted_run_0based(rh + 3, k);
            for (int64_t rep = 0; rep < kNumReps; ++rep) {
                const int64_t base_t = (rh * kNumReps + rep) * kPhasesPerRun;
                for (int64_t tau = 0; tau < kPhasesPerRun; ++tau) {
                    const size_t idx = static_cast<size_t>(base_t + tau);
                    loud_ga[static_cast<size_t>(k)][idx] =
                        loud[static_cast<size_t>(src_a)].x_g[static_cast<size_t>(tau)];
                    loud_gb[static_cast<size_t>(k)][idx] =
                        loud[static_cast<size_t>(src_b)].x_g[static_cast<size_t>(tau)];
                    loud_da[static_cast<size_t>(k)][idx] =
                        loud[static_cast<size_t>(src_a)].x_d[static_cast<size_t>(tau)];
                    loud_db[static_cast<size_t>(k)][idx] =
                        loud[static_cast<size_t>(src_b)].x_d[static_cast<size_t>(tau)];
                }
            }
        }
    }

    // Parallelize residual + 985-edge FC generation across subjects (deterministic per subject)
    auto compute_subject = [&](int64_t s) {
        const size_t s_off = static_cast<size_t>(s * kNumParcels * kHalfSamples);

        // E0: y unchanged
        double* ya_s = res_a[kEstE0].data() + s_off;
        double* yb_s = res_b[kEstE0].data() + s_off;
        for (int64_t p = 0; p < kNumParcels; ++p) {
            for (int64_t rh = 0; rh < kRunsPerHalf; ++rh) {
                for (int64_t rep = 0; rep < kNumReps; ++rep) {
                    const int64_t base_t = (rh * kNumReps + rep) * kPhasesPerRun;
                    for (int64_t tau = 0; tau < kPhasesPerRun; ++tau) {
                        ya_s[p * kHalfSamples + base_t + tau] =
                            y_data[y_idx(s, p, rh, rep, tau)];
                        yb_s[p * kHalfSamples + base_t + tau] =
                            y_data[y_idx(s, p, rh + 3, rep, tau)];
                    }
                }
            }
        }

        // Pre-tile TRIBE prediction T for shifts k = 0..5 for subject s: [6][200 * 1620]
        // Amendment 1 item 1: mask = target subject s and target run R!
        std::array<std::vector<double>, kNumRuns> ta_shift;
        std::array<std::vector<double>, kNumRuns> tb_shift;
        for (int k = 0; k < kNumRuns; ++k) {
            auto& ta = ta_shift[static_cast<size_t>(k)];
            auto& tb = tb_shift[static_cast<size_t>(k)];
            ta.resize(static_cast<size_t>(kNumParcels * kHalfSamples));
            tb.resize(static_cast<size_t>(kNumParcels * kHalfSamples));
            for (int64_t p = 0; p < kNumParcels; ++p) {
                for (int64_t rh = 0; rh < kRunsPerHalf; ++rh) {
                    const int64_t r_a = rh;
                    const int64_t r_b = rh + 3;
                    const int64_t src_a = shifted_run_0based(r_a, k);
                    const int64_t src_b = shifted_run_0based(r_b, k);
                    for (int64_t rep = 0; rep < kNumReps; ++rep) {
                        const int64_t base_t = (rh * kNumReps + rep) * kPhasesPerRun;
                        for (int64_t tau = 0; tau < kPhasesPerRun; ++tau) {
                            ta[static_cast<size_t>(p * kHalfSamples + base_t + tau)] =
                                x_pred[xpred_idx(s, r_a, src_a, p, tau)];
                            tb[static_cast<size_t>(p * kHalfSamples + base_t + tau)] =
                                x_pred[xpred_idx(s, r_b, src_b, p, tau)];
                        }
                    }
                }
            }
        }

        // ET (k=0) and N1..N5 (k=1..5)
        for (int k = 0; k <= 5; ++k) {
            const int est = (k == 0) ? kEstET : (kEstN1 + (k - 1));
            const std::string_view tname = (k == 0) ? "T" : "T_shift";
            const std::string_view names[1] = {tname};
            double* dst_a = res_a[static_cast<size_t>(est)].data() + s_off;
            double* dst_b = res_b[static_cast<size_t>(est)].data() + s_off;
            for (int64_t p = 0; p < kNumParcels; ++p) {
                const size_t off = static_cast<size_t>(p * kHalfSamples);
                const double* xa_ptrs[1] = {ta_shift[static_cast<size_t>(k)].data() + off};
                const double* xb_ptrs[1] = {tb_shift[static_cast<size_t>(k)].data() + off};
                crossfit_residual_multi_1d(ya_s + off, xa_ptrs, yb_s + off, xb_ptrs,
                                           names, 1, kHalfSamples, dst_a + off, dst_b + off,
                                           kEstimatorNames[static_cast<size_t>(est)]);
            }
        }

        // L1: x_g alone
        {
            const std::string_view names[1] = {"x_g"};
            const double* xa_ptrs[1] = {loud_ga[0].data()};
            const double* xb_ptrs[1] = {loud_gb[0].data()};
            double* dst_a = res_a[kEstL1].data() + s_off;
            double* dst_b = res_b[kEstL1].data() + s_off;
            for (int64_t p = 0; p < kNumParcels; ++p) {
                const size_t off = static_cast<size_t>(p * kHalfSamples);
                crossfit_residual_multi_1d(ya_s + off, xa_ptrs, yb_s + off, xb_ptrs,
                                           names, 1, kHalfSamples, dst_a + off, dst_b + off,
                                           "L1");
            }
        }

        // L (k=0) and LN1..LN5 (k=1..5): x_g and x_d (both from own run for L, shifted run for LNk)
        for (int k = 0; k <= 5; ++k) {
            const int est = (k == 0) ? kEstL : (kEstLN1 + (k - 1));
            const std::string_view names[2] = {
                (k == 0) ? "x_g" : "x_g_shift",
                (k == 0) ? "x_d" : "x_d_shift"
            };
            const double* xa_ptrs[2] = {
                loud_ga[static_cast<size_t>(k)].data(),
                loud_da[static_cast<size_t>(k)].data()
            };
            const double* xb_ptrs[2] = {
                loud_gb[static_cast<size_t>(k)].data(),
                loud_db[static_cast<size_t>(k)].data()
            };
            double* dst_a = res_a[static_cast<size_t>(est)].data() + s_off;
            double* dst_b = res_b[static_cast<size_t>(est)].data() + s_off;
            for (int64_t p = 0; p < kNumParcels; ++p) {
                const size_t off = static_cast<size_t>(p * kHalfSamples);
                crossfit_residual_multi_1d(ya_s + off, xa_ptrs, yb_s + off, xb_ptrs,
                                           names, 2, kHalfSamples, dst_a + off, dst_b + off,
                                           kEstimatorNames[static_cast<size_t>(est)]);
            }
        }

        // LT (k=0) and LTN1..LTN5 (k=1..5): x_g, x_d of own run, T of own/shifted run
        for (int k = 0; k <= 5; ++k) {
            const int est = (k == 0) ? kEstLT : (kEstLTN1 + (k - 1));
            const std::string_view names[3] = {
                "x_g",
                "x_d",
                (k == 0) ? "T" : "T_shift"
            };
            double* dst_a = res_a[static_cast<size_t>(est)].data() + s_off;
            double* dst_b = res_b[static_cast<size_t>(est)].data() + s_off;
            for (int64_t p = 0; p < kNumParcels; ++p) {
                const size_t off = static_cast<size_t>(p * kHalfSamples);
                const double* xa_ptrs[3] = {
                    loud_ga[0].data(),
                    loud_da[0].data(),
                    ta_shift[static_cast<size_t>(k)].data() + off
                };
                const double* xb_ptrs[3] = {
                    loud_gb[0].data(),
                    loud_db[0].data(),
                    tb_shift[static_cast<size_t>(k)].data() + off
                };
                crossfit_residual_multi_1d(ya_s + off, xa_ptrs, yb_s + off, xb_ptrs,
                                           names, 3, kHalfSamples, dst_a + off, dst_b + off,
                                           kEstimatorNames[static_cast<size_t>(est)]);
            }
        }

        // ETo (k=0) and No1..No5 (k=1..5): T removed only in 195 non-AUD parcels; 5 AUD keep y unchanged
        for (int k = 0; k <= 5; ++k) {
            const int est = (k == 0) ? kEstETo : (kEstNo1 + (k - 1));
            apply_one_sided_removal_200(
                ya_s, ta_shift[static_cast<size_t>(k)].data(),
                yb_s, tb_shift[static_cast<size_t>(k)].data(),
                atlas.non_aud_mask,
                (k == 0) ? "T" : "T_shift",
                res_a[static_cast<size_t>(est)].data() + s_off,
                res_b[static_cast<size_t>(est)].data() + s_off,
                kEstimatorNames[static_cast<size_t>(est)]);
        }

        // ETa (k=0) and Na1..Na5 (k=1..5): T removed only in 5 AUD parcels; 195 non-AUD keep y unchanged
        for (int k = 0; k <= 5; ++k) {
            const int est = (k == 0) ? kEstETa : (kEstNa1 + (k - 1));
            apply_one_sided_removal_200(
                ya_s, ta_shift[static_cast<size_t>(k)].data(),
                yb_s, tb_shift[static_cast<size_t>(k)].data(),
                atlas.aud_mask,
                (k == 0) ? "T" : "T_shift",
                res_a[static_cast<size_t>(est)].data() + s_off,
                res_b[static_cast<size_t>(est)].data() + s_off,
                kEstimatorNames[static_cast<size_t>(est)]);
        }

        // Compute 985-edge AUD FC for all 32 estimators for subject s
        for (int est = 0; est < kNumEstimators; ++est) {
            compute_fc_aud_985(res_a[static_cast<size_t>(est)].data() + s_off,
                               atlas.aud_edge_pairs,
                               fc_a[static_cast<size_t>(est)].data() + s * kNumAudEdges);
            compute_fc_aud_985(res_b[static_cast<size_t>(est)].data() + s_off,
                               atlas.aud_edge_pairs,
                               fc_b[static_cast<size_t>(est)].data() + s * kNumAudEdges);
        }
    };

    {
        int next_s = 0;
        std::mutex mtx;
        auto worker = [&]() {
            while (true) {
                int s = -1;
                {
                    std::lock_guard<std::mutex> lk(mtx);
                    if (next_s < n_subj) s = next_s++;
                }
                if (s < 0) break;
                compute_subject(s);
            }
        };
        const int nw = std::min<int>(n_threads, static_cast<int>(n_subj));
        std::vector<std::thread> pool;
        for (int t = 0; t < nw; ++t) pool.emplace_back(worker);
        for (auto& th : pool) th.join();
    }

    // Evaluate point estimates across AUD, AUDR, AUDQ and contrasts H1..H9, D6, D7
    {
        std::vector<double> sub_a, sub_b, za, zb;
        for (int es = 0; es < kNumEdgeSets; ++es) {
            std::array<double, kNumEstimators> idiffs{};
            for (int est = 0; est < kNumEstimators; ++est) {
                if (!evaluate_edge_set(fc_a[static_cast<size_t>(est)].data(),
                                       fc_b[static_cast<size_t>(est)].data(),
                                       n_subj, kNumAudEdges,
                                       rsets.edge_sets[static_cast<size_t>(es)],
                                       true,
                                       vr.metrics[static_cast<size_t>(es)][static_cast<size_t>(est)],
                                       sub_a, sub_b, za, zb)) {
                    refuse("constant FC pattern across edge set " +
                           std::string(kEdgeSetNames[static_cast<size_t>(es)]) +
                           " for estimator " +
                           std::string(kEstimatorNames[static_cast<size_t>(est)]));
                }
                idiffs[static_cast<size_t>(est)] =
                    vr.metrics[static_cast<size_t>(es)][static_cast<size_t>(est)].idiff;
            }
            compute_h_contrasts(idiffs, vr.contrasts[static_cast<size_t>(es)]);
        }
        // D6 = H6(AUDR) - H6(AUDQ); D7 = H7(AUDR) - H7(AUDQ)
        vr.d6 = vr.contrasts[1][5] - vr.contrasts[2][5];
        vr.d7 = vr.contrasts[1][6] - vr.contrasts[2][6];
    }

    // Clip bootstrap (1,000 replicates, seed 20261220, ddof 1) for P5 and P4
    if (compute_se) {
        std::array<std::vector<double>, kNumEstimators> mom_a;
        std::array<std::vector<double>, kNumEstimators> mom_b;
        {
            int next_est = 0;
            std::mutex mtx;
            auto mom_worker = [&]() {
                while (true) {
                    int e = -1;
                    {
                        std::lock_guard<std::mutex> lk(mtx);
                        if (next_est < kNumEstimators) e = next_est++;
                    }
                    if (e < 0) break;
                    compute_clip_moments_aud_half(
                        res_a[static_cast<size_t>(e)].data(),
                        n_subj, bw.clip_of, atlas.aud_edge_pairs,
                        mom_a[static_cast<size_t>(e)]);
                    compute_clip_moments_aud_half(
                        res_b[static_cast<size_t>(e)].data(),
                        n_subj, bw.clip_of, atlas.aud_edge_pairs,
                        mom_b[static_cast<size_t>(e)]);
                }
            };
            const int nw = std::min<int>(n_threads, kNumEstimators);
            std::vector<std::thread> pool;
            for (int t = 0; t < nw; ++t) pool.emplace_back(mom_worker);
            for (auto& th : pool) th.join();
        }

        std::vector<double> boot_idiff(
            static_cast<size_t>(kNumEdgeSets * kNumEstimators * kNumBoot), 0.0);
        std::vector<uint8_t> boot_ok(
            static_cast<size_t>(kNumEdgeSets * kNumEstimators * kNumBoot), 0);
        auto b_idx = [](int es, int est, int b) -> size_t {
            return static_cast<size_t>((es * kNumEstimators + est) * kNumBoot + b);
        };

        {
            int next_b = 0;
            std::mutex mtx;
            auto boot_worker = [&]() {
                std::vector<double> acc, fa, fb, sub_a, sub_b, za, zb;
                EdgeSetMetrics tmp_m{};
                while (true) {
                    int b_start = -1, b_end = -1;
                    {
                        std::lock_guard<std::mutex> lk(mtx);
                        if (next_b < kNumBoot) {
                            b_start = next_b;
                            b_end = std::min<int>(kNumBoot, next_b + 8);
                            next_b = b_end;
                        }
                    }
                    if (b_start < 0) break;
                    for (int b = b_start; b < b_end; ++b) {
                        const auto& wa = bw.wa[static_cast<size_t>(b)];
                        const auto& wb = bw.wb[static_cast<size_t>(b)];
                        for (int est = 0; est < kNumEstimators; ++est) {
                            bool fc_ok =
                                fc_from_moments_aud_half(
                                    mom_a[static_cast<size_t>(est)], n_subj, wa,
                                    atlas.aud_edge_pairs, acc, fa) &&
                                fc_from_moments_aud_half(
                                    mom_b[static_cast<size_t>(est)], n_subj, wb,
                                    atlas.aud_edge_pairs, acc, fb);
                            for (int es = 0; es < kNumEdgeSets; ++es) {
                                if (!fc_ok) {
                                    boot_ok[b_idx(es, est, b)] = 0;
                                    continue;
                                }
                                bool e_ok = evaluate_edge_set(
                                    fa.data(), fb.data(), n_subj, kNumAudEdges,
                                    rsets.edge_sets[static_cast<size_t>(es)],
                                    false, tmp_m, sub_a, sub_b, za, zb);
                                boot_ok[b_idx(es, est, b)] = e_ok ? 1 : 0;
                                boot_idiff[b_idx(es, est, b)] = tmp_m.idiff;
                            }
                        }
                    }
                }
            };
            std::vector<std::thread> pool;
            for (int t = 0; t < n_threads; ++t) pool.emplace_back(boot_worker);
            for (auto& th : pool) th.join();
        }

        std::array<std::array<std::array<double, kNumBoot>, kNumContrasts>, kNumEdgeSets> h_reps{};

        for (int es = 0; es < kNumEdgeSets; ++es) {
            for (int est = 0; est < kNumEstimators; ++est) {
                bool all_ok = true;
                std::array<double, kNumBoot> vals{};
                for (int b = 0; b < kNumBoot; ++b) {
                    if (!boot_ok[b_idx(es, est, b)]) {
                        all_ok = false;
                        break;
                    }
                    vals[static_cast<size_t>(b)] = boot_idiff[b_idx(es, est, b)];
                }
                vr.est_se_valid[static_cast<size_t>(es)][static_cast<size_t>(est)] = all_ok;
                if (all_ok) {
                    vr.est_se[static_cast<size_t>(es)][static_cast<size_t>(est)] =
                        compute_sd_ddof1(vals);
                }
            }

            vr.h_se_valid[static_cast<size_t>(es)] =
                compute_h_validity(vr.est_se_valid[static_cast<size_t>(es)]);

            for (int b = 0; b < kNumBoot; ++b) {
                std::array<double, kNumEstimators> id_b{};
                for (int est = 0; est < kNumEstimators; ++est) {
                    id_b[static_cast<size_t>(est)] = boot_idiff[b_idx(es, est, b)];
                }
                std::array<double, kNumContrasts> hb{};
                compute_h_contrasts(id_b, hb);
                for (int hi = 0; hi < kNumContrasts; ++hi) {
                    h_reps[static_cast<size_t>(es)][static_cast<size_t>(hi)][static_cast<size_t>(b)] =
                        hb[static_cast<size_t>(hi)];
                }
            }

            for (int hi = 0; hi < kNumContrasts; ++hi) {
                if (vr.h_se_valid[static_cast<size_t>(es)][static_cast<size_t>(hi)]) {
                    vr.h_se[static_cast<size_t>(es)][static_cast<size_t>(hi)] =
                        compute_sd_ddof1(h_reps[static_cast<size_t>(es)][static_cast<size_t>(hi)]);
                }
            }
        }

        // D6.se and D7.se across replicates b = 0..999
        vr.d6_se_valid = vr.h_se_valid[1][5] && vr.h_se_valid[2][5];
        if (vr.d6_se_valid) {
            std::array<double, kNumBoot> d6_rep{};
            for (int b = 0; b < kNumBoot; ++b) {
                const size_t bi = static_cast<size_t>(b);
                d6_rep[bi] = h_reps[1][5][bi] - h_reps[2][5][bi];
            }
            vr.d6_se = compute_sd_ddof1(d6_rep);
        }

        vr.d7_se_valid = vr.h_se_valid[1][6] && vr.h_se_valid[2][6];
        if (vr.d7_se_valid) {
            std::array<double, kNumBoot> d7_rep{};
            for (int b = 0; b < kNumBoot; ++b) {
                const size_t bi = static_cast<size_t>(b);
                d7_rep[bi] = h_reps[1][6][bi] - h_reps[2][6][bi];
            }
            vr.d7_se = compute_sd_ddof1(d7_rep);
        }
    }

    // Section 6 internal check: verify E0, ET, N1..N5 and H6 (= G3) on AUD agree with
    // the verbatim Q4 single-regressor crossfit_residual rule (including SEs).
    {
        constexpr int kQ4OverlapEsts = 7; // E0, ET, N1..N5
        std::array<std::vector<double>, kQ4OverlapEsts> q4_ra, q4_rb, q4_fa, q4_fb;
        for (int e = 0; e < kQ4OverlapEsts; ++e) {
            q4_ra[static_cast<size_t>(e)].assign(half_stack_sz, 0.0);
            q4_rb[static_cast<size_t>(e)].assign(half_stack_sz, 0.0);
            q4_fa[static_cast<size_t>(e)].assign(static_cast<size_t>(n_subj * kNumAudEdges), 0.0);
            q4_fb[static_cast<size_t>(e)].assign(static_cast<size_t>(n_subj * kNumAudEdges), 0.0);
        }

        for (int64_t s = 0; s < n_subj; ++s) {
            const size_t s_off = static_cast<size_t>(s * kNumParcels * kHalfSamples);
            const double* ya_s = res_a[kEstE0].data() + s_off;
            const double* yb_s = res_b[kEstE0].data() + s_off;
            std::memcpy(q4_ra[0].data() + s_off, ya_s,
                        static_cast<size_t>(kNumParcels * kHalfSamples) * sizeof(double));
            std::memcpy(q4_rb[0].data() + s_off, yb_s,
                        static_cast<size_t>(kNumParcels * kHalfSamples) * sizeof(double));

            std::vector<double> xa(static_cast<size_t>(kNumParcels * kHalfSamples));
            std::vector<double> xb(static_cast<size_t>(kNumParcels * kHalfSamples));
            for (int k = 0; k <= 5; ++k) {
                const int e = (k == 0) ? 1 : (2 + (k - 1));
                for (int64_t p = 0; p < kNumParcels; ++p) {
                    for (int64_t rh = 0; rh < kRunsPerHalf; ++rh) {
                        const int64_t r_a = rh;
                        const int64_t r_b = rh + 3;
                        const int64_t src_a = (r_a + k) % kNumRuns;
                        const int64_t src_b = (r_b + k) % kNumRuns;
                        for (int64_t rep = 0; rep < kNumReps; ++rep) {
                            const int64_t base_t = (rh * kNumReps + rep) * kPhasesPerRun;
                            for (int64_t tau = 0; tau < kPhasesPerRun; ++tau) {
                                xa[static_cast<size_t>(p * kHalfSamples + base_t + tau)] =
                                    x_pred[xpred_idx(s, r_a, src_a, p, tau)];
                                xb[static_cast<size_t>(p * kHalfSamples + base_t + tau)] =
                                    x_pred[xpred_idx(s, r_b, src_b, p, tau)];
                            }
                        }
                    }
                }
                crossfit_residual_q4_single_200(ya_s, xa.data(), yb_s, xb.data(),
                                                q4_ra[static_cast<size_t>(e)].data() + s_off,
                                                q4_rb[static_cast<size_t>(e)].data() + s_off);
            }

            for (int e = 0; e < kQ4OverlapEsts; ++e) {
                compute_fc_aud_985(q4_ra[static_cast<size_t>(e)].data() + s_off,
                                   atlas.aud_edge_pairs,
                                   q4_fa[static_cast<size_t>(e)].data() + s * kNumAudEdges);
                compute_fc_aud_985(q4_rb[static_cast<size_t>(e)].data() + s_off,
                                   atlas.aud_edge_pairs,
                                   q4_fb[static_cast<size_t>(e)].data() + s * kNumAudEdges);
            }
        }

        auto check_close = [&](double a, double b, const std::string& what) {
            if (!(std::abs(a - b) <= 1.0e-12)) {
                die("internal Q4 equivalence check failed in " + vr.name + " AUD " + what +
                    ": q5=" + fmt_f64(a) + " vs q4=" + fmt_f64(b));
            }
        };

        std::vector<double> sub_a, sub_b, za, zb;
        std::array<EdgeSetMetrics, kQ4OverlapEsts> q4_m{};
        for (int e = 0; e < kQ4OverlapEsts; ++e) {
            if (!evaluate_edge_set(q4_fa[static_cast<size_t>(e)].data(),
                                   q4_fb[static_cast<size_t>(e)].data(),
                                   n_subj, kNumAudEdges, rsets.edge_sets[0],
                                   true, q4_m[static_cast<size_t>(e)],
                                   sub_a, sub_b, za, zb)) {
                die("internal Q4 equivalence check encountered constant FC");
            }
            const auto& m5 = vr.metrics[0][static_cast<size_t>(e)];
            const auto& m4 = q4_m[static_cast<size_t>(e)];
            const std::string ename(kEstimatorNames[static_cast<size_t>(e)]);
            check_close(m5.idiff, m4.idiff, ename + ".idiff");
            check_close(m5.iself, m4.iself, ename + ".iself");
            check_close(m5.iothers, m4.iothers, ename + ".iothers");
            check_close(m5.p, m4.p, ename + ".p");
            check_close(m5.acc, m4.acc, ename + ".acc");
            for (int64_t s = 0; s < n_subj; ++s) {
                check_close(m5.d_subj[static_cast<size_t>(s)],
                            m4.d_subj[static_cast<size_t>(s)],
                            ename + ".d." + std::to_string(s + 1));
            }
        }
        const double q4_g3 = q4_m[1].idiff -
            0.2 * (q4_m[2].idiff + q4_m[3].idiff + q4_m[4].idiff + q4_m[5].idiff + q4_m[6].idiff);
        check_close(vr.contrasts[0][5], q4_g3, "H6 vs G3");

        if (compute_se) {
            std::array<std::vector<double>, kQ4OverlapEsts> q4_ma, q4_mb;
            for (int e = 0; e < kQ4OverlapEsts; ++e) {
                compute_clip_moments_aud_half(q4_ra[static_cast<size_t>(e)].data(),
                                              n_subj, bw.clip_of, atlas.aud_edge_pairs,
                                              q4_ma[static_cast<size_t>(e)]);
                compute_clip_moments_aud_half(q4_rb[static_cast<size_t>(e)].data(),
                                              n_subj, bw.clip_of, atlas.aud_edge_pairs,
                                              q4_mb[static_cast<size_t>(e)]);
            }
            std::array<std::array<double, kNumBoot>, kQ4OverlapEsts> q4_bd{};
            std::array<bool, kQ4OverlapEsts> q4_ok;
            q4_ok.fill(true);
            std::vector<double> acc, fa, fb;
            EdgeSetMetrics tm{};
            for (int b = 0; b < kNumBoot; ++b) {
                const auto& wa = bw.wa[static_cast<size_t>(b)];
                const auto& wb = bw.wb[static_cast<size_t>(b)];
                for (int e = 0; e < kQ4OverlapEsts; ++e) {
                    bool ok =
                        fc_from_moments_aud_half(q4_ma[static_cast<size_t>(e)], n_subj, wa,
                                                 atlas.aud_edge_pairs, acc, fa) &&
                        fc_from_moments_aud_half(q4_mb[static_cast<size_t>(e)], n_subj, wb,
                                                 atlas.aud_edge_pairs, acc, fb) &&
                        evaluate_edge_set(fa.data(), fb.data(), n_subj, kNumAudEdges,
                                          rsets.edge_sets[0], false, tm, sub_a, sub_b, za, zb);
                    if (!ok) q4_ok[static_cast<size_t>(e)] = false;
                    q4_bd[static_cast<size_t>(e)][static_cast<size_t>(b)] = tm.idiff;
                }
            }
            for (int e = 0; e < kQ4OverlapEsts; ++e) {
                if (vr.est_se_valid[0][static_cast<size_t>(e)] != q4_ok[static_cast<size_t>(e)]) {
                    die("internal Q4 equivalence SE validity mismatch");
                }
                if (q4_ok[static_cast<size_t>(e)]) {
                    check_close(vr.est_se[0][static_cast<size_t>(e)],
                                compute_sd_ddof1(q4_bd[static_cast<size_t>(e)]),
                                std::string(kEstimatorNames[static_cast<size_t>(e)]) + ".se");
                }
            }
            bool g3_ok = q4_ok[1] && q4_ok[2] && q4_ok[3] && q4_ok[4] && q4_ok[5] && q4_ok[6];
            if (vr.h_se_valid[0][5] != g3_ok) {
                die("internal Q4 equivalence H6.se validity mismatch");
            }
            if (g3_ok) {
                std::array<double, kNumBoot> g3_rep{};
                for (int b = 0; b < kNumBoot; ++b) {
                    const size_t bi = static_cast<size_t>(b);
                    g3_rep[bi] = q4_bd[1][bi] -
                        0.2 * (q4_bd[2][bi] + q4_bd[3][bi] + q4_bd[4][bi] +
                               q4_bd[5][bi] + q4_bd[6][bi]);
                }
                check_close(vr.h_se[0][5], compute_sd_ddof1(g3_rep), "H6.se vs G3.se");
            }
        }
    }

    return vr;
}

} // namespace q5

#ifndef Q5_LIBRARY_ONLY
int main(int argc, char** argv) {
    using namespace q5;

    if (argc != 3) {
        std::fprintf(stderr, "Usage: %s <BASE> <out.tsv>\n", argv[0]);
        return 1;
    }
    const fs::path root(argv[1]);
    const fs::path out_tsv(argv[2]);
    const int n_threads = get_thread_budget();

    std::printf("[q5_cpp] BASE=%s out_tsv=%s threads=%d\n",
                root.string().c_str(), out_tsv.string().c_str(), n_threads);

    // 1. Load atlases and build the 985 AUD edge pairs
    const AtlasInfo atlas = load_atlas(root);
    std::printf("[q5_cpp] loaded 200 Schaefer parcels and %zu AUD edges\n",
                atlas.aud_edge_pairs.size());

    // 2. Load 6 TRIBE prediction files: BASE/a3-q1/preds/true-run-0{1..6}.f32
    const fs::path preds_dir = root / "a3-q1/preds";
    std::array<std::vector<double>, kNumRuns> pred_true;
    for (int64_t r = 0; r < kNumRuns; ++r) {
        char fname[64];
        std::snprintf(fname, sizeof(fname), "true-run-0%lld.f32", static_cast<long long>(r + 1));
        pred_true[static_cast<size_t>(r)] = load_prediction_f32(preds_dir / fname);
    }

    // 3. Load and convolve 6 loudness files: BASE/a3-q1/loud/run-0{1..6}.txt
    const fs::path loud_dir = root / "a3-q1/loud";
    std::array<LoudnessRunRegressors, kNumRuns> loud_runs{};
    for (int64_t r = 0; r < kNumRuns; ++r) {
        char fname[64];
        std::snprintf(fname, sizeof(fname), "run-0%lld.txt", static_cast<long long>(r + 1));
        loud_runs[static_cast<size_t>(r)] = load_loudness_run(loud_dir / fname);
    }
    std::printf("[q5_cpp] loaded 6 TRIBE prediction files and 6 loudness files\n");

    // 4. Precompute clip bootstrap weights (seed 20261220, B = 1000)
    const BootWeights boot_weights = precompute_boot_weights();

    // 5. Load, validate, clean (DT and NR), align, and aggregate all 30 (subject, run) pairs
    //    before opening or writing out.tsv.
    const size_t y_total_len =
        static_cast<size_t>(kMaxSubjects * kNumParcels * kNumRuns * kNumReps * kPhasesPerRun);
    const size_t xpred_total_len =
        static_cast<size_t>(kMaxSubjects * kNumRuns * kNumRuns * kNumParcels * kPhasesPerRun);

    std::vector<double> y_dt(y_total_len, 0.0);
    std::vector<double> y_nr(y_total_len, 0.0);
    std::vector<double> x_pred(xpred_total_len, 0.0);
    std::array<std::string, kMaxSubjects * kNumRuns> run_logs;

    auto process_subject_run = [&](int64_t s, int64_t r) {
        char sub_tag[32], run_tag[32];
        std::snprintf(sub_tag, sizeof(sub_tag), "sub-00%lld", static_cast<long long>(s + 1));
        std::snprintf(run_tag, sizeof(run_tag), "run-0%lld", static_cast<long long>(r + 1));
        const fs::path func_dir = root / "derivatives/fmriprep-25.2.8" / sub_tag / "func";

        const std::string pfx_l =
            std::string(sub_tag) + "_task-Test_" + run_tag + "_hemi-L_space-fsaverage5_bold";
        const std::string pfx_r =
            std::string(sub_tag) + "_task-Test_" + run_tag + "_hemi-R_space-fsaverage5_bold";
        const std::string cfname =
            std::string(sub_tag) + "_task-Test_" + run_tag + "_desc-confounds_timeseries.tsv";

        const fs::path gii_l = func_dir / (pfx_l + ".func.gii");
        const fs::path json_l = func_dir / (pfx_l + ".json");
        const fs::path gii_r = func_dir / (pfx_r + ".func.gii");
        const fs::path json_r = func_dir / (pfx_r + ".json");
        const fs::path conf_tsv = func_dir / cfname;

        const SurfaceTiming tim_l = parse_sidecar_timing(json_l);
        const SurfaceTiming tim_r = parse_sidecar_timing(json_r);

        std::vector<double> raw_vol(static_cast<size_t>(kTotalVertices * kNumVolumes));
        parse_gifti_func_into(gii_l, raw_vol.data(), 0);
        parse_gifti_func_into(gii_r, raw_vol.data(), kHemiVertices);

        const auto conf14 = load_confounds_14(conf_tsv);
        const auto nr_basis = build_nr_orthonormal_basis(conf14);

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
            act.reserve(atlas.parcels[static_cast<size_t>(p)].vertices.size());
            for (int32_t v : atlas.parcels[static_cast<size_t>(p)].vertices) {
                if (!is_const[static_cast<size_t>(v)]) act.push_back(v);
            }
            if (act.empty()) {
                refuse("parcel " + atlas.parcels[static_cast<size_t>(p)].name +
                       " left with no non-constant vertex in " +
                       std::string(sub_tag) + " " + std::string(run_tag));
            }
        }

        std::vector<double> vol_dt(static_cast<size_t>(kTotalVertices * kNumVolumes), 0.0);
        std::vector<double> vol_nr(static_cast<size_t>(kTotalVertices * kNumVolumes), 0.0);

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

            // DT
            {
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
                           " has zero detrend/NR residual variance although raw data vary");
                }
                for (int64_t t = 0; t < kNumVolumes; ++t) {
                    dst[t] = (dst[t] - rmean) / sd;
                }
            }

            // NR
            {
                double* dst = vol_nr.data() + v * kNumVolumes;
                for (int64_t t = 0; t < kNumVolumes; ++t) dst[t] = src[t] - mu;
                for (int pass = 0; pass < 2; ++pass) {
                    for (const auto& q : nr_basis) {
                        double dot = 0.0;
                        for (int64_t t = 0; t < kNumVolumes; ++t) {
                            dot += q[static_cast<size_t>(t)] * dst[t];
                        }
                        for (int64_t t = 0; t < kNumVolumes; ++t) {
                            dst[t] -= dot * q[static_cast<size_t>(t)];
                        }
                    }
                }
                double rsum = 0.0;
                for (int64_t t = 0; t < kNumVolumes; ++t) rsum += dst[t];
                const double rmean = rsum / nt;
                double ss = 0.0;
                for (int64_t t = 0; t < kNumVolumes; ++t) {
                    double d = dst[t] - rmean;
                    ss += d * d;
                }
                const double sd_nr = std::sqrt(ss / (nt - 1.0));
                if (!(sd_nr > 1.0e-12 * peak)) {
                    const fs::path& bad_gii = (v < kHemiVertices) ? gii_l : gii_r;
                    refuse("vertex " + std::to_string(v) + " in " + bad_gii.string() +
                           " has zero NR residual variance although raw data vary");
                }
                for (int64_t t = 0; t < kNumVolumes; ++t) {
                    dst[t] = (dst[t] - rmean) / sd_nr;
                }
            }
        }

        std::vector<double> aligned(static_cast<size_t>(kTotalVertices * kAlignedSamples));
        auto resample_and_store_parcels = [&](const std::vector<double>& cleaned_vol,
                                              std::vector<double>& y_dest) {
            surface_align_585(cleaned_vol.data(), 0, kHemiVertices, kNumVolumes,
                              aligned.data(), tim_l.tr, tim_l.start, 1.0, 5.0, 15.0);
            surface_align_585(cleaned_vol.data(), kHemiVertices, kTotalVertices, kNumVolumes,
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
                        y_dest[y_idx(s, p, r, rep, tau)] = rep_src[tau] - mu;
                    }
                }
            }
        };

        resample_and_store_parcels(vol_dt, y_dt);
        resample_and_store_parcels(vol_nr, y_nr);

        {
            std::array<double, kAlignedSamples> p585{};
            std::array<double, kPhasesPerRun> m135{};
            for (int64_t r_src = 0; r_src < kNumRuns; ++r_src) {
                const auto& pbuf = pred_true[static_cast<size_t>(r_src)];
                for (int64_t p = 0; p < kNumParcels; ++p) {
                    const auto& act = active_verts[static_cast<size_t>(p)];
                    const double inv_m = 1.0 / static_cast<double>(act.size());
                    p585.fill(0.0);
                    for (int32_t v : act) {
                        const double* prow =
                            pbuf.data() + static_cast<size_t>(v) * kPredSeconds + 15;
                        for (int64_t j = 0; j < kAlignedSamples; ++j) {
                            p585[static_cast<size_t>(j)] += prow[j];
                        }
                    }
                    for (int64_t j = 0; j < kAlignedSamples; ++j) {
                        p585[static_cast<size_t>(j)] *= inv_m;
                    }
                    double sum135 = 0.0;
                    for (int64_t tau = 0; tau < kPhasesPerRun; ++tau) {
                        double m = 0.25 * (p585[static_cast<size_t>(0 * kRepPeriod + tau)] +
                                           p585[static_cast<size_t>(1 * kRepPeriod + tau)] +
                                           p585[static_cast<size_t>(2 * kRepPeriod + tau)] +
                                           p585[static_cast<size_t>(3 * kRepPeriod + tau)]);
                        m135[static_cast<size_t>(tau)] = m;
                        sum135 += m;
                    }
                    const double mu135 = sum135 / static_cast<double>(kPhasesPerRun);
                    for (int64_t tau = 0; tau < kPhasesPerRun; ++tau) {
                        x_pred[xpred_idx(s, r, r_src, p, tau)] =
                            m135[static_cast<size_t>(tau)] - mu135;
                    }
                }
            }
        }

        char logbuf[256];
        std::snprintf(logbuf, sizeof(logbuf),
                      "[q5_cpp] %s %s: TR=(%.6g,%.6g) StartTime=(%.6g,%.6g) "
                      "n_const=(L:%lld,R:%lld) nr_rank=%zu",
                      sub_tag, run_tag, tim_l.tr, tim_r.tr, tim_l.start, tim_r.start,
                      static_cast<long long>(n_const_l), static_cast<long long>(n_const_r),
                      nr_basis.size());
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
                    if (next_task < kMaxSubjects * kNumRuns) task = next_task++;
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

    // 6. Compute responsiveness c_j on 195 non-AUD parcels (DT, 5 subjects) and build AUD, AUDR, AUDQ
    const ResponsivenessAndSets rsets = compute_responsiveness_and_sets(y_dt, atlas);
    std::printf("[q5_cpp] built edge sets: AUD=%zu AUDR=%zu AUDQ=%zu\n",
                rsets.edge_sets[0].size(), rsets.edge_sets[1].size(), rsets.edge_sets[2].size());

    // 7. Evaluate P5, P4, NR5 (each runs internal Q4 equivalence check on AUD)
    VariantResult res_p5 = run_variant(
        "P5", 5, true, y_dt, x_pred, loud_runs, atlas, rsets, boot_weights, n_threads);
    VariantResult res_p4 = run_variant(
        "P4", 4, true, y_dt, x_pred, loud_runs, atlas, rsets, boot_weights, n_threads);
    VariantResult res_nr5 = run_variant(
        "NR5", 5, false, y_nr, x_pred, loud_runs, atlas, rsets, boot_weights, n_threads);
    std::printf("[q5_cpp] internal Q4 equivalence checks passed for P5, P4, NR5\n");

    // 8. Emit TSV (header: variant\tregion\tquantity\tvalue; 2,615 data rows)
    std::ostringstream oss;
    oss << "variant\tregion\tquantity\tvalue\n";
    int64_t n_rows = 0;

    auto emit = [&](std::string_view var, std::string_view reg, std::string_view qty,
                    const std::string& val) {
        oss << var << '\t' << reg << '\t' << qty << '\t' << val << '\n';
        ++n_rows;
    };

    const std::array<const VariantResult*, 3> all_variants = {&res_p5, &res_p4, &res_nr5};
    for (const VariantResult* vr : all_variants) {
        for (int es = 0; es < kNumEdgeSets; ++es) {
            const std::string_view rname = kEdgeSetNames[static_cast<size_t>(es)];

            // <E>.idiff, <E>.iself, <E>.iothers, <E>.p, <E>.acc for the 32 estimators
            for (int est = 0; est < kNumEstimators; ++est) {
                const std::string pfx(kEstimatorNames[static_cast<size_t>(est)]);
                const auto& m = vr->metrics[static_cast<size_t>(es)][static_cast<size_t>(est)];
                emit(vr->name, rname, pfx + ".idiff", fmt_f64(m.idiff));
                emit(vr->name, rname, pfx + ".iself", fmt_f64(m.iself));
                emit(vr->name, rname, pfx + ".iothers", fmt_f64(m.iothers));
                emit(vr->name, rname, pfx + ".p", fmt_f64(m.p));
                emit(vr->name, rname, pfx + ".acc", fmt_f64(m.acc));
            }

            // H1..H9
            for (int hi = 0; hi < kNumContrasts; ++hi) {
                std::string hname = "H" + std::to_string(hi + 1);
                emit(vr->name, rname, hname,
                     fmt_f64(vr->contrasts[static_cast<size_t>(es)][static_cast<size_t>(hi)]));
            }

            // P5, P4: <E>.se and H1.se..H9.se
            if (vr->has_se) {
                for (int est = 0; est < kNumEstimators; ++est) {
                    const std::string qname =
                        std::string(kEstimatorNames[static_cast<size_t>(est)]) + ".se";
                    bool ok = vr->est_se_valid[static_cast<size_t>(es)][static_cast<size_t>(est)];
                    emit(vr->name, rname, qname,
                         ok ? fmt_f64(vr->est_se[static_cast<size_t>(es)][static_cast<size_t>(est)]) : "NA");
                }
                for (int hi = 0; hi < kNumContrasts; ++hi) {
                    std::string qname = "H" + std::to_string(hi + 1) + ".se";
                    bool ok = vr->h_se_valid[static_cast<size_t>(es)][static_cast<size_t>(hi)];
                    emit(vr->name, rname, qname,
                         ok ? fmt_f64(vr->h_se[static_cast<size_t>(es)][static_cast<size_t>(hi)]) : "NA");
                }
            }

            // region AUD: <E>.d.S for the 32 estimators, plus D6, D7 (and D6.se, D7.se in P5, P4)
            if (es == 0) {
                for (int est = 0; est < kNumEstimators; ++est) {
                    const std::string pfx(kEstimatorNames[static_cast<size_t>(est)]);
                    const auto& m = vr->metrics[0][static_cast<size_t>(est)];
                    for (int64_t s = 0; s < vr->n_subj; ++s) {
                        std::string qname = pfx + ".d." + std::to_string(s + 1);
                        emit(vr->name, rname, qname, fmt_f64(m.d_subj[static_cast<size_t>(s)]));
                    }
                }
                emit(vr->name, rname, "D6", fmt_f64(vr->d6));
                emit(vr->name, rname, "D7", fmt_f64(vr->d7));
                if (vr->has_se) {
                    emit(vr->name, rname, "D6.se",
                         vr->d6_se_valid ? fmt_f64(vr->d6_se) : "NA");
                    emit(vr->name, rname, "D7.se",
                         vr->d7_se_valid ? fmt_f64(vr->d7_se) : "NA");
                }
            }
        }
    }

    // variant P5, region Pnnn (the 195 non-AUD parcels): c, and inR (1 or 0)
    for (int p = 0; p < kNumParcels; ++p) {
        if (atlas.aud_mask[static_cast<size_t>(p)] != 0) continue;
        const std::string& pname = atlas.parcels[static_cast<size_t>(p)].name;
        emit("P5", pname, "c", fmt_f64(rsets.c_parcel[static_cast<size_t>(p)]));
        emit("P5", pname, "inR", std::to_string(rsets.in_r[static_cast<size_t>(p)]));
    }

    if (n_rows != 2615) {
        die("internal row count mismatch: expected 2615, got " + std::to_string(n_rows));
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

    std::printf("[q5_cpp] wrote %lld rows (+ header) to %s\n",
                static_cast<long long>(n_rows), out_tsv.string().c_str());
    return 0;
}
#endif // Q5_LIBRARY_ONLY
