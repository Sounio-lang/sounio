// Variance components of the real Q4 series, to set the level of the low-signal gate. q4.cpp plus one block.
// [Sato] A3 Q4 — Residual Fingerprinting C++23 Twin (Lane C)
// Contract: CONTRACT.md (sha256 7d60e3eb...) + AMENDMENT-1.md
// Usage: q4 <BASE> <out.tsv>
// Build: g++ -std=c++23 -O2 -ffp-contract=off -pthread -Wall -Wextra -Werror q4.cpp -lz -o q4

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
#include <map>
#include <mutex>
#include <numeric>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>
#include <zlib.h>

namespace fs = std::filesystem;

namespace {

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
constexpr int64_t kFullSamples = 3240;   // 6 runs * 4 reps * 135 phases
constexpr int64_t kNumParcels = 200;
constexpr int64_t kNumAllEdges = kNumParcels * (kNumParcels - 1) / 2; // 19900
constexpr int64_t kNumNetworks = 7;
constexpr int64_t kNumEdgeSets = 9;      // ALL, AUD, Vis, SomMot, DorsAttn, SalVentAttn, Limbic, Cont, Default
constexpr int64_t kNumEstimators = 9;    // E0, ET, EL, ED, N1, N2, N3, N4, N5
constexpr int64_t kNumContrasts = 5;     // G1..G5
constexpr int64_t kNumConfoundCols = 14;
constexpr int64_t kNumBoot = 1000;
constexpr uint64_t kBootSeed = 20261220ULL;

enum EstimatorIdx : int {
    kEstE0 = 0,
    kEstET = 1,
    kEstEL = 2,
    kEstED = 3,
    kEstN1 = 4,
    kEstN2 = 5,
    kEstN3 = 6,
    kEstN4 = 7,
    kEstN5 = 8
};

constexpr std::array<std::string_view, kNumEstimators> kEstimatorNames = {
    "E0", "ET", "EL", "ED", "N1", "N2", "N3", "N4", "N5"
};

constexpr std::array<std::string_view, kNumNetworks> kNetworkNames = {
    "Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont", "Default"
};

constexpr std::array<std::string_view, kNumEdgeSets> kEdgeSetNames = {
    "ALL", "AUD", "Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont", "Default"
};

// Edge sets with bootstrap SE: ALL (0), AUD (1), SomMot (3), Default (8), Cont (7)
constexpr std::array<bool, kNumEdgeSets> kEdgeSetHasSe = {
    true,  // ALL
    true,  // AUD
    false, // Vis
    true,  // SomMot
    false, // DorsAttn
    false, // SalVentAttn
    false, // Limbic
    true,  // Cont
    true   // Default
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
    const char* env = std::getenv("SATO_Q4_THREADS");
    if (env && *env) {
        char* endp = nullptr;
        long v = std::strtol(env, &endp, 10);
        if (endp && *endp == '\0' && v >= 1 && v <= 128) {
            return static_cast<int>(v);
        }
    }
    unsigned int hc = std::thread::hardware_concurrency();
    if (hc == 0) hc = 8;
    return static_cast<int>(std::clamp<unsigned int>(hc, 1, 16));
}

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

std::string fmt_f64(double v) {
    if (v == 0.0) v = 0.0; // canonical +0
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.17g", v);
    return std::string(buf);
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
// FreeSurfer .annot v2 parser & Atlas / Edge-set definitions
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
    std::string name; // "P001" .. "P200"
    int network_idx = -1;
    bool is_aud = false;
    std::vector<int32_t> vertices; // in [0, 20484)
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

struct AtlasInfo {
    std::vector<ParcelDef> parcels; // size 200
    std::array<std::vector<int32_t>, kNumEdgeSets> edge_sets;
};

AtlasInfo load_atlas(const fs::path& root) {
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

    // Build STP mask across all 20484 vertices to verify prereg/parcels.cpp auditory parcels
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

    // Verify dynamic STP >= 50% rule matches {P015, P016, P044, P116, P117}
    std::vector<int> detected_aud;
    for (int p = 0; p < kNumParcels; ++p) {
        if (info.parcels[static_cast<size_t>(p)].is_aud) detected_aud.push_back(p);
    }
    if (detected_aud.size() != kAudParcels.size() ||
        !std::equal(detected_aud.begin(), detected_aud.end(), kAudParcels.begin())) {
        die("AUD parcel set from aparc.a2009s disagrees with {P015, P016, P044, P116, P117}");
    }

    // Build edge sets in upper-triangle row-major order (0 <= i < j < 200)
    int32_t e_idx = 0;
    for (int i = 0; i < kNumParcels; ++i) {
        for (int j = i + 1; j < kNumParcels; ++j) {
            info.edge_sets[0].push_back(e_idx); // ALL
            if (info.parcels[static_cast<size_t>(i)].is_aud ||
                info.parcels[static_cast<size_t>(j)].is_aud) {
                info.edge_sets[1].push_back(e_idx); // AUD
            }
            int ni = info.parcels[static_cast<size_t>(i)].network_idx;
            int nj = info.parcels[static_cast<size_t>(j)].network_idx;
            if (ni == nj) {
                info.edge_sets[static_cast<size_t>(2 + ni)].push_back(e_idx);
            }
            ++e_idx;
        }
    }
    if (static_cast<int64_t>(info.edge_sets[0].size()) != kNumAllEdges ||
        info.edge_sets[1].size() != 985) {
        die("unexpected ALL or AUD edge count");
    }
    return info;
}

// ---------------------------------------------------------------------------
// BIDS sidecar, GIfTI functional, Predictions, and Confounds TSV parsers
// ---------------------------------------------------------------------------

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

std::vector<double> load_prediction_f32(const fs::path& path) {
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

// Parses the 14 required fMRIPrep confound columns by header name ("n/a" -> 0.0).
std::array<std::array<double, kNumVolumes>, kNumConfoundCols> load_confounds_14(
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
// Cleaning (DT and 16-column orthogonal NR) & surface_align resampling
// ---------------------------------------------------------------------------

// Builds orthonormal basis Q (up to 16 columns of length 410) for:
//   [intercept, zscore(linear_trend), zscore(confound_0), ..., zscore(confound_13)]
// using twice-iterated Gram-Schmidt (CONTRACT.md §1).
std::vector<std::array<double, kNumVolumes>> build_nr_orthonormal_basis(
    const std::array<std::array<double, kNumVolumes>, kNumConfoundCols>& conf14) {
    std::vector<std::array<double, kNumVolumes>> Q;
    Q.reserve(16);

    // Column 0: unit-norm intercept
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
            return; // constant nuisance column: already in span(intercept)
        }
        for (int64_t t = 0; t < kNumVolumes; ++t) {
            col[static_cast<size_t>(t)] /= sd;
        }

        // Twice-iterated Gram-Schmidt against Q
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
        // Initial z-scored column has L2 norm sqrt(409) ~ 20.22; threshold 1e-11 handles rank deficiency
        if (norm > 1.0e-11) {
            for (int64_t t = 0; t < kNumVolumes; ++t) {
                col[static_cast<size_t>(t)] /= norm;
            }
            Q.push_back(col);
        }
    };

    // Column 1: linear trend
    {
        std::array<double, kNumVolumes> lin{};
        const double mid = static_cast<double>(kNumVolumes - 1) / 2.0;
        for (int64_t t = 0; t < kNumVolumes; ++t) {
            lin[static_cast<size_t>(t)] = static_cast<double>(t) - mid;
        }
        zscore_and_append(lin);
    }

    // Columns 2..15: the 14 confounds
    for (size_t ci = 0; ci < kNumConfoundCols; ++ci) {
        zscore_and_append(conf14[ci]);
    }
    return Q;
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

// ---------------------------------------------------------------------------
// Fingerprinting statistical kernels (stdlib/fmri/fingerprint.sio)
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

// Matches fingerprint.sio::crossfit_residual(ya, xa, 1620, yb, xb, 1620, 200, ...)
void crossfit_residual_200(const double* ya, const double* xa,
                           const double* yb, const double* xb,
                           double* ra, double* rb) {
    std::vector<double> za(static_cast<size_t>(kNumParcels * kHalfSamples));
    std::vector<double> zb(static_cast<size_t>(kNumParcels * kHalfSamples));
    if (!unit_rows(xa, kNumParcels, kHalfSamples, za.data()) ||
        !unit_rows(xb, kNumParcels, kHalfSamples, zb.data())) {
        refuse("constant regressor encountered in crossfit_residual");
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
}

void compute_fc_19900(const double* series_200_1620, double* fc_out) {
    std::vector<double> w(static_cast<size_t>(kNumParcels * kHalfSamples));
    if (!unit_rows(series_200_1620, kNumParcels, kHalfSamples, w.data())) {
        refuse("constant parcel series encountered in fc_stack_row");
    }
    int64_t e = 0;
    for (int64_t i = 0; i < kNumParcels; ++i) {
        const double* wi = w.data() + i * kHalfSamples;
        for (int64_t j = i + 1; j < kNumParcels; ++j) {
            const double* wj = w.data() + j * kHalfSamples;
            double dot = 0.0;
            for (int64_t t = 0; t < kHalfSamples; ++t) {
                dot += wi[t] * wj[t];
            }
            fc_out[e++] = fisher_z(dot);
        }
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

bool evaluate_edge_set(const double* fc_a_all, const double* fc_b_all,
                       int64_t n_subj, const std::vector<int32_t>& edge_idx,
                       bool full_metrics, EdgeSetMetrics& out,
                       std::vector<double>& sub_a, std::vector<double>& sub_b,
                       std::vector<double>& za, std::vector<double>& zb) {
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

    // acc = (rows whose maximum is on the diagonal + columns whose maximum is on the diagonal) / (2n)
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

    // d.S = sim[S][S] - mean of the 2(n-1) off-diagonal entries in row S and column S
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

// ---------------------------------------------------------------------------
// Clip bootstrap moments (stdlib/fmri/fingerprint.sio: clip_moments, fc_from_moments)
// ---------------------------------------------------------------------------

constexpr int64_t kMomentWidth = 1 + 2 * kNumParcels + kNumAllEdges; // 20301

void compute_clip_moments_half(const double* stack_subj_200_1620,
                               int64_t n_subj,
                               const std::array<int32_t, kHalfSamples>& clip_of,
                               std::vector<double>& m_out) {
    m_out.assign(static_cast<size_t>(n_subj * kClipsPerHalf * kMomentWidth), 0.0);
    for (int64_t s = 0; s < n_subj; ++s) {
        const double* sbase = stack_subj_200_1620 + s * kNumParcels * kHalfSamples;
        for (int64_t t = 0; t < kHalfSamples; ++t) {
            const int32_t c = clip_of[static_cast<size_t>(t)];
            double* b = m_out.data() + (s * kClipsPerHalf + c) * kMomentWidth;
            b[0] += 1.0;
            std::array<double, kNumParcels> xt{};
            for (int64_t i = 0; i < kNumParcels; ++i) {
                double x = sbase[i * kHalfSamples + t];
                xt[static_cast<size_t>(i)] = x;
                b[1 + i] += x;
                b[1 + kNumParcels + i] += x * x;
            }
            double* ep = b + 1 + 2 * kNumParcels;
            for (int64_t i = 0; i < kNumParcels; ++i) {
                const double xi = xt[static_cast<size_t>(i)];
                for (int64_t j = i + 1; j < kNumParcels; ++j) {
                    *ep++ += xi * xt[static_cast<size_t>(j)];
                }
            }
        }
    }
}

bool fc_from_moments_half(const std::vector<double>& m,
                          int64_t n_subj,
                          const std::array<double, kClipsPerHalf>& weight,
                          std::vector<double>& acc,
                          std::vector<double>& fc_out) {
    acc.resize(kMomentWidth);
    fc_out.resize(static_cast<size_t>(n_subj * kNumAllEdges));
    std::array<double, kNumParcels> inv_root_v{};

    for (int64_t s = 0; s < n_subj; ++s) {
        std::fill(acc.begin(), acc.end(), 0.0);
        for (int64_t c = 0; c < kClipsPerHalf; ++c) {
            const double w = weight[static_cast<size_t>(c)];
            if (w > 0.0) {
                const double* b = m.data() + (s * kClipsPerHalf + c) * kMomentWidth;
                for (int64_t k = 0; k < kMomentWidth; ++k) {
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
        double* fdst = fc_out.data() + s * kNumAllEdges;
        const double* cross = acc.data() + 1 + 2 * kNumParcels;
        int64_t e = 0;
        for (int64_t i = 0; i < kNumParcels; ++i) {
            const double si = acc[static_cast<size_t>(1 + i)];
            const double iri = inv_root_v[static_cast<size_t>(i)];
            for (int64_t j = i + 1; j < kNumParcels; ++j) {
                const double sj = acc[static_cast<size_t>(1 + j)];
                const double cov_n = cross[e] - si * sj * inv_n;
                const double r = cov_n * iri * inv_root_v[static_cast<size_t>(j)];
                fdst[e] = fisher_z(r);
                ++e;
            }
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Variant data structures and full variant evaluator
// ---------------------------------------------------------------------------

// y_data[S][parcel][run][rep][phase] flattened as:
//   index(s, p, r, rep, tau) = (((s * 200 + p) * 6 + r) * 4 + rep) * 135 + tau
inline size_t y_idx(int64_t s, int64_t p, int64_t r, int64_t rep, int64_t tau) {
    return static_cast<size_t>((((s * kNumParcels + p) * kNumRuns + r) * kNumReps + rep) * kPhasesPerRun + tau);
}

// x_pred[S][target_run][pred_run][parcel][phase] flattened as:
//   index(s, r_tgt, r_src, p, tau) = (((s * 6 + r_tgt) * 6 + r_src) * 200 + p) * 135 + tau
inline size_t xpred_idx(int64_t s, int64_t r_tgt, int64_t r_src, int64_t p, int64_t tau) {
    return static_cast<size_t>((((s * kNumRuns + r_tgt) * kNumRuns + r_src) * kNumParcels + p) * kPhasesPerRun + tau);
}

struct BootWeights {
    std::array<std::array<double, kClipsPerHalf>, kNumBoot> wa{};
    std::array<std::array<double, kClipsPerHalf>, kNumBoot> wb{};
    std::array<int32_t, kHalfSamples> clip_of{};
};

BootWeights precompute_boot_weights() {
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

struct BiasCorrFeatures {
    double i_el = 0.0;
    double o_el = 0.0;
    double eta_w = 0.0;
    double eta_i = 0.0;
    double q_leak = 0.0;
    double rho_1 = 0.0;
    double corrected = 0.0;
    int in_range = 0;
};

struct SubjectHabituation {
    std::array<double, 4> hs_a{};
    bool hs_h_valid = true;
    double hs_h = 0.0;

    std::array<double, 4> hi_a{};
    bool hi_h_valid = true;
    double hi_h = 0.0;
};

struct VariantResult {
    std::string name;
    int64_t n_subj = 5;
    bool has_se = false;
    bool is_p5 = false;

    // metrics[edge_set][estimator]
    std::array<std::array<EdgeSetMetrics, kNumEstimators>, kNumEdgeSets> metrics{};
    // contrasts[edge_set][g_idx]
    std::array<std::array<double, kNumContrasts>, kNumEdgeSets> contrasts{};

    // Bootstrap SEs (for kEdgeSetHasSe[es] && has_se)
    std::array<std::array<bool, kNumEstimators>, kNumEdgeSets> est_se_valid{};
    std::array<std::array<double, kNumEstimators>, kNumEdgeSets> est_se{};
    std::array<std::array<bool, kNumContrasts>, kNumEdgeSets> g_se_valid{};
    std::array<std::array<double, kNumContrasts>, kNumEdgeSets> g_se{};

    // P5 only:
    BiasCorrFeatures bias_corr{};
    std::array<SubjectHabituation, kMaxSubjects> hab{};
};

void fit_habituation_line(const std::array<double, 4>& A, bool& h_valid, double& h_out) {
    // Least-squares line A_q = a + b * q over q = 0, 1, 2, 3:
    // q_bar = 1.5, sum((q - 1.5)^2) = 5.0
    const double mean_a = 0.25 * (A[0] + A[1] + A[2] + A[3]);
    const double b = (-1.5 * A[0] - 0.5 * A[1] + 0.5 * A[2] + 1.5 * A[3]) / 5.0;
    const double a = mean_a - 1.5 * b;
    if (!(std::abs(a) > 1.0e-12)) {
        h_valid = false;
        h_out = 0.0;
    } else {
        h_valid = true;
        h_out = (-3.0 * b) / a;
    }
}

VariantResult run_variant(std::string_view vname,
                          int64_t n_subj,
                          bool compute_se,
                          bool compute_p5_extras,
                          const std::vector<double>& y_data,
                          const std::vector<double>& x_pred,
                          const AtlasInfo& atlas,
                          const BootWeights& bw,
                          int n_threads) {
    VariantResult vr;
    vr.name = std::string(vname);
    vr.n_subj = n_subj;
    vr.has_se = compute_se;
    vr.is_p5 = compute_p5_extras;

    // 1. Precompute 4-repetition mean ybar[s][p][r][tau] and EL regressor el_reg[s][p][r][tau]
    auto ybar_idx = [&](int64_t s, int64_t p, int64_t r, int64_t tau) -> size_t {
        return static_cast<size_t>(((s * kNumParcels + p) * kNumRuns + r) * kPhasesPerRun + tau);
    };
    const size_t phase_len = static_cast<size_t>(n_subj * kNumParcels * kNumRuns * kPhasesPerRun);
    std::vector<double> ybar(phase_len, 0.0);
    std::vector<double> el_reg(phase_len, 0.0);

    for (int64_t s = 0; s < n_subj; ++s) {
        for (int64_t p = 0; p < kNumParcels; ++p) {
            for (int64_t r = 0; r < kNumRuns; ++r) {
                for (int64_t tau = 0; tau < kPhasesPerRun; ++tau) {
                    double sum4 = 0.0;
                    for (int64_t rep = 0; rep < kNumReps; ++rep) {
                        sum4 += y_data[y_idx(s, p, r, rep, tau)];
                    }
                    ybar[ybar_idx(s, p, r, tau)] = 0.25 * sum4;
                }
            }
        }
    }

    const double inv_other_s = 1.0 / static_cast<double>(n_subj - 1);
    for (int64_t s = 0; s < n_subj; ++s) {
        for (int64_t p = 0; p < kNumParcels; ++p) {
            for (int64_t r = 0; r < kNumRuns; ++r) {
                for (int64_t tau = 0; tau < kPhasesPerRun; ++tau) {
                    double other_sum = 0.0;
                    for (int64_t sp = 0; sp < n_subj; ++sp) {
                        if (sp != s) other_sum += ybar[ybar_idx(sp, p, r, tau)];
                    }
                    el_reg[ybar_idx(s, p, r, tau)] = other_sum * inv_other_s;
                }
            }
        }
    }

    // 2. Build half-A and half-B residual stacks [estimator][subject][parcel][1620]
    //    and 19,900-edge FC stacks [estimator][subject][19900]
    const size_t half_stack_sz = static_cast<size_t>(n_subj * kNumParcels * kHalfSamples);
    std::array<std::vector<double>, kNumEstimators> res_a;
    std::array<std::vector<double>, kNumEstimators> res_b;
    std::array<std::vector<double>, kNumEstimators> fc_a;
    std::array<std::vector<double>, kNumEstimators> fc_b;

    for (int e = 0; e < kNumEstimators; ++e) {
        res_a[static_cast<size_t>(e)].assign(half_stack_sz, 0.0);
        res_b[static_cast<size_t>(e)].assign(half_stack_sz, 0.0);
        fc_a[static_cast<size_t>(e)].assign(static_cast<size_t>(n_subj * kNumAllEdges), 0.0);
        fc_b[static_cast<size_t>(e)].assign(static_cast<size_t>(n_subj * kNumAllEdges), 0.0);
    }

    // Helper to pack [parcel][run_in_half][rep][phase] for subject s from y_data
    auto pack_y_halves = [&](int64_t s, double* ya, double* yb) {
        for (int64_t p = 0; p < kNumParcels; ++p) {
            for (int64_t rh = 0; rh < kRunsPerHalf; ++rh) {
                for (int64_t rep = 0; rep < kNumReps; ++rep) {
                    const int64_t base_t = (rh * kNumReps + rep) * kPhasesPerRun;
                    for (int64_t tau = 0; tau < kPhasesPerRun; ++tau) {
                        ya[p * kHalfSamples + base_t + tau] =
                            y_data[y_idx(s, p, rh, rep, tau)];
                        yb[p * kHalfSamples + base_t + tau] =
                            y_data[y_idx(s, p, rh + 3, rep, tau)];
                    }
                }
            }
        }
    };

    for (int64_t s = 0; s < n_subj; ++s) {
        const size_t s_off = static_cast<size_t>(s * kNumParcels * kHalfSamples);

        // E0: y unchanged
        pack_y_halves(s, res_a[kEstE0].data() + s_off, res_b[kEstE0].data() + s_off);
        const double* ya_s = res_a[kEstE0].data() + s_off;
        const double* yb_s = res_b[kEstE0].data() + s_off;

        // ED: each repetition minus the mean of the other three, same run and phase
        {
            double* da = res_a[kEstED].data() + s_off;
            double* db = res_b[kEstED].data() + s_off;
            for (int64_t p = 0; p < kNumParcels; ++p) {
                for (int64_t rh = 0; rh < kRunsPerHalf; ++rh) {
                    for (int64_t tau = 0; tau < kPhasesPerRun; ++tau) {
                        double sa = 0.0, sb = 0.0;
                        for (int64_t rep = 0; rep < kNumReps; ++rep) {
                            sa += y_data[y_idx(s, p, rh, rep, tau)];
                            sb += y_data[y_idx(s, p, rh + 3, rep, tau)];
                        }
                        for (int64_t rep = 0; rep < kNumReps; ++rep) {
                            const int64_t t = (rh * kNumReps + rep) * kPhasesPerRun + tau;
                            double va = y_data[y_idx(s, p, rh, rep, tau)];
                            double vb = y_data[y_idx(s, p, rh + 3, rep, tau)];
                            da[p * kHalfSamples + t] = va - (sa - va) / 3.0;
                            db[p * kHalfSamples + t] = vb - (sb - vb) / 3.0;
                        }
                    }
                }
            }
        }

        // EL: leave-one-subject-out 4-rep mean regressor tiled across the 4 repetitions
        std::vector<double> xa(static_cast<size_t>(kNumParcels * kHalfSamples));
        std::vector<double> xb(static_cast<size_t>(kNumParcels * kHalfSamples));
        for (int64_t p = 0; p < kNumParcels; ++p) {
            for (int64_t rh = 0; rh < kRunsPerHalf; ++rh) {
                for (int64_t rep = 0; rep < kNumReps; ++rep) {
                    const int64_t base_t = (rh * kNumReps + rep) * kPhasesPerRun;
                    for (int64_t tau = 0; tau < kPhasesPerRun; ++tau) {
                        xa[static_cast<size_t>(p * kHalfSamples + base_t + tau)] =
                            el_reg[ybar_idx(s, p, rh, tau)];
                        xb[static_cast<size_t>(p * kHalfSamples + base_t + tau)] =
                            el_reg[ybar_idx(s, p, rh + 3, tau)];
                    }
                }
            }
        }
        crossfit_residual_200(ya_s, xa.data(), yb_s, xb.data(),
                              res_a[kEstEL].data() + s_off, res_b[kEstEL].data() + s_off);

        // ET (shift k = 0) and N1..N5 (shift k = 1..5):
        // Amendment 1 item 1: mask = target subject s and target run R, NOT source run!
        for (int k = 0; k <= 5; ++k) {
            const int est = (k == 0) ? kEstET : (kEstN1 + (k - 1));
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
            crossfit_residual_200(ya_s, xa.data(), yb_s, xb.data(),
                                  res_a[static_cast<size_t>(est)].data() + s_off,
                                  res_b[static_cast<size_t>(est)].data() + s_off);
        }

        // Compute 19,900-edge FC for all 9 estimators for subject s
        for (int est = 0; est < kNumEstimators; ++est) {
            compute_fc_19900(res_a[static_cast<size_t>(est)].data() + s_off,
                             fc_a[static_cast<size_t>(est)].data() + s * kNumAllEdges);
            compute_fc_19900(res_b[static_cast<size_t>(est)].data() + s_off,
                             fc_b[static_cast<size_t>(est)].data() + s * kNumAllEdges);
        }
    }

    // 3. Evaluate point estimates across all 9 edge sets & 9 estimators, plus G1..G5
    {
        std::vector<double> sub_a, sub_b, za, zb;
        for (int es = 0; es < kNumEdgeSets; ++es) {
            for (int est = 0; est < kNumEstimators; ++est) {
                if (!evaluate_edge_set(fc_a[static_cast<size_t>(est)].data(),
                                       fc_b[static_cast<size_t>(est)].data(),
                                       n_subj, atlas.edge_sets[static_cast<size_t>(es)],
                                       true,
                                       vr.metrics[static_cast<size_t>(es)][static_cast<size_t>(est)],
                                       sub_a, sub_b, za, zb)) {
                    refuse("constant FC pattern across edge set " +
                           std::string(kEdgeSetNames[static_cast<size_t>(es)]) +
                           " for estimator " +
                           std::string(kEstimatorNames[static_cast<size_t>(est)]));
                }
            }
            const auto& m = vr.metrics[static_cast<size_t>(es)];
            const double mean_n = 0.2 * (m[kEstN1].idiff + m[kEstN2].idiff + m[kEstN3].idiff +
                                         m[kEstN4].idiff + m[kEstN5].idiff);
            auto& g = vr.contrasts[static_cast<size_t>(es)];
            g[0] = m[kEstEL].idiff - m[kEstE0].idiff; // G1 = EL - E0
            g[1] = m[kEstEL].idiff - m[kEstET].idiff; // G2 = EL - ET
            g[2] = m[kEstET].idiff - mean_n;          // G3 = ET - mean(N1..N5)
            g[3] = m[kEstEL].idiff - m[kEstED].idiff; // G4 = EL - ED
            g[4] = m[kEstET].idiff - m[kEstE0].idiff; // G5 = ET - E0
        }
    }

    // 4. Clip bootstrap (1,000 replicates, seed 20261220) for P5 and P4 on ALL, AUD, SomMot, Default, Cont
    if (compute_se) {
        const std::array<int, 5> se_edge_sets = {0, 1, 3, 7, 8}; // ALL, AUD, SomMot, Cont, Default

        // Precompute clip moments per estimator (parallelized across the 9 estimators)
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
                    compute_clip_moments_half(res_a[static_cast<size_t>(e)].data(),
                                              n_subj, bw.clip_of, mom_a[static_cast<size_t>(e)]);
                    compute_clip_moments_half(res_b[static_cast<size_t>(e)].data(),
                                              n_subj, bw.clip_of, mom_b[static_cast<size_t>(e)]);
                }
            };
            const int nw = std::min<int>(n_threads, kNumEstimators);
            std::vector<std::thread> pool;
            for (int t = 0; t < nw; ++t) pool.emplace_back(mom_worker);
            for (auto& th : pool) th.join();
        }

        // boot_idiff[es][est][b] written independently per replicate b, reduced sequentially 0..999
        std::array<std::array<std::array<double, kNumBoot>, kNumEstimators>, kNumEdgeSets> boot_idiff{};
        std::array<std::array<std::array<uint8_t, kNumBoot>, kNumEstimators>, kNumEdgeSets> boot_ok{};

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
                                fc_from_moments_half(mom_a[static_cast<size_t>(est)], n_subj, wa, acc, fa) &&
                                fc_from_moments_half(mom_b[static_cast<size_t>(est)], n_subj, wb, acc, fb);
                            for (int es : se_edge_sets) {
                                if (!fc_ok) {
                                    boot_ok[static_cast<size_t>(es)][static_cast<size_t>(est)][static_cast<size_t>(b)] = 0;
                                    continue;
                                }
                                bool e_ok = evaluate_edge_set(
                                    fa.data(), fb.data(), n_subj,
                                    atlas.edge_sets[static_cast<size_t>(es)],
                                    false, tmp_m, sub_a, sub_b, za, zb);
                                boot_ok[static_cast<size_t>(es)][static_cast<size_t>(est)][static_cast<size_t>(b)] =
                                    e_ok ? 1 : 0;
                                boot_idiff[static_cast<size_t>(es)][static_cast<size_t>(est)][static_cast<size_t>(b)] =
                                    tmp_m.idiff;
                            }
                        }
                    }
                }
            };
            std::vector<std::thread> pool;
            for (int t = 0; t < n_threads; ++t) pool.emplace_back(boot_worker);
            for (auto& th : pool) th.join();
        }

        // Strict sequential reduction over b = 0..999 (ddof = 1), thread-count invariant
        auto compute_sd_ddof1 = [](const std::array<double, kNumBoot>& vals) -> double {
            double sum = 0.0;
            for (int64_t b = 0; b < kNumBoot; ++b) sum += vals[static_cast<size_t>(b)];
            const double mu = sum / static_cast<double>(kNumBoot);
            double ss = 0.0;
            for (int64_t b = 0; b < kNumBoot; ++b) {
                double d = vals[static_cast<size_t>(b)] - mu;
                ss += d * d;
            }
            return std::sqrt(ss / static_cast<double>(kNumBoot - 1));
        };

        for (int es : se_edge_sets) {
            for (int est = 0; est < kNumEstimators; ++est) {
                bool all_ok = true;
                for (int64_t b = 0; b < kNumBoot; ++b) {
                    if (!boot_ok[static_cast<size_t>(es)][static_cast<size_t>(est)][static_cast<size_t>(b)]) {
                        all_ok = false;
                        break;
                    }
                }
                vr.est_se_valid[static_cast<size_t>(es)][static_cast<size_t>(est)] = all_ok;
                if (all_ok) {
                    vr.est_se[static_cast<size_t>(es)][static_cast<size_t>(est)] =
                        compute_sd_ddof1(boot_idiff[static_cast<size_t>(es)][static_cast<size_t>(est)]);
                }
            }

            const auto& bd = boot_idiff[static_cast<size_t>(es)];
            const auto& vld = vr.est_se_valid[static_cast<size_t>(es)];
            std::array<bool, kNumContrasts> gv = {
                vld[kEstEL] && vld[kEstE0],
                vld[kEstEL] && vld[kEstET],
                vld[kEstET] && vld[kEstN1] && vld[kEstN2] && vld[kEstN3] && vld[kEstN4] && vld[kEstN5],
                vld[kEstEL] && vld[kEstED],
                vld[kEstET] && vld[kEstE0]
            };

            for (int gi = 0; gi < kNumContrasts; ++gi) {
                vr.g_se_valid[static_cast<size_t>(es)][static_cast<size_t>(gi)] = gv[static_cast<size_t>(gi)];
                if (!gv[static_cast<size_t>(gi)]) continue;
                std::array<double, kNumBoot> g_rep{};
                for (int64_t b = 0; b < kNumBoot; ++b) {
                    const size_t bi = static_cast<size_t>(b);
                    if (gi == 0) g_rep[bi] = bd[kEstEL][bi] - bd[kEstE0][bi];
                    else if (gi == 1) g_rep[bi] = bd[kEstEL][bi] - bd[kEstET][bi];
                    else if (gi == 2) {
                        double mn = 0.2 * (bd[kEstN1][bi] + bd[kEstN2][bi] + bd[kEstN3][bi] +
                                           bd[kEstN4][bi] + bd[kEstN5][bi]);
                        g_rep[bi] = bd[kEstET][bi] - mn;
                    } else if (gi == 3) g_rep[bi] = bd[kEstEL][bi] - bd[kEstED][bi];
                    else g_rep[bi] = bd[kEstET][bi] - bd[kEstE0][bi];
                }
                vr.g_se[static_cast<size_t>(es)][static_cast<size_t>(gi)] = compute_sd_ddof1(g_rep);
            }
        }
    }

    // 5. P5 extras: §6 E_L bias correction (ALL) and §7 Habituation (AUD, 5 parcels pooled)
    if (compute_p5_extras) {
        // §6 Observable variance decomposition & rho_1 (g0_sim.cpp adapted 150 -> 135)
        std::vector<double> yc(static_cast<size_t>(5 * kNumParcels * kFullSamples), 0.0);
        double v_tot_acc = 0.0;
        for (int64_t s = 0; s < 5; ++s) {
            for (int64_t p = 0; p < kNumParcels; ++p) {
                const int64_t base = (s * kNumParcels + p) * kFullSamples;
                double sum = 0.0;
                for (int64_t r = 0; r < kNumRuns; ++r) {
                    for (int64_t rep = 0; rep < kNumReps; ++rep) {
                        const int64_t t0 = (r * kNumReps + rep) * kPhasesPerRun;
                        for (int64_t tau = 0; tau < kPhasesPerRun; ++tau) {
                            double v = y_data[y_idx(s, p, r, rep, tau)];
                            yc[static_cast<size_t>(base + t0 + tau)] = v;
                            sum += v;
                        }
                    }
                }
                const double mu = sum / static_cast<double>(kFullSamples);
                double ss = 0.0;
                for (int64_t t = 0; t < kFullSamples; ++t) {
                    double d = yc[static_cast<size_t>(base + t)] - mu;
                    yc[static_cast<size_t>(base + t)] = d;
                    ss += d * d;
                }
                v_tot_acc += ss / static_cast<double>(kFullSamples);
            }
        }
        const double v_tot = v_tot_acc / static_cast<double>(5 * kNumParcels);

        double v_e_acc = 0.0;
        for (int64_t p = 0; p < kNumParcels; ++p) {
            double cross_sum = 0.0;
            for (int64_t t = 0; t < kFullSamples; ++t) {
                double sum_s = 0.0, sum_sq = 0.0;
                for (int64_t s = 0; s < 5; ++s) {
                    double v = yc[static_cast<size_t>((s * kNumParcels + p) * kFullSamples + t)];
                    sum_s += v;
                    sum_sq += v * v;
                }
                cross_sum += (sum_s * sum_s - sum_sq);
            }
            v_e_acc += cross_sum / (20.0 * static_cast<double>(kFullSamples));
        }
        const double v_e = v_e_acc / static_cast<double>(kNumParcels);

        constexpr double kTotalPhases6Runs = static_cast<double>(kNumRuns * kPhasesPerRun); // 810.0
        double v_rep_acc = 0.0;
        for (int64_t s = 0; s < 5; ++s) {
            for (int64_t p = 0; p < kNumParcels; ++p) {
                const int64_t p_off = (s * kNumParcels + p) * kFullSamples;
                double rep_cross = 0.0;
                for (int64_t r = 0; r < kNumRuns; ++r) {
                    const int64_t r_off = p_off + r * (kNumReps * kPhasesPerRun);
                    for (int64_t tau = 0; tau < kPhasesPerRun; ++tau) {
                        const double v0 = yc[static_cast<size_t>(r_off + 0 * kPhasesPerRun + tau)];
                        const double v1 = yc[static_cast<size_t>(r_off + 1 * kPhasesPerRun + tau)];
                        const double v2 = yc[static_cast<size_t>(r_off + 2 * kPhasesPerRun + tau)];
                        const double v3 = yc[static_cast<size_t>(r_off + 3 * kPhasesPerRun + tau)];
                        const double sr = v0 + v1 + v2 + v3;
                        const double sq = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
                        rep_cross += (sr * sr - sq);
                    }
                }
                v_rep_acc += rep_cross / (12.0 * kTotalPhases6Runs);
            }
        }
        const double v_rep = v_rep_acc / static_cast<double>(5 * kNumParcels);
        const double v_i = (v_rep > v_e) ? (v_rep - v_e) : 0.0;
        const double v_w = (v_tot > v_rep) ? (v_tot - v_rep) : 0.0;
        const double v_tot_safe = (v_tot > 1.0e-12) ? v_tot : 1.0e-12;
        const double eta_w = v_w / v_tot_safe;
        const double eta_i = v_i / v_tot_safe;
        const double v_e_pos = (v_e > 1.0e-12) ? v_e : 1.0e-12;
        const double q_leak_num = v_w / 16.0 + v_i / 4.0;
        const double q_leak = q_leak_num / (v_e_pos + q_leak_num);

        // rho_1 from EL residuals across 12 segments (3 runs x 4 reps) of 135 phases per half
        double rho1_acc = 0.0;
        for (int64_t s = 0; s < 5; ++s) {
            const double* ra_s = res_a[kEstEL].data() + s * kNumParcels * kHalfSamples;
            const double* rb_s = res_b[kEstEL].data() + s * kNumParcels * kHalfSamples;
            for (int64_t p = 0; p < kNumParcels; ++p) {
                const int64_t base = p * kHalfSamples;
                double ma = 0.0, mb = 0.0;
                for (int64_t t = 0; t < kHalfSamples; ++t) {
                    ma += ra_s[base + t];
                    mb += rb_s[base + t];
                }
                ma /= static_cast<double>(kHalfSamples);
                mb /= static_cast<double>(kHalfSamples);
                double num = 0.0, den = 0.0;
                for (int64_t seg = 0; seg < 12; ++seg) {
                    const int64_t sb = base + seg * kPhasesPerRun;
                    for (int64_t tau = 1; tau < kPhasesPerRun; ++tau) {
                        const double a0 = ra_s[sb + tau - 1] - ma;
                        const double a1 = ra_s[sb + tau] - ma;
                        const double b0 = rb_s[sb + tau - 1] - mb;
                        const double b1 = rb_s[sb + tau] - mb;
                        num += a0 * a1 + b0 * b1;
                        den += 0.5 * (a0 * a0 + a1 * a1 + b0 * b0 + b1 * b1);
                    }
                }
                if (den > 1.0e-30) rho1_acc += num / den;
            }
        }
        const double rho_1 = rho1_acc / static_cast<double>(5 * kNumParcels);

        const double i_el = vr.metrics[0][kEstEL].idiff;
        const double o_el = vr.metrics[0][kEstEL].iothers;

        constexpr double t0 = 0.34467977819719675;
        constexpr double t1 = -0.25818220838986222;
        constexpr double t2 = -0.37661518940361888;
        constexpr double t3 = 0.06518530678580281;
        constexpr double t4 = 0.055726452770074951;
        constexpr double t5 = -0.14740798871410593;
        constexpr double t6 = -0.02440203778027154;

        const double corrected =
            i_el + t0 + t1 * i_el + t2 * o_el + t3 * eta_w + t4 * eta_i + t5 * q_leak + t6 * rho_1;

        const bool ok_range =
            (i_el >= 0.138100 && i_el <= 0.695317) &&
            (o_el >= 0.139018 && o_el <= 0.828206) &&
            (eta_w >= 0.359977 && eta_w <= 0.733935) &&
            (eta_i >= 0.0 && eta_i <= 0.320091) &&
            (q_leak >= 0.051899 && q_leak <= 0.304364) &&
            (rho_1 >= 0.179357 && rho_1 <= 0.587770);

        vr.bias_corr = BiasCorrFeatures{
            i_el, o_el, eta_w, eta_i, q_leak, rho_1, corrected, ok_range ? 1 : 0
        };

        // §7 Habituation (P5, five AUD parcels pooled)
        for (int64_t s = 0; s < 5; ++s) {
            SubjectHabituation& sh = vr.hab[static_cast<size_t>(s)];

            // Shared: A_q = sum(y_q * x) / sum(x * x), sums over 5 AUD parcels, 6 runs, 135 phases
            double sxx_pooled = 0.0;
            std::array<double, 4> syx_pooled{};
            // Idiosyncratic: g per parcel = sum_{q, runs, phases}(y_q * x) / (4 * sum_{runs, phases}(x * x))
            std::array<double, 5> g_parcel{};

            for (size_t ai = 0; ai < kAudParcels.size(); ++ai) {
                const int p = kAudParcels[ai];
                double sxx_p = 0.0;
                double syx_allq_p = 0.0;
                for (int64_t r = 0; r < kNumRuns; ++r) {
                    for (int64_t tau = 0; tau < kPhasesPerRun; ++tau) {
                        const double x = el_reg[ybar_idx(s, p, r, tau)];
                        sxx_p += x * x;
                        for (int64_t q = 0; q < 4; ++q) {
                            const double yq = y_data[y_idx(s, p, r, q, tau)];
                            syx_pooled[static_cast<size_t>(q)] += yq * x;
                            syx_allq_p += yq * x;
                        }
                    }
                }
                if (!(sxx_p > 0.0)) refuse("zero EL regressor variance in AUD habituation");
                sxx_pooled += sxx_p;
                g_parcel[ai] = syx_allq_p / (4.0 * sxx_p);
            }

            for (size_t q = 0; q < 4; ++q) {
                sh.hs_a[q] = syx_pooled[q] / sxx_pooled;
            }
            fit_habituation_line(sh.hs_a, sh.hs_h_valid, sh.hs_h);

            // Idiosyncratic: z_q = y_q - g * x; A_q = sum(z_q * mean of the other three z), same pooling
            sh.hi_a.fill(0.0);
            for (size_t ai = 0; ai < kAudParcels.size(); ++ai) {
                const int p = kAudParcels[ai];
                const double gp = g_parcel[ai];
                for (int64_t r = 0; r < kNumRuns; ++r) {
                    for (int64_t tau = 0; tau < kPhasesPerRun; ++tau) {
                        const double x = el_reg[ybar_idx(s, p, r, tau)];
                        std::array<double, 4> z{};
                        double zsum = 0.0;
                        for (size_t q = 0; q < 4; ++q) {
                            z[q] = y_data[y_idx(s, p, r, static_cast<int64_t>(q), tau)] - gp * x;
                            zsum += z[q];
                        }
                        for (size_t q = 0; q < 4; ++q) {
                            const double z_other_mean = (zsum - z[q]) / 3.0;
                            sh.hi_a[q] += z[q] * z_other_mean;
                        }
                    }
                }
            }
            fit_habituation_line(sh.hi_a, sh.hi_h_valid, sh.hi_h);
        }
    }

    return vr;
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "Usage: %s <BASE> <out.tsv>\n", argv[0]);
        return 1;
    }
    const fs::path root(argv[1]);
    const fs::path out_tsv(argv[2]);
    const int n_threads = get_thread_budget();

    std::printf("[q4_cpp] BASE=%s out_tsv=%s threads=%d\n",
                root.string().c_str(), out_tsv.string().c_str(), n_threads);

    // 1. Load atlases and build 9 edge sets
    const AtlasInfo atlas = load_atlas(root);
    std::printf("[q4_cpp] loaded 200 Schaefer parcels and 9 edge sets (ALL=%zu, AUD=%zu)\n",
                atlas.edge_sets[0].size(), atlas.edge_sets[1].size());

    // 2. Load 6 TRIBE prediction files: BASE/a3-q1/preds/true-run-0{1..6}.f32
    const fs::path preds_dir = root / "a3-q1/preds";
    std::array<std::vector<double>, kNumRuns> pred_true;
    for (int64_t r = 0; r < kNumRuns; ++r) {
        char fname[64];
        std::snprintf(fname, sizeof(fname), "true-run-0%lld.f32", static_cast<long long>(r + 1));
        pred_true[static_cast<size_t>(r)] = load_prediction_f32(preds_dir / fname);
    }
    std::printf("[q4_cpp] loaded 6 TRIBE prediction files\n");

    // 3. Precompute clip bootstrap weights (seed 20261220, B = 1000)
    const BootWeights boot_weights = precompute_boot_weights();

    // 4. Load, validate, clean (DT and NR), align, and aggregate all 30 (subject, run) pairs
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

        // Amendment 1 item 2: "constant" is judged on the raw data, so the mask is the same in DT and NR.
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

        // Amendment 1 item 3: build per-parcel active vertices; refuse if any parcel has none.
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

        // Clean DT (linear detrend + z-score ddof 1) and NR (16-col orthogonal residual + z-score ddof 1)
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
                    // Pure linear ramp: raw data varied, detrended variance collapsed -> NR also has zero variance!
                    const fs::path& bad_gii = (v < kHemiVertices) ? gii_l : gii_r;
                    refuse("vertex " + std::to_string(v) + " in " + bad_gii.string() +
                           " has zero detrend/NR residual variance although raw data vary");
                }
                for (int64_t t = 0; t < kNumVolumes; ++t) {
                    dst[t] = (dst[t] - rmean) / sd;
                }
            }

            // NR (twice-iterated projection onto Q^perp + Amendment 1 item 2 zero-variance refusal)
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

        // Resample DT and NR to 585 samples (first=15, rate=1, offset=5) and aggregate parcels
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

                // Keep 135 phases x 4 repetitions; centre per run and repetition over the 135 phases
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

        // Amendment 1 item 1: compute parcel prediction x_pred[s][r][r_src][p][tau] for all 6 source
        // prediction files using the active vertex mask of TARGET subject s and TARGET run r!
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
                      "[q4_cpp] %s %s: TR=(%.6g,%.6g) StartTime=(%.6g,%.6g) "
                      "n_const=(L:%lld,R:%lld) nr_rank=%zu",
                      sub_tag, run_tag, tim_l.tr, tim_r.tr, tim_l.start, tim_r.start,
                      static_cast<long long>(n_const_l), static_cast<long long>(n_const_r),
                      nr_basis.size());
        run_logs[static_cast<size_t>(s * kNumRuns + r)] = logbuf;
    };

    // Execute the 30 (subject, run) tasks across worker pool (cap concurrency at 6 to bound RSS)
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

    // CALIBRATION MODE: variance components only. No identifiability, no estimator, no contrast.
    {
        std::ofstream cf(out_tsv); cf << "group\tsubject\tquantity\tvalue\n";
        const int64_t aud[5] = {14, 15, 43, 115, 116};
        auto isaud = [&](int64_t p) { for (int64_t a : aud) if (a == p) return true; return false; };
        auto Y = [&](int64_t s, int64_t p, int64_t r, int64_t q, int64_t t) { return y_dt[y_idx(s, p, r, q, t)]; };
        const int64_t M = kPhasesPerRun;
        for (int g = 0; g < 2; ++g) {
            const char* gn = g == 0 ? "AUD" : "REST";
            std::vector<int64_t> P; for (int64_t p = 0; p < kNumParcels; ++p) if (isaud(p) == (g == 0)) P.push_back(p);
            const double np = static_cast<double>(P.size());
            for (int64_t s = 0; s < 5; ++s) {
                double vt = 0, ac = 0, acd = 0, rep[4] = {0, 0, 0, 0}, shf = 0, xc = 0, xx = 0, mm = 0; int64_t nsh = 0;
                for (int64_t p : P) {
                    double v = 0, a1 = 0, a0 = 0, rr[4] = {0, 0, 0, 0}, sh = 0; int64_t ns = 0;
                    for (int64_t r = 0; r < kNumRuns; ++r) {
                        for (int64_t q = 0; q < 4; ++q) for (int64_t t = 0; t < M; ++t) {
                            const double y = Y(s, p, r, q, t); v += y * y;
                            if (t > 0) { const double z = Y(s, p, r, q, t - 1); a1 += y * z; a0 += 0.5 * (y * y + z * z); }
                        }
                        for (int64_t q = 0; q < 4; ++q) for (int64_t u = q + 1; u < 4; ++u) {
                            double c = 0; for (int64_t t = 0; t < M; ++t) c += Y(s, p, r, q, t) * Y(s, p, r, u, t);
                            rr[u - q] += c;
                            for (int64_t k = 1; k < 9; ++k) { double d = 0; for (int64_t t = 0; t < M; ++t) d += Y(s, p, r, q, t) * Y(s, p, r, u, (t + 15 * k) % M); sh += d; ++ns; }
                        }
                        for (int64_t t = 0; t < M; ++t) {
                            double m = 0; for (int64_t q = 0; q < 4; ++q) m += 0.25 * Y(s, p, r, q, t);
                            const double x = x_pred[xpred_idx(s, r, r, p, t)]; xc += m * x; xx += x * x; mm += m * m;
                        }
                    }
                    vt += v / (24.0 * M) / np; ac += a1 / np; acd += a0 / np;
                    rep[1] += rr[1] / (18.0 * M) / np; rep[2] += rr[2] / (12.0 * M) / np; rep[3] += rr[3] / (6.0 * M) / np;
                    shf += sh / (static_cast<double>(ns) * M) / np; nsh = ns;
                }
                (void)nsh;
                cf << gn << '\t' << s + 1 << "\tv_tot\t" << fmt_f64(vt) << '\n';
                for (int k = 1; k < 4; ++k) cf << gn << '\t' << s + 1 << "\tv_rep.gap" << k << '\t' << fmt_f64(rep[k]) << '\n';
                cf << gn << '\t' << s + 1 << "\tv_rep.shifted\t" << fmt_f64(shf) << '\n';
                cf << gn << '\t' << s + 1 << "\trho1\t" << fmt_f64(ac / acd) << '\n';
                cf << gn << '\t' << s + 1 << "\tcorr_tribe_mean\t" << fmt_f64(xc / std::sqrt(xx * mm)) << '\n';
                for (int64_t u = 0; u < 5; ++u) if (u != s) {
                    double c = 0, cs = 0;
                    for (int64_t p : P) for (int64_t r = 0; r < kNumRuns; ++r) for (int64_t t = 0; t < M; ++t) {
                        double a = 0, b = 0; for (int64_t q = 0; q < 4; ++q) { a += 0.25 * Y(s, p, r, q, t); b += 0.25 * Y(u, p, r, q, t); }
                        c += a * b;
                        for (int64_t k = 1; k < 9; ++k) { double bb = 0; for (int64_t q = 0; q < 4; ++q) bb += 0.25 * Y(u, p, r, q, (t + 15 * k) % M); cs += a * bb / 8.0; }
                    }
                    cf << gn << '\t' << s + 1 << "\tv_e.with" << u + 1 << '\t' << fmt_f64(c / (6.0 * M * np)) << '\n';
                    cf << gn << '\t' << s + 1 << "\tv_e.shifted" << u + 1 << '\t' << fmt_f64(cs / (6.0 * M * np)) << '\n';
                }
            }
        }
        std::printf("[calib] wrote %s\n", out_tsv.string().c_str());
        if (true) return 0;
    }

    // 5. Evaluate the 3 variants:
    //    - P5:  DT, 5 subjects (bootstrap SE + §6 bias correction + §7 habituation)
    //    - P4:  DT, subjects 1..4 only (bootstrap SE)
    //    - NR5: NR, 5 subjects (point estimates)
    VariantResult res_p5 = run_variant("P5", 5, true, true, y_dt, x_pred, atlas, boot_weights, n_threads);
    VariantResult res_p4 = run_variant("P4", 4, true, false, y_dt, x_pred, atlas, boot_weights, n_threads);
    VariantResult res_nr5 = run_variant("NR5", 5, false, false, y_nr, x_pred, atlas, boot_weights, n_threads);

    // 6. Emit TSV (header: variant\tregion\tquantity\tvalue)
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

            // <E>.idiff, <E>.iself, <E>.iothers, <E>.p, <E>.acc for the 9 estimators
            for (int est = 0; est < kNumEstimators; ++est) {
                const std::string pfx(kEstimatorNames[static_cast<size_t>(est)]);
                const auto& m = vr->metrics[static_cast<size_t>(es)][static_cast<size_t>(est)];
                emit(vr->name, rname, pfx + ".idiff", fmt_f64(m.idiff));
                emit(vr->name, rname, pfx + ".iself", fmt_f64(m.iself));
                emit(vr->name, rname, pfx + ".iothers", fmt_f64(m.iothers));
                emit(vr->name, rname, pfx + ".p", fmt_f64(m.p));
                emit(vr->name, rname, pfx + ".acc", fmt_f64(m.acc));
            }

            // G1..G5
            for (int gi = 0; gi < kNumContrasts; ++gi) {
                std::string gname = "G" + std::to_string(gi + 1);
                emit(vr->name, rname, gname,
                     fmt_f64(vr->contrasts[static_cast<size_t>(es)][static_cast<size_t>(gi)]));
            }

            // Regions with SE (P5, P4): <E>.se and G1.se..G5.se
            if (vr->has_se && kEdgeSetHasSe[static_cast<size_t>(es)]) {
                for (int est = 0; est < kNumEstimators; ++est) {
                    const std::string qname =
                        std::string(kEstimatorNames[static_cast<size_t>(est)]) + ".se";
                    bool ok = vr->est_se_valid[static_cast<size_t>(es)][static_cast<size_t>(est)];
                    emit(vr->name, rname, qname,
                         ok ? fmt_f64(vr->est_se[static_cast<size_t>(es)][static_cast<size_t>(est)]) : "NA");
                }
                for (int gi = 0; gi < kNumContrasts; ++gi) {
                    std::string qname = "G" + std::to_string(gi + 1) + ".se";
                    bool ok = vr->g_se_valid[static_cast<size_t>(es)][static_cast<size_t>(gi)];
                    emit(vr->name, rname, qname,
                         ok ? fmt_f64(vr->g_se[static_cast<size_t>(es)][static_cast<size_t>(gi)]) : "NA");
                }
            }

            // ALL and AUD: <E>.sim.a.b and <E>.d.S for E0, ET, EL, ED
            if (es == 0 || es == 1) {
                for (int est : {static_cast<int>(kEstE0), static_cast<int>(kEstET),
                                static_cast<int>(kEstEL), static_cast<int>(kEstED)}) {
                    const std::string pfx(kEstimatorNames[static_cast<size_t>(est)]);
                    const auto& m = vr->metrics[static_cast<size_t>(es)][static_cast<size_t>(est)];
                    for (int64_t a = 0; a < vr->n_subj; ++a) {
                        for (int64_t b = 0; b < vr->n_subj; ++b) {
                            std::string qname = pfx + ".sim." + std::to_string(a + 1) + "." +
                                                std::to_string(b + 1);
                            emit(vr->name, rname, qname,
                                 fmt_f64(m.sim[static_cast<size_t>(a * vr->n_subj + b)]));
                        }
                    }
                    for (int64_t s = 0; s < vr->n_subj; ++s) {
                        std::string qname = pfx + ".d." + std::to_string(s + 1);
                        emit(vr->name, rname, qname, fmt_f64(m.d_subj[static_cast<size_t>(s)]));
                    }
                }
            }

            // region ALL, P5: feat.* and EL.corrected, EL.in_range
            if (vr->is_p5 && es == 0) {
                const auto& bc = vr->bias_corr;
                emit("P5", "ALL", "feat.I_EL", fmt_f64(bc.i_el));
                emit("P5", "ALL", "feat.O_EL", fmt_f64(bc.o_el));
                emit("P5", "ALL", "feat.eta_w", fmt_f64(bc.eta_w));
                emit("P5", "ALL", "feat.eta_i", fmt_f64(bc.eta_i));
                emit("P5", "ALL", "feat.q_leak", fmt_f64(bc.q_leak));
                emit("P5", "ALL", "feat.rho_1", fmt_f64(bc.rho_1));
                emit("P5", "ALL", "EL.corrected", fmt_f64(bc.corrected));
                emit("P5", "ALL", "EL.in_range", std::to_string(bc.in_range));
            }

            // region AUD, P5: hs.S.A0..A3, hs.S.h, hi.S.A0..A3, hi.S.h
            if (vr->is_p5 && es == 1) {
                for (int64_t s = 0; s < 5; ++s) {
                    const auto& sh = vr->hab[static_cast<size_t>(s)];
                    const std::string spfx = std::to_string(s + 1);
                    for (size_t q = 0; q < 4; ++q) {
                        emit("P5", "AUD", "hs." + spfx + ".A" + std::to_string(q),
                             fmt_f64(sh.hs_a[q]));
                    }
                    emit("P5", "AUD", "hs." + spfx + ".h",
                         sh.hs_h_valid ? fmt_f64(sh.hs_h) : "NA");
                    for (size_t q = 0; q < 4; ++q) {
                        emit("P5", "AUD", "hi." + spfx + ".A" + std::to_string(q),
                             fmt_f64(sh.hi_a[q]));
                    }
                    emit("P5", "AUD", "hi." + spfx + ".h",
                         sh.hi_h_valid ? fmt_f64(sh.hi_h) : "NA");
                }
            }
        }
    }

    if (n_rows != 2188) {
        die("internal row count mismatch: expected 2188, got " + std::to_string(n_rows));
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

    std::printf("[q4_cpp] wrote %lld rows (+ header) to %s\n",
                static_cast<long long>(n_rows), out_tsv.string().c_str());
    return 0;
}
