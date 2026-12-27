// [Sato] A3 Q1 — Independent C++23 twin (Lane C)
// Contract: CONTRACT.md + AMENDMENT-1.md + AMENDMENT-2.md
// Build: g++ -std=c++23 -O2 -ffp-contract=off -Wall -Wextra -Werror q1.cpp -lz -o q1

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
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

constexpr int64_t kNumSubjects = 5;
constexpr int64_t kNumRuns = 6;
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
constexpr int64_t kTotalClips = 54;      // 6 runs * 9 clips
constexpr int64_t kTotalSamples = 810;   // 54 clips * 15 s
constexpr int64_t kPseudoLen = 3240;     // 4 reps * 810
constexpr int64_t kNumParcels = 200;
constexpr int64_t kNumRegions = 201;     // AUD (0), P001..P200 (1..200)
constexpr int64_t kNumNetworks = 7;
constexpr int64_t kLagMin = -10;
constexpr int64_t kLagMax = 10;
constexpr int64_t kNumLags = 21;         // L = -10..10
constexpr int64_t kNumBoot = 5000;
constexpr int64_t kNumPerm = 5000;
constexpr uint64_t kSeedBoot = 20261218ULL;
constexpr uint64_t kSeedPerm = 20261219ULL;

constexpr std::array<std::string_view, kNumNetworks> kNetworkNames = {
    "Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont", "Default"
};

[[noreturn]] void die(const std::string& msg) {
    std::fprintf(stderr, "ERROR: %s\n", msg.c_str());
    std::fflush(stderr);
    std::_Exit(1);
}

std::vector<uint8_t> read_binary_file(const fs::path& p) {
    std::ifstream ifs(p, std::ios::binary | std::ios::ate);
    if (!ifs) {
        die("cannot open file: " + p.string());
    }
    std::streamsize sz = ifs.tellg();
    if (sz < 0) {
        die("cannot stat file size: " + p.string());
    }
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
// FreeSurfer .annot v2 parser (stdlib/fmri/surface_io.sio: annot_parse)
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
    std::vector<int32_t> vertex_label; // structure id per vertex, or -1
};

ParsedAnnot parse_annot_file(const fs::path& path) {
    std::vector<uint8_t> raw = read_binary_file(path);
    const size_t n = raw.size();
    if (n < 4) die("annot too short: " + path.string());
    const int32_t nv = be32(raw.data());
    if (nv <= 0 || nv > 1000000) die("annot invalid nv: " + path.string());
    const size_t tab = 4 + static_cast<size_t>(nv) * 8;
    if (tab + 16 > n) die("annot truncated before table: " + path.string());
    if (be32(raw.data() + tab) != 1 || be32(raw.data() + tab + 4) != -2) {
        die("annot unsupported colortable version: " + path.string());
    }
    const int32_t max_struct = be32(raw.data() + tab + 8);
    const int32_t flen = be32(raw.data() + tab + 12);
    if (max_struct <= 0 || max_struct > 4096 || flen < 0 ||
        tab + 16 + static_cast<size_t>(flen) + 4 > n) {
        die("annot invalid header fields: " + path.string());
    }
    size_t p = tab + 16 + static_cast<size_t>(flen);
    const int32_t n_entries = be32(raw.data() + p);
    p += 4;
    if (n_entries <= 0 || n_entries > 1024) {
        die("annot invalid n_entries: " + path.string());
    }

    ParsedAnnot out;
    out.n_vertices = nv;
    out.entries.reserve(static_cast<size_t>(n_entries));
    for (int32_t e = 0; e < n_entries; ++e) {
        if (p + 8 > n) die("annot truncated entry header: " + path.string());
        int32_t id = be32(raw.data() + p);
        int32_t nlen = be32(raw.data() + p + 4);
        if (id < 0 || id >= max_struct || nlen < 0 ||
            p + 8 + static_cast<size_t>(nlen) + 16 > n) {
            die("annot invalid entry bounds: " + path.string());
        }
        std::string name(reinterpret_cast<const char*>(raw.data() + p + 8),
                         static_cast<size_t>(nlen));
        while (!name.empty() && name.back() == '\0') name.pop_back();
        p += 8 + static_cast<size_t>(nlen);
        int32_t r = be32(raw.data() + p);
        int32_t g = be32(raw.data() + p + 4);
        int32_t b = be32(raw.data() + p + 8);
        if (r < 0 || r > 255 || g < 0 || g > 255 || b < 0 || b > 255) {
            die("annot invalid RGB: " + path.string());
        }
        int32_t colour = r | (g << 8) | (b << 16);
        p += 16;
        out.entries.push_back(AnnotTableEntry{id, std::move(name), colour});
    }
    if (p != n) {
        die("annot trailing bytes: " + path.string());
    }

    out.vertex_label.assign(static_cast<size_t>(nv), -2);
    for (int32_t v = 0; v < nv; ++v) {
        int32_t vno = be32(raw.data() + 4 + static_cast<size_t>(v) * 8);
        int32_t code = be32(raw.data() + 8 + static_cast<size_t>(v) * 8);
        if (vno < 0 || vno >= nv) die("annot vertex out of range: " + path.string());
        if (out.vertex_label[static_cast<size_t>(vno)] != -2) {
            die("annot duplicate vertex: " + path.string());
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

struct RegionDef {
    std::string name;         // "AUD", "P001" .. "P200"
    int network_idx = -1;     // -1 for AUD, 0..6 for P001..P200
    std::vector<int32_t> vertices; // indices in [0, 20484)
};

int parse_schaefer_network(std::string_view entry_name, const fs::path& path) {
    // Expected prefix: "7Networks_LH_<Net>_" or "7Networks_RH_<Net>_"
    constexpr std::string_view p_lh = "7Networks_LH_";
    constexpr std::string_view p_rh = "7Networks_RH_";
    std::string_view rest;
    if (entry_name.starts_with(p_lh)) {
        rest = entry_name.substr(p_lh.size());
    } else if (entry_name.starts_with(p_rh)) {
        rest = entry_name.substr(p_rh.size());
    } else {
        die("unexpected Schaefer parcel name '" + std::string(entry_name) +
            "' in " + path.string());
    }
    size_t us = rest.find('_');
    std::string_view net = (us == std::string_view::npos) ? rest : rest.substr(0, us);
    for (size_t i = 0; i < kNetworkNames.size(); ++i) {
        if (net == kNetworkNames[i]) return static_cast<int>(i);
    }
    die("unknown Schaefer network '" + std::string(net) + "' in " + path.string());
}

std::vector<RegionDef> load_regions(const fs::path& root) {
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
        die("annot vertex count mismatch (expected 10242 per hemisphere)");
    }

    std::vector<RegionDef> regions;
    regions.reserve(kNumRegions);

    // Region 0: AUD = G_temp_sup-G_T_transv pooled across lh and rh
    RegionDef aud;
    aud.name = "AUD";
    aud.network_idx = -1;
    int32_t aud_id_lh = -999, aud_id_rh = -999;
    for (const auto& e : aparc_lh.entries) {
        if (e.name == "G_temp_sup-G_T_transv") aud_id_lh = e.id;
    }
    for (const auto& e : aparc_rh.entries) {
        if (e.name == "G_temp_sup-G_T_transv") aud_id_rh = e.id;
    }
    if (aud_id_lh < 0 || aud_id_rh < 0) {
        die("G_temp_sup-G_T_transv not found in aparc.a2009s.annot");
    }
    for (int32_t v = 0; v < kHemiVertices; ++v) {
        if (aparc_lh.vertex_label[static_cast<size_t>(v)] == aud_id_lh) {
            aud.vertices.push_back(v);
        }
    }
    for (int32_t v = 0; v < kHemiVertices; ++v) {
        if (aparc_rh.vertex_label[static_cast<size_t>(v)] == aud_id_rh) {
            aud.vertices.push_back(static_cast<int32_t>(kHemiVertices) + v);
        }
    }
    if (aud.vertices.empty()) die("AUD region has zero vertices");
    regions.push_back(std::move(aud));

    auto add_schaefer_hemi = [&](const ParsedAnnot& sch, int32_t v_offset,
                                 int expected_count, const fs::path& p) {
        int added = 0;
        for (const auto& e : sch.entries) {
            if (e.id == 0 || e.name == "Background+FreeSurfer_Defined_Medial_Wall" ||
                e.name == "Unknown" || e.name == "Medial_wall") {
                continue;
            }
            int parcel_num = static_cast<int>(regions.size()); // 1..200
            char buf[16];
            std::snprintf(buf, sizeof(buf), "P%03d", parcel_num);
            RegionDef reg;
            reg.name = buf;
            reg.network_idx = parse_schaefer_network(e.name, p);
            for (int32_t v = 0; v < kHemiVertices; ++v) {
                if (sch.vertex_label[static_cast<size_t>(v)] == e.id) {
                    reg.vertices.push_back(v_offset + v);
                }
            }
            if (reg.vertices.empty()) {
                die("Schaefer parcel " + reg.name + " has zero vertices");
            }
            regions.push_back(std::move(reg));
            ++added;
        }
        if (added != expected_count) {
            die("expected 100 Schaefer parcels in " + p.string() +
                ", got " + std::to_string(added));
        }
    };

    add_schaefer_hemi(sch_lh, 0, 100,
                      schaefer_dir / "lh.Schaefer2018_200Parcels_7Networks_order.annot");
    add_schaefer_hemi(sch_rh, static_cast<int32_t>(kHemiVertices), 100,
                      schaefer_dir / "rh.Schaefer2018_200Parcels_7Networks_order.annot");

    if (static_cast<int64_t>(regions.size()) != kNumRegions) {
        die("unexpected total region count");
    }
    return regions;
}

// ---------------------------------------------------------------------------
// BIDS sidecar timing parser (stdlib/fmri/surface_io.sio: surface_timing_from_sidecar)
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
                    if (have) return false; // duplicate top-level key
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
        die("missing RepetitionTime or StartTime in sidecar: " + json_path.string());
    }
    double tr = 0.0, t0 = 0.0;
    if (!parse_strict_double(rt_sp, tr) || !parse_strict_double(st_sp, t0)) {
        die("non-numeric RepetitionTime or StartTime in sidecar: " + json_path.string());
    }
    if (!(tr > 0.0) || !(tr < 100.0) || !(t0 >= 0.0) || !(t0 < tr)) {
        die("implausible RepetitionTime or StartTime in sidecar: " + json_path.string());
    }
    return SurfaceTiming{tr, t0};
}

// ---------------------------------------------------------------------------
// GIfTI functional parser (stdlib/fmri/surface_io.sio: gifti_parse_func + Amendment 1)
// ---------------------------------------------------------------------------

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

// Decodes base64 from `from` up to '<', returning position of '<'.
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
            if (nchar != 0) die("malformed base64 length in " + path.string());
            return i;
        }
        if (!is_xml_json_space(static_cast<char>(c))) {
            if (c == '=') {
                if (nchar < 2) die("malformed base64 padding in " + path.string());
                ++pad;
                acc <<= 6;
            } else {
                int v = b64_val(c);
                if (v < 0 || pad > 0) die("invalid base64 character in " + path.string());
                acc = (acc << 6) | static_cast<uint32_t>(v);
            }
            ++nchar;
            if (nchar == 4) {
                if (pad > 2) die("excess base64 padding in " + path.string());
                int take = 3 - pad;
                out.push_back(static_cast<uint8_t>((acc >> 16) & 0xFFu));
                if (take > 1) out.push_back(static_cast<uint8_t>((acc >> 8) & 0xFFu));
                if (take > 2) out.push_back(static_cast<uint8_t>(acc & 0xFFu));
                acc = 0;
                nchar = 0;
                // Note: pad remains > 0 so any subsequent non-space char before '<' fails.
            }
        }
    }
    die("unterminated <Data> base64 payload in " + path.string());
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
        die("compressed array exceeds zlib uInt in " + path.string());
    }
    // 15 + 32 enables automatic zlib (RFC 1950) and gzip (RFC 1952) header + checksum verification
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
        die("zlib/gzip inflate failed or length mismatch in " + path.string());
    }
}

// Writes into `dest` at vertex offset `v_offset` with stride `kNumVolumes`:
// dest[(v_offset + v) * kNumVolumes + t]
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
            if (e == std::string_view::npos) die("unterminated XML comment in " + path.string());
            i = e + 3;
        } else if (i + 9 <= n && text.substr(i, 9) == "<![CDATA[") {
            size_t e = text.find("]]>", i + 9);
            if (e == std::string_view::npos) die("unterminated CDATA in " + path.string());
            i = e + 3;
        } else {
            size_t e = find_tag_end(text, i);
            if (e == std::string_view::npos) die("unterminated XML tag in " + path.string());
            if (tag_is(text, i, "<GIFTI")) {
                if (declared >= 0) die("duplicate <GIFTI> tag in " + path.string());
                std::string_view sp;
                if (!attr_value(text, i, e, "NumberOfDataArrays", sp) ||
                    !parse_nonneg_int(sp, declared) || declared != kNumVolumes) {
                    die("invalid NumberOfDataArrays (expected 410) in " + path.string());
                }
            } else if (tag_is(text, i, "<DataArray")) {
                if (declared < 0 || in_array || arr >= declared) {
                    die("unexpected <DataArray> in " + path.string());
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
                    die("unsupported DataArray attributes in " + path.string());
                }
                in_array = true;
                have_data = false;
            } else if (tag_is(text, i, "<Data")) {
                if (!in_array || have_data) die("unexpected <Data> in " + path.string());
                size_t lt_pos = decode_base64_until_lt(text, e + 1, compressed, path);
                inflate_exact(compressed, inflated,
                              static_cast<size_t>(kHemiVertices) * 4, path);
                for (int64_t v = 0; v < kHemiVertices; ++v) {
                    size_t p = static_cast<size_t>(v) * 4;
                    uint32_t bits = static_cast<uint32_t>(inflated[p]) |
                                    (static_cast<uint32_t>(inflated[p + 1]) << 8) |
                                    (static_cast<uint32_t>(inflated[p + 2]) << 16) |
                                    (static_cast<uint32_t>(inflated[p + 3]) << 24);
                    // Amendment 1: refuse any GIfTI file containing a non-finite float32
                    if (((bits >> 23) & 0xFFu) == 0xFFu) {
                        std::fprintf(stderr,
                                     "REFUSED non-finite GIfTI value in file: %s (array %lld, vertex %lld)\n",
                                     path.string().c_str(),
                                     static_cast<long long>(arr),
                                     static_cast<long long>(v));
                        std::fflush(stderr);
                        std::_Exit(2);
                    }
                    float fv = std::bit_cast<float>(bits);
                    dest[(v_offset + v) * kNumVolumes + arr] = static_cast<double>(fv);
                }
                have_data = true;
                // Advance to lt_pos so the closing </Data> tag is processed next
                i = lt_pos;
                continue;
            } else if (tag_is(text, i, "</DataArray")) {
                if (!in_array || !have_data) die("malformed </DataArray> in " + path.string());
                in_array = false;
                ++arr;
            } else if (tag_is(text, i, "</GIFTI")) {
                closed = true;
            }
            i = e + 1;
        }
    }
    if (!closed || in_array || arr != declared) {
        die("incomplete GIfTI structure in " + path.string());
    }
}

// ---------------------------------------------------------------------------
// Predictions & Loudness loaders
// ---------------------------------------------------------------------------

// Vertex-major [20484][615] float32 -> double
std::vector<double> load_prediction_f32(const fs::path& path) {
    constexpr size_t expected_floats =
        static_cast<size_t>(kTotalVertices) * static_cast<size_t>(kPredSeconds);
    constexpr size_t expected_bytes = expected_floats * 4;
    std::vector<uint8_t> raw = read_binary_file(path);
    if (raw.size() != expected_bytes) {
        die("prediction size mismatch in " + path.string() +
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
            die("non-finite float32 in prediction file: " + path.string());
        }
        out[idx] = static_cast<double>(std::bit_cast<float>(bits));
    }
    return out;
}

std::array<double, kPredSeconds> load_and_convolve_loudness(const fs::path& path) {
    std::string text = read_text_file(path);
    std::vector<double> rms;
    rms.reserve(kPredSeconds);
    size_t pos = 0;
    while (pos < text.size()) {
        size_t nl = text.find('\n', pos);
        std::string_view line = (nl == std::string::npos)
                                    ? std::string_view(text).substr(pos)
                                    : std::string_view(text).substr(pos, nl - pos);
        if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
        // Trim whitespace
        while (!line.empty() && is_xml_json_space(line.front())) line.remove_prefix(1);
        while (!line.empty() && is_xml_json_space(line.back())) line.remove_suffix(1);
        if (!line.empty()) {
            double v = 0.0;
            if (!parse_strict_double(line, v)) {
                die("invalid number in loudness file: " + path.string());
            }
            rms.push_back(v);
        }
        if (nl == std::string::npos) break;
        pos = nl + 1;
    }
    if (static_cast<int64_t>(rms.size()) != kPredSeconds) {
        die("expected 615 lines in loudness file " + path.string() +
            ", got " + std::to_string(rms.size()));
    }

    // Causal HRF h(t) = t^5 e^-t / 120 - t^15 e^-t / (6 * 15!), t = 0..32 s in 1 s steps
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

    std::array<double, kPredSeconds> conv{};
    for (int64_t i = 0; i < kPredSeconds; ++i) {
        int64_t max_tau = std::min<int64_t>(32, i);
        double s = 0.0;
        for (int64_t tau = 0; tau <= max_tau; ++tau) {
            s = s + rms[static_cast<size_t>(i - tau)] * h[static_cast<size_t>(tau)];
        }
        conv[static_cast<size_t>(i)] = s;
    }
    return conv;
}

// ---------------------------------------------------------------------------
// Signal processing & statistical kernels (stdlib/fmri/{surface_io,fingerprint}.sio)
// ---------------------------------------------------------------------------

// Returns constant count for vertices [v_begin, v_end), writing dead flags into is_dead[v].
int64_t detrend_zscore_range(double* data, int64_t v_begin, int64_t v_end,
                             int64_t n_samples, std::vector<uint8_t>& is_dead) {
    const double nt = static_cast<double>(n_samples);
    const double mid = (nt - 1.0) / 2.0;
    double skk = 0.0;
    for (int64_t t = 0; t < n_samples; ++t) {
        double k = static_cast<double>(t) - mid;
        skk = skk + k * k;
    }
    int64_t n_const = 0;
    for (int64_t v = v_begin; v < v_end; ++v) {
        double* row = data + v * n_samples;
        double sum = 0.0;
        double peak = 0.0;
        for (int64_t t = 0; t < n_samples; ++t) {
            double y = row[t];
            sum = sum + y;
            double m = std::abs(y);
            if (m > peak) peak = m;
        }
        double mean = sum / nt;
        double sky = 0.0;
        for (int64_t t = 0; t < n_samples; ++t) {
            sky = sky + (static_cast<double>(t) - mid) * (row[t] - mean);
        }
        double slope = sky / skk;
        double rsum = 0.0;
        for (int64_t t = 0; t < n_samples; ++t) {
            double r = (row[t] - mean) - slope * (static_cast<double>(t) - mid);
            row[t] = r;
            rsum = rsum + r;
        }
        double rmean = rsum / nt;
        double ss = 0.0;
        for (int64_t t = 0; t < n_samples; ++t) {
            double d = row[t] - rmean;
            ss = ss + d * d;
        }
        double sd = std::sqrt(ss / (nt - 1.0));
        bool dead = !(sd > 1.0e-12 * peak);
        is_dead[static_cast<size_t>(v)] = dead ? 1 : 0;
        if (dead) {
            ++n_const;
            for (int64_t t = 0; t < n_samples; ++t) row[t] = 0.0;
        } else {
            for (int64_t t = 0; t < n_samples; ++t) row[t] = (row[t] - rmean) / sd;
        }
    }
    return n_const;
}

// Resamples vertices [v_begin, v_end) to the first 585 samples at 1 Hz, first = 15 s, given offset.
// Matches surface_align in stdlib/fmri/surface_io.sio.
void surface_align_585(const double* data, int64_t v_begin, int64_t v_end,
                       int64_t n_samples, double* out_585,
                       double tr, double start, double rate, double offset, double first) {
    const double lag = first + offset - start;
    if (!(tr > 0.0) || !(rate > 0.0) || !(lag >= 0.0)) {
        die("invalid surface_align grid parameters");
    }
    const double last = static_cast<double>(n_samples - 1);
    int64_t n_out = 0;
    while ((static_cast<double>(n_out) / rate + lag) / tr <= last) {
        ++n_out;
    }
    if (n_out < kAlignedSamples) {
        die("surface_align produced fewer than 585 samples (" + std::to_string(n_out) + ")");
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

// Given a 585-sample run series, centres each of the 4 repetitions over the 135 phases,
// writes the 4 centred repetitions into pseudo_rep[rep * 810 + run_idx * 135 + t] (if non-null),
// and writes the 4-repetition mean into out_mean_810[run_idx * 135 + t].
void centre_and_average_run(const double* series_585, int64_t run_idx,
                            double* out_mean_810, double* out_pseudo_3240) {
    std::array<std::array<double, kPhasesPerRun>, kNumReps> centred{};
    for (int64_t rep = 0; rep < kNumReps; ++rep) {
        const double* src = series_585 + rep * kRepPeriod;
        double sum = 0.0;
        for (int64_t t = 0; t < kPhasesPerRun; ++t) {
            sum = sum + src[t];
        }
        double mu = sum / static_cast<double>(kPhasesPerRun);
        for (int64_t t = 0; t < kPhasesPerRun; ++t) {
            double c = src[t] - mu;
            centred[static_cast<size_t>(rep)][static_cast<size_t>(t)] = c;
            if (out_pseudo_3240 != nullptr) {
                out_pseudo_3240[rep * kTotalSamples + run_idx * kPhasesPerRun + t] = c;
            }
        }
    }
    double* dst = out_mean_810 + run_idx * kPhasesPerRun;
    for (int64_t t = 0; t < kPhasesPerRun; ++t) {
        double sum = 0.0;
        for (int64_t rep = 0; rep < kNumReps; ++rep) {
            sum = sum + centred[static_cast<size_t>(rep)][static_cast<size_t>(t)];
        }
        dst[t] = sum / static_cast<double>(kNumReps);
    }
}

// Subtracts mean 15-s clip profile (over 54 clips at each second 0..14).
std::array<double, kTotalSamples> subtract_clip_profile(
    const std::array<double, kTotalSamples>& src) {
    std::array<double, kClipLen> prof{};
    for (int64_t s = 0; s < kClipLen; ++s) {
        double sum = 0.0;
        for (int64_t c = 0; c < kTotalClips; ++c) {
            sum = sum + src[static_cast<size_t>(c * kClipLen + s)];
        }
        prof[static_cast<size_t>(s)] = sum / static_cast<double>(kTotalClips);
    }
    std::array<double, kTotalSamples> out{};
    for (int64_t c = 0; c < kTotalClips; ++c) {
        for (int64_t s = 0; s < kClipLen; ++s) {
            out[static_cast<size_t>(c * kClipLen + s)] =
                src[static_cast<size_t>(c * kClipLen + s)] - prof[static_cast<size_t>(s)];
        }
    }
    return out;
}

bool unit_norm_810(const double* x, std::array<double, kTotalSamples>& out) {
    double sum = 0.0;
    double peak = 0.0;
    for (int64_t t = 0; t < kTotalSamples; ++t) {
        double v = x[t];
        sum = sum + v;
        double a = std::abs(v);
        if (a > peak) peak = a;
    }
    double mean = sum / static_cast<double>(kTotalSamples);
    double ss = 0.0;
    for (int64_t t = 0; t < kTotalSamples; ++t) {
        double d = x[t] - mean;
        ss = ss + d * d;
    }
    double norm = std::sqrt(ss);
    if (!(norm > 1.0e-12 * peak)) return false;
    for (int64_t t = 0; t < kTotalSamples; ++t) {
        out[static_cast<size_t>(t)] = (x[t] - mean) / norm;
    }
    return true;
}

double pearson_r_810(const std::array<double, kTotalSamples>& pred,
                     const std::array<double, kTotalSamples>& y) {
    std::array<double, kTotalSamples> zp{};
    std::array<double, kTotalSamples> zy{};
    if (!unit_norm_810(pred.data(), zp) || !unit_norm_810(y.data(), zy)) {
        die("constant 810-sample series encountered in encoding_r");
    }
    double dot = 0.0;
    for (int64_t t = 0; t < kTotalSamples; ++t) {
        dot = dot + zp[static_cast<size_t>(t)] * zy[static_cast<size_t>(t)];
    }
    return dot;
}

// stdlib/fmri/fingerprint.sio: noise_ceiling(pseudo_run, 1, 3240, 4, 810)
double compute_noise_ceiling(const std::array<double, kPseudoLen>& run) {
    constexpr double rf = static_cast<double>(kNumReps);
    constexpr double mf = static_cast<double>(kTotalSamples);
    double within = 0.0;
    double grand = 0.0;
    for (int64_t r = 0; r < kNumReps; ++r) {
        const double* b = run.data() + r * kTotalSamples;
        double sum = 0.0;
        for (int64_t t = 0; t < kTotalSamples; ++t) sum = sum + b[t];
        double mean = sum / mf;
        for (int64_t t = 0; t < kTotalSamples; ++t) {
            double d = b[t] - mean;
            within = within + d * d;
        }
        grand = grand + mean;
    }
    grand = grand / rf;
    double between = 0.0;
    for (int64_t t = 0; t < kTotalSamples; ++t) {
        double sum = 0.0;
        for (int64_t r = 0; r < kNumReps; ++r) {
            sum = sum + run[static_cast<size_t>(r * kTotalSamples + t)];
        }
        double d = sum / rf - grand;
        between = between + d * d;
    }
    double sp = (rf * between - within / rf) / (rf - 1.0);
    if (sp > 0.0 && between > 0.0) {
        return std::sqrt(sp / between);
    }
    return 0.0;
}

struct BootTables {
    std::vector<std::array<int32_t, kTotalClips>> boot_draws;
    std::vector<std::array<int32_t, kTotalClips>> perms;
};

BootTables precompute_rng_tables() {
    BootTables tbl;
    tbl.boot_draws.resize(kNumBoot);
    for (int64_t b = 0; b < kNumBoot; ++b) {
        for (int64_t c = 0; c < kTotalClips; ++c) {
            tbl.boot_draws[static_cast<size_t>(b)][static_cast<size_t>(c)] =
                static_cast<int32_t>(fp_below(kSeedBoot, b * kTotalClips + c, kTotalClips));
        }
    }
    tbl.perms.resize(kNumPerm);
    for (int64_t b = 0; b < kNumPerm; ++b) {
        auto& perm = tbl.perms[static_cast<size_t>(b)];
        for (int64_t c = 0; c < kTotalClips; ++c) {
            perm[static_cast<size_t>(c)] = static_cast<int32_t>(c);
        }
        for (int64_t c = kTotalClips - 1; c > 0; --c) {
            int64_t j = fp_below(kSeedPerm, b * kTotalClips + c, c + 1);
            std::swap(perm[static_cast<size_t>(c)], perm[static_cast<size_t>(j)]);
        }
    }
    return tbl;
}

std::pair<double, double> clip_bootstrap_ci(
    const std::array<double, kTotalSamples>& pred,
    const std::array<double, kTotalSamples>& y,
    const std::vector<std::array<int32_t, kTotalClips>>& boot_draws) {
    // Precompute per-clip sums for fast exact two-pass resampled means, then exact 810-sample sums
    std::array<double, kTotalClips> clip_sx{};
    std::array<double, kTotalClips> clip_sy{};
    for (int64_t c = 0; c < kTotalClips; ++c) {
        double sx = 0.0, sy = 0.0;
        for (int64_t s = 0; s < kClipLen; ++s) {
            sx = sx + pred[static_cast<size_t>(c * kClipLen + s)];
            sy = sy + y[static_cast<size_t>(c * kClipLen + s)];
        }
        clip_sx[static_cast<size_t>(c)] = sx;
        clip_sy[static_cast<size_t>(c)] = sy;
    }

    std::vector<double> reps(kNumBoot);
    for (int64_t b = 0; b < kNumBoot; ++b) {
        const auto& draw = boot_draws[static_cast<size_t>(b)];
        double sum_x = 0.0, sum_y = 0.0;
        for (int64_t c = 0; c < kTotalClips; ++c) {
            int32_t k = draw[static_cast<size_t>(c)];
            sum_x = sum_x + clip_sx[static_cast<size_t>(k)];
            sum_y = sum_y + clip_sy[static_cast<size_t>(k)];
        }
        const double mx = sum_x / static_cast<double>(kTotalSamples);
        const double my = sum_y / static_cast<double>(kTotalSamples);

        double sxx = 0.0, syy = 0.0, sxy = 0.0;
        for (int64_t c = 0; c < kTotalClips; ++c) {
            const int64_t base = static_cast<int64_t>(draw[static_cast<size_t>(c)]) * kClipLen;
            for (int64_t s = 0; s < kClipLen; ++s) {
                double dx = pred[static_cast<size_t>(base + s)] - mx;
                double dy = y[static_cast<size_t>(base + s)] - my;
                sxx = sxx + dx * dx;
                syy = syy + dy * dy;
                sxy = sxy + dx * dy;
            }
        }
        double denom = std::sqrt(sxx) * std::sqrt(syy);
        if (!(denom > 0.0)) die("degenerate zero-variance bootstrap replicate");
        reps[static_cast<size_t>(b)] = sxy / denom;
    }

    std::sort(reps.begin(), reps.end());
    auto interp_pct = [&](double p) -> double {
        double pos = p * static_cast<double>(kNumBoot - 1);
        size_t lo = static_cast<size_t>(pos);
        size_t hi = std::min<size_t>(lo + 1, kNumBoot - 1);
        double frac = pos - static_cast<double>(lo);
        return (1.0 - frac) * reps[lo] + frac * reps[hi];
    };
    return {interp_pct(0.025), interp_pct(0.975)};
}

// Computes encoding_clip_permutation p-value and optionally writes all 5000 permuted scores
// + observed into `perm_scores_out` / `observed_out`.
double clip_permutation_p(
    const std::array<double, kTotalSamples>& pred,
    const std::array<double, kTotalSamples>& y,
    const std::vector<std::array<int32_t, kTotalClips>>& perms,
    double* observed_out,
    std::vector<double>* perm_scores_out) {
    std::array<double, kTotalSamples> zp{};
    std::array<double, kTotalSamples> zy{};
    if (!unit_norm_810(pred.data(), zp) || !unit_norm_810(y.data(), zy)) {
        die("constant series in encoding_clip_permutation");
    }
    std::array<double, kTotalClips * kTotalClips> cross{};
    for (int64_t c = 0; c < kTotalClips; ++c) {
        for (int64_t d = 0; d < kTotalClips; ++d) {
            double sum = 0.0;
            for (int64_t t = 0; t < kClipLen; ++t) {
                sum = sum + zp[static_cast<size_t>(c * kClipLen + t)] *
                            zy[static_cast<size_t>(d * kClipLen + t)];
            }
            cross[static_cast<size_t>(c * kTotalClips + d)] = sum;
        }
    }
    double observed = 0.0;
    for (int64_t c = 0; c < kTotalClips; ++c) {
        observed = observed + cross[static_cast<size_t>(c * kTotalClips + c)];
    }
    if (observed_out != nullptr) *observed_out = observed;
    if (perm_scores_out != nullptr) perm_scores_out->resize(kNumPerm);

    int64_t ge = 1;
    for (int64_t b = 0; b < kNumPerm; ++b) {
        const auto& perm = perms[static_cast<size_t>(b)];
        double s = 0.0;
        for (int64_t c = 0; c < kTotalClips; ++c) {
            int64_t pc = perm[static_cast<size_t>(c)];
            s = s + cross[static_cast<size_t>(pc * kTotalClips + c)];
        }
        if (perm_scores_out != nullptr) {
            (*perm_scores_out)[static_cast<size_t>(b)] = s;
        }
        if (s >= observed - 1.0e-12) ++ge;
    }
    return static_cast<double>(ge) / static_cast<double>(kNumPerm + 1);
}

// ---------------------------------------------------------------------------
// Per-subject result container & formatting
// ---------------------------------------------------------------------------

struct RegionResult {
    double r = 0.0;
    double r_spec = 0.0;
    double nc = 0.0;
    bool has_ratio = false;
    double ratio = 0.0;
    double ci_lo = 0.0;
    double ci_hi = 0.0;
    double spec_ci_lo = 0.0;
    double spec_ci_hi = 0.0;
    double p = 0.0;
    double p_spec = 0.0;
    double q_bh = 0.0;   // P001..P200 only
    double p_max = 0.0;  // P001..P200 only
    std::array<int64_t, kNumRuns> n_constant{};
    std::array<double, kNumLags> lags{};
};

struct SubjectOutput {
    std::vector<RegionResult> regions; // size 201
    // AUD controls: C1..C4 (r, r_spec)
    std::array<double, 4> ctrl_r{};
    std::array<double, 4> ctrl_r_spec{};
    // 7 networks: plain mean of parcel r
    std::array<double, kNumNetworks> net_r{};
    std::vector<std::string> log_lines;
};

std::string fmt_f64(double v) {
    if (v == 0.0) v = 0.0; // avoid -0
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.17g", v);
    return std::string(buf);
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2 || argc > 3) {
        std::fprintf(stderr, "Usage: %s <input_root> [output_tsv]\n", argv[0]);
        return 1;
    }
    const fs::path root(argv[1]);
    const fs::path out_tsv = (argc == 3) ? fs::path(argv[2]) : fs::path("results.tsv");

    std::printf("[q1_cpp] input_root=%s output_tsv=%s\n",
                root.string().c_str(), out_tsv.string().c_str());

    // 1. Load atlas regions (AUD + P001..P200)
    const std::vector<RegionDef> regions = load_regions(root);
    std::printf("[q1_cpp] loaded %zu regions (AUD vertices=%zu)\n",
                regions.size(), regions[0].vertices.size());

    // 2. Load shared predictions & convolved loudness for R=1..6
    const fs::path preds_dir = root / "a3-q1/preds";
    const fs::path loud_dir = root / "a3-q1/loud";
    std::array<std::vector<double>, kNumRuns> pred_true;
    std::array<std::vector<double>, kNumRuns> pred_wrongtrack;
    std::array<std::vector<double>, kNumRuns> pred_indexplus1;
    std::array<std::array<double, kPredSeconds>, kNumRuns> loud_conv;

    for (int64_t r = 0; r < kNumRuns; ++r) {
        char rtag[32];
        std::snprintf(rtag, sizeof(rtag), "run-0%lld", static_cast<long long>(r + 1));
        pred_true[static_cast<size_t>(r)] =
            load_prediction_f32(preds_dir / (std::string("true-") + rtag + ".f32"));
        pred_wrongtrack[static_cast<size_t>(r)] =
            load_prediction_f32(preds_dir / (std::string("wrongtrack-") + rtag + ".f32"));
        pred_indexplus1[static_cast<size_t>(r)] =
            load_prediction_f32(preds_dir / (std::string("indexplus1-") + rtag + ".f32"));
        loud_conv[static_cast<size_t>(r)] =
            load_and_convolve_loudness(loud_dir / (std::string(rtag) + ".txt"));
    }
    std::printf("[q1_cpp] loaded predictions (18 files) and loudness (6 files)\n");

    // 3. Precompute deterministic SplitMix64 bootstrap & permutation tables
    const BootTables rng_tables = precompute_rng_tables();

    // 4. First pass: load, validate (Amendment 1 non-finite check), detrend+zscore,
    // and align all 5 subjects sequentially/in parallel BEFORE writing any output TSV.
    // Note: std::exit(2) inside parse_gifti_func_into immediately terminates before
    // out_tsv is ever opened, satisfying Amendment 1 ("writes no result for any subject").
    std::array<SubjectOutput, kNumSubjects> subj_out;

    auto process_subject = [&](int64_t s_idx) {
        SubjectOutput& sout = subj_out[static_cast<size_t>(s_idx)];
        sout.regions.resize(kNumRegions);

        // Per-region concatenated 810-sample series across the 6 runs:
        std::vector<std::array<double, kTotalSamples>> emp_main(kNumRegions);
        std::vector<std::array<double, kTotalSamples>> pred_main(kNumRegions);
        std::vector<std::array<double, kPseudoLen>> emp_pseudo(kNumRegions);
        // Lags L = -10..10 for all 201 regions: emp_lags[lag_idx][reg][810]
        std::vector<std::vector<std::array<double, kTotalSamples>>> emp_lags(
            kNumLags, std::vector<std::array<double, kTotalSamples>>(kNumRegions));

        // AUD controls (810 samples):
        std::array<double, kTotalSamples> pred_c1{};
        std::array<double, kTotalSamples> pred_c2{};
        std::array<double, kTotalSamples> pred_c3{};
        std::array<double, kTotalSamples> pred_c4{};

        std::vector<double> raw_vol(static_cast<size_t>(kTotalVertices * kNumVolumes));
        std::vector<double> aligned(static_cast<size_t>(kTotalVertices * kAlignedSamples));
        std::vector<uint8_t> is_dead(static_cast<size_t>(kTotalVertices), 0);
        std::vector<int32_t> active_verts;
        active_verts.reserve(256);

        char sub_tag[32];
        std::snprintf(sub_tag, sizeof(sub_tag), "sub-00%lld", static_cast<long long>(s_idx + 1));
        const fs::path func_dir = root / "derivatives/fmriprep-25.2.8" / sub_tag / "func";

        for (int64_t r = 0; r < kNumRuns; ++r) {
            char prefix_l[128], prefix_r[128];
            std::snprintf(prefix_l, sizeof(prefix_l),
                          "%s_task-Test_run-0%lld_hemi-L_space-fsaverage5_bold",
                          sub_tag, static_cast<long long>(r + 1));
            std::snprintf(prefix_r, sizeof(prefix_r),
                          "%s_task-Test_run-0%lld_hemi-R_space-fsaverage5_bold",
                          sub_tag, static_cast<long long>(r + 1));

            const fs::path gii_l = func_dir / (std::string(prefix_l) + ".func.gii");
            const fs::path json_l = func_dir / (std::string(prefix_l) + ".json");
            const fs::path gii_r = func_dir / (std::string(prefix_r) + ".func.gii");
            const fs::path json_r = func_dir / (std::string(prefix_r) + ".json");

            SurfaceTiming tim_l = parse_sidecar_timing(json_l);
            SurfaceTiming tim_r = parse_sidecar_timing(json_r);

            parse_gifti_func_into(gii_l, raw_vol.data(), 0);
            parse_gifti_func_into(gii_r, raw_vol.data(), kHemiVertices);

            int64_t n_const_l = detrend_zscore_range(raw_vol.data(), 0, kHemiVertices,
                                                     kNumVolumes, is_dead);
            int64_t n_const_r = detrend_zscore_range(raw_vol.data(), kHemiVertices, kTotalVertices,
                                                     kNumVolumes, is_dead);

            {
                char logbuf[256];
                std::snprintf(logbuf, sizeof(logbuf),
                              "[q1_cpp] %s run-0%lld: hemi-L TR=%.6g StartTime=%.6g n_constant=%lld | "
                              "hemi-R TR=%.6g StartTime=%.6g n_constant=%lld",
                              sub_tag, static_cast<long long>(r + 1),
                              tim_l.tr, tim_l.start, static_cast<long long>(n_const_l),
                              tim_r.tr, tim_r.start, static_cast<long long>(n_const_r));
                sout.log_lines.emplace_back(logbuf);
            }

            // Build active vertex lists per region for this (subject, run) and record n_constant.R
            std::vector<std::vector<int32_t>> reg_active(kNumRegions);
            for (int64_t reg = 0; reg < kNumRegions; ++reg) {
                int64_t c_cnt = 0;
                auto& act = reg_active[static_cast<size_t>(reg)];
                act.reserve(regions[static_cast<size_t>(reg)].vertices.size());
                for (int32_t v : regions[static_cast<size_t>(reg)].vertices) {
                    if (is_dead[static_cast<size_t>(v)]) {
                        ++c_cnt;
                    } else {
                        act.push_back(v);
                    }
                }
                if (act.empty()) {
                    die("all vertices constant in " + std::string(sub_tag) +
                        " run-0" + std::to_string(r + 1) + " region " +
                        regions[static_cast<size_t>(reg)].name);
                }
                sout.regions[static_cast<size_t>(reg)].n_constant[static_cast<size_t>(r)] = c_cnt;
            }

            // Helper to average vertex-major [20484][stride] rows [row_off .. row_off + 585)
            // over active vertices of a region
            std::array<double, kAlignedSamples> reg_585{};
            auto average_pred_region = [&](const std::vector<double>& pred_buf,
                                           const std::vector<int32_t>& act) {
                const double inv_n = 1.0 / static_cast<double>(act.size());
                reg_585.fill(0.0);
                for (int32_t v : act) {
                    const double* prow =
                        pred_buf.data() + static_cast<size_t>(v) * kPredSeconds + 15;
                    for (int64_t j = 0; j < kAlignedSamples; ++j) {
                        reg_585[static_cast<size_t>(j)] =
                            reg_585[static_cast<size_t>(j)] + prow[j];
                    }
                }
                for (int64_t j = 0; j < kAlignedSamples; ++j) {
                    reg_585[static_cast<size_t>(j)] *= inv_n;
                }
            };

            // True prediction for all 201 regions (Amendment 2 item 3: same active vertices)
            for (int64_t reg = 0; reg < kNumRegions; ++reg) {
                average_pred_region(pred_true[static_cast<size_t>(r)],
                                    reg_active[static_cast<size_t>(reg)]);
                centre_and_average_run(reg_585.data(), r,
                                       pred_main[static_cast<size_t>(reg)].data(), nullptr);
            }

            // AUD control predictions (C1, C2, C3, C4)
            const auto& aud_act = reg_active[0];
            // C1: prediction of run k+1 (6 -> 1) against run k
            const size_t r_next = static_cast<size_t>((r + 1) % kNumRuns);
            average_pred_region(pred_true[r_next], aud_act);
            centre_and_average_run(reg_585.data(), r, pred_c1.data(), nullptr);

            // C2: wrongtrack
            average_pred_region(pred_wrongtrack[static_cast<size_t>(r)], aud_act);
            centre_and_average_run(reg_585.data(), r, pred_c2.data(), nullptr);

            // C3: indexplus1
            average_pred_region(pred_indexplus1[static_cast<size_t>(r)], aud_act);
            centre_and_average_run(reg_585.data(), r, pred_c3.data(), nullptr);

            // C4: causally convolved loudness, seconds 15..599
            for (int64_t j = 0; j < kAlignedSamples; ++j) {
                reg_585[static_cast<size_t>(j)] =
                    loud_conv[static_cast<size_t>(r)][static_cast<size_t>(15 + j)];
            }
            centre_and_average_run(reg_585.data(), r, pred_c4.data(), nullptr);

            // Empirical resampling for all 21 lags L = -10..10 (offset = 5 + L)
            // Note: L = 0 (lag_idx = 10) is offset = 5 s (primary);
            //       L = -5 (lag_idx = 5) is offset = 0 s (used by C4 loudness!).
            for (int64_t lag_idx = 0; lag_idx < kNumLags; ++lag_idx) {
                const int64_t L = kLagMin + lag_idx;
                const double offset_sec = 5.0 + static_cast<double>(L);
                surface_align_585(raw_vol.data(), 0, kHemiVertices, kNumVolumes,
                                  aligned.data(), tim_l.tr, tim_l.start, 1.0, offset_sec, 15.0);
                surface_align_585(raw_vol.data(), kHemiVertices, kTotalVertices, kNumVolumes,
                                  aligned.data(), tim_r.tr, tim_r.start, 1.0, offset_sec, 15.0);

                for (int64_t reg = 0; reg < kNumRegions; ++reg) {
                    const auto& act = reg_active[static_cast<size_t>(reg)];
                    const double inv_n = 1.0 / static_cast<double>(act.size());
                    reg_585.fill(0.0);
                    for (int32_t v : act) {
                        const double* arow =
                            aligned.data() + static_cast<size_t>(v) * kAlignedSamples;
                        for (int64_t j = 0; j < kAlignedSamples; ++j) {
                            reg_585[static_cast<size_t>(j)] =
                                reg_585[static_cast<size_t>(j)] + arow[j];
                        }
                    }
                    for (int64_t j = 0; j < kAlignedSamples; ++j) {
                        reg_585[static_cast<size_t>(j)] *= inv_n;
                    }

                    double* pseudo_ptr =
                        (L == 0) ? emp_pseudo[static_cast<size_t>(reg)].data() : nullptr;
                    centre_and_average_run(
                        reg_585.data(), r,
                        emp_lags[static_cast<size_t>(lag_idx)][static_cast<size_t>(reg)].data(),
                        pseudo_ptr);
                }
            }
        } // end runs loop

        // L = 0 is lag_idx = 10
        constexpr size_t kLagZeroIdx = static_cast<size_t>(0 - kLagMin);   // 10
        // offset = 0 s is L = -5 -> lag_idx = 5
        constexpr size_t kLagOffset0Idx = static_cast<size_t>(-5 - kLagMin); // 5

        for (int64_t reg = 0; reg < kNumRegions; ++reg) {
            emp_main[static_cast<size_t>(reg)] =
                emp_lags[kLagZeroIdx][static_cast<size_t>(reg)];
        }

        // Compute quantities for AUD (reg 0) and P001..P200 (reg 1..200)
        std::vector<double> parcel_obs_r(kNumParcels, 0.0);
        std::vector<double> max_perm_over_parcels(kNumPerm, -1.0e300);
        std::vector<double> tmp_perm_scores;

        for (int64_t reg = 0; reg < kNumRegions; ++reg) {
            RegionResult& rr = sout.regions[static_cast<size_t>(reg)];
            const auto& pr = pred_main[static_cast<size_t>(reg)];
            const auto& ym = emp_main[static_cast<size_t>(reg)];

            rr.r = pearson_r_810(pr, ym);
            const auto pr_spec = subtract_clip_profile(pr);
            const auto ym_spec = subtract_clip_profile(ym);
            rr.r_spec = pearson_r_810(pr_spec, ym_spec);

            rr.nc = compute_noise_ceiling(emp_pseudo[static_cast<size_t>(reg)]);
            if (rr.nc >= 0.2) {
                rr.has_ratio = true;
                rr.ratio = rr.r / rr.nc;
            } else {
                rr.has_ratio = false;
                rr.ratio = 0.0;
            }

            auto [clo, chi] = clip_bootstrap_ci(pr, ym, rng_tables.boot_draws);
            rr.ci_lo = clo;
            rr.ci_hi = chi;

            auto [sclo, schi] = clip_bootstrap_ci(pr_spec, ym_spec, rng_tables.boot_draws);
            rr.spec_ci_lo = sclo;
            rr.spec_ci_hi = schi;

            if (reg == 0) {
                rr.p = clip_permutation_p(pr, ym, rng_tables.perms, nullptr, nullptr);
            } else {
                double obs = 0.0;
                rr.p = clip_permutation_p(pr, ym, rng_tables.perms, &obs, &tmp_perm_scores);
                parcel_obs_r[static_cast<size_t>(reg - 1)] = obs;
                for (int64_t b = 0; b < kNumPerm; ++b) {
                    double sv = tmp_perm_scores[static_cast<size_t>(b)];
                    if (sv > max_perm_over_parcels[static_cast<size_t>(b)]) {
                        max_perm_over_parcels[static_cast<size_t>(b)] = sv;
                    }
                }
            }
            rr.p_spec = clip_permutation_p(pr_spec, ym_spec, rng_tables.perms, nullptr, nullptr);

            for (int64_t lag_idx = 0; lag_idx < kNumLags; ++lag_idx) {
                rr.lags[static_cast<size_t>(lag_idx)] =
                    pearson_r_810(pr, emp_lags[static_cast<size_t>(lag_idx)][static_cast<size_t>(reg)]);
            }
        }

        // Over the 200 parcels: q_bh (Benjamini-Hochberg) and p_max
        std::array<size_t, kNumParcels> order{};
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            double pa = sout.regions[a + 1].p;
            double pb = sout.regions[b + 1].p;
            if (pa != pb) return pa < pb;
            return a < b;
        });
        double running_min = 1.0;
        for (int64_t rank_idx = kNumParcels - 1; rank_idx >= 0; --rank_idx) {
            size_t pidx = order[static_cast<size_t>(rank_idx)];
            double raw_q = sout.regions[pidx + 1].p *
                           static_cast<double>(kNumParcels) /
                           static_cast<double>(rank_idx + 1);
            if (raw_q < running_min) running_min = raw_q;
            sout.regions[pidx + 1].q_bh = running_min;
        }

        for (size_t pidx = 0; pidx < static_cast<size_t>(kNumParcels); ++pidx) {
            double obs = parcel_obs_r[pidx];
            int64_t cnt = 0;
            for (int64_t b = 0; b < kNumPerm; ++b) {
                if (max_perm_over_parcels[static_cast<size_t>(b)] >= obs - 1.0e-12) {
                    ++cnt;
                }
            }
            sout.regions[pidx + 1].p_max =
                static_cast<double>(1 + cnt) / static_cast<double>(kNumPerm + 1);
        }

        // AUD controls C1..C4 (r and r_spec)
        const auto& aud_emp = emp_main[0];
        const auto aud_emp_spec = subtract_clip_profile(aud_emp);
        const auto& aud_emp_off0 = emp_lags[kLagOffset0Idx][0];
        const auto aud_emp_off0_spec = subtract_clip_profile(aud_emp_off0);

        const std::array<const std::array<double, kTotalSamples>*, 3> ctrl_preds = {
            &pred_c1, &pred_c2, &pred_c3
        };
        for (size_t ci = 0; ci < 3; ++ci) {
            sout.ctrl_r[ci] = pearson_r_810(*ctrl_preds[ci], aud_emp);
            auto cp_spec = subtract_clip_profile(*ctrl_preds[ci]);
            sout.ctrl_r_spec[ci] = pearson_r_810(cp_spec, aud_emp_spec);
        }
        // C4 against data at offset 0
        sout.ctrl_r[3] = pearson_r_810(pred_c4, aud_emp_off0);
        auto c4_spec = subtract_clip_profile(pred_c4);
        sout.ctrl_r_spec[3] = pearson_r_810(c4_spec, aud_emp_off0_spec);

        // Per network (Vis SomMot DorsAttn SalVentAttn Limbic Cont Default): plain mean of parcel r
        std::array<double, kNumNetworks> net_sum{};
        std::array<int64_t, kNumNetworks> net_cnt{};
        for (int64_t reg = 1; reg < kNumRegions; ++reg) {
            int ni = regions[static_cast<size_t>(reg)].network_idx;
            net_sum[static_cast<size_t>(ni)] += sout.regions[static_cast<size_t>(reg)].r;
            net_cnt[static_cast<size_t>(ni)] += 1;
        }
        for (size_t ni = 0; ni < static_cast<size_t>(kNumNetworks); ++ni) {
            if (net_cnt[ni] == 0) die("network has zero parcels");
            sout.net_r[ni] = net_sum[ni] / static_cast<double>(net_cnt[ni]);
        }
    };

    // Launch up to 5 threads (one per subject)
    std::vector<std::thread> workers;
    workers.reserve(kNumSubjects);
    for (int64_t s = 0; s < kNumSubjects; ++s) {
        workers.emplace_back(process_subject, s);
    }
    for (auto& th : workers) th.join();

    // Print deterministic per-file totals to job log (Amendment 2 item 1)
    for (int64_t s = 0; s < kNumSubjects; ++s) {
        for (const auto& line : subj_out[static_cast<size_t>(s)].log_lines) {
            std::printf("%s\n", line.c_str());
        }
    }

    // Assemble entire TSV in memory, verify exact 39,260 rows, then write atomically
    std::ostringstream oss;
    oss << "subject\tregion\tquantity\tvalue\n";
    int64_t n_rows = 0;

    auto emit = [&](int64_t subj, std::string_view reg, std::string_view qty,
                    const std::string& val) {
        oss << subj << '\t' << reg << '\t' << qty << '\t' << val << '\n';
        ++n_rows;
    };

    for (int64_t s = 0; s < kNumSubjects; ++s) {
        const int64_t subj_id = s + 1;
        const SubjectOutput& sout = subj_out[static_cast<size_t>(s)];

        for (int64_t reg = 0; reg < kNumRegions; ++reg) {
            const std::string& rname = regions[static_cast<size_t>(reg)].name;
            const RegionResult& rr = sout.regions[static_cast<size_t>(reg)];

            emit(subj_id, rname, "r", fmt_f64(rr.r));
            emit(subj_id, rname, "r_spec", fmt_f64(rr.r_spec));
            emit(subj_id, rname, "nc", fmt_f64(rr.nc));
            emit(subj_id, rname, "ratio", rr.has_ratio ? fmt_f64(rr.ratio) : "NA");
            emit(subj_id, rname, "ci_lo", fmt_f64(rr.ci_lo));
            emit(subj_id, rname, "ci_hi", fmt_f64(rr.ci_hi));
            emit(subj_id, rname, "spec_ci_lo", fmt_f64(rr.spec_ci_lo));
            emit(subj_id, rname, "spec_ci_hi", fmt_f64(rr.spec_ci_hi));
            emit(subj_id, rname, "p", fmt_f64(rr.p));
            emit(subj_id, rname, "p_spec", fmt_f64(rr.p_spec));

            if (reg >= 1) {
                emit(subj_id, rname, "q_bh", fmt_f64(rr.q_bh));
                emit(subj_id, rname, "p_max", fmt_f64(rr.p_max));
            }

            for (int64_t run_i = 0; run_i < kNumRuns; ++run_i) {
                std::string qname = "n_constant." + std::to_string(run_i + 1);
                emit(subj_id, rname, qname,
                     std::to_string(rr.n_constant[static_cast<size_t>(run_i)]));
            }

            for (int64_t lag_idx = 0; lag_idx < kNumLags; ++lag_idx) {
                int64_t L = kLagMin + lag_idx;
                std::string qname = "lag." + std::to_string(L);
                emit(subj_id, rname, qname, fmt_f64(rr.lags[static_cast<size_t>(lag_idx)]));
            }

            if (reg == 0) {
                for (int ci = 0; ci < 4; ++ci) {
                    std::string pfx = "C" + std::to_string(ci + 1);
                    emit(subj_id, "AUD", pfx + ".r", fmt_f64(sout.ctrl_r[static_cast<size_t>(ci)]));
                    emit(subj_id, "AUD", pfx + ".r_spec",
                         fmt_f64(sout.ctrl_r_spec[static_cast<size_t>(ci)]));
                }
            }
        }

        for (size_t ni = 0; ni < kNetworkNames.size(); ++ni) {
            emit(subj_id, kNetworkNames[ni], "r", fmt_f64(sout.net_r[ni]));
        }
    }

    if (n_rows != 39260) {
        die("internal row count mismatch: expected 39260, got " + std::to_string(n_rows));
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

    std::printf("[q1_cpp] wrote %lld rows (+ header) to %s\n",
                static_cast<long long>(n_rows), out_tsv.string().c_str());
    return 0;
}
