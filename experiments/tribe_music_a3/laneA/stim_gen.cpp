// [Sato] A3 Q1 — Lane A, Item 2: C++23 GTZAN stimulus builder and loudness extractor.
// Single C++23 source file, no Python, zero external library dependencies.
//
// Specification (BRIEF-A.md item 2 & CONTRACT.md):
// - Reads sub-001 test run events.tsv (runs 1..6, 41 rows each), strips quotes and whitespace
//   from genre, and verifies all 5 subjects (sub-001..sub-005) have identical test events.
// - Per row: reads BASE/restricted/gtzan/<genre>/<genre>.<track %05d>.wav (22,050 Hz mono PCM16),
//   extracts 330,750 samples starting at llround(start * 22050.0), applies 2-s (44,100-sample)
//   fade-in and fade-out sin(linspace(0, pi/2, 44100)), scales to RMS 0.1 AFTER fades,
//   concatenates the 41 rows (41 * 330,750 = 13,560,750 samples = 615 s at 22,050 Hz),
//   and writes 16-bit PCM WAV ONLY under BASE/restricted/a3-q1-stim/ (mode 0700).
// - Builds three sets: true, wrongtrack (same genre from run k+1, 6->1, keeping that clip's
//   own window; row 0 stays a copy of row 40), and indexplus1 ((track+1) mod 100, advancing to
//   next decodable file with sufficient length for the same window if corrupt or too short,
//   recording every substitution).
// - Writes BASE/a3-q1/loud/run-0R.txt for the true set: per-second RMS across 615 seconds (%.17g).
// - Verifies: 60 distinct test clips; row 0 == row 40; every clip RMS within 1e-3 of 0.1;
//   exact total length; clipped sample counts.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <tuple>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

namespace {

constexpr int kNSubjects = 5;
constexpr int kNRuns = 6;
constexpr int kNRows = 41;
constexpr int kSampleRate = 22050;
constexpr int kClipSamples = 15 * kSampleRate;      // 330,750
constexpr int kFadeSamples = 2 * kSampleRate;       // 44,100
constexpr int kRunSeconds = 615;                    // 41 * 15
constexpr int kRunSamples = kNRows * kClipSamples;  // 13,560,750 (= 615 * 22,050)
constexpr double kTargetRms = 0.1;
constexpr double kPi = 3.141592653589793238462643383279502884;

struct EventRow {
    double onset = 0.0;
    double duration = 0.0;
    std::string genre;
    int track = 0;
    double start = 0.0;
    double end = 0.0;
    std::string start_raw;
};

std::string strip_quotes_and_spaces(const std::string& s) {
    size_t a = 0;
    size_t b = s.size();
    auto is_trim = [](char c) {
        return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\'' || c == '"';
    };
    while (a < b && is_trim(s[a])) {
        ++a;
    }
    while (b > a && is_trim(s[b - 1])) {
        --b;
    }
    std::string out;
    out.reserve(b - a);
    for (size_t i = a; i < b; ++i) {
        if (s[i] != '\'' && s[i] != '"' && s[i] != ' ' && s[i] != '\t' && s[i] != '\r') {
            out.push_back(s[i]);
        }
    }
    return out;
}

std::string read_text_exact(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    if (!in) {
        throw std::runtime_error("Cannot open file: " + p.string());
    }
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

std::vector<std::string> split_tab(const std::string& line) {
    std::vector<std::string> cols;
    size_t start = 0;
    while (start <= line.size()) {
        const size_t pos = line.find('\t', start);
        if (pos == std::string::npos) {
            cols.push_back(line.substr(start));
            break;
        }
        cols.push_back(line.substr(start, pos - start));
        start = pos + 1;
    }
    return cols;
}

std::vector<EventRow> parse_events_tsv(const std::string& content, const std::string& label) {
    std::istringstream iss(content);
    std::string line;
    if (!std::getline(iss, line)) {
        throw std::runtime_error("Empty events.tsv: " + label);
    }
    if (!line.empty() && line.back() == '\r') {
        line.pop_back();
    }
    const auto hdr = split_tab(line);
    int idx_onset = -1, idx_dur = -1, idx_genre = -1, idx_track = -1, idx_start = -1, idx_end = -1;
    for (int i = 0; i < static_cast<int>(hdr.size()); ++i) {
        const std::string h = strip_quotes_and_spaces(hdr[static_cast<size_t>(i)]);
        if (h == "onset") idx_onset = i;
        else if (h == "duration") idx_dur = i;
        else if (h == "genre") idx_genre = i;
        else if (h == "track") idx_track = i;
        else if (h == "start") idx_start = i;
        else if (h == "end") idx_end = i;
    }
    if (idx_onset < 0 || idx_dur < 0 || idx_genre < 0 || idx_track < 0 || idx_start < 0 || idx_end < 0) {
        throw std::runtime_error("Missing required columns in " + label);
    }

    std::vector<EventRow> rows;
    while (std::getline(iss, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (line.empty()) {
            continue;
        }
        const auto cols = split_tab(line);
        const int max_idx = std::max({idx_onset, idx_dur, idx_genre, idx_track, idx_start, idx_end});
        if (static_cast<int>(cols.size()) <= max_idx) {
            throw std::runtime_error("Malformed row in " + label);
        }
        EventRow r;
        r.onset = std::stod(cols[static_cast<size_t>(idx_onset)]);
        r.duration = std::stod(cols[static_cast<size_t>(idx_dur)]);
        r.genre = strip_quotes_and_spaces(cols[static_cast<size_t>(idx_genre)]);
        r.track = std::stoi(strip_quotes_and_spaces(cols[static_cast<size_t>(idx_track)]));
        r.start_raw = strip_quotes_and_spaces(cols[static_cast<size_t>(idx_start)]);
        r.start = std::stod(r.start_raw);
        r.end = std::stod(cols[static_cast<size_t>(idx_end)]);
        if (r.genre.empty() || r.track < 0 || r.track >= 100) {
            throw std::runtime_error("Invalid genre/track in " + label);
        }
        rows.push_back(std::move(r));
    }
    if (static_cast<int>(rows.size()) != kNRows) {
        throw std::runtime_error("Expected 41 rows in " + label + ", found " + std::to_string(rows.size()));
    }
    return rows;
}

uint16_t read_le16(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

uint32_t read_le32(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

void write_le16(uint8_t* p, uint16_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFF);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFF);
}

void write_le32(uint8_t* p, uint32_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFF);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFF);
    p[2] = static_cast<uint8_t>((v >> 16) & 0xFF);
    p[3] = static_cast<uint8_t>((v >> 24) & 0xFF);
}

struct WavDecodeResult {
    bool ok = false;
    std::string reason;
    std::vector<int16_t> samples;
};

WavDecodeResult decode_gtzan_wav(const fs::path& p) {
    WavDecodeResult res;
    std::ifstream in(p, std::ios::binary);
    if (!in) {
        res.reason = "open_failed";
        return res;
    }
    std::vector<uint8_t> raw((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (raw.size() < 44) {
        res.reason = "file_too_small";
        return res;
    }
    if (std::memcmp(raw.data(), "RIFF", 4) != 0 || std::memcmp(raw.data() + 8, "WAVE", 4) != 0) {
        res.reason = "not_riff_wave";
        return res;
    }
    const uint32_t riff_size = read_le32(raw.data() + 4);
    if (static_cast<size_t>(riff_size) + 8 > raw.size()) {
        res.reason = "truncated_riff";
        return res;
    }

    bool have_fmt = false;
    bool have_data = false;
    size_t data_offset = 0;
    size_t data_bytes = 0;
    size_t pos = 12;
    const size_t limit = static_cast<size_t>(riff_size) + 8;

    while (pos + 8 <= limit) {
        const uint8_t* hdr = raw.data() + pos;
        const uint32_t csz = read_le32(hdr + 4);
        if (pos + 8 + static_cast<size_t>(csz) > raw.size()) {
            res.reason = "truncated_chunk";
            return res;
        }
        if (std::memcmp(hdr, "fmt ", 4) == 0) {
            if (csz < 16) {
                res.reason = "fmt_too_short";
                return res;
            }
            const uint16_t audio_fmt = read_le16(hdr + 8);
            const uint16_t channels = read_le16(hdr + 10);
            const uint32_t sr = read_le32(hdr + 12);
            const uint16_t block_align = read_le16(hdr + 20);
            const uint16_t bits = read_le16(hdr + 22);
            if (audio_fmt != 1 || channels != 1 || sr != static_cast<uint32_t>(kSampleRate) ||
                block_align != 2 || bits != 16) {
                res.reason = "unexpected_pcm_format";
                return res;
            }
            have_fmt = true;
        } else if (std::memcmp(hdr, "data", 4) == 0) {
            if ((csz % 2) != 0) {
                res.reason = "odd_data_bytes";
                return res;
            }
            have_data = true;
            data_offset = pos + 8;
            data_bytes = static_cast<size_t>(csz);
        }
        pos += 8 + static_cast<size_t>(csz) + (static_cast<size_t>(csz) & 1);
    }

    if (!have_fmt || !have_data) {
        res.reason = "missing_fmt_or_data";
        return res;
    }

    const size_t n_samp = data_bytes / 2;
    res.samples.resize(n_samp);
    const uint8_t* dp = raw.data() + data_offset;
    for (size_t i = 0; i < n_samp; ++i) {
        res.samples[i] = static_cast<int16_t>(read_le16(dp + 2 * i));
    }
    res.ok = true;
    res.reason = "ok";
    return res;
}

fs::path gtzan_file_path(const fs::path& gtzan_root, const std::string& genre, int track) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%s.%05d.wav", genre.c_str(), track);
    return gtzan_root / genre / buf;
}

void write_pcm16_wav(const fs::path& out_path, const std::vector<int16_t>& samples) {
    const uint32_t data_bytes = static_cast<uint32_t>(samples.size() * 2);
    const uint32_t riff_size = 36 + data_bytes;
    uint8_t hdr[44];
    std::memcpy(hdr + 0, "RIFF", 4);
    write_le32(hdr + 4, riff_size);
    std::memcpy(hdr + 8, "WAVE", 4);
    std::memcpy(hdr + 12, "fmt ", 4);
    write_le32(hdr + 16, 16);
    write_le16(hdr + 20, 1); // PCM
    write_le16(hdr + 22, 1); // mono
    write_le32(hdr + 24, static_cast<uint32_t>(kSampleRate));
    write_le32(hdr + 28, static_cast<uint32_t>(kSampleRate * 2));
    write_le16(hdr + 32, 2);
    write_le16(hdr + 34, 16);
    std::memcpy(hdr + 36, "data", 4);
    write_le32(hdr + 40, data_bytes);

    std::vector<uint8_t> payload(data_bytes);
    for (size_t i = 0; i < samples.size(); ++i) {
        write_le16(payload.data() + 2 * i, static_cast<uint16_t>(samples[i]));
    }

    std::ofstream out(out_path, std::ios::binary);
    if (!out) {
        throw std::runtime_error("Cannot open WAV for writing: " + out_path.string());
    }
    out.write(reinterpret_cast<const char*>(hdr), 44);
    out.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
    out.flush();
    if (!out) {
        throw std::runtime_error("Failed writing WAV: " + out_path.string());
    }
    if (::chmod(out_path.c_str(), 0600) != 0) {
        throw std::runtime_error("chmod 0600 failed on " + out_path.string());
    }
}

std::string fmt17(double v) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.17g", v);
    return std::string(buf);
}

struct ClipSpec {
    std::string genre;
    int track = 0;
    double start = 0.0;
    std::string start_raw;
};

struct SubstitutionRecord {
    int run_1based = 0;
    int row_0based = 0;
    std::string genre;
    int true_track = 0;
    int nominal_plus1 = 0;
    int selected_track = 0;
    double start = 0.0;
    long long start_sample = 0;
    long long end_sample = 0;
    size_t selected_file_samples = 0;
    bool fallback_used = false;
    std::string fallback_notes;
};

} // namespace

int main(int argc, char** argv) {
    try {
        fs::path base = "/orangefs/training/claude/tribe-music";
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--base" && i + 1 < argc) {
                base = argv[++i];
            } else {
                throw std::runtime_error("Unknown argument: " + arg);
            }
        }

        const fs::path ds_root = base / "data/ds003720";
        const fs::path gtzan_root = base / "restricted/gtzan";
        const fs::path stim_out_dir = base / "restricted/a3-q1-stim";
        const fs::path loud_out_dir = base / "a3-q1/loud";
        const fs::path receipt_dir = base / "a3-q1/receipts/laneA";

        // Safety assertion: stimulus WAV output directory must lie under BASE/restricted/a3-q1-stim
        fs::create_directories(stim_out_dir);
        if (::chmod(stim_out_dir.c_str(), 0700) != 0) {
            throw std::runtime_error("chmod 0700 failed on " + stim_out_dir.string());
        }
        fs::create_directories(loud_out_dir);
        fs::create_directories(receipt_dir);

        // 1. Read events.tsv for sub-001 test runs 1..6 and verify all 5 subjects match identically.
        std::array<std::vector<EventRow>, kNRuns> true_events;
        std::set<std::pair<std::string, int>> distinct_test_clips;
        std::array<std::map<std::string, ClipSpec>, kNRuns> run_genre_map;

        for (int r = 0; r < kNRuns; ++r) {
            char rel1[128];
            std::snprintf(rel1, sizeof(rel1), "sub-001/func/sub-001_task-Test_run-%02d_events.tsv", r + 1);
            const std::string ref_txt = read_text_exact(ds_root / rel1);
            const auto rows1 = parse_events_tsv(ref_txt, rel1);

            for (int s = 2; s <= kNSubjects; ++s) {
                char rels[128];
                std::snprintf(rels, sizeof(rels), "sub-%03d/func/sub-%03d_task-Test_run-%02d_events.tsv", s, s, r + 1);
                const std::string s_txt = read_text_exact(ds_root / rels);
                const auto rowss = parse_events_tsv(s_txt, rels);
                for (int i = 0; i < kNRows; ++i) {
                    const auto& a = rows1[static_cast<size_t>(i)];
                    const auto& b = rowss[static_cast<size_t>(i)];
                    if (a.onset != b.onset || a.duration != b.duration || a.genre != b.genre ||
                        a.track != b.track || a.start_raw != b.start_raw) {
                        throw std::runtime_error("Subject mismatch in " + std::string(rels) +
                                                 " at row " + std::to_string(i));
                    }
                }
            }

            // Verify row 0 equals row 40 in true events
            if (rows1[0].genre != rows1[40].genre || rows1[0].track != rows1[40].track ||
                rows1[0].start_raw != rows1[40].start_raw) {
                throw std::runtime_error("Row 0 != Row 40 in run " + std::to_string(r + 1));
            }

            // Populate unique genre -> ClipSpec map for run r (and verify consistency across 4 repetitions)
            for (int i = 0; i < kNRows; ++i) {
                const auto& ev = rows1[static_cast<size_t>(i)];
                if (ev.onset != 15.0 * static_cast<double>(i) || ev.duration != 15.0) {
                    throw std::runtime_error("Unexpected onset/duration in run " + std::to_string(r + 1));
                }
                distinct_test_clips.emplace(ev.genre, ev.track);
                auto it = run_genre_map[static_cast<size_t>(r)].find(ev.genre);
                if (it == run_genre_map[static_cast<size_t>(r)].end()) {
                    run_genre_map[static_cast<size_t>(r)][ev.genre] =
                        ClipSpec{ev.genre, ev.track, ev.start, ev.start_raw};
                } else {
                    if (it->second.track != ev.track || it->second.start_raw != ev.start_raw) {
                        throw std::runtime_error("Inconsistent genre repetition within run " + std::to_string(r + 1));
                    }
                }
            }
            if (run_genre_map[static_cast<size_t>(r)].size() != 10) {
                throw std::runtime_error("Expected 10 distinct genres in run " + std::to_string(r + 1));
            }
            true_events[static_cast<size_t>(r)] = rows1;
        }

        if (distinct_test_clips.size() != 60) {
            throw std::runtime_error("Expected 60 distinct test clips, found " +
                                     std::to_string(distinct_test_clips.size()));
        }

        // Precompute sin(linspace(0, pi/2, 44100)) fade ramp
        std::vector<double> fade_ramp(kFadeSamples);
        for (int k = 0; k < kFadeSamples; ++k) {
            const double theta = (0.5 * kPi * static_cast<double>(k)) / static_cast<double>(kFadeSamples - 1);
            fade_ramp[static_cast<size_t>(k)] = std::sin(theta);
        }

        // Cache decoded GTZAN WAVs so repeated clips/checks decode once
        std::map<std::pair<std::string, int>, WavDecodeResult> wav_cache;
        auto get_wav = [&](const std::string& genre, int track) -> const WavDecodeResult& {
            const auto key = std::make_pair(genre, track);
            auto it = wav_cache.find(key);
            if (it == wav_cache.end()) {
                it = wav_cache.emplace(key, decode_gtzan_wav(gtzan_file_path(gtzan_root, genre, track))).first;
            }
            return it->second;
        };

        // Build ClipSpec schedules [3 sets][6 runs][41 rows]:
        //   0: true
        //   1: wrongtrack (same genre in run k+1, 6 -> 1, keeping that clip's own window; row 0 == row 40)
        //   2: indexplus1 (track+1 mod 100, next decodable file if corrupt or too short, same window)
        const std::array<std::string, 3> set_names = {"true", "wrongtrack", "indexplus1"};
        std::array<std::array<std::array<ClipSpec, kNRows>, kNRuns>, 3> schedules;
        std::vector<SubstitutionRecord> indexplus1_records;

        for (int r = 0; r < kNRuns; ++r) {
            const int next_r = (r + 1) % kNRuns;
            for (int row = 0; row < kNRows; ++row) {
                const auto& ev = true_events[static_cast<size_t>(r)][static_cast<size_t>(row)];
                // true
                schedules[0][static_cast<size_t>(r)][static_cast<size_t>(row)] =
                    ClipSpec{ev.genre, ev.track, ev.start, ev.start_raw};

                // wrongtrack (rows 1..40 from run k+1 by genre; row 0 explicitly copied from row 40 below)
                auto it_wt = run_genre_map[static_cast<size_t>(next_r)].find(ev.genre);
                if (it_wt == run_genre_map[static_cast<size_t>(next_r)].end()) {
                    throw std::runtime_error("Genre " + ev.genre + " missing in next run");
                }
                schedules[1][static_cast<size_t>(r)][static_cast<size_t>(row)] = it_wt->second;

                // indexplus1
                const long long i0 = std::llround(ev.start * static_cast<double>(kSampleRate));
                const long long i1 = i0 + kClipSamples;
                if (i0 < 0) {
                    throw std::runtime_error("Negative start sample");
                }
                const int nominal = (ev.track + 1) % 100;
                int cand = nominal;
                bool found = false;
                std::vector<std::string> skipped_notes;

                for (int step = 0; step < 100; ++step) {
                    cand = (nominal + step) % 100;
                    if (cand == ev.track) {
                        skipped_notes.push_back("track_" + std::to_string(cand) + ":same_as_true");
                        continue;
                    }
                    const auto& w = get_wav(ev.genre, cand);
                    if (!w.ok) {
                        skipped_notes.push_back(ev.genre + "." + std::to_string(cand) + ":corrupt(" + w.reason + ")");
                        continue;
                    }
                    if (static_cast<long long>(w.samples.size()) < i1) {
                        skipped_notes.push_back(ev.genre + "." + std::to_string(cand) + ":too_short(" +
                                                std::to_string(w.samples.size()) + "<" + std::to_string(i1) + ")");
                        continue;
                    }
                    found = true;
                    break;
                }
                if (!found) {
                    throw std::runtime_error("No valid indexplus1 candidate found for " + ev.genre);
                }

                schedules[2][static_cast<size_t>(r)][static_cast<size_t>(row)] =
                    ClipSpec{ev.genre, cand, ev.start, ev.start_raw};

                std::string notes_joined = "direct_plus1";
                if (!skipped_notes.empty()) {
                    notes_joined.clear();
                    for (size_t k = 0; k < skipped_notes.size(); ++k) {
                        if (k > 0) notes_joined += ";";
                        notes_joined += skipped_notes[k];
                    }
                }
                indexplus1_records.push_back(SubstitutionRecord{
                    r + 1,
                    row,
                    ev.genre,
                    ev.track,
                    nominal,
                    cand,
                    ev.start,
                    i0,
                    i1,
                    get_wav(ev.genre, cand).samples.size(),
                    cand != nominal,
                    notes_joined,
                });
            }
            // Enforce and verify row 0 == row 40 in all three sets
            schedules[1][static_cast<size_t>(r)][0] = schedules[1][static_cast<size_t>(r)][40];
            for (int sid = 0; sid < 3; ++sid) {
                const auto& c0 = schedules[static_cast<size_t>(sid)][static_cast<size_t>(r)][0];
                const auto& c40 = schedules[static_cast<size_t>(sid)][static_cast<size_t>(r)][40];
                if (c0.genre != c40.genre || c0.track != c40.track || c0.start_raw != c40.start_raw) {
                    throw std::runtime_error("Schedule row 0 != row 40");
                }
            }
        }

        // Synthesize, write, and re-verify all 18 WAVs + 6 loudness files
        struct RunAudit {
            std::string set_name;
            int run_1based = 0;
            std::string wav_filename;
            size_t total_samples = 0;
            uint64_t clipped_samples = 0;
            double max_clip_rms_err_f64 = 0.0;
            double max_clip_rms_err_wav = 0.0;
            double max_loud_f64_vs_wav_diff = 0.0;
        };
        std::vector<RunAudit> audits;
        uint64_t total_clipped_true = 0;
        uint64_t total_clipped_wt = 0;
        uint64_t total_clipped_ip1 = 0;
        double global_max_clip_rms_err_wav = 0.0;

        for (int sid = 0; sid < 3; ++sid) {
            for (int r = 0; r < kNRuns; ++r) {
                std::vector<double> run_f64(static_cast<size_t>(kRunSamples), 0.0);
                std::vector<int16_t> run_pcm16(static_cast<size_t>(kRunSamples), 0);
                uint64_t run_clipped = 0;
                double max_rms_err_f64 = 0.0;

                for (int row = 0; row < kNRows; ++row) {
                    const auto& cs = schedules[static_cast<size_t>(sid)][static_cast<size_t>(r)][static_cast<size_t>(row)];
                    const auto& wav = get_wav(cs.genre, cs.track);
                    if (!wav.ok) {
                        throw std::runtime_error("Failed decoding required WAV: " + cs.genre + "." +
                                                 std::to_string(cs.track) + " (" + wav.reason + ")");
                    }
                    const long long i0 = std::llround(cs.start * static_cast<double>(kSampleRate));
                    const long long i1 = i0 + kClipSamples;
                    if (i0 < 0 || i1 > static_cast<long long>(wav.samples.size())) {
                        throw std::runtime_error("Window out of bounds for " + cs.genre + "." +
                                                 std::to_string(cs.track));
                    }

                    std::vector<double> clip(static_cast<size_t>(kClipSamples));
                    for (int i = 0; i < kClipSamples; ++i) {
                        clip[static_cast<size_t>(i)] =
                            static_cast<double>(wav.samples[static_cast<size_t>(i0 + i)]) / 32768.0;
                    }
                    // Apply 44,100-sample sin(linspace(0, pi/2, 44100)) fade-in and fade-out
                    for (int k = 0; k < kFadeSamples; ++k) {
                        clip[static_cast<size_t>(k)] *= fade_ramp[static_cast<size_t>(k)];
                        clip[static_cast<size_t>(kClipSamples - 1 - k)] *= fade_ramp[static_cast<size_t>(k)];
                    }
                    // Scale to RMS 0.1 AFTER fades
                    double ss = 0.0;
                    for (int i = 0; i < kClipSamples; ++i) {
                        ss += clip[static_cast<size_t>(i)] * clip[static_cast<size_t>(i)];
                    }
                    const double rms_before = std::sqrt(ss / static_cast<double>(kClipSamples));
                    if (!(rms_before > 1.0e-12)) {
                        throw std::runtime_error("Zero-RMS clip encountered: " + cs.genre + "." +
                                                 std::to_string(cs.track));
                    }
                    const double scale = kTargetRms / rms_before;
                    double ss_after = 0.0;
                    const size_t base_idx = static_cast<size_t>(row) * static_cast<size_t>(kClipSamples);
                    for (int i = 0; i < kClipSamples; ++i) {
                        const double y = clip[static_cast<size_t>(i)] * scale;
                        run_f64[base_idx + static_cast<size_t>(i)] = y;
                        ss_after += y * y;

                        const long long q = std::llround(y * 32768.0);
                        if (q < -32768LL || q > 32767LL) {
                            ++run_clipped;
                        }
                        const long long qc = std::clamp(q, -32768LL, 32767LL);
                        run_pcm16[base_idx + static_cast<size_t>(i)] = static_cast<int16_t>(qc);
                    }
                    const double rms_f64 = std::sqrt(ss_after / static_cast<double>(kClipSamples));
                    max_rms_err_f64 = std::max(max_rms_err_f64, std::abs(rms_f64 - kTargetRms));
                }

                // Write 16-bit WAV under BASE/restricted/a3-q1-stim/ (mode 0700 dir, 0600 file)
                char wav_name[64];
                std::snprintf(wav_name, sizeof(wav_name), "%s-run-%02d.wav",
                              set_names[static_cast<size_t>(sid)].c_str(), r + 1);
                const fs::path wav_path = stim_out_dir / wav_name;
                write_pcm16_wav(wav_path, run_pcm16);

                // Re-read written WAV from disk and verify checks strictly:
                //   - total length == 41 * 330,750 = 13,560,750 samples
                //   - row 0 audio equals row 40 audio bit-for-bit
                //   - every clip RMS within 1e-3 of 0.1
                const WavDecodeResult reread = decode_gtzan_wav(wav_path);
                if (!reread.ok || static_cast<int>(reread.samples.size()) != kRunSamples) {
                    throw std::runtime_error("Re-read check failed on " + wav_path.string());
                }
                const size_t row40_off = 40ULL * static_cast<size_t>(kClipSamples);
                for (int i = 0; i < kClipSamples; ++i) {
                    if (reread.samples[static_cast<size_t>(i)] !=
                        reread.samples[row40_off + static_cast<size_t>(i)]) {
                        throw std::runtime_error("Bit-exact row 0 == row 40 check failed on " + wav_path.string());
                    }
                }
                double max_rms_err_wav = 0.0;
                for (int row = 0; row < kNRows; ++row) {
                    const size_t off = static_cast<size_t>(row) * static_cast<size_t>(kClipSamples);
                    double ss = 0.0;
                    for (int i = 0; i < kClipSamples; ++i) {
                        const double x = static_cast<double>(reread.samples[off + static_cast<size_t>(i)]) / 32768.0;
                        ss += x * x;
                    }
                    const double rms_w = std::sqrt(ss / static_cast<double>(kClipSamples));
                    const double err = std::abs(rms_w - kTargetRms);
                    if (err > 1.0e-3) {
                        throw std::runtime_error("Clip RMS out of 1e-3 tolerance in " + wav_path.string() +
                                                 " row " + std::to_string(row) + ": " + fmt17(rms_w));
                    }
                    max_rms_err_wav = std::max(max_rms_err_wav, err);
                }
                global_max_clip_rms_err_wav = std::max(global_max_clip_rms_err_wav, max_rms_err_wav);

                double max_loud_diff = 0.0;
                if (sid == 0) {
                    // Write loud/run-0R.txt for the true set: RMS of each of the 615 seconds (%.17g)
                    char loud_name[32];
                    std::snprintf(loud_name, sizeof(loud_name), "run-%02d.txt", r + 1);
                    const fs::path loud_path = loud_out_dir / loud_name;
                    std::ofstream lout(loud_path, std::ios::binary);
                    if (!lout) {
                        throw std::runtime_error("Cannot open loudness output: " + loud_path.string());
                    }
                    for (int sec = 0; sec < kRunSeconds; ++sec) {
                        const size_t soff = static_cast<size_t>(sec) * static_cast<size_t>(kSampleRate);
                        double ss_wav = 0.0;
                        double ss_f64 = 0.0;
                        for (int k = 0; k < kSampleRate; ++k) {
                            const double xw =
                                static_cast<double>(reread.samples[soff + static_cast<size_t>(k)]) / 32768.0;
                            const double xf = run_f64[soff + static_cast<size_t>(k)];
                            ss_wav += xw * xw;
                            ss_f64 += xf * xf;
                        }
                        const double rms_sec_wav = std::sqrt(ss_wav / static_cast<double>(kSampleRate));
                        const double rms_sec_f64 = std::sqrt(ss_f64 / static_cast<double>(kSampleRate));
                        max_loud_diff = std::max(max_loud_diff, std::abs(rms_sec_wav - rms_sec_f64));
                        lout << fmt17(rms_sec_wav) << "\n";
                    }
                    lout.flush();
                    if (!lout) {
                        throw std::runtime_error("Failed writing loudness output: " + loud_path.string());
                    }
                    total_clipped_true += run_clipped;
                } else if (sid == 1) {
                    total_clipped_wt += run_clipped;
                } else {
                    total_clipped_ip1 += run_clipped;
                }

                audits.push_back(RunAudit{
                    set_names[static_cast<size_t>(sid)],
                    r + 1,
                    wav_name,
                    reread.samples.size(),
                    run_clipped,
                    max_rms_err_f64,
                    max_rms_err_wav,
                    max_loud_diff,
                });
            }
        }

        // Write metadata-only audit & indexplus1 substitution tables (no audio payloads) to receipts/laneA
        {
            std::ofstream sub_out(receipt_dir / "stim_indexplus1_substitutions.tsv", std::ios::binary);
            sub_out << "run\trow\tgenre\ttrue_track\tnominal_plus1\tselected_track\tstart\tstart_sample\tend_sample\tselected_total_samples\tfallback_used\tnotes\n";
            int n_fallbacks_rows = 0;
            std::set<std::tuple<std::string, int, int>> unique_fallbacks;
            for (const auto& rec : indexplus1_records) {
                sub_out << rec.run_1based << "\t"
                        << rec.row_0based << "\t"
                        << rec.genre << "\t"
                        << rec.true_track << "\t"
                        << rec.nominal_plus1 << "\t"
                        << rec.selected_track << "\t"
                        << fmt17(rec.start) << "\t"
                        << rec.start_sample << "\t"
                        << rec.end_sample << "\t"
                        << rec.selected_file_samples << "\t"
                        << (rec.fallback_used ? "yes" : "no") << "\t"
                        << rec.fallback_notes << "\n";
                if (rec.fallback_used) {
                    ++n_fallbacks_rows;
                    unique_fallbacks.emplace(rec.genre, rec.nominal_plus1, rec.selected_track);
                }
            }
            std::cout << "[stim_gen] indexplus1 rows=" << indexplus1_records.size()
                      << " fallback_rows=" << n_fallbacks_rows
                      << " unique_fallbacks=" << unique_fallbacks.size() << "\n";
            for (const auto& rec : indexplus1_records) {
                if (rec.fallback_used && rec.row_0based >= 1 && rec.row_0based <= 10) {
                    std::cout << "[stim_gen] FALLBACK run-0" << rec.run_1based
                              << " genre=" << rec.genre
                              << " true_track=" << rec.true_track
                              << " nominal_plus1=" << rec.nominal_plus1
                              << " -> selected_track=" << rec.selected_track
                              << " (" << rec.fallback_notes << ")\n";
                }
            }
        }

        {
            std::ofstream aud_out(receipt_dir / "stim_audit.tsv", std::ios::binary);
            aud_out << "set\trun\twav_filename\ttotal_samples\tclipped_samples\tmax_clip_rms_err_f64\tmax_clip_rms_err_wav\tmax_loud_f64_vs_wav_diff\n";
            for (const auto& a : audits) {
                aud_out << a.set_name << "\t"
                        << a.run_1based << "\t"
                        << a.wav_filename << "\t"
                        << a.total_samples << "\t"
                        << a.clipped_samples << "\t"
                        << fmt17(a.max_clip_rms_err_f64) << "\t"
                        << fmt17(a.max_clip_rms_err_wav) << "\t"
                        << fmt17(a.max_loud_f64_vs_wav_diff) << "\n";
            }
        }

        std::cout << "[stim_gen] ANOMALY_NOTE: BRIEF-A.md text states '13,561,500 samples', whereas "
                  << "41 rows * 330,750 samples/row = 615 s * 22,050 Hz = 13,560,750 samples exactly "
                  << "(difference 750 samples = 15 * 50 arithmetic typo in brief). "
                  << "All 18 WAVs have exact length 13,560,750 samples (615.000000 s).\n";
        std::cout << "[stim_gen] CHECKS PASSED: identical_5_subjects=yes distinct_test_clips="
                  << distinct_test_clips.size()
                  << " row0_eq_row40=yes max_clip_rms_err_wav=" << fmt17(global_max_clip_rms_err_wav)
                  << " clipped_true=" << total_clipped_true
                  << " clipped_wrongtrack=" << total_clipped_wt
                  << " clipped_indexplus1=" << total_clipped_ip1 << "\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "[stim_gen] ERROR: " << ex.what() << "\n";
        return 1;
    }
}
