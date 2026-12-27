// [Sato] A3: low-signal gate — Result TSV comparator (Lane C, Amendment 1)
// Usage:
//   g0low_compare <tsv_a> <tsv_b>
// Supports:
//   - 37-column simulation TSVs keyed by (cell, rep) (CONTRACT.md §5 + AMENDMENT-1.md),
//     including cross-lane comparison between a 4,800-row table (replicates 0..199) and a
//     480-row Lane S table (replicates 0..19 of every cell): compares on the 480 shared keys,
//     fails on any missing or extra key inside each table's expected range, fails on duplicate
//     keys, bad headers, invalid numbers, NA mismatches (NA equals only NA), or |diff| > 1e-9.
//   - 2-column vc TSVs (header: quantity\tvalue) with exact key-set match, NA awareness, and
//     |diff| <= 1e-9.
// Build: g++ -std=c++23 -O2 -ffp-contract=off -static -Wall -Wextra -Werror g0low_compare.cpp -o compare

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

constexpr double kTol = 1.0e-9;
constexpr int kNumCells = 24;
constexpr int kShortReps = 20;
constexpr int kFullReps = 200;
constexpr size_t kSimCols = 37;
constexpr size_t kSimValues = 35;

constexpr std::array<std::string_view, kSimCols> kSimHeader = {
    "cell", "rep",
    "ALL.E0", "ALL.ET", "ALL.EL", "ALL.ED",
    "ALL.N1", "ALL.N2", "ALL.N3", "ALL.N4", "ALL.N5",
    "ALL.TX", "ALL.TXI",
    "AUD.E0", "AUD.ET", "AUD.EL", "AUD.ED",
    "AUD.N1", "AUD.N2", "AUD.N3", "AUD.N4", "AUD.N5",
    "AUD.TX", "AUD.TXI",
    "ALL.iself", "ALL.iothers", "AUD.iself", "AUD.iothers",
    "J1", "J2", "J3", "J4", "J5",
    "K1", "K2", "K3", "K4"
};

void split_tabs(const std::string& line, std::vector<std::string>& cols) {
    cols.clear();
    size_t start = 0;
    while (true) {
        size_t tab = line.find('\t', start);
        if (tab == std::string::npos) {
            cols.push_back(line.substr(start));
            break;
        }
        cols.push_back(line.substr(start, tab - start));
        start = tab + 1;
    }
}

bool parse_int_exact(const std::string& s, int& out) {
    if (s.empty()) return false;
    for (char c : s) {
        if (c < '0' || c > '9') return false;
    }
    char* endp = nullptr;
    errno = 0;
    long v = std::strtol(s.c_str(), &endp, 10);
    if (errno != 0 || endp != s.c_str() + s.size() || v < 0 || v > 100000000L) {
        return false;
    }
    out = static_cast<int>(v);
    return true;
}

bool parse_double_exact(const std::string& s, double& out) {
    if (s.empty()) return false;
    for (char c : s) {
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') return false;
    }
    // Reject NaN/Inf spellings that strtod accepts
    for (char c : s) {
        if ((c >= 'a' && c <= 'z' && c != 'e') || (c >= 'A' && c <= 'Z' && c != 'E')) {
            return false;
        }
    }
    char* endp = nullptr;
    errno = 0;
    double v = std::strtod(s.c_str(), &endp);
    if (errno != 0 || endp != s.c_str() + s.size() || !std::isfinite(v)) {
        return false;
    }
    out = v;
    return true;
}

struct CellVal {
    bool is_na = false;
    double value = 0.0;
    std::string raw;
};

using SimKey = std::pair<int, int>; // (cell, rep)

struct SimRow {
    std::array<CellVal, kSimValues> vals{};
    size_t line_no = 0;
};

bool load_sim_tsv(const std::string& path, std::map<SimKey, SimRow>& table) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        std::fprintf(stderr, "ERROR: cannot open TSV: %s\n", path.c_str());
        return false;
    }
    std::string line;
    std::vector<std::string> cols;
    size_t line_no = 0;
    bool saw_header = false;

    while (std::getline(ifs, line)) {
        ++line_no;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;

        split_tabs(line, cols);
        if (cols.size() != kSimCols) {
            std::fprintf(stderr, "ERROR: %s:%zu: expected %zu tab-separated columns, got %zu\n",
                         path.c_str(), line_no, kSimCols, cols.size());
            return false;
        }
        if (!saw_header) {
            for (size_t i = 0; i < kSimCols; ++i) {
                if (cols[i] != kSimHeader[i]) {
                    std::fprintf(stderr,
                                 "ERROR: %s:%zu: column %zu header mismatch ('%s' != '%s')\n",
                                 path.c_str(), line_no, i + 1,
                                 cols[i].c_str(), std::string(kSimHeader[i]).c_str());
                    return false;
                }
            }
            saw_header = true;
            continue;
        }

        int cell = -1, rep = -1;
        if (!parse_int_exact(cols[0], cell) || !parse_int_exact(cols[1], rep)) {
            std::fprintf(stderr, "ERROR: %s:%zu: invalid (cell, rep) = ('%s', '%s')\n",
                         path.c_str(), line_no, cols[0].c_str(), cols[1].c_str());
            return false;
        }

        SimKey key{cell, rep};
        if (table.find(key) != table.end()) {
            std::fprintf(stderr, "ERROR: %s:%zu: duplicate key (cell=%d, rep=%d)\n",
                         path.c_str(), line_no, cell, rep);
            return false;
        }

        SimRow row;
        row.line_no = line_no;
        for (size_t j = 0; j < kSimValues; ++j) {
            const std::string& cell_str = cols[j + 2];
            CellVal cv;
            cv.raw = cell_str;
            if (cell_str == "NA") {
                cv.is_na = true;
                cv.value = 0.0;
            } else {
                cv.is_na = false;
                if (!parse_double_exact(cell_str, cv.value)) {
                    std::fprintf(stderr, "ERROR: %s:%zu: invalid value '%s' in column %s\n",
                                 path.c_str(), line_no, cell_str.c_str(),
                                 std::string(kSimHeader[j + 2]).c_str());
                    return false;
                }
            }
            row.vals[j] = std::move(cv);
        }
        table.emplace(key, std::move(row));
    }

    if (!saw_header || table.empty()) {
        std::fprintf(stderr, "ERROR: %s: empty or header-only simulation TSV\n", path.c_str());
        return false;
    }
    return true;
}

struct ColStats {
    double max_abs_diff = 0.0;
    size_t n_numeric = 0;
    size_t n_both_na = 0;
    size_t n_na_mismatch = 0;
    size_t n_over_tol = 0;
    std::string worst_key = "-";
};

int expected_reps_for_table(const std::map<SimKey, SimRow>& tab) {
    return (tab.size() <= 960) ? kShortReps : kFullReps;
}

void validate_key_range(const char* side,
                        const std::map<SimKey, SimRow>& tab,
                        int expected_reps,
                        size_t& missing_cnt,
                        size_t& extra_cnt,
                        bool& failed) {
    for (int c = 0; c < kNumCells; ++c) {
        for (int r = 0; r < expected_reps; ++r) {
            if (tab.find(SimKey{c, r}) == tab.end()) {
                std::printf("MISSING_KEY\tside=%s\tcell=%d\trep=%d\n", side, c, r);
                ++missing_cnt;
                failed = true;
            }
        }
    }
    for (const auto& [k, row] : tab) {
        (void)row;
        if (k.first < 0 || k.first >= kNumCells || k.second < 0 || k.second >= expected_reps) {
            std::printf("EXTRA_KEY\tside=%s\tcell=%d\trep=%d\n", side, k.first, k.second);
            ++extra_cnt;
            failed = true;
        }
    }
}

int compare_sim_tsvs(const std::string& path_a, const std::string& path_b) {
    std::map<SimKey, SimRow> tab_a, tab_b;
    if (!load_sim_tsv(path_a, tab_a) || !load_sim_tsv(path_b, tab_b)) {
        return 1;
    }

    const int reps_a = expected_reps_for_table(tab_a);
    const int reps_b = expected_reps_for_table(tab_b);
    const int compare_reps = std::min(reps_a, reps_b);

    bool failed = false;
    size_t missing_a = 0, extra_a = 0;
    size_t missing_b = 0, extra_b = 0;
    validate_key_range("A", tab_a, reps_a, missing_a, extra_a, failed);
    validate_key_range("B", tab_b, reps_b, missing_b, extra_b, failed);

    size_t keys_compared = 0;
    size_t total_na_mismatch = 0;
    size_t total_over_tol = 0;
    double global_max_diff = 0.0;
    std::array<ColStats, kSimValues> stats{};

    for (int c = 0; c < kNumCells; ++c) {
        for (int r = 0; r < compare_reps; ++r) {
            SimKey k{c, r};
            auto ita = tab_a.find(k);
            auto itb = tab_b.find(k);
            if (ita == tab_a.end() || itb == tab_b.end()) {
                continue;
            }
            ++keys_compared;
            const SimRow& ra = ita->second;
            const SimRow& rb = itb->second;
            const std::string key_label = std::to_string(c) + ":" + std::to_string(r);

            for (size_t j = 0; j < kSimValues; ++j) {
                const CellVal& ca = ra.vals[j];
                const CellVal& cb = rb.vals[j];
                ColStats& cs = stats[j];
                const std::string col_name(kSimHeader[j + 2]);

                if (ca.is_na && cb.is_na) {
                    ++cs.n_both_na;
                } else if (ca.is_na != cb.is_na) {
                    std::printf("NA_MISMATCH\tcell=%d\trep=%d\tcol=%s\tA=%s\tB=%s\n",
                                c, r, col_name.c_str(),
                                ca.raw.c_str(), cb.raw.c_str());
                    ++cs.n_na_mismatch;
                    ++total_na_mismatch;
                    failed = true;
                } else {
                    const double diff = std::abs(ca.value - cb.value);
                    if (cs.n_numeric == 0 || diff > cs.max_abs_diff) {
                        cs.max_abs_diff = diff;
                        cs.worst_key = key_label;
                    }
                    ++cs.n_numeric;
                    if (diff > global_max_diff) global_max_diff = diff;
                    if (!(diff <= kTol)) {
                        std::printf("EXCEED_TOL\tcell=%d\trep=%d\tcol=%s\tA=%s\tB=%s\tdiff=%.17g\n",
                                    c, r, col_name.c_str(),
                                    ca.raw.c_str(), cb.raw.c_str(), diff);
                        ++cs.n_over_tol;
                        ++total_over_tol;
                        failed = true;
                    }
                }
            }
        }
    }

    std::printf("column\tmax_abs_diff\tn_numeric\tn_both_na\tn_na_mismatch\tn_exceed_tol\tworst_cell_rep\n");
    for (size_t j = 0; j < kSimValues; ++j) {
        const ColStats& cs = stats[j];
        std::printf("%s\t%.17g\t%zu\t%zu\t%zu\t%zu\t%s\n",
                    std::string(kSimHeader[j + 2]).c_str(),
                    cs.max_abs_diff, cs.n_numeric, cs.n_both_na,
                    cs.n_na_mismatch, cs.n_over_tol, cs.worst_key.c_str());
    }

    std::printf("SUMMARY\tmode=sim\trows_a=%zu\trows_b=%zu\texpected_reps_a=%d\texpected_reps_b=%d\t"
                "compared_keys=%zu\tmissing_a=%zu\textra_a=%zu\tmissing_b=%zu\textra_b=%zu\t"
                "na_mismatch=%zu\texceed_tol=%zu\tglobal_max_abs_diff=%.17g\tstatus=%s\n",
                tab_a.size(), tab_b.size(), reps_a, reps_b,
                keys_compared, missing_a, extra_a, missing_b, extra_b,
                total_na_mismatch, total_over_tol, global_max_diff,
                failed ? "FAIL" : "PASS");
    return failed ? 1 : 0;
}

bool load_vc_tsv(const std::string& path, std::map<std::string, CellVal>& table) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        std::fprintf(stderr, "ERROR: cannot open TSV: %s\n", path.c_str());
        return false;
    }
    std::string line;
    std::vector<std::string> cols;
    size_t line_no = 0;
    bool saw_header = false;

    while (std::getline(ifs, line)) {
        ++line_no;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;

        split_tabs(line, cols);
        if (cols.size() != 2) {
            std::fprintf(stderr, "ERROR: %s:%zu: expected 2 tab-separated columns, got %zu\n",
                         path.c_str(), line_no, cols.size());
            return false;
        }
        if (!saw_header) {
            if (cols[0] != "quantity" || cols[1] != "value") {
                std::fprintf(stderr,
                             "ERROR: %s:%zu: unexpected header '%s' (expected 'quantity\\tvalue')\n",
                             path.c_str(), line_no, line.c_str());
                return false;
            }
            saw_header = true;
            continue;
        }
        if (cols[0].empty() || table.find(cols[0]) != table.end()) {
            std::fprintf(stderr, "ERROR: %s:%zu: empty or duplicate quantity '%s'\n",
                         path.c_str(), line_no, cols[0].c_str());
            return false;
        }
        CellVal cv;
        cv.raw = cols[1];
        if (cols[1] == "NA") {
            cv.is_na = true;
            cv.value = 0.0;
        } else {
            cv.is_na = false;
            if (!parse_double_exact(cols[1], cv.value)) {
                std::fprintf(stderr, "ERROR: %s:%zu: invalid numeric value '%s'\n",
                             path.c_str(), line_no, cols[1].c_str());
                return false;
            }
        }
        table.emplace(cols[0], std::move(cv));
    }

    if (!saw_header || table.empty()) {
        std::fprintf(stderr, "ERROR: %s: empty or header-only vc TSV\n", path.c_str());
        return false;
    }
    return true;
}

int compare_vc_tsvs(const std::string& path_a, const std::string& path_b) {
    std::map<std::string, CellVal> tab_a, tab_b;
    if (!load_vc_tsv(path_a, tab_a) || !load_vc_tsv(path_b, tab_b)) {
        return 1;
    }

    bool failed = false;
    size_t missing_in_b = 0;
    size_t missing_in_a = 0;
    size_t na_mismatch = 0;
    size_t over_tol = 0;
    double global_max_diff = 0.0;

    for (const auto& [qty, ca] : tab_a) {
        auto it = tab_b.find(qty);
        if (it == tab_b.end()) {
            std::printf("MISSING_IN_B\t%s\n", qty.c_str());
            ++missing_in_b;
            failed = true;
            continue;
        }
        const CellVal& cb = it->second;
        if (ca.is_na && cb.is_na) {
            continue;
        } else if (ca.is_na != cb.is_na) {
            std::printf("NA_MISMATCH\t%s\tA=%s\tB=%s\n",
                        qty.c_str(), ca.raw.c_str(), cb.raw.c_str());
            ++na_mismatch;
            failed = true;
        } else {
            const double diff = std::abs(ca.value - cb.value);
            if (diff > global_max_diff) global_max_diff = diff;
            if (!(diff <= kTol)) {
                std::printf("EXCEED_TOL\t%s\tA=%s\tB=%s\tdiff=%.17g\n",
                            qty.c_str(), ca.raw.c_str(), cb.raw.c_str(), diff);
                ++over_tol;
                failed = true;
            }
        }
    }

    for (const auto& [qty, cb] : tab_b) {
        (void)cb;
        if (tab_a.find(qty) == tab_a.end()) {
            std::printf("MISSING_IN_A\t%s\n", qty.c_str());
            ++missing_in_a;
            failed = true;
        }
    }

    std::printf("SUMMARY\tmode=vc\trows_a=%zu\trows_b=%zu\tmissing_in_b=%zu\tmissing_in_a=%zu\t"
                "na_mismatch=%zu\texceed_tol=%zu\tglobal_max_abs_diff=%.17g\tstatus=%s\n",
                tab_a.size(), tab_b.size(), missing_in_b, missing_in_a,
                na_mismatch, over_tol, global_max_diff,
                failed ? "FAIL" : "PASS");
    return failed ? 1 : 0;
}

bool peek_first_line(const std::string& path, std::string& first_line) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        std::fprintf(stderr, "ERROR: cannot open file: %s\n", path.c_str());
        return false;
    }
    while (std::getline(ifs, first_line)) {
        if (!first_line.empty() && first_line.back() == '\r') first_line.pop_back();
        if (!first_line.empty()) return true;
    }
    std::fprintf(stderr, "ERROR: empty file: %s\n", path.c_str());
    return false;
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "Usage: %s <tsv_a> <tsv_b>\n", argv[0]);
        return 1;
    }

    std::string hdr_a, hdr_b;
    if (!peek_first_line(argv[1], hdr_a) || !peek_first_line(argv[2], hdr_b)) {
        return 1;
    }
    if (hdr_a != hdr_b) {
        std::fprintf(stderr, "ERROR: header mismatch between %s and %s\n", argv[1], argv[2]);
        return 1;
    }
    if (hdr_a == "quantity\tvalue") {
        return compare_vc_tsvs(argv[1], argv[2]);
    }
    return compare_sim_tsvs(argv[1], argv[2]);
}
