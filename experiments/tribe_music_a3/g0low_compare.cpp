// [Sato] A3: low-signal gate — Result TSV comparator & cell-median reporter (Lane C)
// Usage:
//   1) Compare two G0low TSVs (33-column simulation TSV keyed by (cell, rep) OR 2-column vc TSV
//      keyed by quantity; absolute tolerance <= 1e-9, NA aware; fails on tampered value, missing
//      row, extra row, duplicate key, unsorted (cell, rep), NA mismatch, or bad header):
//        g0low_compare <tsv_a> <tsv_b>
//   2) Compute exact cell medians of G1..G5 (ALL & AUD, Q4 definitions) and J1..J5 for receipt:
//        g0low_compare --medians <results.tsv>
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
constexpr size_t kSimCols = 33;
constexpr size_t kSimValues = 31;

constexpr std::array<std::string_view, kSimCols> kSimHeader = {
    "cell", "rep",
    "ALL.E0", "ALL.ET", "ALL.EL", "ALL.ED",
    "ALL.N1", "ALL.N2", "ALL.N3", "ALL.N4", "ALL.N5",
    "ALL.TX", "ALL.TXI",
    "AUD.E0", "AUD.ET", "AUD.EL", "AUD.ED",
    "AUD.N1", "AUD.N2", "AUD.N3", "AUD.N4", "AUD.N5",
    "AUD.TX", "AUD.TXI",
    "ALL.iself", "ALL.iothers", "AUD.iself", "AUD.iothers",
    "J1", "J2", "J3", "J4", "J5"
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
    bool have_prev = false;
    SimKey prev_key{-1, -1};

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
        if (!parse_int_exact(cols[0], cell) || cell >= 24 ||
            !parse_int_exact(cols[1], rep)) {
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
        if (have_prev && !(prev_key < key)) {
            std::fprintf(stderr,
                         "ERROR: %s:%zu: rows not sorted by (cell, rep): (%d,%d) after (%d,%d)\n",
                         path.c_str(), line_no, cell, rep, prev_key.first, prev_key.second);
            return false;
        }
        have_prev = true;
        prev_key = key;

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

int compare_sim_tsvs(const std::string& path_a, const std::string& path_b) {
    std::map<SimKey, SimRow> tab_a, tab_b;
    if (!load_sim_tsv(path_a, tab_a) || !load_sim_tsv(path_b, tab_b)) {
        return 1;
    }

    bool failed = false;
    size_t missing_in_b = 0;
    size_t missing_in_a = 0;
    size_t total_na_mismatch = 0;
    size_t total_over_tol = 0;
    double global_max_diff = 0.0;
    std::array<ColStats, kSimValues> stats{};

    for (const auto& [k, ra] : tab_a) {
        auto it = tab_b.find(k);
        if (it == tab_b.end()) {
            std::printf("MISSING_IN_B\tcell=%d\trep=%d\n", k.first, k.second);
            ++missing_in_b;
            failed = true;
            continue;
        }
        const SimRow& rb = it->second;
        const std::string key_label =
            std::to_string(k.first) + ":" + std::to_string(k.second);

        for (size_t j = 0; j < kSimValues; ++j) {
            const CellVal& ca = ra.vals[j];
            const CellVal& cb = rb.vals[j];
            ColStats& cs = stats[j];
            const std::string col_name(kSimHeader[j + 2]);

            if (ca.is_na && cb.is_na) {
                ++cs.n_both_na;
            } else if (ca.is_na != cb.is_na) {
                std::printf("NA_MISMATCH\tcell=%d\trep=%d\tcol=%s\tA=%s\tB=%s\n",
                            k.first, k.second, col_name.c_str(),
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
                                k.first, k.second, col_name.c_str(),
                                ca.raw.c_str(), cb.raw.c_str(), diff);
                    ++cs.n_over_tol;
                    ++total_over_tol;
                    failed = true;
                }
            }
        }
    }

    for (const auto& [k, rb] : tab_b) {
        (void)rb;
        if (tab_a.find(k) == tab_a.end()) {
            std::printf("MISSING_IN_A\tcell=%d\trep=%d\n", k.first, k.second);
            ++missing_in_a;
            failed = true;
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

    std::printf("SUMMARY\tmode=sim\trows_a=%zu\trows_b=%zu\tmissing_in_b=%zu\tmissing_in_a=%zu\t"
                "na_mismatch=%zu\texceed_tol=%zu\tglobal_max_abs_diff=%.17g\tstatus=%s\n",
                tab_a.size(), tab_b.size(), missing_in_b, missing_in_a,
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

double median_of(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return 0.5 * (v[(n - 1) / 2] + v[n / 2]);
}

int report_cell_medians(const std::string& path) {
    std::map<SimKey, SimRow> tab;
    if (!load_sim_tsv(path, tab)) return 1;

    constexpr std::array<const char*, 4> kScenNames = {"N", "A", "B", "C"};
    constexpr std::array<const char*, 2> kWNames = {"0.3", "1.0"};
    constexpr std::array<const char*, 3> kRhoNames = {"0", "0.5", "0.75"};

    // Column offsets in SimRow::vals (which starts at kSimHeader[2] = ALL.E0):
    // ALL: E0=0, ET=1, EL=2, ED=3, N1..N5=4..8, TX=9, TXI=10
    // AUD: E0=11, ET=12, EL=13, ED=14, N1..N5=15..19, TX=20, TXI=21
    // E0 iself/iothers: 22..25
    // J1..J5: 26..30

    auto print_g_table = [&](const char* region, size_t off) {
        std::printf("\n### Medians per cell of G1..G5 (%s)\n\n", region);
        std::printf("| cell | scen | w | rho | n_reps | G1 | G2 | G3 | G4 | G5 |\n");
        std::printf("|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");
        for (int c = 0; c < 24; ++c) {
            std::array<std::vector<double>, 5> g_vals;
            size_t n_rows_cell = 0;
            for (const auto& [k, row] : tab) {
                if (k.first != c) continue;
                ++n_rows_cell;
                const auto& v = row.vals;
                bool ok_base = !v[off + 0].is_na && !v[off + 1].is_na &&
                               !v[off + 2].is_na && !v[off + 3].is_na;
                bool ok_n = ok_base && !v[off + 4].is_na && !v[off + 5].is_na &&
                            !v[off + 6].is_na && !v[off + 7].is_na && !v[off + 8].is_na;
                if (ok_base) {
                    const double e0 = v[off + 0].value;
                    const double et = v[off + 1].value;
                    const double el = v[off + 2].value;
                    const double ed = v[off + 3].value;
                    g_vals[0].push_back(el - e0); // G1 = EL - E0
                    g_vals[1].push_back(el - et); // G2 = EL - ET
                    g_vals[3].push_back(el - ed); // G4 = EL - ED
                    g_vals[4].push_back(et - e0); // G5 = ET - E0
                }
                if (ok_n) {
                    const double et = v[off + 1].value;
                    const double mn = 0.2 * (v[off + 4].value + v[off + 5].value +
                                             v[off + 6].value + v[off + 7].value +
                                             v[off + 8].value);
                    g_vals[2].push_back(et - mn); // G3 = ET - mean(N1..N5)
                }
            }
            std::printf("| %d | %s | %s | %s | %zu",
                        c, kScenNames[static_cast<size_t>(c / 6)],
                        kWNames[static_cast<size_t>((c % 6) / 3)],
                        kRhoNames[static_cast<size_t>(c % 3)],
                        n_rows_cell);
            for (size_t gi = 0; gi < 5; ++gi) {
                if (g_vals[gi].empty()) std::printf(" | NA");
                else std::printf(" | %.17g", median_of(g_vals[gi]));
            }
            std::printf(" |\n");
        }
    };

    print_g_table("ALL", 0);
    print_g_table("AUD", 11);

    std::printf("\n### Medians per cell of J1..J5 (AUD)\n\n");
    std::printf("| cell | scen | w | rho | n_reps | n_NA(J1..J5) | J1 | J2 | J3 | J4 | J5 |\n");
    std::printf("|---:|:---:|---:|---:|---:|:---:|---:|---:|---:|---:|---:|\n");
    for (int c = 0; c < 24; ++c) {
        std::array<std::vector<double>, 5> j_vals;
        std::array<size_t, 5> n_na{};
        size_t n_rows_cell = 0;
        for (const auto& [k, row] : tab) {
            if (k.first != c) continue;
            ++n_rows_cell;
            for (size_t s = 0; s < 5; ++s) {
                const CellVal& cv = row.vals[26 + s];
                if (cv.is_na) ++n_na[s];
                else j_vals[s].push_back(cv.value);
            }
        }
        std::printf("| %d | %s | %s | %s | %zu | %zu/%zu/%zu/%zu/%zu",
                    c, kScenNames[static_cast<size_t>(c / 6)],
                    kWNames[static_cast<size_t>((c % 6) / 3)],
                    kRhoNames[static_cast<size_t>(c % 3)],
                    n_rows_cell,
                    n_na[0], n_na[1], n_na[2], n_na[3], n_na[4]);
        for (size_t s = 0; s < 5; ++s) {
            if (j_vals[s].empty()) std::printf(" | NA");
            else std::printf(" | %.17g", median_of(j_vals[s]));
        }
        std::printf(" |\n");
    }

    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::fprintf(stderr,
                     "Usage:\n"
                     "  %s <tsv_a> <tsv_b>\n"
                     "  %s --medians <results.tsv>\n",
                     argv[0], argv[0]);
        return 1;
    }

    if (std::string_view(argv[1]) == "--medians") {
        return report_cell_medians(argv[2]);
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
