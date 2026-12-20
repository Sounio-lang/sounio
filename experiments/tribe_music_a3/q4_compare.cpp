// [Sato] A3 Q4 — Result TSV comparator (Lane C)
// Reads two Q4 result TSVs (columns: variant, region, quantity, value),
// reports any key missing on either side, any NA mismatch, and the worst
// absolute difference per quantity, and exits 1 if any key is missing,
// NA placement disagrees, or any absolute difference exceeds 1e-9.
// Build: g++ -std=c++23 -O2 -ffp-contract=off -Wall -Wextra -Werror compare.cpp -o compare

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

namespace {

using Key = std::tuple<std::string, std::string, std::string>; // (variant, region, quantity)

struct Entry {
    bool is_na = false;
    double value = 0.0;
    std::string raw;
    size_t line_no = 0;
};

bool parse_double_exact(const std::string& s, double& out) {
    if (s.empty()) return false;
    for (char c : s) {
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') return false;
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

bool load_tsv(const std::string& path, std::map<Key, Entry>& table) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        std::fprintf(stderr, "ERROR: cannot open TSV: %s\n", path.c_str());
        return false;
    }
    std::string line;
    size_t line_no = 0;
    bool saw_header = false;
    while (std::getline(ifs, line)) {
        ++line_no;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;

        std::vector<std::string> cols;
        cols.reserve(4);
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
        if (cols.size() != 4) {
            std::fprintf(stderr, "ERROR: %s:%zu: expected 4 tab-separated columns, got %zu\n",
                         path.c_str(), line_no, cols.size());
            return false;
        }
        if (!saw_header) {
            if (cols[0] != "variant" || cols[1] != "region" ||
                cols[2] != "quantity" || cols[3] != "value") {
                std::fprintf(stderr, "ERROR: %s:%zu: unexpected header '%s' "
                             "(expected 'variant\\tregion\\tquantity\\tvalue')\n",
                             path.c_str(), line_no, line.c_str());
                return false;
            }
            saw_header = true;
            continue;
        }

        Key key{cols[0], cols[1], cols[2]};
        if (table.find(key) != table.end()) {
            std::fprintf(stderr, "ERROR: %s:%zu: duplicate key (%s, %s, %s)\n",
                         path.c_str(), line_no,
                         cols[0].c_str(), cols[1].c_str(), cols[2].c_str());
            return false;
        }

        Entry ent;
        ent.raw = cols[3];
        ent.line_no = line_no;
        if (cols[3] == "NA") {
            ent.is_na = true;
            ent.value = 0.0;
        } else {
            ent.is_na = false;
            if (!parse_double_exact(cols[3], ent.value)) {
                std::fprintf(stderr, "ERROR: %s:%zu: invalid numeric value '%s'\n",
                             path.c_str(), line_no, cols[3].c_str());
                return false;
            }
        }
        table.emplace(std::move(key), std::move(ent));
    }
    if (!saw_header) {
        std::fprintf(stderr, "ERROR: %s: empty TSV (missing header)\n", path.c_str());
        return false;
    }
    return true;
}

struct QuantityStats {
    double max_abs_diff = 0.0;
    size_t n_numeric = 0;
    size_t n_both_na = 0;
    size_t n_na_mismatch = 0;
    size_t n_over_tol = 0;
    std::string worst_var;
    std::string worst_reg;
};

} // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "Usage: %s <tsv_a> <tsv_b>\n", argv[0]);
        return 1;
    }
    const std::string path_a = argv[1];
    const std::string path_b = argv[2];

    std::map<Key, Entry> tab_a, tab_b;
    if (!load_tsv(path_a, tab_a) || !load_tsv(path_b, tab_b)) {
        return 1;
    }

    constexpr double kTol = 1.0e-9;
    bool failed = false;
    size_t missing_in_b = 0;
    size_t missing_in_a = 0;
    size_t total_na_mismatch = 0;
    size_t total_over_tol = 0;
    double global_max_diff = 0.0;

    std::map<std::string, QuantityStats> qstats;

    for (const auto& [k, ea] : tab_a) {
        const auto& [var, reg, qty] = k;
        auto it = tab_b.find(k);
        if (it == tab_b.end()) {
            std::printf("MISSING_IN_B\t%s\t%s\t%s\n",
                        var.c_str(), reg.c_str(), qty.c_str());
            ++missing_in_b;
            failed = true;
            continue;
        }
        const Entry& eb = it->second;
        QuantityStats& qs = qstats[qty];
        if (ea.is_na && eb.is_na) {
            ++qs.n_both_na;
        } else if (ea.is_na != eb.is_na) {
            std::printf("NA_MISMATCH\t%s\t%s\t%s\tA=%s\tB=%s\n",
                        var.c_str(), reg.c_str(), qty.c_str(),
                        ea.raw.c_str(), eb.raw.c_str());
            ++qs.n_na_mismatch;
            ++total_na_mismatch;
            failed = true;
        } else {
            double diff = std::abs(ea.value - eb.value);
            if (qs.n_numeric == 0 || diff > qs.max_abs_diff) {
                qs.max_abs_diff = diff;
                qs.worst_var = var;
                qs.worst_reg = reg;
            }
            ++qs.n_numeric;
            if (diff > global_max_diff) global_max_diff = diff;

            const bool is_exact_flag = (qty == "EL.in_range");
            const double limit = is_exact_flag ? 0.0 : kTol;
            if (!(diff <= limit)) {
                std::printf("EXCEED_TOL\t%s\t%s\t%s\tA=%s\tB=%s\tdiff=%.17g\n",
                            var.c_str(), reg.c_str(), qty.c_str(),
                            ea.raw.c_str(), eb.raw.c_str(), diff);
                ++qs.n_over_tol;
                ++total_over_tol;
                failed = true;
            }
        }
    }

    for (const auto& [k, eb] : tab_b) {
        (void)eb;
        if (tab_a.find(k) == tab_a.end()) {
            const auto& [var, reg, qty] = k;
            std::printf("MISSING_IN_A\t%s\t%s\t%s\n",
                        var.c_str(), reg.c_str(), qty.c_str());
            ++missing_in_a;
            failed = true;
        }
    }

    std::printf("quantity\tmax_abs_diff\tn_numeric\tn_both_na\tn_na_mismatch\tn_exceed_tol\tworst_key\n");
    for (const auto& [qty, qs] : qstats) {
        std::string worst = qs.n_numeric > 0 ? (qs.worst_var + ":" + qs.worst_reg) : "-";
        std::printf("%s\t%.17g\t%zu\t%zu\t%zu\t%zu\t%s\n",
                    qty.c_str(), qs.max_abs_diff, qs.n_numeric, qs.n_both_na,
                    qs.n_na_mismatch, qs.n_over_tol, worst.c_str());
    }

    std::printf("SUMMARY\trows_a=%zu\trows_b=%zu\tmissing_in_b=%zu\tmissing_in_a=%zu\t"
                "na_mismatch=%zu\texceed_tol=%zu\tglobal_max_abs_diff=%.17g\tstatus=%s\n",
                tab_a.size(), tab_b.size(), missing_in_b, missing_in_a,
                total_na_mismatch, total_over_tol, global_max_diff,
                failed ? "FAIL" : "PASS");

    return failed ? 1 : 0;
}
