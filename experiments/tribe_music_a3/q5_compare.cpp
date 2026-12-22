// [Sato] A3 Q5 — Schema & Result TSV Comparator (Lane C, C++23)
// Mode 1: q5_compare <q5_a.tsv> <q5_b.tsv>
//   Checks the complete Section 6 key schema (2,615 rows), header, duplicates,
//   NA placement, and |a - b| <= 1e-9 (exact 0/1 match for inR). Fails if any
//   key is tampered, missing in one table, missing in BOTH tables, unexpected,
//   or duplicated.
// Mode 2: q5_compare --q4 <q5.tsv> <q4.tsv>
//   Validates <q5.tsv> against the full 2,615-key Q5 schema and compares
//   E0, ET, N1..N5 (idiff, iself, iothers, p, acc, se) and H6 = G3 (plus H6.se = G3.se)
//   on AUD across P5, P4, NR5 against <q4.tsv> within 1e-9.
// Build: g++ -std=c++23 -O2 -ffp-contract=off -Wall -Wextra -Werror q5_compare.cpp -o q5_compare

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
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
            if (cols[2] == "inR") {
                std::fprintf(stderr, "ERROR: %s:%zu: inR cannot be NA\n",
                             path.c_str(), line_no);
                return false;
            }
            ent.is_na = true;
            ent.value = 0.0;
        } else {
            ent.is_na = false;
            if (!parse_double_exact(cols[3], ent.value)) {
                std::fprintf(stderr, "ERROR: %s:%zu: invalid numeric value '%s'\n",
                             path.c_str(), line_no, cols[3].c_str());
                return false;
            }
            if (cols[2] == "inR" && cols[3] != "0" && cols[3] != "1") {
                std::fprintf(stderr, "ERROR: %s:%zu: inR must be 0 or 1, got '%s'\n",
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

// Independently generates the complete 2,615-key schema of CONTRACT.md Section 6.
std::set<Key> build_q5_schema() {
    static constexpr std::array<std::string_view, 3> kVariants = {"P5", "P4", "NR5"};
    static constexpr std::array<std::string_view, 3> kRegions = {"AUD", "AUDR", "AUDQ"};
    static constexpr std::array<std::string_view, 32> kEsts = {
        "E0", "ET", "N1", "N2", "N3", "N4", "N5",
        "L1", "L", "LN1", "LN2", "LN3", "LN4", "LN5",
        "LT", "LTN1", "LTN2", "LTN3", "LTN4", "LTN5",
        "ETo", "No1", "No2", "No3", "No4", "No5",
        "ETa", "Na1", "Na2", "Na3", "Na4", "Na5"
    };
    static constexpr std::array<std::string_view, 5> kPointQtys = {
        "idiff", "iself", "iothers", "p", "acc"
    };
    static constexpr std::array<int, 5> kAud1Based = {15, 16, 44, 116, 117};

    std::set<Key> schema;
    for (std::string_view v : kVariants) {
        const int n_subj = (v == "P4") ? 4 : 5;
        const bool has_se = (v == "P5" || v == "P4");
        for (std::string_view r : kRegions) {
            for (std::string_view e : kEsts) {
                for (std::string_view pq : kPointQtys) {
                    schema.emplace(std::string(v), std::string(r),
                                   std::string(e) + "." + std::string(pq));
                }
                if (has_se) {
                    schema.emplace(std::string(v), std::string(r),
                                   std::string(e) + ".se");
                }
            }
            for (int h = 1; h <= 9; ++h) {
                std::string hname = "H" + std::to_string(h);
                schema.emplace(std::string(v), std::string(r), hname);
                if (has_se) {
                    schema.emplace(std::string(v), std::string(r), hname + ".se");
                }
            }
        }
        // region AUD: <E>.d.S and D6, D7 (plus D6.se, D7.se in P5, P4)
        for (std::string_view e : kEsts) {
            for (int s = 1; s <= n_subj; ++s) {
                schema.emplace(std::string(v), "AUD",
                               std::string(e) + ".d." + std::to_string(s));
            }
        }
        schema.emplace(std::string(v), "AUD", "D6");
        schema.emplace(std::string(v), "AUD", "D7");
        if (has_se) {
            schema.emplace(std::string(v), "AUD", "D6.se");
            schema.emplace(std::string(v), "AUD", "D7.se");
        }
    }

    // variant P5, region Pnnn (the 195 non-AUD parcels): c, and inR
    for (int p = 1; p <= 200; ++p) {
        if (std::find(kAud1Based.begin(), kAud1Based.end(), p) != kAud1Based.end()) {
            continue;
        }
        char pbuf[16];
        std::snprintf(pbuf, sizeof(pbuf), "P%03d", p);
        schema.emplace("P5", pbuf, "c");
        schema.emplace("P5", pbuf, "inR");
    }

    if (schema.size() != 2615) {
        std::fprintf(stderr, "INTERNAL ERROR: expected 2615 schema keys, built %zu\n",
                     schema.size());
        std::_Exit(2);
    }
    return schema;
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

int run_q5_vs_q5(const std::string& path_a, const std::string& path_b) {
    const std::set<Key> schema = build_q5_schema();
    std::map<Key, Entry> tab_a, tab_b;
    if (!load_tsv(path_a, tab_a) || !load_tsv(path_b, tab_b)) {
        return 1;
    }

    constexpr double kTol = 1.0e-9;
    bool failed = false;
    size_t unexpected_in_a = 0;
    size_t unexpected_in_b = 0;
    size_t missing_in_both = 0;
    size_t missing_in_a = 0;
    size_t missing_in_b = 0;
    size_t total_na_mismatch = 0;
    size_t total_over_tol = 0;
    double global_max_diff = 0.0;

    for (const auto& [k, ea] : tab_a) {
        (void)ea;
        if (schema.find(k) == schema.end()) {
            const auto& [var, reg, qty] = k;
            std::printf("UNEXPECTED_IN_A\t%s\t%s\t%s\n",
                        var.c_str(), reg.c_str(), qty.c_str());
            ++unexpected_in_a;
            failed = true;
        }
    }
    for (const auto& [k, eb] : tab_b) {
        (void)eb;
        if (schema.find(k) == schema.end()) {
            const auto& [var, reg, qty] = k;
            std::printf("UNEXPECTED_IN_B\t%s\t%s\t%s\n",
                        var.c_str(), reg.c_str(), qty.c_str());
            ++unexpected_in_b;
            failed = true;
        }
    }

    std::map<std::string, QuantityStats> qstats;

    for (const Key& k : schema) {
        const auto& [var, reg, qty] = k;
        auto ita = tab_a.find(k);
        auto itb = tab_b.find(k);
        if (ita == tab_a.end() && itb == tab_b.end()) {
            std::printf("MISSING_IN_BOTH\t%s\t%s\t%s\n",
                        var.c_str(), reg.c_str(), qty.c_str());
            ++missing_in_both;
            failed = true;
            continue;
        }
        if (ita == tab_a.end()) {
            std::printf("MISSING_IN_A\t%s\t%s\t%s\n",
                        var.c_str(), reg.c_str(), qty.c_str());
            ++missing_in_a;
            failed = true;
            continue;
        }
        if (itb == tab_b.end()) {
            std::printf("MISSING_IN_B\t%s\t%s\t%s\n",
                        var.c_str(), reg.c_str(), qty.c_str());
            ++missing_in_b;
            failed = true;
            continue;
        }

        const Entry& ea = ita->second;
        const Entry& eb = itb->second;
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

            const bool is_exact_flag = (qty == "inR");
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

    std::printf("quantity\tmax_abs_diff\tn_numeric\tn_both_na\tn_na_mismatch\tn_exceed_tol\tworst_key\n");
    for (const auto& [qty, qs] : qstats) {
        std::string worst = qs.n_numeric > 0 ? (qs.worst_var + ":" + qs.worst_reg) : "-";
        std::printf("%s\t%.17g\t%zu\t%zu\t%zu\t%zu\t%s\n",
                    qty.c_str(), qs.max_abs_diff, qs.n_numeric, qs.n_both_na,
                    qs.n_na_mismatch, qs.n_over_tol, worst.c_str());
    }

    std::printf("SUMMARY\tschema_keys=%zu\trows_a=%zu\trows_b=%zu\t"
                "unexpected_a=%zu\tunexpected_b=%zu\tmissing_in_both=%zu\t"
                "missing_in_a=%zu\tmissing_in_b=%zu\tna_mismatch=%zu\t"
                "exceed_tol=%zu\tglobal_max_abs_diff=%.17g\tstatus=%s\n",
                schema.size(), tab_a.size(), tab_b.size(),
                unexpected_in_a, unexpected_in_b, missing_in_both,
                missing_in_a, missing_in_b, total_na_mismatch,
                total_over_tol, global_max_diff,
                failed ? "FAIL" : "PASS");

    return failed ? 1 : 0;
}

int run_q5_vs_q4(const std::string& path_q5, const std::string& path_q4) {
    const std::set<Key> q5_schema = build_q5_schema();
    std::map<Key, Entry> tab_q5, tab_q4;
    if (!load_tsv(path_q5, tab_q5) || !load_tsv(path_q4, tab_q4)) {
        return 1;
    }

    constexpr double kTol = 1.0e-9;
    bool failed = false;
    size_t schema_errors_q5 = 0;

    // Validate Q5 table against the full 2,615-key Q5 schema first
    for (const auto& [k, e] : tab_q5) {
        (void)e;
        if (q5_schema.find(k) == q5_schema.end()) {
            const auto& [var, reg, qty] = k;
            std::printf("UNEXPECTED_IN_Q5\t%s\t%s\t%s\n",
                        var.c_str(), reg.c_str(), qty.c_str());
            ++schema_errors_q5;
            failed = true;
        }
    }
    for (const Key& k : q5_schema) {
        if (tab_q5.find(k) == tab_q5.end()) {
            const auto& [var, reg, qty] = k;
            std::printf("MISSING_IN_Q5_SCHEMA\t%s\t%s\t%s\n",
                        var.c_str(), reg.c_str(), qty.c_str());
            ++schema_errors_q5;
            failed = true;
        }
    }

    // Build the 124 Q5 <-> Q4 AUD overlap pairs (E0, ET, N1..N5 {idiff, iself, iothers, p, acc, se} + H6 = G3)
    static constexpr std::array<std::string_view, 3> kVariants = {"P5", "P4", "NR5"};
    static constexpr std::array<std::string_view, 7> kOverlapEsts = {
        "E0", "ET", "N1", "N2", "N3", "N4", "N5"
    };
    static constexpr std::array<std::string_view, 5> kPointQtys = {
        "idiff", "iself", "iothers", "p", "acc"
    };

    struct OverlapPair {
        Key k5;
        Key k4;
        std::string label;
    };
    std::vector<OverlapPair> pairs;
    pairs.reserve(124);
    for (std::string_view v : kVariants) {
        const bool has_se = (v == "P5" || v == "P4");
        for (std::string_view e : kOverlapEsts) {
            for (std::string_view pq : kPointQtys) {
                std::string q = std::string(e) + "." + std::string(pq);
                pairs.push_back(OverlapPair{
                    Key{std::string(v), "AUD", q},
                    Key{std::string(v), "AUD", q},
                    q
                });
            }
            if (has_se) {
                std::string q = std::string(e) + ".se";
                pairs.push_back(OverlapPair{
                    Key{std::string(v), "AUD", q},
                    Key{std::string(v), "AUD", q},
                    q
                });
            }
        }
        pairs.push_back(OverlapPair{
            Key{std::string(v), "AUD", "H6"},
            Key{std::string(v), "AUD", "G3"},
            "H6==G3"
        });
        if (has_se) {
            pairs.push_back(OverlapPair{
                Key{std::string(v), "AUD", "H6.se"},
                Key{std::string(v), "AUD", "G3.se"},
                "H6.se==G3.se"
            });
        }
    }

    size_t missing_in_q5 = 0;
    size_t missing_in_q4 = 0;
    size_t total_na_mismatch = 0;
    size_t total_over_tol = 0;
    double global_max_diff = 0.0;
    std::map<std::string, QuantityStats> qstats;

    for (const auto& op : pairs) {
        const auto& [var, reg, qty5] = op.k5;
        const auto& [var4, reg4, qty4] = op.k4;
        (void)var4;
        (void)reg4;
        auto it5 = tab_q5.find(op.k5);
        auto it4 = tab_q4.find(op.k4);
        if (it5 == tab_q5.end()) {
            std::printf("MISSING_IN_Q5\t%s\t%s\t%s\n", var.c_str(), reg.c_str(), qty5.c_str());
            ++missing_in_q5;
            failed = true;
            continue;
        }
        if (it4 == tab_q4.end()) {
            std::printf("MISSING_IN_Q4\t%s\t%s\t%s\n", var.c_str(), reg.c_str(), qty4.c_str());
            ++missing_in_q4;
            failed = true;
            continue;
        }
        const Entry& e5 = it5->second;
        const Entry& e4 = it4->second;
        QuantityStats& qs = qstats[op.label];
        if (e5.is_na && e4.is_na) {
            ++qs.n_both_na;
        } else if (e5.is_na != e4.is_na) {
            std::printf("NA_MISMATCH\t%s\t%s\t%s\tQ5=%s\tQ4=%s\n",
                        var.c_str(), reg.c_str(), op.label.c_str(),
                        e5.raw.c_str(), e4.raw.c_str());
            ++qs.n_na_mismatch;
            ++total_na_mismatch;
            failed = true;
        } else {
            double diff = std::abs(e5.value - e4.value);
            if (qs.n_numeric == 0 || diff > qs.max_abs_diff) {
                qs.max_abs_diff = diff;
                qs.worst_var = var;
                qs.worst_reg = reg;
            }
            ++qs.n_numeric;
            if (diff > global_max_diff) global_max_diff = diff;
            if (!(diff <= kTol)) {
                std::printf("EXCEED_TOL\t%s\t%s\t%s\tQ5=%s\tQ4=%s\tdiff=%.17g\n",
                            var.c_str(), reg.c_str(), op.label.c_str(),
                            e5.raw.c_str(), e4.raw.c_str(), diff);
                ++qs.n_over_tol;
                ++total_over_tol;
                failed = true;
            }
        }
    }

    std::printf("quantity\tmax_abs_diff\tn_numeric\tn_both_na\tn_na_mismatch\tn_exceed_tol\tworst_key\n");
    for (const auto& [qty, qs] : qstats) {
        std::string worst = qs.n_numeric > 0 ? (qs.worst_var + ":" + qs.worst_reg) : "-";
        std::printf("%s\t%.17g\t%zu\t%zu\t%zu\t%zu\t%s\n",
                    qty.c_str(), qs.max_abs_diff, qs.n_numeric, qs.n_both_na,
                    qs.n_na_mismatch, qs.n_over_tol, worst.c_str());
    }

    std::printf("SUMMARY_Q4_OVERLAP\toverlap_keys=%zu\tq5_rows=%zu\tq4_rows=%zu\t"
                "q5_schema_errors=%zu\tmissing_in_q5=%zu\tmissing_in_q4=%zu\t"
                "na_mismatch=%zu\texceed_tol=%zu\tglobal_max_abs_diff=%.17g\tstatus=%s\n",
                pairs.size(), tab_q5.size(), tab_q4.size(),
                schema_errors_q5, missing_in_q5, missing_in_q4,
                total_na_mismatch, total_over_tol, global_max_diff,
                failed ? "FAIL" : "PASS");

    return failed ? 1 : 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 3) {
        return run_q5_vs_q5(argv[1], argv[2]);
    }
    if (argc == 4 && std::string_view(argv[1]) == "--q4") {
        return run_q5_vs_q4(argv[2], argv[3]);
    }
    std::fprintf(stderr,
                 "Usage:\n"
                 "  %s <q5_a.tsv> <q5_b.tsv>\n"
                 "  %s --q4 <q5.tsv> <q4.tsv>\n",
                 argv[0], argv[0]);
    return 1;
}
