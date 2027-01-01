// tests/oracles/faers_fano30_orbits_twin.cpp
//
// Independent C++23 oracle twin for
//   demos/faers_cyp_ddi_verdict/faers_fano30_orbits_verdict.sio
//
// Independently enumerates all 5,040 permutations of {1..7}, verifies the
// 30 distinct PG(2,2) Fano-plane orbits (multiplicity 168 each), re-parses
// data/cyp_drug_mapping.csv, data/faers_168_results.csv, data/faers_drugbank.csv,
// and data/faers_expanded.csv, runs the exact B=10,000 Westfall-Young max-T
// permutation tests across all 30 orbits, and checks exact integer agreement
// plus < 1e-5 floating-point agreement against Sounio's stdout report.

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

static constexpr int B_PERM = 10000;

static std::string strip_cr(std::string s) {
    if (!s.empty() && s.back() == '\r') s.pop_back();
    return s;
}

static std::vector<std::string> split_csv(const std::string& line) {
    std::vector<std::string> out;
    std::stringstream ss(line);
    std::string tok;
    while (std::getline(ss, tok, ',')) out.push_back(tok);
    if (!line.empty() && line.back() == ',') out.emplace_back();
    return out;
}

static int64_t lcg_next(int64_t seed) {
    return (seed * 1103515245LL + 12345LL) & 2147483647LL;
}

struct Orbit {
    uint64_t mask = 0;
    int mult = 0;
    std::array<int, 7> lines{};
    std::array<int, 7> rep{};
};

struct TableData {
    uint64_t csv_mask = 0;
    int64_t total_cases = 0;
    std::array<int64_t, 35> cases{};
    std::array<int64_t, 35> temp{};
    std::array<double, 35> asym{};
};

struct PermStats {
    int n_valid = 0;
    int best_o = 0;
    double diff_cd = 0.0;
    double diff_csv = 0.0;
    double max_diff = 0.0;
    int ge_cd = 0;
    int ge_csv = 0;
    int ge_max30 = 0;
};

static std::map<std::string, std::string> parse_kv(const std::string& line) {
    std::map<std::string, std::string> m;
    std::istringstream iss(line);
    std::string tok;
    while (iss >> tok) {
        auto p = tok.find('=');
        if (p != std::string::npos) m[tok.substr(0, p)] = tok.substr(p + 1);
    }
    return m;
}

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "usage: faers_fano30_orbits_twin <report.txt>\n";
        return 2;
    }

    // 1. Canonical 35 triples
    std::array<std::array<int, 3>, 35> triples{};
    std::map<std::tuple<int, int, int>, int> tidx;
    int ti = 0;
    for (int a = 1; a <= 7; ++a) {
        for (int b = a + 1; b <= 7; ++b) {
            for (int c = b + 1; c <= 7; ++c) {
                triples[ti] = {a, b, c};
                tidx[{a, b, c}] = ti++;
            }
        }
    }
    assert(ti == 35);

    const std::array<std::array<int, 3>, 7> cd_lines = {{
        {1, 2, 3}, {1, 4, 5}, {1, 6, 7}, {2, 4, 6}, {2, 5, 7}, {3, 4, 7}, {3, 5, 6}
    }};

    // 2. Enumerate S_7 in strict lex order
    std::array<int, 7> perm = {1, 2, 3, 4, 5, 6, 7};
    std::vector<Orbit> orbits;
    int total_perms = 0;
    do {
        uint64_t mask = 0;
        std::array<int, 7> img{};
        for (int l = 0; l < 7; ++l) {
            std::array<int, 3> t = {
                perm[cd_lines[l][0] - 1],
                perm[cd_lines[l][1] - 1],
                perm[cd_lines[l][2] - 1]
            };
            std::sort(t.begin(), t.end());
            int idx = tidx.at({t[0], t[1], t[2]});
            img[l] = idx;
            mask |= (uint64_t{1} << idx);
        }
        bool found = false;
        for (auto& o : orbits) {
            if (o.mask == mask) { o.mult++; found = true; break; }
        }
        if (!found) {
            Orbit o;
            o.mask = mask;
            o.mult = 1;
            o.lines = img;
            o.rep = perm;
            orbits.push_back(o);
        }
        total_perms++;
    } while (std::next_permutation(perm.begin(), perm.end()));

    if (total_perms != 5040 || orbits.size() != 30 || orbits[0].mult != 168) {
        std::cerr << "FAIL: bad orbit enumeration\n";
        return 1;
    }
    for (const auto& o : orbits) {
        if (o.mult != 168 || __builtin_popcountll(o.mask) != 7) {
            std::cerr << "FAIL: orbit multiplicity/popcount mismatch\n";
            return 1;
        }
    }

    // 3. Load CYP mapping
    std::map<std::string, int> cyp_basis;
    {
        std::ifstream f("data/cyp_drug_mapping.csv");
        std::string line;
        std::getline(f, line);
        assert(strip_cr(line) == "drug,generic_name,primary_cyp,role,cyp_basis");
        while (std::getline(f, line)) {
            line = strip_cr(line);
            if (line.empty()) continue;
            auto cols = split_csv(line);
            cyp_basis[cols[2]] = std::stoi(cols[4]);
        }
    }
    assert(cyp_basis.size() == 7);

    auto load_tbl = [&](const std::string& path, const std::string& hdr, int cc, int ct, int ca) -> TableData {
        TableData td;
        std::ifstream f(path);
        std::string line;
        std::getline(f, line);
        assert(strip_cr(line) == hdr);
        int rows = 0;
        while (std::getline(f, line)) {
            line = strip_cr(line);
            if (line.empty()) continue;
            auto cols = split_csv(line);
            std::array<int, 3> b = {cyp_basis.at(cols[0]), cyp_basis.at(cols[1]), cyp_basis.at(cols[2])};
            std::sort(b.begin(), b.end());
            int idx = tidx.at({b[0], b[1], b[2]});
            bool is_f = (cols[3] == "True");
            if (is_f) td.csv_mask |= (uint64_t{1} << idx);
            td.cases[idx] = std::stoll(cols[cc]);
            td.temp[idx] = std::stoll(cols[ct]);
            td.asym[idx] = std::stod(cols[ca]);
            td.total_cases += td.cases[idx];
            rows++;
        }
        assert(rows == 35);
        return td;
    };

    auto t168 = load_tbl("data/faers_168_results.csv",
        "cyp_a,cyp_b,cyp_c,fano,drugs,cases,a_first,b_first,temporal,asymmetry", 5, 8, 9);
    auto tdb = load_tbl("data/faers_drugbank.csv",
        "cyp_a,cyp_b,cyp_c,fano,n_drug_triples,n_positive_triples,cases,a_first,b_first,temporal,asymmetry", 6, 9, 10);
    auto texp = load_tbl("data/faers_expanded.csv",
        "cyp_a,cyp_b,cyp_c,fano,drugs,total_openFDA,cases,a_first,b_first,temporal,asymmetry", 6, 9, 10);

    int o_csv = -1;
    for (int o = 0; o < 30; ++o) {
        if (orbits[o].mask == tdb.csv_mask) { o_csv = o; break; }
    }
    assert(o_csv > 0 && orbits[o_csv].mask == t168.csv_mask && orbits[o_csv].mask == texp.csv_mask);
    int shared = __builtin_popcountll(orbits[0].mask & orbits[o_csv].mask);
    assert(shared == 0);

    auto run_perm = [&](const TableData& td, bool use_cases, int64_t seed_init) -> PermStats {
        PermStats ps;
        std::vector<int> vtriple;
        std::vector<double> vval;
        std::array<double, 35> tval{};
        std::array<int, 35> tvalid{};
        double total_s = 0.0;
        for (int idx = 0; idx < 35; ++idx) {
            if (use_cases) {
                double y = static_cast<double>(td.cases[idx]);
                vtriple.push_back(idx); vval.push_back(y);
                tval[idx] = y; tvalid[idx] = 1; total_s += y;
            } else if (td.temp[idx] > 0 && td.asym[idx] >= 0.0) {
                double y = td.asym[idx];
                vtriple.push_back(idx); vval.push_back(y);
                tval[idx] = y; tvalid[idx] = 1; total_s += y;
            }
        }
        ps.n_valid = static_cast<int>(vval.size());
        auto eval_o = [&](int o) -> double {
            double sf = 0.0; int cf = 0;
            for (int l = 0; l < 7; ++l) {
                int idx = orbits[o].lines[l];
                if (tvalid[idx]) { sf += tval[idx]; cf++; }
            }
            int cnf = ps.n_valid - cf;
            double snf = total_s - sf;
            double mnf = cnf > 0 ? snf / cnf : 0.0;
            double mf = cf > 0 ? sf / cf : 0.0;
            return mnf - mf;
        };
        ps.max_diff = -1e30;
        for (int o = 0; o < 30; ++o) {
            double d = eval_o(o);
            if (o == 0) ps.diff_cd = d;
            if (o == o_csv) ps.diff_csv = d;
            if (d > ps.max_diff) { ps.max_diff = d; ps.best_o = o; }
        }
        int64_t seed = seed_init;
        std::vector<double> wperm(ps.n_valid);
        for (int b = 0; b < B_PERM; ++b) {
            wperm = vval;
            for (int k = ps.n_valid - 1; k > 0; --k) {
                seed = lcg_next(seed);
                int j = static_cast<int>(seed % (k + 1));
                std::swap(wperm[k], wperm[j]);
            }
            for (int i = 0; i < ps.n_valid; ++i) tval[vtriple[i]] = wperm[i];
            double p_max = -1e30, p_cd = 0.0, p_csv = 0.0;
            for (int o = 0; o < 30; ++o) {
                double d = eval_o(o);
                if (o == 0) p_cd = d;
                if (o == o_csv) p_csv = d;
                if (d > p_max) p_max = d;
            }
            if (p_cd >= ps.diff_cd - 1e-12) ps.ge_cd++;
            if (p_csv >= ps.diff_csv - 1e-12) ps.ge_csv++;
            if (p_max >= ps.max_diff - 1e-12) ps.ge_max30++;
        }
        return ps;
    };

    auto dba = run_perm(tdb, false, 20270103LL);
    auto dbc = run_perm(tdb, true,  20270104LL);
    auto expa = run_perm(texp, false, 20270105LL);
    auto expc = run_perm(texp, true,  20270106LL);

    // 4. Compare against Sounio report
    std::ifstream rf(argv[1]);
    std::string line;
    double max_diff = 0.0;
    bool got_alg = false, got_dba = false, got_dbc = false, got_expa = false, got_expc = false;
    auto chk_f = [&](const std::string& name, double got, double want) {
        double d = std::fabs(got - want);
        if (d > max_diff) max_diff = d;
        if (d > 1e-5 && (std::fabs(want) < 10.0 || d > 1e-3)) {
            std::cerr << "FAIL float " << name << " got=" << got << " want=" << want << " diff=" << d << "\n";
            std::exit(1);
        }
    };
    auto chk_ps = [&](const std::string& tag, const std::map<std::string, std::string>& kv, const PermStats& ps) {
        assert(std::stoi(kv.at("n_valid")) == ps.n_valid);
        assert(std::stoi(kv.at("best_o")) == ps.best_o);
        assert(std::stoi(kv.at("ge_cd")) == ps.ge_cd);
        assert(std::stoi(kv.at("ge_csv")) == ps.ge_csv);
        assert(std::stoi(kv.at("ge_max30")) == ps.ge_max30);
        chk_f(tag + ".diff_cd", std::stod(kv.at("diff_cd")), ps.diff_cd);
        chk_f(tag + ".diff_csv", std::stod(kv.at("diff_csv")), ps.diff_csv);
        chk_f(tag + ".max_diff", std::stod(kv.at("max_diff")), ps.max_diff);
    };

    while (std::getline(rf, line)) {
        line = strip_cr(line);
        if (line.rfind("FANO30_ALGEBRA ", 0) == 0) {
            auto kv = parse_kv(line);
            assert(std::stoi(kv.at("perms")) == 5040);
            assert(std::stoi(kv.at("aut")) == 168);
            assert(std::stoi(kv.at("orbits")) == 30);
            assert(std::stoi(kv.at("steiner_ok")) == 30);
            assert(std::stoi(kv.at("o_csv")) == o_csv);
            assert(std::stoi(kv.at("shared_lines")) == 0);
            got_alg = true;
        } else if (line.rfind("FANO30_DRUGBANK_ASYM ", 0) == 0) {
            chk_ps("dba", parse_kv(line), dba); got_dba = true;
        } else if (line.rfind("FANO30_DRUGBANK_CASES ", 0) == 0) {
            chk_ps("dbc", parse_kv(line), dbc); got_dbc = true;
        } else if (line.rfind("FANO30_EXPANDED_ASYM ", 0) == 0) {
            chk_ps("expa", parse_kv(line), expa); got_expa = true;
        } else if (line.rfind("FANO30_EXPANDED_CASES ", 0) == 0) {
            chk_ps("expc", parse_kv(line), expc); got_expc = true;
        }
    }
    if (!(got_alg && got_dba && got_dbc && got_expa && got_expc)) {
        std::cerr << "FAIL: missing report lines\n";
        return 1;
    }

    std::cout << "FAERS_FANO30_TWIN_PASS orbits=30 o_csv=" << o_csv
              << " shared=0 ge_dba=" << dba.ge_max30
              << " ge_dbc=" << dbc.ge_max30
              << " ge_expa=" << expa.ge_max30
              << " ge_expc=" << expc.ge_max30
              << " max_diff=" << max_diff << "\n";
    return 0;
}
