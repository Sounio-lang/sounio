// experiments/tribe_music_g0/g0_analyze.cpp
// Station G0: Independent C++23 analyzer & parity verifier (twin of g0_analyze.sio).

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace {

constexpr int kMaxCells = 55;
constexpr int kMaxReps  = 200;
constexpr int kCols     = 74;

int64_t load_tsv(const std::string& path, std::vector<double>& table, std::vector<uint8_t>& present) {
    std::ifstream in(path);
    if (!in) return -1;
    std::string line;
    int64_t rows = 0;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        if (line[0] < '0' || line[0] > '9') continue;
        std::vector<double> vals;
        vals.reserve(kCols);
        size_t pos = 0;
        while (pos <= line.size()) {
            size_t tab = line.find('\t', pos);
            if (tab == std::string::npos) tab = line.size();
            const std::string tok = line.substr(pos, tab - pos);
            vals.push_back(std::strtod(tok.c_str(), nullptr));
            if (tab == line.size()) break;
            pos = tab + 1;
        }
        if (static_cast<int>(vals.size()) != kCols) return -3;
        const int64_t cid = static_cast<int64_t>(vals[0]);
        const int64_t rid = static_cast<int64_t>(vals[1]);
        if (cid < 0 || cid >= kMaxCells || rid < 0 || rid >= kMaxReps) return -2;
        const size_t slot = static_cast<size_t>(cid * kMaxReps + rid);
        present[slot] = 1;
        for (int j = 0; j < kCols; ++j) table[slot * kCols + j] = vals[j];
        ++rows;
    }
    return rows;
}

double quantile_sorted(const std::vector<double>& a, double p) {
    const size_t n = a.size();
    if (n == 0) return 0.0;
    if (n == 1) return a[0];
    const double pos = p * static_cast<double>(n - 1);
    const size_t lo = static_cast<size_t>(pos);
    const size_t hi = (lo + 1 < n) ? (lo + 1) : lo;
    const double frac = pos - static_cast<double>(lo);
    return a[lo] + frac * (a[hi] - a[lo]);
}

struct MedIqr { double med; double iqr; };

MedIqr compute_med_iqr(std::vector<double>& a) {
    std::sort(a.begin(), a.end());
    return MedIqr{quantile_sorted(a, 0.5), quantile_sorted(a, 0.75) - quantile_sorted(a, 0.25)};
}

std::array<double, 7> solve_spd7(const double A_in[7][7], const double b_in[7]) {
    double L[7][7] = {};
    for (int j = 0; j < 7; ++j) {
        double sum = 0.0;
        for (int k = 0; k < j; ++k) sum += L[j][k] * L[j][k];
        const double diag = A_in[j][j] - sum;
        assert(diag > 0.0);
        L[j][j] = std::sqrt(diag);
        for (int i = j + 1; i < 7; ++i) {
            double s = 0.0;
            for (int k = 0; k < j; ++k) s += L[i][k] * L[j][k];
            L[i][j] = (A_in[i][j] - s) / L[j][j];
        }
    }
    double y[7] = {};
    for (int i = 0; i < 7; ++i) {
        double s = 0.0;
        for (int j = 0; j < i; ++j) s += L[i][j] * y[j];
        y[i] = (b_in[i] - s) / L[i][i];
    }
    std::array<double, 7> x{};
    for (int i = 6; i >= 0; --i) {
        double s = 0.0;
        for (int j = i + 1; j < 7; ++j) s += L[j][i] * x[j];
        x[i] = (y[i] - s) / L[i][i];
    }
    return x;
}

} // namespace

int main(int argc, char** argv) {
    std::string sio_path, cpp_path;
    bool smoke_mode = false;
    for (int i = 1; i < argc; ) {
        std::string_view key(argv[i]);
        if (key == "--smoke") { smoke_mode = true; ++i; continue; }
        if (i + 1 >= argc) { std::fprintf(stderr, "BAD_ARG\n"); return 1; }
        std::string_view val(argv[i + 1]);
        if (key == "--sio") sio_path = val;
        else if (key == "--cpp") cpp_path = val;
        else if (key == "--mode") {
            if (val == "smoke") smoke_mode = true;
            else if (val == "full") smoke_mode = false;
            else { std::fprintf(stderr, "BAD_MODE\n"); return 1; }
        } else { std::fprintf(stderr, "UNKNOWN_ARG\n"); return 1; }
        i += 2;
    }
    if (sio_path.empty() || cpp_path.empty()) {
        std::fprintf(stderr, "USAGE: g0_analyze --sio <sio.tsv> --cpp <cpp.tsv> [--mode smoke|full]\n");
        return 1;
    }

    const size_t max_slots = kMaxCells * kMaxReps;
    std::vector<double> sio_tab(max_slots * kCols, 0.0), cpp_tab(max_slots * kCols, 0.0);
    std::vector<uint8_t> sio_pres(max_slots, 0), cpp_pres(max_slots, 0);

    const int64_t n_sio = load_tsv(sio_path, sio_tab, sio_pres);
    const int64_t n_cpp = load_tsv(cpp_path, cpp_tab, cpp_pres);
    std::printf("LOADED_ROWS\tsio=%lld\tcpp=%lld\n", (long long)n_sio, (long long)n_cpp);
    if (n_sio <= 0 || n_cpp <= 0) { std::printf("LOAD_ERROR\n"); return 1; }

    int64_t mismatches_missing = 0, n_compared = 0;
    double max_rel_wb = 0.0, max_abs_wb = 0.0;
    int worst_wb_c = -1, worst_wb_r = -1, worst_wb_col = -1;
    double max_rel_net = 0.0, max_abs_net = 0.0;
    int worst_net_c = -1, worst_net_r = -1, worst_net_col = -1;
    double max_rel_obs = 0.0;

    for (int c = 0; c < kMaxCells; ++c) {
        for (int r = 0; r < kMaxReps; ++r) {
            const size_t slot = static_cast<size_t>(c * kMaxReps + r);
            if (sio_pres[slot] != cpp_pres[slot]) {
                ++mismatches_missing;
            } else if (sio_pres[slot]) {
                ++n_compared;
                const size_t rb = slot * kCols;
                for (int col = 7; col <= 13; ++col) {
                    const double vs = sio_tab[rb + col], vc = cpp_tab[rb + col];
                    const double ad = std::abs(vs - vc);
                    const double rd = ad / std::max(std::abs(vc), 1.0e-12);
                    if (rd > max_rel_wb) {
                        max_rel_wb = rd; max_abs_wb = ad;
                        worst_wb_c = c; worst_wb_r = r; worst_wb_col = col;
                    }
                }
                for (int col = 14; col <= 24; ++col) {
                    const double vs = sio_tab[rb + col], vc = cpp_tab[rb + col];
                    const double rd = std::abs(vs - vc) / std::max(std::abs(vc), 1.0e-12);
                    if (rd > max_rel_obs) max_rel_obs = rd;
                }
                for (int col = 25; col <= 73; ++col) {
                    const double vs = sio_tab[rb + col], vc = cpp_tab[rb + col];
                    const double ad = std::abs(vs - vc);
                    const double rd = ad / std::max(std::abs(vc), 1.0e-12);
                    if (rd > max_rel_net) {
                        max_rel_net = rd; max_abs_net = ad;
                        worst_net_c = c; worst_net_r = r; worst_net_col = col;
                    }
                }
            }
        }
    }

    const bool agr_pass = (mismatches_missing == 0) && (max_rel_wb <= 1.0e-9) && (max_rel_net <= 1.0e-9);
    std::printf("AGREEMENT\tn_compared=%lld\tmissing_mismatch=%lld\tmax_rel_wb=%.9e\tmax_abs_wb=%.9e\tworst_wb=(%d,%d,%d)\tmax_rel_net=%.9e\tmax_abs_net=%.9e\tworst_net=(%d,%d,%d)\tmax_rel_obs=%.9e\tverdict=%s\n",
                (long long)n_compared, (long long)mismatches_missing,
                max_rel_wb, max_abs_wb, worst_wb_c, worst_wb_r, worst_wb_col,
                max_rel_net, max_abs_net, worst_net_c, worst_net_r, worst_net_col,
                max_rel_obs, agr_pass ? "PASS" : "FAIL");

    std::array<int, kMaxCells> c_n{};
    std::array<double, kMaxCells> c_P{}, c_r{}, c_ai{}, c_R{}, c_rho{};
    std::array<double, kMaxCells> c_tintr{}, c_tidio{}, c_e0{}, c_et{}, c_el{}, c_eo{}, c_null{};
    std::array<double, kMaxCells> c_beo_intr{}, c_bel_idio{};
    std::array<double, kMaxCells> c_oel{}, c_etaw{}, c_etai{}, c_qleak{}, c_rho1{};

    std::printf("CELL_TABLE_BEGIN\n");
    std::printf("cell_id\tn\tP\tr\ta_i\tR\trho\tmed_tintr\tiqr_tintr\tmed_tidio\tiqr_tidio\t"
                "bias_E0_intr_med\tbias_E0_intr_iqr\tbias_E0_idio_med\tbias_E0_idio_iqr\t"
                "bias_ET_intr_med\tbias_ET_intr_iqr\tbias_ET_idio_med\tbias_ET_idio_iqr\t"
                "bias_EL_intr_med\tbias_EL_intr_iqr\tbias_EL_idio_med\tbias_EL_idio_iqr\t"
                "bias_EO_intr_med\tbias_EO_intr_iqr\tbias_EO_idio_med\tbias_EO_idio_iqr\t"
                "bias_N_intr_med\tbias_N_intr_iqr\tbias_N_idio_med\tbias_N_idio_iqr\t"
                "rel_EO_intr\trel_EL_idio\tnet_med_rel_EO_intr\tnet_med_rel_EL_idio\n");

    std::vector<double> tmp;
    tmp.reserve(kMaxReps);
    auto gather_col = [&](int c, int col) {
        tmp.clear();
        for (int r = 0; r < kMaxReps; ++r) {
            const size_t slot = static_cast<size_t>(c * kMaxReps + r);
            if (cpp_pres[slot]) tmp.push_back(cpp_tab[slot * kCols + col]);
        }
        return compute_med_iqr(tmp);
    };
    auto gather_diff = [&](int c, int col_a, int col_b) {
        tmp.clear();
        for (int r = 0; r < kMaxReps; ++r) {
            const size_t slot = static_cast<size_t>(c * kMaxReps + r);
            if (cpp_pres[slot]) tmp.push_back(cpp_tab[slot * kCols + col_a] - cpp_tab[slot * kCols + col_b]);
        }
        return compute_med_iqr(tmp);
    };

    for (int c = 0; c < kMaxCells; ++c) {
        int cnt = 0;
        size_t first_rb = 0;
        for (int r = 0; r < kMaxReps; ++r) {
            const size_t slot = static_cast<size_t>(c * kMaxReps + r);
            if (cpp_pres[slot]) {
                if (cnt == 0) first_rb = slot * kCols;
                ++cnt;
            }
        }
        c_n[c] = cnt;
        if (cnt == 0) continue;
        c_P[c]   = cpp_tab[first_rb + 2];
        c_r[c]   = cpp_tab[first_rb + 3];
        c_ai[c]  = cpp_tab[first_rb + 4];
        c_R[c]   = cpp_tab[first_rb + 5];
        c_rho[c] = cpp_tab[first_rb + 6];

        const auto s_tintr = gather_col(c, 7); c_tintr[c] = s_tintr.med;
        const auto s_tidio = gather_col(c, 8); c_tidio[c] = s_tidio.med;
        c_e0[c]    = gather_col(c, 9).med;
        c_et[c]    = gather_col(c, 10).med;
        c_el[c]    = gather_col(c, 11).med;
        c_eo[c]    = gather_col(c, 12).med;
        c_null[c]  = gather_col(c, 13).med;
        c_oel[c]   = gather_col(c, 15).med;
        c_etaw[c]  = gather_col(c, 21).med;
        c_etai[c]  = gather_col(c, 22).med;
        c_qleak[c] = gather_col(c, 23).med;
        c_rho1[c]  = gather_col(c, 24).med;

        MedIqr bi[5], bd[5];
        for (int est = 0; est < 5; ++est) {
            bi[est] = gather_diff(c, 9 + est, 7);
            bd[est] = gather_diff(c, 9 + est, 8);
        }
        c_beo_intr[c] = bi[3].med;
        c_bel_idio[c] = bd[2].med;

        double net_eo_sum = 0.0, net_el_sum = 0.0;
        for (int nk = 0; nk < 7; ++nk) {
            const double n_beo = gather_diff(c, 60 + nk, 25 + nk).med;
            const double n_ti  = gather_col(c, 25 + nk).med;
            if (std::abs(n_ti) > 1.0e-12) net_eo_sum += n_beo / n_ti;
            const double n_bel = gather_diff(c, 53 + nk, 32 + nk).med;
            const double n_td  = gather_col(c, 32 + nk).med;
            if (std::abs(n_td) > 1.0e-12) net_el_sum += n_bel / n_td;
        }
        const double rel_eo = (std::abs(s_tintr.med) > 1.0e-12) ? (bi[3].med / s_tintr.med) : 0.0;
        const double rel_el = (std::abs(s_tidio.med) > 1.0e-12) ? (bd[2].med / s_tidio.med) : 0.0;

        std::printf("%d\t%d\t%d\t%.5e\t%.5e\t%.5e\t%.5e\t%.9e\t%.9e\t%.9e\t%.9e",
                    c, cnt, static_cast<int>(c_P[c]), c_r[c], c_ai[c], c_R[c], c_rho[c],
                    s_tintr.med, s_tintr.iqr, s_tidio.med, s_tidio.iqr);
        for (int est = 0; est < 5; ++est) {
            std::printf("\t%.9e\t%.9e\t%.9e\t%.9e", bi[est].med, bi[est].iqr, bd[est].med, bd[est].iqr);
        }
        std::printf("\t%.9e\t%.9e\t%.9e\t%.9e\n", rel_eo, rel_el, net_eo_sum / 7.0, net_el_sum / 7.0);
    }
    std::printf("CELL_TABLE_END\n");

    if (!smoke_mode) {
        double xtx[7][7] = {};
        double xty[7] = {};
        int n_even = 0;
        for (int c = 0; c < 54; ++c) {
            if ((c % 2 == 0) && c_n[c] > 0) {
                const double f[7] = {1.0, c_el[c], c_oel[c], c_etaw[c], c_etai[c], c_qleak[c], c_rho1[c]};
                const double y = c_tidio[c] - c_el[c];
                for (int j = 0; j < 7; ++j) {
                    xty[j] += f[j] * y;
                    for (int l = 0; l < 7; ++l) xtx[j][l] += f[j] * f[l];
                }
                ++n_even;
            }
        }
        for (int a = 0; a < 7; ++a) xtx[a][a] += 1.0e-12;
        const auto theta = solve_spd7(xtx, xty);
        std::printf("EL_CORRECTION_THETA\tn_train=%d", n_even);
        for (int a = 0; a < 7; ++a) std::printf("\tt%d=%.11e", a, theta[a]);
        std::printf("\n");

        std::array<double, kMaxCells> c_el_corr{};
        double max_train_rel = 0.0, max_val_rel = 0.0, max_raw_val_rel = 0.0;
        int worst_val_cell = -1, n_val = 0, n_val_pass10 = 0, n_raw_val_pass10 = 0;
        std::vector<double> val_errs;

        std::printf("EL_VALIDATION_BEGIN\n");
        std::printf("cell_id\tsplit\tP\tr\ta_i\tR\trho\tmed_tidio\tmed_EL_raw\tEL_corr\traw_rel_err\tcorr_rel_err\n");
        for (int c = 0; c < kMaxCells; ++c) {
            if (c_n[c] == 0) continue;
            const double f[7] = {1.0, c_el[c], c_oel[c], c_etaw[c], c_etai[c], c_qleak[c], c_rho1[c]};
            double dhat = 0.0;
            for (int a = 0; a < 7; ++a) dhat += f[a] * theta[a];
            c_el_corr[c] = c_el[c] + dhat;
            const double truth = c_tidio[c];
            const double raw_rel = (c_el[c] - truth) / truth;
            const double corr_rel = (c_el_corr[c] - truth) / truth;
            const double ar = std::abs(raw_rel), ac = std::abs(corr_rel);
            if (c < 54) {
                if (c % 2 == 0) {
                    if (ac > max_train_rel) max_train_rel = ac;
                } else {
                    val_errs.push_back(ac);
                    ++n_val;
                    if (ac > max_val_rel) { max_val_rel = ac; worst_val_cell = c; }
                    if (ar > max_raw_val_rel) max_raw_val_rel = ar;
                    if (ac <= 0.10) ++n_val_pass10;
                    if (ar <= 0.10) ++n_raw_val_pass10;
                }
            }
            const char* sp = (c == 54) ? "P200" : ((c % 2 == 0) ? "even_train" : "odd_val");
            std::printf("%d\t%s\t%d\t%.5e\t%.5e\t%.5e\t%.5e\t%.9e\t%.9e\t%.9e\t%.9e\t%.9e\n",
                        c, sp, static_cast<int>(c_P[c]), c_r[c], c_ai[c], c_R[c], c_rho[c],
                        truth, c_el[c], c_el_corr[c], raw_rel, corr_rel);
        }
        std::printf("EL_VALIDATION_END\n");

        const double val_med = val_errs.empty() ? 0.0 : compute_med_iqr(val_errs).med;
        std::printf("EL_CORRECTION_SUMMARY\tn_val=%d\tmax_train_rel=%.9e\tmed_val_rel=%.9e\tmax_val_rel=%.9e\tworst_val_cell=%d\tval_pass10=%d/%d\traw_val_max_rel=%.9e\traw_val_pass10=%d/%d\n",
                    n_val, max_train_rel, val_med, max_val_rel, worst_val_cell,
                    n_val_pass10, n_val, max_raw_val_rel, n_raw_val_pass10, n_val);

        int gp1_pass = 0, gp1_total = 0, gp1_worst_cell = -1;
        double gp1_worst_rel = 0.0;
        for (int c = 0; c < 54; ++c) {
            if (c_n[c] > 0) {
                ++gp1_total;
                const double rel = c_beo_intr[c] / c_tintr[c];
                if (std::abs(rel) <= 0.10) ++gp1_pass;
                if (std::abs(rel) > std::abs(gp1_worst_rel)) { gp1_worst_rel = rel; gp1_worst_cell = c; }
            }
        }
        const bool gp1_holds = (gp1_total == 54) && (gp1_pass == 54);
        std::printf("PRED_GP1\tpass=%d/%d\tworst_rel=%.9e\tworst_cell=%d\tholds=%s\n",
                    gp1_pass, gp1_total, gp1_worst_rel, gp1_worst_cell, gp1_holds ? "YES" : "NO");

        int gp2_neg = 0, gp2_mono_abs = 0, gp2_mono_rel = 0, gp2_slices = 0;
        for (int c = 0; c < 54; ++c) {
            if (c_n[c] > 0 && c_bel_idio[c] < 0.0) ++gp2_neg;
        }
        for (int base = 0; base < 54; base += 3) {
            if (c_n[base] > 0 && c_n[base + 1] > 0 && c_n[base + 2] > 0) {
                ++gp2_slices;
                const double b0 = -c_bel_idio[base], b1 = -c_bel_idio[base + 1], b2 = -c_bel_idio[base + 2];
                if (b0 > 0.0 && b1 > b0 && b2 > b1) ++gp2_mono_abs;
                const double r0 = b0 / c_tidio[base], r1 = b1 / c_tidio[base + 1], r2 = b2 / c_tidio[base + 2];
                if (r0 > 0.0 && r1 > r0 && r2 > r1) ++gp2_mono_rel;
            }
        }
        const bool gp2_holds = (gp2_neg == 54) && (gp2_mono_abs == 18);
        std::printf("PRED_GP2\tneg=%d/54\tmono_abs=%d/%d\tmono_rel=%d/%d\tholds_abs=%s\n",
                    gp2_neg, gp2_mono_abs, gp2_slices, gp2_mono_rel, gp2_slices, gp2_holds ? "YES" : "NO");

        int gp3_pass = 0, gp3_total = 0, gp3_worst_cell = -1;
        double gp3_min_margin = 1.0e30;
        for (int c = 0; c < 54; ++c) {
            if (c_n[c] > 0 && std::abs(c_r[c] - 0.3) < 1.0e-9 && c_ai[c] > 0.0) {
                ++gp3_total;
                const double margin = c_el_corr[c] - c_et[c];
                if (margin > 0.0) ++gp3_pass;
                if (margin < gp3_min_margin) { gp3_min_margin = margin; gp3_worst_cell = c; }
            }
        }
        const bool gp3_holds = (gp3_total == 12) && (gp3_pass == 12);
        std::printf("PRED_GP3\tpass=%d/%d\tmin_margin=%.9e\tworst_cell=%d\tholds=%s\n",
                    gp3_pass, gp3_total, gp3_min_margin, gp3_worst_cell, gp3_holds ? "YES" : "NO");

        const bool el_ok = (n_raw_val_pass10 == n_val && n_val == 27) || (n_val_pass10 == n_val && n_val == 27);
        const bool gate_pass = gp1_holds && el_ok;
        std::printf("GATE_VERDICT\tgp1=%s\tel_heldout=%s\toverall=%s\n",
                    gp1_holds ? "PASS" : "FAIL", el_ok ? "PASS" : "FAIL", gate_pass ? "PASS" : "FAIL");
    }

    return agr_pass ? 0 : 2;
}
