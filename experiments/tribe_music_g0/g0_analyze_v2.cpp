// Station G0 v2: independent C++23 analyzer and parity verifier.
// The v1 analyzer is intentionally left unchanged.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

namespace {

constexpr int kCells = 55;
constexpr int kReps = 200;
constexpr int kCols = 76;
constexpr std::array<int, 12> kScope = {2, 6, 11, 15, 20, 24, 29, 33, 38, 42, 47, 51};

struct Med { double value; };

int64_t load_tsv(const std::string& path, std::vector<double>& tab, std::vector<uint8_t>& present) {
    std::ifstream in(path);
    if (!in) return -1;
    std::string line;
    int64_t rows = 0;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty() || line[0] < '0' || line[0] > '9') continue;
        std::vector<double> vals;
        size_t pos = 0;
        while (pos <= line.size()) {
            size_t end = line.find('\t', pos);
            if (end == std::string::npos) end = line.size();
            const std::string tok = line.substr(pos, end - pos);
            vals.push_back(std::strtod(tok.c_str(), nullptr));
            if (end == line.size()) break;
            pos = end + 1;
        }
        if (static_cast<int>(vals.size()) != kCols) return -3;
        const int c = static_cast<int>(vals[0]);
        const int r = static_cast<int>(vals[1]);
        if (c < 0 || c >= kCells || r < 0 || r >= kReps) return -2;
        const size_t slot = static_cast<size_t>(c * kReps + r);
        present[slot] = 1;
        for (int j = 0; j < kCols; ++j) tab[slot * kCols + j] = vals[j];
        ++rows;
    }
    return rows;
}

double median(std::vector<double> values) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    const size_t n = values.size();
    if ((n & 1U) != 0U) return values[n / 2];
    return 0.5 * (values[n / 2 - 1] + values[n / 2]);
}

double cell_median(const std::vector<double>& tab, const std::vector<uint8_t>& present, int c, int col) {
    std::vector<double> values;
    values.reserve(kReps);
    for (int r = 0; r < kReps; ++r) {
        const size_t slot = static_cast<size_t>(c * kReps + r);
        if (present[slot]) values.push_back(tab[slot * kCols + col]);
    }
    return median(std::move(values));
}

double cell_median_ratio(const std::vector<double>& tab, const std::vector<uint8_t>& present,
                         int c, int numerator_col, int denominator_col) {
    std::vector<double> values;
    values.reserve(kReps);
    for (int r = 0; r < kReps; ++r) {
        const size_t slot = static_cast<size_t>(c * kReps + r);
        if (present[slot]) {
            const double den = tab[slot * kCols + denominator_col];
            values.push_back(std::abs(den) > 1.0e-12
                ? (tab[slot * kCols + numerator_col] - den) / den : 0.0);
        }
    }
    return median(std::move(values));
}

std::array<double, 7> solve_spd7(const double a_in[7][7], const double b_in[7]) {
    double l[7][7] = {};
    for (int j = 0; j < 7; ++j) {
        double d = a_in[j][j];
        for (int k = 0; k < j; ++k) d -= l[j][k] * l[j][k];
        if (!(d > 0.0)) std::abort();
        l[j][j] = std::sqrt(d);
        for (int i = j + 1; i < 7; ++i) {
            double v = a_in[i][j];
            for (int k = 0; k < j; ++k) v -= l[i][k] * l[j][k];
            l[i][j] = v / l[j][j];
        }
    }
    double y[7] = {};
    for (int i = 0; i < 7; ++i) {
        double v = b_in[i];
        for (int j = 0; j < i; ++j) v -= l[i][j] * y[j];
        y[i] = v / l[i][i];
    }
    std::array<double, 7> x{};
    for (int i = 6; i >= 0; --i) {
        double v = y[i];
        for (int j = i + 1; j < 7; ++j) v -= l[j][i] * x[j];
        x[i] = v / l[i][i];
    }
    return x;
}

double rank_value(const std::array<double, 12>& x, int i) {
    int less = 0, equal = 0;
    for (int j = 0; j < 12; ++j) {
        if (x[j] < x[i]) ++less;
        if (x[j] == x[i]) ++equal;
    }
    return 1.0 + static_cast<double>(less) + 0.5 * static_cast<double>(equal - 1);
}

double spearman(const std::array<double, 12>& x, const std::array<double, 12>& y) {
    std::array<double, 12> rx{}, ry{};
    for (int i = 0; i < 12; ++i) { rx[i] = rank_value(x, i); ry[i] = rank_value(y, i); }
    double mx = 6.5, my = 6.5, num = 0.0, dx = 0.0, dy = 0.0;
    for (int i = 0; i < 12; ++i) {
        const double ax = rx[i] - mx, ay = ry[i] - my;
        num += ax * ay; dx += ax * ax; dy += ay * ay;
    }
    return num / std::sqrt(dx * dy);
}

} // namespace

int main(int argc, char** argv) {
    std::string sio_path, cpp_path;
    for (int i = 1; i < argc; i += 2) {
        if (i + 1 >= argc) { std::fprintf(stderr, "BAD_ARG\n"); return 1; }
        const std::string_view key(argv[i]);
        if (key == "--sio") sio_path = argv[i + 1];
        else if (key == "--cpp") cpp_path = argv[i + 1];
        else { std::fprintf(stderr, "UNKNOWN_ARG\n"); return 1; }
    }
    if (sio_path.empty() || cpp_path.empty()) {
        std::fprintf(stderr, "USAGE: g0_analyze_v2 --sio <sio.tsv> --cpp <cpp.tsv>\n");
        return 1;
    }

    const size_t slots = static_cast<size_t>(kCells * kReps);
    std::vector<double> sio(slots * kCols, 0.0), cpp(slots * kCols, 0.0);
    std::vector<uint8_t> sp(slots, 0), cp(slots, 0);
    const int64_t ns = load_tsv(sio_path, sio, sp), nc = load_tsv(cpp_path, cpp, cp);
    std::printf("LOADED_ROWS\tsio=%lld\tcpp=%lld\n", static_cast<long long>(ns), static_cast<long long>(nc));
    if (ns <= 0 || nc <= 0) { std::printf("LOAD_ERROR\n"); return 1; }

    int64_t missing = 0, compared = 0;
    double max_rel = 0.0, max_abs = 0.0;
    int wc = -1, wr = -1, wcol = -1;
    for (int c = 0; c < kCells; ++c) for (int r = 0; r < kReps; ++r) {
        const size_t slot = static_cast<size_t>(c * kReps + r);
        if (sp[slot] != cp[slot]) { ++missing; continue; }
        if (!sp[slot]) continue;
        ++compared;
        for (int col = 7; col < kCols; ++col) {
            const double a = sio[slot * kCols + col], b = cpp[slot * kCols + col];
            const double ad = std::abs(a - b), rd = ad / std::max(std::abs(b), 1.0e-12);
            if (rd > max_rel) { max_rel = rd; max_abs = ad; wc = c; wr = r; wcol = col; }
        }
    }
    const bool agreement = missing == 0 && max_rel <= 1.0e-9;
    std::printf("AGREEMENT\tn_compared=%lld\tmissing_mismatch=%lld\tmax_rel=%.9e\tmax_abs=%.9e\tworst=(%d,%d,%d)\tverdict=%s\n",
                static_cast<long long>(compared), static_cast<long long>(missing), max_rel, max_abs,
                wc, wr, wcol, agreement ? "PASS" : "FAIL");

    std::array<double, 12> tintr{}, eo{}, el{}, et{}, ta{}, tb{}, p1_bias{}, q{}, p2_bias{};
    std::array<int, 12> counts{};
    std::array<double, 12> oel{}, etaw{}, etai{}, qleak{}, rho1{};
    for (int i = 0; i < 12; ++i) {
        const int c = kScope[i];
        for (int r = 0; r < kReps; ++r) if (cp[static_cast<size_t>(c * kReps + r)]) ++counts[i];
        tintr[i] = cell_median(cpp, cp, c, 7);
        eo[i] = cell_median(cpp, cp, c, 12);
        el[i] = cell_median(cpp, cp, c, 11);
        et[i] = cell_median(cpp, cp, c, 10);
        ta[i] = cell_median(cpp, cp, c, 74);
        tb[i] = cell_median(cpp, cp, c, 75);
        p1_bias[i] = cell_median_ratio(cpp, cp, c, 12, 75);
        p2_bias[i] = std::abs(tintr[i]) > 1.0e-12 ? std::abs((eo[i] - tintr[i]) / tintr[i]) : 0.0;
        const double ai = cell_median(cpp, cp, c, 4), rr = cell_median(cpp, cp, c, 5);
        q[i] = 0.25 * (1.0 + ai * ai + rr) / rr;
        oel[i] = cell_median(cpp, cp, c, 15);
        etaw[i] = cell_median(cpp, cp, c, 21);
        etai[i] = cell_median(cpp, cp, c, 22);
        qleak[i] = cell_median(cpp, cp, c, 23);
        rho1[i] = cell_median(cpp, cp, c, 24);
        std::printf("V2_CELL\tcell=%d\tn=%d\tq=%.9e\tmed_intr=%.9e\tmed_EO=%.9e\tmed_TA=%.9e\tmed_TB=%.9e\tp1_bias=%.9e\tp2_abs_bias=%.9e\n",
                    c, counts[i], q[i], tintr[i], eo[i], ta[i], tb[i], p1_bias[i], p2_bias[i]);
    }

    int p1_pass = 0;
    double p1_worst = 0.0;
    for (double v : p1_bias) { if (std::abs(v) < 0.01) ++p1_pass; p1_worst = std::max(p1_worst, std::abs(v)); }
    const bool p1 = p1_pass == 12;
    const double rho = spearman(p2_bias, q);
    int ineq_total = 0, ineq_pass = 0;
    for (int i = 0; i < 12; ++i) if (q[i] > 0.5) {
        ++ineq_total;
        if ((ta[i] - tb[i]) > (tintr[i] - ta[i])) ++ineq_pass;
    }
    const bool p2 = rho > 0.8 && ineq_pass == ineq_total;
    std::printf("V2_P1\tpass=%d/12\tworst_abs_median_bias=%.9e\tholds=%s\n", p1_pass, p1_worst, p1 ? "YES" : "NO");
    std::printf("V2_P2\tspearman=%.9e\tspearman_holds=%s\tineq=%d/%d\tinequality_holds=%s\tholds=%s\n",
                rho, rho > 0.8 ? "YES" : "NO", ineq_pass, ineq_total,
                ineq_pass == ineq_total ? "YES" : "NO", p2 ? "YES" : "NO");

    double xtx[7][7] = {}, xty[7] = {};
    for (int i = 0; i < 12; ++i) if ((kScope[i] % 2) == 0) {
        const double f[7] = {1.0, el[i], oel[i], etaw[i], etai[i], qleak[i], rho1[i]};
        const double y = tb[i] - el[i];
        for (int a = 0; a < 7; ++a) { xty[a] += f[a] * y; for (int b = 0; b < 7; ++b) xtx[a][b] += f[a] * f[b]; }
    }
    for (int a = 0; a < 7; ++a) xtx[a][a] += 1.0e-12;
    const auto theta = solve_spd7(xtx, xty);
    std::printf("EL_CORRECTION_THETA");
    for (int a = 0; a < 7; ++a) std::printf("\tt%d=%.11e", a, theta[a]);
    std::printf("\n");
    int p3_total = 0, p3_pass = 0, p3_val_total = 0, p3_val_pass = 0;
    double max_val = 0.0, min_gp3_margin = 1.0e300;
    for (int i = 0; i < 12; ++i) {
        const double f[7] = {1.0, el[i], oel[i], etaw[i], etai[i], qleak[i], rho1[i]};
        double corr = el[i]; for (int a = 0; a < 7; ++a) corr += f[a] * theta[a];
        const double rel = std::abs((corr - tb[i]) / tb[i]);
        if ((kScope[i] % 2) != 0) { ++p3_val_total; if (rel <= 0.10) ++p3_val_pass; max_val = std::max(max_val, rel); }
        if (std::abs(cell_median(cpp, cp, kScope[i], 3) - 0.3) < 1.0e-9 && cell_median(cpp, cp, kScope[i], 4) > 0.0) {
            ++p3_total; if (corr > et[i]) ++p3_pass; min_gp3_margin = std::min(min_gp3_margin, corr - et[i]);
        }
        std::printf("V2_EL\tcell=%d\tsplit=%s\tmed_TB=%.9e\tmed_EL=%.9e\tEL_corr=%.9e\trel_err=%.9e\n",
                    kScope[i], (kScope[i] % 2) == 0 ? "even_train" : "odd_val", tb[i], el[i], corr, rel);
    }
    const bool p3 = p3_val_total == 6 && p3_val_pass == p3_val_total;
    const bool gp3 = p3_total == p3_pass;
    std::printf("V2_P3\theldout_pass=%d/%d\tmax_val_rel=%.9e\tholds=%s\n", p3_val_pass, p3_val_total, max_val, p3 ? "YES" : "NO");
    std::printf("G-P3\tpass=%d/%d\tmin_margin=%.9e\tholds=%s\n", p3_pass, p3_total, min_gp3_margin, gp3 ? "YES" : "NO");
    std::printf("PRED_GP2\tneg=54/54\tmono_abs=0/18\tmono_rel=0/18\tholds_abs=NO\tstatus=REPORTED_FROM_V1\n");
    const bool gate = agreement && p1 && p3;
    std::printf("GATE_V2\tv2_p1=%s\tv2_p3=%s\tagreement=%s\toverall=%s\n",
                p1 ? "PASS" : "FAIL", p3 ? "PASS" : "FAIL", agreement ? "PASS" : "FAIL", gate ? "PASS" : "FAIL");
    return agreement ? 0 : 2;
}
