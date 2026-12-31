// Clean-room C++23 oracle twin for demos/esm_psychiatric_verdict/esm_psychiatric_verdict.sio
// Independently parses ESMdata.csv, enforces 351,002-byte check and fail-closed NA refusal,
// verifies Artin-Moufang AR(2) exact zero, time-reversal oddness, per-phase summaries,
// and exact CERT_ESM_RELAPSE certificate match within tol = 1e-9.

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using OctI = std::array<int64_t, 8>;

static OctI oct_mul(const OctI& a, const OctI& b) {
    return {
        a[0]*b[0] - a[1]*b[1] - a[2]*b[2] - a[3]*b[3] - a[4]*b[4] - a[5]*b[5] - a[6]*b[6] - a[7]*b[7],
        a[0]*b[1] + a[1]*b[0] + a[2]*b[3] - a[3]*b[2] + a[4]*b[5] - a[5]*b[4] - a[6]*b[7] + a[7]*b[6],
        a[0]*b[2] - a[1]*b[3] + a[2]*b[0] + a[3]*b[1] + a[4]*b[6] + a[5]*b[7] - a[6]*b[4] - a[7]*b[5],
        a[0]*b[3] + a[1]*b[2] - a[2]*b[1] + a[3]*b[0] + a[4]*b[7] - a[5]*b[6] + a[6]*b[5] - a[7]*b[4],
        a[0]*b[4] - a[1]*b[5] - a[2]*b[6] - a[3]*b[7] + a[4]*b[0] + a[5]*b[1] + a[6]*b[2] + a[7]*b[3],
        a[0]*b[5] + a[1]*b[4] - a[2]*b[7] + a[3]*b[6] - a[4]*b[1] + a[5]*b[0] - a[6]*b[3] + a[7]*b[2],
        a[0]*b[6] + a[1]*b[7] + a[2]*b[4] - a[3]*b[5] - a[4]*b[2] + a[5]*b[3] + a[6]*b[0] - a[7]*b[1],
        a[0]*b[7] - a[1]*b[6] + a[2]*b[5] + a[3]*b[4] - a[4]*b[3] - a[5]*b[2] + a[6]*b[1] + a[7]*b[0]
    };
}

static int64_t oct_norm_sq(const OctI& a) {
    int64_t s = 0;
    for (int k = 0; k < 8; ++k) s += a[k] * a[k];
    return s;
}

static int64_t oct_assoc(const OctI& a, const OctI& b, const OctI& c, OctI& out) {
    auto lhs = oct_mul(oct_mul(a, b), c);
    auto rhs = oct_mul(a, oct_mul(b, c));
    int64_t s = 0;
    for (int k = 0; k < 8; ++k) {
        out[k] = lhs[k] - rhs[k];
        s += out[k] * out[k];
    }
    return s;
}

static bool parse_cell_int(const std::string& raw, int64_t& val) {
    size_t l = 0, r = raw.size();
    while (l < r && (raw[l] == ' ' || raw[l] == '"' || raw[l] == '\r')) ++l;
    while (r > l && (raw[r - 1] == ' ' || raw[r - 1] == '"' || raw[r - 1] == '\r')) --r;
    if (l >= r) return false;
    if (r - l == 2 && raw[l] == 'N' && raw[l + 1] == 'A') return false;
    bool neg = false;
    if (raw[l] == '-') { neg = true; ++l; }
    if (l >= r) return false;
    int64_t v = 0;
    for (size_t i = l; i < r; ++i) {
        if (raw[i] < '0' || raw[i] > '9') return false;
        v = v * 10 + (raw[i] - '0');
    }
    val = neg ? -v : v;
    return true;
}

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "usage: " << argv[0] << " <ESMdata.csv> <sounio_stdout.txt>\n";
        return 2;
    }
    std::ifstream fin(argv[1], std::ios::binary);
    if (!fin) { std::cerr << "cannot open csv\n"; return 1; }
    std::string data((std::istreambuf_iterator<char>(fin)), std::istreambuf_iterator<char>());
    if (data.size() != 351002) {
        std::cerr << "bad size: " << data.size() << "\n";
        return 1;
    }

    const int col_idx[8] = {13, 11, 15, 12, 14, 23, 24, 28};
    struct Row { int ph = 0; bool ok = false; OctI raw{}; OctI z{}; };
    std::vector<Row> rows;
    std::istringstream iss(data);
    std::string line;
    std::getline(iss, line); // header
    int64_t na_refused = 0;
    while (std::getline(iss, line)) {
        if (line.empty() || line == "\r") continue;
        std::vector<std::string> cells;
        std::string cell;
        size_t pos = 0;
        while (pos <= line.size()) {
            size_t comma = line.find(',', pos);
            if (comma == std::string::npos) {
                cells.push_back(line.substr(pos));
                break;
            }
            cells.push_back(line.substr(pos, comma - pos));
            pos = comma + 1;
        }
        if (cells.size() < 29) continue;
        int64_t ph = 0;
        if (!parse_cell_int(cells[2], ph) || ph < 1 || ph > 5) continue;
        Row r;
        r.ph = static_cast<int>(ph);
        r.ok = true;
        for (int k = 0; k < 8; ++k) {
            int64_t v = 0;
            if (!parse_cell_int(cells[col_idx[k]], v)) r.ok = false;
            else r.raw[k] = v;
        }
        if (!r.ok) ++na_refused;
        rows.push_back(r);
    }

    OctI p1_sum{};
    int64_t p1_n = 0;
    for (const auto& r : rows) {
        if (r.ph == 1 && r.ok) {
            for (int k = 0; k < 8; ++k) p1_sum[k] += r.raw[k];
            ++p1_n;
        }
    }
    OctI center{};
    for (int k = 0; k < 8; ++k) {
        center[k] = static_cast<int64_t>(std::floor(10.0 * double(p1_sum[k]) / double(p1_n) + 0.5));
    }
    for (auto& r : rows) {
        if (!r.ok) continue;
        for (int k = 0; k < 8; ++k) {
            int64_t zv = 10 * r.raw[k] - center[k];
            if (k == 0) zv = -zv;
            r.z[k] = zv;
        }
    }

    int64_t adm[6]{}, nz[6]{}, ar2_nz[6]{}, rev_ok[6]{};
    double amp_sum[6]{}, rho_sum[6]{};
    std::array<double, 8> chir[6]{};
    bool best_found = false;
    int best_row = 0, best_ph = 0;
    int64_t best_asq = 0;
    OctI ba{}, bb{}, bc{};

    for (size_t i = 0; i + 2 < rows.size(); ++i) {
        int ph = rows[i].ph;
        if (rows[i + 1].ph != ph || rows[i + 2].ph != ph) continue;
        if (!rows[i].ok || !rows[i + 1].ok || !rows[i + 2].ok) continue;
        const auto& a = rows[i].z;
        const auto& b = rows[i + 1].z;
        const auto& c = rows[i + 2].z;
        int64_t na2 = oct_norm_sq(a), nb2 = oct_norm_sq(b), nc2 = oct_norm_sq(c);
        if (na2 == 0 || nb2 == 0 || nc2 == 0) continue;
        OctI av{}, rv{}, sv{}, sur{};
        for (int k = 0; k < 8; ++k) sur[k] = a[k] + b[k];
        int64_t asq = oct_assoc(a, b, c, av);
        int64_t rsq = oct_assoc(c, b, a, rv);
        int64_t ssq = oct_assoc(a, b, sur, sv);
        ++adm[ph];
        if (asq > 0) ++nz[ph];
        if (ssq != 0) ++ar2_nz[ph];
        bool rm = (rsq == asq);
        for (int k = 0; k < 8; ++k) {
            if (rv[k] != -av[k]) rm = false;
            chir[ph][k] += double(av[k]);
        }
        if (rm) ++rev_ok[ph];
        double amag = std::sqrt(double(asq));
        double rho = amag / (std::sqrt(double(na2)) * std::sqrt(double(nb2)) * std::sqrt(double(nc2)));
        amp_sum[ph] += amag;
        rho_sum[ph] += rho;
        bool in_box = true;
        for (int k = 0; k < 8; ++k) {
            if (std::abs(a[k]) > 120 || std::abs(b[k]) > 120 || std::abs(c[k]) > 120) in_box = false;
        }
        if ((ph == 4 || ph == 5) && in_box && (!best_found || asq > best_asq)) {
            best_found = true;
            best_row = static_cast<int>(i);
            best_ph = ph;
            best_asq = asq;
            ba = a; bb = b; bc = c;
        }
    }

    // Parse Sounio stdout and compare every phase + CERT_ESM_RELAPSE
    std::ifstream sin(argv[2]);
    if (!sin) { std::cerr << "cannot open sounio stdout\n"; return 1; }
    double max_diff = 0.0;
    int phases_checked = 0;
    bool cert_ok = false;
    bool sum_ok = false;
    std::string sl;
    while (std::getline(sin, sl)) {
        if (sl.rfind("PHASE ", 0) == 0) {
            int ph = 0;
            long long r_rows = 0, r_na = 0, r_adm = 0, r_nz = 0, r_ar2 = 0, r_rev = 0;
            double r_amp = 0, r_rho = 0, r_ch = 0, r_v = 0, r_ac = 0, r_k = 0, r_ku = 0;
            int n = std::sscanf(sl.c_str(),
                "PHASE %d rows=%lld na=%lld adm=%lld nz=%lld ar2_nz=%lld rev_ok=%lld mean_amp=%lf mean_rho=%lf chirality=%lf csd_var=%lf csd_ac1=%lf orc_kappa=%lf orc_u=%lf",
                &ph, &r_rows, &r_na, &r_adm, &r_nz, &r_ar2, &r_rev, &r_amp, &r_rho, &r_ch, &r_v, &r_ac, &r_k, &r_ku);
            if (n != 14) { std::cerr << "bad PHASE line: " << sl << "\n"; return 1; }
            if (r_adm != adm[ph] || r_nz != nz[ph] || r_ar2 != ar2_nz[ph] || r_rev != rev_ok[ph]) {
                std::cerr << "count mismatch phase " << ph << "\n";
                return 1;
            }
            double exp_amp = amp_sum[ph] / double(adm[ph]);
            double exp_rho = rho_sum[ph] / double(adm[ph]);
            double ch2 = 0.0;
            for (int k = 0; k < 8; ++k) {
                double cm = chir[ph][k] / double(adm[ph]);
                ch2 += cm * cm;
            }
            double exp_ch = std::sqrt(ch2);
            max_diff = std::max(max_diff, std::abs(r_amp - exp_amp));
            max_diff = std::max(max_diff, std::abs(r_rho - exp_rho));
            max_diff = std::max(max_diff, std::abs(r_ch - exp_ch));
            ++phases_checked;
        } else if (sl.rfind("CERT_ESM_RELAPSE ", 0) == 0) {
            std::istringstream cs(sl);
            std::string tok, row_tok, ph_tok;
            cs >> tok >> row_tok >> ph_tok;
            int64_t vals[26];
            for (int k = 0; k < 26; ++k) cs >> vals[k];
            bool ok = (row_tok == "row=" + std::to_string(best_row)) &&
                      (ph_tok == "ph=" + std::to_string(best_ph));
            for (int k = 0; k < 8; ++k) ok = ok && (vals[k] == ba[k] + 120);
            for (int k = 0; k < 8; ++k) ok = ok && (vals[8 + k] == bb[k] + 120);
            for (int k = 0; k < 8; ++k) ok = ok && (vals[16 + k] == bc[k] + 120);
            ok = ok && (vals[24] == best_asq) && (vals[25] == best_asq / 64);
            cert_ok = ok;
        } else if (sl.rfind("SUMMARY ", 0) == 0) {
            sum_ok = (sl.find("na_refused=" + std::to_string(na_refused)) != std::string::npos) &&
                     (sl.find("ar2_nz=0 ") != std::string::npos);
        }
    }

    if (phases_checked != 5 || !cert_ok || !sum_ok || max_diff > 1.0e-9) {
        std::cerr << "ESM_TWIN_FAIL phases=" << phases_checked
                  << " cert_ok=" << cert_ok << " sum_ok=" << sum_ok
                  << " max_diff=" << max_diff << "\n";
        return 1;
    }
    std::printf("ESM_TWIN_PASS rows=%zu na_refused=%lld phases=%d cert_exact=1/1 max_diff=%.3e tol=1.000e-09\n",
                rows.size(), (long long)na_refused, phases_checked, max_diff);
    return 0;
}
