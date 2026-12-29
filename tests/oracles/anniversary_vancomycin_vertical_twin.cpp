// tests/oracles/anniversary_vancomycin_vertical_twin.cpp
//
// Independent C++23 oracle twin for demos/anniversary_year1/vancomycin_vertical_closure.sio
// Implements from first principles:
//   1. Exact GLS / Chong-Mori information fusion & shared-calibrator covariance
//   2. Rump-Zimmermann-Boldo-Melquiond (2009) outward-rounded SoundEnclosure
//   3. ISO GUM first-order partial-derivative uncertainty propagation (Option 1 Matzke)
//   4. 15-integer micro-unit (10^6) certificate generation + cross-multiplication check
//
// Build:
//   g++ -std=c++23 -O2 -ffp-contract=off -Wall -Wextra -Werror tests/oracles/anniversary_vancomycin_vertical_twin.cpp -o /tmp/anniversary_vancomycin_vertical_twin
// Run:
//   /tmp/anniversary_vancomycin_vertical_twin <telemetry_stdout_file> <patient_a.cert> <patient_b.cert> [patient_a_live.scg patient_b_live.scg]

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_map>

namespace {

constexpr double kTol = 1e-12;
constexpr int64_t kMicroScale = 1'000'000;
constexpr double kWinLo = 400.0;
constexpr double kWinHi = 600.0;
constexpr int64_t kWinLoU = 400'000'000;
constexpr int64_t kWinHiU = 600'000'000;
constexpr double kZ95 = 1.96;

constexpr int64_t kSeDecidedAbove = 1;
constexpr int64_t kSeAbstainBand = 3;
constexpr int64_t kHeHeuristicOnly = 5;

struct Interval {
    double lo;
    double hi;
};

double se_phi() {
    return 1.1102230246251565e-16 * (1.0 + 2.220446049250313e-16);
}

double se_eta() {
    return 4.9406564584124654e-324;
}

double se_down(double r) {
    return r - (std::abs(r) * se_phi() + se_eta());
}

double se_up(double r) {
    return r + (std::abs(r) * se_phi() + se_eta());
}

Interval se_point(double x) {
    return {x, x};
}

Interval se_add(Interval a, Interval b) {
    return {se_down(a.lo + b.lo), se_up(a.hi + b.hi)};
}

Interval se_sub(Interval a, Interval b) {
    return {se_down(a.lo - b.hi), se_up(a.hi - b.lo)};
}

Interval se_mul(Interval a, Interval b) {
    double p1 = a.lo * b.lo;
    double p2 = a.lo * b.hi;
    double p3 = a.hi * b.lo;
    double p4 = a.hi * b.hi;
    return {se_down(std::min({p1, p2, p3, p4})), se_up(std::max({p1, p2, p3, p4}))};
}

Interval se_div(Interval a, Interval b) {
    if (b.lo <= 0.0 && b.hi >= 0.0) {
        std::cerr << "divisor encloses zero\n";
        std::exit(2);
    }
    double q1 = a.lo / b.lo;
    double q2 = a.lo / b.hi;
    double q3 = a.hi / b.lo;
    double q4 = a.hi / b.hi;
    return {se_down(std::min({q1, q2, q3, q4})), se_up(std::max({q1, q2, q3, q4}))};
}

int64_t se_decide(Interval v, double ep, double al, double c) {
    double lower = se_down(se_down(v.lo - ep) - al);
    double upper = se_up(se_up(v.hi + ep) + al);
    if (c < lower) return kSeDecidedAbove;
    if (upper < c) return 2;
    return kSeAbstainBand;
}

bool se_fits_window(Interval v, double ep, double al, double wlo, double whi) {
    double lower = se_down(se_down(v.lo - ep) - al);
    double upper = se_up(se_up(v.hi + ep) + al);
    return wlo <= lower && upper <= whi;
}

int64_t floor_nonneg_i64(double x) {
    auto n = static_cast<int64_t>(x);
    if (static_cast<double>(n) > x) --n;
    return n;
}

int64_t ceil_nonneg_i64(double x) {
    auto n = static_cast<int64_t>(x);
    if (static_cast<double>(n) < x) ++n;
    return n;
}

int64_t ceil_div_pos(__int128 num, __int128 den) {
    return static_cast<int64_t>((num + den - 1) / den);
}

struct PatientResult {
    double crcl_val, cl_val, auc_val;
    Interval crcl_enc, cl_enc, auc_enc;
    double crcl_u, cl_u, auc_u, al_95, ep_k;
    int64_t decision_lo;
    bool fits_window;
    std::array<int64_t, 15> pkt;
};

PatientResult eval_patient(
    int64_t age_yr,
    double weight,
    double weight_u_kg,
    double scr,
    double scr_u_mgdl,
    double dose24,
    double ep_k,
    int64_t weight_u_scaled,
    int64_t scr_u_scaled,
    int64_t dose24_u_scaled
) {
    double age_factor = static_cast<double>(140 - age_yr);
    double crcl_val = (age_factor * weight) / (72.0 * scr);
    double cl_val = (417.0 * crcl_val + 500.0) / 10000.0;
    double auc_val = dose24 / cl_val;

    Interval crcl_enc = se_div(
        se_mul(se_sub(se_point(140.0), se_point(static_cast<double>(age_yr))), se_point(weight)),
        se_mul(se_point(72.0), se_point(scr))
    );
    Interval cl_enc = se_div(
        se_add(se_mul(se_point(417.0), crcl_enc), se_point(500.0)),
        se_point(10000.0)
    );
    Interval auc_enc = se_div(se_point(dose24), cl_enc);

    double dcrcl_dw = age_factor / (72.0 * scr);
    double dcrcl_dscr = -crcl_val / scr;
    double crcl_u = std::sqrt((dcrcl_dw * weight_u_kg) * (dcrcl_dw * weight_u_kg) +
                              (dcrcl_dscr * scr_u_mgdl) * (dcrcl_dscr * scr_u_mgdl));
    double dcl_dcrcl = 417.0 / 10000.0;
    double cl_u = dcl_dcrcl * crcl_u;
    double dauc_dcl = -auc_val / cl_val;
    double auc_u = std::abs(dauc_dcl) * cl_u;
    double al_95 = kZ95 * auc_u;

    int64_t decision_lo = se_decide(auc_enc, ep_k, al_95, kWinLo);
    bool fits = se_fits_window(auc_enc, ep_k, al_95, kWinLo, kWinHi);

    double sf = static_cast<double>(kMicroScale);
    int64_t scr_lo_u = scr_u_scaled;
    int64_t scr_hi_u = scr_u_scaled;
    __int128 crcl_num = static_cast<__int128>(140 - age_yr) * weight_u_scaled * kMicroScale;
    int64_t crcl_lo_u = std::min(floor_nonneg_i64(crcl_enc.lo * sf),
                                 static_cast<int64_t>(crcl_num / (72 * scr_hi_u)));
    int64_t crcl_hi_u = std::max(ceil_nonneg_i64(crcl_enc.hi * sf),
                                 ceil_div_pos(crcl_num, static_cast<__int128>(72) * scr_lo_u));
    __int128 cl_lo_num = static_cast<__int128>(417) * crcl_lo_u + 500'000'000;
    __int128 cl_hi_num = static_cast<__int128>(417) * crcl_hi_u + 500'000'000;
    int64_t cl_lo_u = std::min(floor_nonneg_i64(cl_enc.lo * sf),
                               static_cast<int64_t>(cl_lo_num / 10000));
    int64_t cl_hi_u = std::max(ceil_nonneg_i64(cl_enc.hi * sf),
                               ceil_div_pos(cl_hi_num, 10000));
    __int128 auc_num = static_cast<__int128>(dose24_u_scaled) * kMicroScale;
    int64_t auc_lo_u = std::min(floor_nonneg_i64(auc_enc.lo * sf),
                                static_cast<int64_t>(auc_num / cl_hi_u));
    int64_t auc_hi_u = std::max(ceil_nonneg_i64(auc_enc.hi * sf),
                                ceil_div_pos(auc_num, cl_lo_u));
    int64_t ep_k_u = ceil_nonneg_i64(ep_k * sf);
    int64_t al_95_u = ceil_nonneg_i64(al_95 * sf);

    auto check = [](bool ok, const char* msg) {
        if (!ok) {
            std::cerr << "Cross-mul invariant failed: " << msg << "\n";
            std::exit(3);
        }
    };
    check(static_cast<__int128>(crcl_lo_u) * 72 * scr_hi_u <= crcl_num, "crcl_lo");
    check(crcl_num <= static_cast<__int128>(crcl_hi_u) * 72 * scr_lo_u, "crcl_hi");
    check(static_cast<__int128>(cl_lo_u) * 10000 <= cl_lo_num, "cl_lo");
    check(cl_hi_num <= static_cast<__int128>(cl_hi_u) * 10000, "cl_hi");
    check(static_cast<__int128>(auc_lo_u) * cl_hi_u <= auc_num, "auc_lo");
    check(auc_num <= static_cast<__int128>(auc_hi_u) * cl_lo_u, "auc_hi");

    return {
        crcl_val, cl_val, auc_val,
        crcl_enc, cl_enc, auc_enc,
        crcl_u, cl_u, auc_u, al_95, ep_k,
        decision_lo, fits,
        {age_yr, weight_u_scaled, scr_lo_u, scr_hi_u, dose24_u_scaled,
         crcl_lo_u, crcl_hi_u, cl_lo_u, cl_hi_u, auc_lo_u, auc_hi_u,
         ep_k_u, al_95_u, kWinLoU, kWinHiU}
    };
}

std::string format_cert(const std::array<int64_t, 15>& pkt) {
    std::ostringstream oss;
    for (size_t i = 0; i < pkt.size(); ++i) {
        if (i > 0) oss << ' ';
        oss << pkt[i];
    }
    oss << '\n';
    return oss.str();
}

std::string read_file_all(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        std::cerr << "Cannot open file: " << path << "\n";
        std::exit(4);
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 4 && argc != 6) {
        std::cerr << "Usage: " << argv[0] << " <telemetry.txt> <patient_a.cert> <patient_b.cert> [patient_a_live.scg patient_b_live.scg]\n";
        return 1;
    }

    // Parse Sounio KEY=VALUE telemetry (split PA and PB channel blocks cleanly).
    std::unordered_map<std::string, std::string> kv;
    std::string section;
    std::ifstream tel(argv[1]);
    if (!tel) {
        std::cerr << "Cannot open telemetry: " << argv[1] << "\n";
        return 1;
    }
    std::string line;
    while (std::getline(tel, line)) {
        auto eq = line.find('=');
        if (eq == std::string::npos) continue;
        std::string key = line.substr(0, eq);
        std::string val = line.substr(eq + 1);
        if (key == "PA_CHANNELS_BEGIN") { section = "PA_"; continue; }
        if (key == "PA_CHANNELS_END")   { section = ""; continue; }
        if (key == "PB_CHANNELS_BEGIN") { section = "PB_"; continue; }
        if (key == "PB_CHANNELS_END")   { section = ""; continue; }
        kv[section + key] = val;
    }

    double max_diff = 0.0;
    int fails = 0;

    auto check_i64 = [&](const std::string& key, int64_t expected) {
        auto it = kv.find(key);
        if (it == kv.end()) {
            std::cerr << "MISSING KEY: " << key << "\n";
            ++fails;
            return;
        }
        int64_t got = std::stoll(it->second);
        if (got != expected) {
            std::cerr << "MISMATCH " << key << ": got=" << got << " expected=" << expected << "\n";
            ++fails;
        }
    };

    auto check_f64 = [&](const std::string& key, double expected) {
        auto it_dec = kv.find(key);
        auto it_bits = kv.find(key + "_BITS");
        if (it_dec == kv.end() || it_bits == kv.end()) {
            std::cerr << "MISSING KEY: " << key << " (or _BITS)\n";
            ++fails;
            return;
        }
        double got_dec = std::stod(it_dec->second);
        int64_t bits = std::stoll(it_bits->second);
        double got_bits = std::bit_cast<double>(bits);
        double diff_dec = std::abs(got_dec - expected);
        double diff_bits = std::abs(got_bits - expected);
        max_diff = std::max({max_diff, diff_dec, diff_bits});
        if (!(diff_dec < kTol) || !(diff_bits < kTol)) {
            std::cerr << std::setprecision(17)
                      << "FLOAT MISMATCH " << key
                      << ": got_dec=" << got_dec
                      << " got_bits=" << got_bits
                      << " expected=" << expected
                      << " diff_dec=" << diff_dec
                      << " diff_bits=" << diff_bits << "\n";
            ++fails;
        }
    };

    // Station 1: Independent GLS / Chong-Mori derivation
    // x = 1.40 +/- 0.10, y = 1.42 +/- 0.12, z = 1.38 +/- 0.08
    double ix = 1.0 / (0.10 * 0.10);
    double iy = 1.0 / (0.12 * 0.12);
    double iz = 1.0 / (0.08 * 0.08);
    double itot = ix + iy + iz;
    double wx = ix / itot, wy = iy / itot, wz = iz / itot;
    double mean_s1 = wx * 1.40 + wy * 1.42 + wz * 1.38;
    double var_s1 = 1.0 / itot;

    // Shared calibrator: u_cal = 0.05, u_a = 0.06, u_b = 0.08
    double cov_cal = 0.05 * 0.05;
    double va_cal = cov_cal + 0.06 * 0.06;
    double vb_cal = cov_cal + 0.08 * 0.08;
    double wa_cal = (vb_cal - cov_cal) / (va_cal + vb_cal - 2.0 * cov_cal);
    double wb_cal = 1.0 - wa_cal;
    double mean_cal = wa_cal * 1.40 + wb_cal * 1.42;
    double var_cal = wa_cal * wa_cal * va_cal + wb_cal * wb_cal * vb_cal + 2.0 * wa_cal * wb_cal * cov_cal;

    check_i64("S1_NAIVE_STATUS", 2);
    check_i64("S1_NAIVE_OFFENDING_A", 103);
    check_i64("S1_CM_STATUS", 0);
    check_i64("S1_CM_SUBTRACTED", 103);
    check_f64("S1_CM_MEAN", mean_s1);
    check_f64("S1_CM_VAR", var_s1);
    check_f64("S1_CM_WX", wx);
    check_f64("S1_CM_WY", wy);
    check_f64("S1_CM_WZ", wz);
    check_i64("S1_JOINT_STATUS", 0);
    check_f64("S1_JOINT_MEAN", mean_s1);
    check_f64("S1_JOINT_VAR", var_s1);
    check_f64("S1_JOINT_WX", wx);
    check_f64("S1_JOINT_WY", wy);
    check_f64("S1_JOINT_WZ", wz);
    check_f64("S1_CAL_COV", cov_cal);
    check_f64("S1_CAL_MEAN", mean_cal);
    check_f64("S1_CAL_VAR", var_cal);
    check_f64("S1_CAL_WA", wa_cal);
    check_i64("S1_DEP_REFUSAL_STATUS", 3);

    // Station 2: Independent Patient A & B evaluation
    auto pa = eval_patient(65, 70.0, 1.0, 1.40, 0.14, 1000.0, 15.0, 70'000'000, 1'400'000, 1'000'000'000);
    auto pb = eval_patient(65, 70.0, 0.25, 1.32, 0.025, 1200.0, 5.0, 70'000'000, 1'320'000, 1'200'000'000);

    auto check_patient = [&](const std::string& p, const PatientResult& r) {
        check_f64(p + "_CRCL_VAL", r.crcl_val);
        check_f64(p + "_CRCL_LO", r.crcl_enc.lo);
        check_f64(p + "_CRCL_HI", r.crcl_enc.hi);
        check_f64(p + "_CRCL_U", r.crcl_u);
        check_f64(p + "_CL_VAL", r.cl_val);
        check_f64(p + "_CL_LO", r.cl_enc.lo);
        check_f64(p + "_CL_HI", r.cl_enc.hi);
        check_f64(p + "_CL_U", r.cl_u);
        check_f64(p + "_AUC_VAL", r.auc_val);
        check_f64(p + "_AUC_LO", r.auc_enc.lo);
        check_f64(p + "_AUC_HI", r.auc_enc.hi);
        check_f64(p + "_AUC_U", r.auc_u);
        check_f64(p + "_AL_95", r.al_95);
        check_f64(p + "_EP_K", r.ep_k);
        check_i64(p + "_DECISION_LO", r.decision_lo);
        check_i64(p + "_FITS_WINDOW", r.fits_window ? 1 : 0);
    };

    check_patient("PA", pa);
    check_i64("PA_DECISION_LO", kSeAbstainBand);
    check_i64("PA_FITS_WINDOW", 0);
    check_i64("PA_HEURISTIC_DEC", kHeHeuristicOnly);

    check_patient("PB", pb);
    check_i64("PB_DECISION_LO", kSeDecidedAbove);
    check_i64("PB_FITS_WINDOW", 1);
    check_i64("PB_AUTH_STATUS", 1);
    check_f64("PB_AUTH_WIN_LO", kWinLo);
    check_f64("PB_AUTH_WIN_HI", kWinHi);

    // Station 3: Exact byte-for-byte .cert equality
    std::string expected_a = format_cert(pa.pkt);
    std::string expected_b = format_cert(pb.pkt);
    std::string got_a = read_file_all(argv[2]);
    std::string got_b = read_file_all(argv[3]);

    if (got_a != expected_a) {
        std::cerr << "CERT A MISMATCH\n  got:      [" << got_a << "]\n  expected: [" << expected_a << "]\n";
        ++fails;
    }
    if (got_b != expected_b) {
        std::cerr << "CERT B MISMATCH\n  got:      [" << got_b << "]\n  expected: [" << expected_b << "]\n";
        ++fails;
    }

    auto format_scg = [](int64_t w_u_sd, int64_t scr_u_sd, int64_t ep_k_u, bool paired_cancel) {
        std::ostringstream oss;
        oss << "# G1\n"
            << "bound Mul { m : (Self,Self) -> tracked; contract PreservesNoK }\n"
            << "impl Mul for Knowledge { m = mul(1,fst(x),snd(x)) }\n"
            << "fn authorize_auc<T:Mul + Precise>(x:(T,T)) = require(Mul.m[T](x))\n"
            << "run let w = gauss(1," << w_u_sd << ") in let scr = gauss(2," << scr_u_sd
            << ") in let k = knight(3,-" << ep_k_u << "," << ep_k_u
            << ",quantity) in require((authorize_auc@1[K[{q1,q2};{};[]]](((w + scr),(w + scr))) + "
            << (paired_cancel ? "(k - k)))\n" : "k))\n");
        return oss.str();
    };

    if (argc >= 6) {
        std::string exp_scg_a = format_scg(1000000, 140000, pa.pkt[11], false);
        std::string exp_scg_b = format_scg(250000, 25000, pb.pkt[11], true);
        std::string got_scg_a = read_file_all(argv[4]);
        std::string got_scg_b = read_file_all(argv[5]);
        if (got_scg_a != exp_scg_a) {
            std::cerr << "SCG A MISMATCH\n  got:\n" << got_scg_a << "  expected:\n" << exp_scg_a;
            ++fails;
        }
        if (got_scg_b != exp_scg_b) {
            std::cerr << "SCG B MISMATCH\n  got:\n" << got_scg_b << "  expected:\n" << exp_scg_b;
            ++fails;
        }
    }

    // Strict window checks matching Sporos certificate semantics:
    if (pa.pkt[9] - pa.pkt[11] - pa.pkt[12] >= pa.pkt[13]) {
        std::cerr << "Patient A certificate unexpectedly passes lower window bound\n";
        ++fails;
    }
    if (pb.pkt[9] - pb.pkt[11] - pb.pkt[12] < pb.pkt[13] ||
        pb.pkt[10] + pb.pkt[11] + pb.pkt[12] > pb.pkt[14]) {
        std::cerr << "Patient B certificate fails therapeutic window containment\n";
        ++fails;
    }

    if (fails == 0) {
        std::cout << std::scientific << std::setprecision(3)
                  << "TWIN_PASS max_diff=" << max_diff
                  << " tol=" << kTol
                  << " cert_a_bytes=" << got_a.size()
                  << " cert_b_bytes=" << got_b.size() << "\n";
        return 0;
    }
    std::cerr << "TWIN_FAIL fails=" << fails << " max_diff=" << max_diff << "\n";
    return 1;
}
