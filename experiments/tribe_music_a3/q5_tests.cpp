// [Sato] A3 Q5 — Hand-derived verification cases (CONTRACT.md Section 8, C++23)
// Tests the exact functions of q5.cpp on all six hand-derived cases:
//   (a) two correlated regressors with known slopes, noise free: residual zero
//   (b) one regressor: equal to the Q4 single-regressor rule
//   (c) loudness alignment: an impulse at one second of the file lands at the phase of Section 1
//   (d) one-sided removal leaves the untouched parcels bit-identical
//   (e) the shift rule at R = 6
//   (f) refusal on collinear columns (non-zero exit, names the offending column)
// Build: g++ -std=c++23 -O2 -ffp-contract=off -pthread -Wall -Wextra -Werror q5_tests.cpp -lz -o q5_tests

#define Q5_LIBRARY_ONLY
#include "q5.cpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <numbers>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

namespace {

[[noreturn]] void fail_test(const std::string& case_id, const std::string& msg) {
    std::fprintf(stderr, "FAIL [%s]: %s\n", case_id.c_str(), msg.c_str());
    std::fflush(stderr);
    std::_Exit(1);
}

void require_true(bool cond, const std::string& case_id, const std::string& msg) {
    if (!cond) fail_test(case_id, msg);
}

// ---------------------------------------------------------------------------
// Case (a): two correlated regressors with known slopes, noise free -> residual zero
// ---------------------------------------------------------------------------
void test_case_a() {
    // Subcase A1: 8-sample exact hand-derived orthogonal basis (u, v) per half,
    // transformed into correlated regressors with Pearson r = 0.6 and arbitrary raw affine scales:
    //   z_1 = u
    //   z_2 = 0.6 * u + 0.8 * v   (mean 0, population variance 0.36 + 0.64 = 1, corr(z_1, z_2) = 0.6)
    //   x_1 = 4.0 * u + 10.0,  x_2 = 2.5 * (0.6 * u + 0.8 * v) - 3.0
    // Known slopes on z-scored columns: b_1 = 3.25, b_2 = -2.5.
    // Note: marginal 1-regressor slope on z_1 would be 3.25 + 0.6*(-2.5) = 1.75 != 3.25;
    // only joint least squares recovers (3.25, -2.5) and yields exact zero residual.
    {
        constexpr int64_t N = 8;
        const std::array<double, N> ua = {1, 1, 1, 1, -1, -1, -1, -1};
        const std::array<double, N> va = {1, 1, -1, -1, 1, 1, -1, -1};
        const std::array<double, N> ub = {1, -1, 1, -1, 1, -1, 1, -1};
        const std::array<double, N> vb = {1, -1, -1, 1, 1, -1, -1, 1};

        std::array<double, N> xa1{}, xa2{}, xb1{}, xb2{}, ya{}, yb{}, ra{}, rb{};
        constexpr double b1 = 3.25;
        constexpr double b2 = -2.5;
        for (size_t t = 0; t < N; ++t) {
            const double za1 = ua[t];
            const double za2 = 0.6 * ua[t] + 0.8 * va[t];
            const double zb1 = ub[t];
            const double zb2 = 0.6 * ub[t] + 0.8 * vb[t];
            xa1[t] = 4.0 * za1 + 10.0;
            xa2[t] = 2.5 * za2 - 3.0;
            xb1[t] = 7.0 * zb1 - 5.0;
            xb2[t] = 0.5 * zb2 + 12.0;
            ya[t] = b1 * za1 + b2 * za2;
            yb[t] = b1 * zb1 + b2 * zb2;
        }

        const double* xa_cols[2] = {xa1.data(), xa2.data()};
        const double* xb_cols[2] = {xb1.data(), xb2.data()};
        const std::string_view names[2] = {"reg1", "reg2"};
        q5::crossfit_residual_multi_1d(ya.data(), xa_cols, yb.data(), xb_cols,
                                       names, 2, N, ra.data(), rb.data(), "case_a1");

        double max_abs = 0.0;
        for (size_t t = 0; t < N; ++t) {
            max_abs = std::max(max_abs, std::max(std::abs(ra[t]), std::abs(rb[t])));
        }
        require_true(max_abs < 1.0e-14, "8(a)",
                     "A1 residual not zero: max_abs=" + q5::fmt_f64(max_abs));
    }

    // Subcase A2: Full half length N = 1620 (3 runs x 4 reps x 135 phases), tiled over 4 reps,
    // strong correlation r = 0.8 (0.8*u + 0.6*v), slopes b_1 = -1.8, b_2 = 4.2.
    {
        constexpr int64_t N = q5::kHalfSamples;
        std::vector<double> xa1(N), xa2(N), xb1(N), xb2(N), ya(N), yb(N), ra(N), rb(N);
        constexpr double two_pi = 2.0 * std::numbers::pi;
        constexpr double root2 = std::numbers::sqrt2;
        constexpr double b1 = -1.8;
        constexpr double b2 = 4.2;

        for (int64_t rh = 0; rh < q5::kRunsPerHalf; ++rh) {
            for (int64_t rep = 0; rep < q5::kNumReps; ++rep) {
                const int64_t base = (rh * q5::kNumReps + rep) * q5::kPhasesPerRun;
                for (int64_t tau = 0; tau < q5::kPhasesPerRun; ++tau) {
                    const double ang_a = two_pi * static_cast<double>((rh + 1) * tau) / 135.0;
                    const double ang_b = two_pi * static_cast<double>((rh + 4) * tau) / 135.0;
                    const double ua = root2 * std::cos(ang_a);
                    const double va = root2 * std::sin(ang_a);
                    const double ub = root2 * std::cos(ang_b);
                    const double vb = root2 * std::sin(ang_b);

                    const double za1 = ua;
                    const double za2 = 0.8 * ua + 0.6 * va;
                    const double zb1 = ub;
                    const double zb2 = 0.8 * ub + 0.6 * vb;

                    const size_t idx = static_cast<size_t>(base + tau);
                    xa1[idx] = 3.0 * za1 - 1.2;
                    xa2[idx] = 0.4 * za2 + 2.7;
                    xb1[idx] = 1.5 * zb1 + 0.9;
                    xb2[idx] = 9.0 * zb2 - 4.1;
                    ya[idx] = b1 * za1 + b2 * za2;
                    yb[idx] = b1 * zb1 + b2 * zb2;
                }
            }
        }

        const double* xa_cols[2] = {xa1.data(), xa2.data()};
        const double* xb_cols[2] = {xb1.data(), xb2.data()};
        const std::string_view names[2] = {"x_g", "x_d"};
        q5::crossfit_residual_multi_1d(ya.data(), xa_cols, yb.data(), xb_cols,
                                       names, 2, N, ra.data(), rb.data(), "case_a2");

        double max_abs = 0.0;
        for (size_t t = 0; t < static_cast<size_t>(N); ++t) {
            max_abs = std::max(max_abs, std::max(std::abs(ra[t]), std::abs(rb[t])));
        }
        require_true(max_abs < 1.0e-13, "8(a)",
                     "A2 1620-sample residual not zero: max_abs=" + q5::fmt_f64(max_abs));
    }
    std::printf("[q5_tests] PASS (a) two correlated regressors, noise free -> zero residual\n");
}

// ---------------------------------------------------------------------------
// Case (b): one regressor: equal to the Q4 single-regressor rule
// ---------------------------------------------------------------------------
void test_case_b() {
    // Subcase B1: 4-sample hand-derived closed-form test
    //   Half A: x_A = [1, -1, 1, -1] (z_A = [1, -1, 1, -1]), y_A = [3, 1, 5, -1] -> b_A = 2
    //   Half B: x_B = [3, 1, -1, 1]  (mean=1, pop_sd=sqrt(2), z_B = [sqrt(2), 0, -sqrt(2), 0]),
    //           y_B = [4, 2, 0, -2]  -> b_B = sqrt(2)
    //   Exact cross-fitted residuals:
    //     res_A = y_A - b_B * z_A = [3 - sqrt(2), 1 + sqrt(2), 5 - sqrt(2), -1 + sqrt(2)]
    //     res_B = y_B - b_A * z_B = [4 - 2*sqrt(2), 2, 2*sqrt(2), -2]
    {
        constexpr int64_t N = 4;
        const std::array<double, N> xa = {1.0, -1.0, 1.0, -1.0};
        const std::array<double, N> xb = {3.0, 1.0, -1.0, 1.0};
        const std::array<double, N> ya = {3.0, 1.0, 5.0, -1.0};
        const std::array<double, N> yb = {4.0, 2.0, 0.0, -2.0};
        const double rt2 = std::sqrt(2.0);
        const std::array<double, N> exact_ra = {3.0 - rt2, 1.0 + rt2, 5.0 - rt2, -1.0 + rt2};
        const std::array<double, N> exact_rb = {4.0 - 2.0 * rt2, 2.0, 2.0 * rt2, -2.0};

        std::array<double, N> ra_q5{}, rb_q5{}, ra_q4{}, rb_q4{};
        const double* xa_cols[1] = {xa.data()};
        const double* xb_cols[1] = {xb.data()};
        const std::string_view names[1] = {"T"};
        q5::crossfit_residual_multi_1d(ya.data(), xa_cols, yb.data(), xb.data() ? xb_cols : xb_cols,
                                       names, 1, N, ra_q5.data(), rb_q5.data(), "case_b1");
        q5::crossfit_residual_q4_single_1d(ya.data(), xa.data(), yb.data(), xb.data(),
                                           N, ra_q4.data(), rb_q4.data());

        for (size_t t = 0; t < N; ++t) {
            require_true(std::abs(ra_q5[t] - exact_ra[t]) < 1.0e-14 &&
                         std::abs(rb_q5[t] - exact_rb[t]) < 1.0e-14,
                         "8(b)", "B1 hand-derived mismatch");
            require_true(std::abs(ra_q5[t] - ra_q4[t]) < 1.0e-15 &&
                         std::abs(rb_q5[t] - rb_q4[t]) < 1.0e-15,
                         "8(b)", "B1 Q5(K=1) vs Q4 mismatch");
        }
    }

    // Subcase B2: Full 200 parcels x 1620 samples noisy series compared against Q4 rule
    {
        constexpr size_t total = static_cast<size_t>(q5::kNumParcels * q5::kHalfSamples);
        std::vector<double> ya(total), yb(total), xa(total), xb(total);
        for (size_t i = 0; i < total; ++i) {
            const double fi = static_cast<double>(i + 1);
            xa[i] = 1.7 * std::sin(0.031 * fi) - 0.4 * std::cos(0.017 * fi) + 0.25;
            xb[i] = 2.3 * std::cos(0.029 * fi) + 0.8 * std::sin(0.013 * fi) - 0.60;
            ya[i] = 0.65 * xa[i] + std::sin(0.113 * fi);
            yb[i] = 0.40 * xb[i] + std::cos(0.097 * fi);
        }

        std::vector<double> ra_q4(total), rb_q4(total), ra_q5(total), rb_q5(total);
        q5::crossfit_residual_q4_single_200(ya.data(), xa.data(), yb.data(), xb.data(),
                                            ra_q4.data(), rb_q4.data());
        const std::string_view names[1] = {"T"};
        for (int64_t p = 0; p < q5::kNumParcels; ++p) {
            const size_t off = static_cast<size_t>(p * q5::kHalfSamples);
            const double* xa_cols[1] = {xa.data() + off};
            const double* xb_cols[1] = {xb.data() + off};
            q5::crossfit_residual_multi_1d(ya.data() + off, xa_cols, yb.data() + off, xb_cols,
                                           names, 1, q5::kHalfSamples,
                                           ra_q5.data() + off, rb_q5.data() + off, "case_b2");
        }

        double max_diff = 0.0;
        for (size_t i = 0; i < total; ++i) {
            max_diff = std::max(max_diff, std::abs(ra_q5[i] - ra_q4[i]));
            max_diff = std::max(max_diff, std::abs(rb_q5[i] - rb_q4[i]));
        }
        require_true(max_diff < 1.0e-14, "8(b)",
                     "B2 200x1620 Q5(K=1) vs Q4 max_diff=" + q5::fmt_f64(max_diff));
    }
    std::printf("[q5_tests] PASS (b) single regressor matches Q4 rule exactly (< 1e-14)\n");
}

// ---------------------------------------------------------------------------
// Case (c): loudness alignment: an impulse at one second of the file lands at
//           the phase given by Section 1 (t = 15 + 150*q + p + 5)
// ---------------------------------------------------------------------------
void test_case_c() {
    auto h_val = [](int64_t tau) -> double {
        if (tau < 0 || tau > 32) return 0.0;
        const double t = static_cast<double>(tau);
        return (std::pow(t, 5) * std::exp(-t)) / 120.0 -
               (std::pow(t, 15) * std::exp(-t)) / (6.0 * 1307674368000.0);
    };

    // Subcase C1: Impulse at file second t0 = 50 (in repetition q = 0: t = 20 + p => onset t=50 is p=30,
    // HRF peak tau=5 at measured second t=55 lands at phase p=35).
    {
        constexpr int64_t t0 = 50;
        std::array<double, q5::kPredSeconds> rms{};
        rms.fill(0.0);
        rms[static_cast<size_t>(t0)] = 1.0;

        const auto res = q5::convolve_and_align_loudness(rms);

        for (int64_t t = 0; t < q5::kPredSeconds; ++t) {
            require_true(std::abs(res.g[static_cast<size_t>(t)] - h_val(t - t0)) < 1.0e-16,
                         "8(c)", "C1 g[t] impulse response mismatch at t=" + std::to_string(t));
        }
        for (int64_t t = 1; t < q5::kPredSeconds - 1; ++t) {
            const double d_hand = 0.5 * (h_val(t + 1 - t0) - h_val(t - 1 - t0));
            require_true(std::abs(res.d[static_cast<size_t>(t)] - d_hand) < 1.0e-16,
                         "8(c)", "C1 d[t] derivative mismatch at t=" + std::to_string(t));
        }

        // For t0 = 50, support [50..82] lies strictly inside q = 0 (t = 20 + p => p in [30..62]);
        // repetitions q = 1, 2, 3 sample t >= 170 and contribute 0.
        std::array<double, q5::kPhasesPerRun> mg_hand{}, md_hand{};
        double sum_g = 0.0, sum_d = 0.0;
        for (int64_t p = 0; p < q5::kPhasesPerRun; ++p) {
            const int64_t tau = (20 + p) - t0; // p - 30
            mg_hand[static_cast<size_t>(p)] = 0.25 * h_val(tau);
            md_hand[static_cast<size_t>(p)] = 0.125 * (h_val(tau + 1) - h_val(tau - 1));
            sum_g += mg_hand[static_cast<size_t>(p)];
            sum_d += md_hand[static_cast<size_t>(p)];
        }
        const double mu_g = sum_g / 135.0;
        const double mu_d = sum_d / 135.0;

        int64_t peak_phase = 0;
        for (int64_t p = 0; p < q5::kPhasesPerRun; ++p) {
            const size_t pi = static_cast<size_t>(p);
            require_true(std::abs(res.x_g[pi] - (mg_hand[pi] - mu_g)) < 1.0e-16,
                         "8(c)", "C1 x_g[p] mismatch at p=" + std::to_string(p));
            require_true(std::abs(res.x_d[pi] - (md_hand[pi] - mu_d)) < 1.0e-16,
                         "8(c)", "C1 x_d[p] mismatch at p=" + std::to_string(p));
            if (res.x_g[pi] > res.x_g[static_cast<size_t>(peak_phase)]) peak_phase = p;
        }
        // Impulse at file second 50 (stimulus phase 50 - 15 = 35) has HRF peak at tau = 5 (t = 55),
        // which lands at phase p = 55 - 20 = 35, and first non-baseline x_g sample (tau = 1, t = 51) at p = 31.
        require_true(peak_phase == 35, "8(c)",
                     "C1 peak phase expected 35, got " + std::to_string(peak_phase));
        require_true(std::abs((res.x_g[30] + mu_g) - 0.0) < 1.0e-16 &&
                     (res.x_g[31] + mu_g) > 1.0e-4,
                     "8(c)", "C1 onset phase alignment failed at p=30/31");
        require_true(std::abs((res.x_d[29] + mu_d) - 0.0) < 1.0e-16 &&
                     std::abs((res.x_d[30] + mu_d) - 0.125 * h_val(1)) < 1.0e-16,
                     "8(c)", "C1 derivative onset alignment failed at p=29/30");
    }

    // Subcase C2: Impulse near end of file at t0 = 599 (q = 3, largest sampled t = 604 at p = 134 gets tau = 5)
    {
        constexpr int64_t t0 = 599;
        std::array<double, q5::kPredSeconds> rms{};
        rms.fill(0.0);
        rms[static_cast<size_t>(t0)] = 1.0;

        const auto res = q5::convolve_and_align_loudness(rms);
        int64_t peak_phase = 0;
        for (int64_t p = 0; p < q5::kPhasesPerRun; ++p) {
            if (res.x_g[static_cast<size_t>(p)] > res.x_g[static_cast<size_t>(peak_phase)]) {
                peak_phase = p;
            }
        }
        // At p = 134, q = 3: t = 15 + 450 + 134 + 5 = 604 => tau = 604 - 599 = 5 (HRF peak!)
        require_true(peak_phase == 134, "8(c)",
                     "C2 boundary t=604 peak phase expected 134, got " + std::to_string(peak_phase));
    }
    std::printf("[q5_tests] PASS (c) loudness impulse convolution, derivative, and phase alignment\n");
}

// ---------------------------------------------------------------------------
// Case (d): one-sided removal leaves the untouched parcels bit-identical
// ---------------------------------------------------------------------------
void test_case_d() {
    constexpr size_t total = static_cast<size_t>(q5::kNumParcels * q5::kHalfSamples);
    std::vector<double> ya(total), yb(total), ta(total), tb(total);

    for (int64_t p = 0; p < q5::kNumParcels; ++p) {
        for (int64_t t = 0; t < q5::kHalfSamples; ++t) {
            const size_t idx = static_cast<size_t>(p * q5::kHalfSamples + t);
            const double fp = static_cast<double>(p + 1);
            const double ft = static_cast<double>(t + 1);
            ta[idx] = std::sin(0.05 * ft + 0.1 * fp) + 0.3 * std::cos(0.02 * ft);
            tb[idx] = std::cos(0.04 * ft + 0.2 * fp) - 0.5 * std::sin(0.03 * ft);
            if (t == 0) {
                ya[idx] = -0.0; // negative zero bit pattern must also survive bit-identically
                yb[idx] = -0.0;
            } else {
                ya[idx] = 1.4 * ta[idx] + 0.7 * std::cos(0.11 * ft + fp);
                yb[idx] = 1.4 * tb[idx] + 0.7 * std::sin(0.09 * ft + fp);
            }
        }
    }

    std::array<uint8_t, q5::kNumParcels> aud_mask{};
    std::array<uint8_t, q5::kNumParcels> non_aud_mask{};
    non_aud_mask.fill(1);
    for (int ap : q5::kAudParcels) {
        aud_mask[static_cast<size_t>(ap)] = 1;
        non_aud_mask[static_cast<size_t>(ap)] = 0;
    }

    // ETo: remove T outside auditory five; auditory five must remain bit-identical to y
    std::vector<double> ra_eto(total, 123.0), rb_eto(total, 456.0);
    q5::apply_one_sided_removal_200(ya.data(), ta.data(), yb.data(), tb.data(),
                                    non_aud_mask, "T", ra_eto.data(), rb_eto.data(), "ETo");

    // ETa: remove T inside auditory five; 195 non-auditory parcels must remain bit-identical to y
    std::vector<double> ra_eta(total, 123.0), rb_eta(total, 456.0);
    q5::apply_one_sided_removal_200(ya.data(), ta.data(), yb.data(), tb.data(),
                                    aud_mask, "T", ra_eta.data(), rb_eta.data(), "ETa");

    for (int64_t p = 0; p < q5::kNumParcels; ++p) {
        const bool is_aud = (aud_mask[static_cast<size_t>(p)] != 0);
        double max_diff_eto = 0.0;
        double max_diff_eta = 0.0;
        for (int64_t t = 0; t < q5::kHalfSamples; ++t) {
            const size_t idx = static_cast<size_t>(p * q5::kHalfSamples + t);
            if (is_aud) {
                require_true(std::bit_cast<uint64_t>(ra_eto[idx]) == std::bit_cast<uint64_t>(ya[idx]) &&
                             std::bit_cast<uint64_t>(rb_eto[idx]) == std::bit_cast<uint64_t>(yb[idx]),
                             "8(d)", "ETo altered untouched AUD parcel " + std::to_string(p));
                max_diff_eta = std::max(max_diff_eta, std::abs(ra_eta[idx] - ya[idx]));
            } else {
                require_true(std::bit_cast<uint64_t>(ra_eta[idx]) == std::bit_cast<uint64_t>(ya[idx]) &&
                             std::bit_cast<uint64_t>(rb_eta[idx]) == std::bit_cast<uint64_t>(yb[idx]),
                             "8(d)", "ETa altered untouched non-AUD parcel " + std::to_string(p));
                max_diff_eto = std::max(max_diff_eto, std::abs(ra_eto[idx] - ya[idx]));
            }
        }
        if (is_aud) {
            require_true(max_diff_eta > 0.1, "8(d)", "ETa did not residualize AUD parcel");
        } else {
            require_true(max_diff_eto > 0.1, "8(d)", "ETo did not residualize non-AUD parcel");
        }
    }
    std::printf("[q5_tests] PASS (d) one-sided removal leaves untouched parcels bit-identical\n");
}

// ---------------------------------------------------------------------------
// Case (e): the shift rule at R = 6
// ---------------------------------------------------------------------------
void test_case_e() {
    // At R = 6: ((6 - 1 + k) mod 6) + 1 = ((5 + k) mod 6) + 1 => {1, 2, 3, 4, 5} for k = 1..5
    const std::array<int64_t, 5> expected_r6 = {1, 2, 3, 4, 5};
    for (int64_t k = 1; k <= 5; ++k) {
        const int64_t got_1b = q5::shifted_run_1based(6, k);
        const int64_t got_0b = q5::shifted_run_0based(5, k);
        require_true(got_1b == expected_r6[static_cast<size_t>(k - 1)], "8(e)",
                     "R=6 shift k=" + std::to_string(k) + " expected " +
                     std::to_string(expected_r6[static_cast<size_t>(k - 1)]) +
                     ", got " + std::to_string(got_1b));
        require_true(got_0b == got_1b - 1, "8(e)", "0-based vs 1-based shift mismatch at R=6");
    }

    // Also verify k=0 identity (own run = 6, used for own-run x_g, x_d in LTN1..LTN5 at R=6)
    // and full cyclic Latin property across R = 1..6, k = 1..5.
    require_true(q5::shifted_run_1based(6, 0) == 6, "8(e)", "R=6 k=0 own-run identity failed");
    for (int64_t r = 1; r <= 6; ++r) {
        std::array<int, 7> seen{};
        for (int64_t k = 1; k <= 5; ++k) {
            int64_t sr = q5::shifted_run_1based(r, k);
            require_true(sr >= 1 && sr <= 6 && sr != r && seen[static_cast<size_t>(sr)] == 0,
                         "8(e)", "cyclic shift bijection violated");
            seen[static_cast<size_t>(sr)] = 1;
        }
    }
    std::printf("[q5_tests] PASS (e) shift rule at R = 6 maps k=1..5 -> {1, 2, 3, 4, 5}\n");
}

// ---------------------------------------------------------------------------
// Case (f): refusal on collinear columns (non-zero exit, names the column)
// ---------------------------------------------------------------------------
void expect_refusal_in_child(const std::string& subcase,
                             const std::string& expected_col_name,
                             const std::string& forbidden_col_name,
                             const std::function<void()>& fn) {
    int pipefd[2] = {-1, -1};
    if (pipe(pipefd) != 0) fail_test("8(f)", "pipe() failed");

    pid_t pid = fork();
    if (pid < 0) fail_test("8(f)", "fork() failed");
    if (pid == 0) {
        close(pipefd[0]);
        dup2(pipefd[1], STDERR_FILENO);
        close(pipefd[1]);
        fn();
        std::_Exit(0);
    }

    close(pipefd[1]);
    std::string err_out;
    char buf[256];
    ssize_t nread = 0;
    while ((nread = read(pipefd[0], buf, sizeof(buf))) > 0) {
        err_out.append(buf, static_cast<size_t>(nread));
    }
    close(pipefd[0]);

    int status = 0;
    if (waitpid(pid, &status, 0) != pid) fail_test("8(f)", "waitpid() failed");
    require_true(WIFEXITED(status) && WEXITSTATUS(status) != 0, "8(f)",
                 subcase + ": expected non-zero exit on collinear columns, got exit 0");
    require_true(err_out.find(expected_col_name) != std::string::npos, "8(f)",
                 subcase + ": stderr did not name offending column '" + expected_col_name +
                 "' (got: " + err_out + ")");
    if (!forbidden_col_name.empty()) {
        require_true(err_out.find(forbidden_col_name) == std::string::npos, "8(f)",
                     subcase + ": stderr named non-offending column '" + forbidden_col_name + "'");
    }
}

void test_case_f() {
    constexpr int64_t N = 135;
    std::array<double, N> c0{}, c1{}, c2_orth{}, ya{}, yb{}, ra{}, rb{};
    for (int64_t t = 0; t < N; ++t) {
        const double ang = 2.0 * std::numbers::pi * static_cast<double>(t) / static_cast<double>(N);
        c0[static_cast<size_t>(t)] = std::cos(ang);
        c1[static_cast<size_t>(t)] = std::sin(ang);
        c2_orth[static_cast<size_t>(t)] = std::cos(2.0 * ang);
        ya[static_cast<size_t>(t)] = std::sin(3.0 * ang);
        yb[static_cast<size_t>(t)] = std::cos(3.0 * ang);
    }

    // F1: Exact affine collinearity (col1 = -3 * col0 + 7)
    expect_refusal_in_child("F1_exact_affine_collinear", "loud_d_collinear", "loud_g_ok", [&]() {
        std::array<double, N> col_dup{};
        for (size_t t = 0; t < N; ++t) col_dup[t] = -3.0 * c0[t] + 7.0;
        const double* xa_cols[2] = {c0.data(), col_dup.data()};
        const double* xb_cols[2] = {c0.data(), col_dup.data()};
        const std::string_view names[2] = {"loud_g_ok", "loud_d_collinear"};
        q5::crossfit_residual_multi_1d(ya.data(), xa_cols, yb.data(), xb_cols,
                                       names, 2, N, ra.data(), rb.data(), "case_f1");
    });

    // F2: Near-collinear 3rd column losing > 1 - 1e-10 of its squared norm
    // (perturbation 1e-7 => remaining squared norm fraction ~ 1e-14 < 1e-10)
    expect_refusal_in_child("F2_near_collinear_3col", "T_near_collinear", "x_g_ok", [&]() {
        std::array<double, N> col_near{};
        for (size_t t = 0; t < N; ++t) {
            col_near[t] = 0.6 * c0[t] - 0.8 * c1[t] + 1.0e-7 * c2_orth[t];
        }
        const double* xa_cols[3] = {c0.data(), c1.data(), col_near.data()};
        const double* xb_cols[3] = {c0.data(), c1.data(), col_near.data()};
        const std::string_view names[3] = {"x_g_ok", "x_d_ok", "T_near_collinear"};
        q5::crossfit_residual_multi_1d(ya.data(), xa_cols, yb.data(), xb_cols,
                                       names, 3, N, ra.data(), rb.data(), "case_f2");
    });

    // F3: Constant column
    expect_refusal_in_child("F3_constant_column", "const_regressor", "", [&]() {
        std::array<double, N> col_const{};
        col_const.fill(42.0);
        const double* xa_cols[1] = {col_const.data()};
        const double* xb_cols[1] = {col_const.data()};
        const std::string_view names[1] = {"const_regressor"};
        q5::crossfit_residual_multi_1d(ya.data(), xa_cols, yb.data(), xb_cols,
                                       names, 1, N, ra.data(), rb.data(), "case_f3");
    });

    // F4: Control above threshold (perturbation 1e-3 => remaining squared norm fraction ~ 1e-6 > 1e-10) must pass
    {
        std::array<double, N> col_ok{};
        for (size_t t = 0; t < N; ++t) {
            col_ok[t] = 0.6 * c0[t] - 0.8 * c1[t] + 1.0e-3 * c2_orth[t];
        }
        const double* xa_cols[3] = {c0.data(), c1.data(), col_ok.data()};
        const double* xb_cols[3] = {c0.data(), c1.data(), col_ok.data()};
        const std::string_view names[3] = {"x_g_ok", "x_d_ok", "T_above_tol"};
        q5::crossfit_residual_multi_1d(ya.data(), xa_cols, yb.data(), xb_cols,
                                       names, 3, N, ra.data(), rb.data(), "case_f4");
    }

    std::printf("[q5_tests] PASS (f) collinear columns refused with non-zero exit and column name\n");
}

} // namespace

int main() {
    test_case_a();
    test_case_b();
    test_case_c();
    test_case_d();
    test_case_e();
    test_case_f();
    std::printf("[q5_tests] ALL 6 SECTION-8 HAND-DERIVED CASES PASSED\n");
    return 0;
}
