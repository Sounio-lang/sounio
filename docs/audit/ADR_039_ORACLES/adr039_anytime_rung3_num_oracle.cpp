// adr039_anytime_rung3_num_oracle.cpp -- Independent C++23 Reference Oracle for ADR-039
// Compile: g++ -std=c++23 -O2 -Wall -Wextra -Werror -ffp-contract=off ...

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace {

constexpr double kPi = 3.14159265358979323846;

uint64_t xorshift64(uint64_t& s) {
    uint64_t x = s;
    x ^= (x << 13);
    x ^= (x >> 7);
    x ^= (x << 17);
    s = x;
    return x;
}

double u01_from_u64(uint64_t x) {
    uint64_t low = x & 0x000fffffffffffffULL;
    return static_cast<double>(low) / 4503599627370496.0;
}

struct Vec3 {
    double x0, x1, x2;
};

struct Mat3 {
    double m[3][3];
};

double dot3(Vec3 a, Vec3 b) {
    return a.x0 * b.x0 + a.x1 * b.x1 + a.x2 * b.x2;
}

Vec3 mulvec3(const Mat3& A, Vec3 v) {
    return {
        A.m[0][0] * v.x0 + A.m[0][1] * v.x1 + A.m[0][2] * v.x2,
        A.m[1][0] * v.x0 + A.m[1][1] * v.x1 + A.m[1][2] * v.x2,
        A.m[2][0] * v.x0 + A.m[2][1] * v.x1 + A.m[2][2] * v.x2,
    };
}

Mat3 invert3(const Mat3& A) {
    double c00 = A.m[1][1] * A.m[2][2] - A.m[1][2] * A.m[2][1];
    double c01 = -(A.m[1][0] * A.m[2][2] - A.m[1][2] * A.m[2][0]);
    double c02 = A.m[1][0] * A.m[2][1] - A.m[1][1] * A.m[2][0];
    double det = A.m[0][0] * c00 + A.m[0][1] * c01 + A.m[0][2] * c02;
    if (std::abs(det) < 1.0e-15) std::abort();
    double inv_det = 1.0 / det;
    double c10 = -(A.m[0][1] * A.m[2][2] - A.m[0][2] * A.m[2][1]);
    double c11 = A.m[0][0] * A.m[2][2] - A.m[0][2] * A.m[2][0];
    double c12 = -(A.m[0][0] * A.m[2][1] - A.m[0][1] * A.m[2][0]);
    double c20 = A.m[0][1] * A.m[1][2] - A.m[0][2] * A.m[1][1];
    double c21 = -(A.m[0][0] * A.m[1][2] - A.m[0][2] * A.m[1][0]);
    double c22 = A.m[0][0] * A.m[1][1] - A.m[0][1] * A.m[1][0];
    Mat3 res{};
    res.m[0][0] = c00 * inv_det; res.m[0][1] = c10 * inv_det; res.m[0][2] = c20 * inv_det;
    res.m[1][0] = c01 * inv_det; res.m[1][1] = c11 * inv_det; res.m[1][2] = c21 * inv_det;
    res.m[2][0] = c02 * inv_det; res.m[2][1] = c12 * inv_det; res.m[2][2] = c22 * inv_det;
    return res;
}

void pk_shear_fwd(int64_t& s0, int64_t& s1, int64_t dose, int64_t eta) {
    s0 += 2 * s1 + dose - eta;
    s1 += s0;
}

void pk_shear_inv(int64_t& s0, int64_t& s1, int64_t dose, int64_t eta) {
    s1 -= s0;
    s0 -= 2 * s1 + dose - eta;
}

double euler_solve(double c0, double k, double t_end, int n_steps) {
    double dt = t_end / static_cast<double>(n_steps);
    double c = c0;
    for (int i = 0; i < n_steps; ++i) {
        c = c + dt * (-k * c);
    }
    return c;
}

double rk2_solve(double c0, double k, double t_end, int n_steps) {
    double dt = t_end / static_cast<double>(n_steps);
    double c = c0;
    for (int i = 0; i < n_steps; ++i) {
        double k1 = -k * c;
        double c_mid = c + dt * k1;
        double k2 = -k * c_mid;
        c = c + 0.5 * dt * (k1 + k2);
    }
    return c;
}

int allocate_decision(double margin, double delta_num, double r_lab) {
    if (delta_num + r_lab < margin) return 0; // CERTIFIED_DECISION
    if (margin <= delta_num || r_lab < delta_num) return 1; // REFINE_GPU_MESH
    return 2; // DRAW_WETLAB_ASSAY
}

int check1_ville_stopping_and_efusion() {
    constexpr int N_TRIALS = 4000;
    constexpr int N_DAYS = 14;
    constexpr double RHO = 4.0;
    constexpr double ALPHA = 0.05;
    constexpr double Z975 = 1.959963984540054;
    constexpr double THRESH_E = 1.0 / ALPHA; // 20.0

    uint64_t rng = 0x1239beef56789abcULL;
    int fixed_hits = 0;
    int naive_hits = 0;
    int ville_hits = 0;
    int ville_cs_miss = 0;
    int prod_hits = 0;
    int conv_hits = 0;
    double prod_sum = 0.0;
    double conv_sum = 0.0;

    for (int tr = 0; tr < N_TRIALS; ++tr) {
        double sum_y = 0.0;
        bool naive_crossed = false;
        bool ville_crossed = false;
        bool cs_missed = false;

        int day = 1;
        while (day <= N_DAYS) {
            uint64_t raw1 = xorshift64(rng);
            double u1_raw = u01_from_u64(raw1);
            double u1 = (u1_raw < 1.0e-12) ? 1.0e-12 : u1_raw;
            uint64_t raw2 = xorshift64(rng);
            double u2 = u01_from_u64(raw2);
            double z = std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * kPi * u2);

            sum_y += z;
            double nd = static_cast<double>(day);
            double z_fixed = std::abs(sum_y) / std::sqrt(nd);
            if (z_fixed > Z975) {
                naive_crossed = true;
            }
            if (day == N_DAYS && z_fixed > Z975) {
                fixed_hits++;
            }

            double m_val = std::sqrt(RHO / (RHO + nd)) *
                           std::exp((sum_y * sum_y) / (2.0 * (RHO + nd)));
            if (m_val >= THRESH_E) {
                ville_crossed = true;
            }

            double radius = std::sqrt(2.0 * (nd + RHO) *
                                      std::log((1.0 / ALPHA) * std::sqrt((nd + RHO) / RHO))) /
                            nd;
            double mean_y = sum_y / nd;
            if (mean_y - radius > 0.0 || mean_y + radius < 0.0) {
                cs_missed = true;
            }
            day++;
        }

        if (naive_crossed) naive_hits++;
        if (ville_crossed) ville_hits++;
        if (cs_missed) ville_cs_miss++;

        // Dual +1 correlated calibrated all-or-nothing assay E-values (P(|Z| > 1.28155) = 0.20 => E[E] = 1):
        double z14 = sum_y / std::sqrt(static_cast<double>(N_DAYS));
        double e1 = (std::abs(z14) > 1.2815515655446004) ? 5.0 : 0.0;
        double e2 = e1;
        double e_prod = e1 * e2;
        double e_conv = 0.5 * (e1 + e2);
        prod_sum += e_prod;
        conv_sum += e_conv;
        if (e_prod >= THRESH_E) prod_hits++;
        if (e_conv >= THRESH_E) conv_hits++;
    }

    double fixed_fpr = static_cast<double>(fixed_hits) / N_TRIALS;
    double naive_fpr = static_cast<double>(naive_hits) / N_TRIALS;
    double ville_fpr = static_cast<double>(ville_hits) / N_TRIALS;
    double ville_cov = 1.0 - static_cast<double>(ville_cs_miss) / N_TRIALS;
    double prod_mean = prod_sum / N_TRIALS;
    double conv_mean = conv_sum / N_TRIALS;
    double prod_fpr = static_cast<double>(prod_hits) / N_TRIALS;
    double conv_fpr = static_cast<double>(conv_hits) / N_TRIALS;

    if (fixed_fpr < 0.035 || fixed_fpr > 0.065 ||
        naive_fpr <= 0.20 ||
        ville_fpr > 0.05 ||
        ville_cs_miss != ville_hits ||
        ville_cov < 0.95 ||
        prod_mean < 4.0 ||
        prod_fpr <= 0.15 ||
        conv_mean > 1.2 ||
        conv_fpr > 0.05) {
        std::fprintf(stderr,
            "CHECK1_FAIL fixed=%.6f naive=%.6f ville=%.6f cov=%.6f prod_mean=%.6f prod_fpr=%.6f conv_mean=%.6f conv_fpr=%.6f\n",
            fixed_fpr, naive_fpr, ville_fpr, ville_cov, prod_mean, prod_fpr, conv_mean, conv_fpr);
        return 1;
    }

    std::printf("CHECK1_VILLE_STOPPING_PASS fixed_hits=%d naive_hits=%d ville_hits=%d ville_cov=%.6f prod_fpr=%.6f conv_fpr=%.6f\n",
                fixed_hits, naive_hits, ville_hits, ville_cov, prod_fpr, conv_fpr);
    return 0;
}

int check2_rung3_abduct_intervene() {
    constexpr int N_PAT = 500;
    constexpr int64_t S0_NOM = 1000;
    constexpr int64_t S1_NOM = 200;
    constexpr int64_t D1 = 30;
    constexpr int64_t D2_CF = 120;

    int64_t s0_d1_ref = S0_NOM;
    int64_t s1_d1_ref = S1_NOM;
    pk_shear_fwd(s0_d1_ref, s1_d1_ref, D1, 0);

    double err_obs_sum = 0.0;
    double err_pop_sum = 0.0;
    int exact = 0;

    for (int i = 0; i < N_PAT; ++i) {
        int64_t eta = -180 + (i % 361);

        // Day 1 observed under true individual parameter eta.
        int64_t s0 = S0_NOM;
        int64_t s1 = S1_NOM;
        pk_shear_fwd(s0, s1, D1, eta);
        int64_t s0_d1_obs = s0;
        int64_t s1_d1_obs = s1;

        // Clinician observes Day-1 s0 and offsets endogenous residual in Day-2 dose.
        int64_t d2_obs = 100 + (s0_d1_ref - s0_d1_obs); // == 100 + eta
        int64_t s0_d2_obs = s0_d1_obs;
        int64_t s1_d2_obs = s1_d1_obs;
        pk_shear_fwd(s0_d2_obs, s1_d2_obs, d2_obs, eta);

        // Ground truth counterfactual Day 2 under D2_CF = 120:
        int64_t s0_cf_true = s0_d1_obs;
        int64_t s1_cf_true = s1_d1_obs;
        pk_shear_fwd(s0_cf_true, s1_cf_true, D2_CF, eta);

        // Confounded observational forecast uses s0_d2_obs directly (~s0_d1 + 2*s1_d1 + 100).
        err_obs_sum += std::abs(static_cast<double>(s0_cf_true - s0_d2_obs));

        // Population do(D2 := 120) without abduction starts from nominal population (eta = 0):
        int64_t s0_pop = s0_d1_ref;
        int64_t s1_pop = s1_d1_ref;
        pk_shear_fwd(s0_pop, s1_pop, D2_CF, 0);
        err_pop_sum += std::abs(static_cast<double>(s0_cf_true - s0_pop));

        // Rung 3: abduct eta_hat from Day-1 shift, verify reversible Day-0 restoration, then intervene!
        int64_t eta_hat = s0_d1_ref - s0_d1_obs;
        int64_t s0_inv = s0_d1_obs;
        int64_t s1_inv = s1_d1_obs;
        pk_shear_inv(s0_inv, s1_inv, D1, eta_hat);
        int64_t s0_r3 = s0_d1_obs;
        int64_t s1_r3 = s1_d1_obs;
        pk_shear_fwd(s0_r3, s1_r3, D2_CF, eta_hat);

        if (s0_inv == S0_NOM && s1_inv == S1_NOM &&
            s0_r3 == s0_cf_true && s1_r3 == s1_cf_true) {
            exact++;
        }
    }

    double mae_obs = err_obs_sum / N_PAT;
    double mae_pop_do = err_pop_sum / N_PAT;
    if (exact != N_PAT || mae_pop_do <= 300.0 || mae_obs <= 80.0) {
        std::fprintf(stderr, "CHECK2_FAIL exact=%d mae_obs=%.2f mae_pop=%.2f\n",
                     exact, mae_obs, mae_pop_do);
        return 1;
    }

    std::printf("CHECK2_RUNG3_PASS exact=%d/%d mae_obs=%.2f mae_pop_do=%.2f mae_rung3=0\n",
                exact, N_PAT, mae_obs, mae_pop_do);
    return 0;
}

int check3_numerical_epistemic_allocator() {
    // Part A: FuseJointNumerical invariance witness: numCov = adrCov + 0.25 * 11^T.
    constexpr double sigma_h2 = 0.25;
    Mat3 num_cov{};
    num_cov.m[0][0] = 1.0 + sigma_h2; num_cov.m[0][1] = 1.0 + sigma_h2; num_cov.m[0][2] = 0.0 + sigma_h2;
    num_cov.m[1][0] = 1.0 + sigma_h2; num_cov.m[1][1] = 3.0 + sigma_h2; num_cov.m[1][2] = 1.0 + sigma_h2;
    num_cov.m[2][0] = 0.0 + sigma_h2; num_cov.m[2][1] = 1.0 + sigma_h2; num_cov.m[2][2] = 1.0 + sigma_h2;
    Mat3 inv = invert3(num_cov);
    Vec3 ones{1.0, 1.0, 1.0};
    Vec3 s_inv_1 = mulvec3(inv, ones);
    double info = dot3(ones, s_inv_1);
    double var_tot = 1.0 / info;
    Vec3 w{s_inv_1.x0 * var_tot, s_inv_1.x1 * var_tot, s_inv_1.x2 * var_tot};
    if (std::abs(w.x0 - 2.0 / 3.0) > 1e-12 ||
        std::abs(w.x1 + 1.0 / 3.0) > 1e-12 ||
        std::abs(w.x2 - 2.0 / 3.0) > 1e-12 ||
        std::abs(var_tot - (1.0 / 3.0 + sigma_h2)) > 1e-12) {
        std::fprintf(stderr, "CHECK3A_FAIL var_tot=%.9f\n", var_tot);
        return 1;
    }

    // Part B: 1,000-trial ODE coverage & Compute-vs-WetLab ADR-025 allocator.
    constexpr double C0 = 100.0;
    constexpr double KE = 0.35;
    constexpr double T_END = 2.5;
    constexpr double TAU_TOX = 40.0;
    constexpr double SIGMA_LAB = 1.2;
    constexpr double Z975 = 1.959963984540054;
    const double c_true = C0 * std::exp(-KE * T_END); // 41.686202

    const double e_coarse = euler_solve(C0, KE, T_END, 5);   // h = 0.5
    const double e_half   = euler_solve(C0, KE, T_END, 10);  // h = 0.25
    const double rich_e   = 2.0 * e_half - e_coarse;
    const double d_e_half = std::abs(e_half - e_coarse);

    const double rk_coarse = rk2_solve(C0, KE, T_END, 40);   // h = 0.0625
    const double rk_fine   = rk2_solve(C0, KE, T_END, 80);   // h = 0.03125
    const double d_rk_fine = std::abs(rk_fine - rk_coarse) / 3.0;
    const double rich_rk   = (4.0 * rk_fine - rk_coarse) / 3.0;

    int s1_action = allocate_decision(std::abs(rich_e - TAU_TOX), d_e_half, Z975 * SIGMA_LAB / std::sqrt(64.0));
    int s2_action = allocate_decision(std::abs(rich_rk - TAU_TOX), d_rk_fine, Z975 * SIGMA_LAB / std::sqrt(1.0));
    int s3_action = allocate_decision(std::abs(rich_rk - TAU_TOX), d_rk_fine, Z975 * SIGMA_LAB / std::sqrt(16.0));
    if (s1_action != 1 || s2_action != 2 || s3_action != 0) {
        std::fprintf(stderr, "CHECK3B_ALLOC_FAIL s1=%d s2=%d s3=%d\n", s1_action, s2_action, s3_action);
        return 1;
    }

    uint64_t rng = 0x51a7beef12345678ULL;
    int naive_cov_hits = 0;
    int rich_cov_hits = 0;
    constexpr int N_ODE = 1000;
    const double half_w64 = Z975 * SIGMA_LAB / 8.0;
    const double half_w16 = Z975 * SIGMA_LAB / 4.0 + d_rk_fine;

    for (int tr = 0; tr < N_ODE; ++tr) {
        double acc64 = 0.0;
        double acc16 = 0.0;
        for (int k = 0; k < 64; ++k) {
            uint64_t raw1 = xorshift64(rng);
            double u1_raw = u01_from_u64(raw1);
            double u1 = (u1_raw < 1.0e-12) ? 1.0e-12 : u1_raw;
            uint64_t raw2 = xorshift64(rng);
            double u2 = u01_from_u64(raw2);
            double z = std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * kPi * u2);
            double obs_err = SIGMA_LAB * z;
            acc64 += (c_true + obs_err);
            if (k < 16) acc16 += (c_true + obs_err);
        }
        double mean64_bias = e_coarse + ((acc64 / 64.0) - c_true);
        double mean16_rich = rich_rk + ((acc16 / 16.0) - c_true);
        if (std::abs(mean64_bias - c_true) <= half_w64) naive_cov_hits++;
        if (std::abs(mean16_rich - c_true) <= half_w16) rich_cov_hits++;
    }

    double naive_cov = static_cast<double>(naive_cov_hits) / N_ODE;
    double rich_cov = static_cast<double>(rich_cov_hits) / N_ODE;
    if (naive_cov >= 0.05 || rich_cov < 0.93) {
        std::fprintf(stderr, "CHECK3B_COV_FAIL naive_cov=%.6f rich_cov=%.6f\n", naive_cov, rich_cov);
        return 1;
    }

    std::printf("CHECK3_NUMERICAL_PASS var_num=%.6f alloc=%d_%d_%d naive_cov=%.6f rich_cov=%.6f\n",
                var_tot, s1_action, s2_action, s3_action, naive_cov, rich_cov);
    return 0;
}

} // namespace

int main() {
    if (check1_ville_stopping_and_efusion() != 0) return 1;
    if (check2_rung3_abduct_intervene() != 0) return 2;
    if (check3_numerical_epistemic_allocator() != 0) return 3;
    std::printf("ADR039_CPP23_ORACLE_ALL_PASS\n");
    return 0;
}
