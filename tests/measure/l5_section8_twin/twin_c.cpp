// Instrument C: Independent C++23 + GMP rational twin for ADR-034 Section 8.
//
// Specification: /var/lib/cephfs-slurm/training/claude/l5-section8/SPEC.md
//   sha256: 688ba178365bdbf7f895d216e9bb97474fc011c74ceecf76bd14cbae42cc7fd4
//
// Modes:
//   twin_c prepare <c_dir>
//     1. Verifies closed-form analytical identities over Q (mpq_class) and
//        IEEE-754 binary64 round-to-nearest-even rational conversion.
//     2. Generates the 8,000 cases (Families A, B, C, D; 2,000 each; MINSTD
//        seed 20261226) and writes <c_dir>/inputs.tsv.
//     3. Audits exact reference + 8 half-neighbour perturbations (seed 912367)
//        across all 8,000 cases to check C1-C3 structural invariants.
//
//   twin_c judge <c_dir> <s_dir>
//     1. Runs closed-form self-checks and generates the 8,000 cases (writing
//        <c_dir>/inputs.tsv if absent, or verifying bit identity if present).
//     2. Compares <s_dir>/inputs.tsv against C's generated inputs bit by bit.
//     3. Reads library outputs from <s_dir>/outputs.tsv, evaluates verdicts in
//        exact GMP rational arithmetic, and writes <c_dir>/table.tsv and
//        <c_dir>/summary.txt.

#include <gmpxx.h>
#include <mpfr.h>

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

// ---------------------------------------------------------------------------
// IEEE-754 binary64 <-> signed bits & exact GMP rational conversions
// ---------------------------------------------------------------------------

inline std::int64_t f64_to_sbits(double x) noexcept {
    return std::bit_cast<std::int64_t>(x);
}

inline double sbits_to_f64(std::int64_t b) noexcept {
    return std::bit_cast<double>(b);
}

mpq_class double_to_mpq(double x) {
    if (!std::isfinite(x)) {
        throw std::domain_error("double_to_mpq: non-finite binary64 input");
    }
    if (x == 0.0) {
        return mpq_class(0);
    }
    mpq_class q;
    mpq_set_d(q.get_mpq_t(), x);
    q.canonicalize();
    return q;
}

// Bit-level independent IEEE-754 binary64 -> mpq_class decoder for self-check.
mpq_class double_to_mpq_from_bits(double x) {
    const std::uint64_t bits = std::bit_cast<std::uint64_t>(x);
    const bool neg = (bits >> 63) != 0;
    const int bexp = static_cast<int>((bits >> 52) & 0x7FFULL);
    const std::uint64_t frac = bits & ((1ULL << 52) - 1ULL);
    if (bexp == 0x7FF) {
        throw std::domain_error("double_to_mpq_from_bits: NaN or Inf");
    }
    if (bexp == 0 && frac == 0) {
        return mpq_class(0);
    }
    std::uint64_t sig = (bexp == 0) ? frac : ((1ULL << 52) | frac);
    int exp2 = (bexp == 0) ? (-1022 - 52) : (bexp - 1023 - 52);

    mpz_class num(std::to_string(sig));
    mpz_class den(1);
    if (exp2 >= 0) {
        mpz_mul_2exp(num.get_mpz_t(), num.get_mpz_t(), static_cast<mp_bitcnt_t>(exp2));
    } else {
        mpz_mul_2exp(den.get_mpz_t(), den.get_mpz_t(), static_cast<mp_bitcnt_t>(-exp2));
    }
    if (neg) {
        num = -num;
    }
    mpq_class q(num, den);
    q.canonicalize();
    return q;
}

// Exact IEEE-754 binary64 round-to-nearest-even conversion from mpq_class,
// including normal, subnormal, underflow, and overflow ranges.
double mpq_to_double_rne(const mpq_class& q_in) {
    if (q_in == 0) {
        return 0.0;
    }
    const bool neg = (q_in < 0);
    mpz_class num = abs(q_in.get_num());
    mpz_class den = q_in.get_den();

    const long nb = static_cast<long>(mpz_sizeinbase(num.get_mpz_t(), 2));
    const long db = static_cast<long>(mpz_sizeinbase(den.get_mpz_t(), 2));
    long e = nb - db;
    if (e >= 0) {
        mpz_class shifted_den = den << static_cast<mp_bitcnt_t>(e);
        if (shifted_den > num) {
            --e;
        }
    } else {
        mpz_class shifted_num = num << static_cast<mp_bitcnt_t>(-e);
        if (den > shifted_num) {
            --e;
        }
    }
    // Now 2^e <= num/den < 2^(e+1).
    if (e > 1023) {
        return neg ? -std::numeric_limits<double>::infinity()
                   : std::numeric_limits<double>::infinity();
    }

    const long s = std::max(e - 52L, -1074L);
    mpz_class N, D;
    if (s >= 0) {
        N = num;
        D = den << static_cast<mp_bitcnt_t>(s);
    } else {
        N = num << static_cast<mp_bitcnt_t>(-s);
        D = den;
    }

    mpz_class M, R;
    mpz_tdiv_qr(M.get_mpz_t(), R.get_mpz_t(), N.get_mpz_t(), D.get_mpz_t());
    mpz_class twoR = R << 1;
    const int cmp = mpz_cmp(twoR.get_mpz_t(), D.get_mpz_t());
    if (cmp > 0 || (cmp == 0 && mpz_odd_p(M.get_mpz_t()))) {
        M += 1;
    }

    std::uint64_t m = 0;
    if (M > 0) {
        // M <= 2^53 always fits in unsigned long on LP64 Linux x86_64.
        static_assert(sizeof(unsigned long) == 8, "LP64 required");
        m = static_cast<std::uint64_t>(M.get_ui());
    }

    std::uint64_t bits = 0;
    if (s == -1074L) {
        // Subnormal [0 .. 2^52-1], smallest normal [2^52 .. 2^53-1], or carry 2^53
        // all map directly to their exact IEEE-754 bit pattern.
        bits = m;
    } else {
        long exp_adj = e;
        if (m == (1ULL << 53)) {
            m >>= 1;
            ++exp_adj;
        }
        if (exp_adj > 1023L) {
            return neg ? -std::numeric_limits<double>::infinity()
                       : std::numeric_limits<double>::infinity();
        }
        const std::uint64_t bexp = static_cast<std::uint64_t>(exp_adj + 1023L);
        bits = (bexp << 52) | (m & ((1ULL << 52) - 1ULL));
    }
    if (neg) {
        bits |= (1ULL << 63);
    }
    return std::bit_cast<double>(bits);
}

// Half the distance in Q from finite nonzero binary64 x to its upper or lower
// IEEE-754 binary64 neighbour.
mpq_class perturb_half_neighbour(double x, bool move_up) {
    if (x == 0.0) {
        return mpq_class(0);
    }
    const double target = move_up
        ? std::numeric_limits<double>::infinity()
        : -std::numeric_limits<double>::infinity();
    const double nb = std::nextafter(x, target);
    if (!std::isfinite(nb)) {
        throw std::domain_error("perturb_half_neighbour: neighbour overflowed binary64");
    }
    const mpq_class qx = double_to_mpq(x);
    const mpq_class qnb = double_to_mpq(nb);
    mpq_class res = qx + (qnb - qx) / 2;
    res.canonicalize();
    return res;
}

// ---------------------------------------------------------------------------
// MINSTD PRNG (exact integers as specified in SPEC.md)
// ---------------------------------------------------------------------------

struct MinStdRng {
    std::int64_t x;
    explicit constexpr MinStdRng(std::int64_t start) noexcept : x(start) {}

    constexpr std::int64_t next() noexcept {
        x = (48271LL * x) % 2147483647LL;
        return x;
    }

    constexpr std::int64_t r(std::int64_t n) noexcept {
        return next() % n;
    }
};

double draw_F(MinStdRng& rng, std::int64_t lo, std::int64_t hi) noexcept {
    const std::int64_t k = 1 + rng.r(1048576);
    const std::int64_t e = lo + rng.r(hi - lo + 1);
    return std::ldexp(static_cast<double>(k), static_cast<int>(e - 20));
}

double draw_S(MinStdRng& rng) noexcept {
    return (rng.r(2) == 1) ? -1.0 : 1.0;
}

double draw_V(MinStdRng& rng, std::int64_t lo, std::int64_t hi) noexcept {
    const double sgn = draw_S(rng);
    const double mag = draw_F(rng, lo, hi);
    return sgn * mag;
}

// ---------------------------------------------------------------------------
// Generated Cases (Families A, B, C, D)
// ---------------------------------------------------------------------------

struct Reading {
    double v = 0.0;
    double q = 0.0;
    std::array<double, 4> sens{0.0, 0.0, 0.0, 0.0};
    std::array<double, 4> u{0.0, 0.0, 0.0, 0.0};
};

struct Case {
    int id = 0;
    char family = 'A';
    int s = 1;
    int n_readings = 2;
    int n_or_h = 2;
    std::int64_t a_m = 0;
    std::int64_t a_j = 0;
    int b_t = 0;
    std::array<Reading, 4> readings{};
};

std::vector<Case> generate_all_cases() {
    std::vector<Case> cases;
    cases.reserve(8000);
    MinStdRng rng(20261226LL);
    int next_id = 0;

    // Family A: proportional (2,000 cases)
    for (int idx = 0; idx < 2000; ++idx) {
        Case c{};
        c.id = next_id++;
        c.family = 'A';
        c.s = static_cast<int>(1 + rng.r(4));
        c.n_readings = 2;
        c.n_or_h = 2;

        c.readings[0].v = draw_V(rng, -3, 10);
        for (int i = 0; i < c.s; ++i) {
            c.readings[0].sens[i] = draw_V(rng, -3, 3);
            c.readings[0].u[i] = 1.0;
        }
        c.readings[0].q = 0.0;

        const std::int64_t m = 1 + rng.r(1000);
        const std::int64_t j = rng.r(11) - 10;
        const double lambda = std::ldexp(static_cast<double>(m), static_cast<int>(j));
        c.a_m = m;
        c.a_j = j;

        c.readings[1].v = draw_V(rng, -3, 10);
        for (int i = 0; i < c.s; ++i) {
            c.readings[1].sens[i] = lambda * c.readings[0].sens[i];
            c.readings[1].u[i] = 1.0;
        }
        c.readings[1].q = 0.0;

        cases.push_back(c);
    }

    // Family B: nearly identical (2,000 cases)
    for (int idx = 0; idx < 2000; ++idx) {
        Case c{};
        c.id = next_id++;
        c.family = 'B';
        c.s = static_cast<int>(1 + rng.r(4));
        c.n_readings = 2;
        c.n_or_h = 2;

        c.readings[0].v = draw_V(rng, -3, 10);
        for (int i = 0; i < c.s; ++i) {
            c.readings[0].sens[i] = draw_V(rng, -1, 1);
            c.readings[0].u[i] = 1.0;
        }
        c.readings[0].q = 0.0;

        const int t = static_cast<int>(1 + rng.r(43));
        c.b_t = t;

        // Reading 2 fields in exact order listed in SPEC.md: sens_i first, then v.
        for (int i = 0; i < c.s; ++i) {
            const double dv = draw_V(rng, -1, 1);
            const double delta = std::ldexp(dv, -t);
            c.readings[1].sens[i] = c.readings[0].sens[i] + delta;
            c.readings[1].u[i] = 1.0;
        }
        {
            const double dv = draw_V(rng, -1, 1);
            const double delta = std::ldexp(dv, -t);
            c.readings[1].v = c.readings[0].v + delta;
        }
        c.readings[1].q = 0.0;

        cases.push_back(c);
    }

    // Family C: joint (2,000 cases)
    for (int idx = 0; idx < 2000; ++idx) {
        Case c{};
        c.id = next_id++;
        c.family = 'C';
        const int n = static_cast<int>(2 + rng.r(3));
        const int s = static_cast<int>(1 + rng.r(4));
        c.s = s;
        c.n_readings = n;
        c.n_or_h = n;

        for (int r_idx = 0; r_idx < n; ++r_idx) {
            c.readings[r_idx].v = draw_V(rng, -10, 20);
            for (int i = 0; i < s; ++i) {
                c.readings[r_idx].sens[i] = draw_V(rng, -3, 3);
                const int ue = static_cast<int>(rng.r(9) - 4);
                c.readings[r_idx].u[i] = std::ldexp(1.0, ue);
            }
            c.readings[r_idx].q = draw_F(rng, -20, 10);
        }

        cases.push_back(c);
    }

    // Family D: nested (2,000 cases)
    for (int idx = 0; idx < 2000; ++idx) {
        Case c{};
        c.id = next_id++;
        c.family = 'D';
        const int h = static_cast<int>(rng.r(4));
        const int s = static_cast<int>(1 + rng.r(3));
        c.s = s;
        c.n_readings = 4;
        c.n_or_h = h;

        for (int r_idx = 0; r_idx < 4; ++r_idx) {
            c.readings[r_idx].v = draw_V(rng, -10, 20);
            for (int i = 0; i < s; ++i) {
                c.readings[r_idx].sens[i] = draw_V(rng, -3, 3);
                const int ue = static_cast<int>(rng.r(9) - 4);
                c.readings[r_idx].u[i] = std::ldexp(1.0, ue);
            }
            c.readings[r_idx].q = draw_F(rng, -20, 10);
        }

        cases.push_back(c);
    }

    return cases;
}

// ---------------------------------------------------------------------------
// Exact Rational Reference (ADR-034 Estimator Semantics over Q)
// ---------------------------------------------------------------------------

struct RationalReading {
    mpq_class v{0};
    mpq_class q{0};
    std::array<mpq_class, 4> amp{mpq_class(0), mpq_class(0), mpq_class(0), mpq_class(0)};
};

struct ExactAxis {
    std::array<bool, 4> present{false, false, false, false};
    std::array<mpq_class, 4> w{mpq_class(0), mpq_class(0), mpq_class(0), mpq_class(0)};

    bool same_coordinates(const ExactAxis& other) const {
        if (present != other.present) {
            return false;
        }
        for (int i = 0; i < 4; ++i) {
            if (w[i] != other.w[i]) {
                return false;
            }
        }
        return true;
    }
};

struct ExactNode {
    bool is_joint = false;
    ExactAxis observed{};
    std::vector<ExactAxis> axes{};
};

struct ExactEvalResult {
    ExactNode node{};
    mpq_class mean{0};
    mpq_class variance{0};
    bool had_partial_overlap = false;
    bool had_zero_D = false;
    bool had_rank_deficiency = false;
    bool had_inconsistent_nullspace = false;
};

ExactNode make_leaf_node(int zero_based_slot) {
    ExactNode n{};
    n.is_joint = false;
    n.observed.present[zero_based_slot] = true;
    n.observed.w[zero_based_slot] = mpq_class(1);
    return n;
}

mpq_class exact_axis_mean(const ExactAxis& a,
                          const std::array<RationalReading, 4>& rds,
                          int num_readings) {
    mpq_class m(0);
    for (int r = 0; r < num_readings; ++r) {
        if (a.present[r]) {
            m += a.w[r] * rds[r].v;
        }
    }
    m.canonicalize();
    return m;
}

mpq_class exact_axis_cov(const ExactAxis& a,
                         const ExactAxis& b,
                         const std::array<RationalReading, 4>& rds,
                         int num_readings,
                         int s) {
    mpq_class cov(0);
    for (int k = 0; k < s; ++k) {
        mpq_class amp_a(0);
        mpq_class amp_b(0);
        for (int r = 0; r < num_readings; ++r) {
            if (a.present[r]) {
                amp_a += a.w[r] * rds[r].amp[k];
            }
            if (b.present[r]) {
                amp_b += b.w[r] * rds[r].amp[k];
            }
        }
        cov += amp_a * amp_b;
    }
    for (int r = 0; r < num_readings; ++r) {
        if (a.present[r] && b.present[r]) {
            cov += a.w[r] * b.w[r] * rds[r].q;
        }
    }
    cov.canonicalize();
    return cov;
}

mpq_class exact_diff_cov(const ExactAxis& a1,
                         const ExactAxis& a0,
                         const ExactAxis& b1,
                         const ExactAxis& b0,
                         const std::array<RationalReading, 4>& rds,
                         int num_readings,
                         int s) {
    mpq_class cov(0);
    for (int k = 0; k < s; ++k) {
        mpq_class da(0);
        mpq_class db(0);
        for (int r = 0; r < num_readings; ++r) {
            da += (a1.w[r] - a0.w[r]) * rds[r].amp[k];
            db += (b1.w[r] - b0.w[r]) * rds[r].amp[k];
        }
        cov += da * db;
    }
    for (int r = 0; r < num_readings; ++r) {
        cov += (a1.w[r] - a0.w[r]) * (b1.w[r] - b0.w[r]) * rds[r].q;
    }
    cov.canonicalize();
    return cov;
}

ExactEvalResult eval_fuse_seq(const ExactNode& left,
                              const ExactNode& right,
                              const std::array<RationalReading, 4>& rds,
                              int num_readings,
                              int s) {
    ExactEvalResult out{};
    const ExactAxis& a = left.observed;
    const ExactAxis& b = right.observed;

    int count_a = 0, count_b = 0, common = 0;
    for (int r = 0; r < 4; ++r) {
        if (a.present[r]) ++count_a;
        if (b.present[r]) ++count_b;
        if (a.present[r] && b.present[r]) ++common;
    }
    if (common > 0 && common < count_a && common < count_b) {
        out.had_partial_overlap = true;
        return out;
    }

    const mpq_class vx = exact_axis_cov(a, a, rds, num_readings, s);
    const mpq_class vy = exact_axis_cov(b, b, rds, num_readings, s);
    const mpq_class c = exact_axis_cov(a, b, rds, num_readings, s);
    const mpq_class d = exact_diff_cov(a, b, a, b, rds, num_readings, s);
    if (d != (vx + vy - 2 * c)) {
        throw std::logic_error("eval_fuse_seq: exact_diff_cov mismatch with Vx + Vy - 2C");
    }

    mpq_class w(0);
    if (d > 0) {
        w = (vy - c) / d;
    } else if (d == 0) {
        out.had_zero_D = true;
        // ADR-034 §3 tie-break: minimise sum_obs (b_r + w*(a_r - b_r))^2.
        mpq_class num(0);
        mpq_class den(0);
        for (int r = 0; r < num_readings; ++r) {
            if (a.present[r] || b.present[r]) {
                const mpq_class delta = a.w[r] - b.w[r];
                num -= b.w[r] * delta;
                den += delta * delta;
            }
        }
        w = (den == 0) ? mpq_class(1, 2) : mpq_class(num / den);
    } else {
        throw std::logic_error("eval_fuse_seq: negative variance D in exact arithmetic");
    }
    w.canonicalize();
    const mpq_class one_minus_w = mpq_class(1) - w;

    ExactAxis comb{};
    mpq_class wsum(0);
    for (int r = 0; r < 4; ++r) {
        comb.present[r] = a.present[r] || b.present[r];
        if (comb.present[r]) {
            comb.w[r] = w * a.w[r] + one_minus_w * b.w[r];
            comb.w[r].canonicalize();
            wsum += comb.w[r];
        }
    }
    if (wsum != 1) {
        throw std::logic_error("eval_fuse_seq: combined weights do not sum to 1");
    }

    out.node.is_joint = false;
    out.node.observed = comb;
    out.mean = exact_axis_mean(comb, rds, num_readings);
    out.variance = exact_axis_cov(comb, comb, rds, num_readings, s);
    return out;
}

// Exact full-pivoting solver for symmetric PSD m x m system G * c = g (m <= 3).
// Returns rank; if rank == m, unique solution is in c_out.
// If rank < m, computes basic pseudoinverse / pivot-subspace solution and checks
// consistency on dependent rows.
struct ContrastSolve {
    int rank = 0;
    bool consistent = true;
    std::array<mpq_class, 3> c{mpq_class(0), mpq_class(0), mpq_class(0)};
};

ContrastSolve solve_contrast_exact(std::array<std::array<mpq_class, 3>, 3> G,
                                   std::array<mpq_class, 3> g,
                                   const std::array<mpq_class, 3>& val_deltas,
                                   int m) {
    ContrastSolve sol{};
    std::array<int, 3> col_perm{0, 1, 2};
    std::array<int, 3> row_perm{0, 1, 2};

    int rank = 0;
    while (rank < m) {
        int best_r = -1;
        int best_c = -1;
        mpq_class best_abs(0);
        for (int r = rank; r < m; ++r) {
            for (int c = rank; c < m; ++c) {
                mpq_class a = abs(G[r][c]);
                if (a > best_abs) {
                    best_abs = a;
                    best_r = r;
                    best_c = c;
                }
            }
        }
        if (best_abs == 0) {
            break;
        }
        if (best_r != rank) {
            std::swap(G[rank], G[best_r]);
            std::swap(g[rank], g[best_r]);
            std::swap(row_perm[rank], row_perm[best_r]);
        }
        if (best_c != rank) {
            for (int r = 0; r < m; ++r) {
                std::swap(G[r][rank], G[r][best_c]);
            }
            std::swap(col_perm[rank], col_perm[best_c]);
        }
        const mpq_class piv = G[rank][rank];
        for (int r = rank + 1; r < m; ++r) {
            if (G[r][rank] != 0) {
                const mpq_class factor = G[r][rank] / piv;
                G[r][rank] = 0;
                for (int c = rank + 1; c < m; ++c) {
                    G[r][c] -= factor * G[rank][c];
                }
                g[r] -= factor * g[rank];
            }
        }
        ++rank;
    }

    sol.rank = rank;
    // Check consistency of both g (must vanish on null rows of PSD G) and value deltas
    for (int r = rank; r < m; ++r) {
        if (g[r] != 0) {
            throw std::logic_error("solve_contrast_exact: nonzero RHS in nullspace of PSD Gram matrix");
        }
    }

    if (rank < m) {
        // Check whether val_deltas lies in the row space of the resolved basis.
        // Express each dependent column c >= rank as linear combination of basis columns 0..rank-1:
        // R11 * alpha = R12[:, c]
        for (int c = rank; c < m; ++c) {
            std::array<mpq_class, 3> alpha{mpq_class(0), mpq_class(0), mpq_class(0)};
            for (int i = rank - 1; i >= 0; --i) {
                mpq_class t = G[i][c];
                for (int j = i + 1; j < rank; ++j) {
                    t -= G[i][j] * alpha[j];
                }
                alpha[i] = t / G[i][i];
            }
            mpq_class predicted_delta(0);
            for (int i = 0; i < rank; ++i) {
                predicted_delta += alpha[i] * val_deltas[col_perm[i]];
            }
            if (predicted_delta != val_deltas[col_perm[c]]) {
                sol.consistent = false;
            }
        }
    }

    std::array<mpq_class, 3> z{mpq_class(0), mpq_class(0), mpq_class(0)};
    for (int i = rank - 1; i >= 0; --i) {
        mpq_class t = g[i];
        for (int j = i + 1; j < rank; ++j) {
            t -= G[i][j] * z[j];
        }
        z[i] = t / G[i][i];
        z[i].canonicalize();
    }
    for (int i = 0; i < rank; ++i) {
        sol.c[col_perm[i]] = z[i];
    }
    return sol;
}

ExactEvalResult eval_fuse_joint(const std::vector<ExactNode>& operands,
                                const std::array<RationalReading, 4>& rds,
                                int num_readings,
                                int s) {
    ExactEvalResult out{};
    std::vector<ExactAxis> axes;
    axes.reserve(4);

    // Reopen any operand that is itself a joint into its own axes; deduplicate
    // axes with identical observation coordinates.
    for (const ExactNode& op : operands) {
        if (!op.is_joint) {
            bool dup = false;
            for (const ExactAxis& existing : axes) {
                if (existing.same_coordinates(op.observed)) {
                    dup = true;
                    break;
                }
            }
            if (!dup) {
                axes.push_back(op.observed);
            }
        } else {
            for (const ExactAxis& sub : op.axes) {
                bool dup = false;
                for (const ExactAxis& existing : axes) {
                    if (existing.same_coordinates(sub)) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) {
                    axes.push_back(sub);
                }
            }
        }
    }

    const int k = static_cast<int>(axes.size());
    if (k < 1 || k > 4) {
        throw std::logic_error("eval_fuse_joint: unexpected axis count");
    }
    if (k == 1) {
        out.node.is_joint = true;
        out.node.observed = axes[0];
        out.node.axes = axes;
        out.mean = exact_axis_mean(axes[0], rds, num_readings);
        out.variance = exact_axis_cov(axes[0], axes[0], rds, num_readings, s);
        return out;
    }

    std::array<std::array<mpq_class, 4>, 4> sigma{};
    for (int i = 0; i < k; ++i) {
        for (int j = 0; j <= i; ++j) {
            sigma[i][j] = exact_axis_cov(axes[i], axes[j], rds, num_readings, s);
            sigma[j][i] = sigma[i][j];
        }
    }

    const int m = k - 1;
    std::array<std::array<mpq_class, 3>, 3> G{};
    std::array<mpq_class, 3> g{};
    std::array<mpq_class, 3> val_deltas{};
    const mpq_class mean0 = exact_axis_mean(axes[0], rds, num_readings);

    for (int i = 0; i < m; ++i) {
        val_deltas[i] = exact_axis_mean(axes[i + 1], rds, num_readings) - mean0;
        g[i] = sigma[0][0] - sigma[i + 1][0];
        for (int j = 0; j <= i; ++j) {
            G[i][j] = exact_diff_cov(axes[i + 1], axes[0], axes[j + 1], axes[0], rds, num_readings, s);
            G[j][i] = G[i][j];
        }
    }

    const ContrastSolve sol = solve_contrast_exact(G, g, val_deltas, m);
    if (sol.rank < m) {
        out.had_rank_deficiency = true;
        if (!sol.consistent) {
            out.had_inconsistent_nullspace = true;
        }
    }

    std::array<mpq_class, 4> theta{mpq_class(0), mpq_class(0), mpq_class(0), mpq_class(0)};
    theta[0] = mpq_class(1);
    for (int i = 0; i < m; ++i) {
        theta[i + 1] = sol.c[i];
        theta[0] -= sol.c[i];
    }

    // Equal-share symmetry across any exact zero-difference connected components
    // (matches ADR-034 exact-tie symmetry when two axes have identical error).
    std::array<int, 4> comp{0, 1, 2, 3};
    bool any_zero_edge = false;
    for (int i = 0; i < k; ++i) {
        for (int j = i + 1; j < k; ++j) {
            if (exact_diff_cov(axes[i], axes[j], axes[i], axes[j], rds, num_readings, s) == 0) {
                any_zero_edge = true;
                const int ci = comp[i];
                const int cj = comp[j];
                for (int t = 0; t < k; ++t) {
                    if (comp[t] == cj) comp[t] = ci;
                }
            }
        }
    }
    if (any_zero_edge) {
        std::array<mpq_class, 4> csum{mpq_class(0), mpq_class(0), mpq_class(0), mpq_class(0)};
        std::array<int, 4> ccnt{0, 0, 0, 0};
        for (int i = 0; i < k; ++i) {
            csum[comp[i]] += theta[i];
            ccnt[comp[i]] += 1;
        }
        for (int i = 0; i < k; ++i) {
            theta[i] = csum[comp[i]] / ccnt[comp[i]];
            theta[i].canonicalize();
        }
    }

    // Verify exact KKT optimality certificate: sum(theta) == 1 and
    // (Sigma * theta)_i == (Sigma * theta)_0 for all i = 0..k-1.
    mpq_class theta_sum(0);
    for (int i = 0; i < k; ++i) {
        theta_sum += theta[i];
    }
    if (theta_sum != 1) {
        throw std::logic_error("eval_fuse_joint: axis weights do not sum to 1");
    }
    std::array<mpq_class, 4> st{};
    for (int i = 0; i < k; ++i) {
        mpq_class acc(0);
        for (int j = 0; j < k; ++j) {
            acc += sigma[i][j] * theta[j];
        }
        st[i] = acc;
        if (st[i] != st[0]) {
            throw std::logic_error("eval_fuse_joint: KKT stationarity failed in exact arithmetic");
        }
    }

    ExactAxis comb{};
    for (int r = 0; r < 4; ++r) {
        mpq_class wr(0);
        bool pres = false;
        for (int i = 0; i < k; ++i) {
            if (axes[i].present[r]) {
                pres = true;
                wr += theta[i] * axes[i].w[r];
            }
        }
        comb.present[r] = pres;
        if (pres) {
            wr.canonicalize();
            comb.w[r] = wr;
        }
    }

    out.node.is_joint = true;
    out.node.observed = comb;
    out.node.axes = axes;
    out.mean = exact_axis_mean(comb, rds, num_readings);
    out.variance = st[0];
    return out;
}

std::array<RationalReading, 4> make_nominal_readings(const Case& c) {
    std::array<RationalReading, 4> out{};
    for (int r_idx = 0; r_idx < c.n_readings; ++r_idx) {
        const Reading& rd = c.readings[r_idx];
        out[r_idx].v = double_to_mpq(rd.v);
        out[r_idx].q = double_to_mpq(rd.q);
        for (int i = 0; i < c.s; ++i) {
            out[r_idx].amp[i] = double_to_mpq(rd.sens[i]) * double_to_mpq(rd.u[i]);
            out[r_idx].amp[i].canonicalize();
        }
    }
    return out;
}

std::array<RationalReading, 4> make_perturbed_readings(const Case& c,
                                                       MinStdRng& prng,
                                                       bool compute_mpq) {
    std::array<RationalReading, 4> out{};
    for (int r_idx = 0; r_idx < c.n_readings; ++r_idx) {
        const Reading& rd = c.readings[r_idx];
        // Field order specified in SPEC.md: v, sens_1, u_1, ..., sens_s, u_s, q
        if (rd.v != 0.0) {
            const bool up = (prng.r(2) == 1);
            if (compute_mpq) out[r_idx].v = perturb_half_neighbour(rd.v, up);
        }
        for (int i = 0; i < c.s; ++i) {
            mpq_class qs(0), qu(0);
            if (rd.sens[i] != 0.0) {
                const bool up = (prng.r(2) == 1);
                if (compute_mpq) qs = perturb_half_neighbour(rd.sens[i], up);
            }
            if (rd.u[i] != 0.0) {
                const bool up = (prng.r(2) == 1);
                if (compute_mpq) qu = perturb_half_neighbour(rd.u[i], up);
            }
            if (compute_mpq) {
                out[r_idx].amp[i] = qs * qu;
                out[r_idx].amp[i].canonicalize();
            }
        }
        if (rd.q != 0.0) {
            const bool up = (prng.r(2) == 1);
            if (compute_mpq) out[r_idx].q = perturb_half_neighbour(rd.q, up);
        }
    }
    return out;
}

ExactEvalResult eval_case_exact(const Case& c,
                                const std::array<RationalReading, 4>& rds,
                                mpq_class* d_h1_seq12_mean = nullptr) {
    auto leaf = [](int one_based) { return make_leaf_node(one_based - 1); };
    switch (c.family) {
        case 'A':
        case 'B':
            return eval_fuse_seq(leaf(1), leaf(2), rds, c.n_readings, c.s);
        case 'C': {
            std::vector<ExactNode> ops;
            ops.reserve(static_cast<std::size_t>(c.n_readings));
            for (int i = 1; i <= c.n_readings; ++i) {
                ops.push_back(leaf(i));
            }
            return eval_fuse_joint(ops, rds, c.n_readings, c.s);
        }
        case 'D': {
            switch (c.n_or_h) {
                case 0: {
                    const auto s12 = eval_fuse_seq(leaf(1), leaf(2), rds, c.n_readings, c.s);
                    auto res = eval_fuse_seq(s12.node, leaf(3), rds, c.n_readings, c.s);
                    res.had_zero_D = res.had_zero_D || s12.had_zero_D;
                    return res;
                }
                case 1: {
                    const auto s12 = eval_fuse_seq(leaf(1), leaf(2), rds, c.n_readings, c.s);
                    if (d_h1_seq12_mean != nullptr) {
                        *d_h1_seq12_mean = s12.mean;
                    }
                    auto res = eval_fuse_joint({s12.node, leaf(1)}, rds, c.n_readings, c.s);
                    res.had_zero_D = res.had_zero_D || s12.had_zero_D;
                    return res;
                }
                case 2: {
                    const auto j12 = eval_fuse_joint({leaf(1), leaf(2)}, rds, c.n_readings, c.s);
                    const auto j34 = eval_fuse_joint({leaf(3), leaf(4)}, rds, c.n_readings, c.s);
                    auto res = eval_fuse_seq(j12.node, j34.node, rds, c.n_readings, c.s);
                    res.had_rank_deficiency = res.had_rank_deficiency ||
                                              j12.had_rank_deficiency || j34.had_rank_deficiency;
                    res.had_inconsistent_nullspace = res.had_inconsistent_nullspace ||
                                                     j12.had_inconsistent_nullspace ||
                                                     j34.had_inconsistent_nullspace;
                    return res;
                }
                case 3: {
                    const auto s12 = eval_fuse_seq(leaf(1), leaf(2), rds, c.n_readings, c.s);
                    auto res = eval_fuse_joint({s12.node, leaf(3), leaf(4)}, rds, c.n_readings, c.s);
                    res.had_zero_D = res.had_zero_D || s12.had_zero_D;
                    return res;
                }
                default:
                    throw std::logic_error("eval_case_exact: invalid h in Family D");
            }
        }
        default:
            throw std::logic_error("eval_case_exact: invalid family");
    }
}

// ---------------------------------------------------------------------------
// Closed-Form Self-Checks (Step 4 & Prediction C1.1)
// ---------------------------------------------------------------------------

void require_true(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "SELF-CHECK FAILED: %s\n", msg);
        std::exit(2);
    }
}

void check_rne_against_mpfr(const mpq_class& q) {
    // MPFR default exponent range is huge; set IEEE-754 binary64 exponent range
    // [-1073, 1024] with subnormalization to cross-check mpq_to_double_rne.
    mpfr_exp_t old_emin = mpfr_get_emin();
    mpfr_exp_t old_emax = mpfr_get_emax();
    mpfr_set_emin(-1073);
    mpfr_set_emax(1024);

    mpfr_t r;
    mpfr_init2(r, 53);
    int inex = mpfr_set_q(r, q.get_mpq_t(), MPFR_RNDN);
    inex = mpfr_subnormalize(r, inex, MPFR_RNDN);
    (void)inex;
    const double expected = mpfr_get_d(r, MPFR_RNDN);
    mpfr_clear(r);
    mpfr_set_emin(old_emin);
    mpfr_set_emax(old_emax);

    const double actual = mpq_to_double_rne(q);
    if (f64_to_sbits(actual) != f64_to_sbits(expected)) {
        std::fprintf(stderr,
                     "RNE mismatch: actual=%.17e (%lld) expected=%.17e (%lld)\n",
                     actual,
                     static_cast<long long>(f64_to_sbits(actual)),
                     expected,
                     static_cast<long long>(f64_to_sbits(expected)));
        std::exit(2);
    }
}

void run_closed_form_self_checks() {
    // 0. Check binary64 <-> mpq_class and round-to-nearest-even helpers.
    const std::array<double, 10> sample_doubles{
        0.0, 1.0, -1.0, 0.5, -0.125,
        std::ldexp(1.0, -1022), std::ldexp(1.0, -1074),
        std::ldexp(9007199254740991.0, -52), -std::ldexp(1048575.0, -40), 123456.7890625};
    for (double d : sample_doubles) {
        const mpq_class q1 = double_to_mpq(d);
        const mpq_class q2 = double_to_mpq_from_bits(d);
        require_true(q1 == q2, "double_to_mpq vs bit decoder");
        if (d != 0.0) {
            require_true(f64_to_sbits(mpq_to_double_rne(q1)) == f64_to_sbits(d),
                         "mpq_to_double_rne exact round-trip");
        }
    }
    // Check tie-to-even midpoints, subnormals, and irregular rationals against MPFR.
    check_rne_against_mpfr(mpq_class(1, 3));
    check_rne_against_mpfr(mpq_class(-1, 7));
    check_rne_against_mpfr(mpq_class(1) + (mpq_class(1) >> 53));                 // tie to even (1.0)
    check_rne_against_mpfr(mpq_class(1) + mpq_class(3) * (mpq_class(1) >> 53));  // tie to even (1 + 2*2^-52)
    {
        mpq_class sub_half(1);
        mpz_mul_2exp(sub_half.get_den_mpz_t(), sub_half.get_den_mpz_t(), 1075);
        sub_half.canonicalize();
        check_rne_against_mpfr(sub_half);       // 0.5 * min_subnormal -> 0.0 (even)
        check_rne_against_mpfr(3 * sub_half);   // 1.5 * min_subnormal -> 2 * min_subnormal (even)
    }

    auto leaf = [](int one_based) { return make_leaf_node(one_based - 1); };

    // 1. Closed form: Two independent readings.
    //    q1 = 3/4, q2 = 5/8, v1 = 10, v2 = 21.
    //    w1 = q2 / (q1 + q2) = (5/8) / (11/8) = 5/11, w2 = 6/11.
    //    mean = (50 + 126)/11 = 16, variance = (15/32)/(11/8) = 15/44.
    {
        std::array<RationalReading, 4> rds{};
        rds[0].v = mpq_class(10);
        rds[0].q = mpq_class(3, 4);
        rds[1].v = mpq_class(21);
        rds[1].q = mpq_class(5, 8);

        const auto seq_res = eval_fuse_seq(leaf(1), leaf(2), rds, 2, 0);
        const auto jnt_res = eval_fuse_joint({leaf(1), leaf(2)}, rds, 2, 0);
        require_true(seq_res.mean == mpq_class(16), "independent pair fuse_seq mean");
        require_true(seq_res.variance == mpq_class(15, 44), "independent pair fuse_seq variance");
        require_true(jnt_res.mean == mpq_class(16), "independent pair fuse_joint2 mean");
        require_true(jnt_res.variance == mpq_class(15, 44), "independent pair fuse_joint2 variance");
    }

    // 2. Closed form: One shared source.
    //    (a) Equal sensitivity a1 = a2 = 5, q1 = 1, q2 = 3, v1 = 4, v2 = 12:
    //        shared offset cancels in weights -> w1 = 3/4, w2 = 1/4, mean = 6,
    //        variance = 25 + 3/4 = 103/4.
    {
        std::array<RationalReading, 4> rds{};
        rds[0].v = mpq_class(4);
        rds[0].q = mpq_class(1);
        rds[0].amp[0] = mpq_class(5);
        rds[1].v = mpq_class(12);
        rds[1].q = mpq_class(3);
        rds[1].amp[0] = mpq_class(5);

        const auto seq_res = eval_fuse_seq(leaf(1), leaf(2), rds, 2, 1);
        const auto jnt_res = eval_fuse_joint({leaf(1), leaf(2)}, rds, 2, 1);
        require_true(seq_res.mean == mpq_class(6), "shared equal source fuse_seq mean");
        require_true(seq_res.variance == mpq_class(103, 4), "shared equal source fuse_seq var");
        require_true(jnt_res.mean == mpq_class(6), "shared equal source fuse_joint2 mean");
        require_true(jnt_res.variance == mpq_class(103, 4), "shared equal source fuse_joint2 var");
    }
    //    (b) Asymmetric sensitivities a1 = 2, a2 = -1, q1 = 1, q2 = 2, v1 = 4, v2 = 10:
    //        V1 = 5, V2 = 3, C = -2, D = 12, w1 = (3 - (-2))/12 = 5/12, w2 = 7/12,
    //        mean = (20 + 70)/12 = 15/2,
    //        var = ((10 - 7)/12)^2 + (25 + 98)/144 = (9 + 123)/144 = 11/12.
    {
        std::array<RationalReading, 4> rds{};
        rds[0].v = mpq_class(4);
        rds[0].q = mpq_class(1);
        rds[0].amp[0] = mpq_class(2);
        rds[1].v = mpq_class(10);
        rds[1].q = mpq_class(2);
        rds[1].amp[0] = mpq_class(-1);

        const auto seq_res = eval_fuse_seq(leaf(1), leaf(2), rds, 2, 1);
        const auto jnt_res = eval_fuse_joint({leaf(1), leaf(2)}, rds, 2, 1);
        require_true(seq_res.mean == mpq_class(15, 2), "shared asymmetric source fuse_seq mean");
        require_true(seq_res.variance == mpq_class(11, 12), "shared asymmetric source fuse_seq var");
        require_true(jnt_res.mean == mpq_class(15, 2), "shared asymmetric source fuse_joint2 mean");
        require_true(jnt_res.variance == mpq_class(11, 12), "shared asymmetric source fuse_joint2 var");
    }

    // 3. Closed form: Proportional pair (q = 0, a2 = lambda * a1, multi-source s = 3).
    //    (a) lambda = 3/8 != 1: w1 = lambda / (lambda - 1) = (3/8)/(-5/8) = -3/5,
    //        w2 = 1 / (1 - lambda) = 8/5. For v1 = 5, v2 = 10 -> mean = -3 + 16 = 13, var = 0.
    {
        const mpq_class lam(3, 8);
        std::array<RationalReading, 4> rds{};
        rds[0].v = mpq_class(5);
        rds[0].q = mpq_class(0);
        rds[0].amp = {mpq_class(7, 4), mpq_class(-3, 2), mpq_class(5, 8), mpq_class(0)};

        rds[1].v = mpq_class(10);
        rds[1].q = mpq_class(0);
        for (int k = 0; k < 3; ++k) {
            rds[1].amp[k] = lam * rds[0].amp[k];
        }

        const auto seq_res = eval_fuse_seq(leaf(1), leaf(2), rds, 2, 3);
        const auto jnt_res = eval_fuse_joint({leaf(1), leaf(2)}, rds, 2, 3);
        require_true(seq_res.mean == mpq_class(13), "proportional pair fuse_seq mean");
        require_true(seq_res.variance == mpq_class(0), "proportional pair fuse_seq zero variance");
        require_true(jnt_res.mean == mpq_class(13), "proportional pair fuse_joint2 mean");
        require_true(jnt_res.variance == mpq_class(0), "proportional pair fuse_joint2 zero variance");
    }
    //    (b) lambda = 1 tie-break: D = 0 -> w1 = w2 = 1/2, mean = (v1 + v2)/2.
    {
        std::array<RationalReading, 4> rds{};
        rds[0].v = mpq_class(5);
        rds[0].amp[0] = mpq_class(3);
        rds[1].v = mpq_class(11);
        rds[1].amp[0] = mpq_class(3);
        const auto seq_res = eval_fuse_seq(leaf(1), leaf(2), rds, 2, 1);
        require_true(seq_res.had_zero_D, "proportional lambda=1 zero_D flag");
        require_true(seq_res.mean == mpq_class(8), "proportional lambda=1 tie-break mean");
    }

    // 4. ADR-034 Witness 1: Sigma = [[1,1,0],[1,3,1],[0,1,1]].
    //    fuse_seq(fuse_seq(1,2), 3) -> weights (1/2, 0, 1/2), var = 1/2.
    //    fuse_joint3(1, 2, 3)       -> weights (2/3, -1/3, 2/3), var = 1/3.
    //    fuse_joint2(fuse_joint2(1,2), 3) -> reopens axes -> equals fuse_joint3(1,2,3)!
    {
        std::array<RationalReading, 4> rds{};
        rds[0].v = mpq_class(3);
        rds[0].amp = {mpq_class(1), mpq_class(0), mpq_class(0), mpq_class(0)};
        rds[0].q = mpq_class(0);

        rds[1].v = mpq_class(9);
        rds[1].amp = {mpq_class(1), mpq_class(1), mpq_class(0), mpq_class(0)};
        rds[1].q = mpq_class(1);

        rds[2].v = mpq_class(15);
        rds[2].amp = {mpq_class(0), mpq_class(1), mpq_class(0), mpq_class(0)};
        rds[2].q = mpq_class(0);

        const auto s12 = eval_fuse_seq(leaf(1), leaf(2), rds, 3, 2);
        const auto s12_3 = eval_fuse_seq(s12.node, leaf(3), rds, 3, 2);
        require_true(s12_3.mean == mpq_class(9), "Witness 1 sequential mean (1/2*3 + 0*9 + 1/2*15)");
        require_true(s12_3.variance == mpq_class(1, 2), "Witness 1 sequential variance 1/2");

        // Test with distinct v2 = 6 so (1/2,0,1/2)->9 vs (2/3,-1/3,2/3)->10 separates means!
        rds[1].v = mpq_class(6);
        const auto s12_b = eval_fuse_seq(leaf(1), leaf(2), rds, 3, 2);
        const auto seq_b = eval_fuse_seq(s12_b.node, leaf(3), rds, 3, 2);
        const auto jnt3 = eval_fuse_joint({leaf(1), leaf(2), leaf(3)}, rds, 3, 2);
        const auto j12 = eval_fuse_joint({leaf(1), leaf(2)}, rds, 3, 2);
        const auto j12_reopen = eval_fuse_joint({j12.node, leaf(3)}, rds, 3, 2);
        const auto j_committed = eval_fuse_joint({s12_b.node, leaf(3)}, rds, 3, 2);

        require_true(seq_b.mean == mpq_class(9), "Witness 1 seq mean = 9");
        require_true(jnt3.mean == mpq_class(10), "Witness 1 joint3 mean = 10");
        require_true(jnt3.variance == mpq_class(1, 3), "Witness 1 joint3 variance = 1/3");
        require_true(j12_reopen.mean == jnt3.mean && j12_reopen.variance == jnt3.variance,
                     "fuse_joint reopens nested fuse_joint");
        // Here s12_b had weights (1, 0) = leaf(1), so committed fuse_joint2(s12_b, 3) fuses 1 and 3 -> mean 9!
        require_true(j_committed.mean == mpq_class(9),
                     "fuse_seq commits operand before outer fuse_joint");
    }
}

// ---------------------------------------------------------------------------
// I/O Formatting & Parsing Helpers
// ---------------------------------------------------------------------------

std::string format_input_row(const Case& c) {
    std::ostringstream oss;
    oss << c.id << '\t' << c.family << '\t' << c.s << '\t' << c.n_or_h;
    for (int r_idx = 0; r_idx < c.n_readings; ++r_idx) {
        const Reading& rd = c.readings[r_idx];
        oss << '\t' << f64_to_sbits(rd.v) << '\t' << f64_to_sbits(rd.q);
        for (int i = 0; i < c.s; ++i) {
            oss << '\t' << f64_to_sbits(rd.sens[i]) << '\t' << f64_to_sbits(rd.u[i]);
        }
    }
    return oss.str();
}

void write_inputs_tsv(const std::string& path, const std::vector<Case>& cases) {
    const std::string tmp_path = path + ".tmp";
    std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        throw std::runtime_error("Failed to open for writing: " + tmp_path);
    }
    for (const Case& c : cases) {
        ofs << format_input_row(c) << '\n';
    }
    ofs.flush();
    if (!ofs) {
        throw std::runtime_error("Failed while writing: " + tmp_path);
    }
    ofs.close();
    if (std::rename(tmp_path.c_str(), path.c_str()) != 0) {
        throw std::runtime_error("Failed to rename " + tmp_path + " to " + path);
    }
}

std::vector<std::string> split_tsv(std::string_view line) {
    if (!line.empty() && line.back() == '\r') {
        line.remove_suffix(1);
    }
    std::vector<std::string> cols;
    std::size_t start = 0;
    while (start <= line.size()) {
        const std::size_t tab = line.find('\t', start);
        if (tab == std::string_view::npos) {
            cols.emplace_back(line.substr(start));
            break;
        }
        cols.emplace_back(line.substr(start, tab - start));
        start = tab + 1;
    }
    // Fallback to whitespace splitting if a file used spaces instead of tabs.
    if (cols.size() == 1 && line.find(' ') != std::string_view::npos) {
        cols.clear();
        std::size_t i = 0;
        while (i < line.size()) {
            while (i < line.size() && (line[i] == ' ' || line[i] == '\t')) ++i;
            if (i >= line.size()) break;
            std::size_t j = i;
            while (j < line.size() && line[j] != ' ' && line[j] != '\t') ++j;
            cols.emplace_back(line.substr(i, j - i));
            i = j;
        }
    }
    return cols;
}

bool parse_i64(std::string_view s, std::int64_t& out) {
    if (s.empty()) return false;
    const auto [ptr, ec] = std::from_chars(s.data(), s.data() + s.size(), out);
    return ec == std::errc{} && ptr == s.data() + s.size();
}

bool parse_bool_token(std::string_view s, bool& out) {
    if (s == "1" || s == "true" || s == "True" || s == "TRUE" || s == "yes" || s == "Y") {
        out = true;
        return true;
    }
    if (s == "0" || s == "false" || s == "False" || s == "FALSE" || s == "no" || s == "N") {
        out = false;
        return true;
    }
    return false;
}

struct SOutputRow {
    std::int64_t raw_id = 0;
    std::string raw_family;
    std::int64_t status = 0;
    std::int64_t solver_bits = 0;
    std::int64_t input_bits = 0;
    bool solver_is_bound = false;
    bool input_is_bound = false;
    std::int64_t mean_bits = 0;
    std::int64_t u_bits = 0;
};

struct InputCompareReport {
    bool exact_file_match = false;
    bool s_had_header = false;
    std::size_t s_row_count = 0;
    bool s_reordered_by_id = false;
    std::int64_t uniform_id_offset = 0;  // e.g. 1 if S used 1..8000 while C used 0..7999
    bool id_differs = false;
    std::size_t family_mismatches = 0;
    std::size_t s_param_mismatches = 0;
    std::size_t n_or_h_mismatches = 0;
    std::size_t reading_count_mismatches = 0;
    std::size_t bit_mismatches = 0;
    std::vector<std::string> details;
};

InputCompareReport compare_inputs_tsv(const std::string& c_inputs_path,
                                      const std::string& s_inputs_path,
                                      const std::vector<Case>& cases) {
    InputCompareReport rep{};
    {
        std::ifstream fc(c_inputs_path, std::ios::binary);
        std::ifstream fs(s_inputs_path, std::ios::binary);
        if (!fc || !fs) {
            throw std::runtime_error("compare_inputs_tsv: unable to open inputs.tsv files");
        }
        std::ostringstream bc, bs;
        bc << fc.rdbuf();
        bs << fs.rdbuf();
        rep.exact_file_match = (bc.str() == bs.str());
    }

    std::ifstream fs(s_inputs_path);
    std::vector<std::string> lines;
    lines.reserve(8005);
    std::string line;
    while (std::getline(fs, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty() || line[0] == '#') continue;
        lines.push_back(line);
    }

    std::size_t start_idx = 0;
    if (!lines.empty()) {
        const auto first_cols = split_tsv(lines[0]);
        std::int64_t dummy_id = 0;
        if (first_cols.empty() || !parse_i64(first_cols[0], dummy_id)) {
            rep.s_had_header = true;
            start_idx = 1;
        }
    }

    rep.s_row_count = lines.size() - start_idx;
    std::vector<std::vector<std::string>> parsed_rows;
    parsed_rows.reserve(rep.s_row_count);
    bool monotonic_ids = true;
    std::int64_t prev_sid = std::numeric_limits<std::int64_t>::min();
    for (std::size_t i = start_idx; i < lines.size(); ++i) {
        auto cols = split_tsv(lines[i]);
        std::int64_t sid = 0;
        if (!cols.empty() && parse_i64(cols[0], sid)) {
            if (sid <= prev_sid) monotonic_ids = false;
            prev_sid = sid;
        } else {
            monotonic_ids = false;
        }
        parsed_rows.push_back(std::move(cols));
    }
    if (!monotonic_ids && parsed_rows.size() == cases.size()) {
        bool all_have_id = true;
        for (const auto& cols : parsed_rows) {
            std::int64_t sid = 0;
            if (cols.empty() || !parse_i64(cols[0], sid)) {
                all_have_id = false;
                break;
            }
        }
        if (all_have_id) {
            std::sort(parsed_rows.begin(), parsed_rows.end(), [](const auto& a, const auto& b) {
                std::int64_t ida = 0, idb = 0;
                parse_i64(a[0], ida);
                parse_i64(b[0], idb);
                return ida < idb;
            });
            rep.s_reordered_by_id = true;
        }
    }

    const std::size_t n_cmp = std::min(rep.s_row_count, cases.size());
    bool offset_initialized = false;
    bool offset_consistent = true;

    for (std::size_t idx = 0; idx < n_cmp; ++idx) {
        const Case& c = cases[idx];
        const auto& cols = parsed_rows[idx];
        if (cols.size() < 4) {
            ++rep.reading_count_mismatches;
            if (rep.details.size() < 32) {
                rep.details.push_back("Row " + std::to_string(idx) + ": fewer than 4 columns in S/inputs.tsv");
            }
            continue;
        }
        std::int64_t s_id = 0, s_s = 0, s_noh = 0;
        if (!parse_i64(cols[0], s_id) || !parse_i64(cols[2], s_s) || !parse_i64(cols[3], s_noh)) {
            ++rep.reading_count_mismatches;
            if (rep.details.size() < 32) {
                rep.details.push_back("Row " + std::to_string(idx) + ": non-integer prefix columns in S/inputs.tsv");
            }
            continue;
        }

        const std::int64_t diff_id = s_id - static_cast<std::int64_t>(c.id);
        if (!offset_initialized) {
            rep.uniform_id_offset = diff_id;
            offset_initialized = true;
        } else if (diff_id != rep.uniform_id_offset) {
            offset_consistent = false;
        }
        if (diff_id != 0) {
            rep.id_differs = true;
        }

        if (cols[1].empty() || cols[1][0] != c.family) {
            ++rep.family_mismatches;
            if (rep.details.size() < 32) {
                rep.details.push_back("Row " + std::to_string(idx) + ": family C=" + std::string(1, c.family) +
                                      " S=" + cols[1]);
            }
        }
        if (s_s != c.s) {
            ++rep.s_param_mismatches;
            if (rep.details.size() < 32) {
                rep.details.push_back("Row " + std::to_string(idx) + ": s C=" + std::to_string(c.s) +
                                      " S=" + std::to_string(s_s));
            }
        }
        if (s_noh != c.n_or_h) {
            ++rep.n_or_h_mismatches;
            if (rep.details.size() < 32) {
                rep.details.push_back("Row " + std::to_string(idx) + " (" + std::string(1, c.family) +
                                      "): n_or_h C=" + std::to_string(c.n_or_h) +
                                      " S=" + std::to_string(s_noh));
            }
        }

        const std::size_t per_reading = static_cast<std::size_t>(2 + 2 * c.s);
        const std::size_t expected_cols = 4 + static_cast<std::size_t>(c.n_readings) * per_reading;
        if (cols.size() != expected_cols) {
            ++rep.reading_count_mismatches;
            if (rep.details.size() < 32) {
                rep.details.push_back("Row " + std::to_string(idx) + " (" + std::string(1, c.family) +
                                      "): column count C=" + std::to_string(expected_cols) +
                                      " S=" + std::to_string(cols.size()));
            }
        }

        // Compare all present reading bits up to min(C readings, S readings)
        const std::size_t s_readings_present = (cols.size() >= 4) ? ((cols.size() - 4) / per_reading) : 0;
        const std::size_t cmp_readings = std::min(static_cast<std::size_t>(c.n_readings), s_readings_present);
        for (std::size_t r_idx = 0; r_idx < cmp_readings; ++r_idx) {
            const Reading& rd = c.readings[r_idx];
            const std::size_t base = 4 + r_idx * per_reading;
            auto check_bit = [&](std::size_t offset, std::int64_t c_bits, const char* label) {
                std::int64_t s_bits = 0;
                if (!parse_i64(cols[base + offset], s_bits) || s_bits != c_bits) {
                    ++rep.bit_mismatches;
                    if (rep.details.size() < 32) {
                        rep.details.push_back(
                            "Row " + std::to_string(idx) + " (" + std::string(1, c.family) + ") r" +
                            std::to_string(r_idx + 1) + "." + label + ": C_bits=" + std::to_string(c_bits) +
                            " S_token=" + cols[base + offset]);
                    }
                }
            };
            check_bit(0, f64_to_sbits(rd.v), "v");
            check_bit(1, f64_to_sbits(rd.q), "q");
            for (int i = 0; i < c.s; ++i) {
                const std::string sl = "sens_" + std::to_string(i + 1);
                const std::string ul = "u_" + std::to_string(i + 1);
                check_bit(static_cast<std::size_t>(2 + 2 * i), f64_to_sbits(rd.sens[i]), sl.c_str());
                check_bit(static_cast<std::size_t>(3 + 2 * i), f64_to_sbits(rd.u[i]), ul.c_str());
            }
        }
    }
    if (!offset_consistent) {
        rep.uniform_id_offset = std::numeric_limits<std::int64_t>::min();
    }
    return rep;
}

std::vector<SOutputRow> read_s_outputs_tsv(const std::string& s_outputs_path,
                                           bool& had_header_out) {
    std::ifstream fs(s_outputs_path);
    if (!fs) {
        throw std::runtime_error("Unable to open S/outputs.tsv: " + s_outputs_path);
    }

    std::vector<std::string> lines;
    lines.reserve(8005);
    std::string line;
    while (std::getline(fs, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty() || line[0] == '#') continue;
        lines.push_back(line);
    }
    if (lines.empty()) {
        throw std::runtime_error("S/outputs.tsv is empty");
    }

    int idx_id = 0;
    int idx_family = 1;
    int idx_status = 2;
    int idx_solver_bits = 3;
    int idx_input_bits = 4;
    int idx_solver_bound = 5;
    int idx_input_bound = 6;
    int idx_mean_bits = 7;
    int idx_u_bits = 8;

    std::size_t start_idx = 0;
    const auto first_cols = split_tsv(lines[0]);
    std::int64_t probe_id = 0;
    if (!parse_i64(first_cols[0], probe_id)) {
        had_header_out = true;
        start_idx = 1;
        idx_id = idx_family = idx_status = idx_solver_bits = idx_input_bits = -1;
        idx_solver_bound = idx_input_bound = idx_mean_bits = idx_u_bits = -1;
        for (int i = 0; i < static_cast<int>(first_cols.size()); ++i) {
            const std::string& h = first_cols[static_cast<std::size_t>(i)];
            if (h == "id") idx_id = i;
            else if (h == "family") idx_family = i;
            else if (h == "status") idx_status = i;
            else if (h == "solver_bits") idx_solver_bits = i;
            else if (h == "input_bits") idx_input_bits = i;
            else if (h == "solver_is_bound") idx_solver_bound = i;
            else if (h == "input_is_bound") idx_input_bound = i;
            else if (h == "mean_bits") idx_mean_bits = i;
            else if (h == "u_bits") idx_u_bits = i;
        }
        if (idx_status < 0 || idx_solver_bits < 0 || idx_input_bits < 0 ||
            idx_solver_bound < 0 || idx_input_bound < 0 || idx_mean_bits < 0 || idx_u_bits < 0) {
            throw std::runtime_error("S/outputs.tsv header missing required library output columns");
        }
    } else {
        had_header_out = false;
        // Detect 8-column headerless layout (without family column) vs 9-column layout.
        std::int64_t probe_second = 0;
        if (first_cols.size() == 8 && parse_i64(first_cols[1], probe_second)) {
            idx_id = 0;
            idx_family = -1;
            idx_status = 1;
            idx_solver_bits = 2;
            idx_input_bits = 3;
            idx_solver_bound = 4;
            idx_input_bound = 5;
            idx_mean_bits = 6;
            idx_u_bits = 7;
        }
    }

    const int max_needed = std::max({idx_id, idx_family, idx_status, idx_solver_bits,
                                     idx_input_bits, idx_solver_bound, idx_input_bound,
                                     idx_mean_bits, idx_u_bits});
    std::vector<SOutputRow> out;
    out.reserve(lines.size() - start_idx);
    for (std::size_t r = start_idx; r < lines.size(); ++r) {
        const auto cols = split_tsv(lines[r]);
        if (static_cast<int>(cols.size()) <= max_needed) {
            throw std::runtime_error("S/outputs.tsv row " + std::to_string(r) + " has too few columns");
        }
        SOutputRow row{};
        if (idx_id >= 0 && !parse_i64(cols[static_cast<std::size_t>(idx_id)], row.raw_id)) {
            throw std::runtime_error("S/outputs.tsv row " + std::to_string(r) + ": bad id");
        }
        if (idx_family >= 0) {
            row.raw_family = cols[static_cast<std::size_t>(idx_family)];
        }
        if (!parse_i64(cols[static_cast<std::size_t>(idx_status)], row.status) ||
            !parse_i64(cols[static_cast<std::size_t>(idx_solver_bits)], row.solver_bits) ||
            !parse_i64(cols[static_cast<std::size_t>(idx_input_bits)], row.input_bits) ||
            !parse_bool_token(cols[static_cast<std::size_t>(idx_solver_bound)], row.solver_is_bound) ||
            !parse_bool_token(cols[static_cast<std::size_t>(idx_input_bound)], row.input_is_bound) ||
            !parse_i64(cols[static_cast<std::size_t>(idx_mean_bits)], row.mean_bits) ||
            !parse_i64(cols[static_cast<std::size_t>(idx_u_bits)], row.u_bits)) {
            throw std::runtime_error("S/outputs.tsv row " + std::to_string(r) + ": parse failure");
        }
        out.push_back(row);
    }
    if (idx_id >= 0 && out.size() > 1) {
        bool monotonic = true;
        for (std::size_t i = 1; i < out.size(); ++i) {
            if (out[i].raw_id <= out[i - 1].raw_id) {
                monotonic = false;
                break;
            }
        }
        if (!monotonic) {
            std::sort(out.begin(), out.end(), [](const SOutputRow& a, const SOutputRow& b) {
                return a.raw_id < b.raw_id;
            });
        }
        for (std::size_t i = 1; i < out.size(); ++i) {
            if (out[i].raw_id != out[0].raw_id + static_cast<std::int64_t>(i)) {
                throw std::runtime_error("S/outputs.tsv IDs are not a contiguous 0..7999 or 1..8000 range");
            }
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// Modes: prepare and judge
// ---------------------------------------------------------------------------

int run_prepare(const std::string& c_dir) {
    run_closed_form_self_checks();
    std::printf("SELF-CHECKS: PASS (closed forms, Witness 1, joint reopening, IEEE-754 RNE)\n");

    const std::vector<Case> cases = generate_all_cases();
    require_true(cases.size() == 8000, "expected 8000 generated cases");

    const std::string inputs_path = c_dir + "/inputs.tsv";
    write_inputs_tsv(inputs_path, cases);
    std::printf("WROTE %s (%zu rows)\n", inputs_path.c_str(), cases.size());

    // Pre-audit structural predictions C1.2, C2, C3 across all 8,000 cases and 8 perturbations.
    MinStdRng prng(912367LL);
    std::size_t fam_a_zero_d = 0;
    std::size_t fam_b_zero_d = 0;
    std::size_t fam_b_pert_zero_d = 0;
    std::size_t fam_cd_rank_def = 0;
    std::size_t fam_d_h1_count = 0;
    std::size_t fam_d_h1_identity_ok = 0;

    for (const Case& c : cases) {
        const auto nom_rds = make_nominal_readings(c);
        mpq_class seq12_mean(0);
        const auto nom_res = eval_case_exact(c, nom_rds, (c.family == 'D' && c.n_or_h == 1) ? &seq12_mean : nullptr);

        if (c.family == 'A' && nom_res.had_zero_D) ++fam_a_zero_d;
        if (c.family == 'B' && nom_res.had_zero_D) ++fam_b_zero_d;
        if ((c.family == 'C' || c.family == 'D') && (nom_res.had_rank_deficiency || nom_res.had_zero_D)) {
            ++fam_cd_rank_def;
        }
        if (c.family == 'D' && c.n_or_h == 1) {
            ++fam_d_h1_count;
            if (nom_res.mean == seq12_mean) {
                ++fam_d_h1_identity_ok;
            }
        }

        for (int p = 0; p < 8; ++p) {
            const auto pert_rds = make_perturbed_readings(c, prng, true);
            mpq_class p_seq12_mean(0);
            const auto pert_res = eval_case_exact(
                c, pert_rds, (c.family == 'D' && c.n_or_h == 1) ? &p_seq12_mean : nullptr);
            if (c.family == 'B' && pert_res.had_zero_D) ++fam_b_pert_zero_d;
            if ((c.family == 'C' || c.family == 'D') &&
                (pert_res.had_rank_deficiency || pert_res.had_zero_D)) {
                ++fam_cd_rank_def;
            }
            if (c.family == 'D' && c.n_or_h == 1) {
                require_true(pert_res.mean == p_seq12_mean,
                             "Family D h=1 stationarity identity failed under perturbation");
            }
        }
    }

    std::printf("AUDIT: fam_A_lambda1_zero_D=%zu fam_B_nom_zero_D=%zu fam_B_pert_zero_D=%zu "
                "fam_CD_rank_def=%zu fam_D_h1=%zu/%zu_stationarity_ok final_prng=%lld\n",
                fam_a_zero_d,
                fam_b_zero_d,
                fam_b_pert_zero_d,
                fam_cd_rank_def,
                fam_d_h1_identity_ok,
                fam_d_h1_count,
                static_cast<long long>(prng.x));
    return 0;
}

int run_judge(const std::string& c_dir, const std::string& s_dir) {
    run_closed_form_self_checks();

    const std::vector<Case> cases = generate_all_cases();
    require_true(cases.size() == 8000, "expected 8000 generated cases");

    const std::string c_inputs_path = c_dir + "/inputs.tsv";
    {
        std::ifstream existing(c_inputs_path);
        if (!existing.good()) {
            write_inputs_tsv(c_inputs_path, cases);
        }
    }

    const std::string s_inputs_path = s_dir + "/inputs.tsv";
    const std::string s_outputs_path = s_dir + "/outputs.tsv";
    const InputCompareReport in_rep = compare_inputs_tsv(c_inputs_path, s_inputs_path, cases);

    bool s_out_had_header = false;
    const std::vector<SOutputRow> s_outs = read_s_outputs_tsv(s_outputs_path, s_out_had_header);
    if (s_outs.size() != cases.size()) {
        throw std::runtime_error("S/outputs.tsv row count mismatch: expected " +
                                 std::to_string(cases.size()) + ", got " +
                                 std::to_string(s_outs.size()));
    }

    const std::string table_path = c_dir + "/table.tsv";
    const std::string table_tmp = table_path + ".tmp";
    std::ofstream tbl(table_tmp, std::ios::binary | std::ios::trunc);
    if (!tbl) {
        throw std::runtime_error("Unable to open for writing: " + table_tmp);
    }

    tbl << "id\tfamily\tstatus\tsolver_bits\tinput_bits\tsolver_is_bound\tinput_is_bound\t"
           "mean_bits\tu_bits\terr\teff\tsolver_ok\tinput_ok\tflag_ok\n";

    MinStdRng prng(912367LL);
    const mpq_class flag_scale(1, 1000000);  // exact 1e-6 in Q

    struct FamilyStats {
        std::size_t total = 0;
        std::size_t status0 = 0;
        std::size_t status4 = 0;
        std::size_t other_refusal = 0;
        std::size_t certified_bounds = 0;
        std::size_t status0_estimates = 0;
        std::size_t solver_ok_pass = 0;
        std::size_t input_ok_pass = 0;
        std::size_t flag_ok_pass = 0;
        std::size_t estimate_exact_flag_ok = 0;
        double max_err = 0.0;
        double max_eff = 0.0;
        double max_err_over_solver = 0.0;
        double max_eff_over_input = 0.0;
    };
    std::array<FamilyStats, 4> fstats{};
    auto fam_idx = [](char f) -> std::size_t {
        if (f == 'A') return 0;
        if (f == 'B') return 1;
        if (f == 'C') return 2;
        return 3;
    };

    std::size_t fam_a_zero_d = 0;
    std::size_t fam_cd_rank_def = 0;
    std::size_t fam_d_h1_count = 0;
    std::size_t fam_d_h1_identity_ok = 0;
    std::vector<std::string> failed_verdicts;

    char num_buf[128];

    for (std::size_t idx = 0; idx < cases.size(); ++idx) {
        const Case& c = cases[idx];
        const SOutputRow& so = s_outs[idx];
        FamilyStats& st = fstats[fam_idx(c.family)];
        ++st.total;

        if (!so.raw_family.empty() && so.raw_family[0] != c.family) {
            throw std::runtime_error("S/outputs.tsv family mismatch at row " + std::to_string(idx));
        }

        const double solver_val = sbits_to_f64(so.solver_bits);
        const double input_val = sbits_to_f64(so.input_bits);
        const double mean_val = sbits_to_f64(so.mean_bits);
        const double u_val = sbits_to_f64(so.u_bits);

        const bool is_refused = (so.status != 0);
        const bool is_estimate = (!is_refused) && (!so.solver_is_bound || !so.input_is_bound);
        const bool needs_reference = (!is_refused) && (!is_estimate);

        if (so.status == 0) {
            ++st.status0;
        } else if (so.status == 4) {
            ++st.status4;
        } else {
            ++st.other_refusal;
        }

        // Structural audit checks for C1.2, C2, C3 even on refused/estimate rows
        const auto nom_rds = make_nominal_readings(c);
        mpq_class seq12_mean(0);
        const auto nom_res = eval_case_exact(
            c, nom_rds, (c.family == 'D' && c.n_or_h == 1) ? &seq12_mean : nullptr);
        if (c.family == 'A' && nom_res.had_zero_D) ++fam_a_zero_d;
        if ((c.family == 'C' || c.family == 'D') && (nom_res.had_rank_deficiency || nom_res.had_zero_D)) {
            ++fam_cd_rank_def;
        }
        if (c.family == 'D' && c.n_or_h == 1) {
            ++fam_d_h1_count;
            if (nom_res.mean == seq12_mean) ++fam_d_h1_identity_ok;
        }

        double err_d = 0.0;
        double eff_d = 0.0;
        bool solver_ok = true;
        bool input_ok = true;
        bool flag_ok = true;

        if (needs_reference) {
            ++st.certified_bounds;
            if (!std::isfinite(solver_val) || !std::isfinite(input_val) ||
                !std::isfinite(mean_val) || !std::isfinite(u_val)) {
                solver_ok = false;
                input_ok = false;
                flag_ok = false;
                for (int p = 0; p < 8; ++p) {
                    (void)make_perturbed_readings(c, prng, false);
                }
            } else {
                const mpq_class q_stored = double_to_mpq(mean_val);
                const mpq_class q_solver = double_to_mpq(solver_val);
                const mpq_class q_input = double_to_mpq(input_val);
                const mpq_class q_u = double_to_mpq(u_val);

                const mpq_class err_q = abs(q_stored - nom_res.mean);
                mpq_class eff_q(0);
                for (int p = 0; p < 8; ++p) {
                    const auto pert_rds = make_perturbed_readings(c, prng, true);
                    mpq_class p_seq12_mean(0);
                    const auto pert_res = eval_case_exact(
                        c, pert_rds, (c.family == 'D' && c.n_or_h == 1) ? &p_seq12_mean : nullptr);
                    if ((c.family == 'C' || c.family == 'D') &&
                        (pert_res.had_rank_deficiency || pert_res.had_zero_D)) {
                        ++fam_cd_rank_def;
                    }
                    if (c.family == 'D' && c.n_or_h == 1 && pert_res.mean != p_seq12_mean) {
                        throw std::logic_error("Family D h=1 stationarity identity failed");
                    }
                    const mpq_class diff = abs(pert_res.mean - nom_res.mean);
                    if (diff > eff_q) {
                        eff_q = diff;
                    }
                }

                solver_ok = (!so.solver_is_bound) || (err_q <= q_solver);
                input_ok = (!so.input_is_bound) || (eff_q <= q_input);
                const mpq_class thresh = flag_scale * q_u;
                flag_ok = (err_q <= thresh) || ((q_solver + q_input) > thresh);

                err_d = mpq_to_double_rne(err_q);
                eff_d = mpq_to_double_rne(eff_q);

                st.max_err = std::max(st.max_err, err_d);
                st.max_eff = std::max(st.max_eff, eff_d);
                if (solver_val > 0.0) {
                    st.max_err_over_solver = std::max(st.max_err_over_solver, err_d / solver_val);
                }
                if (input_val > 0.0) {
                    st.max_eff_over_input = std::max(st.max_eff_over_input, eff_d / input_val);
                }
            }
        } else {
            // SPEC.md: "The exact mean needs no reference when the library refuses or returns an
            // estimate." Advance perturbation RNG for every nonzero field in all 8 perturbations.
            if (is_estimate) {
                ++st.status0_estimates;
                if (std::isfinite(mean_val) && std::isfinite(solver_val) &&
                    std::isfinite(input_val) && std::isfinite(u_val) &&
                    !nom_res.had_inconsistent_nullspace) {
                    const mpq_class est_err_q = abs(double_to_mpq(mean_val) - nom_res.mean);
                    const mpq_class thresh = flag_scale * double_to_mpq(u_val);
                    if (est_err_q <= thresh ||
                        (double_to_mpq(solver_val) + double_to_mpq(input_val)) > thresh) {
                        ++st.estimate_exact_flag_ok;
                    }
                }
            }
            for (int p = 0; p < 8; ++p) {
                // In Family C/D we also check perturbed rank for C3; in A/B just advance RNG.
                const bool check_cd = (c.family == 'C' || c.family == 'D');
                const auto pert_rds = make_perturbed_readings(c, prng, check_cd);
                if (check_cd) {
                    mpq_class p_seq12_mean(0);
                    const auto pert_res = eval_case_exact(
                        c, pert_rds, (c.family == 'D' && c.n_or_h == 1) ? &p_seq12_mean : nullptr);
                    if (pert_res.had_rank_deficiency || pert_res.had_zero_D) {
                        ++fam_cd_rank_def;
                    }
                }
            }
        }

        if (solver_ok) ++st.solver_ok_pass;
        if (input_ok) ++st.input_ok_pass;
        if (flag_ok) ++st.flag_ok_pass;

        if (!solver_ok || !input_ok || !flag_ok) {
            std::ostringstream msg;
            std::snprintf(num_buf, sizeof(num_buf), "err=%.17e eff=%.17e", err_d, eff_d);
            msg << "id=" << c.id << " family=" << c.family << " status=" << so.status
                << " solver_bits=" << so.solver_bits << " input_bits=" << so.input_bits
                << " solver_is_bound=" << (so.solver_is_bound ? 1 : 0)
                << " input_is_bound=" << (so.input_is_bound ? 1 : 0)
                << " mean_bits=" << so.mean_bits << " u_bits=" << so.u_bits << " " << num_buf
                << " solver_ok=" << (solver_ok ? 1 : 0)
                << " input_ok=" << (input_ok ? 1 : 0)
                << " flag_ok=" << (flag_ok ? 1 : 0);
            failed_verdicts.push_back(msg.str());
        }

        char err_buf[64], eff_buf[64];
        std::snprintf(err_buf, sizeof(err_buf), "%.17e", err_d);
        std::snprintf(eff_buf, sizeof(eff_buf), "%.17e", eff_d);

        tbl << c.id << '\t' << c.family << '\t' << so.status << '\t'
            << so.solver_bits << '\t' << so.input_bits << '\t'
            << (so.solver_is_bound ? 1 : 0) << '\t' << (so.input_is_bound ? 1 : 0) << '\t'
            << so.mean_bits << '\t' << so.u_bits << '\t'
            << err_buf << '\t' << eff_buf << '\t'
            << (solver_ok ? 1 : 0) << '\t' << (input_ok ? 1 : 0) << '\t' << (flag_ok ? 1 : 0)
            << '\n';
    }

    tbl.flush();
    if (!tbl) {
        throw std::runtime_error("Error flushing " + table_tmp);
    }
    tbl.close();
    if (std::rename(table_tmp.c_str(), table_path.c_str()) != 0) {
        throw std::runtime_error("Failed to rename " + table_tmp + " to " + table_path);
    }

    // Write summary.txt
    const std::string summary_path = c_dir + "/summary.txt";
    const std::string summary_tmp = summary_path + ".tmp";
    std::ofstream sum(summary_tmp, std::ios::binary | std::ios::trunc);
    if (!sum) {
        throw std::runtime_error("Unable to open for writing: " + summary_tmp);
    }

    sum << "=== Instrument C Summary (ADR-034 Section 8 Twin, C++23 + GMP) ===\n\n";
    sum << "1. Input Bit-by-Bit Comparison (C/inputs.tsv vs S/inputs.tsv)\n";
    sum << "   exact_byte_identity:      " << (in_rep.exact_file_match ? "YES" : "NO") << "\n";
    sum << "   c_rows:                   " << cases.size() << "\n";
    sum << "   s_rows:                   " << in_rep.s_row_count
        << (in_rep.s_had_header ? " (plus 1 header row)" : " (no header row)")
        << (in_rep.s_reordered_by_id ? " [sorted by id before bit comparison]" : "") << "\n";
    sum << "   id_column_match:          "
        << (!in_rep.id_differs
                ? "EXACT (0..7999)"
                : (in_rep.uniform_id_offset == 1
                       ? "UNIFORM_OFFSET (+1: S uses 1..8000, C uses 0..7999)"
                       : "DIFFERENT")) << "\n";
    sum << "   family_mismatches:        " << in_rep.family_mismatches << "\n";
    sum << "   s_source_cnt_mismatches:  " << in_rep.s_param_mismatches << "\n";
    sum << "   n_or_h_mismatches:        " << in_rep.n_or_h_mismatches << "\n";
    sum << "   reading_count_mismatches: " << in_rep.reading_count_mismatches << "\n";
    sum << "   binary64_bit_mismatches:  " << in_rep.bit_mismatches << "\n";
    if (!in_rep.details.empty()) {
        sum << "   first_differences:\n";
        for (const std::string& d : in_rep.details) {
            sum << "     - " << d << "\n";
        }
    }
    sum << "\n";

    sum << "2. Verdict Summary by Family (8,000 cases, perturbation RNG final state = "
        << prng.x << ")\n";
    const std::array<char, 4> fnames{'A', 'B', 'C', 'D'};
    std::size_t all_solver_ok = 0, all_input_ok = 0, all_flag_ok = 0;
    for (std::size_t fi = 0; fi < 4; ++fi) {
        const FamilyStats& st = fstats[fi];
        all_solver_ok += st.solver_ok_pass;
        all_input_ok += st.input_ok_pass;
        all_flag_ok += st.flag_ok_pass;
        char line_buf[512];
        std::snprintf(
            line_buf,
            sizeof(line_buf),
            "   Family %c: total=%zu status0=%zu (bounds=%zu, estimates=%zu, est_exact_flag_ok=%zu) "
            "status4=%zu other_refusal=%zu | solver_ok=%zu/%zu input_ok=%zu/%zu flag_ok=%zu/%zu | "
            "max_err=%.6e max_eff=%.6e max(err/solver)=%.6f max(eff/input)=%.6f\n",
            fnames[fi],
            st.total,
            st.status0,
            st.certified_bounds,
            st.status0_estimates,
            st.estimate_exact_flag_ok,
            st.status4,
            st.other_refusal,
            st.solver_ok_pass,
            st.total,
            st.input_ok_pass,
            st.total,
            st.flag_ok_pass,
            st.total,
            st.max_err,
            st.max_eff,
            st.max_err_over_solver,
            st.max_eff_over_input);
        sum << line_buf;
    }
    sum << "   TOTAL: solver_ok=" << all_solver_ok << "/8000 input_ok=" << all_input_ok
        << "/8000 flag_ok=" << all_flag_ok << "/8000\n\n";

    sum << "3. Predictions Evaluated by Instrument C\n";
    const bool p1_c = (all_solver_ok == 8000 && all_input_ok == 8000 && all_flag_ok == 8000);
    const bool p3_c = (fstats[0].status4 == 0);
    const bool c1_ok = (fam_d_h1_identity_ok == fam_d_h1_count);
    const bool c2_ok = (fam_a_zero_d <= 8 && fstats[0].status4 == 0);
    const bool c3_ok = (fam_cd_rank_def == 0 && fstats[2].status4 == 0 && fstats[3].status4 == 0);

    sum << "   Coordinator P1 (in C: solver_ok, input_ok, flag_ok in all 8000 rows): "
        << (p1_c ? "HELD" : "FAILED") << "\n";
    sum << "   Coordinator P2 (S vs C table comparison): evaluated by coordinator "
           "(S/table.tsv not read by C per independence rule)\n";
    sum << "   Coordinator P3 (Family A zero status-4 refusals): "
        << (p3_c ? "HELD" : "FAILED") << " (observed status4=" << fstats[0].status4 << ")\n";
    sum << "   Instrument C1 (closed forms + Family D h=1 stationarity identity): "
        << (c1_ok ? "HELD" : "FAILED") << " (" << fam_d_h1_identity_ok << "/" << fam_d_h1_count
        << " nominal + all 8x perturbations)\n";
    sum << "   Instrument C2 (Family A lambda=1 count in 0..8, zero status 4): "
        << (c2_ok ? "HELD" : "FAILED") << " (observed lambda=1 rows=" << fam_a_zero_d
        << ", status0_estimates=" << fstats[0].status0_estimates << ")\n";
    sum << "   Instrument C3 (Families C & D strict PD contrast G, zero status 4): "
        << (c3_ok ? "HELD" : "FAILED") << " (rank_def=" << fam_cd_rank_def
        << ", status4_C=" << fstats[2].status4 << ", status4_D=" << fstats[3].status4 << ")\n\n";

    if (!failed_verdicts.empty()) {
        sum << "4. Failed Verdict Rows (with signed binary64 bits)\n";
        for (const std::string& fv : failed_verdicts) {
            sum << "   " << fv << "\n";
        }
    } else {
        sum << "4. Failed Verdict Rows: NONE (0/8000)\n";
    }

    sum.flush();
    if (!sum) {
        throw std::runtime_error("Error flushing " + summary_tmp);
    }
    sum.close();
    if (std::rename(summary_tmp.c_str(), summary_path.c_str()) != 0) {
        throw std::runtime_error("Failed to rename " + summary_tmp + " to " + summary_path);
    }

    std::printf("WROTE %s and %s (solver_ok=%zu/8000 input_ok=%zu/8000 flag_ok=%zu/8000, bit_mismatches=%zu)\n",
                table_path.c_str(),
                summary_path.c_str(),
                all_solver_ok,
                all_input_ok,
                all_flag_ok,
                in_rep.bit_mismatches);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 3 && std::string_view(argv[1]) == "prepare") {
            return run_prepare(argv[2]);
        }
        if (argc == 4 && std::string_view(argv[1]) == "judge") {
            return run_judge(argv[2], argv[3]);
        }
        std::fprintf(stderr, "Usage:\n  %s prepare <c_dir>\n  %s judge <c_dir> <s_dir>\n",
                     argv[0], argv[0]);
        return 2;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "FATAL: %s\n", ex.what());
        return 1;
    }
}
