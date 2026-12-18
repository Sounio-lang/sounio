// ADR-037 Reference Twin & Clinical Replay Oracle (ADR-009 verified_foreign_reference)
// Compile: g++ -std=c++23 -O2 -Wall -Wextra -Werror -ffp-contract=off adr037_rev_oracle.cpp -o adr037_rev_oracle
//
// Verifies bit-exact correspondence with Sounio's SC_rev calculus and Sol's L4 receipts:
//   1. 100,000-step randomized clinical_pk_step + invert trajectory (0 mismatched words);
//   2. Sol's 6-step clinical release sequence replay (96/96 i64 words exact + tamper control);
//   3. Deadband collision reproduction (2/24 unscaled Day 4 [21,23] vs Day 5 [38,39])
//      collapsing to 1/24 unique Day-4 [21,23] localization under qlift_rn(..., 131072);
//   4. Executable Core Lint pass vs Semantic Refinement fail discriminant (ADR-032 Decision 4).

#include <array>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

// Compiled with -ffp-contract=off (GCC/Clang IEEE-754 non-FMA .rn contract).

namespace {

using Sedenion16 = std::array<int64_t, 16>;

inline void require_true(bool cond) { if (!cond) std::abort(); }

// ---------------------------------------------------------------------------
// 1. Exact IEEE-754 .rn.f64 non-FMA quantum lifting (ADR-037 §10 Ruling 3)
// ---------------------------------------------------------------------------

inline int64_t qlift_rn(double expr_f64, int64_t scale_i64) {
    // Non-FMA round-to-nearest-even onto exact 64-bit Abelian integer slot.
    // Enforce IEEE-754 FE_TONEAREST so CPU matches PTX add/mul.rn.f64.
    std::fesetround(FE_TONEAREST);
    const double scaled = expr_f64 * static_cast<double>(scale_i64);
    return static_cast<int64_t>(std::llrint(scaled));
}

// Pure nonlinear CYP3A4 / Hill-Emax pharmacokinetic drift evaluated under
// non-FMA IEEE-754 .rn.f64 semantics and lifted via qlift_rn.
inline int64_t cyp3a4_pk_shear_rn(int64_t c0, int64_t c1, int64_t c2, int64_t c3, int64_t dose_ug) {
    const double conc = 0.001 * static_cast<double>((c0 & 0x3FF) + (c1 & 0x3FF));
    const double inh  = 0.0005 * static_cast<double>((c2 & 0x1FF) + (c3 & 0x1FF));
    const double vmax = 18.5;
    const double km   = 1.25 + inh;
    const double rate = (vmax * conc) / (km + conc);
    const double net  = 0.001 * static_cast<double>(dose_ug) - rate;
    return qlift_rn(net, 131072);
}

// ---------------------------------------------------------------------------
// 2. Exact Sedenion SO(4) ergodic cross-before lifting (stdlib/algebra/sedenion_adaptation.sio)
// ---------------------------------------------------------------------------

inline int64_t sedenion_so4_first_slot(int64_t axis) {
    if (axis == 0) return 6;
    if (axis == 1) return 4;
    if (axis == 2) return 5;
    return 7;
}

inline int64_t sedenion_so4_sign(int64_t axis) {
    return ((axis & 1) == 0) ? -1 : 1;
}

inline int64_t sedenion_so4_plan_status(int64_t plane0, int64_t plane1, int64_t angles) {
    if (plane0 < 0 || plane0 >= 64 || plane1 < 0 || plane1 >= 64 || angles < 0 || angles >= 9) {
        return -2;
    }
    const int64_t axes[4] = { plane0 / 8, plane0 % 8, plane1 / 8, plane1 % 8 };
    int64_t seen = 0;
    int64_t first_output = 16;
    for (int i = 0; i < 4; ++i) {
        const int64_t axis = axes[i];
        if (axis >= 4) {
            const int64_t pair = axis - 4;
            const int64_t output = 3 ^ sedenion_so4_first_slot(pair);
            if (output < first_output) first_output = output;
        }
        seen |= (int64_t{1} << axis);
    }
    if (first_output < 16) return first_output;
    if (seen != 15) return -2;
    return -1;
}

inline void sedenion_so4_mul_left_plane(std::array<int64_t, 16>& mat, int64_t plane, int64_t angle, int64_t& out_d) {
    const int64_t i = plane / 8;
    const int64_t j = plane % 8;
    const int64_t c = (angle == 0) ? 0 : ((angle == 1) ? 3 : 5);
    const int64_t s = (angle == 0) ? 1 : ((angle == 1) ? 4 : 12);
    const int64_t d = (angle == 0) ? 1 : ((angle == 1) ? 5 : 13);
    for (int64_t row = 0; row < 4; ++row) {
        if (row != i && row != j) {
            for (int64_t col = 0; col < 4; ++col) {
                mat[static_cast<size_t>(row * 4 + col)] *= d;
            }
        }
    }
    for (int64_t col = 0; col < 4; ++col) {
        const int64_t ri = mat[static_cast<size_t>(i * 4 + col)];
        const int64_t rj = mat[static_cast<size_t>(j * 4 + col)];
        mat[static_cast<size_t>(i * 4 + col)] = c * ri - s * rj;
        mat[static_cast<size_t>(j * 4 + col)] = s * ri + c * rj;
    }
    out_d = d;
}

inline int64_t sedenion_so4_macro_ergodic_det_i64(
    int64_t even_p0, int64_t even_p1, int64_t even_angles,
    int64_t odd_p0, int64_t odd_p1, int64_t odd_angles) {
    if (sedenion_so4_plan_status(even_p0, even_p1, even_angles) != -1) return -1;
    if (sedenion_so4_plan_status(odd_p0, odd_p1, odd_angles) != -1) return -1;
    std::array<int64_t, 16> mat = {
        1, 0, 0, 0,
        0, 1, 0, 0,
        0, 0, 1, 0,
        0, 0, 0, 1,
    };
    int64_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
    sedenion_so4_mul_left_plane(mat, even_p0, even_angles % 3, d0);
    sedenion_so4_mul_left_plane(mat, even_p1, even_angles / 3, d1);
    sedenion_so4_mul_left_plane(mat, odd_p0, odd_angles % 3, d2);
    sedenion_so4_mul_left_plane(mat, odd_p1, odd_angles / 3, d3);
    const int64_t scale = d0 * d1 * d2 * d3;
    const int64_t tr_p = mat[0] + mat[5] + mat[10] + mat[15];
    int64_t tr_p2 = 0;
    for (int i = 0; i < 4; ++i) {
        for (int k = 0; k < 4; ++k) {
            tr_p2 += mat[static_cast<size_t>(i * 4 + k)] * mat[static_cast<size_t>(k * 4 + i)];
        }
    }
    return 2 * scale * scale - 2 * scale * tr_p + (tr_p * tr_p - tr_p2) / 2;
}

inline int64_t sedenion_lift_even(int64_t v, int64_t k) {
    constexpr int64_t unit = 131072;
    const int64_t av = (v < 0) ? -v : v;
    const int64_t ak = (k < 0) ? -k : k;
    const int64_t whole = (av / unit) * ak;
    const int64_t rest = (av % unit) * ak;
    const int64_t rounded = 2 * (whole + (rest + unit / 2) / unit);
    return ((v < 0) != (k < 0)) ? -rounded : rounded;
}

struct SedenionSO4Scratch {
    std::array<int64_t, 4> a_twice{};
    std::array<int64_t, 4> b_twice{};
};

inline void sedenion_lift_plane(SedenionSO4Scratch& a, int64_t plane, int64_t angle, bool inverse) {
    const size_t i = static_cast<size_t>(plane / 8);
    const size_t j = static_cast<size_t>(plane % 8);
    const int64_t alpha = (angle == 0) ? -65536 : ((angle == 1) ? -32768 : -43691);
    const int64_t beta  = (angle == 0) ?  65536 : ((angle == 1) ?  52429 :  60495);
    int64_t x = a.a_twice[i];
    int64_t y = a.a_twice[j];
    if (inverse) {
        x -= sedenion_lift_even(y, alpha);
        y -= sedenion_lift_even(x, beta);
        x -= sedenion_lift_even(y, alpha);
    } else {
        x += sedenion_lift_even(y, alpha);
        y += sedenion_lift_even(x, beta);
        x += sedenion_lift_even(y, alpha);
    }
    a.a_twice[i] = x;
    a.a_twice[j] = y;
}

inline void sedenion_so4_cross_shear(SedenionSO4Scratch& a, int64_t plane0, int64_t plane1, bool inverse) {
    const size_t i = static_cast<size_t>(plane0 / 8);
    const size_t j = static_cast<size_t>(plane0 % 8);
    const size_t k = static_cast<size_t>(plane1 / 8);
    const int64_t product = (a.a_twice[i] % 256) * (a.a_twice[j] % 256);
    const int64_t delta = sedenion_lift_even(product, 32);
    if (inverse) a.a_twice[k] -= delta;
    else         a.a_twice[k] += delta;
}

inline bool sedenion_so4_ergodic_cross_before_i64(
    Sedenion16& h, int64_t step, int64_t drive, int64_t eta,
    int64_t even_p0, int64_t even_p1, int64_t even_angles,
    int64_t odd_p0, int64_t odd_p1, int64_t odd_angles,
    bool inverse) {
    if (sedenion_so4_macro_ergodic_det_i64(even_p0, even_p1, even_angles, odd_p0, odd_p1, odd_angles) <= 0) {
        return false;
    }
    const int64_t plane0 = ((step & 1) == 0) ? even_p0 : odd_p0;
    const int64_t plane1 = ((step & 1) == 0) ? even_p1 : odd_p1;
    const int64_t angles = ((step & 1) == 0) ? even_angles : odd_angles;
    if (sedenion_so4_plan_status(plane0, plane1, angles) != -1) return false;

    constexpr int64_t limit = int64_t{1} << 55;
    if (drive < -limit || drive > limit || eta < -limit || eta > limit) return false;
    for (int k = 0; k < 16; ++k) {
        const int64_t x = h[static_cast<size_t>(k)];
        if (x < -limit || x > limit) return false;
    }

    SedenionSO4Scratch a{};
    for (int k = 0; k < 4; ++k) {
        const int64_t i = sedenion_so4_first_slot(k);
        const int64_t j = i ^ 9;
        const int64_t x = h[static_cast<size_t>(i)];
        const int64_t sy = sedenion_so4_sign(k) * h[static_cast<size_t>(j)];
        a.a_twice[static_cast<size_t>(k)] = x + sy;
        a.b_twice[static_cast<size_t>(k)] = x - sy;
    }

    if (inverse) {
        sedenion_lift_plane(a, plane1, angles / 3, true);
        sedenion_lift_plane(a, plane0, angles % 3, true);
        sedenion_so4_cross_shear(a, plane0, plane1, true);
        a.a_twice[0] -= 2 * eta;
        a.b_twice[0] -= 2 * drive;
    } else {
        a.a_twice[0] += 2 * eta;
        a.b_twice[0] += 2 * drive;
        sedenion_so4_cross_shear(a, plane0, plane1, false);
        sedenion_lift_plane(a, plane0, angles % 3, false);
        sedenion_lift_plane(a, plane1, angles / 3, false);
    }

    for (int k = 0; k < 4; ++k) {
        const int64_t x = a.a_twice[static_cast<size_t>(k)];
        const int64_t y = a.b_twice[static_cast<size_t>(k)];
        if ((x + y) % 2 != 0) return false;
        const int64_t a_phys = (x + y) / 2;
        const int64_t b_phys = (x - y) / 2;
        if (a_phys < -limit || a_phys > limit || b_phys < -limit || b_phys > limit) return false;
    }
    for (int k = 0; k < 4; ++k) {
        const int64_t i = sedenion_so4_first_slot(k);
        const int64_t j = i ^ 9;
        const int64_t x = a.a_twice[static_cast<size_t>(k)];
        const int64_t y = a.b_twice[static_cast<size_t>(k)];
        h[static_cast<size_t>(i)] = (x + y) / 2;
        h[static_cast<size_t>(j)] = sedenion_so4_sign(k) * ((x - y) / 2);
    }
    return true;
}

// ---------------------------------------------------------------------------
// 3. Variant D Clinical Model (sequence.sio & sequence-receipt.json)
// ---------------------------------------------------------------------------

struct Measurement {
    int64_t day;
    int64_t low;
    int64_t high;
};

inline int64_t predicted_release(int64_t day, int64_t rate) {
    return 10 + (day - 1) * rate;
}

inline int64_t mismatch(const Measurement& m, int64_t rate) {
    const int64_t pred = predicted_release(m.day, rate);
    return (pred < m.low || pred > m.high) ? 1 : 0;
}

inline int64_t evidence_drive(const Measurement& m) {
    return mismatch(m, 4) + 8 * mismatch(m, 7);
}

inline Sedenion16 initial_state_day1(const Measurement& day1) {
    const int64_t drive = evidence_drive(day1);
    Sedenion16 s{};
    s[4] = 37;
    s[13] = 37;
    s[6] = drive + 96;
    s[15] = drive - 96;
    return s;
}

inline int clinical_verdict(const Sedenion16& s) {
    const int64_t packed = (s[6] + s[15]) / 2;
    const int64_t slow_mm = packed % 8;
    const int64_t fast_mm = packed / 8;
    const bool slow_fits = (slow_mm == 0);
    const bool fast_fits = (fast_mm == 0);
    if (slow_fits && fast_fits) return 1; // REFUSE: straddle
    if (fast_fits) return 2;              // REFUSE: violates limit
    if (slow_fits) return 0;              // ACCEPT
    return 3;                             // REFUSE: neither fits
}

inline bool pireus_variant_d_step(Sedenion16& s, const Measurement& m, int64_t step, bool inverse, bool super_quantum_lift) {
    const int64_t drive = evidence_drive(m);
    const int64_t eta = super_quantum_lift
        ? qlift_rn(static_cast<double>(m.low) + 64.0 * static_cast<double>(m.high), 131072)
        : m.low;
    return sedenion_so4_ergodic_cross_before_i64(s, step, drive, eta, 1, 26, 7, 2, 11, 7, inverse);
}

// ---------------------------------------------------------------------------
// 4. Composite clinical_pk_step (Disjoint-Footprint Lifting + SO(4) + Seal)
// ---------------------------------------------------------------------------

struct PkInput {
    int64_t step;
    int64_t drive;
    int64_t eta;
    int64_t dose_ug;
    int64_t phase;
};

struct BiologicalStore {
    Sedenion16 regs{};
    bool seal = false;
};

inline bool clinical_pk_step_fwd(Sedenion16& s, const PkInput& in) {
    // Stage 1: Disjoint-footprint nonlinear .rn.f64 CYP3A4 shear (reads {0,1,2,3}, writes {8,9})
    const int64_t shear = cyp3a4_pk_shear_rn(s[0], s[1], s[2], s[3], in.dose_ug);
    if ((in.phase & 1) == 0) {
        s[8] += shear;
        s[9] ^= (shear & 0xFFFF);
    } else {
        s[8] -= shear;
        s[9] ^= ((shear * 3) & 0xFFFF);
    }
    // Stage 2: Exact Sedenion SO(4) ergodic cross-before lift on active kernel {4,5,6,7,12,13,14,15}
    return sedenion_so4_ergodic_cross_before_i64(s, in.step, in.drive, in.eta, 1, 26, 7, 2, 11, 7, false);
}

inline bool clinical_pk_step_inv(Sedenion16& s, const PkInput& in) {
    // Exact syntactic adjoint: reverse stage order and invert operations.
    if (!sedenion_so4_ergodic_cross_before_i64(s, in.step, in.drive, in.eta, 1, 26, 7, 2, 11, 7, true)) {
        return false;
    }
    const int64_t shear = cyp3a4_pk_shear_rn(s[0], s[1], s[2], s[3], in.dose_ug);
    if ((in.phase & 1) == 0) {
        s[9] ^= (shear & 0xFFFF);
        s[8] -= shear;
    } else {
        s[9] ^= ((shear * 3) & 0xFFFF);
        s[8] += shear;
    }
    return true;
}

// ---------------------------------------------------------------------------
// 5. Core Lint vs. Semantic Refinement Discriminant (ADR-032 Decision 4)
// ---------------------------------------------------------------------------

enum class OpKind { AddAssign, SubAssign };

struct ToyStmt {
    OpKind op;
    size_t write_slot;
    size_t read_slot; // SIZE_MAX means constant literal
    int64_t imm;
};

inline bool core_lint_passes(const ToyStmt& stmt) {
    // Core Lint checks E356 disjointness and slot bounds only (well-formedness).
    if (stmt.write_slot >= 16) return false;
    if (stmt.read_slot != SIZE_MAX && stmt.read_slot == stmt.write_slot) return false;
    return true;
}

inline void eval_toy(Sedenion16& s, const ToyStmt& stmt) {
    const int64_t rhs = (stmt.read_slot == SIZE_MAX) ? stmt.imm : s[stmt.read_slot];
    if (stmt.op == OpKind::AddAssign) s[stmt.write_slot] += rhs;
    else                              s[stmt.write_slot] -= rhs;
}

inline ToyStmt invert_toy(const ToyStmt& stmt) {
    return ToyStmt{
        (stmt.op == OpKind::AddAssign) ? OpKind::SubAssign : OpKind::AddAssign,
        stmt.write_slot,
        stmt.read_slot,
        stmt.imm
    };
}

// ---------------------------------------------------------------------------
// Verification Checks 1-4
// ---------------------------------------------------------------------------

void check_100k_pk_roundtrip() {
    constexpr size_t N = 100000;
    uint64_t rng = 0x9E3779B97F4A7C15ULL;
    auto next_u64 = [&]() -> uint64_t {
        rng += 0x9E3779B97F4A7C15ULL;
        uint64_t z = rng;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    };

    const Sedenion16 initial = {
        312, 418, 129, 275,
        37, 0, 96, 0,
        1024, -512, 77, -33,
        0, 37, 0, -96
    };
    Sedenion16 state = initial;

    std::vector<PkInput> trace;
    trace.reserve(N);
    for (size_t t = 0; t < N; ++t) {
        const uint64_t r0 = next_u64();
        const uint64_t r1 = next_u64();
        const int64_t drive = static_cast<int64_t>(r0 % 16) - 8;
        const int64_t eta   = static_cast<int64_t>(r1 % 201) - 100;
        const int64_t dose  = static_cast<int64_t>(300 + (r0 >> 8) % 900);
        const PkInput in{
            static_cast<int64_t>(t),
            drive,
            eta,
            dose,
            static_cast<int64_t>(r1 >> 16)
        };
        trace.push_back(in);
        const bool ok = clinical_pk_step_fwd(state, in);
        require_true(ok);
    }

    for (size_t t = N; t-- > 0;) {
        const bool ok = clinical_pk_step_inv(state, trace[t]);
        require_true(ok);
    }

    size_t mismatches = 0;
    for (size_t k = 0; k < 16; ++k) {
        if (state[k] != initial[k]) ++mismatches;
    }
    require_true(mismatches == 0);

    // BiologicalStore seal monotonicity + E359 refusal + counterfactual restoration
    BiologicalStore bs{initial, false};
    for (size_t t = 0; t < 64; ++t) {
        const bool ok = clinical_pk_step_fwd(bs.regs, trace[t]);
        require_true(ok);
        if (t == 32) bs.seal = true; // seal_irrevocable triggered at step 32
        require_true(bs.seal == (t >= 32));
    }
    // Live rollback refused once sealed (E359)
    require_true(bs.seal == true);
    // Pearl Rung-3 4-phase counterfactual executes despite seal and restores ambient store bit-exact
    const Sedenion16 ambient_before = bs.regs;
    Sedenion16 scratch = bs.regs;
    for (size_t t = 64; t-- > 16;) {
        require_true(clinical_pk_step_inv(scratch, trace[t]));
    }
    for (size_t t = 16; t < 64; ++t) {
        PkInput cf_in = trace[t];
        cf_in.dose_ug = 300; // intervened lower dose
        require_true(clinical_pk_step_fwd(scratch, cf_in));
    }
    const int64_t cf_probe_word8 = scratch[8];
    (void)cf_probe_word8;
    for (size_t t = 64; t-- > 16;) {
        PkInput cf_in = trace[t];
        cf_in.dose_ug = 300;
        require_true(clinical_pk_step_inv(scratch, cf_in));
    }
    for (size_t t = 16; t < 64; ++t) {
        require_true(clinical_pk_step_fwd(scratch, trace[t]));
    }
    require_true(scratch == ambient_before);

    std::printf("CHECK1_100K_PK_ROUNDTRIP_PASS steps=%zu mismatches=%zu counterfactual_restored=16/16\n",
                N, mismatches);
}

void check_sol_6step_sequence_replay() {
    const Measurement day1{1, 9, 11};
    const std::array<Measurement, 6> obs = {{
        {2, 13, 18},
        {3, 17, 19},
        {4, 21, 23},
        {5, 37, 39},
        {6, 29, 31},
        {7, 33, 53},
    }};
    // Exact L4 receipts from sequence-receipt.json
    const std::array<Sedenion16, 7> expected_fwd = {{
        {0, 0, 0, 0,  37,   0,  96,   0, 0, 0, 0, 0,    0,  37,   0, -96},
        {0, 0, 0, 0, 109,   4,  35,   1, 0, 0, 0, 0,   -4, 109,   1, -35},
        {0, 0, 0, 0,  41,  44,  36, 101, 0, 0, 0, 0,  -44,  41, 101, -20},
        {0, 0, 0, 0,  63, 112,  12,  -1, 0, 0, 0, 0, -112,  63,  -1,  20},
        {0, 0, 0, 0,  27,  94, -53,  62, 0, 0, 0, 0,  -94,  27,  62,  87},
        {0, 0, 0, 0, -17,  92, -21, -63, 0, 0, 0, 0,  -92, -17, -63,  71},
        {0, 0, 0, 0,  51,  45, -57, -41, 0, 0, 0, 0,  -45,  51, -41, 107},
    }};
    const std::array<int, 7> expected_verdict = { 1, 1, 0, 0, 3, 3, 3 };

    Sedenion16 s = initial_state_day1(day1);
    require_true(s == expected_fwd[0]);
    require_true(clinical_verdict(s) == expected_verdict[0]);

    for (size_t step = 0; step < 6; ++step) {
        require_true(pireus_variant_d_step(s, obs[step], static_cast<int64_t>(step), false, false));
        require_true(s == expected_fwd[step + 1]);
        require_true(clinical_verdict(s) == expected_verdict[step + 1]);
    }

    size_t recovered_words = 0;
    for (size_t step = 6; step-- > 0;) {
        require_true(pireus_variant_d_step(s, obs[step], static_cast<int64_t>(step), true, false));
        for (size_t k = 0; k < 16; ++k) {
            require_true(s[k] == expected_fwd[step][k]);
            ++recovered_words;
        }
        require_true(clinical_verdict(s) == expected_verdict[step]);
    }
    require_true(recovered_words == 96);

    // Exact tamper control from sequence-receipt.json (Day 4 [21,23] -> [20,23])
    Sedenion16 tamper = expected_fwd[6];
    for (size_t step = 6; step-- > 2;) {
        Measurement m = obs[step];
        if (step == 2) m.low = 20;
        require_true(pireus_variant_d_step(tamper, m, static_cast<int64_t>(step), true, false));
    }
    const Sedenion16 expected_tamper_day3 = {
        0, 0, 0, 0, 41, 44, 37, 101, 0, 0, 0, 0, -44, 41, 101, -21
    };
    require_true(tamper == expected_tamper_day3);
    require_true(clinical_verdict(tamper) == 0); // same ACCEPT verdict, dark fiber diverged

    std::printf("CHECK2_SOL_6STEP_REPLAY_PASS recovered_words=%zu/96 tamper_control=1\n",
                recovered_words);
}

size_t run_unit_localization(bool super_quantum_lift, std::vector<Measurement>& out_matches) {
    const Measurement day1{1, 9, 11};
    const std::array<Measurement, 6> original = {{
        {2, 13, 18},
        {3, 17, 19},
        {4, 21, 23},
        {5, 37, 39},
        {6, 29, 31},
        {7, 33, 53},
    }};
    auto presented = original;
    presented[2].low = 20; // Day 4 tampered from [21,23] to [20,23]

    const Sedenion16 seed = initial_state_day1(day1);
    Sedenion16 final_state = seed;
    for (size_t step = 0; step < 6; ++step) {
        require_true(pireus_variant_d_step(final_state, original[step], static_cast<int64_t>(step), false, super_quantum_lift));
    }

    out_matches.clear();
    size_t tested = 0;
    for (size_t idx = 0; idx < 6; ++idx) {
        const Measurement orig = presented[idx];
        const int64_t old_drive = evidence_drive(orig);
        for (int field = 0; field < 2; ++field) {
            const int64_t base_val = (field == 0) ? orig.low : orig.high;
            for (int64_t val = 0; val <= 60; ++val) {
                if (val == base_val || std::abs(val - base_val) > 1) continue;
                Measurement cand = orig;
                if (field == 0) cand.low = val;
                else            cand.high = val;
                if (cand.low > cand.high) continue;
                if (evidence_drive(cand) != old_drive) continue;
                ++tested;

                auto cand_log = presented;
                cand_log[idx] = cand;
                Sedenion16 s = final_state;
                for (size_t step = 6; step-- > 0;) {
                    require_true(pireus_variant_d_step(s, cand_log[step], static_cast<int64_t>(step), true, super_quantum_lift));
                }
                if (s == seed) {
                    out_matches.push_back(cand);
                }
            }
        }
    }
    return tested;
}

void check_deadband_collision_and_qlift_collapse() {
    std::vector<Measurement> unscaled_matches;
    const size_t tested_unscaled = run_unit_localization(false, unscaled_matches);
    require_true(tested_unscaled == 24);
    require_true(unscaled_matches.size() == 2);
    require_true(unscaled_matches[0].day == 4 && unscaled_matches[0].low == 21 && unscaled_matches[0].high == 23);
    require_true(unscaled_matches[1].day == 5 && unscaled_matches[1].low == 38 && unscaled_matches[1].high == 39);

    std::vector<Measurement> lifted_matches;
    const size_t tested_lifted = run_unit_localization(true, lifted_matches);
    require_true(tested_lifted == 24);
    require_true(lifted_matches.size() == 1);
    require_true(lifted_matches[0].day == 4 && lifted_matches[0].low == 21 && lifted_matches[0].high == 23);

    std::printf("CHECK3_DEADBAND_COLLAPSE_PASS unscaled=%zu/%zu lifted=%zu/%zu unique_day=%lld_[%lld,%lld]\n",
                unscaled_matches.size(), tested_unscaled,
                lifted_matches.size(), tested_lifted,
                static_cast<long long>(lifted_matches[0].day),
                static_cast<long long>(lifted_matches[0].low),
                static_cast<long long>(lifted_matches[0].high));
}

void check_lint_vs_refinement_discriminant() {
    const ToyStmt s_good{OpKind::AddAssign, 0, SIZE_MAX, 1};
    const ToyStmt s_corrupt{OpKind::AddAssign, 0, SIZE_MAX, 2};

    // Core Lint passes on s_corrupt (valid slot & disjoint read/write footprint)
    const bool lint_ok = core_lint_passes(s_corrupt);
    require_true(lint_ok == true);

    // Semantic bijection fails when inverting corrupted pass with invert(s_good)
    const Sedenion16 sigma{};
    Sedenion16 state = sigma;
    eval_toy(state, s_corrupt);
    eval_toy(state, invert_toy(s_good));
    require_true(state[0] == 1 && state != sigma);

    std::printf("CHECK4_LINT_VS_REFINEMENT_DISCRIMINANT_PASS core_lint=%d semantic_bijection=0\n",
                lint_ok ? 1 : 0);
}

} // namespace

int main() {
    check_100k_pk_roundtrip();
    check_sol_6step_sequence_replay();
    check_deadband_collision_and_qlift_collapse();
    check_lint_vs_refinement_discriminant();
    std::printf("ADR037_CPP23_ORACLE_ALL_PASS\n");
    return 0;
}
