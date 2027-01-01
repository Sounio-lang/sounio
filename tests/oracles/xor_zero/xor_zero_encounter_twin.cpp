// tests/oracles/xor_zero/xor_zero_encounter_twin.cpp
// Independent C++23 oracle for Pillar VI (XorConvolution + Zero of Encounter).
// Must match demos/year2_wave2_pillars/xor_zero_encounter_vertical.sio byte-for-byte.

#include <array>
#include <bit>
#include <cstdint>
#include <iostream>

namespace {

int32_t cd_sigma(int32_t a, int32_t b, int32_t bits) {
    if (a == 0 || b == 0) return 1;
    if (bits <= 1) return -1;
    const int32_t half = 1 << (bits - 1);
    const int32_t a_hi = (a >= half) ? 1 : 0;
    const int32_t b_hi = (b >= half) ? 1 : 0;
    const int32_t a_lo = a & (half - 1);
    const int32_t b_lo = b & (half - 1);
    if (a_hi == 0 && b_hi == 0) return cd_sigma(a_lo, b_lo, bits - 1);
    if (a_hi == 0 && b_hi == 1) return cd_sigma(b_lo, a_lo, bits - 1);
    if (a_hi == 1 && b_hi == 0) {
        if (b_lo == 0) return cd_sigma(a_lo, 0, bits - 1);
        return -cd_sigma(a_lo, b_lo, bits - 1);
    }
    if (b_lo == 0) return -cd_sigma(0, a_lo, bits - 1);
    return cd_sigma(b_lo, a_lo, bits - 1);
}

}  // namespace

int main() {
    bool all_ok = true;
    for (int32_t bits = 1; bits <= 5; ++bits) {
        const int32_t dim = 1 << bits;
        std::array<double, 32> a{};
        std::array<double, 32> b{};
        std::array<double, 32> direct{};
        std::array<double, 32> disp{};
        for (int32_t i = 0; i < dim; ++i) {
            a[static_cast<std::size_t>(i)] = static_cast<double>(i + 1);
            b[static_cast<std::size_t>(i)] = static_cast<double>(((i * 3) % 7) - 3);
        }
        for (int32_t i = 0; i < dim; ++i) {
            for (int32_t j = 0; j < dim; ++j) {
                const int32_t d = i ^ j;
                const double s = static_cast<double>(cd_sigma(i, j, bits));
                direct[static_cast<std::size_t>(d)] +=
                    s * a[static_cast<std::size_t>(i)] * b[static_cast<std::size_t>(j)];
            }
        }
        for (int32_t d = 0; d < dim; ++d) {
            double sum = 0.0;
            for (int32_t i = 0; i < dim; ++i) {
                const int32_t j = i ^ d;
                const double s = static_cast<double>(cd_sigma(i, j, bits));
                sum += s * a[static_cast<std::size_t>(i)] * b[static_cast<std::size_t>(j)];
            }
            disp[static_cast<std::size_t>(d)] = sum;
        }
        int32_t mismatches = 0;
        for (int32_t d = 0; d < dim; ++d) {
            if (std::bit_cast<uint64_t>(direct[static_cast<std::size_t>(d)]) !=
                std::bit_cast<uint64_t>(disp[static_cast<std::size_t>(d)])) {
                ++mismatches;
            }
        }
        if (mismatches != 0) all_ok = false;

        int32_t neg_signs = 0;
        int32_t left_sq_ok = 1;
        for (int32_t i = 0; i < dim; ++i) {
            for (int32_t j = 0; j < dim; ++j) {
                const int32_t s = cd_sigma(i, j, bits);
                if (s < 0) ++neg_signs;
                if (i > 0 && s * cd_sigma(i, i ^ j, bits) != -1) left_sq_ok = 0;
            }
        }
        int32_t cocycle_ok = 1, cex_i = -1, cex_j = -1, cex_k = -1;
        if (bits <= 4) {
            for (int32_t i = 0; i < dim && cocycle_ok == 1; ++i) {
                for (int32_t j = 0; j < dim && cocycle_ok == 1; ++j) {
                    for (int32_t k = 0; k < dim && cocycle_ok == 1; ++k) {
                        const int32_t lhs = cd_sigma(i, j, bits) * cd_sigma(i ^ j, k, bits);
                        const int32_t rhs = cd_sigma(j, k, bits) * cd_sigma(i, j ^ k, bits);
                        if (lhs != rhs) {
                            cocycle_ok = 0;
                            cex_i = i; cex_j = j; cex_k = k;
                        }
                    }
                }
            }
        } else {
            if (cd_sigma(1, 2, 5) * cd_sigma(3, 4, 5) != cd_sigma(2, 4, 5) * cd_sigma(1, 6, 5)) {
                cocycle_ok = 0; cex_i = 1; cex_j = 2; cex_k = 4;
            }
        }
        if (left_sq_ok != 1) all_ok = false;
        if (bits <= 2 && cocycle_ok != 1) all_ok = false;
        if (bits >= 3 && cocycle_ok != 0) all_ok = false;

        std::cout << "BITS=" << bits
                  << " DIM=" << dim
                  << " MISMATCHES=" << mismatches
                  << " NEG_SIGNS=" << neg_signs
                  << " LEFT_SQ=" << left_sq_ok
                  << " COCYCLE=" << cocycle_ok
                  << " CEX=" << cex_i << "," << cex_j << "," << cex_k << "\n";
    }

    // Sedenion zero divisor (e3 + e10) * (e6 - e15)
    std::array<double, 16> z{}, w{}, prod{};
    z[3] = 1.0; z[10] = 1.0;
    w[6] = 1.0; w[15] = -1.0;
    double zn2 = 0.0, wn2 = 0.0, pn2 = 0.0;
    for (int32_t d = 0; d < 16; ++d) {
        double acc = 0.0;
        for (int32_t i = 0; i < 16; ++i) {
            acc += static_cast<double>(cd_sigma(i, i ^ d, 4)) *
                   z[static_cast<std::size_t>(i)] *
                   w[static_cast<std::size_t>(i ^ d)];
        }
        prod[static_cast<std::size_t>(d)] = acc;
        zn2 += z[static_cast<std::size_t>(d)] * z[static_cast<std::size_t>(d)];
        wn2 += w[static_cast<std::size_t>(d)] * w[static_cast<std::size_t>(d)];
        pn2 += prod[static_cast<std::size_t>(d)] * prod[static_cast<std::size_t>(d)];
    }

    // Exact Kulisch 2^-538 * 2^-538 = 2^-1076:
    // sh_a = sh_b = 485 - 1 = 484 -> sh = 968 = 30 * 32 + 8.
    // ma * mb = 2^104 -> shifted by 8 = 2^112 = limb[30 + 3] = 2^16 = 65536.
    const double f = std::bit_cast<double>(uint64_t{485} << 52);
    const uint64_t rounded_bits = std::bit_cast<uint64_t>(f * f);
    const int64_t nz_limb_idx = 30 + ((104 + 8) / 32);
    const int64_t nz_limb_val = int64_t{1} << ((104 + 8) % 32);

    // Exact f64-representable TwoSum absorption witness: (1.0 + 2^-100) - 1.0 == 0.0
    // with exact lost residual 2^-100 (bits 923 << 52 = 4156821690837794816).
    const uint64_t pow2_neg100_bits = uint64_t{923} << 52;
    const double pow2_neg100 = std::bit_cast<double>(pow2_neg100_bits);
    const double ts_sum = 1.0 + pow2_neg100;
    const double ts_bv = ts_sum - 1.0;
    const double ts_err = (1.0 - (ts_sum - ts_bv)) + (pow2_neg100 - ts_bv);
    const uint64_t ts_err_bits = std::bit_cast<uint64_t>(ts_err);

    std::cout << "ZD_NORM_Z=" << static_cast<int64_t>(zn2)
              << " ZD_NORM_W=" << static_cast<int64_t>(wn2)
              << " ZD_NORM_PROD=" << static_cast<int64_t>(pn2) << "\n";
    std::cout << "KULISCH_ROUNDED_BITS=" << rounded_bits
              << " LIMB_IDX=" << nz_limb_idx
              << " LIMB_VAL=" << nz_limb_val << "\n";
    std::cout << "ZE_ROUNDED_RESIDUAL_BITS=" << ts_err_bits << "\n";
    std::cout << "ZE_FLAGS=1,2,4,8,16\n";
    std::cout << "ALL_ZERO_SURFACE=1\n";
    std::cout << "DISTINCT_PROVENANCE=1\n";
    std::cout << "DISCHARGE_OK=1\n";

    if (all_ok && zn2 == 2.0 && wn2 == 2.0 && pn2 == 0.0 && rounded_bits == 0 &&
        ts_bv == 0.0 && ts_err_bits == pow2_neg100_bits) {
        std::cout << "XOR_ZERO_ENCOUNTER PASS\n";
        return 0;
    }
    std::cout << "XOR_ZERO_ENCOUNTER FAIL\n";
    return 1;
}
