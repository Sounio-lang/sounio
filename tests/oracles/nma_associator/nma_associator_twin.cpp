// tests/oracles/nma_associator/nma_associator_twin.cpp
// Independent C++23 oracle for Pillar XI (NMA Associator Benchmark).
// Must match tools/nma_associator/nma_associator_benchmark.sio byte-for-byte.

#include <array>
#include <cstdlib>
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

std::array<int64_t, 8> oct_mul(const std::array<int64_t, 8>& a, const std::array<int64_t, 8>& b) {
    std::array<int64_t, 8> out{};
    for (int32_t d = 0; d < 8; ++d) {
        int64_t acc = 0;
        for (int32_t i = 0; i < 8; ++i) {
            const int32_t j = i ^ d;
            acc += static_cast<int64_t>(cd_sigma(i, j, 3)) *
                   a[static_cast<std::size_t>(i)] * b[static_cast<std::size_t>(j)];
        }
        out[static_cast<std::size_t>(d)] = acc;
    }
    return out;
}

int64_t oct_assoc_norm_sq(const std::array<int64_t, 8>& a,
                          const std::array<int64_t, 8>& b,
                          const std::array<int64_t, 8>& c) {
    const auto ab_c = oct_mul(oct_mul(a, b), c);
    const auto a_bc = oct_mul(a, oct_mul(b, c));
    int64_t n2 = 0;
    for (std::size_t d = 0; d < 8; ++d) {
        const int64_t diff = ab_c[d] - a_bc[d];
        n2 += diff * diff;
    }
    return n2;
}

}  // namespace

int main() {
    int64_t fano_fail = 0, fano_ok = 0;
    for (int32_t i = 1; i < 8; ++i) {
        for (int32_t j = 1; j < 8; ++j) {
            for (int32_t k = 1; k < 8; ++k) {
                const int32_t sl = cd_sigma(i, j, 3) * cd_sigma(i ^ j, k, 3);
                const int32_t sr = cd_sigma(j, k, 3) * cd_sigma(i, j ^ k, 3);
                if (sl != sr) ++fano_fail; else ++fano_ok;
            }
        }
    }

    int64_t r0_b = 0, r0_a = 0, r1_b = 0, r1_a = 0, r2_b = 0, r2_a = 0, r3_sep = 0;
    for (int64_t t = 0; t < 16; ++t) {
        const int64_t w1 = 1 + (t % 5);
        const int64_t w2 = 2 + ((t * 3) % 5);
        const int64_t w3 = w1 + w2;

        std::array<int64_t, 8> a0{}, b0{}, c0{};
        a0[1] = w1; b0[2] = w2; c0[3] = w3;
        if (std::llabs(w1 + w2 - w3) > 0) ++r0_b;
        if (oct_assoc_norm_sq(a0, b0, c0) > 0) ++r0_a;

        const int64_t d_ac_bad = w3 - (1 + (t % 3));
        std::array<int64_t, 8> c1{};
        c1[3] = d_ac_bad;
        if (std::llabs(w1 + w2 - d_ac_bad) > 0) ++r1_b;
        if (oct_assoc_norm_sq(a0, b0, c1) > 0) ++r1_a;

        std::array<int64_t, 8> c2{};
        c2[4] = w3;
        if (std::llabs(w1 + w2 - w3) > 0) ++r2_b;
        if (oct_assoc_norm_sq(a0, b0, c2) > 0) ++r2_a;

        const int32_t t_a = static_cast<int32_t>(t % 7) + 1;
        const int32_t t_b = (t_a % 7) + 1;
        int32_t axis_c = 1;
        for (int32_t p = 1; p < 8; ++p) {
            if (p != t_a && p != t_b && p != (t_a ^ t_b)) { axis_c = p; break; }
        }
        std::array<int64_t, 8> x3{}, y3{}, z3{};
        x3[static_cast<std::size_t>(t_a)] = 1;
        y3[static_cast<std::size_t>(t_b)] = 1;
        z3[static_cast<std::size_t>(axis_c)] = 1;
        if (oct_assoc_norm_sq(x3, y3, z3) == 4) ++r3_sep;
    }

    const int64_t loses = (r1_b == 16 && r1_a == 0) ? 1 : 0;
    const int64_t detects = (r2_b == 0 && r2_a == 16) ? 1 : 0;

    std::cout << "FANO_NONASSOC_TRIPLES=" << fano_fail << "\n";
    std::cout << "FANO_ASSOC_TRIPLES=" << fano_ok << "\n";
    std::cout << "R0_BUCHER=" << r0_b << " R0_ASSOC=" << r0_a << "\n";
    std::cout << "R1_BUCHER=" << r1_b << " R1_ASSOC=" << r1_a << "\n";
    std::cout << "R2_BUCHER=" << r2_b << " R2_ASSOC=" << r2_a << "\n";
    std::cout << "R3_RUPTURE_SEPARATED=" << r3_sep << "\n";
    std::cout << "ASSOC_LOSES_HONESTLY=" << loses << "\n";
    std::cout << "ASSOC_DETECTS_DESIGN_PARENTHESIZATION=" << detects << "\n";
    if (fano_fail == 168 && fano_ok == 175 && r0_b == 0 && r0_a == 0 &&
        loses == 1 && detects == 1 && r3_sep == 16) {
        std::cout << "NMA_ASSOCIATOR PASS\n";
        return 0;
    }
    std::cout << "NMA_ASSOCIATOR FAIL\n";
    return 1;
}
