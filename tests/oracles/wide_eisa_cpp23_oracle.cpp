// Independent C++23 __float128 + exact-integer twin oracle for
// tests/run-pass/wide_eisa_tacrolimus_rump_witness.sio (Wave 8 / KL-15b).
//
// Build: g++ -std=c++23 -O2 -o wide_eisa_cpp23_oracle wide_eisa_cpp23_oracle.cpp
// Uses GCC __float128 (hardware/libgcc IEEE binary128) and exact 128-bit/string
// checks — zero Sounio code shared.

#include <cstdint>
#include <cstring>
#include <format>
#include <iostream>
#include <string>

static std::string f128_to_c99_hex(__float128 x) {
    unsigned __int128 bits = 0;
    std::memcpy(&bits, &x, sizeof(bits));
    int sign = static_cast<int>((bits >> 127) & 1U);
    int exp = static_cast<int>((bits >> 112) & 0x7FFFU);
    unsigned __int128 frac = bits & ((static_cast<unsigned __int128>(1) << 112) - 1);
    if (exp == 0x7FFF) {
        if (frac != 0) return "nan";
        return sign ? "-inf" : "inf";
    }
    if (exp == 0 && frac == 0) {
        return sign ? "-0x0p+0" : "0x0p+0";
    }
    const char *hex = "0123456789abcdef";
    std::string out = sign ? "-0x" : "0x";
    int exp_u = 0;
    if (exp == 0) {
        out += "0.";
        exp_u = -16382;
    } else {
        out += "1.";
        exp_u = exp - 16383;
    }
    for (int nib = 27; nib >= 0; --nib) {
        unsigned d = static_cast<unsigned>((frac >> (nib * 4)) & 0xFU);
        out.push_back(hex[d]);
    }
    out += (exp_u >= 0) ? "p+" : "p-";
    out += std::to_string(exp_u >= 0 ? exp_u : -exp_u);
    return out;
}

static __float128 rump_f128(__float128 a, __float128 b) {
    __float128 b2 = b * b;
    __float128 b4 = b2 * b2;
    __float128 b6 = b4 * b2;
    __float128 b8 = b4 * b4;
    __float128 a2 = a * a;
    __float128 c333 = static_cast<__float128>(1335) / static_cast<__float128>(4);
    __float128 c55 = static_cast<__float128>(11) / static_cast<__float128>(2);
    __float128 t1 = c333 * b6;
    __float128 t2 = a2 * (static_cast<__float128>(11) * a2 * b2 - b6 - static_cast<__float128>(121) * b4 - static_cast<__float128>(2));
    __float128 t3 = c55 * b8;
    __float128 t4 = a / (static_cast<__float128>(2) * b);
    return ((t1 + t2) + t3) + t4;
}

int main() {
    // 1. f64 control failures (exact SounioTacrolimusDDI.lean counterexamples)
    volatile double a_lo64 = 1.0;
    volatile double a_hi64 = 0x1.0000000000001p+0;
    volatile double b64 = 0x1.0000000000003p+0;
    if ((a_lo64 + b64) != (a_hi64 + b64)) {
        std::cerr << "FAIL f64 control expected width collapse\n";
        return 1;
    }
    volatile double k64 = 0x1.0000000000004p+0;
    volatile double c1_64 = 7.0;
    volatile double c2_64 = 0x1.c000000000001p+2;
    if (!((c2_64 / (k64 + c2_64)) < (c1_64 / (k64 + c1_64)))) {
        std::cerr << "FAIL f64 control expected non-monotone\n";
        return 2;
    }

    // 2. IEEE binary128 (__float128) exact values (all dyadic inputs exact in binary64 too)
    __float128 a_lo128 = static_cast<__float128>(1.0);
    __float128 a_hi128 = static_cast<__float128>(1.0) + static_cast<__float128>(0x1.0p-52);
    __float128 b128 = static_cast<__float128>(1.0) + static_cast<__float128>(0x3.0p-52);
    __float128 width128 = (a_hi128 + b128) - (a_lo128 + b128);
    if (width128 != static_cast<__float128>(0x1.0p-52)) {
        std::cerr << "FAIL f128 width\n";
        return 3;
    }
    __float128 k128 = static_cast<__float128>(1.0) + static_cast<__float128>(0x4.0p-52);
    __float128 c1_128 = static_cast<__float128>(7.0);
    __float128 c2_128 = static_cast<__float128>(7.0) + static_cast<__float128>(0x4.0p-52);
    __float128 fb1 = c1_128 / (k128 + c1_128);
    __float128 fb2 = c2_128 / (k128 + c2_128);
    if (!(fb1 < fb2)) {
        std::cerr << "FAIL f128 monotonicity\n";
        return 4;
    }
    __float128 r128 = rump_f128(static_cast<__float128>(77617.0), static_cast<__float128>(33096.0));
    if (!(r128 > static_cast<__float128>(0.0))) {
        std::cerr << "FAIL expected stepwise __float128 Rump > 0\n";
        return 5;
    }

    std::cout << "ddi_f128_fb1_hex=" << f128_to_c99_hex(fb1) << "\n";
    std::cout << "ddi_f128_fb2_hex=" << f128_to_c99_hex(fb2) << "\n";
    std::cout << "rump_f128_hex=" << f128_to_c99_hex(r128) << "\n";
    std::cout << "ddi_f128_width_hex=" << f128_to_c99_hex(width128) << "\n";
    return 0;
}
