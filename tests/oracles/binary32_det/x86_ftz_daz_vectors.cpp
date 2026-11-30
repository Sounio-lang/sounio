// tests/oracles/binary32_det/x86_ftz_daz_vectors.cpp
//
// Silicon witness for formal/lean4/det/Det/Binary32.lean.
//
// Generates adversarial binary32 operand vectors and records what this x86
// core computes for addss / subss / mulss / vfmadd231ss with MXCSR FTZ and DAZ
// set and RNE rounding. Each output line is
//
//     <op> <a> <b> <c> <hw>        (hex, 8 digits; c = 00000000 unless fma)
//
// The Lean model (Det.Binary32Check) reads the file and compares bit for bit.
// This program contains no float model of its own: the reference is the
// silicon. It is the independent twin required by the diversity rule.
//
// PREDICTION (written before the first run, 2026-11-30)
//   Model behind it: x86 SSE/FMA3 implements IEEE-754 binary32 RNE exactly;
//   with MXCSR.DAZ inputs that are subnormal read as signed zero; with
//   MXCSR.FTZ (underflow masked) a tiny result becomes a signed zero; tininess
//   is detected AFTER rounding (SoftFloat's 8086-SSE specialization uses
//   afterRounding; ARM VFP uses beforeRounding); a generated NaN is the x86
//   "indefinite" 0xFFC00000 and an input NaN propagates quieted.
//   P1  Tininess.afterRounding: 0 mismatches on every non-NaN result.
//   P2  Tininess.beforeRounding: > 0 mismatches, all in the underflow-boundary
//       class (exact value in [2^-126 (1 - 2^-25), 2^-126)), none elsewhere.
//   P3  NaN class (NaN vs non-NaN): 0 mismatches in both modes.
//   P4  NaN payload: > 0 differences (x86 0xFFC00000 / propagated payloads vs
//       the contract's canonical 0x7FC00000); this is the documented
//       canonicalization step of the contract, not a model defect.
//
// Build: c++ -std=c++23 -O2 -mfma -o x86_ftz_daz_vectors x86_ftz_daz_vectors.cpp
// Run:   ./x86_ftz_daz_vectors <count-per-class> <seed> > vectors.txt

#include <immintrin.h>

#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

struct SplitMix64 {
    std::uint64_t s;
    std::uint64_t next() {
        std::uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    std::uint32_t u32() { return static_cast<std::uint32_t>(next() >> 32); }
    std::uint32_t below(std::uint32_t n) { return static_cast<std::uint32_t>(next() % n); }
};

std::uint32_t make(std::uint32_t s, std::uint32_t e, std::uint32_t m) {
    return (s << 31) | ((e & 0xFFu) << 23) | (m & 0x7FFFFFu);
}

// The operations run through intrinsics on registers loaded from memory, so the
// compiler cannot fold them at build time.
std::uint32_t hw_add(std::uint32_t a, std::uint32_t b) {
    __m128 x = _mm_set_ss(std::bit_cast<float>(a));
    __m128 y = _mm_set_ss(std::bit_cast<float>(b));
    return std::bit_cast<std::uint32_t>(_mm_cvtss_f32(_mm_add_ss(x, y)));
}
std::uint32_t hw_sub(std::uint32_t a, std::uint32_t b) {
    __m128 x = _mm_set_ss(std::bit_cast<float>(a));
    __m128 y = _mm_set_ss(std::bit_cast<float>(b));
    return std::bit_cast<std::uint32_t>(_mm_cvtss_f32(_mm_sub_ss(x, y)));
}
std::uint32_t hw_mul(std::uint32_t a, std::uint32_t b) {
    __m128 x = _mm_set_ss(std::bit_cast<float>(a));
    __m128 y = _mm_set_ss(std::bit_cast<float>(b));
    return std::bit_cast<std::uint32_t>(_mm_cvtss_f32(_mm_mul_ss(x, y)));
}
std::uint32_t hw_fma(std::uint32_t a, std::uint32_t b, std::uint32_t c) {
    __m128 x = _mm_set_ss(std::bit_cast<float>(a));
    __m128 y = _mm_set_ss(std::bit_cast<float>(b));
    __m128 z = _mm_set_ss(std::bit_cast<float>(c));
    return std::bit_cast<std::uint32_t>(_mm_cvtss_f32(_mm_fmadd_ss(x, y, z)));
}

void emit(const char* op, std::uint32_t a, std::uint32_t b, std::uint32_t c, std::uint32_t r) {
    std::printf("%s %08x %08x %08x %08x\n", op, a, b, c, r);
}

void emit2(std::uint32_t a, std::uint32_t b) {
    emit("add", a, b, 0, hw_add(a, b));
    emit("sub", a, b, 0, hw_sub(a, b));
    emit("mul", a, b, 0, hw_mul(a, b));
}

// Special and boundary patterns.
std::vector<std::uint32_t> specials() {
    std::vector<std::uint32_t> v;
    for (std::uint32_t s = 0; s < 2; ++s) {
        for (std::uint32_t pat : {
                 make(0, 0, 0), make(0, 0, 1), make(0, 0, 0x7FFFFF), make(0, 0, 0x400000),
                 make(0, 1, 0), make(0, 1, 1), make(0, 1, 0x7FFFFF), make(0, 2, 0),
                 make(0, 126, 0), make(0, 126, 0x7FFFFF), make(0, 127, 0), make(0, 127, 1),
                 make(0, 127, 0x7FFFFF), make(0, 128, 0), make(0, 103, 0), make(0, 104, 0),
                 make(0, 150, 0), make(0, 151, 0), make(0, 253, 0x7FFFFF), make(0, 254, 0),
                 make(0, 254, 0x7FFFFF), make(0, 255, 0), make(0, 255, 1), make(0, 255, 0x400000),
                 make(0, 255, 0x7FFFFF), make(0, 63, 0), make(0, 64, 0x7FFFFF), make(0, 190, 0)}) {
            v.push_back(pat | (s << 31));
        }
    }
    return v;
}

std::uint32_t rand_normal(SplitMix64& g, std::uint32_t e) {
    return make(g.below(2), e, g.u32());
}

}  // namespace

int main(int argc, char** argv) {
    const std::uint32_t n = argc > 1 ? static_cast<std::uint32_t>(std::strtoul(argv[1], nullptr, 10)) : 100000;
    SplitMix64 g{argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 20261130ull};

    // MXCSR: FTZ (bit 15) | DAZ (bit 6), all exceptions masked, RC = nearest.
    _mm_setcsr((_mm_getcsr() & ~0x6000u) | 0x8040u | 0x1F80u);

    const auto sp = specials();
    // Class S: every pair and a dense triple slice of the special patterns.
    for (auto a : sp) for (auto b : sp) emit2(a, b);
    for (auto a : sp) for (auto b : sp) for (std::size_t k = 0; k < sp.size(); k += 3)
        emit("fma", a, b, sp[k], hw_fma(a, b, sp[k]));

    for (std::uint32_t i = 0; i < n; ++i) {
        // Class U: uniform bit patterns.
        {
            auto a = g.u32(), b = g.u32(), c = g.u32();
            emit2(a, b);
            emit("fma", a, b, c, hw_fma(a, b, c));
        }
        // Class T: ties and near-ties in add/sub (exponent gap 23..26).
        {
            auto ea = 2 + g.below(250);
            auto gap = 23 + g.below(4);
            auto eb = ea > gap ? ea - gap : 1;
            auto a = rand_normal(g, ea);
            auto b = make(g.below(2), eb, g.below(4) == 0 ? 0 : g.u32());
            emit2(a, b);
        }
        // Class C: cancellation (same exponent or adjacent, opposite sign).
        {
            auto ea = 1 + g.below(254);
            auto a = rand_normal(g, ea);
            auto b = make((a >> 31) ^ 1u, ea - (ea > 1 ? g.below(2) : 0), (a & 0x7FFFFF) ^ (g.u32() & 0xFF));
            emit2(a, b);
        }
        // Class B: product exponent at the underflow boundary.
        {
            auto ea = 1 + g.below(126);
            // biased(a*b) ~ ea + eb - 127 ; target 0..2
            std::int32_t target = static_cast<std::int32_t>(g.below(4)) - 1;
            std::int32_t eb = target + 127 - static_cast<std::int32_t>(ea);
            if (eb < 1) eb = 1;
            if (eb > 254) eb = 254;
            auto a = rand_normal(g, ea);
            auto b = make(g.below(2), static_cast<std::uint32_t>(eb), g.below(3) == 0 ? 0x7FFFFF : g.u32());
            emit("mul", a, b, 0, hw_mul(a, b));
            auto c = make(g.below(2), 1 + g.below(3), g.u32());
            emit("fma", a, b, c, hw_fma(a, b, c));
        }
        // Class R: exact product in [2^-126 (1 - 2^-24), 2^-126) or just past it.
        // a = (1 + k u) 2^-126, b = 1 - (k + j) u, u = 2^-23: a b = (1 - k(k+j) u^2 - j u) 2^-126.
        {
            std::uint32_t k = 1 + g.below(1u << 11);
            std::uint32_t j = g.below(3);
            auto a = make(g.below(2), 1, k);
            auto b = make(g.below(2), 126, 0x800000u - 2u * (k + j));
            emit("mul", a, b, 0, hw_mul(a, b));
            auto c = make(g.below(2), 0, g.below(2) ? 0u : 1u + g.below(8));  // zero or DAZ subnormal
            emit("fma", a, b, c, hw_fma(a, b, c));
        }
        // Class O: overflow boundary.
        {
            auto ea = 128 + g.below(127);
            auto a = rand_normal(g, ea);
            auto b = rand_normal(g, 254 + 127 - ea - g.below(2));
            emit("mul", a, b, 0, hw_mul(a, b));
            auto m = make(0, 254, 0x7FFFFF - g.below(4));
            auto h = make(0, 230 + g.below(3), g.u32());
            emit2(m, h);
        }
        // Class F: fma catastrophic cancellation c ~ -(a*b), exposes double rounding.
        {
            auto ea = 64 + g.below(128);
            auto eb = 64 + g.below(128);
            auto a = rand_normal(g, ea), b = rand_normal(g, eb);
            auto p = hw_mul(a, b);
            auto c = (p ^ 0x80000000u) ^ (g.below(2) ? 0u : (g.u32() & 0x3u));
            emit("fma", a, b, c, hw_fma(a, b, c));
        }
    }
    return 0;
}
