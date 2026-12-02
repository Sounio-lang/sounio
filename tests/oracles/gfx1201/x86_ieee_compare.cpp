// tests/oracles/gfx1201/x86_ieee_compare.cpp
//
// Reference for the "ieee" (no-flush) run of kfd_dispatch: recompute every
// line's op on this x86 core with the default MXCSR (RNE, no FTZ, no DAZ) and
// compare with the GPU column bit for bit. It has no float model of its own.
//
// Input lines: "<op> <a> <b> <c> <gpu>" (hex). Output: per-op counts and every
// mismatch as "diff <op> <a> <b> <c> gpu=<g> x86=<x> class=<value|nanclass>".
// A NaN on both sides is a match for the value test; payload differences are
// counted separately ("nanpayload"), as in Det.Binary32Check.
// Exit 0 iff there is no value or NaN-class mismatch.
//
// Build: c++ -std=c++23 -O2 -mfma -o x86_ieee_compare x86_ieee_compare.cpp

#include <immintrin.h>

#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>

namespace {

std::uint32_t op2(const char* op, std::uint32_t a, std::uint32_t b, std::uint32_t c) {
    __m128 x = _mm_set_ss(std::bit_cast<float>(a));
    __m128 y = _mm_set_ss(std::bit_cast<float>(b));
    __m128 z = _mm_set_ss(std::bit_cast<float>(c));
    __m128 r;
    if (!std::strcmp(op, "add")) r = _mm_add_ss(x, y);
    else if (!std::strcmp(op, "sub")) r = _mm_sub_ss(x, y);
    else if (!std::strcmp(op, "mul")) r = _mm_mul_ss(x, y);
    else r = _mm_fmadd_ss(x, y, z);
    return std::bit_cast<std::uint32_t>(_mm_cvtss_f32(r));
}

bool is_nan(std::uint32_t v) { return (v & 0x7F800000u) == 0x7F800000u && (v & 0x7FFFFFu) != 0; }

struct Count { unsigned long n = 0, value = 0, nanclass = 0, nanpayload = 0; };

}  // namespace

bool is_sub(std::uint32_t v) { return (v & 0x7F800000u) == 0 && (v & 0x7FFFFFu) != 0; }

// --triple <vectors> <flush> <ieee>: three line-aligned files of the same inputs.
// (1) flush vs the x86 FTZ|DAZ column of <vectors> (x86 = IEEE tininess after
//     rounding): every non-NaN difference, classed "up" (GPU +-2^-126, x86 +-0),
//     "down" (GPU +-0, x86 +-2^-126) or "other".
// (2) rule D: for lines whose operands contain no subnormal, the flush result
//     equals the no-flush result with a subnormal replaced by a signed zero.
int triple(const char* vp, const char* fp, const char* ip) {
    std::FILE* v = std::fopen(vp, "r");
    std::FILE* f = std::fopen(fp, "r");
    std::FILE* i = std::fopen(ip, "r");
    if (!v || !f || !i) { std::fprintf(stderr, "x86_ieee_compare: cannot read triple inputs\n"); return 2; }
    char o1[8], o2[8], o3[8];
    unsigned a, b, c, x, a2, b2, c2, g, a3, b3, c3, e;
    unsigned long n = 0, up = 0, down = 0, other = 0, nanclass = 0, dn = 0, dbad = 0;
    while (std::fscanf(v, "%7s %x %x %x %x", o1, &a, &b, &c, &x) == 5) {
        if (std::fscanf(f, "%7s %x %x %x %x", o2, &a2, &b2, &c2, &g) != 5 ||
            std::fscanf(i, "%7s %x %x %x %x", o3, &a3, &b3, &c3, &e) != 5 ||
            std::strcmp(o1, o2) || std::strcmp(o1, o3) || a != a2 || a != a3 || b != b2 || b != b3 || c != c2 || c != c3) {
            std::fprintf(stderr, "x86_ieee_compare: triple inputs are not line-aligned at line %lu\n", n + 1);
            return 2;
        }
        ++n;
        if (is_nan(x) != is_nan(g)) { ++nanclass; std::printf("tdiff %s %08x %08x %08x gpu=%08x x86ftz=%08x class=nanclass\n", o1, a, b, c, g, x); }
        else if (!is_nan(x) && x != g) {
            const char* k = "other";
            if ((g & 0x7FFFFFFFu) == 0x00800000u && (x & 0x7FFFFFFFu) == 0) { k = "up"; ++up; }
            else if ((g & 0x7FFFFFFFu) == 0 && (x & 0x7FFFFFFFu) == 0x00800000u) { k = "down"; ++down; }
            else ++other;
            std::printf("tdiff %s %08x %08x %08x gpu=%08x x86ftz=%08x class=%s\n", o1, a, b, c, g, x, k);
        }
        const bool fmaop = !std::strcmp(o1, "fma");
        if (!is_sub(a) && !is_sub(b) && !(fmaop && is_sub(c))) {
            ++dn;
            const std::uint32_t want = is_sub(e) ? (e & 0x80000000u) : e;
            if (is_nan(want) != is_nan(g) || (!is_nan(want) && want != g)) {
                ++dbad;
                std::printf("ddiff %s %08x %08x %08x flush=%08x ieee=%08x\n", o1, a, b, c, g, e);
            }
        }
    }
    std::printf("triple: n=%lu vs_x86ftz up=%lu down=%lu other=%lu nanclass=%lu; ruleD n=%lu mismatches=%lu\n",
                n, up, down, other, nanclass, dn, dbad);
    return 0;
}

int main(int argc, char** argv) {
    if (argc == 5 && !std::strcmp(argv[1], "--triple")) return triple(argv[2], argv[3], argv[4]);
    std::FILE* in = argc > 1 ? std::fopen(argv[1], "r") : stdin;
    if (!in) { std::fprintf(stderr, "x86_ieee_compare: cannot read input\n"); return 2; }
    _mm_setcsr(0x1F80u);  // all exceptions masked, RNE, FTZ = DAZ = 0
    char op[8];
    unsigned a, b, c, g;
    std::map<std::string, Count> by;
    while (std::fscanf(in, "%7s %x %x %x %x", op, &a, &b, &c, &g) == 5) {
        if (std::strcmp(op, "add") && std::strcmp(op, "sub") && std::strcmp(op, "mul") && std::strcmp(op, "fma")) {
            std::fprintf(stderr, "x86_ieee_compare: unknown op %s\n", op);
            return 2;
        }
        const std::uint32_t x = op2(op, a, b, c);
        Count& k = by[op];
        ++k.n;
        if (is_nan(x) != is_nan(g)) {
            ++k.nanclass;
            std::printf("diff %s %08x %08x %08x gpu=%08x x86=%08x class=nanclass\n", op, a, b, c, g, x);
        } else if (is_nan(x)) {
            if (x != g) ++k.nanpayload;
        } else if (x != g) {
            ++k.value;
            std::printf("diff %s %08x %08x %08x gpu=%08x x86=%08x class=value\n", op, a, b, c, g, x);
        }
    }
    unsigned long bad = 0;
    for (auto& [o, k] : by) {
        std::printf("ieee %s n=%lu value=%lu nanclass=%lu nanpayload=%lu\n", o.c_str(), k.n, k.value, k.nanclass, k.nanpayload);
        bad += k.value + k.nanclass;
    }
    std::printf("summary ieee: mismatches=%lu\n", bad);
    return bad == 0 ? 0 : 1;
}
