// tests/oracles/gfx1201/x86_ieee_compare.cpp
//
// Reference for the "ieee" (no-flush) run of kfd_dispatch: recompute every
// line's op on this x86 core with the default MXCSR (RNE, no FTZ, no DAZ) and
// compare with the GPU column bit for bit. It has no float model of its own.
//
// Input lines: "<op> <a> <b> <c> <gpu>" (hex, 8 digits). Output: per-op counts
// and every mismatch as "diff <op> <a> <b> <c> gpu=<g> x86=<x> class=<value|nanclass>".
// A NaN on both sides is a match for the value test; payload differences are
// counted separately ("nanpayload"), as in Det.Binary32Check.
// Exit 0 iff there is no value or NaN-class mismatch; exit 2 on a malformed or
// truncated row, an unknown op, or an input with no rows (a prefix or an empty
// file is never scored as a pass).
//
// Build: c++ -std=c++23 -O2 -mfma -o x86_ieee_compare x86_ieee_compare.cpp

#include <immintrin.h>

#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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
bool is_sub(std::uint32_t v) { return (v & 0x7F800000u) == 0 && (v & 0x7FFFFFu) != 0; }

struct Count { unsigned long n = 0, value = 0, nanclass = 0, nanpayload = 0; };

struct Row { char op[8]; std::uint32_t a, b, c, r; };

bool hex8(const char* s, std::uint32_t& v) {
    if (std::strlen(s) != 8) return false;
    v = 0;
    for (int i = 0; i < 8; ++i) {
        const char ch = s[i];
        unsigned d;
        if (ch >= '0' && ch <= '9') d = static_cast<unsigned>(ch - '0');
        else if (ch >= 'a' && ch <= 'f') d = static_cast<unsigned>(ch - 'a' + 10);
        else if (ch >= 'A' && ch <= 'F') d = static_cast<unsigned>(ch - 'A' + 10);
        else return false;
        v = (v << 4) | d;
    }
    return true;
}

// 1 = a complete row, 0 = clean end of file, -1 = malformed, truncated or unknown op.
int read_row(std::FILE* f, Row& r) {
    char line[128];
    if (!std::fgets(line, sizeof line, f)) return std::ferror(f) ? -1 : 0;
    const std::size_t len = std::strlen(line);
    if (len == 0 || line[len - 1] != '\n') return -1;  // too long, or no final newline
    char o[8], sa[16], sb[16], sc[16], sr[16];
    int used = 0;
    if (std::sscanf(line, "%7s %15s %15s %15s %15s %n", o, sa, sb, sc, sr, &used) != 5) return -1;
    if (line[used] != '\0') return -1;  // trailing junk
    if (std::strcmp(o, "add") && std::strcmp(o, "sub") && std::strcmp(o, "mul") && std::strcmp(o, "fma")) return -1;
    if (!hex8(sa, r.a) || !hex8(sb, r.b) || !hex8(sc, r.c) || !hex8(sr, r.r)) return -1;
    std::memcpy(r.op, o, sizeof o);
    return 1;
}

[[noreturn]] void bad(const char* what, unsigned long line) {
    std::fprintf(stderr, "x86_ieee_compare: %s at row %lu\n", what, line);
    std::exit(2);
}

// --triple <vectors> <flush> <ieee>: three line-aligned files of the same inputs.
// (1) flush vs the x86 FTZ|DAZ column of <vectors> (x86 = IEEE tininess after
//     rounding): every non-NaN difference, classed "up" (GPU +-2^-126, x86 +-0),
//     "down" (GPU +-0, x86 +-2^-126) or "other".
// (2) rule D: for lines whose operands contain no subnormal, the flush result
//     equals the no-flush result with a subnormal replaced by a signed zero.
// All three files must parse completely and end at the same row.
int triple(const char* vp, const char* fp, const char* ip) {
    std::FILE* v = std::fopen(vp, "r");
    std::FILE* f = std::fopen(fp, "r");
    std::FILE* i = std::fopen(ip, "r");
    if (!v || !f || !i) { std::fprintf(stderr, "x86_ieee_compare: cannot read triple inputs\n"); return 2; }
    unsigned long n = 0, up = 0, down = 0, other = 0, nanclass = 0, dn = 0, dbad = 0;
    for (;;) {
        Row rv, rf, ri;
        const int kv = read_row(v, rv), kf = read_row(f, rf), ki = read_row(i, ri);
        if (kv < 0 || kf < 0 || ki < 0) bad("malformed or truncated row", n + 1);
        if (kv == 0 && kf == 0 && ki == 0) break;
        if (kv == 0 || kf == 0 || ki == 0) bad("files end at different rows", n + 1);
        if (std::strcmp(rv.op, rf.op) || std::strcmp(rv.op, ri.op) || rv.a != rf.a || rv.a != ri.a ||
            rv.b != rf.b || rv.b != ri.b || rv.c != rf.c || rv.c != ri.c)
            bad("inputs are not line-aligned", n + 1);
        ++n;
        const std::uint32_t a = rv.a, b = rv.b, c = rv.c, x = rv.r, g = rf.r, e = ri.r;
        const char* o1 = rv.op;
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
    if (n == 0) bad("no rows", 0);
    std::printf("triple: n=%lu vs_x86ftz up=%lu down=%lu other=%lu nanclass=%lu; ruleD n=%lu mismatches=%lu\n",
                n, up, down, other, nanclass, dn, dbad);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 5 && !std::strcmp(argv[1], "--triple")) return triple(argv[2], argv[3], argv[4]);
    std::FILE* in = argc > 1 ? std::fopen(argv[1], "r") : stdin;
    if (!in) { std::fprintf(stderr, "x86_ieee_compare: cannot read input\n"); return 2; }
    _mm_setcsr(0x1F80u);  // all exceptions masked, RNE, FTZ = DAZ = 0
    std::map<std::string, Count> by;
    unsigned long rows = 0;
    Row r;
    int k;
    while ((k = read_row(in, r)) == 1) {
        ++rows;
        const std::uint32_t x = op2(r.op, r.a, r.b, r.c), g = r.r;
        Count& cnt = by[r.op];
        ++cnt.n;
        if (is_nan(x) != is_nan(g)) {
            ++cnt.nanclass;
            std::printf("diff %s %08x %08x %08x gpu=%08x x86=%08x class=nanclass\n", r.op, r.a, r.b, r.c, g, x);
        } else if (is_nan(x)) {
            if (x != g) ++cnt.nanpayload;
        } else if (x != g) {
            ++cnt.value;
            std::printf("diff %s %08x %08x %08x gpu=%08x x86=%08x class=value\n", r.op, r.a, r.b, r.c, g, x);
        }
    }
    if (k < 0) bad("malformed or truncated row", rows + 1);
    if (rows == 0) bad("no rows", 0);
    unsigned long badc = 0;
    for (auto& [o, cnt] : by) {
        std::printf("ieee %s n=%lu value=%lu nanclass=%lu nanpayload=%lu\n", o.c_str(), cnt.n, cnt.value, cnt.nanclass, cnt.nanpayload);
        badc += cnt.value + cnt.nanclass;
    }
    std::printf("summary ieee: rows=%lu mismatches=%lu\n", rows, badc);
    return badc == 0 ? 0 : 1;
}
