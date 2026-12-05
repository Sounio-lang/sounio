// tests/oracles/ptx_fma/cross_compare.cpp
//
// Compare two GPU result files of the same vectors bit for bit:
//   cross_compare <A.txt> <B.txt>
// Each row "<op> <a> <b> <c> <r>" (hex, 8 digits). The files must parse
// completely, have the same rows in the same order, and be non-empty (exit 2
// otherwise). Counts per op: value mismatches (both non-NaN, different bits),
// NaN-class mismatches (exactly one NaN) and NaN-payload differences (both NaN,
// different bits; reported, not failed: the f32@Det contract canonicalizes NaN).
// Also prints every distinct NaN bit pattern each side produced. Exit 0 iff
// there is no value and no NaN-class mismatch.
//
// Build: c++ -std=c++23 -O2 -o cross_compare cross_compare.cpp

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>

namespace {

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

int read_row(std::FILE* f, Row& r) {
    char line[128];
    if (!std::fgets(line, sizeof line, f)) return std::ferror(f) ? -1 : 0;
    const std::size_t len = std::strlen(line);
    if (len == 0 || line[len - 1] != '\n') return -1;
    char o[8], sa[16], sb[16], sc[16], sr[16];
    int used = 0;
    if (std::sscanf(line, "%7s %15s %15s %15s %15s %n", o, sa, sb, sc, sr, &used) != 5) return -1;
    if (line[used] != '\0') return -1;
    if (std::strcmp(o, "add") && std::strcmp(o, "sub") && std::strcmp(o, "mul") && std::strcmp(o, "fma")) return -1;
    if (!hex8(sa, r.a) || !hex8(sb, r.b) || !hex8(sc, r.c) || !hex8(sr, r.r)) return -1;
    std::memcpy(r.op, o, sizeof o);
    return 1;
}

bool is_nan(std::uint32_t v) { return (v & 0x7F800000u) == 0x7F800000u && (v & 0x7FFFFFu) != 0; }

[[noreturn]] void bad(const char* what, unsigned long row) {
    std::fprintf(stderr, "cross_compare: %s at row %lu\n", what, row);
    std::exit(2);
}

struct Count { unsigned long n = 0, value = 0, nanclass = 0, nanpayload = 0; };

}  // namespace

int main(int argc, char** argv) {
    if (argc != 3) { std::fprintf(stderr, "usage: cross_compare <A.txt> <B.txt>\n"); return 2; }
    std::FILE* fa = std::fopen(argv[1], "r");
    std::FILE* fb = std::fopen(argv[2], "r");
    if (!fa || !fb) { std::fprintf(stderr, "cross_compare: cannot read inputs\n"); return 2; }
    std::map<std::string, Count> by;
    std::map<std::uint32_t, unsigned long> nan_a, nan_b;
    unsigned long n = 0;
    for (;;) {
        Row ra, rb;
        const int ka = read_row(fa, ra), kb = read_row(fb, rb);
        if (ka < 0 || kb < 0) bad("malformed or truncated row", n + 1);
        if (ka == 0 && kb == 0) break;
        if (ka == 0 || kb == 0) bad("files end at different rows", n + 1);
        if (std::strcmp(ra.op, rb.op) || ra.a != rb.a || ra.b != rb.b || ra.c != rb.c) bad("inputs are not line-aligned", n + 1);
        ++n;
        Count& k = by[ra.op];
        ++k.n;
        const bool na = is_nan(ra.r), nb = is_nan(rb.r);
        if (na) ++nan_a[ra.r];
        if (nb) ++nan_b[rb.r];
        if (na != nb) {
            ++k.nanclass;
            std::printf("diff %s %08x %08x %08x A=%08x B=%08x class=nanclass\n", ra.op, ra.a, ra.b, ra.c, ra.r, rb.r);
        } else if (na) {
            if (ra.r != rb.r) ++k.nanpayload;
        } else if (ra.r != rb.r) {
            ++k.value;
            std::printf("diff %s %08x %08x %08x A=%08x B=%08x class=value\n", ra.op, ra.a, ra.b, ra.c, ra.r, rb.r);
        }
    }
    if (n == 0) bad("no rows", 0);
    unsigned long badc = 0, pay = 0;
    for (auto& [o, k] : by) {
        std::printf("cross %s n=%lu value=%lu nanclass=%lu nanpayload=%lu\n", o.c_str(), k.n, k.value, k.nanclass, k.nanpayload);
        badc += k.value + k.nanclass;
        pay += k.nanpayload;
    }
    for (auto& [v, c] : nan_a) std::printf("nanA %08x %lu\n", v, c);
    for (auto& [v, c] : nan_b) std::printf("nanB %08x %lu\n", v, c);
    std::printf("summary cross: rows=%lu mismatches=%lu nanpayload=%lu\n", n, badc, pay);
    return badc == 0 ? 0 : 1;
}
