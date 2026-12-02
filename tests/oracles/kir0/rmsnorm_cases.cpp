// tests/oracles/kir0/rmsnorm_cases.cpp
//
// Test cases and CPU reference (independent twin) for the kir rmsnorm kernel
// (self-hosted/gpu/kir/rmsnorm.kir) under the det@0 contract: binary32, RNE, DAZ, FTZ
// after rounding, every NaN result 0x7FC00000.
//
//   rmsnorm_cases gen <seed>        > cases.txt
//   rmsnorm_cases ref <cases.txt>   > ref.txt
//
// Reference semantics, written from SPEC.md, not from the lowering:
//   for each grid row r < rows:
//     no write if ng >= 2^32 or dim >= 2^30 (requires) or r >= ng (grid) or dim == 0 (guard)
//     acc[l] = +0 for the 32 logical lanes; for i < dim: acc[i % 32] = fma(x, x, acc[i % 32])
//     for d = 16, 8, 4, 2, 1: acc[l] = acc[l] + acc[l ^ d] (all lanes at once)
//     ms = acc[0] / f32(dim); a = ms + eps; r = sqrt(a); inv = 1 / r
//     out[r, i] = canon((x[r, i] * inv) * widen(w[i]))
// x86 with MXCSR FTZ|DAZ computes binary32 add/mul/fma/div/sqrt correctly rounded with
// subnormal inputs read as zero and tiny results flushed after rounding (E-07/E-08).
// Built with -mfma -ffp-contract=off so that every operation is one instruction.
//
// cases.txt, one block per case:
//   case <id> ng <16 hex> dim <16 hex> rows <dec> alloc_dim <dec> eps <16 hex> wfmt <16 hex> pad <16 hex>
//   x <8 hex> ...            rows * alloc_dim values
//   w <8 hex or 4 hex> ...   alloc_dim values (4 hex when the bf16 variant is selected)
//   end
// The kernarg slots are exactly the 16-hex fields (eps carries junk in its high word on
// purpose: the ABI says eps:lo32). out has rows * alloc_dim elements plus a 32-element tail
// that must never be written.
// ref.txt: "case <id>" then one token per out element (tail included): 8 hex, or U for
// "not written".

#include <immintrin.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

using u32 = std::uint32_t;
using u64 = std::uint64_t;

float f(u32 b) { float x; std::memcpy(&x, &b, 4); return x; }
u32 b(float x) { u32 v; std::memcpy(&v, &x, 4); return v; }
u32 canon(u32 v) { return ((v & 0x7F800000u) == 0x7F800000u && (v & 0x7FFFFFu)) ? 0x7FC00000u : v; }

struct Rng {
    u64 s;
    u64 next() { s ^= s >> 12; s ^= s << 25; s ^= s >> 27; return s * 0x2545F4914F6CDD1DULL; }
    u32 u32v() { return static_cast<u32>(next() >> 32); }
    u32 below(u32 n) { return static_cast<u32>(next() % n); }
};

// value classes for x
u32 gen_x(Rng& r, int cls) {
    const u32 sign = r.below(2) << 31;
    switch (cls) {
    case 0: {  // ordinary: exponent near 1
        const u32 e = 127 - 8 + r.below(17);
        return sign | (e << 23) | (r.u32v() & 0x7FFFFF);
    }
    case 1: {  // wide: any finite normal
        const u32 e = 1 + r.below(254);
        return sign | (e << 23) | (r.u32v() & 0x7FFFFF);
    }
    case 2:  // tiny: x*x is subnormal or below, flushed
        return sign | ((40 + r.below(20)) << 23) | (r.u32v() & 0x7FFFFF);
    case 5: {  // mid-range: exponent 2^-50 .. 2^50
        const u32 e = 127 - 50 + r.below(101);
        return sign | (e << 23) | (r.u32v() & 0x7FFFFF);
    }
    case 3:  // subnormal input
        return sign | (1 + (r.u32v() & 0x7FFFFE));
    default: {  // specials
        static const u32 sp[] = {0x00000000u, 0x80000000u, 0x7F800000u, 0xFF800000u, 0x7FC00000u,
                                 0x7F800001u, 0xFFC12345u, 0x7F7FFFFFu, 0x00800000u, 0x80800000u};
        return sp[r.below(10)];
    }
    }
}

u32 gen_w(Rng& r, bool bf16, int cls) {
    u32 v = gen_x(r, cls == 2 ? 0 : cls);
    if (bf16) v >>= 16;
    return v;
}

void emit_case(std::FILE* o, Rng& r, int id, u64 ng, u64 dim, u32 rows, u32 alloc_dim, u64 eps, u64 wfmt,
               int xcls_mix, int wcls) {
    std::fprintf(o, "case %d ng %016llx dim %016llx rows %u alloc_dim %u eps %016llx wfmt %016llx pad %016llx\n", id,
                 (unsigned long long)ng, (unsigned long long)dim, rows, alloc_dim, (unsigned long long)eps,
                 (unsigned long long)wfmt, (unsigned long long)r.next());
    std::fprintf(o, "x");
    for (u64 k = 0; k < static_cast<u64>(rows) * alloc_dim; ++k) {
        int cls = xcls_mix;
        // mixed: mostly ordinary, some mid-range exponents (squares stay finite), some subnormal
        if (xcls_mix == 9) cls = r.below(20) == 0 ? 3 : (r.below(5) == 0 ? 5 : 0);
        std::fprintf(o, " %08x", gen_x(r, cls));
        if (k % 16 == 15) std::fprintf(o, "\nx");
    }
    std::fprintf(o, "\nw");
    const bool bf16 = wfmt != 0;
    for (u32 k = 0; k < alloc_dim; ++k) {
        if (bf16) std::fprintf(o, " %04x", gen_w(r, true, wcls));
        else std::fprintf(o, " %08x", gen_w(r, false, wcls));
        if (k % 16 == 15) std::fprintf(o, "\nw");
    }
    std::fprintf(o, "\nend\n");
}

int gen(u64 seed) {
    Rng r{seed * 2654435761ULL + 1};
    int id = 0;
    const u32 dims[] = {1, 2, 3, 31, 32, 33, 63, 64, 65, 100, 127, 128, 1000, 1024, 2048, 4096, 5120};
    const u64 epss[] = {0x3727C5ACull, 0x358637BDull, 0, 1, 0x3F800000ull};
    for (u64 wf : {0ull, 1ull}) {
        for (u32 d : dims) {
            for (int xc : {0, 9}) {
                const u64 eps = epss[r.below(5)] | (static_cast<u64>(r.u32v()) << 32);
                emit_case(stdout, r, id++, 3, d, 3, d, eps, wf, xc, 0);
            }
        }
        // per class, dim 96
        for (int xc : {1, 2, 3, 4}) emit_case(stdout, r, id++, 3, 96, 3, 96, 0x3727C5ACull, wf, xc, 0);
        for (int wc : {1, 3, 4}) emit_case(stdout, r, id++, 2, 64, 2, 64, 0x358637BDull, wf, 0, wc);
        // zero row with eps 0 (1/sqrt(0) = inf; 0 * inf = NaN -> canonical)
        {
            std::fprintf(stdout, "case %d ng %016x dim %016x rows 1 alloc_dim 40 eps %016x wfmt %016llx pad 0000000000000000\nx", id++,
                         1, 40, 0, (unsigned long long)wf);
            for (int k = 0; k < 40; ++k) std::fprintf(stdout, " %08x", k % 3 == 0 ? 0x80000000u : 0u);
            std::fprintf(stdout, "\nw");
            for (int k = 0; k < 40; ++k) std::fprintf(stdout, wf ? " %04x" : " %08x", wf ? 0x3F80u : 0x3F800000u);
            std::fprintf(stdout, "\nend\n");
        }
    }
    // ABI: the variant flag nonzero only in its high word selects bf16
    emit_case(stdout, r, id++, 2, 50, 2, 50, 0x3727C5ACull, 0x100000000ull, 0, 0);
    // grid: 4 rows dispatched, ng = 3 -> row 3 writes nothing
    emit_case(stdout, r, id++, 3, 70, 4, 70, 0x3727C5ACull, 0, 0, 0);
    // guard: dim = 0 -> nothing written
    emit_case(stdout, r, id++, 2, 0, 2, 8, 0x3727C5ACull, 0, 0, 0);
    // requires: high words of ng / dim nonzero -> nothing written
    emit_case(stdout, r, id++, 0x100000003ull, 64, 3, 64, 0x3727C5ACull, 0, 0, 0);
    emit_case(stdout, r, id++, 3, 0x100000040ull, 3, 64, 0x3727C5ACull, 0, 0, 0);
    // requires dim < 2^30: the low word alone at 2^30 -> nothing written
    emit_case(stdout, r, id++, 3, 0x40000000ull, 3, 64, 0x3727C5ACull, 0, 0, 0);
    return 0;
}

struct Case {
    int id = 0;
    u64 ng = 0, dim = 0, eps = 0, wfmt = 0, pad = 0;
    u32 rows = 0, alloc_dim = 0;
    std::vector<u32> x, w;
};

bool read_cases(const char* path, std::vector<Case>& cs) {
    std::ifstream in(path);
    if (!in) return false;
    std::string line;
    Case c;
    bool open = false;
    auto hexv = [](const std::string& s, size_t width, u64& v) {
        if (s.size() != width || s.find_first_not_of("0123456789abcdef") != std::string::npos) return false;
        v = std::stoull(s, nullptr, 16);
        return true;
    };
    while (std::getline(in, line)) {
        std::istringstream ls(line);
        std::string t;
        ls >> t;
        if (t == "case") {
            if (open) return false;
            std::string k[8], v[8];
            c = Case{};
            if (!(ls >> c.id)) return false;
            for (int i = 0; i < 7; ++i) if (!(ls >> k[i] >> v[i])) return false;
            u64 tmp;
            if (k[0] != "ng" || !hexv(v[0], 16, c.ng) || k[1] != "dim" || !hexv(v[1], 16, c.dim)) return false;
            if (k[2] != "rows" || k[3] != "alloc_dim") return false;
            c.rows = static_cast<u32>(std::stoul(v[2]));
            c.alloc_dim = static_cast<u32>(std::stoul(v[3]));
            if (k[4] != "eps" || !hexv(v[4], 16, c.eps) || k[5] != "wfmt" || !hexv(v[5], 16, c.wfmt)) return false;
            if (k[6] != "pad" || !hexv(v[6], 16, tmp)) return false;
            c.pad = tmp;
            open = true;
        } else if (t == "x" || t == "w") {
            if (!open) return false;
            const size_t width = (t == "w" && c.wfmt != 0) ? 4 : 8;
            std::string tok;
            while (ls >> tok) {
                u64 v;
                if (!hexv(tok, width, v)) return false;
                (t == "x" ? c.x : c.w).push_back(static_cast<u32>(v));
            }
        } else if (t == "end") {
            if (!open || c.x.size() != static_cast<size_t>(c.rows) * c.alloc_dim || c.w.size() != c.alloc_dim) return false;
            // a case that can write must lay its rows out with its real dim
            if ((c.ng >> 32) == 0 && c.dim < 0x40000000ull && c.dim != 0 && c.dim != c.alloc_dim) return false;
            cs.push_back(c);
            open = false;
        } else if (!t.empty()) {
            return false;
        }
    }
    return !open && !cs.empty();
}

int ref(const char* path) {
    std::vector<Case> cs;
    if (!read_cases(path, cs)) { std::fprintf(stderr, "rmsnorm_cases: malformed %s\n", path); return 2; }
    _mm_setcsr(_mm_getcsr() | 0x8040);  // FTZ | DAZ, RNE
    for (const Case& c : cs) {
        std::printf("case %d\n", c.id);
        const u64 total = static_cast<u64>(c.rows) * c.alloc_dim + 32;
        std::vector<std::string> out(total, "U");
        const bool req_ok = (c.ng >> 32) == 0 && c.dim < 0x40000000ull;
        const bool bf16 = c.wfmt != 0;
        for (u32 row = 0; row < c.rows && req_ok; ++row) {
            if (row >= c.ng || c.dim == 0) continue;
            const u64 dim = c.dim;
            float acc[32];
            for (float& a : acc) a = f(0);
            for (u64 i = 0; i < dim; ++i) {
                const float xv = f(c.x[row * c.alloc_dim + i]);
                acc[i % 32] = std::fmaf(xv, xv, acc[i % 32]);
            }
            for (int d = 16; d >= 1; d /= 2) {
                float nx[32];
                for (int l = 0; l < 32; ++l) nx[l] = acc[l] + acc[l ^ d];
                std::memcpy(acc, nx, sizeof acc);
            }
            volatile float n = static_cast<float>(dim);
            const float ms = acc[0] / n;
            const float a = ms + f(static_cast<u32>(c.eps));
            const float rt = std::sqrt(a);
            const float inv = f(0x3F800000u) / rt;
            for (u64 i = 0; i < dim; ++i) {
                const float wv = bf16 ? f(c.w[i] << 16) : f(c.w[i]);
                const float t = f(c.x[row * c.alloc_dim + i]) * inv;
                char buf[9];
                std::snprintf(buf, sizeof buf, "%08x", canon(b(t * wv)));
                out[row * c.alloc_dim + i] = buf;
            }
        }
        for (u64 k = 0; k < total; ++k) std::printf(k % 16 == 15 || k + 1 == total ? "%s\n" : "%s ", out[k].c_str());
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 3 && std::string(argv[1]) == "gen") return gen(std::stoull(argv[2]));
    if (argc == 3 && std::string(argv[1]) == "ref") return ref(argv[2]);
    std::fprintf(stderr, "usage: rmsnorm_cases gen <seed> | ref <cases.txt>\n");
    return 2;
}
