// Compare with the source stages, without the synthesized inverse multiplier.
#include <cstdio>
using W = unsigned long long;
extern "C" void recover_frame(const W *, W *, unsigned, W);
constexpr unsigned N = 16385;
static W src[N], enc[N], dst[N+1];
static W state(unsigned frame, unsigned i) {
    if (frame == 0) return (W(i & 511) << 55) | 5; // all preimages of one y
    if (i < 4) return i == 0 ? 0 : i == 1 ? ~0ULL : (1ULL << 63) - (i-2);
    return (i + frame) * 0x9e3779b97f4a7c15ULL ^ (i >> 3);
}
static bool invalid(unsigned op) {
    dst[N] = 0;
    recover_frame(src, dst, op, 0);
    return dst[N] == 1;
}
int main() {
    if (!invalid(1)) return 1;
    for (unsigned frame=0; frame<3; ++frame) {
        const W x = frame == 0 ? 17 : frame == 1 ? ~0ULL : (1ULL << 63);
        for (unsigned i=0; i<N; ++i) src[i] = state(frame,i);
        recover_frame(src, dst, 0, x);
        if (dst[N]) return 2;
        for (unsigned i=0; i<N; ++i) {
            if (dst[i] != 512*(3*src[i]+x)+7) return 3;
            enc[i] = dst[i];
            src[i] = 0;
        }
        if (!frame && (!invalid(0) || !invalid(9))) return 4;
        // Last frame changes one reachable output by exactly one state step.
        if (frame == 2) enc[12] += 1536;
        recover_frame(enc, dst, 1, x);
        if (dst[N]) return 5;
        for (unsigned i=0; i<N; ++i) {
            const W expected = state(frame,i) + (frame == 2 && i == 12);
            if (dst[i] != expected) return 6;
        }
    }
    if (!invalid(1)) return 7;
    std::puts("HR120_PASS frames=3 commands=10");
    return 0;
}
