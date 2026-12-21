// Probe the frozen recover_frame ABI beyond the archived three-frame example.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
using W = unsigned long long;
extern "C" void recover_frame(const W *, W *, unsigned, W);
constexpr unsigned N = 16385;
constexpr W marker = 0xdeadbeef55aabbccULL;
static W src[N], y[N+2], dst[N+2];
void check(bool ok, const char* reason) {
    if (!ok) { std::fprintf(stderr, "%s\n", reason); std::exit(1); }
}
void call(const W* in, W* out, unsigned op, W x, W status) {
    std::fill_n(out, N+2, marker);
    recover_frame(in, out, op, x);
    check(out[N] == status && out[N+1] == marker, "status or guard");
    if (status) check(std::all_of(out, out+N, [](W w){return w == marker;}), "payload");
}
int main() {
    // Each starting bit offset has all 512 possible tags over two full passes.
    for (unsigned pass = 0; pass < 2; ++pass) {
        W x = pass ? ~0ULL : 0;
        for (unsigned i=0; i<N; ++i)
            src[i] = (W(pass*256 + (i/64)%256) << 55) | (i%2 ? (1ULL<<55)-1 : 0);
        call(src,y,0,x,0);
        call(src,dst,~0u,x,1);
        call(src,dst,0,x,1);
        for (unsigned i=0; i<N; ++i)
            check(y[i] == 512*(3*src[i]+x)+7, "forward");
        call(y,dst,1,x,0);
        check(std::equal(src,src+N,dst), "valid round trip");
        call(y,dst,1,x,1);
    }
    std::fill_n(src, N, 5);
    call(src,y,0,17,0);
    call(y,dst,1,20,0);
    check(dst[0] == 4, "changed x");
    call(src,y,0,17,0);
    ++y[0];  // No reachable y has low nine bits equal to eight.
    call(y,dst,1,17,0);
    check(512*(3*dst[0]+17)+7 != y[0], "outside image");
    call(src,y,0,17,0);
    std::swap(y[0],y[1]);
    call(y,dst,1,17,0);
    check(dst[0] == 5, "equal y");
    src[0] = (1ULL<<55) | 5;
    src[1] = 6;
    call(src,y,0,17,0);
    std::swap(y[0],y[1]);
    call(y,dst,1,17,0);
    check(dst[0] == ((1ULL<<55)|6) && dst[1] == 5, "tag association");
    std::puts("HR_C1_FRAME_PASS offsets=64 tags=512 changed_side=4 unreachable=accepted reordered=accepted");
}
