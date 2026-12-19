#include "io.hpp"
#include <xmmintrin.h>
#include <bit>
int main(int argc,char** argv) {
    if (argc!=2) return 2;
    std::string mode=argv[1];
    if (mode!="on" && mode!="off") return 2;
    // Mask all exceptions, clear sticky flags, RN-even, optionally DAZ+FTZ.
    unsigned control=0x1f80 | (mode=="on" ? 0x8040 : 0);
    _mm_setcsr(control);
    std::cerr << "MXCSR=" << hexword(_mm_getcsr()) << '\n';
    if (_mm_getcsr()!=control) return 2;
    for (const Row& r : vectors()) {
        float v=std::bit_cast<float>(r.x);
        if (r.op=="div") {
            float d=std::bit_cast<float>(r.y);
            asm volatile("divss %1,%0" : "+x"(v) : "x"(d));
        } else asm volatile("sqrtss %0,%0" : "+x"(v));
        std::cout << key(r) << ' ' << hexword(std::bit_cast<Word>(v)) << '\n';
    }
    return !std::cout;
}
