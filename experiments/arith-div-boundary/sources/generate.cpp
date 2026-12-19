#include "io.hpp"
#include <bit>
#include <random>
using U = std::uint64_t;
constexpr Word H=1u<<23, sign=1u<<31, inf=0x7f800000;
struct Normal { U m; int e; };  // value = m * 2^(e-23)
Normal decode(Word x) { // finite, positive magnitude
    int field=x>>23;
    if (field) return {H+(x%H),field-127};
    int shift=24-std::bit_width(x);
    return {U(x)<<shift,-126-shift};
}
U nearest(U n,U d) {
    U q=n/d, r=n%d;
    return q+(2*r>d || (2*r==d && (q&1)));
}
Word pack(U m,int e) {
    if (m==2*H) { m=H; ++e; }
    if (e>127) return inf;
    return Word(e+127)*H+Word(m-H);
}
enum class Mode { A,B,C,Gradual };
Word divide(Word x,Word y,Mode rule) {
    Word s=(x^y)&sign;
    x &= ~sign; y &= ~sign;
    if (rule!=Mode::Gradual) {
        if (x<H) x=0;
        if (y<H) y=0;
    }
    if (!x && !y) throw std::runtime_error("invalid division outside corpus");
    if (!y) return s|inf;
    if (!x) return s;
    auto [n,en]=decode(x);
    auto [d,ed]=decode(y);
    int e=en-ed;
    if (n<d) { n*=2; --e; } // exact ratio now in [1,2)
    U m=nearest(n<<23,d);
    if (e>=-126) return s|pack(m,e);
    if (rule==Mode::B) return s;
    if (rule==Mode::A) return s|(e==-127 && m==2*H ? H : 0);
    int shift=e+149;
    U gradual=0;
    if (shift>=0) gradual=nearest(n<<shift,d);
    if (shift==-1) gradual=nearest(n,2*d);
    return s|Word(rule==Mode::C && gradual<H ? 0 : gradual);
}
Word root(Word x,Mode rule) { // corpus: positive finite inputs and signed zero
    if (!(x&~sign)) return x;
    if ((x&sign) || x>=inf) throw std::runtime_error("invalid sqrt input");
    if (rule!=Mode::Gradual && x<H) return 0;
    auto [m,e]=decode(x);
    if (e%2) { m*=2; --e; }
    U n=m<<23, lo=H, hi=2*H;
    while (hi-lo>1) {
        U mid=(lo+hi)/2;
        if (mid*mid<=n) lo=mid;
        else hi=mid;
    }
    // Compare 4n to the square of the odd midpoint numerator (tie impossible).
    return pack(lo+(4*n>(2*lo+1)*(2*lo+1)),e/2);
}
int main() {
    std::ofstream v("vectors.txt"), ref("reference.txt"), classes("classes.txt");
    auto emit=[&](Row r,const char* group) {
        v << key(r) << '\n'; ref << key(r);
        for (auto mode : {Mode::A,Mode::B,Mode::C,Mode::Gradual})
            ref << ' ' << hexword(r.op=="div"?divide(r.x,r.y,mode):root(r.x,mode));
        ref << '\n'; classes << group << '\n';
    };
    auto signedRows=[&](Word x,Word y,const char* group) {
        for (Word sx : {0u,sign}) for (Word sy : {0u,sign})
            emit({"div",x|sx,y|sy},group);
    };
    for (Word i=1;i<=127;++i) {
        Word x=(i+1)*H-1,y=(i+127)*H;
        signedRows(x,y,"separator");
        signedRows(x-1,y,"below");
        signedRows(x,y+1,"below");
        signedRows(x,y-1,"exact");
        signedRows(x,y-2,"above");
        signedRows(x+2,y,"above");
        signedRows(x+1,y,"exact");
        signedRows(x+1+H-2,y+H-1,"near_miss");
    }
    for (Word sub : {1u,2u,H/2,H-1})
        for (Word normal : {H,0x3f800000u,0x40000000u}) {
            signedRows(sub,normal,"sub_numerator");
            signedRows(normal,sub,"sub_denominator");
        }
    for (Word x=H-32;x<=H+32;++x) emit({"sqrt",x,0},"sqrt_boundary");
    for (Word x : {0u,sign,1u}) emit({"sqrt",x,0},"sqrt_control");
    std::mt19937 rng(20271219);
    auto normal=[&]() -> Word {
        Word w;
        do w=rng(); while ((w&~sign)<H || (w&~sign)>=inf);
        return w;
    };
    for (int i=0;i<16384;++i) {
        Word x=normal(), y=normal();
        emit({"div",x,y},"random");
    }
    v.close(); ref.close(); classes.close();
    return !(v && ref && classes);
}
