// g++ -std=c++23 -O2 replay.cpp -o replay && ./replay < rows
// The original signed components and returned weights are binary64 bit patterns.
// No solver, covariance or variance operation is borrowed from the library.
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>

using Real = __float128;
static Real square(Real x) { return x*x; }
static Real mag(Real x) { return x < 0 ? -x : x; }
static Real read_number() {
    long long bits;
    if (std::scanf("%lld", &bits) != 1) std::exit(2);
    double value = std::bit_cast<double>(bits);
    if (!std::isfinite(value)) std::exit(2);
    return value;
}
struct Reading {
    Real a, b, p, added;
    Real norm() const { return mag(a)+mag(b)+p; }
};
static Reading reading() {
    return {read_number(),read_number(),read_number(),read_number()};
}
static Real ratio(Real error, Real term) {
    if (term != 0) return error/term;
    return error == 0 ? 0 : std::numeric_limits<double>::infinity();
}
struct Maximum {
    Real value = 0;
    int id = -1, variant = -1, kind = -1;
    void observe(Real r, int i, int v, int k) {
        if (r > value) { value = r; id = i; variant = v; kind = k; }
    }
    void show(const char *label) const {
        std::printf("%s %.17g id=%d variant=%d kind=%d\n",label,double(value),id,variant,kind);
    }
};
int main() {
    Maximum floor_ratio, relative_ratio, combined;
    int status[8]{}, accepted[8]{}, refused = 0;
    Real baseline[8]{};
    for (int i=0; i<768; ++i) for (int v=0; v<4; ++v) {
        int id, variant, shared;
        if (std::scanf(" I %d%d%d",&id,&variant,&shared)!=3 || id!=i || variant!=v ||
            shared!=(i<256 || i%2==0)) return 2;
        const Reading x=reading(), y=reading();
        for (int k=0; k<8; ++k) {
            int kind, rc;
            if (std::scanf(" R %d%d",&kind,&rc)!=2 || kind!=k) return 2;
            const Real a=read_number(), b=read_number(), c=read_number(), got=read_number();
            if (v%2==0) { baseline[k]=got; status[k]=rc; }
            else if (rc!=status[k] || (!rc && got!=baseline[k])) {
                std::printf("confidence mismatch %d %d %d\n",i,v,k);
                return 1;
            }
            if (rc) { ++refused; continue; }
            ++accepted[k];
            // Repeated copies share the entire named error on that observation.
            // The solver tag also shares it between observations 1 and 2.
            const Real extra=shared ? square(a*x.added+b*y.added)
                                    : square(a*x.added)+square(b*y.added);
            const Real direct=square(a*x.a+b*y.a)+square(a*x.b+b*y.b)
                             +square(a*x.p)+square(b*y.p)+square(c)+extra;
            const Real S=mag(a)*x.norm()+mag(b)*y.norm()+mag(c);
            const Real eps=0x1p-53, A=64*square(eps*S), B=64*eps*direct;
            const Real error=mag(got-direct);
            floor_ratio.observe(ratio(error,A),i,v,k);
            relative_ratio.observe(ratio(error,B),i,v,k);
            combined.observe(ratio(error,A+B),i,v,k);
            if (error>A+B) {
                std::printf("FAIL id=%d variant=%d kind=%d w=(%.17g,%.17g,%.17g) got=%.17g direct=%.17g S=%.17g A=%.17g B=%.17g error=%.17g\n",
                    i,v,k,double(a),double(b),double(c),double(got),double(direct),
                    double(S),double(A),double(B),double(error));
                floor_ratio.show("error/A"); relative_ratio.show("error/B"); combined.show("error/(A+B)");
                return 1;
            }
        }
    }
    char trailing;
    if (std::scanf(" %c",&trailing)==1) return 2;
    for (int k=0; k<8; ++k) {
        std::printf("kind %d accepted %d\n",k,accepted[k]);
        if (!accepted[k]) return 2;
    }
    std::printf("refused %d\n",refused);
    floor_ratio.show("error/A"); relative_ratio.show("error/B"); combined.show("error/(A+B)");
    std::puts("VARIANCE REPLAY PASS");
}
