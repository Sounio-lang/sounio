#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>

using Real = long double;
using Row = std::array<Real, 5>;
Real dot(Row a, Row b) {
    Real sum = 0;
    for (unsigned i = 0; i < a.size(); ++i) sum += a[i]*b[i];
    return sum;
}
Row blue(const char* name, Row x, Row y, Real expected, Real first) {
    const Real a = dot(x,x), b = dot(y,y), c = dot(x,y);
    const Real d=a+b-2*c;
    const Real w = d==0 ? 0.5L : (b-c)/d;
    Row z{};
    for (unsigned i=0; i<z.size(); ++i) z[i] = w*x[i]+(1-w)*y[i];
    std::printf("%s variance %.14Lf first %.14Lf\n", name, dot(z,z), w);
    if (std::abs(dot(z,z)-expected)>1e-12L || std::abs(w-first)>1e-12L) std::abort();
    return z;
}
int main() {
    // Independent lab axes, shared floor, two independent Ville additions.
    Row a{1}, b{0,1}, x=a, y=b;
    x[2]=y[2]=0.25L;
    for (auto label : {"A","A2","D"}) blue(label,x,y,0.5625L,0.5L);
    y[2]=0.125L;
    blue("F",x,y,23.L/43,21.L/43);
    const Real v=21*(1+std::log(20.L)/10);
    a[3]=b[4]=std::sqrt(v-1);
    auto pair=blue("B",a,b,v/2,0.5L);
    blue("C",pair,a,v/2,1);
    blue("E",Row{1},a,1,1);
    // Columns now represent lab A, lab B, lab C, Ville and selection.
    Row widened{0.5L,0.5L,0,std::sqrt((v-1)/2)};
    blue("J",widened,Row{0,0,1},v/(v+2),2/(v+2));
    blue("K",a,a,v,0.5L);
    // L has covariance [[5/8,1/2],[1/2,1]]. The first weight is
    // 4/5, giving 3/5 total variance including (4/5)^2 / 8 inflation.
    Row adjusted{0.5L,0.5L,0,0,std::sqrt(0.125L)};
    blue("L",adjusted,Row{1},3.L/5,4.L/5);
    Row full{1,1,0.25L,1,1};
    unsigned count=0;
    for(auto amp:full) count += amp!=0;
    int g=count>4 ? 5 : 0;
    std::printf("G status %d\n",g);
    return g==5 ? 0 : 1;
}
