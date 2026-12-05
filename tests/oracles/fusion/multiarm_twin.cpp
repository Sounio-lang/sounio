// C++23 twin of fusion_multiarm_shared_control.sio: identical Park-Miller LCG + Box-Muller, 400000 reps, default seed 20261205.
#include <charconv>
#include <cstdio>
#include <cmath>
#include <cstring>
int main(int argc, char** argv){
  long long s = 20261205;
  if (argc > 1) {
    const char* end = argv[1] + std::strlen(argv[1]);
    const auto [ptr, ec] = std::from_chars(argv[1], end, s);
    if (argc != 2 || ec != std::errc{} || ptr != end || s < 1 || s >= 2147483647) {
      std::fprintf(stderr, "usage: %s [seed in 1..2147483646]\n", argv[0]);
      return 2;
    }
  }
  const double vc=1,v1=1,v2=2,v3=1.5,delta=2,mu=10, a=v1+vc,b=v2+vc,c=v3,d=vc;
  double n1=1/a,n2=1/b,n3=1/c,ns=n1+n2+n3,wn1=n1/ns,wn2=n2/ns,wn3=n3/ns,naive_rep=1/ns;
  double s1=1/(v1+2*vc),s2=1/(v2+2*vc),ss=s1+s2+n3,ws1=s1/ss,ws2=s2/ss,ws3=n3/ss,split_rep=1/ss;
  double l=(b-d)/(a+b-2*d),v12=l*l*a+(1-l)*(1-l)*b+2*l*(1-l)*d,m=c/(v12+c),fuse_var=m*m*v12+(1-m)*(1-m)*c;
  double wf1=m*l,wf2=m*(1-l),wf3=1-m, z=1.959964, tp=6.283185307179586;
  long cn=0,cs=0,cf=0;
  auto lcg=[](long long x){return (x*48271)%2147483647;};
  for(long r=0;r<400000;r++){
    s=lcg(s); double u1=s/2147483647.0; s=lcg(s); double u2=s/2147483647.0;
    s=lcg(s); double u3=s/2147483647.0; s=lcg(s); double u4=s/2147483647.0;
    double r1=sqrt(-2*log(u1)), r2=sqrt(-2*log(u3));
    double z1=r1*cos(tp*u2), z2=r1*cos(tp*u2+1.5707963267948966), z3=r2*cos(tp*u4), z4=r2*cos(tp*u4+1.5707963267948966);
    double cc=mu+sqrt(vc)*z1,t1=mu+delta+sqrt(v1)*z2,t2=mu+delta+sqrt(v2)*z3,d3=delta+sqrt(v3)*z4;
    double e1=t1-cc,e2=t2-cc, dn=wn1*e1+wn2*e2+wn3*d3-delta, ds=ws1*e1+ws2*e2+ws3*d3-delta, df=wf1*e1+wf2*e2+wf3*d3-delta;
    cn+=dn*dn<=z*z*naive_rep; cs+=ds*ds<=z*z*split_rep; cf+=df*df<=z*z*fuse_var;
  }
  printf("FUSEID SE %.6f  T1 share %.6f\ncoverage counts of 400000: NAIVE %ld  SPLIT %ld  FUSEID %ld\n",sqrt(fuse_var),l,cn,cs,cf);
}
