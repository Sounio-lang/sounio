// Judge for the low-signal gate. Written 2026-12-20 04:15 BRT, before the coordinator read any value.
// L-P5 reading fixed here: K1..K4 of all replicates of a cell pooled, NA left out, then the median.
// Percentiles: linear interpolation between order statistics (type 7). "Not above" = median A <= median N.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>
using namespace std;
typedef vector<double> V;
struct T { vector<string> h; map<pair<int,int>,V> r; };
static T rd(const char* p){ T t; ifstream f(p); string l,x; if(!getline(f,l)){cerr<<"cannot read "<<p<<"\n"; exit(2);}
  {istringstream s(l); while(s>>x) t.h.push_back(x);}
  while(getline(f,l)){ istringstream s(l); V v; while(s>>x) v.push_back(x=="NA"?NAN:stod(x));
    if(v.size()!=t.h.size()){cerr<<"bad width\n"; exit(2);} if(!t.r.emplace(make_pair((int)v[0],(int)v[1]),v).second){cerr<<"duplicate key\n"; exit(2);} } return t; }
static double q(V v,double p){ if(v.empty()) return NAN; sort(v.begin(),v.end()); double k=p*(v.size()-1); size_t i=(size_t)k; return i+1<v.size()? v[i]+(k-i)*(v[i+1]-v[i]) : v[i]; }
int main(int c,char**a){
  if(c==4&&string(a[1])=="diff"){ T s=rd(a[2]),t=rd(a[3]); if(s.h!=t.h){puts("HEADER DIFFERS"); return 1;} double m=0; long n=0,bad=0,na=0;
    for(auto&[k,v]:s.r){ auto it=t.r.find(k); if(it==t.r.end()){puts("MISSING KEY"); return 1;} for(size_t j=2;j<v.size();j++){ double x=v[j],y=it->second[j]; n++; if(isnan(x)||isnan(y)){ na++; if(isnan(x)!=isnan(y)) bad++; continue;} m=max(m,fabs(x-y)); if(!(fabs(x-y)<=1e-9)) bad++; } }
    printf("rows %zu values %ld NA %ld max_abs_diff %.3g bad %ld\n",s.r.size(),n,na,m,bad); return bad!=0; }
  T t=rd(a[1]); map<string,int> ix; for(size_t i=0;i<t.h.size();i++) ix[t.h[i]]=i;
  auto col=[&](const V&v,string n){ auto it=ix.find(n); if(it==ix.end()){cerr<<"no column "<<n<<"\n"; exit(2);} return v[it->second]; };
  vector<V> g1(24),g2(24),g3(24),g4(24),el(24),k(24),km(24); vector<int> na(24),jna(24);
  for(auto&[key,v]:t.r){ int i=key.first; string P="AUD."; double n=0; for(int w=1;w<=5;w++) n+=col(v,P+"N"+to_string(w))/5;
    double E0=col(v,P+"E0"),ET=col(v,P+"ET"),EL=col(v,P+"EL"),ED=col(v,P+"ED"),TXI=col(v,P+"TXI");
    g1[i].push_back(EL-E0); g2[i].push_back(EL-ET); g3[i].push_back(ET-n); g4[i].push_back(EL-ED); el[i].push_back(EL-TXI);
    double s=0; int b=0; for(int u=1;u<=4;u++){ double x=col(v,"K"+to_string(u)); if(isnan(x)) b++; else {k[i].push_back(x); s+=x;} } na[i]+=b; if(!b) km[i].push_back(s/4);
    if(isnan(col(v,"J1"))) jna[i]++; }
  const char* S="NABC"; double W[2]={.3,1},R[3]={0,.5,.75};
  puts("cell sc w rho n | G1med | G2 p5 med p95 | G3 p5 med p95 fr>=.032 | G4 p5 med p95 | EL-TXI med | K p5 med p95 NA | Kmean med | Jna");
  for(int i=0;i<24;i++) printf("%2d %c %.1f %.2f %zu | %+.4f | %+.4f %+.4f %+.4f | %+.4f %+.4f %+.4f %.3f | %+.4f %+.4f %+.4f | %+.4f | %.3f %.3f %.3f %d | %.3f | %d\n",i,S[i/6],W[i/3%2],R[i%3],g3[i].size(),q(g1[i],.5),q(g2[i],.05),q(g2[i],.5),q(g2[i],.95),q(g3[i],.05),q(g3[i],.5),q(g3[i],.95),(double)count_if(g3[i].begin(),g3[i].end(),[](double x){return x>=.032;})/g3[i].size(),q(g4[i],.05),q(g4[i],.5),q(g4[i],.95),q(el[i],.5),q(k[i],.05),q(k[i],.5),q(k[i],.95),na[i],q(km[i],.5),jna[i]);
  int a1=0,a1b=0,a2=0,a3=0,a4=0,n5=0,o5=0;
  for(int i=0;i<24;i++){ double m=q(g3[i],.5); if(i%3==0){ a1+=fabs(m)<=.01; a1b+=count_if(g3[i].begin(),g3[i].end(),[](double x){return x>=.032;})<.05*g3[i].size(); } else a2+=m>0;
    if(i/6==1) a3+=q(g4[i],.5)<=q(g4[i-6],.5); a4+=q(el[i],.5)<0; double km_=q(k[i],.5); if(i<6) n5+=km_>=.9&&km_<=1.1; else o5+=km_<.8; }
  printf("L-P1 median %d/8, tail %d/8: %s\nL-P2 %d/16: %s\nL-P3 %d/6: %s\nL-P4 %d/24: %s\nL-P5 N %d/6, others %d/18: %s\n",a1,a1b,a1==8&&a1b==8?"HELD":"FAILED",a2,a2==16?"HELD":"FAILED",a3,a3==6?"HELD":"FAILED",a4,a4==24?"HELD":"FAILED",n5,o5,n5==6&&o5==18?"HELD":"FAILED");
  int d2=0; for(int i=0;i<6;i++){ bool o=q(g4[i],.95)<q(g4[i+12],.05); d2+=o; printf("Decision 2 pair %d: N p95 %+.4f, B p5 %+.4f: %s\n",i,q(g4[i],.95),q(g4[i+12],.05),o?"separated":"overlap"); }
  printf("Decision 2: %d/6 separated\n",d2); }
