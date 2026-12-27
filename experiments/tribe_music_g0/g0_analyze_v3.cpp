// Independent v3 analyzer (coordinator), verdicts from the C++ table.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>
using Row=std::vector<double>; using Tab=std::map<int,std::map<int,Row>>;
static Tab load(const char*p,long&n,long&bad){Tab t;std::ifstream f(p);std::string l;n=bad=0;while(std::getline(f,l)){std::istringstream s(l);Row r;std::string k;while(s>>k)r.push_back(std::strtod(k.c_str(),nullptr));if(r.size()!=83){++bad;continue;}for(double v:r)if(!std::isfinite(v)){++bad;break;}if(!t[(int)r[0]].emplace((int)r[1],r).second)++bad;++n;}return t;}
static double med(std::vector<double> v){std::sort(v.begin(),v.end());size_t n=v.size();return n%2?v[n/2]:0.5*(v[n/2-1]+v[n/2]);}
static double mc(const std::map<int,Row>&m,int c){std::vector<double> v;for(auto&q:m)v.push_back(q.second[c]);return med(v);}
static double bias(const std::map<int,Row>&m,int a,int b){std::vector<double> v;for(auto&q:m)v.push_back((q.second[a]-q.second[b])/q.second[b]);return med(v);}
int main(int,char**a){long ns,nc,bs,bc;Tab S=load(a[1],ns,bs),C=load(a[2],nc,bc);double mr=0;long miss=0;
 for(auto&[c,m]:C)for(auto&[r,q]:m){if(!S[c].count(r)){++miss;continue;}auto&w=S[c][r];for(int k=7;k<83;++k){if(k>13&&k<25)continue;mr=std::max(mr,std::abs(w[k]-q[k])/std::max(std::abs(q[k]),1e-12));}}
 bool agr=ns==11000&&nc==11000&&!bs&&!bc&&!miss&&mr<=1e-9;std::printf("AGREEMENT sio=%ld cpp=%ld bad=%ld/%ld missing=%ld max_rel=%.3e %s\n",ns,nc,bs,bc,miss,mr,agr?"PASS":"FAIL");
 int p1=0,p2s=0,p2i=0,n2=0;double w1=0,wt=0;int wtc=-1;std::printf("cell r a R rho ED_T3 EO_T3 s10 s30 s50 i10 i30 i50 (vs T3) | s30_ED i30_ED\n");
 for(auto&[c,m]:C){auto&q=m.begin()->second;double b=bias(m,76,74);if(std::abs(b)<0.01)++p1;w1=std::max(w1,std::abs(b));double x[6];for(int k=0;k<6;++k)x[k]=bias(m,77+k,74);double s=bias(m,78,76),i=bias(m,81,76);
  for(int k:{1,4})if(std::abs(x[k])>wt){wt=std::abs(x[k]);wtc=c;}
  if(q[4]==1.0&&c<54){++n2;p2s+=s<0;p2i+=i>0;}
  std::printf("%d %.1f %.1f %.1f %.1f %.5f %.5f %.5f %.5f %.5f %.5f %.5f %.5f | %.5f %.5f\n",c,q[3],q[4],q[5],q[6],b,bias(m,12,74),x[0],x[1],x[2],x[3],x[4],x[5],s,i);}
 std::printf("V3_P1 %d/55 worst=%.5f %s\nV3_P2 shared<0 %d/%d idio>0 %d/%d %s\n",p1,w1,p1==55?"YES":"NO",p2s,n2,p2i,n2,(p2s==n2&&p2i==n2&&n2==18)?"YES":"NO");
 // 7-parameter correction, normal equations solved by Gaussian elimination with pivoting
 double A[7][8]={};std::map<int,std::vector<double>> F;for(int c=0;c<54;++c){auto&m=C[c];F[c]={1,mc(m,11),mc(m,15),mc(m,21),mc(m,22),mc(m,23),mc(m,24)};if(c%2)continue;double y=mc(m,75)-F[c][1];for(int i=0;i<7;++i){for(int j=0;j<7;++j)A[i][j]+=F[c][i]*F[c][j];A[i][7]+=F[c][i]*y;}}
 for(int i=0;i<7;++i)A[i][i]+=1e-12;for(int i=0;i<7;++i){int p=i;for(int k=i;k<7;++k)if(std::abs(A[k][i])>std::abs(A[p][i]))p=k;std::swap(A[i],A[p]);for(int k=0;k<7;++k)if(k!=i){double f=A[k][i]/A[i][i];for(int j=i;j<8;++j)A[k][j]-=f*A[i][j];}}
 int v=0,nv=0,g=0,ng=0;double wv=0,raw=0,mm=1e9;for(int c=0;c<54;++c){auto&m=C[c];double e=F[c][1];for(int i=0;i<7;++i)e+=F[c][i]*A[i][7]/A[i][i];double t=mc(m,75),r=std::abs(e-t)/t;if(c%2){++nv;v+=r<=0.10;wv=std::max(wv,r);raw=std::max(raw,std::abs(F[c][1]-t)/t);}auto&q=m.begin()->second;if(std::abs(q[3]-0.3)<1e-9&&q[4]>0){++ng;double d=e-mc(m,10);g+=d>0;mm=std::min(mm,d);}}
 bool p3=v==27&&nv==27&&g==12&&ng==12;std::printf("V3_P3 heldout %d/%d worst=%.5f raw_worst=%.5f GP3 %d/%d min_margin=%.5f %s\n",v,nv,wv,raw,g,ng,mm,p3?"YES":"NO");
 std::printf("HABITUATION_TRIGGER %s worst=%.5f cell=%d\nGATE_V3 %s\n",wt>0.05?"YES":"NO",wt,wtc,agr&&p1==55&&p3?"PASS":"FAIL");}
