#include <mpfr.h>
#include <bit>
#include <charconv>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

// The node has no GMP headers. MPFR at 512 bits is the permitted fallback:
// every binary64 input is exactly representable, and 150 output digits are
// retained.  A four-by-four solve uses far fewer than 2^1000 elementary
// operations; the requested 400-bit arithmetic margin is therefore retained
// even for the observed 1e-18-scale residual directions.
struct F {
    mpfr_t x;
    F() { mpfr_init2(x, 512); mpfr_set_si(x, 0, MPFR_RNDN); }
    explicit F(double v) : F() { mpfr_set_d(x, v, MPFR_RNDN); }
    F(const F& v) : F() { mpfr_set(x, v.x, MPFR_RNDN); }
    F& operator=(const F& v) { if (this != &v) mpfr_set(x, v.x, MPFR_RNDN); return *this; }
    ~F() { mpfr_clear(x); }
};
static F operator+(const F&a,const F&b){F r;mpfr_add(r.x,a.x,b.x,MPFR_RNDN);return r;}
static F operator-(const F&a,const F&b){F r;mpfr_sub(r.x,a.x,b.x,MPFR_RNDN);return r;}
static F operator*(const F&a,const F&b){F r;mpfr_mul(r.x,a.x,b.x,MPFR_RNDN);return r;}
static F operator/(const F&a,const F&b){F r;mpfr_div(r.x,a.x,b.x,MPFR_RNDN);return r;}
static bool zero(const F&x){return mpfr_zero_p(x.x)!=0;}

struct Reading{double value{},residual{},stored_u{},sens[4]{},unit[4]{};};
struct Case{int id{},cell{},problem{},n{};std::string kind;double e{};std::vector<Reading> r;};
static std::vector<std::string> fields(const std::string&line){std::vector<std::string>v;std::size_t p=0;while(true){auto q=line.find('\t',p);v.push_back(line.substr(p,q==std::string::npos?q:q-p));if(q==std::string::npos)return v;p=q+1;}}
static double pd(const std::string&s){double x;auto r=std::from_chars(s.data(),s.data()+s.size(),x,std::chars_format::general);if(r.ec!=std::errc{}||r.ptr!=s.data()+s.size())throw std::runtime_error("bad double");return x;}
static std::map<int,Case> read_cases(const std::string&path){std::ifstream in(path);if(!in)throw std::runtime_error("cannot read inputs.tsv");std::map<int,Case>o;std::string l;while(std::getline(in,l)){if(l.empty()||l[0]=='#')continue;auto f=fields(l);if(f.size()!=18)throw std::runtime_error("bad input fields");int id=std::stoi(f[0]);auto&c=o[id];if(!c.id){c.id=id;c.kind=f[1];c.cell=std::stoi(f[2]);c.problem=std::stoi(f[3]);c.n=std::stoi(f[4]);c.e=pd(f[5]);c.r.resize(c.n);}int s=std::stoi(f[6]);auto&r=c.r.at(s);r.value=pd(f[7]);r.residual=pd(f[8]);r.stored_u=pd(f[9]);for(int k=0;k<4;++k)r.sens[k]=pd(f[10+k]);for(int k=0;k<4;++k)r.unit[k]=pd(f[14+k]);}return o;}
static std::string mpfr_decimal(const F&q,bool root){mpfr_t y;mpfr_srcptr z=q.x;if(root){mpfr_init2(y,512);mpfr_sqrt(y,q.x,MPFR_RNDN);z=y;}if(mpfr_number_p(z)==0){if(root)mpfr_clear(y);return "NaN";}mpfr_exp_t e;char buf[256];char*s=mpfr_get_str(buf,&e,10,150,z,MPFR_RNDN);std::string d(s);if(root)mpfr_clear(y);bool neg=!d.empty()&&d[0]=='-';if(neg)d.erase(0,1);if(d.empty())return "0.0";std::string mant=d.substr(0,1);if(d.size()>1)mant += "." + d.substr(1);return (neg?"-":"") + mant + "e" + std::to_string(static_cast<long long>(e)-1);}
struct GLS{bool singular{};F mean,variance;std::string u;};
static F covariance(const Case&c,int i,int j){F v(0.0);for(int k=0;k<4;++k)v=v+F(c.r[i].sens[k])*F(c.r[j].sens[k])*F(c.r[i].unit[k])*F(c.r[j].unit[k]);return v;}
static F diagonal(const Case&c,int i,bool stored){return stored?F(c.r[i].stored_u)*F(c.r[i].stored_u):covariance(c,i,i)+F(c.r[i].residual);}
static bool finite(const F&x){return mpfr_number_p(x.x)!=0;}
static GLS solve(const Case&c,bool stored_diag){const int n=c.n;if(n==2){F vx=diagonal(c,0,stored_diag),vy=diagonal(c,1,stored_diag),co=covariance(c,0,1),den=vx+vy-F(2.0)*co;F det=vx*vy-co*co;if(zero(den)||!finite(det)){return GLS{true,F(0.0),F(0.0),"0"};}F mean=((vy-co)*F(c.r[0].value)+(vx-co)*F(c.r[1].value))/den;F var=det/den;if(!finite(mean)||!finite(var)){return GLS{true,F(0.0),F(0.0),"0"};}return GLS{false,mean,var,mpfr_decimal(var,true)};}std::vector<std::vector<F>>a(n,std::vector<F>(n+1,F(0.0)));for(int i=0;i<n;++i)for(int j=0;j<n;++j){F v=covariance(c,i,j);if(i==j)v=v+F(c.r[i].residual);if(stored_diag&&i==j)v=diagonal(c,i,true);a[i][j]=v;a[i][n]=F(1.0);}
 int rank=0;for(int col=0;col<n;++col){int p=-1;for(int r=rank;r<n;++r)if(!zero(a[r][col])){p=r;break;}if(p<0)continue;std::swap(a[rank],a[p]);F pivot=a[rank][col];for(int j=col;j<=n;++j)a[rank][j]=a[rank][j]/pivot;for(int r=0;r<n;++r)if(r!=rank&&!zero(a[r][col])){F f=a[r][col];for(int j=col;j<=n;++j)a[r][j]=a[r][j]-f*a[rank][j];}++rank;}
 if(rank<n)return GLS{true,F(0.0),F(0.0),"0"};std::vector<F>w(n);for(int i=0;i<n;++i){int row=-1;for(int r=0;r<n;++r){F one=a[r][i]-F(1.0);if(zero(one)){row=r;break;}}if(row<0)throw std::runtime_error("pivot lost");w[i]=a[row][n];}F denom(0.0),mean(0.0);for(const F&x:w)denom=denom+x;for(int i=0;i<n;++i)mean=mean+w[i]*F(c.r[i].value);mean=mean/denom;F var=F(1.0)/denom;return GLS{false,mean,var,mpfr_decimal(var,true)};}
static void emit(std::ofstream&out,const Case&c,int method,const GLS&g){const bool nonfinite=!g.singular&&g.u=="NaN";out<<"REF\t"<<c.id<<'\t'<<c.kind<<'\t'<<c.cell<<'\t'<<c.problem<<'\t'<<c.n<<'\t'<<method<<'\t'<<(g.singular?"SINGULAR":nonfinite?"NONFINITE":"OK");if(!g.singular&&!nonfinite)out<<'\t'<<mpfr_decimal(g.mean,false)<<'\t'<<g.u;out<<'\n';}
int main(int argc,char**argv){if(argc!=3){std::cerr<<"usage: reference INPUTS_TSV OUTPUT_TSV\n";return 2;}auto cases=read_cases(argv[1]);std::ofstream out(argv[2]),alt(std::string(argv[2])+".stored_total_u.tsv");if(!out||!alt)throw std::runtime_error("cannot write reference outputs");out<<"# MPFR 512-bit GLS; binary64 inputs are exact in MPFR; 150 decimal digits emitted\n";alt<<"# MPFR 512-bit GLS with diagonal replaced by stored total_u^2\n";for(const auto&[id,c]:cases){std::cerr<<"REFERENCE_CASE "<<id<<" n="<<c.n<<"\n";for(int method=0;method<=3;++method){if(method==0&&c.n!=2)continue;if(method>0&&method>c.n-1)continue;Case sub=c;int arity=method==0?2:method+1;sub.n=arity;sub.r.resize(arity);GLS ex=solve(sub,false),st=solve(sub,true);emit(out,c,method,ex);emit(alt,c,method,st);}}std::cout<<"REFERENCE cases="<<cases.size()<<" arithmetic=MPFR-512-bit\n";}
