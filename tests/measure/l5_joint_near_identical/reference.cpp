#include "gmp_mpfr_compat.hpp"
#include <bit>
#include <charconv>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

struct Q {
    mpq_t q;
    Q() { __gmpq_init(q); __gmpq_set_si(q, 0, 1); }
    explicit Q(long x) : Q() { __gmpq_set_si(q, x, 1); }
    Q(const Q& x) : Q() { __gmpq_set(q, x.q); }
    Q& operator=(const Q& x) { if (this != &x) __gmpq_set(q, x.q); return *this; }
    ~Q() { __gmpq_clear(q); }
};
static Q operator+(const Q&a,const Q&b){Q r;__gmpq_add(r.q,a.q,b.q);__gmpq_canonicalize(r.q);return r;}
static Q operator-(const Q&a,const Q&b){Q r;__gmpq_sub(r.q,a.q,b.q);__gmpq_canonicalize(r.q);return r;}
static Q operator*(const Q&a,const Q&b){Q r;__gmpq_mul(r.q,a.q,b.q);__gmpq_canonicalize(r.q);return r;}
static Q operator/(const Q&a,const Q&b){Q r;__gmpq_div(r.q,a.q,b.q);__gmpq_canonicalize(r.q);return r;}
static bool zero(const Q&x){return __gmpq_cmp_ui(x.q,0,1)==0;}
static Q exact_double(double x){
    const std::uint64_t b=std::bit_cast<std::uint64_t>(x);const bool neg=(b>>63)!=0;
    const std::uint64_t e=(b>>52)&0x7ffULL;const std::uint64_t f=b&((1ULL<<52)-1ULL);
    if(e==0x7ffULL)throw std::runtime_error("non-finite input");
    std::int64_t m=e?static_cast<std::int64_t>((1ULL<<52)|f):static_cast<std::int64_t>(f);
    if(neg)m=-m;int p=e?static_cast<int>(e)-1023-52:-1074;Q r;__gmpq_set_si(r.q,m,1);
    if(p>=0)__gmpq_mul_2exp(r.q,r.q,static_cast<unsigned long>(p));else __gmpq_div_2exp(r.q,r.q,static_cast<unsigned long>(-p));return r;
}
struct Reading{double value{},residual{},stored_u{},sens[4]{},unit[4]{};};
struct Case{int id{},cell{},problem{},n{};std::string kind;double e{};std::vector<Reading> r;};
static std::vector<std::string> fields(const std::string&line){std::vector<std::string>v;std::size_t p=0;while(true){auto q=line.find('\t',p);v.push_back(line.substr(p,q==std::string::npos?q:q-p));if(q==std::string::npos)return v;p=q+1;}}
static double pd(const std::string&s){double x;auto r=std::from_chars(s.data(),s.data()+s.size(),x,std::chars_format::general);if(r.ec!=std::errc{}||r.ptr!=s.data()+s.size())throw std::runtime_error("bad double");return x;}
static std::map<int,Case> read_cases(const std::string&path){std::ifstream in(path);if(!in)throw std::runtime_error("cannot read inputs.tsv");std::map<int,Case>o;std::string l;while(std::getline(in,l)){if(l.empty()||l[0]=='#')continue;auto f=fields(l);if(f.size()!=18)throw std::runtime_error("bad input fields");int id=std::stoi(f[0]);auto&c=o[id];if(!c.id){c.id=id;c.kind=f[1];c.cell=std::stoi(f[2]);c.problem=std::stoi(f[3]);c.n=std::stoi(f[4]);c.e=pd(f[5]);c.r.resize(c.n);}int s=std::stoi(f[6]);auto&r=c.r.at(s);r.value=pd(f[7]);r.residual=pd(f[8]);r.stored_u=pd(f[9]);for(int k=0;k<4;++k)r.sens[k]=pd(f[10+k]);for(int k=0;k<4;++k)r.unit[k]=pd(f[14+k]);}return o;}
struct GLS{bool singular{};Q mean,variance;std::string u;};
static std::string mpfr_decimal(const Q&q,bool root){mpfr_t x,y;mpfr_init2(x,512);mpfr_set_q(x,q.q,MPFR_RNDN);if(root){mpfr_init2(y,512);mpfr_sqrt(y,x,MPFR_RNDN);}mpfr_ptr z=root?y:x;mpfr_exp_t e;char*s=mpfr_get_str(nullptr,&e,10,150,z,MPFR_RNDN);std::string d(s);mpfr_free_str(s);if(root)mpfr_clear(y);mpfr_clear(x);bool neg=!d.empty()&&d[0]=='-';if(neg)d.erase(0,1);if(e<=0)d="0."+std::string(static_cast<std::size_t>(-e),'0')+d;else if(static_cast<std::size_t>(e)<d.size())d=d.substr(0,static_cast<std::size_t>(e))+"."+d.substr(static_cast<std::size_t>(e));else d+=std::string(static_cast<std::size_t>(e)-d.size(),'0');return (neg?"-":"")+d;}
static GLS solve(const Case&c,bool stored_diag){const int n=c.n;std::vector<std::vector<Q>>a(n,std::vector<Q>(n+1,Q(0)));for(int i=0;i<n;++i)for(int j=0;j<n;++j){Q v(0);for(int k=0;k<4;++k)v=v+exact_double(c.r[i].sens[k])*exact_double(c.r[j].sens[k])*exact_double(c.r[i].unit[k])*exact_double(c.r[j].unit[k]);if(i==j)v=v+exact_double(c.r[i].residual);if(stored_diag&&i==j)v=exact_double(c.r[i].stored_u)*exact_double(c.r[i].stored_u);a[i][j]=v;a[i][n]=Q(1);}
    int rank=0;for(int col=0;col<n;++col){int p=-1;for(int r=rank;r<n;++r)if(!zero(a[r][col])){p=r;break;}if(p<0)continue;std::swap(a[rank],a[p]);Q pivot=a[rank][col];for(int j=col;j<=n;++j)a[rank][j]=a[rank][j]/pivot;for(int r=0;r<n;++r)if(r!=rank&&!zero(a[r][col])){Q f=a[r][col];for(int j=col;j<=n;++j)a[r][j]=a[r][j]-f*a[rank][j];}++rank;}
    if(rank<n)return GLS{true,Q(0),Q(0),"0"};std::vector<Q>w(n);for(int i=0;i<n;++i){int row=-1;for(int r=0;r<n;++r){Q one=a[r][i]-Q(1);if(zero(one)){row=r;break;}}if(row<0)throw std::runtime_error("pivot lost");w[i]=a[row][n];}Q denom(0),mean(0);for(const Q&x:w)denom=denom+x;for(int i=0;i<n;++i)mean=mean+w[i]*exact_double(c.r[i].value);mean=mean/denom;Q var=Q(1)/denom;return GLS{false,mean,var,mpfr_decimal(var,true)};}
static void emit(std::ofstream&out,const Case&c,int method,const GLS&g){out<<"REF\t"<<c.id<<'\t'<<c.kind<<'\t'<<c.cell<<'\t'<<c.problem<<'\t'<<c.n<<'\t'<<method<<'\t'<<(g.singular?"SINGULAR":"OK");if(!g.singular)out<<'\t'<<mpfr_decimal(g.mean,false)<<'\t'<<g.u;out<<'\n';}
int main(int argc,char**argv){if(argc!=3){std::cerr<<"usage: reference INPUTS_TSV OUTPUT_TSV\n";return 2;}auto cases=read_cases(argv[1]);std::ofstream out(argv[2]),alt(std::string(argv[2])+".stored_total_u.tsv");if(!out||!alt)throw std::runtime_error("cannot write reference outputs");out<<"# exact rational GLS via libgmp, 512-bit MPFR decimal rendering\n";alt<<"# exact rational GLS with diagonal replaced by stored total_u^2\n";for(const auto&[id,c]:cases){int m=c.n==2?2:(c.n==3?3:4);GLS exact=solve(c,false),stored=solve(c,true);for(int k=0;k<m;++k){emit(out,c,k,exact);emit(alt,c,k,stored);}}std::cout<<"REFERENCE cases="<<cases.size()<<" arithmetic=exact-GMP-rational-plus-MPFR-512-bit\n";}
