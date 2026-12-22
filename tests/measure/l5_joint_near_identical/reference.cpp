#include <boost/multiprecision/cpp_dec_float.hpp>
#include <boost/multiprecision/cpp_int.hpp>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using boost::multiprecision::cpp_dec_float_200;
using boost::multiprecision::cpp_int;

static cpp_int abs_i(cpp_int x) { return x < 0 ? -x : x; }
static cpp_int gcd_i(cpp_int a, cpp_int b) {
    a = abs_i(a); b = abs_i(b);
    while (b != 0) { cpp_int t = a % b; a = b; b = t; }
    return a;
}
struct Rat {
    cpp_int n{0}, d{1};
    Rat() = default; Rat(long long x) : n(x), d(1) {}
    Rat(cpp_int nn, cpp_int dd = 1) : n(std::move(nn)), d(std::move(dd)) { norm(); }
    void norm() {
        if (d == 0) throw std::runtime_error("zero rational denominator");
        if (d < 0) { n=-n; d=-d; }
        if (n == 0) { d=1; return; }
        const cpp_int g=gcd_i(n,d); n/=g; d/=g;
    }
    bool zero() const { return n == 0; }
};
static Rat operator+(const Rat&a,const Rat&b){return Rat(a.n*b.d+b.n*a.d,a.d*b.d);}
static Rat operator-(const Rat&a,const Rat&b){return Rat(a.n*b.d-b.n*a.d,a.d*b.d);}
static Rat operator*(const Rat&a,const Rat&b){return Rat(a.n*b.n,a.d*b.d);}
static Rat operator/(const Rat&a,const Rat&b){return Rat(a.n*b.d,a.d*b.n);}
static std::string cppstr(const cpp_int& x){return x.convert_to<std::string>();}
static cpp_dec_float_200 dec_rat(const Rat&r){return cpp_dec_float_200(cppstr(r.n))/cpp_dec_float_200(cppstr(r.d));}

static Rat exact_double(double x) {
    const std::uint64_t b=std::bit_cast<std::uint64_t>(x);
    const bool neg=(b>>63)!=0; const std::uint64_t e=(b>>52)&0x7ffULL;
    const std::uint64_t f=b&((1ULL<<52)-1ULL);
    if(e==0x7ffULL) throw std::runtime_error("non-finite input");
    cpp_int m; int p;
    if(e==0){m=f;p=-1074;} else {m=(1ULL<<52)|f;p=static_cast<int>(e)-1023-52;}
    if(neg)m=-m; if(p>=0)return Rat(m<<p); return Rat(m,cpp_int(1)<<(-p));
}
struct Reading{double value{},residual{},stored_u{},sens[4]{},unit[4]{};};
struct Case{int id{},cell{},problem{},n{};std::string kind;double e{};std::vector<Reading> r;};
static std::vector<std::string> fields(const std::string& line){
    std::vector<std::string> v;std::size_t p=0;while(true){std::size_t q=line.find('\t',p);v.push_back(line.substr(p,q==std::string::npos?q:q-p));if(q==std::string::npos)return v;p=q+1;}
}
static double pd(const std::string&s){double x;auto r=std::from_chars(s.data(),s.data()+s.size(),x,std::chars_format::general);if(r.ec!=std::errc{}||r.ptr!=s.data()+s.size())throw std::runtime_error("bad double");return x;}
static std::map<int,Case> read_cases(const std::string&path){
    std::ifstream in(path);if(!in)throw std::runtime_error("cannot read inputs.tsv");std::map<int,Case> out;std::string line;
    while(std::getline(in,line)){if(line.empty()||line[0]=='#')continue;auto f=fields(line);if(f.size()!=18)throw std::runtime_error("bad field count");int id=std::stoi(f[0]);auto&c=out[id];if(!c.id){c.id=id;c.kind=f[1];c.cell=std::stoi(f[2]);c.problem=std::stoi(f[3]);c.n=std::stoi(f[4]);c.e=pd(f[5]);c.r.resize(c.n);}int s=std::stoi(f[6]);auto&r=c.r.at(s);r.value=pd(f[7]);r.residual=pd(f[8]);r.stored_u=pd(f[9]);for(int k=0;k<4;++k)r.sens[k]=pd(f[10+k]);for(int k=0;k<4;++k)r.unit[k]=pd(f[14+k]);}
    return out;
}
struct GLS{bool singular{};Rat mean,variance;cpp_dec_float_200 u;};
static GLS solve(const Case&c,bool stored_diag){
    const int n=c.n;std::vector<std::vector<Rat>>a(n,std::vector<Rat>(n+1,Rat(0)));
    for(int i=0;i<n;++i)for(int j=0;j<n;++j){Rat v(0);for(int k=0;k<4;++k)v=v+exact_double(c.r[i].sens[k])*exact_double(c.r[j].sens[k])*exact_double(c.r[i].unit[k])*exact_double(c.r[j].unit[k]);if(i==j)v=v+exact_double(c.r[i].residual);if(stored_diag&&i==j)v=exact_double(c.r[i].stored_u)*exact_double(c.r[i].stored_u);a[i][j]=v;a[i][n]=Rat(1);}
    int rank=0;for(int col=0;col<n;++col){int pivot=-1;for(int row=rank;row<n;++row)if(!a[row][col].zero()){pivot=row;break;}if(pivot<0)continue;std::swap(a[rank],a[pivot]);Rat p=a[rank][col];for(int j=col;j<=n;++j)a[rank][j]=a[rank][j]/p;for(int row=0;row<n;++row)if(row!=rank&&!a[row][col].zero()){Rat q=a[row][col];for(int j=col;j<=n;++j)a[row][j]=a[row][j]-q*a[rank][j];}++rank;}
    if(rank<n)return GLS{true,Rat(0),Rat(0),cpp_dec_float_200(0)};
    std::vector<Rat>w(n);for(int i=0;i<n;++i){int row=-1;for(int r=0;r<n;++r)if(a[r][i].n==1&&a[r][i].d==1){row=r;break;}if(row<0)throw std::runtime_error("pivot lost");w[i]=a[row][n];}
    Rat denom(0),mean(0);for(const Rat&x:w)denom=denom+x;for(int i=0;i<n;++i)mean=mean+w[i]*exact_double(c.r[i].value);mean=mean/denom;Rat variance=Rat(1)/denom;return GLS{false,mean,variance,sqrt(dec_rat(variance))};
}
static void emit(std::ofstream&out,const Case&c,int method,const GLS&g){out<<"REF\t"<<c.id<<'\t'<<c.kind<<'\t'<<c.cell<<'\t'<<c.problem<<'\t'<<c.n<<'\t'<<method<<'\t'<<(g.singular?"SINGULAR":"OK");if(!g.singular)out<<'\t'<<std::setprecision(100)<<dec_rat(g.mean)<<'\t'<<g.u;out<<'\n';}
int main(int argc,char**argv){if(argc!=3){std::cerr<<"usage: reference INPUTS_TSV OUTPUT_TSV\n";return 2;}auto cases=read_cases(argv[1]);std::ofstream out(argv[2]),alt(std::string(argv[2])+".stored_total_u.tsv");if(!out||!alt)throw std::runtime_error("cannot write reference outputs");out<<"# exact rational GLS; cpp_dec_float_200 rendering (>660 bits)\n";alt<<"# exact rational GLS with diagonal replaced by stored total_u^2\n";for(const auto&[id,c]:cases){int m=c.n==2?2:(c.n==3?3:4);for(int k=0;k<m;++k){emit(out,c,k,solve(c,false));emit(alt,c,k,solve(c,true));}}std::cout<<"REFERENCE cases="<<cases.size()<<" arithmetic=exact-rational-plus-cpp_dec_float_200\n";}
