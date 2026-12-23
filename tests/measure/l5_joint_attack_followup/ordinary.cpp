#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <stdexcept>
#include <tuple>
#include <vector>
#include <gmpxx.h>

struct Reading { double value{}, residual{}; std::map<int,double> amp; };
struct Case { int id{}, n{}; bool shared{}; std::vector<Reading> r; };
using Q = mpq_class;

static Q qd(double x) { Q q; mpq_set_d(q.get_mpq_t(), x); return q; }
static std::string d(double x) {
    char b[128];
    auto r = std::to_chars(b, b + sizeof(b), x, std::chars_format::general,
                           std::numeric_limits<double>::max_digits10);
    if (r.ec != std::errc{}) throw std::runtime_error("to_chars");
    std::string s(b, r.ptr);
    if (s.find('.') == std::string::npos && s.find('e') == std::string::npos &&
        s.find('E') == std::string::npos) s += ".0";
    return s;
}
static std::vector<std::vector<int>> perms(int n) {
    std::vector<int> p(n); std::iota(p.begin(), p.end(), 0);
    std::vector<std::vector<int>> out;
    do { out.push_back(p); } while (std::next_permutation(p.begin(), p.end()));
    return out;
}
static Q covariance(const Case& c, int i, int j) {
    Q out = qd(0.0);
    for (const auto& [id, a] : c.r[i].amp) {
        auto it = c.r[j].amp.find(id);
        if (it != c.r[j].amp.end()) out += qd(a) * qd(it->second);
    }
    return out;
}
static Q exact_mean(const Case& c, const std::vector<int>& order, Q* var) {
    int n = c.n;
    std::vector<std::vector<Q>> a(n, std::vector<Q>(n + 1, qd(0.0)));
    for (int i=0;i<n;++i) {
        for (int j=0;j<n;++j) a[i][j] = covariance(c, order[i], order[j]);
        a[i][i] += qd(c.r[order[i]].residual);
        a[i][n] = qd(1.0);
    }
    for (int col=0; col<n; ++col) {
        int pivot=col;
        while (pivot<n && a[pivot][col]==0) ++pivot;
        if (pivot==n) throw std::runtime_error("singular ordinary case");
        std::swap(a[col], a[pivot]);
        Q p=a[col][col];
        for (int j=col;j<=n;++j) a[col][j] /= p;
        for (int i=0;i<n;++i) if (i!=col && a[i][col]!=0) {
            Q f=a[i][col];
            for (int j=col;j<=n;++j) a[i][j] -= f*a[col][j];
        }
    }
    Q sum=qd(0.0), mean=qd(0.0);
    for (int i=0;i<n;++i) { sum += a[i][n]; mean += a[i][n] * qd(c.r[order[i]].value); }
    *var = qd(1.0)/sum;
    return mean/sum;
}
static long double qld(const Q& q) {
    return static_cast<long double>(mpq_get_d(q.get_mpq_t()));
}
static void emit_header(std::ofstream& out) {
    out << "use epistemic::correlation::{correlated_independent, correlated_from_source, combine_correlated, correlated_set_residual, correlated_variance}\n";
    out << "use epistemic::fusion_identity::{Fused, fusion_observation, fuse_seq, fuse_joint2, fuse_joint3, fuse_joint4}\n\n";
    out << "fn independent(value: f64, u: f64) -> CorrelatedValue { correlated_independent(value, u, 1.0) }\n";
    out << "fn shared(value: f64, residual: f64, common: f64, own: f64, own_id: i64) -> CorrelatedValue with Mut, Div, Panic {\n";
    out << "    let z = correlated_from_source(0.0, 1, 1.0, 1.0)\n";
    out << "    let q = correlated_from_source(0.0, own_id, 1.0, 1.0)\n";
    out << "    var cv = combine_correlated(z, q, 1.0, common, 0.0)\n";
    out << "    cv = combine_correlated(cv, q, 0.0, own, value)\n";
    out << "    cv.value = value\n";
    out << "    correlated_set_residual(cv, residual)\n";
    out << "}\n";
    out << "fn emit(case_id: i64, perm: i64, method: i64, r: Fused) with IO, Mut, Div, Panic {\n";
    out << R"(    print("ORD\t"); print_int(case_id); print("\t"); print_int(perm); print("\t"); print_int(method); print("\t"); print_int(r.status); print("\t")
    if r.status == 0 { print_int(f64_to_bits(r.cv.value)); print("\t"); print_int(f64_to_bits(sqrt(correlated_variance(r.cv)))) } else { print("0\t0") }
    print("\n")
}

fn main() -> i32 with IO, Mut, Div, Panic {
)";
}
static void emit_case(std::ofstream& out, const Case& c) {
    for (int i=0;i<c.n;++i) {
        const Reading& r=c.r[i];
        out << "    let a" << c.id << "_" << i << " = fusion_observation(" << c.id*10+i << ", ";
        if (!c.shared) out << "independent(" << d(r.value) << "," << d(std::sqrt(r.amp.begin()->second*r.amp.begin()->second + r.residual)) << ")";
        else {
            double common=r.amp.at(1), own=0.0; for (const auto& [id,a]:r.amp) if(id!=1) own=a;
            out << "shared(" << d(r.value) << "," << d(r.residual) << "," << d(common) << "," << d(own) << "," << 1000000+c.id*10+i << ")";
        }
        out << ")\n";
    }
    auto ps=perms(c.n);
    for (std::size_t pi=0;pi<ps.size();++pi) {
        const auto& p=ps[pi];
        auto arg=[&](int k){ return "a"+std::to_string(c.id)+"_"+std::to_string(p[k]); };
        if(c.n==2) {
            out << "    emit("<<c.id<<","<<pi<<",0,fuse_seq("<<arg(0)<<","<<arg(1)<<"))\n";
            out << "    emit("<<c.id<<","<<pi<<",1,fuse_joint2("<<arg(0)<<","<<arg(1)<<"))\n";
        } else if(c.n==3) out << "    emit("<<c.id<<","<<pi<<",2,fuse_joint3("<<arg(0)<<","<<arg(1)<<","<<arg(2)<<"))\n";
        else out << "    emit("<<c.id<<","<<pi<<",3,fuse_joint4("<<arg(0)<<","<<arg(1)<<","<<arg(2)<<","<<arg(3)<<"))\n";
    }
}
static void generate(const std::string& dir) {
    namespace fs=std::filesystem; fs::create_directories(dir);
    std::mt19937_64 gen(0x6c355f4f4f524449ULL);
    auto u01=[&](){return (static_cast<double>(gen()>>11)+0.5)/9007199254740992.0;};
    auto logu=[&](double lo,double hi){return std::exp(lo+(hi-lo)*u01());};
    std::vector<Case> cases; int id=1000;
    for(int n=2;n<=4;++n) for(int k=0;k<700;++k) {
        Case c; c.id=id++; c.n=n; c.shared=(k%2)==1;
        double center=logu(0.0, std::log(1.0e12));
        for(int i=0;i<n;++i) {
            Reading r; r.value=center*(0.9+0.2*u01());
            if(c.shared) {
                double common=logu(-6.0,6.0)*std::pow(10.0, 8.0*u01());
                double own=common*logu(std::log(1.0e-3), std::log(1.0e1));
                double sign=(i%2)?-1.0:1.0; r.amp[1]=sign*common; r.amp[1000000+c.id*10+i]=own;
                r.residual=(0.01*common)*(0.01*common);
            } else {
                double u=logu(-6.0,6.0)*std::pow(10.0, 8.0*u01());
                r.amp[1000000+c.id*10+i]=u; r.residual=0.0;
            }
            c.r.push_back(r);
        }
        cases.push_back(c);
    }
    std::ofstream refs(dir+"/reference.tsv");
    refs<<"# case method mean_num mean_den var_num var_den effect\n";
    std::vector<std::ofstream> files;
    for(int shard=0;shard<21;++shard) { files.emplace_back(dir+"/ordinary_"+std::to_string(shard)+".sio"); emit_header(files.back()); }
    for(std::size_t ci=0;ci<cases.size();++ci) {
        Case& c=cases[ci]; auto ps=perms(c.n); std::vector<int> base(c.n); std::iota(base.begin(),base.end(),0);
        Q var, mean=exact_mean(c,base,&var);
        long double effect=0.0L;
        for(int mask=0;mask<(1<<c.n);++mask) {
            Case pert=c;
            for(int i=0;i<c.n;++i) {
                double nv=std::nextafter(c.r[i].value,(mask&(1<<i))?INFINITY:-INFINITY);
                pert.r[i].value=nv;
            }
            Q pv, pm=exact_mean(pert,base,&pv);
            effect=std::max(effect,std::fabs(qld(pm-mean)));
        }
        refs<<c.id<<" "<<(c.n==2?0:c.n-1)<<" "<<mean.get_num()<<" "<<mean.get_den()<<" "<<var.get_num()<<" "<<var.get_den()<<" "<<std::setprecision(30)<<effect<<"\n";
        emit_case(files[ci/100],c);
    }
    for(auto& f:files) f<<R"(    println("ORD\tcase\tperm\tmethod\tstatus\tmean\tu")
    return 0
}
)";
}
struct Ref { long double mean{},u{},effect{}; };
static long long key(int id,int method){return static_cast<long long>(id)*10+method;}
static void analyze(const std::string& refp,const std::string& outp,const std::string& report) {
    std::ifstream rf(refp); std::map<long long,Ref> refs; std::string line;
    while(std::getline(rf,line)){if(line.empty()||line[0]=='#')continue; std::istringstream s(line);int id,m;std::string mn,md,vn,vd;long double e;s>>id>>m>>mn>>md>>vn>>vd>>e; long double mean=std::stold(mn)/std::stold(md), var=std::stold(vn)/std::stold(vd);refs[key(id,m)]={mean,std::sqrt(var),e};}
    std::ifstream in(outp); std::map<std::tuple<int,int>,std::vector<std::array<long long,4>>> rows; int refusals=0,missing=0,mean_bad=0,u_bad=0,order_bad=0; std::string l;
    while(std::getline(in,l)){if(l.empty()||l.rfind("ORD\tcase",0)==0)continue;std::istringstream s(l);std::string tag;int id,p,m,st;long long mb,ub;s>>tag>>id>>p>>m>>st>>mb>>ub;rows[{id,m}].push_back({p,st,mb,ub});}
    std::ofstream out(report); out<<"ordinary_family=2000_cases_exact_GMP_rational_reference\n";
    for(const auto& [rk,v]:rows) {
        int id=std::get<0>(rk),m=std::get<1>(rk); auto it=refs.find(key(id,m)); if(it==refs.end()){++missing;continue;}
        auto sorted=v; std::sort(sorted.begin(),sorted.end()); if(sorted.size()!=static_cast<size_t>(m==0?2:m==1?2:m==2?6:24)){++missing;continue;}
        for(const auto& row:sorted){int st=row[1];if(st!=0){++refusals;continue;} double md=std::bit_cast<double>(static_cast<unsigned long long>(row[2]));double ud=std::bit_cast<double>(static_cast<unsigned long long>(row[3]));auto r=it->second;long double err=std::fabs(static_cast<long double>(md)-r.mean);if(err>r.effect&&err>1e-12L*r.u)++mean_bad;if(std::fabs(static_cast<long double>(ud)-r.u)/r.u>1e-9L)++u_bad;}
        for(std::size_t i=1;i<sorted.size();++i)if(sorted[i][1]!=sorted[0][1]||sorted[i][2]!=sorted[0][2]||sorted[i][3]!=sorted[0][3]){++order_bad;break;}
    }
    out<<"missing="<<missing<<" refusals="<<refusals<<" mean_bad="<<mean_bad<<" u_bad="<<u_bad<<" order_bad="<<order_bad<<"\n";
    out<<"criteria=mean_error<=max_16_value_ulp_effect_or_1e-12u; u_rel<=1e-9; status=0; bit-identical-all-orders\n";
}
int main(int argc,char**argv){try{if(argc<3)return 2;if(std::string(argv[1])=="generate"){generate(argv[2]);return 0;}if(std::string(argv[1])=="analyze"){if(argc!=5)return 2;analyze(argv[2],argv[3],argv[4]);return 0;}return 2;}catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}}
