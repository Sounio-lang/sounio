#include <boost/multiprecision/cpp_dec_float.hpp>
#include <algorithm>
#include <charconv>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

using boost::multiprecision::cpp_dec_float_200;
struct Ref { int id{}, cell{}, problem{}, n{}, method{}; std::string kind, status; cpp_dec_float_200 mean{}, u{}; bool singular{}; };
struct Sio { int id{}, method{}, status{}; double mean{}, u{}; };
static std::vector<std::string> flds(const std::string&s){std::vector<std::string>v;std::size_t p=0;while(true){auto q=s.find('\t',p);v.push_back(s.substr(p,q==std::string::npos?q:q-p));if(q==std::string::npos)return v;p=q+1;}}
static double pd(const std::string&s){double x;auto r=std::from_chars(s.data(),s.data()+s.size(),x,std::chars_format::general);if(r.ec!=std::errc{}||r.ptr!=s.data()+s.size())throw std::runtime_error("bad Sounio float: "+s);return x;}
static std::map<long long,Ref> refs(const std::string&path){std::ifstream in(path);if(!in)throw std::runtime_error("cannot read refs");std::map<long long,Ref>o;std::string l;while(std::getline(in,l)){if(l.empty()||l[0]=='#')continue;auto f=flds(l);if(f.size()<8)throw std::runtime_error("bad REF");Ref r;r.id=std::stoi(f[1]);r.kind=f[2];r.cell=std::stoi(f[3]);r.problem=std::stoi(f[4]);r.n=std::stoi(f[5]);r.method=std::stoi(f[6]);r.status=f[7];r.singular=r.status=="SINGULAR";if(!r.singular){r.mean=cpp_dec_float_200(f[8]);r.u=cpp_dec_float_200(f[9]);}o[static_cast<long long>(r.id)*10+r.method]=r;}return o;}
static std::map<long long,Sio> sios(const std::string&path){std::ifstream in(path);if(!in)throw std::runtime_error("cannot read SIO output");std::map<long long,Sio>o;std::string l;while(std::getline(in,l)){if(l.empty()||l[0]=='#'||l.rfind("SIO\tcase",0)==0)continue;auto f=flds(l);if(f.size()!=6)throw std::runtime_error("bad SIO line: "+l);Sio s;s.id=std::stoi(f[1]);s.method=std::stoi(f[2]);s.status=std::stoi(f[3]);s.mean=pd(f[4]);s.u=pd(f[5]);o[static_cast<long long>(s.id)*10+s.method]=s;}return o;}
static std::map<int,std::vector<std::string>> input_bits(const std::string&path){std::ifstream in(path);std::map<int,std::vector<std::string>>o;std::string l;while(std::getline(in,l)){if(l.empty()||l[0]=='#')continue;auto f=flds(l);o[std::stoi(f[0])].push_back(l);}return o;}
static std::string name(int m){return m==0?"seq":m==1?"joint2":m==2?"joint3":"joint4";}
struct Row {Ref r;Sio s;cpp_dec_float_200 ratio{},alt_ratio{};};
int main(int argc,char**argv){
    if(argc!=6){std::cerr<<"usage: analyze REFERENCE REFERENCE_STORED SIO_OUT INPUT_BITS REPORT\n";return 2;}
    auto exact=refs(argv[1]);auto stored=refs(argv[2]);auto sio=sios(argv[3]);auto ib=input_bits(argv[4]);std::ofstream out(argv[5]);if(!out)throw std::runtime_error("cannot write report");
    std::vector<Row> rows;std::map<std::tuple<int,int,int>,int> total,eligible,above,refusals;std::map<std::tuple<int,int,int>,cpp_dec_float_200>worst;std::map<std::tuple<int,int,int>,std::map<int,int>> status_counts;std::map<std::tuple<int,int,int>,int> singular;
    for(const auto&[key,r]:exact){auto it=sio.find(key);if(it==sio.end())throw std::runtime_error("missing SIO row");const Sio&s=it->second;auto ar=stored.find(key);if(ar==stored.end())throw std::runtime_error("missing stored ref");
        const auto cell=std::make_tuple(r.cell,r.n,r.method);total[cell]++;status_counts[cell][s.status]++;
        if(r.singular){singular[cell]++;continue;} if(s.status!=0){refusals[cell]++;continue;}
        ++eligible[cell];cpp_dec_float_200 sm(s.mean),su(s.u);cpp_dec_float_200 ratio=abs(sm-r.mean)/r.u;cpp_dec_float_200 alt_ratio=abs(sm-ar->second.mean)/ar->second.u; if(ratio>cpp_dec_float_200("0.01"))above[cell]++;if(!worst.count(cell)||ratio>worst[cell])worst[cell]=ratio;rows.push_back(Row{r,s,ratio,alt_ratio});
    }
    out<<"L5-JOINT-NEAR-IDENTICAL REPORT\n";
    out<<"classification=OBSERVED measurements; exact GLS and arithmetic implementation are ESTABLISHED for the generated inputs; causal code attribution remains INFERRED unless stated otherwise\n";
    out<<"threshold=abs(sounio_mean-exact_mean)/exact_u > 0.01\n";
    out<<"cell\tn\tmethod\ttotal\tstatus0_eligible\tabove_1pct\tshare\tworst_ratio\trefusals_by_status\tsingular_exact\n";
    for(int cell=0;cell<8;++cell)for(int n=2;n<=4;++n)for(int m=0;m<=3;++m){auto k=std::make_tuple(cell,n,m);if(!total.count(k))continue;double share=eligible[k]?static_cast<double>(above[k])/eligible[k]:0.0;out<<cell<<'\t'<<n<<'\t'<<name(m)<<'\t'<<total[k]<<'\t'<<eligible[k]<<'\t'<<above[k]<<'\t'<<std::setprecision(10)<<share<<'\t'<<(worst.count(k)?worst[k]:cpp_dec_float_200(0))<<'\t';bool first=true;for(const auto&[st,cnt]:status_counts[k]){if(!first)out<<',';first=false;out<<st<<':'<<cnt;}out<<'\t'<<singular[k]<<'\n';}
    out<<"\nhand_made\n";for(const auto&[key,r]:exact)if(r.kind=="hand"){auto it=sio.find(key);if(it==sio.end())continue;out<<r.id<<'\t'<<r.n<<'\t'<<name(r.method)<<"\tstatus="<<it->second.status;if(!r.singular&&it->second.status==0)out<<"\tratio="<<std::setprecision(60)<<abs(cpp_dec_float_200(it->second.mean)-r.mean)/r.u;out<<'\n';}
    out<<"\nstatus_totals\n";std::map<int,int>st;for(const auto&[k,v]:status_counts)for(const auto&[code,cnt]:v)st[code]+=cnt;for(auto [code,cnt]:st)out<<"status="<<code<<" count="<<cnt<<'\n';int sing=0;for(auto[k,v]:singular)sing+=v;out<<"exact_singular_total="<<sing<<'\n';
    std::sort(rows.begin(),rows.end(),[](const Row&a,const Row&b){return a.ratio>b.ratio;});out<<"\nTOP_REPRODUCERS\n";const int top=std::min<int>(3,rows.size());for(int i=0;i<top;++i){const Row&x=rows[i];out<<"rank="<<i+1<<" case="<<x.r.id<<" cell="<<x.r.cell<<" n="<<x.r.n<<" method="<<name(x.r.method)<<" status="<<x.s.status<<" ratio="<<std::setprecision(60)<<x.ratio<<" alt_ratio="<<x.alt_ratio<<'\n';out<<"exact_bits_inputs:\n";for(const auto&line:ib[x.r.id])out<<line<<'\n';}
    out<<"\nSTORED_TOTAL_U_CONCLUSION\n";cpp_dec_float_200 maxd=0;int changed=0;for(const Row&x:rows){if(x.alt_ratio>maxd)maxd=x.alt_ratio;if((x.ratio>cpp_dec_float_200("0.01"))!=(x.alt_ratio>cpp_dec_float_200("0.01")))++changed;}out<<"max_ratio_against_stored_total_u_reference="<<maxd<<"\n";out<<"classification="<<(changed==0?"OBSERVED: no threshold-cell classification changed":"OBSERVED: threshold classification changed in "+std::to_string(changed)+" rows")<<"\n";
}
