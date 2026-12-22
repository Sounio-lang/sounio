#include <algorithm>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

struct Ref { int id{},cell{},problem{},n{},method{}; std::string kind,status; long double mean{},u{}; bool singular{}; };
struct Sio { int id{},method{},status{}; double mean{},u{}; };
static std::vector<std::string> fields(const std::string&s){std::vector<std::string>v;std::size_t p=0;while(true){auto q=s.find('\t',p);v.push_back(s.substr(p,q==std::string::npos?q:q-p));if(q==std::string::npos)return v;p=q+1;}}
static double pd(const std::string&s){double x;auto r=std::from_chars(s.data(),s.data()+s.size(),x,std::chars_format::general);if(r.ec!=std::errc{}||r.ptr!=s.data()+s.size())throw std::runtime_error("bad SIO float");return x;}
static double bits_double(const std::string&s){long long signed_bits=std::stoll(s);return std::bit_cast<double>(static_cast<std::uint64_t>(signed_bits));}
static long double pld(const std::string&s){char*e=nullptr;long double x=std::strtold(s.c_str(),&e);if(!e||*e)throw std::runtime_error("bad reference float: "+s);return x;}
static std::map<long long,Ref> read_refs(const std::string&path){std::ifstream in(path);if(!in)throw std::runtime_error("cannot read reference");std::map<long long,Ref>o;std::string l;while(std::getline(in,l)){if(l.empty()||l[0]=='#')continue;auto f=fields(l);if(f.size()<8)throw std::runtime_error("bad REF");Ref r;r.id=std::stoi(f[1]);r.kind=f[2];r.cell=std::stoi(f[3]);r.problem=std::stoi(f[4]);r.n=std::stoi(f[5]);r.method=std::stoi(f[6]);r.status=f[7];r.singular=r.status=="SINGULAR";if(r.status=="OK"){if(f.size()<10)throw std::runtime_error("short OK REF");r.mean=pld(f[8]);r.u=pld(f[9]);}o[static_cast<long long>(r.id)*10+r.method]=r;}return o;}
static std::map<long long,Sio> read_sio(const std::string&path){std::ifstream in(path);if(!in)throw std::runtime_error("cannot read SIO output");std::map<long long,Sio>o;std::string l;while(std::getline(in,l)){if(l.empty()||l[0]=='#'||l.rfind("SIO\tcase",0)==0)continue;auto f=fields(l);if(f.size()!=6)throw std::runtime_error("bad SIO line");Sio s;s.id=std::stoi(f[1]);s.method=std::stoi(f[2]);s.status=std::stoi(f[3]);s.mean=bits_double(f[4]);s.u=bits_double(f[5]);o[static_cast<long long>(s.id)*10+s.method]=s;}return o;}
static std::map<int,std::vector<std::string>> read_bits(const std::string&path){std::ifstream in(path);std::map<int,std::vector<std::string>>o;std::string l;while(std::getline(in,l)){if(l.empty()||l[0]=='#')continue;auto f=fields(l);o[std::stoi(f[0])].push_back(l);}return o;}
static std::string method(int m){return m==0?"seq":m==1?"joint2":m==2?"joint3":"joint4";}
struct Row{Ref r;Sio s;long double ratio{},u_ratio{},alt_ratio{};};
int main(int argc,char**argv){
 if(argc!=6){std::cerr<<"usage: analyze REFERENCE REFERENCE_STORED SIO_OUT INPUT_BITS REPORT\n";return 2;}
 auto ex=read_refs(argv[1]); auto alt=read_refs(argv[2]); auto so=read_sio(argv[3]); auto ib=read_bits(argv[4]); std::ofstream out(argv[5]);if(!out)throw std::runtime_error("cannot write report");
 std::vector<Row>rows;using K=std::tuple<int,int,int>;std::map<K,int>total,eligible,above,singular,alt_nonfinite;std::map<K,std::map<int,int>>statuses;std::map<K,long double>worst,worst_u;
 for(const auto&[key,r]:ex){auto si=so.find(key);if(si==so.end())throw std::runtime_error("missing SIO row");auto ai=alt.find(key);if(ai==alt.end())throw std::runtime_error("missing stored ref");K k={r.cell,r.n,r.method};++total[k];++statuses[k][si->second.status];if(r.singular){++singular[k];continue;}if(si->second.status!=0)continue;++eligible[k];long double ratio=std::fabs(static_cast<long double>(si->second.mean)-r.mean)/r.u;long double ur=std::fabs(static_cast<long double>(si->second.u)-r.u)/r.u;long double ar=0;if(ai->second.status=="OK")ar=std::fabs(static_cast<long double>(si->second.mean)-ai->second.mean)/ai->second.u;else ++alt_nonfinite[k];if(ratio>0.01L)++above[k];if(!worst.count(k)||ratio>worst[k])worst[k]=ratio;if(!worst_u.count(k)||ur>worst_u[k])worst_u[k]=ur;rows.push_back(Row{r,si->second,ratio,ur,ar});}
 out<<"L5-JOINT-NEAR-IDENTICAL REPORT\nclassification=OBSERVED measurements; exact GLS and arithmetic are ESTABLISHED for these inputs; causal attribution is INFERRED\nthreshold=abs(sounio_mean-exact_mean)/exact_u > 0.01\nmethod_scope=method0 fuse_seq is reported only for n=2; joint2/joint3/joint4 reference the first 2/3/4 readings respectively\ncomparison_output=Sounio mean and u are exact binary64 bit patterns, not print_f64 decimals\n";
 out<<"cell\tn\tmethod\ttotal\tstatus0_eligible\tabove_1pct\tshare\tworst_ratio\tworst_u_relative_error\tstatus_counts\texact_singular\tstored_diag_nonfinite\n";
 for(const auto&[k,_]:total){const int c=std::get<0>(k),n=std::get<1>(k),m=std::get<2>(k);double share=eligible[k]?static_cast<double>(above[k])/eligible[k]:0.0;out<<c<<'\t'<<n<<'\t'<<method(m)<<'\t'<<total[k]<<'\t'<<eligible[k]<<'\t'<<above[k]<<'\t'<<std::setprecision(10)<<share<<'\t'<<worst[k]<<'\t'<<worst_u[k]<<'\t';bool first=true;for(auto [st,cnt]:statuses[k]){if(!first)out<<',';first=false;out<<st<<':'<<cnt;}out<<'\t'<<singular[k]<<'\t'<<alt_nonfinite[k]<<'\n';}
 out<<"\nhand_made\n";for(const auto&[key,r]:ex)if(r.kind=="hand"){auto si=so.find(key);out<<r.id<<'\t'<<r.n<<'\t'<<method(r.method)<<"\tstatus="<<si->second.status;if(!r.singular&&si->second.status==0)out<<"\tratio="<<std::setprecision(20)<<std::fabs(static_cast<long double>(si->second.mean)-r.mean)/r.u;out<<'\n';}
 out<<"\nstatus_totals\n";std::map<int,int>st;for(const auto&[k,v]:statuses)for(auto [code,cnt]:v)st[code]+=cnt;for(auto [code,cnt]:st)out<<"status="<<code<<" count="<<cnt<<'\n';int sn=0;for(auto[k,v]:singular)sn+=v;out<<"exact_singular_total="<<sn<<'\n';
 std::sort(rows.begin(),rows.end(),[](const Row&a,const Row&b){return a.ratio>b.ratio;});out<<"\nTOP_REPRODUCERS\n";for(int i=0;i<std::min<int>(3,rows.size());++i){const auto&x=rows[i];out<<"rank="<<i+1<<" case="<<x.r.id<<" cell="<<x.r.cell<<" n="<<x.r.n<<" method="<<method(x.r.method)<<" status="<<x.s.status<<" ratio="<<std::setprecision(20)<<x.ratio<<" alt_ratio="<<x.alt_ratio<<'\n'<<"exact_bits_inputs:\n";for(const auto&l:ib[x.r.id])out<<l<<'\n';}
 long double maxalt=0;int changed=0,nonfinite=0;for(const auto&x:rows){maxalt=std::max(maxalt,x.alt_ratio);if((x.ratio>0.01L)!=(x.alt_ratio>0.01L))++changed;}for(const auto&[k,v]:alt_nonfinite)nonfinite+=v;out<<"\nSTORED_TOTAL_U_CONCLUSION\nmax_ratio_against_stored_total_u_reference="<<maxalt<<"\nnonfinite_stored_diagonal_rows="<<nonfinite<<"\nclassification="<<(changed?"OBSERVED: threshold classification changed in "+std::to_string(changed)+" rows":"OBSERVED: no finite-row threshold classification changed")<<'\n';
}
