#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>
#include <cstdint>
#include <bit>
static std::vector<std::string> f(const std::string& s){std::vector<std::string>o;std::size_t p=0;for(;;){auto q=s.find('\t',p);o.push_back(s.substr(p,q==std::string::npos?q:q-p));if(q==std::string::npos)return o;p=q+1;}}
static std::uint64_t bits(const std::string& s){return static_cast<std::uint64_t>(std::stoll(s));}
struct Ex{int status{};std::uint64_t mean{},u{};bool positive{};};
struct Out{int perm{},status{};std::uint64_t mean{},u{};};
int main(int argc,char**argv){
 if(argc!=4)return 2;
 std::ifstream exf(argv[1]),outf(argv[2]);std::string l;std::map<int,Ex> ex;
 while(std::getline(exf,l)){if(l.empty()||l[0]=='#')continue;auto a=f(l);if(a.size()<13)continue;int id=std::stoi(a[0]);Ex e;e.status=std::stoi(a[4]);e.mean=std::stoull(a[10].substr(2),nullptr,16);e.u=std::stoull(a[12].substr(2),nullptr,16);e.positive=a[11]!="0";ex[id]=e;}
 std::map<int,std::vector<Out>> rows;int parse_bad=0;
 while(std::getline(outf,l)){if(l.empty()||l.rfind("OUT\t",0)!=0)continue;auto a=f(l);if(a.size()<9){++parse_bad;continue;}int id=std::stoi(a[1]);Out o;o.perm=std::stoi(a[2]);o.status=std::stoi(a[3]);if(o.status==0){o.mean=bits(a[6]);o.u=bits(a[8]);}rows[id].push_back(o);}
 int missing=0, wrong=0, zero_u=0, order=0;std::ofstream report(argv[3]);
 for(int id=1;id<=1069;++id){if(!rows.count(id)||rows[id].empty()){++missing;report<<"FLAG case="<<id<<" reason=missing output\n";continue;} if(id>=889&&id<=894){const auto&e=ex[id];for(const auto&o:rows[id])if(o.status!=e.status||o.mean!=e.mean||o.u!=e.u){++wrong;report<<"FLAG case="<<id<<" reason=889-894 exact output mismatch\n";break;}} for(const auto&o:rows[id])if(ex[id].positive&&o.status==0&&o.u==0){++zero_u;report<<"FLAG case="<<id<<" reason=positive exact u returned zero with status 0\n";break;} if(id==963){const auto&v=rows[id];for(std::size_t i=1;i<v.size();++i)if(v[i].status!=v[0].status||v[i].mean!=v[0].mean||v[i].u!=v[0].u){++order;report<<"FLAG case=963 reason=order-dependent output\n";break;}}
 }
 report<<"TOTAL_CASES=1069\nMISSING_OUTPUT="<<missing<<"\nEXACT_889_894_FLAGS="<<wrong<<"\nPOSITIVE_U_ZERO_FLAGS="<<zero_u<<"\nCASE_963_ORDER_FLAGS="<<order<<"\nPARSE_FLAGS="<<parse_bad<<"\n";
 report<<"remaining_flags="<<(missing+wrong+zero_u+order+parse_bad)<<"\n";
 if(missing||wrong||zero_u||order||parse_bad) return 1;
 return 0;
}
