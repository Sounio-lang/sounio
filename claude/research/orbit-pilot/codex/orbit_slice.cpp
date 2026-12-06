// Linux Madaros ELF64 mapped intervals. Map ordering is IR slot ordering.
#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

using namespace std;
using u32 = uint32_t;
using u64 = uint64_t;
static void require(bool ok, string why) { if (!ok) throw runtime_error(why); }
static u64 number(const string& s, int base) {
    u64 v{};
    auto [p, ec] = from_chars(s.data(), s.data()+s.size(), v, base);
    require(ec == errc{} && p == s.data()+s.size(), "invalid number");
    return v;
}
static string sha256(string_view bytes) {
    static constexpr u32 k[] = {
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5,
        0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3,
        0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc,
        0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
        0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3,
        0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5,
        0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
        0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2
    };
    array<u32,8> h{0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
    u64 n=bytes.size(), total=(n+72)/64*64;
    for (u64 off=0;off<total;off+=64) {
        array<u32,64> w{};
        for (unsigned j=0;j<64;++j) {
            u64 i=off+j;
            unsigned b=i<n ? static_cast<unsigned char>(bytes[i]) : i==n ? 128 :
                i>=total-8 ? ((n*8) >> ((total-1-i)*8)) & 255 : 0;
            w[j/4]=(w[j/4]<<8)|b;
        }
        for (unsigned j=16;j<64;++j) {
            u32 x=w[j-15], y=w[j-2];
            w[j]=w[j-16]+(rotr(x,7)^rotr(x,18)^(x>>3))+w[j-7]+(rotr(y,17)^rotr(y,19)^(y>>10));
        }
        auto [a,b,c,d,e,f,g,z]=h;
        for (unsigned j=0;j<64;++j) {
            u32 t=z+(rotr(e,6)^rotr(e,11)^rotr(e,25))+((e&f)^(~e&g))+k[j]+w[j];
            u32 u=(rotr(a,2)^rotr(a,13)^rotr(a,22))+((a&b)^(a&c)^(b&c));
            z=g;g=f;f=e;e=d+t;d=c;c=b;b=a;a=t+u;
        }
        array<u32,8> v{a,b,c,d,e,f,g,z};
        for (unsigned j=0;j<8;++j) h[j]+=v[j];
    }
    ostringstream out;
    for(auto v:h) out<<hex<<setfill('0')<<setw(8)<<v;
    return out.str();
}
static string read_all(const string& p) {
    ifstream f(p,ios::binary|ios::ate);
    require(bool(f),"cannot open "+p);
    auto n=f.tellg();
    require(n>=0,"cannot size "+p);
    string data(static_cast<size_t>(n),'\0');
    f.seekg(0);
    require(bool(f.read(data.data(),n)),"short read");
    return data;
}
static void slice(const string& elf,const string& mapfile) {
    auto data=read_all(elf);
    auto get=[&](u64 p,unsigned n) {
        require(p<=data.size() && n<=data.size()-p,"short ELF");
        u64 v=0; for(unsigned j=0;j<n;++j) v|=u64(static_cast<unsigned char>(data[p+j]))<<(8*j);
        return v;
    };
    require(get(0,4)==0x464c457f && get(4,2)==258 && get(6,1)==1 && get(16,2)==2 && get(18,2)==62,"expected x86-64 little-endian ET_EXEC");
    auto entry=get(24,8), ph=get(32,8), stride=get(54,2), num=get(56,2);
    require(stride==56 && ph<=data.size() && num<=(data.size()-ph)/stride,"bad program headers");
    u64 base=0, offset=0, len=0;
    for (unsigned i=0;i<num;++i) {
        u64 p=ph+i*stride;
        if(get(p,4)==1 && (get(p+4,4)&1)) {
            require(!len,"multiple executable segments");
            base=get(p+16,8);offset=get(p+8,8);len=get(p+32,8);
        }
    }
    require(len && offset<=data.size() && len<=data.size()-offset && entry>=base && entry-base<len,"bad executable segment");
    vector<pair<u64,string>> rows;
    ifstream f(mapfile); require(bool(f),"missing map");
    string line;
    while(getline(f,line)) {
        auto sp=line.find(' ');
        require(sp!=string::npos && sp && sp+1<line.size(),"bad map row");
        string name=line.substr(sp+1);
        require(name.find_first_of(" \t\r")==string::npos,"bad name");
        auto start=number(line.substr(0,sp),16);
        require(start>=base && start<=entry && (rows.empty() || rows.back().first<=start),"bad map address/order");
        rows.emplace_back(start,name);
    }
    require(!rows.empty(),"empty map");
    for(size_t i=0;i<rows.size();++i) {
        auto [start,name]=rows[i]; auto end=i+1==rows.size()?entry:rows[i+1].first;
        cout<<name<<' '<<start<<' '<<end-start<<' '<<sha256(string_view(data).substr(offset+(start-base),end-start))<<'\n';
    }
}
static string classify(const vector<string>& x,bool censored) {
    if(censored) return "censored";
    if(ranges::find(x,"")!=x.end()) return "membership-change";
    if(x.size()<2) return "insufficient";
    for(size_t start=0;start<x.size();++start) {
        for(size_t p=1;2*p<=x.size()-start;++p) {
            if(!equal(x.begin()+start+p,x.end(),x.begin()+start)) continue;
            if(p==1) return start==0?"fixed":"settled-gen"+to_string(start+2);
            return "period-"+to_string(p)+"-from-gen"+to_string(start+2);
        }
    }
    return "changing";
}
static void classes(int n,char** paths) {
    require(n>=1 && n<=6,"expected gen2 through at most gen7");
    vector<pair<string,unsigned>> order;
    map<pair<string,unsigned>,vector<string>> table;
    bool censored=false;
    for(int i=0;i<n;++i) {
        if(string(paths[i])=="-"){censored=true;continue;}
        ifstream f(paths[i]); require(bool(f),"missing table");
        map<string,unsigned> occurrences;
        string line;
        while(getline(f,line)) {
            istringstream in(line);string name,a,b,h,extra;
            require(bool(in>>name>>a>>b>>h) && !(in>>extra) && h.size()==64 && h.find_first_not_of("0123456789abcdef")==string::npos,"bad table row");
            number(a,10);number(b,10);
            auto key=make_pair(name,++occurrences[name]);
            auto [it,inserted]=table.try_emplace(key,n);
            if(inserted) order.push_back(key);
            it->second[i]=h;
        }
        require(!occurrences.empty(),"empty table");
    }
    for(auto& key:order) {
        cout<<key.first;
        if(key.second>1) cout<<'#'<<key.second;
        cout<<' '<<classify(table.at(key),censored)<<'\n';
    }
}
int main(int argc,char** argv) {
    try {
        if(argc>=3 && string(argv[1])=="classify") classes(argc-2,argv+2);
        else {require(argc==3,"usage: orbit_slice ELF MAP | classify G2 [G3 ... G7]");slice(argv[1],argv[2]);}
        return 0;
    } catch(const exception& e) {cerr<<"orbit_slice: "<<e.what()<<'\n';return 2;}
}
