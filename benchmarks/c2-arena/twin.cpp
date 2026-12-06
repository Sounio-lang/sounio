#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string_view>
using H = std::array<uint32_t,8>;
using Block = std::array<uint8_t,64>;
constexpr H iv{0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
constexpr uint32_t K[64] = {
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
H compress(H h, const Block& b) {
    uint32_t w[64]{};
    for(int i=0;i<16;++i) for(int j=0;j<4;++j) w[i]=(w[i]<<8)|b[4*i+j];
    for(int i=16;i<64;++i) {
        auto x=w[i-15], y=w[i-2];
        w[i]=w[i-16]+(std::rotr(x,7)^std::rotr(x,18)^(x>>3))+w[i-7]+(std::rotr(y,17)^std::rotr(y,19)^(y>>10));
    }
    auto [a,c0,c,d,e,f,g,z]=h;
    for(int i=0;i<64;++i) {
        uint32_t t1=z+(std::rotr(e,6)^std::rotr(e,11)^std::rotr(e,25))+((e&f)^(~e&g))+K[i]+w[i];
        uint32_t t2=(std::rotr(a,2)^std::rotr(a,13)^std::rotr(a,22))+((a&c0)^(a&c)^(c0&c));
        z=g; g=f; f=e; e=d+t1; d=c; c=c0; c0=a; a=t1+t2;
    }
    H v{a,c0,c,d,e,f,g,z};
    for(int i=0;i<8;++i) h[i]+=v[i];
    return h;
}
uint8_t byte(H h,int j) {return h[j/4]>>(24-8*(j%4));}
void show(auto const& a) {for(auto b:a) std::printf("%02x",unsigned(b)); std::puts("");}
int main(int argc,char** argv) {
    if(argc!=3) return 2;
    std::string_view arm=argv[1]; uint64_t n=std::strtoull(argv[2],nullptr,10);
    if(arm=="a") {
        H h=iv; Block b{};
        for(uint64_t i=0;i<n;++i){ for(int j=0;j<8;++j) b[j]=i>>(8*j); h=compress(h,b); }
        for(auto v:h) std::printf("%08x",unsigned(v));
        std::puts("");
    } else if(arm=="b") {
        Block seed{}; for(int i=0;i<16;++i) seed[i]=i;
        H hs=compress(iv,seed); std::array<uint8_t,16> m{};
        uint64_t i=0;
        while(i<n) for(int ch=0;ch<35 && i<n;++ch) for(int s=0;s<15 && i<n;++s,++i) {
            Block b{}; b[0]=ch;b[1]=s;
            for(int j=0;j<16;++j) b[22+j]=m[j];
            b[38]=128;b[62]=3;b[63]=48;
            H h=compress(hs,b); for(int j=0;j<16;++j) m[j]=byte(h,j);
        }
        show(m);
    } else if(arm=="c") {
        std::array<uint8_t,32> folded{};
        for(uint64_t rep=0;rep<n;++rep) {
            H h=iv;
            for(int j=0;j<69632;j+=64) {
                Block b{}; for(int l=0;l<64;++l) b[l]=(j+l)*31+rep;
                h=compress(h,b);
            }
            Block b{}; b[0]=128; uint64_t bits=69632ULL*8;
            for(int j=0;j<8;++j) b[63-j]=bits>>(8*j);
            h=compress(h,b);
            for(int j=0;j<32;++j) folded[j]^=byte(h,j);
        }
        show(folded);
    } else return 2;
}
