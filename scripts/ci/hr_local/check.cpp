// Compare unadapted compiler output against independent native checkpoints.
#include <algorithm>
#include <iostream>
#if DIM == 16
#include "k16.cpp"
constexpr int D=16, W=22;
#define STEP(fn) fn(s,r[16],r[17],r[18],r[19],r[20],r[21])
#define FWD clinical_pk_fpga_step
#define INV clinical_pk_fpga_step__rev_inv
#else
#include "k32.cpp"
constexpr int D=32, W=34;
#define STEP(fn) fn(s,r[32],r[33])
#define FWD clinical_32d_circ28_step
#define INV clinical_32d_circ28_step__rev_inv
#endif
int main() {
    int64_t r[W+2*D], s[D];
    for (int i=0;i<4096;i++) {
        for (auto& x : r) if (!(std::cin>>x)) return 1;
        std::copy_n(r,D,s);
        STEP(FWD);
        if (!std::equal(s,s+D,r+W)) return 2;
        STEP(INV);
        if (!std::equal(s,s+D,r) || !std::equal(s,s+D,r+W+D)) return 3;
    }
    std::cin >> std::ws;
    if (!std::cin.eof()) return 4;
    std::cout << D << "D native and emitted forward/inverse pairs matched 4096/4096\n";
}
