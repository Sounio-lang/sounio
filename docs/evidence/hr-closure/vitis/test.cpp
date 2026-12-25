#include <cstdint>
#include <cstring>
#include <cstdio>
#if DIM == 16
extern "C" void clinical_pk_fpga_step(int64_t*,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t);
extern "C" void clinical_pk_fpga_step__rev_inv(int64_t*,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t);
#else
extern "C" void clinical_32d_circ28_step(int64_t*,int64_t,int64_t);
extern "C" void clinical_32d_circ28_step__rev_inv(int64_t*,int64_t,int64_t);
#endif
int main() {
    for (int i=0; i<4; ++i) {
        int64_t s[DIM] = {}, initial[DIM];
        s[0]=131072000; s[1]=23701+i; s[4]=37; s[14]=399+i;
        std::memcpy(initial,s,sizeof s);
#if DIM == 16
        clinical_pk_fpga_step(s,i+1,21,23,600,i,131072);
        if (!std::memcmp(initial,s,sizeof s)) return 2;
        clinical_pk_fpga_step__rev_inv(s,i+1,21,23,600,i,131072);
#else
        clinical_32d_circ28_step(s,4096LL*65536+600,i);
        if (!std::memcmp(initial,s,sizeof s)) return 2;
        clinical_32d_circ28_step__rev_inv(s,4096LL*65536+600,i);
#endif
        if (std::memcmp(initial,s,sizeof s)) return 1;
    }
    std::puts("ROUNDTRIP_4_PASS");
    return 0;
}
