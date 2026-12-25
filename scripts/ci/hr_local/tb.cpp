#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <vector>
extern "C" void TOP(const int64_t*,int64_t*,unsigned,unsigned);

int main() {
    constexpr unsigned D=DIM, W=D+(D==16?6:2), stride=W+2*D;
    std::ifstream file(D==16?"v16.txt":"v32.txt");
    std::vector<int64_t> ref;
    int64_t x;
    while (file >> x) ref.push_back(x);
    if (!file.eof() || ref.size()<1024*stride) return 1;
    static int64_t src[69632], dst[65537];
    for (unsigned n : {1024u, 67u}) {
        unsigned gap = n==67 ? 31 : n;
        for (unsigned i=0; i<n; ++i) {
            const auto r=&ref[i*stride];
            for (unsigned j=0;j<D;++j) {
                if (r[j]!=r[W+D+j]) return 2;
                src[j*n+i]=r[(INV?W:0)+j];
            }
            for (unsigned j=D;j<W;++j) src[j*n+i]=r[j];
        }
        TOP(src,dst,n,gap);
        for (unsigned i=0;i<n;++i)
            for (unsigned j=0;j<D;++j) {
                int64_t expected=ref[i*stride+(INV?W+D:W)+j];
                if (dst[j*n+i]!=expected) {
                    std::printf("DIFF row=%u word=%u got=%lld expected=%lld\n",i,j,
                        (long long)dst[j*n+i],(long long)expected);
                    return 3;
                }
            }
        uint64_t meta=dst[D*n];
        unsigned valid=meta>>32, span=meta;
        std::printf("RESIDENT rows=%u valid=%u cycles=%u words=%u\n",n,valid,span,n*D);
        if (valid!=n-(gap<n) || span!=n) return 4;
    }
    return 0;
}
