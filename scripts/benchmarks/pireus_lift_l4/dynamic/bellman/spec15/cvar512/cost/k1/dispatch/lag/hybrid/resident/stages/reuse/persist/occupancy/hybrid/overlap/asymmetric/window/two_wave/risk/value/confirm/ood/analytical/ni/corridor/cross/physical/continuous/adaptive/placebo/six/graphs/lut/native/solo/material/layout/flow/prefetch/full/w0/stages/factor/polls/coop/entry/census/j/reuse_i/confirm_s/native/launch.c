#include <stdint.h>

int launch_check(uint64_t fn, unsigned gx, unsigned gy, unsigned gz,
                 unsigned bx, unsigned by, unsigned bz, unsigned shared,
                 uint64_t stream, uint64_t args, uint64_t extra) {
    static unsigned call;
    unsigned i = call++;
    return fn != 4294967297ULL || gx != 2 || gy != 3 || gz != 4 ||
           bx != 5 || by != 6 || bz != 7 || shared != 8 ||
           stream != 8589934592ULL + i || args != 12884901888ULL + i ||
           extra != 17179869184ULL + i;
}
