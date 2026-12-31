// Host assertions only. Each independent top is a separate, unmodified
// compiler output. Input and output follow tests/hardware/hr101_trace.sio.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

extern "C" void hr9(int64_t, int64_t *);
extern "C" void audit_stream(int64_t, int64_t *);
extern "C" void store(int64_t, int64_t *);
extern "C" void count(int64_t, int64_t *);
extern "C" void renamed(int64_t, int64_t *);
extern "C" void doubled(int64_t, int64_t *);

int main() {
    int64_t extra[3] = {-1, -2, -3};
    store(0, extra);
    if (extra[2] != 0) return 11;
    store(-42, extra);
    store(0, extra);
    if (extra[0] != -1 || extra[1] != -2 || extra[2] != -42) return 12;

    int64_t x = -99;
    count(2, &x);
    count(3, &x);
    renamed(7, &x);
    doubled(2, &x);
    doubled(3, &x);
    if (x != -99) return 1;
    count(0, &x);
    if (x != 5) return 2;
    count(-1, &x);
    renamed(0, &x);
    if (x != 7) return 3;
    doubled(0, &x);
    if (x != 10) return 4;
    count(0, &x);
    if (x != 0) return 5;

    FILE *f = fopen("events", "rb");
    if (!f) return 6;
    char row[19] = {};
    int n = 0;
    while (fread(row, 1, 18, f) == 18) {
        if (row[0] != 'A' && row[0] != 'B') return 7;
        char *end;
        const int64_t cmd = strtoll(row + 1, &end, 16);
        if (end != row + 18) return 8;
        int64_t out[16];
        for (int j = 0; j < 16; ++j) out[j] = -1LL - n - j;
        (row[0] == 'A' ? hr9 : audit_stream)(cmd, out);
        if (cmd == 8589934592LL) {
            for (int j = 0; j < 16; ++j) printf("%lld ", (long long)out[j]);
            puts("");
        } else {
            for (int j = 0; j < 16; ++j)
                if (out[j] != -1LL - n - j) return 9;
        }
        ++n;
    }
    if (ferror(f) || ftell(f) != 18L * n) return 10;
    fclose(f);
    printf("%d\n", n);
    return 0;
}
