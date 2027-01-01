// C++23. Recreate the independent errors from the seed, without a QR
// solve or any reported intermediate uncertainty.
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

using Real = __float128;
static Real square(Real x) { return x*x; }
static Real mag(Real x) { return x < 0 ? -x : x; }

static Real number() {
    long long bits;
    if (std::scanf("%lld", &bits) != 1) std::exit(2);
    double x = std::bit_cast<double>(bits);
    if (!std::isfinite(x)) std::exit(2);
    return x;
}

int main() {
    std::int64_t seed = 314159;
    Real worst = 0;
    for (int trial = 0; trial < 256; ++trial) {
        Real source[3], noise[3], added[3];
        for (int i = 0; i < 3; ++i) {
            seed = seed * 48271 % 2147483647;
            source[i] = (seed % 33 - 16) / 16.;
            noise[i] = (seed / 33 % 24 + 8) / 16.;
            added[i] = (seed / 792 % 16 + 1) / 32.;
        }
        Real w[9][3];
        for (int kind = 0; kind < 9; ++kind) {
            char label[4];
            if (std::scanf(" %3s", label) != 1 || label[0] != 'R' ||
                label[1] != 'O' || label[2] != 'W') return 2;
            Real shared = 0, direct = 0;
            for (int i = 0; i < 3; ++i) {
                Real t = w[kind][i] = number();
                shared += t * source[i];
                direct += square(t) * noise[i];
                // Reopening the outer joint must recover its three axes.
                if (kind == 4 && t != w[3][i]) return 3;
                if (kind == 5 && t != 0) return 4;
            }
            const auto &v = w[kind];
            direct += square(shared) + square(v[0]*added[0] + v[1]*added[1])
                    + square(v[2]*added[2]);
            if (kind >= 6) direct += square((v[0]+v[1])*0.375);
            // The two original joint weights stay in proportion on a
            // committed axis, including after repeating the third reading.
            if (kind >= 6 && mag(v[0]*w[0][1]-v[1]*w[0][0]) > 0x1p-47) return 5;
            const Real got = number(), err = mag(got-direct);
            if (err > 64*0x1p-53*direct) {
                std::printf("trial=%d kind=%d got=%.17g direct=%.17g\n",
                            trial, kind, double(got), double(direct));
                return 1;
            }
            if (direct && err/direct > worst) worst = err/direct;
        }
    }
    char extra;
    if (std::scanf(" %c", &extra) != EOF) return 2;
    std::printf("derived cross rows=2304 max_relative=%.17g\n", double(worst));
}
