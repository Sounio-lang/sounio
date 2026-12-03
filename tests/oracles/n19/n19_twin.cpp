// N-19 witnesses W1-W3: C++23 numerical twin of tests/oracles/n19/n19_witness.sio.
// Build: g++ -std=c++23 -O2 -ffp-contract=off -fno-fast-math n19_twin.cpp -o n19_twin
// Prints the same lines as the Sounio instrument (the receipt is byte equality
// of the outputs), plus a W2X line that only this twin can compute: the
// nextafter distance from each band flip to its band edge.
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

static int64_t minstd_next(int64_t x) { return (x * 48271) % 2147483647; }

static int64_t weekday(int64_t z) { return (z + 4) % 7; }
static int64_t business(int64_t z) { int64_t w = weekday(z); return (w >= 1 && w <= 5) ? 1 : 0; }
static int64_t local_day(int64_t z, int64_t m, int64_t h) {
    int64_t t = m + 60 * h;
    if (t < 0) return z - 1;
    if (t >= 1440) return z + 1;
    return z;
}
static int64_t label_a(int64_t z, int64_t m, int64_t h) { return business(local_day(z, m, h)); }
static int64_t label_b(int64_t z, int64_t m, int64_t) { return business(local_day(z, m, -3)); }

static void w1_line(int64_t h) {
    int64_t fa = 0, fb = 0;
    for (int64_t z = 18262; z < 18262 + 2192; ++z)
        for (int64_t m = 0; m < 1440; ++m) {
            if (label_a(z, m, h) != label_a(z, m, 0)) ++fa;
            if (label_b(z, m, h) != label_b(z, m, 0)) ++fb;
        }
    std::printf("W1 h=%lld A=%lld B=%lld\n", (long long)h, (long long)fa, (long long)fb);
}

static int64_t band(double x) {
    if (x >= 50.0) return 0;
    if (x >= 30.0) return 1;
    if (x >= 15.0) return 2;
    return 3;
}
static int64_t bits(double d) { int64_t b; std::memcpy(&b, &d, sizeof b); return b; }

// Number of nextafter steps from x to the nearest band edge (15, 30, 50).
static int64_t ulp_to_edge(double x) {
    const double edges[3] = {15.0, 30.0, 50.0};
    int64_t best = INT64_MAX;
    for (double e : edges) {
        int64_t d = bits(x) - bits(e);  // both positive: integer distance in ulps
        if (d < 0) d = -d;
        if (d < best) best = d;
    }
    return best;
}

static void w2(int64_t n, int64_t seed) {
    int64_t x = seed, eq = 0, flips = 0, ck1 = 0, ck2 = 0, max_flip_ulp = -1;
    for (int64_t i = 0; i < n; ++i) {
        x = minstd_next(x);
        int64_t age = 18 + x % 73;
        x = minstd_next(x);
        double w = 40.0 + 110.0 * ((double)x / 2147483647.0);
        x = minstd_next(x);
        double scr = 0.4 + 7.6 * ((double)x / 2147483647.0);
        double num = (140.0 - (double)age) * w;
        double c1 = num / (72.0 * scr);
        double su = scr * 88.4;
        double c2 = num / (72.0 * (su / 88.4));
        if (c1 == c2) ++eq;
        if (band(c1) != band(c2)) {
            ++flips;
            int64_t u = ulp_to_edge(c1);
            if (u > max_flip_ulp) max_flip_ulp = u;
        }
        ck1 = (ck1 + bits(c1) % 1000003) % 1000000007;
        ck2 = (ck2 + bits(c2) % 1000003) % 1000000007;
    }
    std::printf("W2 n=%lld eq=%lld flips=%lld ck1=%lld ck2=%lld\n", (long long)n, (long long)eq,
                (long long)flips, (long long)ck1, (long long)ck2);
    std::fprintf(stderr, "W2X max_flip_ulp_to_edge=%lld\n", (long long)max_flip_ulp);
}

static void w3(int64_t mode, int64_t recodings, int64_t seed) {
    std::array<int64_t, 36> g{};
    int64_t x = seed, qcount_flips = 0, qsum_flips = 0, qsum_tflips = 0, repr = 0;
    const int64_t npat = 262144;
    for (int64_t k = 0; k < recodings; ++k) {
        int64_t a_common = 0, b_common = 0;
        if (mode == 1) {
            x = minstd_next(x); a_common = x % 5 + 1;
            x = minstd_next(x); b_common = x % 6;
        }
        for (int64_t i = 0; i < 9; ++i) {
            if (mode == 0) {
                int64_t acc = 0;
                for (int64_t c = 0; c < 4; ++c) { x = minstd_next(x); acc += x % 10 + 1; g[i * 4 + c] = acc; }
            }
            if (mode == 1) for (int64_t c = 0; c < 4; ++c) g[i * 4 + c] = a_common * c + b_common;
            if (mode == 2) {
                x = minstd_next(x); int64_t ai = x % 5 + 1;
                x = minstd_next(x); int64_t bi = x % 6;
                for (int64_t c = 0; c < 4; ++c) g[i * 4 + c] = ai * c + bi;
            }
        }
        int64_t t_affine = a_common * 10 + 9 * b_common;
        int64_t max_below = -1, min_above = 1000000;
        for (int64_t p = 0; p < npat; ++p) {
            int64_t q = p, s = 0, sr = 0, cnt = 0, cntr = 0, core = 0, corer = 0;
            for (int64_t j = 0; j < 9; ++j) {
                int64_t d = q % 4; q /= 4;
                s += d;
                int64_t v = g[j * 4 + d];
                sr += v;
                if (d >= 2) { ++cnt; if (j <= 1) core = 1; }
                if (v >= g[j * 4 + 2]) { ++cntr; if (j <= 1) corer = 1; }
            }
            int64_t qc = (cnt >= 5 && core == 1), qcr = (cntr >= 5 && corer == 1);
            if (qc != qcr) ++qcount_flips;
            int64_t qs = (s >= 10), qsr = (sr >= 10);
            if (qs != qsr) ++qsum_flips;
            if (mode == 1 && qs != (sr >= t_affine)) ++qsum_tflips;
            if (s < 10) { if (sr > max_below) max_below = sr; }
            else { if (sr < min_above) min_above = sr; }
        }
        if (max_below < min_above) ++repr;
    }
    std::printf("W3 mode=%lld recodings=%lld qcount_flips=%lld qsum_flips=%lld qsum_tflips=%lld qsum_repr=%lld\n",
                (long long)mode, (long long)recodings, (long long)qcount_flips, (long long)qsum_flips,
                (long long)qsum_tflips, (long long)repr);
}

int main() {
    std::printf("N19 instrument=sounio\n");  // same header so the outputs compare byte for byte
    for (int64_t h = -12; h <= 14; ++h) w1_line(h);
    w2(1000000, 20261202);
    w3(0, 200, 20261202);
    w3(1, 200, 20261202);
    w3(2, 200, 20261202);
    return 0;
}
