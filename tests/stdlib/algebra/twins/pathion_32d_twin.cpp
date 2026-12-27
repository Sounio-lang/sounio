// Independent C++23 exact integer/rational Gaussian-elimination & bit-exact
// dark-fiber twin for 32D Pathions (T_32, Cayley-Dickson level n = 5).
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <map>
#include <vector>

static int cd_sigma(int a, int b, int bits) {
    if (a == 0 || b == 0) return 1;
    if (bits <= 1) return -1;
    int half = 1 << (bits - 1);
    int a_hi = (a >= half) ? 1 : 0;
    int b_hi = (b >= half) ? 1 : 0;
    int a_lo = a & (half - 1);
    int b_lo = b & (half - 1);
    if (a_hi == 0 && b_hi == 0) return cd_sigma(a_lo, b_lo, bits - 1);
    if (a_hi == 0 && b_hi == 1) return cd_sigma(b_lo, a_lo, bits - 1);
    if (a_hi == 1 && b_hi == 0) {
        if (b_lo == 0) return cd_sigma(a_lo, 0, bits - 1);
        return -cd_sigma(a_lo, b_lo, bits - 1);
    }
    if (b_lo == 0) return -cd_sigma(0, a_lo, bits - 1);
    return cd_sigma(b_lo, a_lo, bits - 1);
}

struct Rat {
    __int128 num = 0;
    __int128 den = 1;
    static __int128 iabs(__int128 x) { return x < 0 ? -x : x; }
    static __int128 igcd(__int128 a, __int128 b) {
        a = iabs(a);
        b = iabs(b);
        while (b != 0) {
            __int128 t = a % b;
            a = b;
            b = t;
        }
        return a == 0 ? 1 : a;
    }
    void norm() {
        if (den < 0) { num = -num; den = -den; }
        if (num == 0) { den = 1; return; }
        __int128 g = igcd(num, den);
        num /= g;
        den /= g;
    }
    Rat() = default;
    Rat(__int128 n, __int128 d = 1) : num(n), den(d) { norm(); }
    bool is_zero() const { return num == 0; }
    Rat operator-(const Rat& o) const { return Rat(num * o.den - o.num * den, den * o.den); }
    Rat operator*(const Rat& o) const { return Rat(num * o.num, den * o.den); }
    Rat operator/(const Rat& o) const { return Rat(num * o.den, den * o.num); }
};

static int exact_ker_dim(int dim, int a, int b, int s) {
    int bits = (dim == 16) ? 4 : 5;
    std::vector<std::vector<Rat>> m(dim, std::vector<Rat>(dim, Rat(0)));
    for (int j = 0; j < dim; ++j) {
        m[a ^ j][j] = Rat(cd_sigma(a, j, bits));
        m[b ^ j][j] = Rat(s * cd_sigma(b, j, bits));
    }
    int rank = 0;
    for (int col = 0; col < dim && rank < dim; ++col) {
        int piv = -1;
        for (int r = rank; r < dim; ++r) {
            if (!m[r][col].is_zero()) { piv = r; break; }
        }
        if (piv < 0) continue;
        std::swap(m[rank], m[piv]);
        Rat pv = m[rank][col];
        for (int c = col; c < dim; ++c) m[rank][c] = m[rank][c] / pv;
        for (int r = rank + 1; r < dim; ++r) {
            if (m[r][col].is_zero()) continue;
            Rat f = m[r][col];
            for (int c = col; c < dim; ++c) {
                m[r][c] = m[r][c] - f * m[rank][c];
            }
        }
        ++rank;
    }
    return dim - rank;
}

static int two_sparse_r(int dim, int a, int b, int s) {
    int bits = (dim == 16) ? 4 : 5;
    int delta = a ^ b;
    int count = 0;
    for (int c = 0; c < dim; ++c) {
        int e = c ^ delta;
        if (c >= e) continue;
        for (int t : {1, -1}) {
            int k1 = cd_sigma(a, c, bits) + s * t * cd_sigma(b, e, bits);
            int k2 = t * cd_sigma(a, e, bits) + s * cd_sigma(b, c, bits);
            if (k1 == 0 && k2 == 0) {
                ++count;
                break;
            }
        }
    }
    return count;
}

struct ModeSpec {
    int c;
    int d;
    int s;
};

static const ModeSpec kPathionModes[12] = {
    {4, 23, -1}, {5, 22, 1}, {6, 21, -1}, {7, 20, 1},
    {8, 27, -1}, {9, 26, 1}, {10, 25, -1}, {11, 24, 1},
    {12, 31, -1}, {13, 30, 1}, {14, 29, -1}, {15, 28, 1},
};

struct ShearEdge {
    int j;
    int i;
    int basis_s;
    int sgn;
};

static const ShearEdge kPathionEdges[10] = {
    {0, 2, 3, 1}, {1, 3, 3, 1}, {2, 4, 15, 1}, {3, 4, 14, -1},
    {4, 6, 3, 1}, {5, 7, 3, 1}, {6, 8, 7, -1}, {7, 9, 7, 1},
    {8, 10, 3, 1}, {9, 11, 3, 1},
};

static int64_t clamp_i64(int64_t x, int64_t bound) {
    if (x > bound) return bound;
    if (x < -bound) return -bound;
    return x;
}

static void mul32(const int64_t* a, const int64_t* b, int64_t* out) {
    for (int k = 0; k < 32; ++k) out[k] = 0;
    for (int i = 0; i < 32; ++i) {
        if (a[i] == 0) continue;
        for (int j = 0; j < 32; ++j) {
            if (b[j] == 0) continue;
            out[i ^ j] += static_cast<int64_t>(cd_sigma(i, j, 5)) * a[i] * b[j];
        }
    }
}

static void step_forward(int64_t* h, int64_t u_val) {
    h[kPathionModes[0].c] += u_val;
    h[kPathionModes[0].d] += kPathionModes[0].s * u_val;
    for (int p = 0; p < 6; ++p) {
        auto a = kPathionModes[2 * p];
        auto b = kPathionModes[2 * p + 1];
        int kind = p % 3;
        if (kind == 0) {
            int64_t d1 = -h[b.c]; h[a.c] += d1; h[a.d] += a.s * d1;
            int64_t d2 = h[a.c];  h[b.c] += d2; h[b.d] += b.s * d2;
            int64_t d3 = -h[b.c]; h[a.c] += d3; h[a.d] += a.s * d3;
        } else if (kind == 1) {
            int64_t d1 = -h[b.c]; h[a.c] += d1; h[a.d] += a.s * d1;
            int64_t d2 = h[a.c];  h[b.c] += d2; h[b.d] += b.s * d2;
        } else {
            for (int rep = 0; rep < 2; ++rep) {
                int64_t d1 = -h[b.c]; h[a.c] += d1; h[a.d] += a.s * d1;
                int64_t d2 = h[a.c];  h[b.c] += d2; h[b.d] += b.s * d2;
            }
        }
    }
    for (int e = 0; e < 10; ++e) {
        int j = kPathionEdges[e].j;
        int i = kPathionEdges[e].i;
        int64_t src = clamp_i64(h[kPathionModes[j].c], 65536);
        int64_t delta = kPathionEdges[e].sgn * src;
        h[kPathionModes[i].c] += delta;
        h[kPathionModes[i].d] += kPathionModes[i].s * delta;
    }
}

static void step_reverse(int64_t* h, int64_t u_val) {
    for (int e = 9; e >= 0; --e) {
        int j = kPathionEdges[e].j;
        int i = kPathionEdges[e].i;
        int64_t src = clamp_i64(h[kPathionModes[j].c], 65536);
        int64_t delta = kPathionEdges[e].sgn * src;
        h[kPathionModes[i].c] -= delta;
        h[kPathionModes[i].d] -= kPathionModes[i].s * delta;
    }
    for (int p = 5; p >= 0; --p) {
        auto a = kPathionModes[2 * p];
        auto b = kPathionModes[2 * p + 1];
        int kind = p % 3;
        if (kind == 0) {
            int64_t d3 = -h[b.c]; h[a.c] -= d3; h[a.d] -= a.s * d3;
            int64_t d2 = h[a.c];  h[b.c] -= d2; h[b.d] -= b.s * d2;
            int64_t d1 = -h[b.c]; h[a.c] -= d1; h[a.d] -= a.s * d1;
        } else if (kind == 1) {
            int64_t d2 = h[a.c];  h[b.c] -= d2; h[b.d] -= b.s * d2;
            int64_t d1 = -h[b.c]; h[a.c] -= d1; h[a.d] -= a.s * d1;
        } else {
            for (int rep = 0; rep < 2; ++rep) {
                int64_t d2 = h[a.c];  h[b.c] -= d2; h[b.d] -= b.s * d2;
                int64_t d1 = -h[b.c]; h[a.c] -= d1; h[a.d] -= a.s * d1;
            }
        }
    }
    h[kPathionModes[0].c] -= u_val;
    h[kPathionModes[0].d] -= kPathionModes[0].s * u_val;
}

int main() {
    int total = 0, zd = 0, c0 = 0, c4 = 0, c8 = 0, c12 = 0, max_kd = 0, max_r = 0;
    for (int a = 1; a < 32; ++a) {
        for (int b = a + 1; b < 32; ++b) {
            for (int s : {1, -1}) {
                int kd = exact_ker_dim(32, a, b, s);
                int r = two_sparse_r(32, a, b, s);
                if (kd != r) {
                    std::cerr << "MISMATCH kd=" << kd << " r=" << r << "\n";
                    return 1;
                }
                ++total;
                if (kd > 0) ++zd;
                if (kd == 0) ++c0;
                else if (kd == 4) ++c4;
                else if (kd == 8) ++c8;
                else if (kd == 12) ++c12;
                if (kd > max_kd) max_kd = kd;
                if (r > max_r) max_r = r;
            }
        }
    }
    std::cout << "CENSUS total=" << total << " zd=" << zd
              << " ker0=" << c0 << " ker4=" << c4
              << " ker8=" << c8 << " ker12=" << c12
              << " max_ker=" << max_kd << " max_r=" << max_r << "\n";

    // Verify canonical probe P_* = e_1 + e_{18} and 12D basis
    int64_t P[32] = {};
    P[1] = 1; P[18] = 1;
    for (int k = 0; k < 12; ++k) {
        int64_t w[32] = {};
        int64_t prod[32] = {};
        w[kPathionModes[k].c] = 1;
        w[kPathionModes[k].d] = kPathionModes[k].s;
        mul32(P, w, prod);
        for (int i = 0; i < 32; ++i) {
            if (prod[i] != 0) return 2;
        }
    }

    // 100,000 forward + 100,000 reverse bit-exact match
    int64_t h0[32], h[32];
    for (int k = 0; k < 32; ++k) {
        h0[k] = ((k * 7 + 3) % 21) - 10;
        h[k] = h0[k];
    }
    for (int64_t t = 0; t < 100000; ++t) {
        int64_t u = ((t * 13 + 7) % 19) - 9;
        step_forward(h, u);
    }

    int64_t diff[32], leak_prod[32];
    for (int k = 0; k < 32; ++k) diff[k] = h[k] - h0[k];
    mul32(P, diff, leak_prod);
    int64_t leak_nsq = 0;
    for (int k = 0; k < 32; ++k) leak_nsq += leak_prod[k] * leak_prod[k];

    std::cout << "FWD_WORDS";
    for (int k = 0; k < 32; ++k) std::cout << " " << h[k];
    std::cout << "\n";

    for (int64_t t = 99999; t >= 0; --t) {
        int64_t u = ((t * 13 + 7) % 19) - 9;
        step_reverse(h, u);
    }
    int64_t max_diff = 0;
    for (int k = 0; k < 32; ++k) {
        int64_t d = h[k] - h0[k];
        if (d < 0) d = -d;
        if (d > max_diff) max_diff = d;
    }
    std::cout << "LEAK_NSQ=" << leak_nsq << "\n";
    std::cout << "REV_DIFF=" << max_diff << "\n";
    return (leak_nsq == 0 && max_diff == 0) ? 0 : 3;
}
