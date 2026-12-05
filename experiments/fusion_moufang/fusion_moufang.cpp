#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

constexpr uint64_t kSeed = 0x9E3779B97F4A7C15ULL;
constexpr int kSources = 6;
constexpr int kIds = 7;

struct Rng {
    uint64_t state = kSeed;

    uint64_t next_u64() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        return state;
    }

    double U() {
        return static_cast<double>(next_u64() >> 11) / 9007199254740992.0;
    }
};

struct Value {
    double mu = 0.0;
    std::array<double, kSources> c{};
};

double cov(const Value& a, const Value& b, const std::array<double, kSources>& u2) {
    double s = 0.0;
    for (int i = 0; i < kSources; ++i) {
        s += (a.c[i] * b.c[i]) * u2[i];
    }
    return s;
}

Value fuse(const Value& x, const Value& y, const std::array<double, kSources>& u2) {
    const double va = cov(x, x, u2);
    const double vb = cov(y, y, u2);
    const double cab = cov(x, y, u2);
    const double d = va + vb - 2.0 * cab;
    if (d <= 1.0e-14 * (va + vb)) {
        return x;
    }
    const double w = (vb - cab) / d;
    const double omw = 1.0 - w;
    Value r{};
    r.mu = w * x.mu + omw * y.mu;
    for (int i = 0; i < kSources; ++i) {
        r.c[i] = w * x.c[i] + omw * y.c[i];
    }
    return r;
}

double dist(const Value& a, const Value& b) {
    double m = std::abs(a.mu - b.mu);
    for (int i = 0; i < kSources; ++i) {
        const double dc = std::abs(a.c[i] - b.c[i]);
        if (dc > m) m = dc;
    }
    return m;
}

Value make_val(Rng& rng, int priv_idx, double share) {
    Value v{};
    v.mu = 2.0 * rng.U() - 1.0;
    v.c[priv_idx] = 0.5 + rng.U();
    for (int k = 3; k < kSources; ++k) {
        v.c[k] = share * (2.0 * rng.U() - 1.0);
    }
    return v;
}

struct Stats {
    double median = 0.0;
    double max_val = 0.0;
};

Stats summarize(std::vector<double>& vals) {
    std::sort(vals.begin(), vals.end());
    const size_t n = vals.size();
    const double med = (n % 2 == 0) ? 0.5 * (vals[n / 2 - 1] + vals[n / 2]) : vals[n / 2];
    return Stats{med, vals.back()};
}

void run_suite(const std::vector<double>& shares, size_t n_inst, const char* label, bool compute_slopes) {
    static constexpr const char* kNames[kIds] = {
        "ASSOC", "M1", "M2", "M3", "M4", "COMM", "ALT"
    };

    Rng rng;
    std::array<double, kSources> u2{};
    for (int i = 0; i < kSources; ++i) {
        u2[i] = 0.5 + rng.U();
    }

    std::printf("=== SUITE: %s (N=%zu, seed=0x%016llX) ===\n",
                label, n_inst, static_cast<unsigned long long>(kSeed));
    std::printf("u2:");
    for (int i = 0; i < kSources; ++i) {
        std::printf(" %.12e", u2[i]);
    }
    std::printf("\n");

    std::vector<std::array<Stats, kIds>> all_stats(shares.size());
    std::array<std::vector<double>, kIds> gaps;
    for (int id = 0; id < kIds; ++id) {
        gaps[id].resize(n_inst);
    }

    for (size_t si = 0; si < shares.size(); ++si) {
        const double share = shares[si];
        for (size_t inst = 0; inst < n_inst; ++inst) {
            const Value x = make_val(rng, 0, share);
            const Value y = make_val(rng, 1, share);
            const Value z = make_val(rng, 2, share);

            const Value xy = fuse(x, y, u2);
            const Value yz = fuse(y, z, u2);
            const Value zx = fuse(z, x, u2);
            const Value zy = fuse(z, y, u2);
            const Value yx = fuse(y, x, u2);
            const Value xx = fuse(x, x, u2);

            // ASSOC: (x*y)*z vs x*(y*z)
            gaps[0][inst] = dist(fuse(xy, z, u2), fuse(x, yz, u2));
            // M1: z*(x*(z*y)) vs ((z*x)*z)*y
            gaps[1][inst] = dist(fuse(z, fuse(x, zy, u2), u2), fuse(fuse(zx, z, u2), y, u2));
            // M2: x*(z*(y*z)) vs ((x*y)*z)*z
            gaps[2][inst] = dist(fuse(x, fuse(z, yz, u2), u2), fuse(fuse(xy, z, u2), z, u2));
            // M3: (z*x)*(y*z) vs (z*(x*y))*z
            gaps[3][inst] = dist(fuse(zx, yz, u2), fuse(fuse(z, xy, u2), z, u2));
            // M4: (z*x)*(y*z) vs z*((x*y)*z)
            gaps[4][inst] = dist(fuse(zx, yz, u2), fuse(z, fuse(xy, z, u2), u2));
            // COMM: x*y vs y*x
            gaps[5][inst] = dist(xy, yx);
            // ALT: (x*x)*y vs x*(x*y)
            gaps[6][inst] = dist(fuse(xx, y, u2), fuse(x, xy, u2));
        }

        std::printf("\nshare=%.6g\n", share);
        for (int id = 0; id < kIds; ++id) {
            all_stats[si][id] = summarize(gaps[id]);
            const char* verdict = (all_stats[si][id].max_val <= 1.0e-12) ? "HOLD(<=1e-12)" : "FAIL(>1e-12)";
            std::printf("  %-5s  median=%.12e  max=%.12e  %s\n",
                        kNames[id], all_stats[si][id].median, all_stats[si][id].max_val, verdict);
        }
    }

    if (compute_slopes) {
        // Expect shares {0, 0.001, 0.01, 0.1, 0.3, 0.6} -> indices 1, 2, 3
        const std::array<size_t, 3> idx = {1, 2, 3};
        std::printf("\n--- Log-Log Slopes of Median Gap vs Share over {0.001, 0.01, 0.1} ---\n");
        for (int id = 0; id < 5; ++id) {
            double sx = 0.0, sy = 0.0;
            double xs[3], ys[3];
            for (int k = 0; k < 3; ++k) {
                xs[k] = std::log(shares[idx[k]]);
                ys[k] = std::log(all_stats[idx[k]][id].median);
                sx += xs[k];
                sy += ys[k];
            }
            const double mx = sx / 3.0;
            const double my = sy / 3.0;
            double sxx = 0.0, sxy = 0.0, syy = 0.0;
            for (int k = 0; k < 3; ++k) {
                const double dx = xs[k] - mx;
                const double dy = ys[k] - my;
                sxx += dx * dx;
                sxy += dx * dy;
                syy += dy * dy;
            }
            const double slope = sxy / sxx;
            const double r2 = (syy > 0.0) ? (sxy * sxy) / (sxx * syy) : 1.0;
            const double s12 = (ys[1] - ys[0]) / (xs[1] - xs[0]);
            const double s23 = (ys[2] - ys[1]) / (xs[2] - xs[1]);
            std::printf("  %-5s  ols_slope=%.12f  seg(0.001->0.01)=%.12f  seg(0.01->0.1)=%.12f  R2=%.12f\n",
                        kNames[id], slope, s12, s23, r2);
        }
    }
    std::printf("\n");
}

}  // namespace

int main() {
    run_suite({0.0, 0.001, 0.01, 0.1, 0.3, 0.6}, 100000, "PRIMARY_CPP23", true);
    run_suite({0.0, 0.1}, 2000, "DIVERSITY_REF_CPP23", false);
    return 0;
}
