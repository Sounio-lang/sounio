// L11/B8 independent C++23 twin: volumetric rigid coregistration.
//   b8_coreg_twin fixtures <dir>
//   b8_coreg_twin verify <fixed.f64> <moving.f64> <s_params.f64> <s_scores.f64>
//
// Reimplements, from the spec in stdlib/fmri/coreg_vol.sio, the
// Studholme NMI score (32 bins, p1..p99.5 robust ranges) and the
// deterministic compass pattern-search estimator (same levels,
// trust region and evaluation order). The fixture is the analytic
// Gaussian-blob field of the station test: fixed = F on the grid,
// moving = 500 - 2*F(inverse-mapped) under the known truth
// (3, -2, 1.5 mm; 0.03, -0.02, 0.025 rad), 32x32x24 at 2 mm.
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr int NX = 32, NY = 32, NZ = 24;
constexpr double DX = 2.0, DY = 2.0, DZ = 2.0;
constexpr std::array<double, 6> TRUTH = {3.0, -2.0, 1.5, 0.03, -0.02, 0.025};

double field(double x, double y, double z) {
    double v = 20.0;
    auto blob = [&](double cx, double cy, double cz, double amp, double var) {
        double dx = x - cx, dy = y - cy, dz = z - cz;
        return amp * std::exp(-(dx * dx + dy * dy + dz * dz) / var);
    };
    v += blob(9, 11, 7, 120.0, 40.0);
    v += blob(23, 10, 15, 80.0, 22.0);
    v += blob(16, 23, 6, 60.0, 60.0);
    v += blob(12, 16, 18, 45.0, 12.0);
    return v;
}

using Mat = std::array<double, 9>;

Mat rot_of(const std::array<double, 6>& p) {
    double ca = std::cos(p[3]), sa = std::sin(p[3]);
    double cb = std::cos(p[4]), sb = std::sin(p[4]);
    double cc = std::cos(p[5]), sc = std::sin(p[5]);
    return {cc * cb, cc * sb * sa - sc * ca, cc * sb * ca + sc * sa,
            sc * cb, sc * sb * sa + cc * ca, sc * sb * ca - cc * sa,
            -sb, cb * sa, cb * ca};
}

// Inverse house map in voxel coords (for fixture generation).
std::array<double, 3> inv_map(double zx, double zy, double zz) {
    const double cx = 31.0, cy = 31.0, cz = 23.0;
    Mat r = rot_of(TRUTH);
    double px = zx * DX - cx - TRUTH[0];
    double py = zy * DY - cy - TRUTH[1];
    double pz = zz * DZ - cz - TRUTH[2];
    return {(r[0] * px + r[3] * py + r[6] * pz + cx) / DX,
            (r[1] * px + r[4] * py + r[7] * pz + cy) / DY,
            (r[2] * px + r[5] * py + r[8] * pz + cz) / DZ};
}

int write_bytes(const std::string& path, const std::vector<double>& data) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return 1;
    std::fwrite(data.data(), 8, data.size(), f);
    std::fclose(f);
    return 0;
}

std::vector<double> read_doubles(const std::string& path, bool& ok) {
    ok = false;
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return {};
    std::fseek(f, 0, SEEK_END);
    long n = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (n <= 0 || n % 8 != 0) { std::fclose(f); return {}; }
    std::vector<double> v(static_cast<size_t>(n / 8));
    if (std::fread(v.data(), 8, v.size(), f) != v.size()) { std::fclose(f); return {}; }
    std::fclose(f);
    ok = true;
    return v;
}

int fixtures(const char* dir) {
    std::vector<double> fixed(NX * NY * NZ), moving(NX * NY * NZ);
    for (int z = 0; z < NZ; ++z)
        for (int y = 0; y < NY; ++y)
            for (int x = 0; x < NX; ++x) {
                size_t i = static_cast<size_t>(x + NX * y + NX * NY * z);
                fixed[i] = field(x, y, z);
                auto w = inv_map(x, y, z);
                moving[i] = 500.0 - 2.0 * field(w[0], w[1], w[2]);
            }
    std::string d(dir);
    if (write_bytes(d + "/coreg_fixed.f64", fixed)) return 1;
    if (write_bytes(d + "/coreg_moving.f64", moving)) return 1;
    return 0;
}

// ---- score replication -------------------------------------------------

struct Range { bool ok; double lo, hi; };

Range robust_range(const std::vector<double>& vol, int stride) {
    double lo = vol[0], hi = lo;
    long count = 0;
    auto each = [&](auto&& fn) {
        for (int z = 0; z < NZ; z += stride)
            for (int y = 0; y < NY; y += stride)
                for (int x = 0; x < NX; x += stride) {
                    double v = vol[static_cast<size_t>(x + NX * y + NX * NY * z)];
                    if (std::isfinite(v)) fn(v);
                }
    };
    each([&](double v) {
        if (v < lo) lo = v;
        if (v > hi) hi = v;
        ++count;
    });
    if (count < 27 || !(hi > lo)) return {false, 0, 0};
    std::array<long, 256> bins{};
    each([&](double v) {
        long b = static_cast<long>((v - lo) / (hi - lo) * 256.0);
        if (b < 0) b = 0;
        if (b > 255) b = 255;
        bins[static_cast<size_t>(b)]++;
    });
    double at1 = count * 0.01, at995 = count * 0.995;
    long acc = 0;
    double lo_q = lo, hi_q = hi;
    bool seen = false;
    for (int b = 0; b < 256; ++b) {
        acc += bins[static_cast<size_t>(b)];
        if (!seen && acc >= at1) { lo_q = lo + (b + 0.5) * (hi - lo) / 256.0; seen = true; }
        if (acc >= at995) { hi_q = lo + (b + 0.5) * (hi - lo) / 256.0; break; }
    }
    if (!(hi_q > lo_q)) return {false, 0, 0};
    return {true, lo_q, hi_q};
}

bool inside(double x, double y, double z) {
    return x >= 0 && x <= NX - 1 && y >= 0 && y <= NY - 1 && z >= 0 && z <= NZ - 1;
}

double sample(const std::vector<double>& vol, double x, double y, double z) {
    int x0 = static_cast<int>(x), y0 = static_cast<int>(y), z0 = static_cast<int>(z);
    if (x0 > NX - 2) x0 = NX - 2;
    if (y0 > NY - 2) y0 = NY - 2;
    if (z0 > NZ - 2) z0 = NZ - 2;
    if (x0 < 0) x0 = 0;
    if (y0 < 0) y0 = 0;
    if (z0 < 0) z0 = 0;
    double fx = x - x0, fy = y - y0, fz = z - z0;
    auto A = [&](int dx, int dy, int dz) {
        return vol[static_cast<size_t>(x0 + dx + NX * (y0 + dy) + NX * NY * (z0 + dz))];
    };
    double v00 = A(0,0,0) + (A(1,0,0) - A(0,0,0)) * fx;
    double v10 = A(0,1,0) + (A(1,1,0) - A(0,1,0)) * fx;
    double v01 = A(0,0,1) + (A(1,0,1) - A(0,0,1)) * fx;
    double v11 = A(0,1,1) + (A(1,1,1) - A(0,1,1)) * fx;
    double v0 = v00 + (v10 - v00) * fy;
    double v1 = v01 + (v11 - v01) * fy;
    return v0 + (v1 - v0) * fz;
}

struct Scored { double score; long used; bool ok; };

Scored nmi(const std::vector<double>& fixed, const std::vector<double>& moving,
           const std::array<double, 6>& p, int bins, int stride) {
    Range rf = robust_range(fixed, stride), rm = robust_range(moving, stride);
    if (!rf.ok || !rm.ok) return {0, 0, false};
    Mat r = rot_of(p);
    const double cx = (NX - 1) * 0.5 * DX, cy = (NY - 1) * 0.5 * DY, cz = (NZ - 1) * 0.5 * DZ;
    std::vector<double> joint(static_cast<size_t>(bins) * bins, 0.0);
    long used = 0;
    for (int z = 0; z < NZ; z += stride)
        for (int y = 0; y < NY; y += stride)
            for (int x = 0; x < NX; x += stride) {
                double mx = x * DX - cx, my = y * DY - cy, mz = z * DZ - cz;
                double wx = (r[0] * mx + r[1] * my + r[2] * mz + cx + p[0]) / DX;
                double wy = (r[3] * mx + r[4] * my + r[5] * mz + cy + p[1]) / DY;
                double wz = (r[6] * mx + r[7] * my + r[8] * mz + cz + p[2]) / DZ;
                if (!inside(wx, wy, wz)) continue;
                double a = fixed[static_cast<size_t>(x + NX * y + NX * NY * z)];
                double b = sample(moving, wx, wy, wz);
                if (!std::isfinite(a) || !std::isfinite(b)) continue;
                auto bin = [](double v, double lo, double hi, int nb) {
                    long q = static_cast<long>((v - lo) / (hi - lo) * nb);
                    if (q < 0) q = 0;
                    if (q > nb - 1) q = nb - 1;
                    return q;
                };
                joint[static_cast<size_t>(bin(a, rf.lo, rf.hi, bins) * bins + bin(b, rm.lo, rm.hi, bins))] += 1.0;
                ++used;
            }
    if (used < 27) return {0, used, false};
    std::vector<double> ma(bins, 0.0), mb(bins, 0.0);
    for (int i = 0; i < bins; ++i)
        for (int j = 0; j < bins; ++j) {
            ma[i] += joint[static_cast<size_t>(i * bins + j)];
            mb[j] += joint[static_cast<size_t>(i * bins + j)];
        }
    auto ent = [](const std::vector<double>& h, double tot) {
        double e = 0;
        for (double c : h) {
            double q = c / tot;
            if (q > 0) e -= q * std::log(q);
        }
        return e;
    };
    double hab = ent(joint, used);
    if (!(hab > 0)) return {0, used, false};
    double s = (ent(ma, used) + ent(mb, used)) / hab;
    if (!std::isfinite(s)) return {0, used, false};
    return {s, used, true};
}

// Pattern search replication (levels, order, trust region as spec).
std::array<double, 6> estimate(const std::vector<double>& fixed,
                               const std::vector<double>& moving,
                               long max_evals, long& evals_out, double& best_out, bool& ok_out) {
    std::array<double, 6> cur = {0, 0, 0, 0, 0, 0};
    const std::array<double, 6> init = cur;
    ok_out = true;
    evals_out = 0;
    Scored s0 = nmi(fixed, moving, cur, 32, 4);
    ++evals_out;
    if (!s0.ok) { ok_out = false; best_out = 0; return cur; }
    double best = s0.score;
    const int strides[5] = {4, 4, 2, 1, 1};
    const double stept[5] = {4.0, 2.0, 1.0, 0.5, 0.25};
    const double stepr[5] = {0.04, 0.02, 0.01, 0.005, 0.0025};
    for (int level = 0; level < 5 && ok_out; ++level) {
        bool improved = true;
        while (improved && ok_out) {
            improved = false;
            for (int k = 0; k < 6 && ok_out; ++k) {
                for (int sgn = 0; sgn < 2 && ok_out; ++sgn) {
                    double step = (k < 3 ? stept[level] : stepr[level]) * (sgn == 0 ? 1 : -1);
                    auto cand = cur;
                    cand[k] += step;
                    double lim = k < 3 ? 15.0 : 0.15;
                    if (std::fabs(cand[k] - init[k]) > lim) continue;
                    if (evals_out >= max_evals) { ok_out = false; break; }
                    Scored sc = nmi(fixed, moving, cand, 32, strides[level]);
                    ++evals_out;
                    if (!sc.ok) { ok_out = false; break; }
                    if (sc.score > best) { best = sc.score; cur = cand; improved = true; }
                }
            }
        }
    }
    best_out = best;
    return cur;
}

bool near(double a, double b, double tol) { return std::isfinite(a) && std::fabs(a - b) <= tol; }

int verify(const char* fx_path, const char* mv_path, const char* sp_path, const char* ss_path) {
    bool ok = false;
    auto fixed = read_doubles(fx_path, ok);
    if (!ok || fixed.size() != static_cast<size_t>(NX * NY * NZ)) { std::printf("MISMATCH fixture fixed\n"); return 1; }
    auto moving = read_doubles(mv_path, ok);
    if (!ok || moving.size() != static_cast<size_t>(NX * NY * NZ)) { std::printf("MISMATCH fixture moving\n"); return 1; }
    auto sp = read_doubles(sp_path, ok);
    if (!ok || sp.size() != 6) { std::printf("MISMATCH params (shape)\n"); return 1; }
    auto ss = read_doubles(ss_path, ok);
    if (!ok || ss.size() != 5) { std::printf("MISMATCH scores (shape)\n"); return 1; }
    long evals = 0;
    double best = 0;
    bool eok = false;
    auto est = estimate(fixed, moving, 4000, evals, best, eok);
    if (!eok) { std::printf("MISMATCH twin estimate failed\n"); return 1; }
    // Sounio params must match the twin within one finest step
    // (summation order may flip a borderline candidate).
    for (int k = 0; k < 6; ++k) {
        double tol = k < 3 ? 0.25 : 0.0025;
        if (!near(sp[static_cast<size_t>(k)], est[static_cast<size_t>(k)], tol + 1e-9)) {
            std::printf("MISMATCH params[%d] sounio=%.17g twin=%.17g\n", k, sp[static_cast<size_t>(k)], est[static_cast<size_t>(k)]);
            return 1;
        }
    }
    std::printf("TWIN_OK params\n");
    // Scores dump: [nmi_initial(stride4), nmi_final(stride1),
    // used_final, evaluations, status]. Recompute both scores.
    std::array<double, 6> zero = {0, 0, 0, 0, 0, 0};
    std::array<double, 6> sp_arr;
    for (int k = 0; k < 6; ++k) sp_arr[static_cast<size_t>(k)] = sp[static_cast<size_t>(k)];
    Scored a = nmi(fixed, moving, zero, 32, 4);
    Scored b = nmi(fixed, moving, sp_arr, 32, 1);
    if (!a.ok || !b.ok) { std::printf("MISMATCH scores (twin)\n"); return 1; }
    if (!near(ss[0], a.score, 1e-9) || !near(ss[1], b.score, 1e-9)) {
        std::printf("MISMATCH scores sounio=(%.17g,%.17g) twin=(%.17g,%.17g)\n", ss[0], ss[1], a.score, b.score);
        return 1;
    }
    if (static_cast<long>(ss[2]) != b.used || static_cast<long>(ss[4]) != 0) {
        std::printf("MISMATCH scores (used/status)\n");
        return 1;
    }
    std::printf("TWIN_OK scores\n");
    // Recovery against analytic truth (station test tolerances).
    double worst_t = 0, worst_r = 0;
    for (int k = 0; k < 6; ++k) {
        double d = std::fabs(sp[static_cast<size_t>(k)] - TRUTH[static_cast<size_t>(k)]);
        if (k < 3) { if (d > worst_t) worst_t = d; } else if (d > worst_r) worst_r = d;
    }
    std::printf("RECOVERY worst_mm=%.6f worst_rad=%.6f\n", worst_t, worst_r);
    if (worst_t > 0.6 || worst_r > 0.006) { std::printf("MISMATCH recovery\n"); return 1; }
    std::printf("TWIN_OK recovery\n");
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc >= 2 && std::strcmp(argv[1], "fixtures") == 0 && argc == 3) return fixtures(argv[2]);
    if (argc >= 2 && std::strcmp(argv[1], "verify") == 0 && argc == 6) return verify(argv[2], argv[3], argv[4], argv[5]);
    std::fprintf(stderr, "usage: b8_coreg_twin fixtures <dir> | verify <fixed.f64> <moving.f64> <s_params.f64> <s_scores.f64>\n");
    return 2;
}
