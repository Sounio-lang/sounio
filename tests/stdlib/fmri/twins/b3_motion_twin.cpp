// L11/B3 twin: independent C++23 rigid motion estimation for
// stdlib/fmri/motion.sio.
//
//   b3_motion_twin fixtures <dir>
//   b3_motion_twin verify <fixture.f64> <sounio_params.f64> <sounio_corrected.f64> <sounio_qc.f64>
//
// Fixture layout (little-endian doubles): nx ny nz nt dx dy dz, then the
// ground-truth parameters (6 per volume, MotionParams6PR order), then the
// volumes (time-major, x fastest). Volumes are an analytic Gaussian-blob
// field sampled at inverse-mapped points: the head moved by the truth, so
// M(y) = F(R^T (y - c - t) + c). No interpolation happens at generation;
// every interpolation error in the loop belongs to the estimator.
// Tolerances: Sounio-vs-twin parameters 5e-4 mm / 5e-5 rad (iteration
// paths may differ by a final step), recovery against truth 0.05 mm /
// 0.005 rad (measured trilinear bias floor on this fixture: worst
// 0.015 mm and 0.0022 rad at the largest motion, ~1 degree), corrected
// voxels and QC series 1e-12 (same formulas applied to the same dumps).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

[[noreturn]] void die(const char* what) {
    std::fprintf(stderr, "TWERR %s\n", what);
    std::exit(2);
}

std::vector<double> read_f64(const char* path) {
    std::FILE* f = std::fopen(path, "rb");
    if (!f) die("open");
    std::vector<unsigned char> b;
    unsigned char chunk[65536];
    std::size_t n = 0;
    while ((n = std::fread(chunk, 1, sizeof(chunk), f)) > 0) b.insert(b.end(), chunk, chunk + n);
    std::fclose(f);
    if (b.size() % 8 != 0) die("f64 size");
    std::vector<double> v(b.size() / 8);
    std::memcpy(v.data(), b.data(), b.size());
    return v;
}

void write_f64(const std::string& path, const std::vector<double>& v) {
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) die("create");
    if (!v.empty() && std::fwrite(v.data(), 8, v.size(), f) != v.size()) die("write");
    std::fclose(f);
}

struct Grid {
    std::int64_t nx, ny, nz, nt;
    double dx, dy, dz;
    std::int64_t vol_vox() const { return nx * ny * nz; }
};

const double kTruth[5][6] = {
    {0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
    {0.4, -0.3, 0.2, 0.004, -0.003, 0.005},
    {-0.8, 0.6, -0.4, -0.006, 0.008, -0.004},
    {1.4, -1.1, 0.9, 0.012, -0.010, 0.014},
    {-1.8, 1.2, -0.7, 0.016, 0.012, -0.018},
};

double field(double x, double y, double z) {
    struct Blob { double c[3]; double s; double a; };
    const Blob blobs[3] = {{{10., 12., 8.}, 4., 100.}, {{22., 9., 14.}, 3., 70.}, {{15., 22., 6.}, 5., 50.}};
    double v = 10.0;
    for (const auto& b : blobs) {
        double dx = x - b.c[0], dy = y - b.c[1], dz = z - b.c[2];
        v += b.a * std::exp(-(dx * dx + dy * dy + dz * dz) / (2.0 * b.s * b.s));
    }
    return v;
}

void rotation(const double p[6], double r[9]) {
    const double ca = std::cos(p[3]), sa = std::sin(p[3]);
    const double cb = std::cos(p[4]), sb = std::sin(p[4]);
    const double cc = std::cos(p[5]), sc = std::sin(p[5]);
    r[0] = cc * cb;
    r[1] = cc * sb * sa - sc * ca;
    r[2] = cc * sb * ca + sc * sa;
    r[3] = sc * cb;
    r[4] = sc * sb * sa + cc * ca;
    r[5] = sc * sb * ca - cc * sa;
    r[6] = -sb;
    r[7] = cb * sa;
    r[8] = cb * ca;
}

void center_of(const Grid& g, double c[3]) {
    c[0] = (g.nx - 1) * 0.5 * g.dx;
    c[1] = (g.ny - 1) * 0.5 * g.dy;
    c[2] = (g.nz - 1) * 0.5 * g.dz;
}

// Reference voxel (x,y,z) -> moving-volume sample position, voxel units.
void map_point(const Grid& g, const double r[9], const double p[6], const double c[3],
               std::int64_t x, std::int64_t y, std::int64_t z, double w[3]) {
    const double m[3] = {x * g.dx - c[0], y * g.dy - c[1], z * g.dz - c[2]};
    w[0] = (r[0] * m[0] + r[1] * m[1] + r[2] * m[2] + c[0] + p[0]) / g.dx;
    w[1] = (r[3] * m[0] + r[4] * m[1] + r[5] * m[2] + c[1] + p[1]) / g.dy;
    w[2] = (r[6] * m[0] + r[7] * m[1] + r[8] * m[2] + c[2] + p[2]) / g.dz;
}

int fixtures(const char* dir) {
    Grid g{16, 16, 12, 5, 2.0, 2.0, 2.0};
    double c[3];
    center_of(g, c);
    std::vector<double> out;
    out.insert(out.end(), {(double)g.nx, (double)g.ny, (double)g.nz, (double)g.nt, g.dx, g.dy, g.dz});
    for (auto& t : kTruth) out.insert(out.end(), t, t + 6);
    for (std::int64_t t = 0; t < g.nt; ++t) {
        double r[9];
        rotation(kTruth[t], r);
        for (std::int64_t z = 0; z < g.nz; ++z) {
            for (std::int64_t y = 0; y < g.ny; ++y) {
                for (std::int64_t x = 0; x < g.nx; ++x) {
                    // Inverse map: scanner voxel (x,y,z) sees the field at
                    // R^T (y_mm - c - t) + c.
                    const double m[3] = {x * g.dx - c[0] - kTruth[t][0], y * g.dy - c[1] - kTruth[t][1],
                                         z * g.dz - c[2] - kTruth[t][2]};
                    const double fx = r[0] * m[0] + r[3] * m[1] + r[6] * m[2] + c[0];
                    const double fy = r[1] * m[0] + r[4] * m[1] + r[7] * m[2] + c[1];
                    const double fz = r[2] * m[0] + r[5] * m[1] + r[8] * m[2] + c[2];
                    out.push_back(field(fx, fy, fz));
                }
            }
        }
    }
    write_f64(std::string(dir) + "/motion_blobs.f64", out);
    return 0;
}

double clampd(double v, std::int64_t n) {
    if (v < 0.0) return 0.0;
    double h = static_cast<double>(n - 1);
    return v > h ? h : v;
}

double sample(const std::vector<double>& vol, const Grid& g, std::int64_t t, double x, double y, double z) {
    const double cx = clampd(x, g.nx), cy = clampd(y, g.ny), cz = clampd(z, g.nz);
    std::int64_t x0 = (std::int64_t)cx, y0 = (std::int64_t)cy, z0 = (std::int64_t)cz;
    std::int64_t x1 = x0 + 1 > g.nx - 1 ? g.nx - 1 : x0 + 1;
    std::int64_t y1 = y0 + 1 > g.ny - 1 ? g.ny - 1 : y0 + 1;
    std::int64_t z1 = z0 + 1 > g.nz - 1 ? g.nz - 1 : z0 + 1;
    const double fx = cx - x0, fy = cy - y0, fz = cz - z0;
    const std::int64_t base = g.vol_vox() * t, sx = g.nx, sy = g.nx * g.ny;
    auto at = [&](std::int64_t xx, std::int64_t yy, std::int64_t zz) { return vol[base + xx + sx * yy + sy * zz]; };
    double v00 = at(x0, y0, z0) + (at(x1, y0, z0) - at(x0, y0, z0)) * fx;
    double v10 = at(x0, y1, z0) + (at(x1, y1, z0) - at(x0, y1, z0)) * fx;
    double v01 = at(x0, y0, z1) + (at(x1, y0, z1) - at(x0, y0, z1)) * fx;
    double v11 = at(x0, y1, z1) + (at(x1, y1, z1) - at(x0, y1, z1)) * fx;
    double v0 = v00 + (v10 - v00) * fy;
    double v1 = v01 + (v11 - v01) * fy;
    return v0 + (v1 - v0) * fz;
}

bool inside(const Grid& g, const double w[3]) {
    return w[0] >= 0.0 && w[0] <= g.nx - 1 && w[1] >= 0.0 && w[1] <= g.ny - 1 && w[2] >= 0.0 && w[2] <= g.nz - 1;
}

bool solve6(double a[36], const double b[6], double x[6]) {
    double l[36] = {};
    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j <= i; ++j) {
            double s = a[i * 6 + j];
            for (int k = 0; k < j; ++k) s -= l[i * 6 + k] * l[j * 6 + k];
            if (i == j) {
                if (!(s > 0.0) || !std::isfinite(s)) return false;
                l[i * 6 + i] = std::sqrt(s);
            } else {
                l[i * 6 + j] = s / l[j * 6 + j];
            }
        }
    }
    double y[6] = {};
    for (int i = 0; i < 6; ++i) {
        double s = b[i];
        for (int k = 0; k < i; ++k) s -= l[i * 6 + k] * y[k];
        y[i] = s / l[i * 6 + i];
    }
    for (int i = 5; i >= 0; --i) {
        double s = y[i];
        for (int k = i + 1; k < 6; ++k) s -= l[k * 6 + i] * x[k];
        x[i] = s / l[i * 6 + i];
    }
    return true;
}

void drot(const double p[6], int which, double out[9]) {
    // Central finite difference on the rotation only: the twin stays
    // independent of the Sounio analytic derivative code path.
    const double e = 1e-6;
    double pp[6], pm[6], rp[9], rm[9];
    std::memcpy(pp, p, sizeof(pp));
    std::memcpy(pm, p, sizeof(pm));
    pp[which] += e;
    pm[which] -= e;
    rotation(pp, rp);
    rotation(pm, rm);
    for (int i = 0; i < 9; ++i) out[i] = (rp[i] - rm[i]) / (2.0 * e);
}

void estimate_one(const std::vector<double>& vol, const Grid& g, std::int64_t t, std::int64_t ref_t, double p[6]) {
    double c[3];
    center_of(g, c);
    for (int iter = 0; iter < 24; ++iter) {
        double r[9];
        rotation(p, r);
        double d0[9], d1[9], d2[9];
        drot(p, 3, d0);
        drot(p, 4, d1);
        drot(p, 5, d2);
        const double* ds[3] = {d0, d1, d2};
        double a[36] = {};
        double gv[6] = {};
        for (std::int64_t z = 0; z < g.nz; ++z) {
            for (std::int64_t y = 0; y < g.ny; ++y) {
                for (std::int64_t x = 0; x < g.nx; ++x) {
                    double w[3];
                    map_point(g, r, p, c, x, y, z, w);
                    if (!inside(g, w)) continue;
                    double ref = vol[g.vol_vox() * ref_t + x + g.nx * y + g.nx * g.ny * z];
                    double res = sample(vol, g, t, w[0], w[1], w[2]) - ref;
                    double gx = (sample(vol, g, t, w[0] + 1, w[1], w[2]) - sample(vol, g, t, w[0] - 1, w[1], w[2])) * 0.5;
                    double gy = (sample(vol, g, t, w[0], w[1] + 1, w[2]) - sample(vol, g, t, w[0], w[1] - 1, w[2])) * 0.5;
                    double gz = (sample(vol, g, t, w[0], w[1], w[2] + 1) - sample(vol, g, t, w[0], w[1], w[2] - 1)) * 0.5;
                    const double m[3] = {x * g.dx - c[0], y * g.dy - c[1], z * g.dz - c[2]};
                    double jac[6] = {gx / g.dx, gy / g.dy, gz / g.dz, 0, 0, 0};
                    for (int j = 0; j < 3; ++j) {
                        const double* d = ds[j];
                        double vx = (d[0] * m[0] + d[1] * m[1] + d[2] * m[2]) / g.dx;
                        double vy = (d[3] * m[0] + d[4] * m[1] + d[5] * m[2]) / g.dy;
                        double vz = (d[6] * m[0] + d[7] * m[1] + d[8] * m[2]) / g.dz;
                        jac[3 + j] = gx * vx + gy * vy + gz * vz;
                    }
                    for (int i2 = 0; i2 < 6; ++i2) {
                        gv[i2] += jac[i2] * res;
                        for (int j2 = 0; j2 < 6; ++j2) a[i2 * 6 + j2] += jac[i2] * jac[j2];
                    }
                }
            }
        }
        double neg[6];
        for (int i = 0; i < 6; ++i) neg[i] = -gv[i];
        double delta[6] = {};
        if (!solve6(a, neg, delta)) {
            for (int i = 0; i < 6; ++i) a[i * 6 + i] = a[i * 6 + i] * 1.001 + 1e-9;
            if (!solve6(a, neg, delta)) die("singular");
        }
        double step_t = 0, step_r = 0;
        for (int i = 0; i < 6; ++i) {
            p[i] += delta[i];
            if (i < 3) step_t = std::max(step_t, std::fabs(delta[i]));
            else step_r = std::max(step_r, std::fabs(delta[i]));
        }
        if (step_t < 1e-4 && step_r < 1e-5) break;
    }
}

int verify(const char* fixture_path, const char* params_path, const char* corrected_path, const char* qc_path) {
    auto all = read_f64(fixture_path);
    if (all.size() < 7) die("fixture header");
    Grid g{(std::int64_t)all[0], (std::int64_t)all[1], (std::int64_t)all[2], (std::int64_t)all[3], all[4], all[5], all[6]};
    const std::size_t head = 7 + 6 * (std::size_t)g.nt;
    if (all.size() != head + (std::size_t)(g.vol_vox() * g.nt)) die("fixture shape");
    std::vector<double> vol(all.begin() + (std::ptrdiff_t)head, all.end());
    auto sounio_params = read_f64(params_path);
    if (sounio_params.size() != (std::size_t)(6 * g.nt)) die("params shape");

    // Own estimate, both comparisons.
    double p[6] = {};
    double c[3];
    center_of(g, c);
    for (std::int64_t t = 0; t < g.nt; ++t) {
        if (t == 0) {
            for (double& v : p) v = 0.0;
        } else {
            estimate_one(vol, g, t, 0, p);
        }
        for (int j = 0; j < 6; ++j) {
            double got = sounio_params[(std::size_t)(t * 6 + j)];
            double tol = j < 3 ? 5e-4 : 5e-5;
            if (std::fabs(got - p[j]) > tol) {
                std::fprintf(stderr, "MISMATCH params t=%lld j=%d got=%.17g twin=%.17g\n", (long long)t, j, got, p[j]);
                return 1;
            }
            double ttol = j < 3 ? 0.05 : 0.005;
            if (std::fabs(got - kTruth[t][j]) > ttol) {
                std::fprintf(stderr, "MISMATCH recovery t=%lld j=%d got=%.17g truth=%.17g\n", (long long)t, j, got, kTruth[t][j]);
                return 1;
            }
        }
    }
    std::printf("TWIN_OK params\n");

    // Corrected volumes: apply the Sounio parameters ourselves.
    std::vector<double> want = vol;
    for (std::int64_t t = 0; t < g.nt; ++t) {
        double pp[6];
        for (int j = 0; j < 6; ++j) pp[j] = sounio_params[(std::size_t)(t * 6 + j)];
        bool identity = true;
        for (double v : pp) identity = identity && v == 0.0;
        if (identity) continue;
        double r[9];
        rotation(pp, r);
        std::vector<double> src(vol.begin() + (std::ptrdiff_t)(g.vol_vox() * t), vol.begin() + (std::ptrdiff_t)(g.vol_vox() * (t + 1)));
        std::vector<double> single = src;
        // sample() indexes a full 4-D buffer; wrap the single volume via a
        // 1-volume view by temporarily pretending t=0 over `single`.
        std::vector<double> wrap = single;
        for (std::int64_t z = 0; z < g.nz; ++z) {
            for (std::int64_t y = 0; y < g.ny; ++y) {
                for (std::int64_t x = 0; x < g.nx; ++x) {
                    double w[3];
                    map_point(g, r, pp, c, x, y, z, w);
                    want[(std::size_t)(g.vol_vox() * t + x + g.nx * y + g.nx * g.ny * z)] =
                        sample(wrap, g, 0, w[0], w[1], w[2]);
                }
            }
        }
    }
    auto corrected = read_f64(corrected_path);
    if (corrected.size() != want.size()) die("corrected shape");
    for (std::size_t i = 0; i < want.size(); ++i) {
        if (std::fabs(corrected[i] - want[i]) > 1e-12 + 1e-12 * std::fabs(want[i])) {
            std::fprintf(stderr, "MISMATCH corrected[%zu] got=%.17g want=%.17g\n", i, corrected[i], want[i]);
            return 1;
        }
    }
    std::printf("TWIN_OK corrected\n");

    // QC: FD (Power, r=50) from Sounio parameters; DVARS of corrected.
    auto qc = read_f64(qc_path);
    if (qc.size() != (std::size_t)(2 * g.nt)) die("qc shape");
    for (std::int64_t t = 0; t < g.nt; ++t) {
        double fd = 0.0;
        if (t > 0) {
            for (int j = 0; j < 3; ++j) fd += std::fabs(sounio_params[(std::size_t)(t * 6 + j)] - sounio_params[(std::size_t)((t - 1) * 6 + j)]);
            double rot = 0.0;
            for (int j = 3; j < 6; ++j) rot += std::fabs(sounio_params[(std::size_t)(t * 6 + j)] - sounio_params[(std::size_t)((t - 1) * 6 + j)]);
            fd += 50.0 * rot;
        }
        if (std::fabs(qc[(std::size_t)t] - fd) > 1e-12 + 1e-12 * std::fabs(fd)) {
            std::fprintf(stderr, "MISMATCH fd t=%lld got=%.17g want=%.17g\n", (long long)t, qc[(std::size_t)t], fd);
            return 1;
        }
        double dv = 0.0;
        if (t > 0) {
            double ss = 0.0;
            for (std::int64_t i = 0; i < g.vol_vox(); ++i) {
                double d = want[(std::size_t)(g.vol_vox() * t + i)] - want[(std::size_t)(g.vol_vox() * (t - 1) + i)];
                ss += d * d;
            }
            dv = std::sqrt(ss / (double)g.vol_vox());
        }
        if (std::fabs(qc[(std::size_t)(g.nt + t)] - dv) > 1e-12 + 1e-12 * std::fabs(dv)) {
            std::fprintf(stderr, "MISMATCH dvars t=%lld got=%.17g want=%.17g\n", (long long)t, qc[(std::size_t)(g.nt + t)], dv);
            return 1;
        }
    }
    std::printf("TWIN_OK qc\n");
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc >= 2 && std::strcmp(argv[1], "fixtures") == 0 && argc == 3) return fixtures(argv[2]);
    if (argc >= 2 && std::strcmp(argv[1], "verify") == 0 && argc == 6) return verify(argv[2], argv[3], argv[4], argv[5]);
    std::fprintf(stderr, "usage: b3_motion_twin fixtures <dir> | verify <fixture.f64> <params.f64> <corrected.f64> <qc.f64>\n");
    return 64;
}
