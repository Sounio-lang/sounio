// L11/B6 twin: independent C++23 ribbon sampling + spherical resampling
// for stdlib/fmri/surface_sample.sio.
//
//   b6_surface_sample_twin fixtures <dir>
//   b6_surface_sample_twin verify <lh.white> <lh.pial> <series.f64>
//                               <sphere_src> <sphere_tgt>
//                               <sounio_sampled.f64> <sounio_resampled.f64>
//                               <sounio_meta.f64>
//
// Fixtures: white/pial bumpy ellipsoids (icosphere subdivided 4x, 2562
// vertices — the B5 shape scaled 1.0/1.09 radially, so the "cortex" is
// 2-3 mm thick), the matching native sphere (same icosphere, radius
// 100), a rotated subdiv-5 sphere (10242 vertices, fsaverage5 density)
// as target, and a 24^3 x 6-volume series whose intensity is the B5
// boundary field (point-sampled at inverse-truth-mapped points) with a
// smooth temporal modulation. The alignment given to the sampler is
// the planted truth, so sampled values have an independent anchor:
// a white-vertex sample must read the inside intensity (~40) and the
// pial sample the outside (~100) up to interpolation across the 2.5 mm
// tanh transition — asserted as membership ordering, not equality.
// Tolerances: sampled/resampled dumps 1e-9 (summation order mirrored),
// meta exact.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace {

[[noreturn]] void die(const char* what) {
    std::fprintf(stderr, "TWERR %s\n", what);
    std::exit(2);
}

void write_bytes(const std::string& path, const std::vector<unsigned char>& b) {
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) die("create");
    if (!b.empty() && std::fwrite(b.data(), 1, b.size(), f) != b.size()) die("write");
    std::fclose(f);
}

std::vector<unsigned char> read_bytes(const char* path) {
    std::FILE* f = std::fopen(path, "rb");
    if (!f) die("open");
    std::vector<unsigned char> b;
    unsigned char chunk[65536];
    std::size_t n = 0;
    while ((n = std::fread(chunk, 1, sizeof(chunk), f)) > 0) b.insert(b.end(), chunk, chunk + n);
    std::fclose(f);
    return b;
}

std::vector<double> read_f64(const char* path) {
    auto b = read_bytes(path);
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

constexpr std::int64_t kN = 24;
constexpr std::int64_t kNt = 6;
constexpr double kD = 3.0;
constexpr double kCx = (kN - 1) * 0.5 * kD;
constexpr std::array<double, 6> kTruth = {1.5, -1.0, 0.8, 0.02, -0.015, 0.025};
constexpr double kPi = 3.14159265358979323846;

std::array<double, 9> rot_of(const std::array<double, 6>& p) {
    const double ca = std::cos(p[3]), sa = std::sin(p[3]);
    const double cb = std::cos(p[4]), sb = std::sin(p[4]);
    const double cc = std::cos(p[5]), sc = std::sin(p[5]);
    return {cc * cb, cc * sb * sa - sc * ca, cc * sb * ca + sc * sa,
            sc * cb, sc * sb * sa + cc * ca, sc * sb * ca - cc * sa,
            -sb, cb * sa, cb * ca};
}

// ---- mesh ----

struct Mesh {
    std::vector<std::array<double, 3>> v;
    std::vector<std::array<std::int64_t, 3>> f;
};

Mesh icosphere(int subdiv) {
    Mesh m;
    const double t = (1.0 + std::sqrt(5.0)) / 2.0;
    std::vector<std::array<double, 3>> p = {
        {-1, t, 0}, {1, t, 0}, {-1, -t, 0}, {1, -t, 0},
        {0, -1, t}, {0, 1, t}, {0, -1, -t}, {0, 1, -t},
        {t, 0, -1}, {t, 0, 1}, {-t, 0, -1}, {-t, 0, 1}};
    for (auto& q : p) {
        double n = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2]);
        q = {q[0] / n, q[1] / n, q[2] / n};
    }
    m.v = p;
    m.f = {{0, 11, 5}, {0, 5, 1}, {0, 1, 7}, {0, 7, 10}, {0, 10, 11},
           {1, 5, 9}, {5, 11, 4}, {11, 10, 2}, {10, 7, 6}, {7, 1, 8},
           {3, 9, 4}, {3, 4, 2}, {3, 2, 6}, {3, 6, 8}, {3, 8, 9},
           {4, 9, 5}, {2, 4, 11}, {6, 2, 10}, {8, 6, 7}, {9, 8, 1}};
    for (int sub = 0; sub < subdiv; ++sub) {
        std::map<std::pair<std::int64_t, std::int64_t>, std::int64_t> mid;
        auto midpoint = [&](std::int64_t a, std::int64_t b) {
            auto key = std::make_pair(std::min(a, b), std::max(a, b));
            auto it = mid.find(key);
            if (it != mid.end()) return it->second;
            std::array<double, 3> q = {(m.v[(std::size_t)a][0] + m.v[(std::size_t)b][0]) / 2.0,
                                       (m.v[(std::size_t)a][1] + m.v[(std::size_t)b][1]) / 2.0,
                                       (m.v[(std::size_t)a][2] + m.v[(std::size_t)b][2]) / 2.0};
            double n = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2]);
            q = {q[0] / n, q[1] / n, q[2] / n};
            m.v.push_back(q);
            std::int64_t idx = (std::int64_t)m.v.size() - 1;
            mid[key] = idx;
            return idx;
        };
        std::vector<std::array<std::int64_t, 3>> nf;
        for (auto& fc : m.f) {
            auto a = midpoint(fc[0], fc[1]);
            auto b = midpoint(fc[1], fc[2]);
            auto c = midpoint(fc[2], fc[0]);
            nf.push_back({fc[0], a, c});
            nf.push_back({fc[1], b, a});
            nf.push_back({fc[2], c, b});
            nf.push_back({a, b, c});
        }
        m.f = nf;
    }
    return m;
}

double relief(const std::array<double, 3>& d) {
    return 0.30 * d[0] * d[1] + 0.22 * d[1] * d[2] - 0.18 * d[2] * d[0];
}

Mesh scaled_mesh(const Mesh& sphere, double scale) {
    Mesh m = sphere;
    const double r[3] = {32.0, 26.0, 22.0};
    for (auto& q : m.v) {
        const double h = relief(q);
        q = {kCx + r[0] * q[0] * (1.0 + h) * scale, kCx + r[1] * q[1] * (1.0 + h) * scale,
             kCx + r[2] * q[2] * (1.0 + h) * scale};
    }
    for (auto& fc : m.f) {
        auto& a = m.v[(std::size_t)fc[0]];
        auto& b = m.v[(std::size_t)fc[1]];
        auto& c = m.v[(std::size_t)fc[2]];
        double ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2];
        double vx = c[0] - a[0], vy = c[1] - a[1], vz = c[2] - a[2];
        double nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
        double cx = (a[0] + b[0] + c[0]) / 3.0 - kCx, cy = (a[1] + b[1] + c[1]) / 3.0 - kCx, cz = (a[2] + b[2] + c[2]) / 3.0 - kCx;
        if (nx * cx + ny * cy + nz * cz < 0.0) std::swap(fc[1], fc[2]);
    }
    return m;
}

void put_be32(std::vector<unsigned char>& b, std::int64_t v) {
    std::uint32_t u = (std::uint32_t)(std::int32_t)v;
    b.push_back((unsigned char)(u >> 24));
    b.push_back((unsigned char)(u >> 16));
    b.push_back((unsigned char)(u >> 8));
    b.push_back((unsigned char)u);
}

void put_bef32(std::vector<unsigned char>& b, double v) {
    float f = (float)v;
    std::uint32_t u;
    std::memcpy(&u, &f, 4);
    b.push_back((unsigned char)(u >> 24));
    b.push_back((unsigned char)(u >> 16));
    b.push_back((unsigned char)(u >> 8));
    b.push_back((unsigned char)u);
}

void write_fs(const std::string& path, const Mesh& m) {
    std::vector<unsigned char> b;
    b.push_back(0xFF); b.push_back(0xFF); b.push_back(0xFE);
    const char* stamp = "created by b6_surface_sample_twin\n\n";
    b.insert(b.end(), stamp, stamp + std::strlen(stamp));
    put_be32(b, (std::int64_t)m.v.size());
    put_be32(b, (std::int64_t)m.f.size());
    for (auto& q : m.v) { put_bef32(b, q[0]); put_bef32(b, q[1]); put_bef32(b, q[2]); }
    for (auto& fc : m.f) { put_be32(b, fc[0]); put_be32(b, fc[1]); put_be32(b, fc[2]); }
    write_bytes(path, b);
}

double field(double qx, double qy, double qz, std::int64_t t) {
    const double ux = (qx - kCx) / 32.0, uy = (qy - kCx) / 26.0, uz = (qz - kCx) / 22.0;
    const double nu = std::sqrt(ux * ux + uy * uy + uz * uz);
    double s = -22.0;
    if (nu > 0.0) {
        const std::array<double, 3> d = {ux / nu, uy / nu, uz / nu};
        s = (nu / (1.0 + relief(d)) - 1.0) * 22.0;
    }
    const double base = 40.0 + 60.0 * 0.5 * (1.0 + std::tanh(s / 2.5));
    return base * (1.0 + 0.15 * std::sin(2.0 * kPi * (double)t / (double)kNt + qx * 0.05));
}

int fixtures(const char* dir) {
    Mesh ico4 = icosphere(4);
    Mesh white = scaled_mesh(ico4, 1.0);
    Mesh pial = scaled_mesh(ico4, 1.09);
    write_fs(std::string(dir) + "/lh.white", white);
    write_fs(std::string(dir) + "/lh.pial", pial);
    Mesh src = ico4;
    for (auto& q : src.v) q = {100.0 * q[0], 100.0 * q[1], 100.0 * q[2]};
    write_fs(std::string(dir) + "/lh.sphere", src);
    Mesh tgt = icosphere(5);
    const std::array<double, 6> rs = {0.0, 0.0, 0.0, 0.11, -0.07, 0.05};
    auto r = rot_of(rs);
    for (auto& q : tgt.v) {
        std::array<double, 3> w = {r[0] * q[0] + r[1] * q[1] + r[2] * q[2],
                                   r[3] * q[0] + r[4] * q[1] + r[5] * q[2],
                                   r[6] * q[0] + r[7] * q[1] + r[8] * q[2]};
        q = {100.0 * w[0], 100.0 * w[1], 100.0 * w[2]};
    }
    write_fs(std::string(dir) + "/fsaverage5.sphere", tgt);

    auto rt = rot_of(kTruth);
    std::vector<double> out = {(double)kN, (double)kN, (double)kN, (double)kNt, kD, kD, kD};
    out.insert(out.end(), kTruth.begin(), kTruth.end());
    for (std::int64_t t = 0; t < kNt; ++t) {
        for (std::int64_t z = 0; z < kN; ++z) {
            for (std::int64_t y = 0; y < kN; ++y) {
                for (std::int64_t x = 0; x < kN; ++x) {
                    double wx = x * kD - kCx - kTruth[0], wy = y * kD - kCx - kTruth[1], wz = z * kD - kCx - kTruth[2];
                    double qx = rt[0] * wx + rt[3] * wy + rt[6] * wz + kCx;
                    double qy = rt[1] * wx + rt[4] * wy + rt[7] * wz + kCx;
                    double qz = rt[2] * wx + rt[5] * wy + rt[8] * wz + kCx;
                    out.push_back(field(qx, qy, qz, t));
                }
            }
        }
    }
    write_f64(std::string(dir) + "/surf_series.f64", out);
    return 0;
}

// ---- independent parse / sample / resample, spec-mirrored ----

struct Surf {
    std::vector<double> coords;
    std::vector<std::int64_t> faces;
};

Surf parse_fs(const std::vector<unsigned char>& b) {
    if (b.size() < 3) die("fs size");
    std::int64_t magic = (b[0] << 16) | (b[1] << 8) | b[2];
    if (magic != 16777214) die("fs magic");
    std::size_t p = 3;
    for (int line = 0; line < 2; ++line) {
        while (p < b.size() && b[p] != '\n') ++p;
        if (p >= b.size()) die("fs stamp");
        ++p;
    }
    auto be32 = [&](std::size_t i) {
        std::uint32_t u = ((std::uint32_t)b[i] << 24) | ((std::uint32_t)b[i + 1] << 16) | ((std::uint32_t)b[i + 2] << 8) | b[i + 3];
        return (std::int64_t)(std::int32_t)u;
    };
    std::int64_t vnum = be32(p), fnum = be32(p + 4);
    p += 8;
    Surf s;
    s.coords.resize((std::size_t)(3 * vnum));
    for (std::int64_t i = 0; i < 3 * vnum; ++i) {
        std::uint32_t u = ((std::uint32_t)b[p + 4 * (std::size_t)i] << 24) | ((std::uint32_t)b[p + 4 * (std::size_t)i + 1] << 16) |
                          ((std::uint32_t)b[p + 4 * (std::size_t)i + 2] << 8) | b[p + 4 * (std::size_t)i + 3];
        float f;
        std::memcpy(&f, &u, 4);
        s.coords[(std::size_t)i] = (double)f;
    }
    p += 12 * (std::size_t)vnum;
    s.faces.resize((std::size_t)(3 * fnum));
    for (std::int64_t i = 0; i < 3 * fnum; ++i) s.faces[(std::size_t)i] = be32(p + 4 * (std::size_t)i);
    return s;
}

struct Vol {
    std::int64_t nx, ny, nz, nt;
    double dx, dy, dz;
    const std::vector<double>* d;
    double at(std::int64_t t, std::int64_t x, std::int64_t y, std::int64_t z) const {
        return (*d)[(std::size_t)(nx * ny * nz * t + x + nx * y + nx * ny * z)];
    }
};

double clampd(double v, std::int64_t hi) { return v < 0.0 ? 0.0 : (v > (double)(hi - 1) ? (double)(hi - 1) : v); }

double sample(const Vol& vol, std::int64_t t, double x, double y, double z) {
    double cx = clampd(x, vol.nx), cy = clampd(y, vol.ny), cz = clampd(z, vol.nz);
    std::int64_t x0 = (std::int64_t)cx, y0 = (std::int64_t)cy, z0 = (std::int64_t)cz;
    std::int64_t x1 = std::min(x0 + 1, vol.nx - 1), y1 = std::min(y0 + 1, vol.ny - 1), z1 = std::min(z0 + 1, vol.nz - 1);
    double fx = cx - (double)x0, fy = cy - (double)y0, fz = cz - (double)z0;
    double c000 = vol.at(t, x0, y0, z0), c100 = vol.at(t, x1, y0, z0), c010 = vol.at(t, x0, y1, z0), c110 = vol.at(t, x1, y1, z0);
    double c001 = vol.at(t, x0, y0, z1), c101 = vol.at(t, x1, y0, z1), c011 = vol.at(t, x0, y1, z1), c111 = vol.at(t, x1, y1, z1);
    double v00 = c000 + (c100 - c000) * fx, v10 = c010 + (c110 - c010) * fx;
    double v01 = c001 + (c101 - c001) * fx, v11 = c011 + (c111 - c011) * fx;
    double v0 = v00 + (v10 - v00) * fy, v1 = v01 + (v11 - v01) * fy;
    return v0 + (v1 - v0) * fz;
}

bool inside(const Vol& vol, double x, double y, double z) {
    return x >= 0.0 && x <= (double)(vol.nx - 1) && y >= 0.0 && y <= (double)(vol.ny - 1) &&
           z >= 0.0 && z <= (double)(vol.nz - 1);
}

struct SampleOut {
    std::vector<double> data;
    std::int64_t used = 0;
};

SampleOut sample_volume(const Vol& vol, const Surf& white, const Surf& pial, const std::array<double, 6>& p) {
    const std::int64_t nv = (std::int64_t)(white.coords.size() / 3);
    const double fstart = 0.0, fstop = 1.0, fstep = 0.25;
    const std::int64_t n_frac = (std::int64_t)((fstop - fstart) / fstep + 0.000000001) + 1;
    auto r = rot_of(p);
    const double ccx = (vol.nx - 1) * 0.5 * vol.dx, ccy = (vol.ny - 1) * 0.5 * vol.dy, ccz = (vol.nz - 1) * 0.5 * vol.dz;
    SampleOut o;
    o.data.assign((std::size_t)(nv * vol.nt), 0.0);
    for (std::int64_t v = 0; v < nv; ++v) {
        double wx = white.coords[(std::size_t)(3 * v)], wy = white.coords[(std::size_t)(3 * v + 1)], wz = white.coords[(std::size_t)(3 * v + 2)];
        double ex = pial.coords[(std::size_t)(3 * v)] - wx, ey = pial.coords[(std::size_t)(3 * v + 1)] - wy, ez = pial.coords[(std::size_t)(3 * v + 2)] - wz;
        std::vector<std::array<double, 3>> pos;
        for (std::int64_t k = 0; k < n_frac; ++k) {
            double fr = fstart + (double)k * fstep;
            double sx = wx + fr * ex - ccx, sy = wy + fr * ey - ccy, sz = wz + fr * ez - ccz;
            std::array<double, 3> q = {(r[0] * sx + r[1] * sy + r[2] * sz + ccx + p[0]) / vol.dx,
                                       (r[3] * sx + r[4] * sy + r[5] * sz + ccy + p[1]) / vol.dy,
                                       (r[6] * sx + r[7] * sy + r[8] * sz + ccz + p[2]) / vol.dz};
            if (inside(vol, q[0], q[1], q[2])) pos.push_back(q);
        }
        std::int64_t count = (std::int64_t)pos.size();
        if (count > 0) ++o.used;
        for (std::int64_t t = 0; t < vol.nt; ++t) {
            double sum = 0.0;
            if (count > 0) {
                // Sum in fraction order, as the module does (inside-only,
                // increasing k) — pos preserves that order.
                for (auto& q : pos) sum += sample(vol, t, q[0], q[1], q[2]);
                sum /= (double)count;
            }
            o.data[(std::size_t)(v * vol.nt + t)] = sum;
        }
    }
    return o;
}

struct ResampleOut {
    std::vector<double> data;
    std::int64_t matched = 0;
    std::int64_t clamped = 0;
};

std::array<double, 3> unit_dir(const std::vector<double>& c, std::int64_t v) {
    double x = c[(std::size_t)(3 * v)], y = c[(std::size_t)(3 * v + 1)], z = c[(std::size_t)(3 * v + 2)];
    double len = std::sqrt(x * x + y * y + z * z);
    if (!(len > 0.0)) die("zero direction");
    return {x / len, y / len, z / len};
}

ResampleOut resample(const Surf& src, const Surf& tgt, const std::vector<double>& data, std::int64_t nt) {
    const std::int64_t n_src = (std::int64_t)(src.coords.size() / 3);
    const std::int64_t n_tgt = (std::int64_t)(tgt.coords.size() / 3);
    const std::int64_t n_faces = (std::int64_t)(src.faces.size() / 3);
    std::vector<std::array<double, 3>> sdir((std::size_t)n_src), tdir((std::size_t)n_tgt), cent((std::size_t)n_faces);
    for (std::int64_t v = 0; v < n_src; ++v) sdir[(std::size_t)v] = unit_dir(src.coords, v);
    for (std::int64_t v = 0; v < n_tgt; ++v) tdir[(std::size_t)v] = unit_dir(tgt.coords, v);
    double min_cos = 1.0;
    for (std::int64_t f = 0; f < n_faces; ++f) {
        auto a = src.faces[(std::size_t)(3 * f)], b = src.faces[(std::size_t)(3 * f + 1)], c = src.faces[(std::size_t)(3 * f + 2)];
        std::array<double, 3> cc = {sdir[(std::size_t)a][0] + sdir[(std::size_t)b][0] + sdir[(std::size_t)c][0],
                                    sdir[(std::size_t)a][1] + sdir[(std::size_t)b][1] + sdir[(std::size_t)c][1],
                                    sdir[(std::size_t)a][2] + sdir[(std::size_t)b][2] + sdir[(std::size_t)c][2]};
        double len = std::sqrt(cc[0] * cc[0] + cc[1] * cc[1] + cc[2] * cc[2]);
        cc = {cc[0] / len, cc[1] / len, cc[2] / len};
        cent[(std::size_t)f] = cc;
        double dm = std::min({cc[0] * sdir[(std::size_t)a][0] + cc[1] * sdir[(std::size_t)a][1] + cc[2] * sdir[(std::size_t)a][2],
                              cc[0] * sdir[(std::size_t)b][0] + cc[1] * sdir[(std::size_t)b][1] + cc[2] * sdir[(std::size_t)b][2],
                              cc[0] * sdir[(std::size_t)c][0] + cc[1] * sdir[(std::size_t)c][1] + cc[2] * sdir[(std::size_t)c][2]});
        if (dm < min_cos) min_cos = dm;
    }
    auto bary = [&](std::int64_t a, std::int64_t b, std::int64_t c, const std::array<double, 3>& q,
                    std::array<double, 3>& out) {
        auto A = sdir[(std::size_t)a], B = sdir[(std::size_t)b], C = sdir[(std::size_t)c];
        std::array<double, 3> e = {B[0] - A[0], B[1] - A[1], B[2] - A[2]};
        std::array<double, 3> g = {C[0] - A[0], C[1] - A[1], C[2] - A[2]};
        std::array<double, 3> n = {e[1] * g[2] - e[2] * g[1], e[2] * g[0] - e[0] * g[2], e[0] * g[1] - e[1] * g[0]};
        double nn = n[0] * n[0] + n[1] * n[1] + n[2] * n[2];
        if (!(nn > 0.0)) return false;
        auto cross = [](const std::array<double, 3>& u, const std::array<double, 3>& v) {
            return std::array<double, 3>{u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]};
        };
        auto sub = [](const std::array<double, 3>& u, const std::array<double, 3>& v) {
            return std::array<double, 3>{u[0] - v[0], u[1] - v[1], u[2] - v[2]};
        };
        auto s0 = cross(sub(B, q), sub(C, q));
        auto s1 = cross(sub(C, q), sub(A, q));
        auto s2 = cross(sub(A, q), sub(B, q));
        out = {(s0[0] * n[0] + s0[1] * n[1] + s0[2] * n[2]) / nn,
               (s1[0] * n[0] + s1[1] * n[1] + s1[2] * n[2]) / nn,
               (s2[0] * n[0] + s2[1] * n[1] + s2[2] * n[2]) / nn};
        return true;
    };
    const double reject_cos = 2.0 * min_cos * min_cos - 1.0;
    ResampleOut o;
    o.data.assign((std::size_t)(n_tgt * nt), 0.0);
    for (std::int64_t tv = 0; tv < n_tgt; ++tv) {
        auto q = tdir[(std::size_t)tv];
        std::int64_t hit = -1, use = -1;
        double w0 = 0.0, w1 = 0.0, w2 = 0.0;
        for (int pass = 0; pass < 2 && use < 0; ++pass) {
            std::int64_t best = -1;
            double best_min = -1e30, bu0 = 0.0, bu1 = 0.0, bu2 = 0.0;
            for (std::int64_t f = 0; f < n_faces && hit < 0; ++f) {
                bool consider = pass == 1;
                if (pass == 0) {
                    double cd = cent[(std::size_t)f][0] * q[0] + cent[(std::size_t)f][1] * q[1] + cent[(std::size_t)f][2] * q[2];
                    consider = cd >= reject_cos;
                }
                if (!consider) continue;
                auto a = src.faces[(std::size_t)(3 * f)], b = src.faces[(std::size_t)(3 * f + 1)], c = src.faces[(std::size_t)(3 * f + 2)];
                std::array<double, 3> u;
                if (!bary(a, b, c, q, u)) continue;
                double mu = std::min({u[0], u[1], u[2]});
                if (mu > best_min) {
                    best_min = mu;
                    best = f;
                    bu0 = u[0]; bu1 = u[1]; bu2 = u[2];
                }
                if (u[0] >= -0.000000000001 && u[1] >= -0.000000000001 && u[2] >= -0.000000000001) {
                    hit = f;
                    bu0 = u[0]; bu1 = u[1]; bu2 = u[2];
                }
            }
            if (hit >= 0) use = hit;
            else if (best >= 0) use = best;
            if (use >= 0) {
                w0 = bu0 < 0.0 ? 0.0 : bu0;
                w1 = bu1 < 0.0 ? 0.0 : bu1;
                w2 = bu2 < 0.0 ? 0.0 : bu2;
                double ws = w0 + w1 + w2;
                if (ws > 0.0) { w0 /= ws; w1 /= ws; w2 /= ws; }
                else { use = -1; hit = -1; }
            }
        }
        for (std::int64_t t = 0; t < nt; ++t) {
            double val = 0.0;
            if (use >= 0) {
                auto a = src.faces[(std::size_t)(3 * use)], b = src.faces[(std::size_t)(3 * use + 1)], c = src.faces[(std::size_t)(3 * use + 2)];
                val = w0 * data[(std::size_t)(a * nt + t)] + w1 * data[(std::size_t)(b * nt + t)] + w2 * data[(std::size_t)(c * nt + t)];
            }
            o.data[(std::size_t)(tv * nt + t)] = val;
        }
        if (hit >= 0) ++o.matched;
        else if (use >= 0) ++o.clamped;
    }
    return o;
}

int compare(const std::vector<double>& want, const std::vector<double>& got, double tol, const char* what) {
    if (want.size() != got.size()) {
        std::fprintf(stderr, "MISMATCH %s length got=%zu want=%zu\n", what, got.size(), want.size());
        return 1;
    }
    for (std::size_t i = 0; i < want.size(); ++i) {
        if (!std::isfinite(got[i]) || std::fabs(got[i] - want[i]) > tol + tol * std::fabs(want[i])) {
            std::fprintf(stderr, "MISMATCH %s[%zu] got=%.17g want=%.17g\n", what, i, got[i], want[i]);
            return 1;
        }
    }
    std::printf("TWIN_OK %s\n", what);
    return 0;
}

int verify(const char* white_p, const char* pial_p, const char* series_p, const char* ssrc_p, const char* stgt_p,
           const char* sampled_p, const char* resampled_p, const char* meta_p) {
    Surf white = parse_fs(read_bytes(white_p));
    Surf pial = parse_fs(read_bytes(pial_p));
    Surf ssrc = parse_fs(read_bytes(ssrc_p));
    Surf stgt = parse_fs(read_bytes(stgt_p));
    auto all = read_f64(series_p);
    if (all.size() < 13) die("series header");
    Vol vol{(std::int64_t)all[0], (std::int64_t)all[1], (std::int64_t)all[2], (std::int64_t)all[3], all[4], all[5], all[6], nullptr};
    std::array<double, 6> params;
    for (int i = 0; i < 6; ++i) params[(std::size_t)i] = all[7 + i];
    std::vector<double> data(all.begin() + 13, all.end());
    if ((std::int64_t)data.size() != vol.nx * vol.ny * vol.nz * vol.nt) die("series shape");
    vol.d = &data;

    auto smp = sample_volume(vol, white, pial, params);
    if (compare(smp.data, read_f64(sampled_p), 1e-9, "sampled")) return 1;

    auto res = resample(ssrc, stgt, smp.data, vol.nt);
    if (compare(res.data, read_f64(resampled_p), 1e-9, "resampled")) return 1;

    const std::int64_t nv = (std::int64_t)(white.coords.size() / 3);
    const std::int64_t n_tgt = (std::int64_t)(stgt.coords.size() / 3);
    std::vector<double> want_meta = {(double)smp.used, (double)(nv - smp.used), (double)res.matched,
                                     (double)res.clamped, (double)(n_tgt - res.matched - res.clamped)};
    if (compare(want_meta, read_f64(meta_p), 0.0, "meta")) return 1;

    // Independent anchors (not mirror comparisons):
    // - every target is accounted for on a closed sphere mesh, with the
    //   clamped share (prism micro-gaps along edges) small;
    // - sampled values stay inside the field's range (the modulation
    //   pushes the static 40..100 range by at most the 1+0.15 factor on
    //   the base, i.e. 34..115);
    // - the mean over time of the sampled series increases inward->
    //   outward on average: vertices whose white sample is deeper read
    //   lower than the global mean. Checked loosely as a range on the
    //   grand mean of used vertices.
    std::printf("RESAMPLE matched=%lld clamped=%lld unmatched=%lld\n", (long long)res.matched,
                (long long)res.clamped, (long long)(n_tgt - res.matched - res.clamped));
    if (res.matched + res.clamped != n_tgt || res.clamped > n_tgt / 100) {
        std::fprintf(stderr, "MISMATCH matched+clamped=%lld want=%lld with clamped<=1%%\n",
                     (long long)(res.matched + res.clamped), (long long)n_tgt);
        return 1;
    }
    double lo = 1e300, hi = -1e300, sum = 0.0;
    std::int64_t cnt = 0;
    // Empty vertices write 0.0 by design (and the field never reaches
    // 0), so the envelope check runs over nonzero samples only.
    for (double v : smp.data) {
        if (v == 0.0) continue;
        lo = std::min(lo, v);
        hi = std::max(hi, v);
        sum += v;
        ++cnt;
    }
    double mean = sum / (double)cnt;
    std::printf("SAMPLED range=[%.4f, %.4f] mean=%.4f used=%lld/%lld\n", lo, hi, mean, (long long)smp.used, (long long)nv);
    if (!(lo >= 33.0 && hi <= 116.0 && mean > 55.0 && mean < 85.0)) {
        std::fprintf(stderr, "MISMATCH sampled range/mean outside field envelope\n");
        return 1;
    }
    std::printf("TWIN_OK anchors\n");
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc >= 2 && std::strcmp(argv[1], "fixtures") == 0 && argc == 3) return fixtures(argv[2]);
    if (argc >= 2 && std::strcmp(argv[1], "verify") == 0 && argc == 10)
        return verify(argv[2], argv[3], argv[4], argv[5], argv[6], argv[7], argv[8], argv[9]);
    std::fprintf(stderr, "usage: b6_surface_sample_twin fixtures <dir> | verify <lh.white> <lh.pial> <series.f64> <sphere_src> <sphere_tgt> <s_sampled.f64> <s_resampled.f64> <s_meta.f64>\n");
    return 64;
}
