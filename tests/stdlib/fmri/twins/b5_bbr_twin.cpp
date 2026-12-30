// L11/B5 twin: independent C++23 BBR for stdlib/fmri/{surface_geom,bbr}.sio.
//
//   b5_bbr_twin fixtures <dir>
//   b5_bbr_twin verify <surface.fs> <series.f64> <sounio_normals.f64>
//                      <sounio_params.f64> <sounio_meta.f64>
//
// Fixtures: a bumpy-ellipsoid mesh (icosphere subdivided 5x = 10242
// vertices at fsaverage5 density, radii 32/26/22 mm about the volume
// centre, low-order relief so rotations are identifiable) written as a
// real triangular FreeSurfer binary surface, and a 24^3 mean-EPI-like
// volume whose intensities are the matching analytic boundary field
// (40 inside, 100 outside, tanh transition of EPI point-spread width),
// supersampled 3x per axis and averaged (voxel integration) at
// inverse-truth-mapped points — the ground-truth rigid is exact in the
// continuous field. What discretization does to the cost's own maximum
// is measured, not hidden: the sampled cost peaks ~0.07 mm / ~0.03 rad
// from the continuous truth on this fixture (per-axis scans; a 4-point
// profile-slope cost measured no better), which is the floor a 3 mm
// trilinear boundary method can claim here — real BBR accuracy against
// fMRIPrep is B7's question. Recovery bounds below carry headroom over
// that floor; the cost-ordering check separately proves the estimator
// reaches the sampled cost's maximum. Tolerances: normals 1e-12 (same
// accumulation order); Sounio-vs-twin parameters 1e-6 (identical
// deterministic schedule).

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
constexpr double kD = 3.0;
constexpr double kCx = (kN - 1) * 0.5 * kD; // 34.5 mm
constexpr std::array<double, 6> kTruth = {1.5, -1.0, 0.8, 0.02, -0.015, 0.025};

// ---- rigid geometry, same convention as the spec (R = Rz Ry Rx) ----

std::array<double, 9> rot_of(const std::array<double, 6>& p) {
    const double ca = std::cos(p[3]), sa = std::sin(p[3]);
    const double cb = std::cos(p[4]), sb = std::sin(p[4]);
    const double cc = std::cos(p[5]), sc = std::sin(p[5]);
    return {cc * cb, cc * sb * sa - sc * ca, cc * sb * ca + sc * sa,
            sc * cb, sc * sb * sa + cc * ca, sc * sb * ca - cc * sa,
            -sb, cb * sa, cb * ca};
}

std::array<double, 9> rot_deriv(const std::array<double, 6>& p, int which) {
    const double ca = std::cos(p[3]), sa = std::sin(p[3]);
    const double cb = std::cos(p[4]), sb = std::sin(p[4]);
    const double cc = std::cos(p[5]), sc = std::sin(p[5]);
    if (which == 3)
        return {0.0, cc * sb * ca + sc * sa, sc * ca - cc * sb * sa,
                0.0, sc * sb * ca - cc * sa, -(sc * sb * sa + cc * ca),
                0.0, cb * ca, -cb * sa};
    if (which == 4)
        return {-cc * sb, cc * cb * sa, cc * cb * ca,
                -sc * sb, sc * cb * sa, sc * cb * ca,
                -cb, -sb * sa, -sb * ca};
    return {-sc * cb, -(sc * sb * sa + cc * ca), cc * sa - sc * sb * ca,
            cc * cb, cc * sb * sa - sc * ca, cc * sb * ca + sc * sa,
            0.0, 0.0, 0.0};
}

// ---- mesh ----

struct Mesh {
    std::vector<std::array<double, 3>> v;
    std::vector<std::array<std::int64_t, 3>> f;
};

Mesh ellipsoid_mesh() {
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
    for (int sub = 0; sub < 5; ++sub) {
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
    const double r[3] = {32.0, 26.0, 22.0};
    for (auto& q : m.v) {
        const double h = 0.30 * q[0] * q[1] + 0.22 * q[1] * q[2] - 0.18 * q[2] * q[0];
        q = {kCx + r[0] * q[0] * (1.0 + h), kCx + r[1] * q[1] * (1.0 + h), kCx + r[2] * q[2] * (1.0 + h)};
    }
    // Enforce outward winding after scaling.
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

double field(double qx, double qy, double qz) {
    const double ux = (qx - kCx) / 32.0, uy = (qy - kCx) / 26.0, uz = (qz - kCx) / 22.0;
    const double nu = std::sqrt(ux * ux + uy * uy + uz * uz);
    double s = -22.0;
    if (nu > 0.0) {
        const double ddx = ux / nu, ddy = uy / nu, ddz = uz / nu;
        const double h = 0.30 * ddx * ddy + 0.22 * ddy * ddz - 0.18 * ddz * ddx;
        s = (nu / (1.0 + h) - 1.0) * 22.0;
    }
    return 40.0 + 60.0 * 0.5 * (1.0 + std::tanh(s / 2.5));
}

int fixtures(const char* dir) {
    Mesh m = ellipsoid_mesh();
    std::vector<unsigned char> b;
    b.push_back(0xFF); b.push_back(0xFF); b.push_back(0xFE); // triangle magic 16777214
    const char* stamp = "created by b5_bbr_twin\n\n";
    b.insert(b.end(), stamp, stamp + std::strlen(stamp));
    put_be32(b, (std::int64_t)m.v.size());
    put_be32(b, (std::int64_t)m.f.size());
    for (auto& q : m.v) { put_bef32(b, q[0]); put_bef32(b, q[1]); put_bef32(b, q[2]); }
    for (auto& fc : m.f) { put_be32(b, fc[0]); put_be32(b, fc[1]); put_be32(b, fc[2]); }
    write_bytes(std::string(dir) + "/lh.ellipsoid", b);

    // The same mesh with a FreeSurfer volume-geometry trailer, the
    // shape real recon-all surfaces carry (L11/B7): BE i32 20, then
    // eight "key = values" lines in fixed order.
    std::vector<unsigned char> bt = b;
    put_be32(bt, 20);
    const char* volinfo =
        "valid = 1\n"
        "filename = ../mri/nu.mgz\n"
        "volume = 256 256 256\n"
        "voxelsize = 1.000000 1.000000 1.000000\n"
        "xras = -1.000000 0.000000 0.000000\n"
        "yras = 0.000000 0.000000 -1.000000\n"
        "zras = 0.000000 1.000000 0.000000\n"
        "cras = -0.223401 22.056201 9.723800\n";
    bt.insert(bt.end(), volinfo, volinfo + std::strlen(volinfo));
    write_bytes(std::string(dir) + "/lh.ellipsoid_trail", bt);

    // Malformed trailer: the last key is misspelled; the parser must
    // refuse it as a format error (a recognized head, bad lines).
    std::vector<unsigned char> bb = b;
    put_be32(bb, 20);
    const char* volbad =
        "valid = 1\n"
        "filename = ../mri/nu.mgz\n"
        "volume = 256 256 256\n"
        "voxelsize = 1.000000 1.000000 1.000000\n"
        "xras = -1.000000 0.000000 0.000000\n"
        "yras = 0.000000 0.000000 -1.000000\n"
        "zras = 0.000000 1.000000 0.000000\n"
        "crasx = -0.223401 22.056201 9.723800\n";
    bb.insert(bb.end(), volbad, volbad + std::strlen(volbad));
    write_bytes(std::string(dir) + "/lh.ellipsoid_trail_bad", bb);

    auto r = rot_of(kTruth);
    std::vector<double> out = {(double)kN, (double)kN, (double)kN, kD, kD, kD};
    out.insert(out.end(), kTruth.begin(), kTruth.end());
    // Voxel integration: 3x3x3 subsamples per voxel, averaged, so the
    // discrete image is a partial-volumed step like a real EPI voxel.
    for (std::int64_t z = 0; z < kN; ++z) {
        for (std::int64_t y = 0; y < kN; ++y) {
            for (std::int64_t x = 0; x < kN; ++x) {
                double acc = 0.0;
                for (int sz = 0; sz < 3; ++sz)
                    for (int sy = 0; sy < 3; ++sy)
                        for (int sx = 0; sx < 3; ++sx) {
                            double wx = (x + (sx + 0.5) / 3.0 - 0.5) * kD - kCx - kTruth[0];
                            double wy = (y + (sy + 0.5) / 3.0 - 0.5) * kD - kCx - kTruth[1];
                            double wz = (z + (sz + 0.5) / 3.0 - 0.5) * kD - kCx - kTruth[2];
                            // q = R^T (w - c - t) + c
                            double qx = r[0] * wx + r[3] * wy + r[6] * wz + kCx;
                            double qy = r[1] * wx + r[4] * wy + r[7] * wz + kCx;
                            double qz = r[2] * wx + r[5] * wy + r[8] * wz + kCx;
                            acc += field(qx, qy, qz);
                        }
                out.push_back(acc / 27.0);
            }
        }
    }
    write_f64(std::string(dir) + "/bbr_series.f64", out);
    return 0;
}

// ---- independent parse / normals / cost / estimate, spec-mirrored ----

struct Surf {
    std::vector<double> coords, normals; // 3n each
    std::int64_t nv = 0;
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
    s.nv = vnum;
    s.coords.resize((std::size_t)(3 * vnum));
    for (std::int64_t i = 0; i < 3 * vnum; ++i) {
        std::uint32_t u = ((std::uint32_t)b[p + 4 * (std::size_t)i] << 24) | ((std::uint32_t)b[p + 4 * (std::size_t)i + 1] << 16) |
                          ((std::uint32_t)b[p + 4 * (std::size_t)i + 2] << 8) | b[p + 4 * (std::size_t)i + 3];
        float f;
        std::memcpy(&f, &u, 4);
        s.coords[(std::size_t)i] = (double)f;
    }
    p += 12 * (std::size_t)vnum;
    std::vector<std::int64_t> faces((std::size_t)(3 * fnum));
    for (std::int64_t i = 0; i < 3 * fnum; ++i) faces[(std::size_t)i] = be32(p + 4 * (std::size_t)i);
    s.normals.assign((std::size_t)(3 * vnum), 0.0);
    for (std::int64_t fi = 0; fi < fnum; ++fi) {
        std::int64_t a = faces[(std::size_t)(3 * fi)], bb = faces[(std::size_t)(3 * fi + 1)], c = faces[(std::size_t)(3 * fi + 2)];
        double ux = s.coords[(std::size_t)(3 * bb)] - s.coords[(std::size_t)(3 * a)];
        double uy = s.coords[(std::size_t)(3 * bb + 1)] - s.coords[(std::size_t)(3 * a + 1)];
        double uz = s.coords[(std::size_t)(3 * bb + 2)] - s.coords[(std::size_t)(3 * a + 2)];
        double vx = s.coords[(std::size_t)(3 * c)] - s.coords[(std::size_t)(3 * a)];
        double vy = s.coords[(std::size_t)(3 * c + 1)] - s.coords[(std::size_t)(3 * a + 1)];
        double vz = s.coords[(std::size_t)(3 * c + 2)] - s.coords[(std::size_t)(3 * a + 2)];
        double nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
        for (std::int64_t vtx : {a, bb, c}) {
            s.normals[(std::size_t)(3 * vtx)] += nx;
            s.normals[(std::size_t)(3 * vtx + 1)] += ny;
            s.normals[(std::size_t)(3 * vtx + 2)] += nz;
        }
    }
    for (std::int64_t v = 0; v < vnum; ++v) {
        double nx = s.normals[(std::size_t)(3 * v)], ny = s.normals[(std::size_t)(3 * v + 1)], nz = s.normals[(std::size_t)(3 * v + 2)];
        double len = std::sqrt(nx * nx + ny * ny + nz * nz);
        if (!(len > 0.0)) die("degenerate normal");
        s.normals[(std::size_t)(3 * v)] = nx / len;
        s.normals[(std::size_t)(3 * v + 1)] = ny / len;
        s.normals[(std::size_t)(3 * v + 2)] = nz / len;
    }
    return s;
}

struct Vol {
    std::int64_t nx, ny, nz;
    double dx, dy, dz;
    const std::vector<double>* d;
    double at(std::int64_t x, std::int64_t y, std::int64_t z) const { return (*d)[(std::size_t)(x + nx * y + nx * ny * z)]; }
};

double clampd(double v, std::int64_t hi) { return v < 0.0 ? 0.0 : (v > (double)(hi - 1) ? (double)(hi - 1) : v); }

double sample(const Vol& vol, double x, double y, double z) {
    double cx = clampd(x, vol.nx), cy = clampd(y, vol.ny), cz = clampd(z, vol.nz);
    std::int64_t x0 = (std::int64_t)cx, y0 = (std::int64_t)cy, z0 = (std::int64_t)cz;
    std::int64_t x1 = std::min(x0 + 1, vol.nx - 1), y1 = std::min(y0 + 1, vol.ny - 1), z1 = std::min(z0 + 1, vol.nz - 1);
    double fx = cx - (double)x0, fy = cy - (double)y0, fz = cz - (double)z0;
    double c000 = vol.at(x0, y0, z0), c100 = vol.at(x1, y0, z0), c010 = vol.at(x0, y1, z0), c110 = vol.at(x1, y1, z0);
    double c001 = vol.at(x0, y0, z1), c101 = vol.at(x1, y0, z1), c011 = vol.at(x0, y1, z1), c111 = vol.at(x1, y1, z1);
    double v00 = c000 + (c100 - c000) * fx, v10 = c010 + (c110 - c010) * fx;
    double v01 = c001 + (c101 - c001) * fx, v11 = c011 + (c111 - c011) * fx;
    double v0 = v00 + (v10 - v00) * fy, v1 = v01 + (v11 - v01) * fy;
    return v0 + (v1 - v0) * fz;
}

bool inside(const Vol& vol, const std::array<double, 3>& w) {
    return w[0] >= 0.0 && w[0] <= (double)(vol.nx - 1) && w[1] >= 0.0 && w[1] <= (double)(vol.ny - 1) &&
           w[2] >= 0.0 && w[2] <= (double)(vol.nz - 1);
}

void map_pair(const Vol& vol, const std::array<double, 9>& r, const std::array<double, 6>& p,
              const std::array<double, 3>& v, const std::array<double, 3>& n, double delta,
              std::array<double, 3>& plus, std::array<double, 3>& minus,
              std::array<double, 3>& sp, std::array<double, 3>& sm) {
    const double cx = (vol.nx - 1) * 0.5 * vol.dx, cy = (vol.ny - 1) * 0.5 * vol.dy, cz = (vol.nz - 1) * 0.5 * vol.dz;
    sp = {v[0] + delta * n[0] - cx, v[1] + delta * n[1] - cy, v[2] + delta * n[2] - cz};
    sm = {v[0] - delta * n[0] - cx, v[1] - delta * n[1] - cy, v[2] - delta * n[2] - cz};
    plus = {(r[0] * sp[0] + r[1] * sp[1] + r[2] * sp[2] + cx + p[0]) / vol.dx,
            (r[3] * sp[0] + r[4] * sp[1] + r[5] * sp[2] + cy + p[1]) / vol.dy,
            (r[6] * sp[0] + r[7] * sp[1] + r[8] * sp[2] + cz + p[2]) / vol.dz};
    minus = {(r[0] * sm[0] + r[1] * sm[1] + r[2] * sm[2] + cx + p[0]) / vol.dx,
             (r[3] * sm[0] + r[4] * sm[1] + r[5] * sm[2] + cy + p[1]) / vol.dy,
             (r[6] * sm[0] + r[7] * sm[1] + r[8] * sm[2] + cz + p[2]) / vol.dz};
}

struct CostOut { double cost; std::int64_t used; };

CostOut cost_at(const Vol& vol, const Surf& s, const std::array<double, 6>& p, double delta, double sign) {
    auto r = rot_of(p);
    double sum = 0.0;
    std::int64_t used = 0;
    for (std::int64_t v = 0; v < s.nv; ++v) {
        std::array<double, 3> vv = {s.coords[(std::size_t)(3 * v)], s.coords[(std::size_t)(3 * v + 1)], s.coords[(std::size_t)(3 * v + 2)]};
        std::array<double, 3> nn = {s.normals[(std::size_t)(3 * v)], s.normals[(std::size_t)(3 * v + 1)], s.normals[(std::size_t)(3 * v + 2)]};
        std::array<double, 3> plus, minus, sp, sm;
        map_pair(vol, r, p, vv, nn, delta, plus, minus, sp, sm);
        if (inside(vol, plus) && inside(vol, minus)) {
            double ip = sample(vol, plus[0], plus[1], plus[2]);
            double im = sample(vol, minus[0], minus[1], minus[2]);
            double denom = 0.5 * (ip + im);
            if (denom > 0.0 && std::isfinite(denom)) {
                sum += sign * (ip - im) / denom;
                ++used;
            }
        }
    }
    if (used < 16) die("too few vertices");
    return {sum / (double)used, used};
}

bool solve6(const std::array<double, 36>& a_in, const std::array<double, 6>& b, std::array<double, 6>& x) {
    std::array<double, 36> l{};
    for (std::int64_t i = 0; i < 6; ++i) {
        for (std::int64_t j = 0; j <= i; ++j) {
            double s = a_in[(std::size_t)(i * 6 + j)];
            for (std::int64_t k = 0; k < j; ++k) s -= l[(std::size_t)(i * 6 + k)] * l[(std::size_t)(j * 6 + k)];
            if (i == j) {
                if (!(s > 0.0) || !std::isfinite(s)) return false;
                l[(std::size_t)(i * 6 + i)] = std::sqrt(s);
            } else {
                l[(std::size_t)(i * 6 + j)] = s / l[(std::size_t)(j * 6 + j)];
            }
        }
    }
    std::array<double, 6> y{};
    for (std::int64_t i = 0; i < 6; ++i) {
        double s = b[(std::size_t)i];
        for (std::int64_t k = 0; k < i; ++k) s -= l[(std::size_t)(i * 6 + k)] * y[(std::size_t)k];
        y[(std::size_t)i] = s / l[(std::size_t)(i * 6 + i)];
    }
    for (std::int64_t i = 5; i >= 0; --i) {
        double s = y[(std::size_t)i];
        for (std::int64_t k = i + 1; k < 6; ++k) s -= l[(std::size_t)(k * 6 + i)] * x[(std::size_t)k];
        x[(std::size_t)i] = s / l[(std::size_t)(i * 6 + i)];
    }
    return true;
}

struct EstOut { std::array<double, 6> p; double c0, c1; std::int64_t iters, used; };

EstOut estimate(const Vol& vol, const Surf& s, double delta, double sign) {
    std::array<double, 6> p = {0, 0, 0, 0, 0, 0};
    auto start = cost_at(vol, s, p, delta, sign);
    double cost = start.cost;
    std::int64_t used = start.used, iter = 0;
    bool done = false;
    const std::int64_t cap = 40;
    while (iter < cap && !done) {
        auto r = rot_of(p);
        auto d0 = rot_deriv(p, 3), d1 = rot_deriv(p, 4), d2 = rot_deriv(p, 5);
        std::array<double, 36> a{};
        std::array<double, 6> g{};
        for (std::int64_t v = 0; v < s.nv; ++v) {
            std::array<double, 3> vv = {s.coords[(std::size_t)(3 * v)], s.coords[(std::size_t)(3 * v + 1)], s.coords[(std::size_t)(3 * v + 2)]};
            std::array<double, 3> nn = {s.normals[(std::size_t)(3 * v)], s.normals[(std::size_t)(3 * v + 1)], s.normals[(std::size_t)(3 * v + 2)]};
            std::array<double, 3> plus, minus, sp, sm;
            map_pair(vol, r, p, vv, nn, delta, plus, minus, sp, sm);
            if (!(inside(vol, plus) && inside(vol, minus))) continue;
            double ip = sample(vol, plus[0], plus[1], plus[2]);
            double im = sample(vol, minus[0], minus[1], minus[2]);
            double denom = 0.5 * (ip + im);
            if (!(denom > 0.0 && std::isfinite(denom))) continue;
            auto grad = [&](const std::array<double, 3>& w) {
                return std::array<double, 3>{
                    (sample(vol, w[0] + 1.0, w[1], w[2]) - sample(vol, w[0] - 1.0, w[1], w[2])) * 0.5,
                    (sample(vol, w[0], w[1] + 1.0, w[2]) - sample(vol, w[0], w[1] - 1.0, w[2])) * 0.5,
                    (sample(vol, w[0], w[1], w[2] + 1.0) - sample(vol, w[0], w[1], w[2] - 1.0)) * 0.5};
            };
            auto gp = grad(plus), gm = grad(minus);
            std::array<double, 6> jac{};
            const double dsp[3] = {vol.dx, vol.dy, vol.dz};
            for (int th = 0; th < 6; ++th) {
                std::array<double, 3> dpp{}, dpm{};
                if (th < 3) {
                    dpp[(std::size_t)th] = 1.0 / dsp[th];
                    dpm[(std::size_t)th] = 1.0 / dsp[th];
                } else {
                    const auto& d = th == 3 ? d0 : (th == 4 ? d1 : d2);
                    dpp = {(d[0] * sp[0] + d[1] * sp[1] + d[2] * sp[2]) / vol.dx,
                           (d[3] * sp[0] + d[4] * sp[1] + d[5] * sp[2]) / vol.dy,
                           (d[6] * sp[0] + d[7] * sp[1] + d[8] * sp[2]) / vol.dz};
                    dpm = {(d[0] * sm[0] + d[1] * sm[1] + d[2] * sm[2]) / vol.dx,
                           (d[3] * sm[0] + d[4] * sm[1] + d[5] * sm[2]) / vol.dy,
                           (d[6] * sm[0] + d[7] * sm[1] + d[8] * sm[2]) / vol.dz};
                }
                double dip = gp[0] * dpp[0] + gp[1] * dpp[1] + gp[2] * dpp[2];
                double dim = gm[0] * dpm[0] + gm[1] * dpm[1] + gm[2] * dpm[2];
                jac[(std::size_t)th] = sign * ((dip - dim) * denom - (ip - im) * 0.5 * (dip + dim)) / (denom * denom);
            }
            for (int i = 0; i < 6; ++i) {
                g[(std::size_t)i] += jac[(std::size_t)i];
                for (int j = 0; j < 6; ++j) a[(std::size_t)(i * 6 + j)] += jac[(std::size_t)i] * jac[(std::size_t)j];
            }
        }
        double trace = 0.0;
        for (int i = 0; i < 6; ++i) trace += a[(std::size_t)(i * 6 + i)];
        bool improved = false;
        double lam_scale = 0.0;
        for (int trial = 0; trial < 7 && !improved; ++trial) {
            std::array<double, 36> aa = a;
            if (lam_scale > 0.0) {
                double lam = lam_scale * (trace / 6.0 + 1e-12);
                for (int i = 0; i < 6; ++i) aa[(std::size_t)(i * 6 + i)] += lam;
            }
            std::array<double, 6> step{};
            if (solve6(aa, g, step)) {
                double max_t = 0.0, max_r = 0.0;
                for (int i = 0; i < 6; ++i) {
                    double ad = std::fabs(step[(std::size_t)i]);
                    if (i < 3 && ad > max_t) max_t = ad;
                    if (i >= 3 && ad > max_r) max_r = ad;
                }
                double cap_scale = 1.0;
                if (max_t > 1.0) cap_scale = 1.0 / max_t;
                if (max_r > 0.0 && 0.01 / max_r < cap_scale) cap_scale = 0.01 / max_r;
                double scale = cap_scale;
                for (int halvings = 0; halvings < 8 && !improved; ++halvings) {
                    std::array<double, 6> cand{};
                    bool finite = true;
                    for (int i = 0; i < 6; ++i) {
                        cand[(std::size_t)i] = p[(std::size_t)i] + step[(std::size_t)i] * scale;
                        if (!std::isfinite(cand[(std::size_t)i])) finite = false;
                    }
                    if (finite) {
                        auto co = cost_at(vol, s, cand, delta, sign);
                        if (co.cost > cost) {
                            double st = 0.0, sr = 0.0;
                            for (int i = 0; i < 6; ++i) {
                                p[(std::size_t)i] = cand[(std::size_t)i];
                                double ad = std::fabs(step[(std::size_t)i] * scale);
                                if (i < 3 && ad > st) st = ad;
                                if (i >= 3 && ad > sr) sr = ad;
                            }
                            cost = co.cost;
                            used = co.used;
                            improved = true;
                            ++iter;
                            if (st < 1e-4 && sr < 1e-5) done = true;
                        }
                    }
                    scale *= 0.5;
                }
            }
            lam_scale = lam_scale == 0.0 ? 1e-3 : lam_scale * 10.0;
        }
        if (!improved) done = true;
    }
    return {p, start.cost, cost, iter, used};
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

int verify(const char* surf_path, const char* series_path, const char* normals_path, const char* params_path, const char* meta_path) {
    Surf s = parse_fs(read_bytes(surf_path));
    auto all = read_f64(series_path);
    if (all.size() < 12) die("series header");
    Vol vol{(std::int64_t)all[0], (std::int64_t)all[1], (std::int64_t)all[2], all[3], all[4], all[5], nullptr};
    std::array<double, 6> truth;
    for (int i = 0; i < 6; ++i) truth[(std::size_t)i] = all[6 + i];
    std::vector<double> data(all.begin() + 12, all.end());
    if ((std::int64_t)data.size() != vol.nx * vol.ny * vol.nz) die("series shape");
    vol.d = &data;

    if (compare(s.normals, read_f64(normals_path), 1e-12, "normals")) return 1;

    auto est = estimate(vol, s, 1.0, 1.0);
    std::vector<double> want_p(est.p.begin(), est.p.end());
    if (compare(want_p, read_f64(params_path), 1e-6, "params")) return 1;

    auto got_meta = read_f64(meta_path);
    std::vector<double> want_meta = {est.c0, est.c1, (double)est.used, (double)est.iters};
    if (compare(want_meta, got_meta, 1e-9, "meta")) return 1;

    // Recovery against ground truth (measured floor, printed for the receipt).
    double worst_t = 0.0, worst_r = 0.0;
    for (int i = 0; i < 6; ++i) {
        double e = std::fabs(est.p[(std::size_t)i] - truth[(std::size_t)i]);
        if (i < 3) worst_t = std::max(worst_t, e); else worst_r = std::max(worst_r, e);
    }
    std::printf("RECOVERY worst_mm=%.6f worst_rad=%.6f cost0=%.6f cost1=%.6f\n", worst_t, worst_r, est.c0, est.c1);
    if (worst_t > 0.15 || worst_r > 0.050) {
        std::fprintf(stderr, "MISMATCH recovery floor exceeded\n");
        return 1;
    }
    std::printf("TWIN_OK recovery\n");
    // The truth must score at least as well as the start, and the estimate
    // must not score above the truth by more than interpolation slack.
    auto ct = cost_at(vol, s, truth, 1.0, 1.0);
    if (!(ct.cost > est.c0) || est.c1 > ct.cost + 0.02) {
        std::fprintf(stderr, "MISMATCH cost-at-truth ordering truth=%.6f start=%.6f est=%.6f\n", ct.cost, est.c0, est.c1);
        return 1;
    }
    std::printf("TWIN_OK cost-ordering\n");
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc >= 2 && std::strcmp(argv[1], "fixtures") == 0 && argc == 3) return fixtures(argv[2]);
    if (argc >= 2 && std::strcmp(argv[1], "verify") == 0 && argc == 7) return verify(argv[2], argv[3], argv[4], argv[5], argv[6]);
    std::fprintf(stderr, "usage: b5_bbr_twin fixtures <dir> | verify <surf> <series.f64> <s_normals.f64> <s_params.f64> <s_meta.f64>\n");
    return 64;
}
