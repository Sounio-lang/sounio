// L11/B1 twin: independent C++23 NIfTI-1/2 reader for stdlib/fmri/nifti.sio.
//
//   b1_nifti_twin fixtures <dir>            write the generated fixtures
//   b1_nifti_twin verify <file.nii> <s.f64> compare against the Sounio dump
//
// The Sounio dump (.f64, little-endian doubles) is:
//   nx ny nz nt datatype dx_mm dy_mm dz_mm tr_s affine[16] voxels...
// Dims and datatype must match exactly, spacing/TR/affine within 1e-12,
// voxel payloads bit for bit (decode is exact integer/f32 -> f64 plus one
// multiply-add; -ffp-contract=off keeps both sides honest). The uint64 path
// is exempt from the bitwise claim (two legitimate roundings above 2^53) and
// no fixture exercises it.
//
// Rules implemented from the format, not from the Sounio source: xyzt_units
// conversion to mm/s (Hz through its reciprocal, ppm and rad/s are not
// durations), integer scaling with slope 0 or NaN meaning "no scaling",
// sform over qform precedence with an all-zero sform counting as unset,
// qfac from the sign of pixdim[0].

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

[[noreturn]] void die(const char* what) {
    std::fprintf(stderr, "TWERR %s\n", what);
    std::exit(2);
}

std::vector<unsigned char> read_file(const char* path) {
    std::FILE* f = std::fopen(path, "rb");
    if (!f) die("open");
    std::vector<unsigned char> out;
    unsigned char chunk[65536];
    std::size_t n = 0;
    while ((n = std::fread(chunk, 1, sizeof(chunk), f)) > 0) out.insert(out.end(), chunk, chunk + n);
    std::fclose(f);
    return out;
}

void write_file(const std::string& path, const std::vector<unsigned char>& bytes) {
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) die("create");
    if (!bytes.empty() && std::fwrite(bytes.data(), 1, bytes.size(), f) != bytes.size()) die("write");
    std::fclose(f);
}

struct Reader {
    const unsigned char* p;
    bool be;
    std::uint64_t u64(std::size_t off, int nbytes) const {
        std::uint64_t v = 0;
        if (be) {
            for (int i = 0; i < nbytes; ++i) v = (v << 8) | p[off + static_cast<std::size_t>(i)];
        } else {
            for (int i = nbytes - 1; i >= 0; --i) v = (v << 8) | p[off + static_cast<std::size_t>(i)];
        }
        return v;
    }
    std::int64_t i16(std::size_t o) const { auto v = static_cast<std::int64_t>(u64(o, 2)); return v >= 32768 ? v - 65536 : v; }
    std::int64_t i32(std::size_t o) const { auto v = static_cast<std::int64_t>(u64(o, 4)); return v >= 2147483648LL ? v - 4294967296LL : v; }
    std::int64_t i64(std::size_t o) const { return static_cast<std::int64_t>(u64(o, 8)); }
    double f32(std::size_t o) const {
        auto bits = static_cast<std::uint32_t>(u64(o, 4));
        float f;
        std::memcpy(&f, &bits, 4);
        return static_cast<double>(f);
    }
    double f64(std::size_t o) const {
        auto bits = u64(o, 8);
        double d;
        std::memcpy(&d, &bits, 8);
        return d;
    }
};

struct Vol {
    int version = 0;
    std::int64_t nx = 0, ny = 0, nz = 0, nt = 0, datatype = 0;
    double dx = 0, dy = 0, dz = 0, tr = 0;
    double affine[16] = {};
    std::vector<double> vox;
};

int bitpix_of(std::int64_t dt) {
    switch (dt) {
        case 2: case 256: return 8;
        case 4: case 512: return 16;
        case 8: case 16: case 768: return 32;
        case 64: case 1024: case 1280: return 64;
        default: return 0;
    }
}

bool is_integer_type(std::int64_t dt) {
    return dt == 2 || dt == 4 || dt == 8 || dt == 256 || dt == 512 || dt == 768 || dt == 1024 || dt == 1280;
}

Vol parse(const std::vector<unsigned char>& b) {
    if (b.size() < 352) die("truncated");
    Reader le{b.data(), false}, be{b.data(), true};
    std::int64_t sz = le.i32(0);
    Reader r = le;
    if (sz != 348 && sz != 540) {
        sz = be.i32(0);
        r = be;
        if (sz != 348 && sz != 540) die("bad sizeof_hdr");
    }
    Vol v;
    double pixdim[8] = {};
    double slope = 0, inter = 0, qb = 0, qc = 0, qd = 0, qx = 0, qy = 0, qz = 0;
    double srow[3][4] = {};
    std::int64_t ndim = 0, bitpix = 0, vox_off = 0, units = 0, qcode = 0, scode = 0;
    if (sz == 348) {
        if (!(b[344] == 'n' && b[345] == '+' && b[346] == '1')) die("bad magic n1");
        v.version = 1;
        ndim = r.i16(40);
        v.nx = r.i16(42); v.ny = r.i16(44); v.nz = r.i16(46); v.nt = r.i16(48);
        v.datatype = r.i16(70); bitpix = r.i16(72);
        for (int i = 0; i < 8; ++i) pixdim[i] = r.f32(76 + 4 * static_cast<std::size_t>(i));
        vox_off = static_cast<std::int64_t>(r.f32(108));
        if (vox_off < 352) vox_off = 352;
        slope = r.f32(112); inter = r.f32(116);
        units = b[123];
        qcode = r.i16(252); scode = r.i16(254);
        qb = r.f32(256); qc = r.f32(260); qd = r.f32(264);
        qx = r.f32(268); qy = r.f32(272); qz = r.f32(276);
        for (int j = 0; j < 4; ++j) {
            srow[0][j] = r.f32(280 + 4 * static_cast<std::size_t>(j));
            srow[1][j] = r.f32(296 + 4 * static_cast<std::size_t>(j));
            srow[2][j] = r.f32(312 + 4 * static_cast<std::size_t>(j));
        }
    } else {
        if (b.size() < 540) die("truncated n2");
        if (!(b[4] == 'n' && b[5] == '+' && b[6] == '2' && b[7] == 0)) die("bad magic n2");
        v.version = 2;
        v.datatype = r.i16(12); bitpix = r.i16(14);
        ndim = r.i64(16);
        v.nx = r.i64(24); v.ny = r.i64(32); v.nz = r.i64(40); v.nt = r.i64(48);
        for (int i = 0; i < 8; ++i) pixdim[i] = r.f64(104 + 8 * static_cast<std::size_t>(i));
        vox_off = r.i64(168);
        slope = r.f64(176); inter = r.f64(184);
        qcode = r.i32(344); scode = r.i32(348);
        qb = r.f64(352); qc = r.f64(360); qd = r.f64(368);
        qx = r.f64(376); qy = r.f64(384); qz = r.f64(392);
        for (int j = 0; j < 4; ++j) {
            srow[0][j] = r.f64(400 + 8 * static_cast<std::size_t>(j));
            srow[1][j] = r.f64(432 + 8 * static_cast<std::size_t>(j));
            srow[2][j] = r.f64(464 + 8 * static_cast<std::size_t>(j));
        }
        units = r.i32(500);
    }
    if (ndim < 4) v.nt = 1;
    if (v.nt <= 0) v.nt = 1;
    if (v.nx <= 0 || v.ny <= 0 || v.nz <= 0) die("dims");
    if (bitpix_of(v.datatype) == 0 || bitpix_of(v.datatype) != bitpix) die("datatype");

    double space_factor = 1.0;
    switch (units & 7) {
        case 1: space_factor = 1000.0; break;
        case 3: space_factor = 0.001; break;
        default: break;
    }
    v.dx = pixdim[1] * space_factor;
    v.dy = pixdim[2] * space_factor;
    v.dz = pixdim[3] * space_factor;
    switch (units & 56) {
        case 16: v.tr = pixdim[4] * 0.001; break;
        case 24: v.tr = pixdim[4] * 0.000001; break;
        case 32: v.tr = pixdim[4] > 0.0 ? 1.0 / pixdim[4] : NAN; break;
        case 40: case 48: v.tr = NAN; break;
        default: v.tr = pixdim[4]; break;
    }

    bool sform_zero = true;
    for (auto& row : srow) for (double x : row) if (x != 0.0) sform_zero = false;
    if (scode > 0 && !sform_zero) {
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 4; ++j) v.affine[4 * i + j] = srow[i][j] * space_factor;
        v.affine[15] = 1.0;
    } else if (qcode > 0) {
        double bb = qb, cc = qc, dd = qd;
        double a = 1.0 - (bb * bb + cc * cc + dd * dd);
        if (a > 1e-7) {
            a = std::sqrt(a);
        } else {
            double s = std::sqrt(bb * bb + cc * cc + dd * dd);
            if (s > 0.0) { bb /= s; cc /= s; dd /= s; }
            a = 0.0;
        }
        double ddz = v.dz;
        if (pixdim[0] < 0.0) ddz = -ddz;
        v.affine[0] = (a * a + bb * bb - cc * cc - dd * dd) * v.dx;
        v.affine[1] = (2.0 * bb * cc - 2.0 * a * dd) * v.dy;
        v.affine[2] = (2.0 * bb * dd + 2.0 * a * cc) * ddz;
        v.affine[3] = qx * space_factor;
        v.affine[4] = (2.0 * bb * cc + 2.0 * a * dd) * v.dx;
        v.affine[5] = (a * a + cc * cc - bb * bb - dd * dd) * v.dy;
        v.affine[6] = (2.0 * cc * dd - 2.0 * a * bb) * ddz;
        v.affine[7] = qy * space_factor;
        v.affine[8] = (2.0 * bb * dd - 2.0 * a * cc) * v.dx;
        v.affine[9] = (2.0 * cc * dd + 2.0 * a * bb) * v.dy;
        v.affine[10] = (a * a + dd * dd - bb * bb - cc * cc) * ddz;
        v.affine[11] = qz * space_factor;
        v.affine[15] = 1.0;
    } else {
        v.affine[0] = v.dx != 0.0 ? v.dx : 1.0;
        v.affine[5] = v.dy != 0.0 ? v.dy : 1.0;
        v.affine[10] = v.dz != 0.0 ? v.dz : 1.0;
        v.affine[15] = 1.0;
    }

    const bool scaled = is_integer_type(v.datatype) && slope != 0.0 && !std::isnan(slope);
    const double es = scaled ? slope : 1.0;
    const double ei = scaled ? inter : 0.0;
    const std::int64_t nvox = v.nx * v.ny * v.nz * v.nt;
    const std::int64_t bpv = bitpix / 8;
    if (vox_off + nvox * bpv > static_cast<std::int64_t>(b.size())) die("payload truncated");
    v.vox.resize(static_cast<std::size_t>(nvox));
    for (std::int64_t i = 0; i < nvox; ++i) {
        const std::size_t o = static_cast<std::size_t>(vox_off + i * bpv);
        double raw = 0.0;
        switch (v.datatype) {
            case 2: raw = b[o]; break;
            case 256: raw = static_cast<std::int8_t>(b[o]); break;
            case 4: raw = static_cast<double>(r.i16(o)); break;
            case 512: raw = static_cast<double>(r.u64(o, 2)); break;
            case 8: raw = static_cast<double>(r.i32(o)); break;
            case 768: raw = static_cast<double>(r.u64(o, 4)); break;
            case 1024: raw = static_cast<double>(r.i64(o)); break;
            case 1280: raw = static_cast<double>(r.u64(o, 8)); break;
            case 16: raw = r.f32(o); break;
            case 64: raw = r.f64(o); break;
            default: die("datatype switch");
        }
        v.vox[static_cast<std::size_t>(i)] = is_integer_type(v.datatype) ? raw * es + ei : raw;
    }
    return v;
}

int verify(const char* nii_path, const char* dump_path) {
    Vol v = parse(read_file(nii_path));
    auto dump = read_file(dump_path);
    const std::size_t header_doubles = 25;
    const std::size_t want = header_doubles + v.vox.size();
    if (dump.size() != want * 8) {
        std::fprintf(stderr, "MISMATCH length dump=%zu want=%zu\n", dump.size(), want * 8);
        return 1;
    }
    std::vector<double> got(want);
    std::memcpy(got.data(), dump.data(), want * 8);
    auto exact = [&](std::size_t idx, double ref, const char* what) {
        if (got[idx] != ref) {
            std::fprintf(stderr, "MISMATCH %s got=%.17g want=%.17g\n", what, got[idx], ref);
            return false;
        }
        return true;
    };
    auto close = [&](std::size_t idx, double ref, const char* what) {
        double tol = 1e-12 + 1e-12 * std::fabs(ref);
        bool ok = (std::isnan(got[idx]) && std::isnan(ref)) || std::fabs(got[idx] - ref) <= tol;
        if (!ok) std::fprintf(stderr, "MISMATCH %s got=%.17g want=%.17g\n", what, got[idx], ref);
        return ok;
    };
    if (!exact(0, static_cast<double>(v.nx), "nx")) return 1;
    if (!exact(1, static_cast<double>(v.ny), "ny")) return 1;
    if (!exact(2, static_cast<double>(v.nz), "nz")) return 1;
    if (!exact(3, static_cast<double>(v.nt), "nt")) return 1;
    if (!exact(4, static_cast<double>(v.datatype), "datatype")) return 1;
    if (!close(5, v.dx, "dx_mm")) return 1;
    if (!close(6, v.dy, "dy_mm")) return 1;
    if (!close(7, v.dz, "dz_mm")) return 1;
    if (!close(8, v.tr, "tr_s")) return 1;
    for (int i = 0; i < 16; ++i) {
        char what[32];
        std::snprintf(what, sizeof(what), "affine[%d]", i);
        if (!close(9 + static_cast<std::size_t>(i), v.affine[i], what)) return 1;
    }
    if (!v.vox.empty() && std::memcmp(&got[header_doubles], v.vox.data(), v.vox.size() * 8) != 0) {
        for (std::size_t i = 0; i < v.vox.size(); ++i) {
            if (std::memcmp(&got[header_doubles + i], &v.vox[i], 8) != 0) {
                std::fprintf(stderr, "MISMATCH voxel[%zu] got=%.17g want=%.17g\n", i, got[header_doubles + i], v.vox[i]);
                return 1;
            }
        }
    }
    std::printf("TWIN_OK %s\n", nii_path);
    return 0;
}

struct Put {
    std::vector<unsigned char>& b;
    bool be;
    void bytes(std::size_t off, std::uint64_t v, int n) {
        for (int i = 0; i < n; ++i) {
            int shift = be ? 8 * (n - 1 - i) : 8 * i;
            b[off + static_cast<std::size_t>(i)] = static_cast<unsigned char>((v >> shift) & 0xFF);
        }
    }
    void i16(std::size_t o, std::int64_t v) { bytes(o, static_cast<std::uint64_t>(v), 2); }
    void i32(std::size_t o, std::int64_t v) { bytes(o, static_cast<std::uint64_t>(v), 4); }
    void i64(std::size_t o, std::int64_t v) { bytes(o, static_cast<std::uint64_t>(v), 8); }
    void f32(std::size_t o, double d) {
        float f = static_cast<float>(d);
        std::uint32_t u;
        std::memcpy(&u, &f, 4);
        bytes(o, u, 4);
    }
    void f64(std::size_t o, double d) {
        std::uint64_t u;
        std::memcpy(&u, &d, 8);
        bytes(o, u, 8);
    }
};

// 3x2x2x2 int16, mm|msec (TR 2000 ms), slope 1/2 inter 10, stored i*10-50.
// qform: Rz(+90 deg), qoffset (10,20,30), pixdim[0] = qfac. The sform
// variant carries a distinctive sform so precedence is observable; the
// qform variant zeroes the sform code and flips qfac negative.
std::vector<unsigned char> scaled_int16(bool with_sform) {
    std::vector<unsigned char> b(352 + 24 * 2, 0);
    Put w{b, false};
    w.i32(0, 348);
    w.i16(40, 4); w.i16(42, 3); w.i16(44, 2); w.i16(46, 2); w.i16(48, 2);
    w.i16(50, 1); w.i16(52, 1); w.i16(54, 1);
    w.i16(70, 4); w.i16(72, 16);
    w.f32(76, with_sform ? 1.0 : -1.0);
    w.f32(80, 1.5); w.f32(84, 2.5); w.f32(88, 3.0); w.f32(92, 2000.0);
    w.f32(108, 352.0); w.f32(112, 0.5); w.f32(116, 10.0);
    b[123] = 18; // mm | msec
    std::memcpy(&b[148], "B1 twin scaled int16", 20);
    w.i16(252, 1);
    w.i16(254, with_sform ? 1 : 0);
    w.f32(264, 0.7071067811865476); // quatern_d = sin(45 deg), b = c = 0
    w.f32(268, 10.0); w.f32(272, 20.0); w.f32(276, 30.0);
    if (with_sform) {
        w.f32(280, 2.0); w.f32(292, 100.0);
        w.f32(300, 2.0); w.f32(308, 110.0);
        w.f32(320, 2.0); w.f32(324, 120.0);
    }
    b[344] = 'n'; b[345] = '+'; b[346] = '1';
    for (int i = 0; i < 24; ++i) w.i16(352 + 2 * static_cast<std::size_t>(i), i * 10 - 50);
    return b;
}

// 2x2x1 float32 big-endian NIfTI-2, spacing stored in meters, TR 0.5 s,
// no qform/sform (pixdim fallback affine).
std::vector<unsigned char> be_float32() {
    std::vector<unsigned char> b(544 + 4 * 4, 0);
    Put w{b, true};
    w.i32(0, 540);
    b[4] = 'n'; b[5] = '+'; b[6] = '2'; b[8] = 13; b[9] = 10; b[10] = 26; b[11] = 10;
    w.i16(12, 16); w.i16(14, 32);
    w.i64(16, 3); w.i64(24, 2); w.i64(32, 2); w.i64(40, 1); w.i64(48, 1);
    w.i64(56, 1); w.i64(64, 1); w.i64(72, 1);
    w.f64(104, 1.0); w.f64(112, 0.002); w.f64(120, 0.002); w.f64(128, 0.004); w.f64(136, 0.5);
    w.i64(168, 544);
    std::memcpy(&b[240], "B1 twin be float32", 18);
    w.i32(500, 9); // meter | sec
    const double vals[4] = {1.5, -2.25, 3.125, 4.0};
    for (int i = 0; i < 4; ++i) w.f32(544 + 4 * static_cast<std::size_t>(i), vals[i]);
    return b;
}

int fixtures(const char* dir) {
    std::string d = dir;
    write_file(d + "/scaled_int16_nifti1.nii", scaled_int16(true));
    write_file(d + "/qform_rot_nifti1.nii", scaled_int16(false));
    write_file(d + "/be_float32_nifti2.nii", be_float32());
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc >= 2 && std::strcmp(argv[1], "fixtures") == 0 && argc == 3) return fixtures(argv[2]);
    if (argc >= 2 && std::strcmp(argv[1], "verify") == 0 && argc == 4) return verify(argv[2], argv[3]);
    std::fprintf(stderr, "usage: b1_nifti_twin fixtures <dir> | verify <file.nii> <sounio.f64>\n");
    return 64;
}
