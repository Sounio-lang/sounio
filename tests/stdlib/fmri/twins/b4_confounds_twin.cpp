// L11/B4 twin: independent C++23 confounds for stdlib/fmri/confounds.sio.
//
//   b4_confounds_twin fixtures <dir>
//   b4_confounds_twin verify <fixture.f64> <sounio_conf.f64> <sounio_resid.f64>
//
// Fixture layout (little-endian doubles): nx ny nz nt dx dy dz, WM mask,
// CSF mask, motion parameters (6*nt, MotionParams6PR order), volumes
// (time-major, x fastest). Planted structure: WM voxels carry g1, CSF
// voxels carry g2, gray voxels carry their own signal plus fractions of
// g1/g2 and of the tx motion trace — so a correct aCompCor + regression
// pipeline has something real to find and remove.
// The Sounio confounds dump is one column-major matrix in driver order:
// motion expansion (24), DCT basis minus DC (cutoff 20 s at TR 1 s ->
// K = 5, so 4 columns; DC is dropped because residualization demeans
// every column, which would make a constant column rank-deficient),
// aCompCor (2 WM + 2 CSF). Tolerances: motion/DCT columns 1e-12,
// aCompCor columns and residuals 1e-9 (Jacobi paths agree in exact
// arithmetic; float summation order is mirrored).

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

constexpr double kPi = 3.14159265358979323846;
constexpr std::int64_t kNx = 6, kNy = 6, kNz = 4, kNt = 40;

double g1(double t) { return std::sin(2.0 * kPi * t / 13.0) + 0.5 * std::cos(2.0 * kPi * t / 7.0); }
double g2(double t) { return std::cos(2.0 * kPi * t / 11.0) - 0.3 * std::sin(2.0 * kPi * t / 5.0); }
double hash01(std::int64_t i) {
    std::uint64_t h = 1469598103934665603ULL ^ (std::uint64_t)(i + 1) * 1099511628211ULL;
    h ^= h >> 29;
    h *= 0x880355f21e6d1965ULL;
    h ^= h >> 32;
    return (double)(h % 100000) / 100000.0;
}
// Motion traces are deliberately NOT pure tones: with single-frequency
// series, a derivative is the same tone phase-shifted and squares live in
// a 2-D double-frequency space, so Friston-24 collapses to rank ~24 of 32
// in exact arithmetic (measured: Cholesky pivots down to 1e-25). Real
// head motion is broadband; the fixture mixes a second tone and hash
// jitter at each parameter's own amplitude scale.
double mot(std::int64_t j, double t) {
    double amp = 0.0, base = 0.0;
    switch (j) {
        case 0: amp = 0.3; base = amp * std::sin(2.0 * kPi * t / 17.0); break;
        case 1: amp = 0.2; base = amp * std::cos(2.0 * kPi * t / 19.0); break;
        case 2: amp = 0.15; base = amp * std::sin(2.0 * kPi * t / 23.0 + 1.0); break;
        case 3: amp = 0.004; base = amp * std::cos(2.0 * kPi * t / 29.0); break;
        case 4: amp = 0.003; base = amp * std::sin(2.0 * kPi * t / 31.0); break;
        default: amp = 0.005; base = amp * std::cos(2.0 * kPi * t / 37.0 + 0.5); break;
    }
    const double wob = 0.3 * std::sin(2.0 * kPi * t / (11.0 + 3.0 * (double)j) + 0.7 * (double)j) +
                       0.08 * (hash01(j * 1000 + (std::int64_t)t) - 0.5);
    return base + amp * wob;
}

int fixtures(const char* dir) {
    const std::int64_t vox = kNx * kNy * kNz;
    std::vector<double> out = {(double)kNx, (double)kNy, (double)kNz, (double)kNt, 2.0, 2.0, 2.0};
    std::vector<double> wm(vox, 0.0), csf(vox, 0.0);
    for (std::int64_t z = 0; z < kNz; ++z)
        for (std::int64_t y = 0; y < kNy; ++y)
            for (std::int64_t x = 0; x < kNx; ++x) {
                std::int64_t i = x + kNx * y + kNx * kNy * z;
                if (x < 2) wm[(std::size_t)i] = 1.0;
                if (x >= 4) csf[(std::size_t)i] = 1.0;
            }
    out.insert(out.end(), wm.begin(), wm.end());
    out.insert(out.end(), csf.begin(), csf.end());
    for (std::int64_t t = 0; t < kNt; ++t)
        for (std::int64_t j = 0; j < 6; ++j) out.push_back(mot(j, (double)t));
    for (std::int64_t t = 0; t < kNt; ++t) {
        for (std::int64_t i = 0; i < vox; ++i) {
            double v;
            const double h1 = hash01(i), h2 = hash01(i + 7919);
            if (wm[(std::size_t)i] > 0.5) {
                v = 100.0 + (1.0 + h1) * g1((double)t) + 0.3 * std::sin(2.0 * kPi * (double)t / 3.0 + 6.0 * h2);
            } else if (csf[(std::size_t)i] > 0.5) {
                v = 90.0 + (1.0 + h1) * g2((double)t) + 0.3 * std::cos(2.0 * kPi * (double)t / 4.0 + 6.0 * h2);
            } else {
                v = 110.0 + 2.0 * std::sin(2.0 * kPi * (double)t / 9.0 + 6.0 * h1) + 0.7 * g1((double)t) +
                    0.4 * g2((double)t) + 2.0 * mot(0, (double)t);
            }
            out.push_back(v);
        }
    }
    write_f64(std::string(dir) + "/conf_volume.f64", out);
    return 0;
}

// ---- shared math, mirrored from the spec (not the Sounio source) ----

std::vector<double> motion_regressors(const std::vector<double>& params, std::int64_t nt) {
    std::vector<double> out(24 * nt);
    for (std::int64_t t = 0; t < nt; ++t) {
        for (std::int64_t j = 0; j < 6; ++j) {
            double v = params[(std::size_t)(t * 6 + j)];
            out[(std::size_t)(j * nt + t)] = v;
            out[(std::size_t)((6 + j) * nt + t)] = t == 0 ? 0.0 : v - params[(std::size_t)((t - 1) * 6 + j)];
        }
    }
    for (std::int64_t c = 0; c < 12; ++c)
        for (std::int64_t t = 0; t < nt; ++t) {
            double v = out[(std::size_t)(c * nt + t)];
            out[(std::size_t)((12 + c) * nt + t)] = v * v;
        }
    return out;
}

std::vector<double> dct_basis(std::int64_t nt, double tr, double cutoff, std::int64_t& k_out) {
    std::int64_t k = (std::int64_t)(2.0 * nt * tr / cutoff) + 1;
    if (k > nt) k = nt;
    k_out = k;
    std::vector<double> out((std::size_t)(k * nt));
    const double c0 = std::sqrt(1.0 / nt), ck = std::sqrt(2.0 / nt);
    for (std::int64_t t = 0; t < nt; ++t) out[(std::size_t)t] = c0;
    for (std::int64_t j = 1; j < k; ++j)
        for (std::int64_t t = 0; t < nt; ++t)
            out[(std::size_t)(j * nt + t)] = ck * std::cos(kPi * j * (2.0 * t + 1.0) / (2.0 * nt));
    return out;
}

void jacobi(std::vector<double>& a, std::vector<double>& v, std::int64_t n) {
    v.assign((std::size_t)(n * n), 0.0);
    for (std::int64_t i = 0; i < n; ++i) v[(std::size_t)(i * n + i)] = 1.0;
    for (int sweep = 0; sweep < 100; ++sweep) {
        double off = 0.0, scale = 0.0;
        for (std::int64_t p = 0; p < n; ++p) {
            scale = std::max(scale, std::fabs(a[(std::size_t)(p * n + p)]));
            for (std::int64_t q = p + 1; q < n; ++q) off = std::max(off, std::fabs(a[(std::size_t)(p * n + q)]));
        }
        if (off <= 1e-12 * (scale + 1e-12)) return;
        for (std::int64_t p = 0; p < n - 1; ++p) {
            for (std::int64_t q = p + 1; q < n; ++q) {
                double apq = a[(std::size_t)(p * n + q)];
                if (apq == 0.0) continue;
                double app = a[(std::size_t)(p * n + p)], aqq = a[(std::size_t)(q * n + q)];
                double theta = (aqq - app) / (2.0 * apq);
                double tt = 1.0 / (std::fabs(theta) + std::sqrt(theta * theta + 1.0));
                if (theta < 0.0) tt = -tt;
                double cs = 1.0 / std::sqrt(tt * tt + 1.0), sn = tt * cs;
                for (std::int64_t r = 0; r < n; ++r) {
                    double arp = a[(std::size_t)(r * n + p)], arq = a[(std::size_t)(r * n + q)];
                    a[(std::size_t)(r * n + p)] = cs * arp - sn * arq;
                    a[(std::size_t)(r * n + q)] = sn * arp + cs * arq;
                }
                for (std::int64_t r = 0; r < n; ++r) {
                    double apr = a[(std::size_t)(p * n + r)], aqr = a[(std::size_t)(q * n + r)];
                    a[(std::size_t)(p * n + r)] = cs * apr - sn * aqr;
                    a[(std::size_t)(q * n + r)] = sn * apr + cs * aqr;
                }
                for (std::int64_t r = 0; r < n; ++r) {
                    double vrp = v[(std::size_t)(r * n + p)], vrq = v[(std::size_t)(r * n + q)];
                    v[(std::size_t)(r * n + p)] = cs * vrp - sn * vrq;
                    v[(std::size_t)(r * n + q)] = sn * vrp + cs * vrq;
                }
            }
        }
    }
    die("jacobi did not converge");
}

std::vector<double> acompor_one(const std::vector<double>& vol, std::int64_t vox, std::int64_t nt,
                                const std::vector<double>& mask, std::int64_t n_comp) {
    std::vector<double> cov((std::size_t)(nt * nt), 0.0);
    std::vector<double> series((std::size_t)nt);
    for (std::int64_t i = 0; i < vox; ++i) {
        if (!(mask[(std::size_t)i] > 0.5)) continue;
        double mean = 0.0;
        for (std::int64_t t = 0; t < nt; ++t) mean += vol[(std::size_t)(vox * t + i)];
        mean /= (double)nt;
        for (std::int64_t t = 0; t < nt; ++t) series[(std::size_t)t] = vol[(std::size_t)(vox * t + i)] - mean;
        for (std::int64_t r = 0; r < nt; ++r)
            for (std::int64_t c = r; c < nt; ++c)
                cov[(std::size_t)(r * nt + c)] += series[(std::size_t)r] * series[(std::size_t)c];
    }
    for (std::int64_t r = 0; r < nt; ++r)
        for (std::int64_t c = r + 1; c < nt; ++c) cov[(std::size_t)(c * nt + r)] = cov[(std::size_t)(r * nt + c)];
    std::vector<double> vec;
    jacobi(cov, vec, nt);
    std::vector<std::int64_t> order((std::size_t)nt);
    for (std::int64_t i = 0; i < nt; ++i) order[(std::size_t)i] = i;
    for (std::int64_t a = 0; a < n_comp; ++a) {
        std::int64_t best = a;
        for (std::int64_t b = a + 1; b < nt; ++b)
            if (cov[(std::size_t)(order[(std::size_t)b] * nt + order[(std::size_t)b])] >
                cov[(std::size_t)(order[(std::size_t)best] * nt + order[(std::size_t)best])])
                best = b;
        std::swap(order[(std::size_t)a], order[(std::size_t)best]);
    }
    std::vector<double> out((std::size_t)(n_comp * nt));
    for (std::int64_t cI = 0; cI < n_comp; ++cI) {
        std::int64_t src = order[(std::size_t)cI];
        double peak_abs = 0.0, peak_val = 0.0;
        for (std::int64_t t = 0; t < nt; ++t) {
            double v = vec[(std::size_t)(t * nt + src)];
            if (std::fabs(v) > peak_abs) { peak_abs = std::fabs(v); peak_val = v; }
        }
        double sgn = peak_val < 0.0 ? -1.0 : 1.0;
        for (std::int64_t t = 0; t < nt; ++t) out[(std::size_t)(cI * nt + t)] = sgn * vec[(std::size_t)(t * nt + src)];
    }
    return out;
}

bool cholesky(std::vector<double>& a, std::int64_t p) {
    for (std::int64_t i = 0; i < p; ++i) {
        for (std::int64_t j = 0; j <= i; ++j) {
            double s = a[(std::size_t)(i * p + j)];
            for (std::int64_t k = 0; k < j; ++k) s -= a[(std::size_t)(i * p + k)] * a[(std::size_t)(j * p + k)];
            if (i == j) {
                if (!(s > 0.0) || !std::isfinite(s)) return false;
                a[(std::size_t)(i * p + i)] = std::sqrt(s);
            } else {
                a[(std::size_t)(i * p + j)] = s / a[(std::size_t)(j * p + j)];
            }
        }
    }
    return true;
}

void chol_solve(const std::vector<double>& l, std::vector<double>& b, std::int64_t p) {
    for (std::int64_t i = 0; i < p; ++i) {
        double s = b[(std::size_t)i];
        for (std::int64_t k = 0; k < i; ++k) s -= l[(std::size_t)(i * p + k)] * b[(std::size_t)k];
        b[(std::size_t)i] = s / l[(std::size_t)(i * p + i)];
    }
    for (std::int64_t i = p - 1; i >= 0; --i) {
        double s = b[(std::size_t)i];
        for (std::int64_t k = i + 1; k < p; ++k) s -= l[(std::size_t)(k * p + i)] * b[(std::size_t)k];
        b[(std::size_t)i] = s / l[(std::size_t)(i * p + i)];
    }
}

std::vector<double> regress(const std::vector<double>& vol, std::int64_t vox, std::int64_t nt,
                            const std::vector<double>& conf, std::int64_t p) {
    std::vector<double> xdm = conf;
    for (std::int64_t c = 0; c < p; ++c) {
        double mean = 0.0, raw_ss = 0.0;
        for (std::int64_t t = 0; t < nt; ++t) {
            double x = xdm[(std::size_t)(c * nt + t)];
            mean += x;
            raw_ss += x * x;
        }
        mean /= (double)nt;
        double dm_ss = 0.0;
        for (std::int64_t t = 0; t < nt; ++t) {
            xdm[(std::size_t)(c * nt + t)] -= mean;
            dm_ss += xdm[(std::size_t)(c * nt + t)] * xdm[(std::size_t)(c * nt + t)];
        }
        if (dm_ss <= 1e-24 * raw_ss) die("singular confounds");
    }
    std::vector<double> xtx((std::size_t)(p * p), 0.0);
    for (std::int64_t r = 0; r < p; ++r)
        for (std::int64_t c = r; c < p; ++c) {
            double s = 0.0;
            for (std::int64_t t = 0; t < nt; ++t) s += xdm[(std::size_t)(r * nt + t)] * xdm[(std::size_t)(c * nt + t)];
            xtx[(std::size_t)(r * p + c)] = s;
            xtx[(std::size_t)(c * p + r)] = s;
        }
    if (!cholesky(xtx, p)) die("singular confounds");
    std::vector<double> out = vol;
    std::vector<double> beta((std::size_t)p);
    for (std::int64_t v = 0; v < vox; ++v) {
        double mean = 0.0;
        for (std::int64_t t = 0; t < nt; ++t) mean += vol[(std::size_t)(vox * t + v)];
        mean /= (double)nt;
        for (std::int64_t c = 0; c < p; ++c) {
            double s = 0.0;
            for (std::int64_t t = 0; t < nt; ++t)
                s += xdm[(std::size_t)(c * nt + t)] * (vol[(std::size_t)(vox * t + v)] - mean);
            beta[(std::size_t)c] = s;
        }
        chol_solve(xtx, beta, p);
        for (std::int64_t t = 0; t < nt; ++t) {
            double fit = 0.0;
            for (std::int64_t c = 0; c < p; ++c) fit += xdm[(std::size_t)(c * nt + t)] * beta[(std::size_t)c];
            out[(std::size_t)(vox * t + v)] = (vol[(std::size_t)(vox * t + v)] - mean) - fit + mean;
        }
    }
    return out;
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

int verify(const char* fixture_path, const char* conf_path, const char* resid_path) {
    auto all = read_f64(fixture_path);
    if (all.size() < 7) die("fixture header");
    const std::int64_t nx = (std::int64_t)all[0], ny = (std::int64_t)all[1], nz = (std::int64_t)all[2], nt = (std::int64_t)all[3];
    const std::int64_t vox = nx * ny * nz;
    const std::size_t head = 7 + 2 * (std::size_t)vox + 6 * (std::size_t)nt;
    if (all.size() != head + (std::size_t)(vox * nt)) die("fixture shape");
    std::vector<double> wm(all.begin() + 7, all.begin() + 7 + vox);
    std::vector<double> csf(all.begin() + 7 + vox, all.begin() + 7 + 2 * vox);
    std::vector<double> params(all.begin() + 7 + 2 * vox, all.begin() + (std::ptrdiff_t)head);
    std::vector<double> vol(all.begin() + (std::ptrdiff_t)head, all.end());

    auto mot = motion_regressors(params, nt);
    std::int64_t kk = 0;
    auto dct = dct_basis(nt, 1.0, 20.0, kk);
    auto awm = acompor_one(vol, vox, nt, wm, 2);
    auto acsf = acompor_one(vol, vox, nt, csf, 2);
    std::vector<double> conf;
    conf.insert(conf.end(), mot.begin(), mot.end());
    conf.insert(conf.end(), dct.begin() + nt, dct.end()); // drop DC column
    conf.insert(conf.end(), awm.begin(), awm.end());
    conf.insert(conf.end(), acsf.begin(), acsf.end());
    auto got_conf = read_f64(conf_path);
    // Split comparison: exact columns first, aCompCor tail looser.
    const std::size_t exact_n = (24 + (std::size_t)(kk - 1)) * (std::size_t)nt;
    if (got_conf.size() != conf.size()) die("conf shape");
    std::vector<double> want_head(conf.begin(), conf.begin() + (std::ptrdiff_t)exact_n);
    std::vector<double> got_head(got_conf.begin(), got_conf.begin() + (std::ptrdiff_t)exact_n);
    if (compare(want_head, got_head, 1e-12, "confounds-motion-dct")) return 1;
    std::vector<double> want_tail(conf.begin() + (std::ptrdiff_t)exact_n, conf.end());
    std::vector<double> got_tail(got_conf.begin() + (std::ptrdiff_t)exact_n, got_conf.end());
    if (compare(want_tail, got_tail, 1e-9, "confounds-acompcor")) return 1;

    auto want_resid = regress(vol, vox, nt, conf, (std::int64_t)(conf.size() / (std::size_t)nt));
    return compare(want_resid, read_f64(resid_path), 1e-9, "residuals");
}

} // namespace

int main(int argc, char** argv) {
    if (argc >= 2 && std::strcmp(argv[1], "fixtures") == 0 && argc == 3) return fixtures(argv[2]);
    if (argc >= 2 && std::strcmp(argv[1], "verify") == 0 && argc == 5) return verify(argv[2], argv[3], argv[4]);
    std::fprintf(stderr, "usage: b4_confounds_twin fixtures <dir> | verify <fixture.f64> <sounio_conf.f64> <sounio_resid.f64>\n");
    return 64;
}
