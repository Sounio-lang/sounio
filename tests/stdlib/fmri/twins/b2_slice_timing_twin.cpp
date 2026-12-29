// L11/B2 twin: independent C++23 slice-timing correction for
// stdlib/fmri/slice_timing.sio.
//
//   b2_slice_timing_twin fixtures <dir>
//   b2_slice_timing_twin verify-series <series.f64> <z> <shift> <method> <sounio.f64>
//   b2_slice_timing_twin verify-volume <series.f64> <sidecar.json> <t_ref> <method> <sounio.f64>
//
// series.f64 layout (little-endian doubles): nz, nt, then nz series of nt
// samples, slice-major. The fixture signal is the closed-form
// S(u) = sin(2 pi u / 16) + 0.3 sin(2 pi 2.7 u / 16 + 0.7), slice z sampled
// at u = k + t_z (TR = 1 s), so after correction to t_ref every slice must
// agree with S(k + t_ref) up to interpolation error. Comparisons here are
// against the twin's own resampling at 1e-12: same formula, same edge hold,
// -ffp-contract=off, so disagreement means a real divergence.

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

std::vector<unsigned char> read_bytes(const char* path) {
    std::FILE* f = std::fopen(path, "rb");
    if (!f) die("open");
    std::vector<unsigned char> out;
    unsigned char chunk[65536];
    std::size_t n = 0;
    while ((n = std::fread(chunk, 1, sizeof(chunk), f)) > 0) out.insert(out.end(), chunk, chunk + n);
    std::fclose(f);
    return out;
}

std::vector<double> read_f64(const char* path) {
    auto b = read_bytes(path);
    if (b.size() % 8 != 0) die("f64 size");
    std::vector<double> v(b.size() / 8);
    std::memcpy(v.data(), b.data(), b.size());
    return v;
}

void write_bytes(const std::string& path, const void* data, std::size_t n) {
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) die("create");
    if (n > 0 && std::fwrite(data, 1, n, f) != n) die("write");
    std::fclose(f);
}

constexpr double kPi = 3.14159265358979323846;

double signal(double u) {
    return std::sin(2.0 * kPi * u / 16.0) + 0.3 * std::sin(2.0 * kPi * 2.7 * u / 16.0 + 0.7);
}

const double kMb2Times[6] = {0.0, 0.3, 0.6, 0.0, 0.3, 0.6};

int fixtures(const char* dir) {
    std::string d = dir;
    const char* mb2 =
        "{\n"
        "  \"RepetitionTime\": 1.0,\n"
        "  \"SliceTiming\": [0.0, 0.3, 0.6, 0.0, 0.3, 0.6],\n"
        "  \"SliceEncodingDirection\": \"k\",\n"
        "  \"MultibandAccelerationFactor\": 2\n"
        "}\n";
    write_bytes(d + "/stc_sidecar_mb2.json", mb2, std::strlen(mb2));
    const char* seq =
        "{\n"
        "  \"RepetitionTime\": 2.0,\n"
        "  \"SliceTiming\": [0.0, 0.5, 1.0, 1.5]\n"
        "}\n";
    write_bytes(d + "/stc_sidecar_seq.json", seq, std::strlen(seq));

    const std::int64_t nz = 6, nt = 64;
    std::vector<double> out;
    out.push_back(static_cast<double>(nz));
    out.push_back(static_cast<double>(nt));
    for (std::int64_t z = 0; z < nz; ++z) {
        for (std::int64_t k = 0; k < nt; ++k) {
            out.push_back(signal(static_cast<double>(k) + kMb2Times[z]));
        }
    }
    write_bytes(d + "/stc_series.f64", out.data(), out.size() * 8);
    return 0;
}

double clamped_at(const std::vector<double>& s, std::int64_t i) {
    if (i < 0) i = 0;
    if (i > static_cast<std::int64_t>(s.size()) - 1) i = static_cast<std::int64_t>(s.size()) - 1;
    return s[static_cast<std::size_t>(i)];
}

double interp(const std::vector<double>& s, double x, std::int64_t method) {
    const std::int64_t i = static_cast<std::int64_t>(std::floor(x));
    const double f = x - static_cast<double>(i);
    const double p1 = clamped_at(s, i);
    const double p2 = clamped_at(s, i + 1);
    if (method == 0) return p1 + (p2 - p1) * f;
    const double p0 = clamped_at(s, i - 1);
    const double p3 = clamped_at(s, i + 2);
    const double f2 = f * f;
    const double f3 = f2 * f;
    return 0.5 * ((2.0 * p1) + (p2 - p0) * f + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * f2 +
                  (3.0 * p1 - p0 - 3.0 * p2 + p3) * f3);
}

std::vector<double> shift_series(const std::vector<double>& s, double shift, std::int64_t method) {
    std::vector<double> out(s.size());
    for (std::size_t k = 0; k < s.size(); ++k) out[k] = interp(s, static_cast<double>(k) + shift, method);
    return out;
}

int compare(const std::vector<double>& want, const std::vector<double>& got, const char* what) {
    if (want.size() != got.size()) {
        std::fprintf(stderr, "MISMATCH %s length got=%zu want=%zu\n", what, got.size(), want.size());
        return 1;
    }
    for (std::size_t i = 0; i < want.size(); ++i) {
        double tol = 1e-12 + 1e-12 * std::fabs(want[i]);
        bool ok = (std::isnan(got[i]) && std::isnan(want[i])) || std::fabs(got[i] - want[i]) <= tol;
        if (!ok) {
            std::fprintf(stderr, "MISMATCH %s[%zu] got=%.17g want=%.17g\n", what, i, got[i], want[i]);
            return 1;
        }
    }
    std::printf("TWIN_OK %s\n", what);
    return 0;
}

void split_series(const std::vector<double>& all, std::int64_t& nz, std::int64_t& nt, std::vector<std::vector<double>>& out) {
    if (all.size() < 2) die("series header");
    nz = static_cast<std::int64_t>(all[0]);
    nt = static_cast<std::int64_t>(all[1]);
    if (nz <= 0 || nt <= 0 || all.size() != 2 + static_cast<std::size_t>(nz * nt)) die("series shape");
    out.assign(static_cast<std::size_t>(nz), {});
    for (std::int64_t z = 0; z < nz; ++z) {
        out[static_cast<std::size_t>(z)].assign(all.begin() + 2 + z * nt, all.begin() + 2 + (z + 1) * nt);
    }
}

int verify_series(const char* series_path, std::int64_t z, double shift, std::int64_t method, const char* dump_path) {
    std::int64_t nz = 0, nt = 0;
    std::vector<std::vector<double>> series;
    split_series(read_f64(series_path), nz, nt, series);
    if (z < 0 || z >= nz) die("z range");
    auto want = shift_series(series[static_cast<std::size_t>(z)], shift, method);
    return compare(want, read_f64(dump_path), "series");
}

std::vector<double> parse_slice_timing(const std::string& json) {
    const std::string key = "\"SliceTiming\"";
    std::size_t pos = json.find(key);
    if (pos == std::string::npos) die("SliceTiming missing");
    if (json.find(key, pos + key.size()) != std::string::npos) die("SliceTiming duplicate");
    std::size_t open = json.find('[', pos);
    std::size_t close = json.find(']', pos);
    if (open == std::string::npos || close == std::string::npos || close < open) die("SliceTiming bracket");
    std::vector<double> times;
    const char* p = json.c_str() + open + 1;
    const char* end = json.c_str() + close;
    while (p < end) {
        char* next = nullptr;
        double v = std::strtod(p, &next);
        if (next == p) {
            if (*p == ',' || *p == ' ' || *p == '\n' || *p == '\t' || *p == '\r') { ++p; continue; }
            die("SliceTiming token");
        }
        times.push_back(v);
        p = next;
    }
    return times;
}

int verify_volume(const char* series_path, const char* sidecar_path, double t_ref, std::int64_t method, const char* dump_path) {
    std::int64_t nz = 0, nt = 0;
    std::vector<std::vector<double>> series;
    split_series(read_f64(series_path), nz, nt, series);
    auto raw = read_bytes(sidecar_path);
    std::string json(raw.begin(), raw.end());
    auto times = parse_slice_timing(json);
    if (static_cast<std::int64_t>(times.size()) != nz) die("SliceTiming count");
    const double tr = 1.0; // fixture TR; the driver builds its volume with the same
    std::vector<double> want;
    for (std::int64_t z = 0; z < nz; ++z) {
        auto& s = series[static_cast<std::size_t>(z)];
        double shift = (t_ref - times[static_cast<std::size_t>(z)]) / tr;
        std::vector<double> c = (shift == 0.0) ? s : shift_series(s, shift, method);
        want.insert(want.end(), c.begin(), c.end());
    }
    return compare(want, read_f64(dump_path), "volume");
}

} // namespace

int main(int argc, char** argv) {
    if (argc >= 2 && std::strcmp(argv[1], "fixtures") == 0 && argc == 3) return fixtures(argv[2]);
    if (argc >= 2 && std::strcmp(argv[1], "verify-series") == 0 && argc == 7) {
        return verify_series(argv[2], std::atoll(argv[3]), std::atof(argv[4]), std::atoll(argv[5]), argv[6]);
    }
    if (argc >= 2 && std::strcmp(argv[1], "verify-volume") == 0 && argc == 7) {
        return verify_volume(argv[2], argv[3], std::atof(argv[4]), std::atoll(argv[5]), argv[6]);
    }
    std::fprintf(stderr, "usage: b2_slice_timing_twin fixtures <dir> | verify-series <series.f64> <z> <shift> <method> <sounio.f64> | verify-volume <series.f64> <sidecar.json> <t_ref> <method> <sounio.f64>\n");
    return 64;
}
