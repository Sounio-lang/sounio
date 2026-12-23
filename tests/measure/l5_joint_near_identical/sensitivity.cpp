// Per-case hard-family acceptance instrument.  It reuses the MPFR reference
// solver and perturbs only binary64 primary fields by one ulp.
#define main reference_program_main
#include "reference.cpp"
#undef main

#include <bit>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <map>
#include <sstream>

struct SioRow { int status{}; double mean{}; double u{}; };

static std::map<long long, SioRow> read_sio(const std::string&path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot read SIO output");
    std::map<long long, SioRow> out;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#' || line.rfind("SIO\tcase", 0) == 0) continue;
        auto f = fields(line);
        if (f.size() != 6) throw std::runtime_error("bad SIO output row");
        const int id = std::stoi(f[1]);
        const int method = std::stoi(f[2]);
        const auto bits = [](const std::string&s) {
            return std::bit_cast<double>(static_cast<std::uint64_t>(std::stoull(s)));
        };
        out[static_cast<long long>(id) * 10 + method] =
            SioRow{std::stoi(f[3]), bits(f[4]), bits(f[5])};
    }
    return out;
}

struct Rng {
    std::uint64_t x;
    explicit Rng(std::uint64_t seed) : x(seed) {}
    std::uint64_t next() {
        x ^= x << 7;
        x ^= x >> 9;
        x ^= x << 8;
        return x;
    }
    int ternary() { return static_cast<int>(next() % 3) - 1; }
};

static double ulp_step(double x, int direction, bool residual) {
    if (direction == 0) return x;
    if (residual && x == 0.0 && direction < 0) return x;
    const double target = direction < 0 ? -std::numeric_limits<double>::infinity()
                                       : std::numeric_limits<double>::infinity();
    return std::nextafter(x, target);
}

static long double exact_mean_ld(const F&x) { return mpfr_get_ld(x.x, MPFR_RNDN); }

int main(int argc, char**argv) {
    if (argc != 5) {
        std::cerr << "usage: sensitivity LABEL INPUTS SIO_OUTPUT REPORT\n";
        return 2;
    }
    const std::string label = argv[1];
    const auto cases = read_cases(argv[2]);
    const auto sio = read_sio(argv[3]);
    std::ofstream out(argv[4]);
    if (!out) throw std::runtime_error("cannot write sensitivity report");
    out << "# label=" << label << " trials=8 fields=value,residual,sensitivities directions=0,+-ulp\n";
    out << "case\tcell\tn\tmethod\tstatus\terr_over_u\teffect_over_u\terr_over_effect\tu_rel\tfail\n";
    std::map<std::tuple<int,int,int>, int> total, fail;
    std::map<std::tuple<int,int,int>, long double> worst_ratio, worst_error, worst_effect;
    std::map<std::tuple<int,int,int>, int> worst_case;
    for (const auto&[id, original] : cases) {
        if (original.kind != "hard") continue;
        for (int method = 1; method <= original.n - 1; ++method) {
            Case c = original;
            c.n = method + 1;
            c.r.resize(c.n);
            const GLS exact = solve(c, false);
            const auto it = sio.find(static_cast<long long>(id) * 10 + method);
            if (it == sio.end()) throw std::runtime_error("missing SIO row");
            F exact_u;
            mpfr_sqrt(exact_u.x, exact.variance.x, MPFR_RNDN);
            const long double u = exact_mean_ld(exact_u);
            const long double exact_mean = exact_mean_ld(exact.mean);
            const long double err = it->second.status == 0
                ? std::abs(static_cast<long double>(it->second.mean) - exact_mean) / u
                : std::numeric_limits<long double>::infinity();
            const long double u_rel = it->second.status == 0
                ? std::abs(static_cast<long double>(it->second.u) - u) / u
                : std::numeric_limits<long double>::infinity();
            long double effect = 0.0L;
            Rng rng(0x9e3779b97f4a7c15ULL ^ (static_cast<std::uint64_t>(id) * 0x100000001b3ULL)
                    ^ static_cast<std::uint64_t>(method));
            for (int trial = 0; trial < 8; ++trial) {
                Case p = c;
                for (int i = 0; i < p.n; ++i) {
                    p.r[i].value = ulp_step(p.r[i].value, rng.ternary(), false);
                    p.r[i].residual = ulp_step(p.r[i].residual, rng.ternary(), true);
                    for (int k = 0; k < 4; ++k)
                        p.r[i].sens[k] = ulp_step(p.r[i].sens[k], rng.ternary(), false);
                }
                const GLS perturbed = solve(p, false);
                if (!perturbed.singular)
                    effect = std::max(effect, std::abs(exact_mean_ld(perturbed.mean) - exact_mean) / u);
            }
            const long double ratio = effect == 0.0L
                ? (err == 0.0L ? 0.0L : std::numeric_limits<long double>::infinity())
                : err / effect;
            const bool bad = it->second.status != 0 || ratio > 1.0L || u_rel > 1.0e-6L;
            const auto key = std::make_tuple(original.cell, c.n, method);
            ++total[key];
            if (bad) ++fail[key];
            if (ratio > worst_ratio[key]) {
                worst_ratio[key] = ratio; worst_error[key] = err; worst_effect[key] = effect; worst_case[key] = id;
            }
            out << id << '\t' << original.cell << '\t' << c.n << '\t' << method << '\t'
                << it->second.status << '\t' << std::setprecision(18) << err << '\t'
                << effect << '\t' << ratio << '\t' << u_rel << '\t' << (bad ? 1 : 0) << '\n';
        }
    }
    out << "\ncell\tn\tmethod\ttotal\tfail\tworst_error_over_u\tworst_effect_over_u\tworst_error_over_effect\tworst_case\n";
    for (const auto&[key, count] : total) {
        out << std::get<0>(key) << '\t' << std::get<1>(key) << '\t' << std::get<2>(key)
            << '\t' << count << '\t' << fail[key] << '\t'
            << std::setprecision(18) << worst_error[key] << '\t' << worst_effect[key]
            << '\t' << worst_ratio[key] << '\t' << worst_case[key] << '\n';
    }
}
