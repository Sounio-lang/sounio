#include <bit>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

struct Reading {
    double value{};
    double residual{};
    double stored_u{};
    double sens[4]{};
    double unit[4]{};
};

struct Case {
    int id{};
    std::string kind;
    int cell{};
    int problem{};
    int n{};
    double e{};
    std::vector<Reading> readings;
};

static std::string dec(double x) {
    char buf[128];
    auto r = std::to_chars(buf, buf + sizeof(buf), x, std::chars_format::general,
                           std::numeric_limits<double>::max_digits10);
    if (r.ec != std::errc{}) throw std::runtime_error("to_chars failed");
    std::string s(buf, r.ptr);
    if (s.find('.') == std::string::npos && s.find('e') == std::string::npos &&
        s.find('E') == std::string::npos) s += ".0";
    return s;
}

static std::string bits(double x) {
    std::ostringstream out;
    out << "0x" << std::hex << std::setw(16) << std::setfill('0')
        << std::bit_cast<std::uint64_t>(x);
    return out.str();
}

static bool roundtrip(const std::string& s, double x) {
    double y = 0.0;
    auto r = std::from_chars(s.data(), s.data() + s.size(), y,
                             std::chars_format::general);
    return r.ec == std::errc{} && r.ptr == s.data() + s.size() &&
           std::bit_cast<std::uint64_t>(x) == std::bit_cast<std::uint64_t>(y);
}

// This avoids implementation-defined distributions while retaining a fixed
// mt19937_64 seed and a simple, auditable Box-Muller normal draw.
struct Rng {
    explicit Rng(std::uint64_t seed) : gen(seed) {}
    std::mt19937_64 gen;
    double uniform() {
        const std::uint64_t top53 = gen() >> 11;
        return (static_cast<double>(top53) + 0.5) / 9007199254740992.0;
    }
    double normal() {
        const double u1 = uniform();
        const double u2 = uniform();
        return std::sqrt(-2.0 * std::log(u1)) *
               std::cos(6.283185307179586476925286766559 * u2);
    }
    double log_uniform(double lo, double hi) {
        return std::exp(lo + (hi - lo) * uniform());
    }
};

static double source_u(const Reading& r) {
    double sum = 0.0;
    for (int k = 0; k < 4; ++k) {
        const double a = r.sens[k] * r.unit[k];
        sum += a * a;
    }
    return std::sqrt(sum + r.residual);
}

static void add_generated(std::vector<Case>& out, int& next_id, int cell,
                          int problem, int n, double e, Rng& rng) {
    double base_sens[4];
    double unit[4];
    for (int k = 0; k < 4; ++k) {
        base_sens[k] = rng.normal();
        unit[k] = rng.log_uniform(-3.0, 3.0);
    }
    double base_sum = 0.0;
    for (int k = 0; k < 4; ++k) {
        const double a = base_sens[k] * unit[k];
        base_sum += a * a;
    }
    const double base_u = std::sqrt(base_sum);
    const double x0 = 1.0 + 199.0 * rng.uniform();
    Case c{next_id++, "random", cell, problem, n, e, {}};
    for (int i = 0; i < n; ++i) {
        Reading r;
        for (int k = 0; k < 4; ++k) {
            r.sens[k] = base_sens[k] + e * rng.normal();
            r.unit[k] = unit[k];
        }
        r.residual = rng.uniform() < (1.0 / 3.0)
                   ? 0.0 : e * e * std::exp(-3.0 + 6.0 * rng.uniform());
        r.value = x0 + rng.normal() * base_u * e;
        r.stored_u = source_u(r);
        c.readings.push_back(r);
    }
    out.push_back(std::move(c));
}

// Hard holdout: two tight value pairs far apart, source units spanning many
// orders of magnitude, mixed private directions, nonzero residuals, and the
// same four source identities shared by every reading.  It is deliberately a
// different family from the common-scale near-identical panel above.
static void add_hard(std::vector<Case>& out, int& next_id, int cell,
                     int problem, Rng& rng) {
    double base_sens[4];
    double unit[4];
    for (int k = 0; k < 4; ++k) {
        base_sens[k] = rng.normal();
        const double scale = std::pow(10.0, -12.0 + 8.0 * static_cast<double>(k));
        unit[k] = scale * (0.5 + rng.uniform());
    }
    const double pair0 = std::exp(-18.0 + 36.0 * rng.uniform());
    double pair1 = std::exp(-18.0 + 36.0 * rng.uniform());
    while (pair1 > pair0 / 1.0e6 && pair1 < pair0 * 1.0e6)
        pair1 = std::exp(-18.0 + 36.0 * rng.uniform());
    const double own[4] = {1.0e-12, 1.0e-7, 1.0e-3, 1.0e-8};
    Case c{next_id++, "hard", cell, problem, 4, 0.0, {}};
    for (int i = 0; i < 4; ++i) {
        Reading r;
        const double center = i < 2 ? pair0 : pair1;
        const double private_scale = own[(problem + i) % 4];
        for (int k = 0; k < 4; ++k) {
            r.sens[k] = base_sens[k] + private_scale * rng.normal();
            r.unit[k] = unit[k];
        }
        r.residual = (i == 1 || i == 3)
                   ? private_scale * private_scale * std::exp(-6.0 + 12.0 * rng.uniform())
                   : 0.0;
        r.value = center + rng.normal() * source_u(r) * private_scale;
        r.stored_u = source_u(r);
        c.readings.push_back(r);
    }
    out.push_back(std::move(c));
}

static Reading hand(double value, double sens, double residual) {
    Reading r;
    r.value = value;
    r.residual = residual;
    r.sens[0] = sens;
    r.unit[0] = 3.0;
    r.sens[1] = 0.41;
    r.unit[1] = 0.01;
    r.sens[2] = -0.23;
    r.unit[2] = 0.02;
    r.sens[3] = 0.17;
    r.unit[3] = 0.015;
    r.stored_u = source_u(r);
    return r;
}

static void add_hand(std::vector<Case>& out, int id, int n,
                     const std::vector<Reading>& readings) {
    Case c{id, "hand", 100, id - 10000, n, 0.0, readings};
    out.push_back(std::move(c));
}

static std::string sio_lit(double x) { return dec(x); }

static void write_sio(const std::string& path, const std::vector<Case>& cases) {
    std::ofstream out(path);
    if (!out) throw std::runtime_error("cannot write Sounio source");
    out << "use epistemic::correlation::{correlated_from_source, combine_correlated, correlated_set_residual, correlated_variance}\n";
    out << "use epistemic::fusion_identity::{Fused, fusion_observation, fuse_seq, fuse_joint2, fuse_joint3, fuse_joint4}\n\n";
    out << "fn make_cv(value: f64, residual: f64, s1: f64, s2: f64, s3: f64, s4: f64, u1: f64, u2: f64, u3: f64, u4: f64) -> CorrelatedValue with Mut, Div, Panic {\n";
    out << "    let z1 = correlated_from_source(0.0, 1, u1, 1.0)\n";
    out << "    let z2 = correlated_from_source(0.0, 2, u2, 1.0)\n";
    out << "    let z3 = correlated_from_source(0.0, 3, u3, 1.0)\n";
    out << "    let z4 = correlated_from_source(0.0, 4, u4, 1.0)\n";
    out << "    var cv = combine_correlated(z1, z2, s1, s2, 0.0)\n";
    out << "    cv = combine_correlated(cv, z3, 1.0, s3, 0.0)\n";
    out << "    cv = combine_correlated(cv, z4, 1.0, s4, 0.0)\n";
    out << "    cv.value = value\n";
    out << "    correlated_set_residual(cv, residual)\n";
    out << "}\n\n";
    out << "fn emit(case_id: i64, method: i64, r: Fused) with IO, Mut, Div, Panic {\n";
    out << "    print(\"SIO\\t\"); print_int(case_id); print(\"\\t\"); print_int(method); print(\"\\t\"); print_int(r.status); print(\"\\t\")\n";
    out << "    if r.status == 0 { let mean_bits:i64 = f64_to_bits(r.cv.value); let u_bits:i64 = f64_to_bits(sqrt(correlated_variance(r.cv))); print_int(mean_bits); print(\"\\t\"); print_int(u_bits) } else { print(\"0\\t0\") }\n";
    out << "    print(\"\\n\")\n";
    out << "}\n\nfn main() -> i32 with IO, Mut, Div, Panic {\n";
    out << "    println(\"SIO\\tcase\\tmethod\\tstatus\\tmean\\tu\")\n";
    for (const Case& c : cases) {
        out << "    let a" << c.id << " = fusion_observation(" << c.id * 10 + 0 << ", make_cv(";
        const Reading& r0 = c.readings[0];
        out << sio_lit(r0.value) << "," << sio_lit(r0.residual);
        for (double x : r0.sens) out << "," << sio_lit(x);
        for (double x : r0.unit) out << "," << sio_lit(x);
        out << "))\n";
        for (int i = 1; i < c.n; ++i) {
            const Reading& r = c.readings[i];
            out << "    let a" << c.id << "_" << i << " = fusion_observation(" << c.id * 10 + i << ", make_cv(";
            out << sio_lit(r.value) << "," << sio_lit(r.residual);
            for (double x : r.sens) out << "," << sio_lit(x);
            for (double x : r.unit) out << "," << sio_lit(x);
            out << "))\n";
        }
        if (c.n == 2) {
            out << "    let seq" << c.id << " = fuse_seq(a" << c.id << ", a" << c.id << "_1)\n";
            out << "    emit(" << c.id << ", 0, seq" << c.id << ")\n";
        }
        out << "    emit(" << c.id << ", 1, fuse_joint2(a" << c.id << ", a" << c.id << "_1))\n";
        if (c.n >= 3) {
            out << "    emit(" << c.id << ", 2, fuse_joint3(a" << c.id << ", a" << c.id << "_1, a" << c.id << "_2))\n";
        }
        if (c.n >= 4) {
            out << "    emit(" << c.id << ", 3, fuse_joint4(a" << c.id << ", a" << c.id << "_1, a" << c.id << "_2, a" << c.id << "_3))\n";
        }
    }
    out << "    return 0\n}\n";
}

int main(int argc, char** argv) {
    if (argc < 2 || argc > 4) {
        std::cerr << "usage: generate_cases OUTPUT_DIR [SEED] [hard]\n";
        return 2;
    }
    const std::string dir = argv[1];
    const std::uint64_t seed = argc >= 3 ? std::stoull(argv[2], nullptr, 0)
                                         : 0x4c355f4a5f4e4541ULL;
    const bool hard = argc == 4 && std::string(argv[3]) == "hard";
    std::vector<Case> cases;
    Rng rng(seed);
    int next_id = 1;
    if (hard) {
        for (int cell = 0; cell < 4; ++cell) {
            for (int problem = 0; problem < 200; ++problem) {
                add_hard(cases, next_id, cell, problem, rng);
            }
        }
    } else {
        for (int cell = 0; cell < 8; ++cell) {
            const double e = std::pow(10.0, -9.0 + static_cast<double>(cell));
            for (int n = 2; n <= 4; ++n) {
                for (int problem = 0; problem < 200; ++problem) {
                    add_generated(cases, next_id, cell, problem, n, e, rng);
                }
            }
        }
    }
    add_hand(cases, 10001, 2, {hand(120.10, 1.00, 1.0e-10), hand(120.13, 0.97, 4.0e-10)});
    add_hand(cases, 10002, 3, {hand(80.20, 1.00, 1.0e-10), hand(80.18, 0.96, 2.5e-10), hand(80.23, 1.05, 6.0e-10)});
    add_hand(cases, 10003, 2, {hand(160.0, 1.00, 1.0e-12), hand(160.02, 1.08, 9.0e-12)});

    std::ofstream input(dir + "/inputs.tsv");
    std::ofstream input_bits(dir + "/inputs_bits.tsv");
    std::ofstream audit(dir + "/roundtrip.txt");
    if (!input || !input_bits || !audit) throw std::runtime_error("cannot write generator outputs");
    input << "# case_id kind cell problem n e slot value residual stored_u s1 s2 s3 s4 u1 u2 u3 u4\n";
    input_bits << "# decimal tokens are followed by exact IEEE-754 binary64 bit patterns\n";
    input_bits << "# case_id slot value_bits residual_bits stored_u_bits sens_bits[4] unit_bits[4]\n";
    std::size_t tokens = 0;
    std::size_t roundtrips = 0;
    for (const Case& c : cases) {
        for (int i = 0; i < c.n; ++i) {
            const Reading& r = c.readings[i];
            input << c.id << '\t' << c.kind << '\t' << c.cell << '\t' << c.problem << '\t'
                  << c.n << '\t' << dec(c.e) << '\t' << i;
            input_bits << c.id << '\t' << i << '\t' << bits(r.value) << '\t' << bits(r.residual)
                       << '\t' << bits(r.stored_u);
            auto check = [&](double x) {
                const std::string s = dec(x);
                ++tokens;
                if (roundtrip(s, x)) ++roundtrips;
                else throw std::runtime_error("decimal round-trip failure: " + s);
                input_bits << '\t' << bits(x);
                return s;
            };
            input << '\t' << check(r.value) << '\t' << check(r.residual) << '\t' << check(r.stored_u);
            for (double x : r.sens) input << '\t' << check(x);
            for (double x : r.unit) input << '\t' << check(x);
            input << '\n';
            input_bits << '\n';
        }
    }
    audit << "seed=0x" << std::hex << seed << std::dec << '\n';
    audit << "family=" << (hard ? "hard" : "near") << " cases=" << cases.size()
          << (hard ? " hard_cells=4 hard_problems_per_cell=200 n=4\n"
                   : " random_e_cells=8 random_problems_per_e_and_n=200 n=2,3,4\n");
    audit << "decimal_tokens_checked=" << tokens << " decimal_tokens_roundtrip=" << roundtrips << '\n';
    audit << "Sounio transfer: generator emits max_digits10 decimal literals in measure.sio; every generated decimal was parsed back and its binary64 bits compared before this audit was written.\n";
    std::map<std::pair<int, int>, std::vector<Case>> groups;
    std::vector<Case> hand_cases;
    for (const Case& c : cases) {
        if (c.kind == "random" || c.kind == "hard") groups[{c.cell, c.n}].push_back(c);
        else hand_cases.push_back(c);
    }
    for (const auto& [key, group] : groups) {
        write_sio(dir + "/measure_c" + std::to_string(key.first) + "_n" +
                  std::to_string(key.second) + ".sio", group);
    }
    write_sio(dir + "/measure_hand.sio", hand_cases);
    std::cout << "GENERATED cases=" << cases.size() << " tokens=" << tokens
              << " roundtrips=" << roundtrips << '\n';
}
