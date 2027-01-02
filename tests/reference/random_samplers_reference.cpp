// C++23 reference for stdlib/random: the expected values of
//   tests/run-pass/random_generator_reference_vectors.sio
//   tests/run-pass/random_distributions_sampling.sio
//   tests/run-pass/random_sampling_utilities.sio
//
// Written from the publications, not from the Sounio source:
//   SplitMix64, xoshiro256++, xorshift128+   Vigna, prng.di.unimi.it
//   PCG64 XSL-RR 128/64                      O'Neill 2014, HMC-CS-2014-0905
//   normal                                   Box and Muller 1958
//   gamma                                    Marsaglia and Tsang 2000
//   beta                                     ratio of two gamma draws
//   Poisson                                  Knuth, TAOCP 2, 3.4.1
//   shuffle                                  Fisher-Yates, Durstenfeld's order
// Integers use unsigned arithmetic of fixed width, 128 bits for PCG64. Functions of
// real numbers use the 64-bit significand of x87 long double, and gamma and beta
// draws stay on the log scale, where nothing underflows.
//
// Why a foreign reference (ADR-009, criterion 4): a stream has no closed form, and
// the library has no second implementation of these generators and samplers.
//
//   g++ -std=c++23 -O2 -Wall -Wextra tests/reference/random_samplers_reference.cpp -o ref
//   ./ref                      prints every value
//   ./ref tests/run-pass/random_{generator_reference_vectors,distributions_sampling,sampling_utilities}.sio
// The second form requires each value to stand as a literal in its test file: integers
// exactly, real numbers to a relative 1e-13, sums of 5000 draws to 1e-9. The run is
// recorded in docs/evidence/random-samplers/receipt.txt.
#include <algorithm>
#include <bit>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <functional>
#include <iterator>
#include <string>
#include <utility>
#include <vector>

using u64 = std::uint64_t;
using i64 = std::int64_t;
__extension__ using u128 = unsigned __int128;
using real = long double;
static_assert(sizeof(real) == 16 && __LDBL_MANT_DIG__ == 64);

struct Value { std::string name; bool integer; i64 whole; double number; double absolute; };
static std::vector<Value> values[3];
static int file = 0;
static void put(std::string n, i64 v) { values[file].push_back({std::move(n), true, v, 0, 0}); }
static void put(std::string n, u64 v) { put(std::move(n), std::bit_cast<i64>(v)); }
static void num(std::string n, real v, double absolute = 0) {
    values[file].push_back({std::move(n), false, 0, static_cast<double>(v), absolute});
}

struct SplitMix { u64 s; u64 operator()() {
    u64 z = (s += 0x9e3779b97f4a7c15u);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9u;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebu;
    return z ^ (z >> 31);
} };

struct Xoshiro { u64 s[4]; u64 operator()() {
    const u64 out = std::rotl(s[0] + s[3], 23) + s[0], t = s[1] << 17;
    s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3];
    s[2] ^= t; s[3] = std::rotl(s[3], 45);
    return out;
} };

struct Xorshift { u64 a, b; u64 operator()() {
    const u64 out = a + b;
    u64 x = a;
    x ^= x << 23;
    const u64 next = x ^ b ^ (x >> 17) ^ (b >> 26);
    a = b; b = next;
    return out;
} };

constexpr u128 wide(u64 h, u64 l) { return static_cast<u128>(h) << 64 | l; }
constexpr u128 mult = wide(2549297995355413924u, 4865540595714422341u);
constexpr u128 standard = wide(6364136223846793005u, 1442695040888963407u);

struct Pcg {
    u128 state, inc;
    u64 raw() {
        state = state * mult + inc;
        return std::rotr(static_cast<u64>(state >> 64) ^ static_cast<u64>(state),
                         static_cast<int>(state >> 122));
    }
    double unit() { return static_cast<double>(raw() >> 11) * 0x1p-53; }
    double positive() { for (;;) if (const double u = unit(); u > 0) return u; }
    u64 below(u64 n) {
        const u64 reject = static_cast<u64>((wide(1, 0)) % n);
        for (;;) if (const u64 v = raw(); v >= reject) return v % n;
    }
};
static Pcg canonical(u64 seed) {
    Pcg g{0, standard}; g.raw(); g.state += seed; g.raw(); return g;
}
static Pcg expanded(u64 seed) {
    SplitMix m{seed};
    const u64 a = m(), b = m(), c = m() | 1, d = m() | 1;
    return {wide(a, b), wide(c, d)};
}

constexpr real tau = 6.283185307179586476925286766559L;
static std::pair<real, real> normals(Pcg& g) {
    const real r = std::sqrt(-2 * std::log(static_cast<real>(g.positive())));
    const real t = tau * static_cast<real>(g.unit());
    return {r * std::cos(t), r * std::sin(t)};
}
static real normal(Pcg& g) { return normals(g).first; }

static real log_gamma_draw(Pcg& g, real shape) {
    if (shape < 1) {
        const real head = log_gamma_draw(g, shape + 1);
        return head + std::log(static_cast<real>(g.positive())) / shape;
    }
    const real d = shape - 1.0L / 3, c = 1 / std::sqrt(9 * d);
    for (;;) {
        const real x = normal(g), w = 1 + c * x;
        if (w <= 0) continue;
        const real v = w * w * w, u = g.unit();
        if (u < 1 - 0.0331L * x * x * x * x ||
            std::log(u) < x * x / 2 + d * (1 - v + std::log(v))) return std::log(d * v);
    }
}
static real beta_draw(Pcg& g, real a, real b) {
    const real x = log_gamma_draw(g, a), y = log_gamma_draw(g, b);
    return 1 / (1 + std::exp(y - x));
}
static i64 poisson_draw(Pcg& g, real rate) {
    if (rate >= 30) return static_cast<i64>(std::floor(
        std::max<real>(0, rate + std::sqrt(rate) * normal(g)) + 0.5L));
    i64 k = 0;
    for (real p = g.unit(); p > std::exp(-rate); p *= g.unit()) ++k;
    return k;
}

static void stream(const std::string& name, real mean, const std::function<real(Pcg&)>& draw,
                   bool listed = true) {
    Pcg g = canonical(42);
    real sum = 0;
    for (int i = 0; i < 5000; ++i) {
        const real x = draw(g);
        if (listed && i < 2) num(name + " draw " + std::to_string(i), x);
        sum += x - mean;
    }
    num(name + " sum", sum, 1e-9);
    put(name + " next", g.raw());
}
static void tails(const std::string& name, const std::function<real(Pcg&)>& draw) {
    Pcg g = canonical(42);
    real sum = 0; i64 zeros = 0;
    for (int i = 0; i < 1000; ++i) {
        const double x = static_cast<double>(draw(g));
        zeros += x == 0;
        if (x > 1e-300) sum += std::log(static_cast<real>(x));
    }
    put(name + " zeros", zeros); num(name + " sum of logs", sum); put(name + " next", g.raw());
}

static void generators() {
    file = 0;
    for (const u64 seed : {0u, 1234567u}) { SplitMix m{seed};
        for (int i = 0; i < 5; ++i) put("splitmix64", m()); }
    Xoshiro x{{1, 2, 3, 4}};
    for (int i = 0; i < 10; ++i) put("xoshiro256++", x());
    SplitMix m{42};
    Xoshiro y{{m(), m(), m(), m()}}, z = y;
    u64 folded = 0;
    for (int i = 0; i < 100000; ++i) folded ^= y();
    put("xoshiro256++ xor", folded);
    for (int i = 0; i < 4; ++i) num("xoshiro256++ unit", static_cast<double>(z() >> 11) * 0x1p-53);
    Pcg g = expanded(42);
    for (int i = 0; i < 4; ++i) put("pcg64", g.raw());
    g = expanded(42); num("pcg64 unit", g.unit());
    g = expanded(42); put("pcg64 below 1000", g.below(1000));

    SplitMix s{42}; const u64 a = s(), b = s();
    const Xorshift start{a, b};
    Xorshift h = start;
    for (int i = 0; i < 4; ++i) put("xorshift128+", h());
    h = start;
    std::vector<i64> order;
    for (int i = 1; i <= 10; ++i) order.push_back(i);
    for (i64 i = 9; i > 0; --i) {
        const i64 r = std::bit_cast<i64>(h());
        std::swap(order[i], order[(r < 0 ? -r : r) % (i + 1)]);
    }
    for (const i64 v : order) put("shuffle", v);
    put("shuffle next", h());
    const auto count = [](Xorshift& q, real rate) {
        i64 k = 0;
        for (real l = 0;; ++k) {
            const double u = static_cast<double>(q() & 0x7fffffffffffffffu) / 0x1p63;
            l += std::log(static_cast<real>(u < 1 ? u : 1 - 0x1p-53));
            if (l < -rate) return k;
        }
    };
    h = start;
    i64 sum = 0, squares = 0;
    for (int i = 0; i < 5000; ++i) { const i64 k = count(h, 6.5L); sum += k; squares += k * k; }
    put("poisson 6.5 sum", sum); put("poisson 6.5 squares", squares); put("poisson 6.5 next", h());
    h = start; sum = 0;
    for (int i = 0; i < 20; ++i) sum += count(h, 800);
    put("poisson 800 sum", sum);

    constexpr u64 most = ~u64{0}, three61 = u64{3} << 61;
    put("mod", most % three61); put("mod", most % (most >> 1));
    put("mod", u64{12345678901234567890u} % three61); put("mod", (most - 5) % ((u64{1} << 62) + 1));
    g = expanded(42);
    u64 digest = 0;
    for (int i = 0; i < 6200; ++i) {
        const u64 v = g.raw(), w = g.raw() >> (1 + i % 62);
        digest = digest * 31 + v % (w < 1 ? 1 : w);
    }
    put("mod digest", digest);
    g = expanded(42);
    folded = 0; i64 low = 0;
    for (int i = 0; i < 20000; ++i) {
        const u64 v = g.below(3ull << 60); folded ^= v; low += v < (1ull << 60);
    }
    put("bounded xor", folded); put("bounded low third", low);
}

static void distributions() {
    file = 1;
    Pcg g = canonical(42);
    put("pcg64", g.raw()); put("pcg64", g.raw());
    stream("uniform(2,8)", 5, [](Pcg& q) { return 2 + 6 * static_cast<real>(q.unit()); });
    stream("normal(5,2)", 5, [](Pcg& q) { return 5 + 2 * normal(q); });
    stream("lognormal(.5,.4)", std::exp(0.58L), [](Pcg& q) { return std::exp(0.5L + 0.4L * normal(q)); });
    stream("exponential(.5)", 2, [](Pcg& q) { return -2 * std::log(static_cast<real>(q.positive())); });
    for (const auto& [shape, rate] : {std::pair<real, real>{2, 3}, {1, 1}, {0.5L, 2}})
        stream("gamma", shape / rate, [=](Pcg& q) { return std::exp(log_gamma_draw(q, shape)) / rate; });
    // The shapes are the doubles that the test passes.
    for (const auto& [a, b] : {std::pair<real, real>{2, 5}, {0.5L, 0.5L}, {0.001, 0.001}, {0.002, 0.0005}})
        stream("beta", a / (a + b), [=](Pcg& q) { return beta_draw(q, a, b); });
    for (const real rate : {4.5L, 29.5L, 30.0L, 100.0L})
        stream("poisson", rate, [=](Pcg& q) { return static_cast<real>(poisson_draw(q, rate)); });
    stream("bernoulli(.3)", 0.3, [](Pcg& q) { return static_cast<real>(q.unit() < 0.3); }, false);

    // Shapes alpha and 3 alpha near 1e-310: only the smaller |log u| / shape counts.
    g = canonical(42);
    i64 ones = 0;
    for (int i = 0; i < 5000; ++i) {
        const real tiny = 1e-310L;
        ones += log_gamma_draw(g, tiny) > log_gamma_draw(g, 3 * tiny);
    }
    put("tiny beta ones", ones); put("tiny beta zeros", 5000 - ones); put("tiny beta next", g.raw());
    tails("beta(.001,.001)", [](Pcg& q) { return beta_draw(q, 0.001, 0.001); });
    tails("beta(.002,3)", [](Pcg& q) { return beta_draw(q, 0.002, 3); });
    tails("gamma(.001,1e-300)", [](Pcg& q) {
        return std::exp(log_gamma_draw(q, 0.001) + 300 * std::log(10.0L)); });

    for (const real x : {5, 7, 1})
        num("normal pdf", std::exp(-(x - 5) * (x - 5) / 8) / (2 * std::sqrt(tau)));
    num("normal pdf far out", std::exp(-612.5L) / std::sqrt(tau) * 1e260L);
    g = canonical(42);
    num("lognormal(600,1) draw", std::exp(600 + normal(g)));
    num("lognormal(600,1) mean", std::exp(600.5L));
    num("lognormal(300,1) variance", std::expm1(1.0L) * std::exp(601.0L));
    num("lognormal(0,1e-10) variance", std::expm1(1e-20L) * std::exp(1e-20L));
    const real s2 = std::log1p(0.01L);
    num("lognormal from (1e200,1e199) mu", 200 * std::log(10.0L) - s2 / 2);
    num("lognormal from (1e200,1e199) sigma", std::sqrt(s2));
    num("lognormal from (1,1e-9) sigma", std::sqrt(std::log1p(1e-18L)));
    num("lognormal from (1e-100,1e100) sigma", std::sqrt(400 * std::log(10.0L)));
}

static void sampling() {
    file = 2;
    Pcg g = canonical(42);
    put("raw", g.raw()); put("raw", g.raw());
    g = canonical(42);
    const auto [c, s] = normals(g); num("pair", 5 + 2 * c); num("pair", 5 + 2 * s);
    g = canonical(42); for (int i = 0; i < 12; ++i) put("below 10", g.below(10));
    g = canonical(42); for (int i = 0; i < 8; ++i) put("pick", 10 * (g.below(5) + 1));
    const auto choose = [](Pcg& q, const std::vector<real>& w) {
        real total = 0; for (const real v : w) total += v;
        real t = q.unit() * total;
        i64 i = 0;
        for (; t >= w[i]; ++i) t -= w[i];
        return i;
    };
    std::vector<i64> count(5);
    g = canonical(42);
    for (int i = 0; i < 4000; ++i) { const i64 k = choose(g, {1, 2, 3, 4}); ++count[k]; if (i < 12) put("weighted", k); }
    for (int i = 0; i < 4; ++i) put("weighted count", count[i]);
    count.assign(5, 0); g = canonical(42);
    for (int i = 0; i < 4000; ++i) ++count[choose(g, {0, 3, 0, 1, 0})];
    put("gaps count", count[1]); put("gaps count", count[3]);
    count.assign(5, 0); g = canonical(42);
    for (int i = 0; i < 1000; ++i) ++count[choose(g, {1, 2, 0})];
    put("weights 1 2 0, index 1", count[1]);
    std::vector<i64> order;
    for (int i = 1; i <= 10; ++i) order.push_back(i);
    g = canonical(42);
    for (i64 i = 9; i > 0; --i) std::swap(order[i], order[g.below(i + 1)]);
    for (const i64 v : order) put("shuffle", v);
    put("shuffle next", g.raw());
    g = canonical(42);
    constexpr double xs[] = {1.5, 2.5, 4.0};
    for (int i = 0; i < 8; ++i) num("resample", xs[g.below(3)]);
    put("resample next", g.raw());
    g = canonical(42);
    for (int i = 0; i < 500; ++i) {
        const real cl = 10 * std::exp(0.3L * normal(g)), vc = 50 * std::exp(0.3L * normal(g)),
                   ka = std::exp(0.5L * normal(g));
        if (i == 0) { num("cl", cl); num("vc", vc); num("ka", ka); Pcg n = g; put("subject next", n.raw()); }
        if (i == 1) num("second cl", cl);
        if (i == 499) num("last vc", vc);
    }
    put("population next", g.raw());
    g = canonical(42);
    const real e = normal(g);
    num("proportional", 100 * (1 + 0.1L * e)); num("additive", 100 + 0.5L * e);
    Pcg n = g; put("one normal next", n.raw());
    num("combined", 100 * (1 + 0.1L * normal(g)) + 0.5L * e); put("two normals next", g.raw());
}

int main(int argc, char** argv) {
    generators(); distributions(); sampling();
    if (argc != 1 && argc != 4) { std::fprintf(stderr, "usage: ref [three test files]\n"); return 2; }
    int missing = 0, total = 0;
    for (int f = 0; f < 3; ++f) {
        std::vector<double> reals; std::vector<i64> wholes;
        if (argc == 4) {
            std::ifstream in(argv[f + 1]);
            if (!in) { std::fprintf(stderr, "cannot read %s\n", argv[f + 1]); return 2; }
            std::string line;
            while (std::getline(in, line)) {
                if (const auto c = line.find("//"); c != std::string::npos) line.erase(c);
                for (std::size_t i = 0; i < line.size();) {
                    const auto digit = [&](std::size_t k) { return k < line.size() && line[k] >= '0' && line[k] <= '9'; };
                    if (!digit(i) || (i > 0 && (std::isalnum(static_cast<unsigned char>(line[i - 1])) || line[i - 1] == '_'))) { ++i; continue; }
                    const std::size_t from = i > 0 && line[i - 1] == '-' ? i - 1 : i;
                    const char *b = line.data() + from, *e = line.data() + line.size();
                    double d; i64 w;
                    const auto end = std::from_chars(b, e, d).ptr;
                    reals.push_back(d);
                    if (const auto r = std::from_chars(b, e, w); r.ec == std::errc{} && r.ptr == end) wholes.push_back(w);
                    i = static_cast<std::size_t>(end - line.data());
                }
            }
        }
        for (const auto& v : values[f]) {
            ++total;
            if (argc == 1) {
                if (v.integer) std::printf("%d %s = %lld\n", f, v.name.c_str(), static_cast<long long>(v.whole));
                else std::printf("%d %s = %.17g\n", f, v.name.c_str(), v.number);
                continue;
            }
            bool found = false;
            if (v.integer) for (const i64 w : wholes) found |= w == v.whole;
            else for (const double d : reals)
                found |= std::fabs(d - v.number) <= (v.absolute > 0 ? v.absolute : 1e-13 * std::fabs(v.number));
            if (!found) {
                ++missing;
                std::printf("MISSING in %s: %s = %lld %.17g\n", argv[f + 1], v.name.c_str(), static_cast<long long>(v.whole), v.number);
            }
        }
    }
    if (argc == 4) std::printf("%s values=%d missing=%d\n",
        missing ? "RANDOM_SAMPLERS_REFERENCE_FAIL" : "RANDOM_SAMPLERS_REFERENCE_PASS", total, missing);
    return missing ? 1 : 0;
}
