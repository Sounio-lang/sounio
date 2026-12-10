// C++23 exhaustive twin for Det.Binary32.Exp.expF32.
// Compile with -ffp-contract=off and without -ffast-math.

#include <array>
#include <algorithm>
#include <atomic>
#include <bit>
#include <condition_variable>
#include <cfenv>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("fp-contract=off")
#endif

namespace {

constexpr std::uint32_t kCanonNaN = 0x7fc00000u;
constexpr std::uint32_t kLo = 0xc2aeac50u;
constexpr std::uint32_t kHi = 0x42b17218u;
constexpr std::uint32_t kBias = 0x4b400000u;
constexpr std::uint64_t kTotal = 1ull << 32;
constexpr std::uint64_t kBlockSize = 1ull << 16;

struct Eval {
    std::uint32_t bits;
    bool flushed_subnormal;
    bool preflush_subnormal = false;
    bool main_path = false;
};

std::uint32_t bits_from_float(float x) {
    return std::bit_cast<std::uint32_t>(x);
}

float float_from_bits(std::uint32_t x) {
    return std::bit_cast<float>(x);
}

bool is_nan_bits(std::uint32_t x) {
    return (x & 0x7f800000u) == 0x7f800000u && (x & 0x007fffffu) != 0;
}

bool is_subnormal_bits(std::uint32_t x) {
    return (x & 0x7f800000u) == 0 && (x & 0x007fffffu) != 0;
}

std::uint32_t daz_bits(std::uint32_t x) {
    return is_subnormal_bits(x) ? (x & 0x80000000u) : x;
}

Eval normalize_result(std::uint32_t x) {
    if (is_nan_bits(x)) return {kCanonNaN, false};
    if (is_subnormal_bits(x)) return {x & 0x80000000u, true};
    return {x, false};
}

std::uint32_t raw_mul_bits(std::uint32_t a, std::uint32_t b) {
    const volatile float fa = float_from_bits(daz_bits(a));
    const volatile float fb = float_from_bits(daz_bits(b));
    const float r = fa * fb;
    return bits_from_float(r);
}

Eval det_fma(std::uint32_t a, std::uint32_t b, std::uint32_t c) {
    const float fa = float_from_bits(daz_bits(a));
    const float fb = float_from_bits(daz_bits(b));
    const float fc = float_from_bits(daz_bits(c));
    const float r = std::fma(fa, fb, fc);
    return normalize_result(bits_from_float(r));
}

Eval det_sub(std::uint32_t a, std::uint32_t b) {
    const volatile float fa = float_from_bits(daz_bits(a));
    const volatile float fb = float_from_bits(daz_bits(b));
    const float r = fa - fb;
    return normalize_result(bits_from_float(r));
}

Eval det_mul(std::uint32_t a, std::uint32_t b) {
    return normalize_result(raw_mul_bits(a, b));
}

std::int64_t arithmetic_shift_right1(std::int64_t k) {
    // Floor division by two is the specified arithmetic right shift for k<0.
    return k >= 0 ? k / 2 : -((-k + 1) / 2);
}

std::uint32_t scale_bits(std::int64_t k) {
    const std::int64_t exponent = k + 127;
    return static_cast<std::uint32_t>(exponent * 8388608ll);
}

std::uint32_t exp_formula(std::uint32_t x, bool canonical_nan) {
    if (is_nan_bits(x)) return canonical_nan ? kCanonNaN : x;

    const float fx = float_from_bits(daz_bits(x));
    if (fx <= float_from_bits(kLo)) return 0x00000000u;
    if (fx >= float_from_bits(kHi)) return 0x7f800000u;

    const std::uint32_t t = det_fma(x, 0x3fb8aa3bu, kBias).bits;
    const std::int64_t k = static_cast<std::int64_t>(t) - 0x4b400000ll;
    const std::uint32_t kf = det_sub(t, kBias).bits;
    const std::uint32_t r0 = det_fma(kf, 0xbf317200u, x).bits;
    const std::uint32_t r = det_fma(kf, 0xb5bfbe8eu, r0).bits;
    const std::uint32_t p0 = det_fma(0x3ab6da02u, r, 0x3c091d98u).bits;
    const std::uint32_t p1 = det_fma(p0, r, 0x3d2aaa2fu).bits;
    const std::uint32_t p2 = det_fma(p1, r, 0x3e2aaa48u).bits;
    const std::uint32_t p3 = det_fma(p2, r, 0x3f000000u).bits;
    const std::uint32_t p4 = det_fma(p3, r, 0x3f800000u).bits;
    const std::uint32_t p = det_fma(p4, r, 0x3f800000u).bits;
    const std::int64_t k1 = arithmetic_shift_right1(k);
    const std::int64_t k2 = k - k1;
    const std::uint32_t s1 = scale_bits(k1);
    const std::uint32_t s2 = scale_bits(k2);
    const std::uint32_t scaled = det_mul(p, s1).bits;
    return det_mul(scaled, s2).bits;
}

bool is_main_path(std::uint32_t x) {
    if (is_nan_bits(x)) return false;
    const float fx = float_from_bits(daz_bits(x));
    return !(fx <= float_from_bits(kLo)) && !(fx >= float_from_bits(kHi));
}

Eval exp_eval(std::uint32_t x) {
    if (is_nan_bits(x)) return {kCanonNaN, false, false, false};

    const float fx = float_from_bits(daz_bits(x));
    if (fx <= float_from_bits(kLo)) return {0x00000000u, false, false, false};
    if (fx >= float_from_bits(kHi)) return {0x7f800000u, false, false, false};

    const std::uint32_t t = det_fma(x, 0x3fb8aa3bu, kBias).bits;
    const std::int64_t k = static_cast<std::int64_t>(t) - 0x4b400000ll;
    const std::uint32_t kf = det_sub(t, kBias).bits;
    const std::uint32_t r0 = det_fma(kf, 0xbf317200u, x).bits;
    const std::uint32_t r = det_fma(kf, 0xb5bfbe8eu, r0).bits;
    const std::uint32_t p0 = det_fma(0x3ab6da02u, r, 0x3c091d98u).bits;
    const std::uint32_t p1 = det_fma(p0, r, 0x3d2aaa2fu).bits;
    const std::uint32_t p2 = det_fma(p1, r, 0x3e2aaa48u).bits;
    const std::uint32_t p3 = det_fma(p2, r, 0x3f000000u).bits;
    const std::uint32_t p4 = det_fma(p3, r, 0x3f800000u).bits;
    const std::uint32_t p = det_fma(p4, r, 0x3f800000u).bits;
    const std::int64_t k1 = arithmetic_shift_right1(k);
    const std::int64_t k2 = k - k1;
    const std::uint32_t s1 = scale_bits(k1);
    const std::uint32_t s2 = scale_bits(k2);
    const Eval scaled = det_mul(p, s1);
    const std::uint32_t preflush = raw_mul_bits(scaled.bits, s2);
    const Eval final = normalize_result(preflush);
    return {final.bits, final.flushed_subnormal, is_subnormal_bits(preflush), true};
}

std::string hex8(std::uint32_t x) {
    std::ostringstream os;
    os << std::hex << std::setfill('0') << std::setw(8) << std::nouppercase << x;
    return os.str();
}

std::vector<std::uint32_t> edge_inputs() {
    return {
        0x00000000u, 0x80000000u, 0x00000001u, 0x80000001u,
        0x007fffffu, 0x807fffffu, 0x00800000u, 0x80800000u,
        0xc2aeac4fu, 0xc2aeac50u, 0xc2aeac51u,
        0x42b17217u, 0x42b17218u, 0x42b17219u,
        0x7f7fffffu, 0xff7fffffu, 0x7f800000u, 0xff800000u,
        0x7fc00000u, 0x7fc00001u, 0x7fffffffu, 0xffc00000u, 0xffffffffu
    };
}

std::uint32_t lcg(std::uint32_t s) {
    return s * 1664525u + 1013904223u;
}

void print_sample() {
    for (const auto x : edge_inputs()) {
        std::cout << hex8(x) << ' ' << hex8(exp_formula(x, true)) << '\n';
    }
    std::uint32_t s = 0x12345678u;
    for (std::uint32_t i = 0; i < 1000000u; ++i) {
        s = lcg(s);
        std::cout << hex8(s) << ' ' << hex8(exp_formula(s, true)) << '\n';
    }
}

struct Counts {
    std::uint64_t nan_outputs = 0;
    std::uint64_t positive_infinity = 0;
    std::uint64_t zeros = 0;
    std::uint64_t flushed_subnormals = 0;
    std::uint64_t raw_msl_diff = 0;
    std::uint64_t raw_msl_nan_inputs = 0;
    std::uint64_t preflush_subnormals = 0;
    std::uint64_t negative_outputs = 0;
    std::uint64_t main_path_inputs = 0;
    std::uint64_t preflush_min_x = kTotal;
    std::uint64_t preflush_max_x = 0;

    Counts& operator+=(const Counts& other) {
        nan_outputs += other.nan_outputs;
        positive_infinity += other.positive_infinity;
        zeros += other.zeros;
        flushed_subnormals += other.flushed_subnormals;
        raw_msl_diff += other.raw_msl_diff;
        raw_msl_nan_inputs += other.raw_msl_nan_inputs;
        preflush_subnormals += other.preflush_subnormals;
        negative_outputs += other.negative_outputs;
        main_path_inputs += other.main_path_inputs;
        preflush_min_x = std::min(preflush_min_x, other.preflush_min_x);
        preflush_max_x = std::max(preflush_max_x, other.preflush_max_x);
        return *this;
    }
};

class Sha256 {
public:
    Sha256() : bit_count_(0), buffered_(0) {
        state_ = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                  0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    }

    void update(const std::uint8_t* data, std::size_t size) {
        bit_count_ += static_cast<std::uint64_t>(size) * 8;
        while (size != 0) {
            const std::size_t take = std::min(size, buffer_.size() - buffered_);
            std::memcpy(buffer_.data() + buffered_, data, take);
            buffered_ += take;
            data += take;
            size -= take;
            if (buffered_ == buffer_.size()) {
                transform(buffer_.data());
                buffered_ = 0;
            }
        }
    }

    std::string final_hex() const {
        Sha256 copy = *this;
        std::uint8_t one = 0x80;
        copy.update(&one, 1);
        std::uint8_t zero = 0;
        while (copy.buffered_ != 56) copy.update(&zero, 1);
        std::array<std::uint8_t, 8> length{};
        const std::uint64_t bits = bit_count_;
        for (int i = 0; i < 8; ++i) length[7 - i] = static_cast<std::uint8_t>(bits >> (i * 8));
        copy.update(length.data(), length.size());

        std::ostringstream os;
        os << std::hex << std::setfill('0');
        for (const auto word : copy.state_) os << std::setw(8) << word;
        return os.str();
    }

private:
    static constexpr std::array<std::uint32_t, 64> k = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
        0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
        0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
        0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
        0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
        0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
        0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
        0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
        0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};

    static std::uint32_t rotr(std::uint32_t x, unsigned n) {
        return (x >> n) | (x << (32 - n));
    }

    void transform(const std::uint8_t* block) {
        std::array<std::uint32_t, 64> w{};
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<std::uint32_t>(block[4 * i]) << 24) |
                   (static_cast<std::uint32_t>(block[4 * i + 1]) << 16) |
                   (static_cast<std::uint32_t>(block[4 * i + 2]) << 8) |
                   static_cast<std::uint32_t>(block[4 * i + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const auto s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const auto s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        auto a = state_[0];
        auto b = state_[1];
        auto c = state_[2];
        auto d = state_[3];
        auto e = state_[4];
        auto f = state_[5];
        auto g = state_[6];
        auto h = state_[7];
        for (int i = 0; i < 64; ++i) {
            const auto S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const auto ch = (e & f) ^ (~e & g);
            const auto temp1 = h + S1 + ch + k[i] + w[i];
            const auto S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const auto maj = (a & b) ^ (a & c) ^ (b & c);
            const auto temp2 = S0 + maj;
            h = g;
            g = f;
            f = e;
            e = d + temp1;
            d = c;
            c = b;
            b = a;
            a = temp1 + temp2;
        }
        state_[0] += a;
        state_[1] += b;
        state_[2] += c;
        state_[3] += d;
        state_[4] += e;
        state_[5] += f;
        state_[6] += g;
        state_[7] += h;
    }

    std::array<std::uint32_t, 8> state_{};
    std::uint64_t bit_count_;
    std::array<std::uint8_t, 64> buffer_{};
    std::size_t buffered_;
};

struct BlockResult {
    std::vector<std::uint32_t> output;
    Counts counts;
};

void run_exhaustive(unsigned requested_threads, const std::string& output_path) {
    const unsigned hardware = std::thread::hardware_concurrency();
    const unsigned threads = requested_threads == 0 ? (hardware == 0 ? 1 : hardware) : requested_threads;
    const std::uint64_t block_count = (kTotal + kBlockSize - 1) / kBlockSize;
    std::vector<std::unique_ptr<BlockResult>> ready(block_count);
    std::mutex mutex;
    std::condition_variable producer_cv;
    std::condition_variable consumer_cv;
    std::atomic<std::uint64_t> next_block{0};
    std::uint64_t ready_count = 0;
    const std::uint64_t max_ready = static_cast<std::uint64_t>(threads) * 2 + 2;

    auto worker = [&] {
        for (;;) {
            const std::uint64_t block = next_block.fetch_add(1);
            if (block >= block_count) return;
            const std::uint64_t start = block * kBlockSize;
            const std::uint64_t count = std::min(kBlockSize, kTotal - start);
            auto result = std::make_unique<BlockResult>();
            result->output.reserve(static_cast<std::size_t>(count));
            for (std::uint64_t i = 0; i < count; ++i) {
                const auto x = static_cast<std::uint32_t>(start + i);
                const auto det = exp_eval(x);
                const auto raw = exp_formula(x, false);
                result->output.push_back(det.bits);
                result->counts.nan_outputs += is_nan_bits(det.bits) ? 1 : 0;
                result->counts.positive_infinity += det.bits == 0x7f800000u ? 1 : 0;
                result->counts.zeros += (det.bits & 0x7fffffffu) == 0 ? 1 : 0;
                result->counts.flushed_subnormals += det.flushed_subnormal ? 1 : 0;
                result->counts.raw_msl_diff += det.bits != raw ? 1 : 0;
                result->counts.raw_msl_nan_inputs += is_nan_bits(x) ? 1 : 0;
                result->counts.preflush_subnormals += det.preflush_subnormal ? 1 : 0;
                result->counts.negative_outputs += (det.bits & 0x80000000u) != 0 ? 1 : 0;
                result->counts.main_path_inputs += det.main_path ? 1 : 0;
                if (det.preflush_subnormal) {
                    result->counts.preflush_min_x = std::min(result->counts.preflush_min_x,
                                                              static_cast<std::uint64_t>(x));
                    result->counts.preflush_max_x = std::max(result->counts.preflush_max_x,
                                                              static_cast<std::uint64_t>(x));
                }
            }
            std::unique_lock lock(mutex);
            producer_cv.wait(lock, [&] { return ready_count < max_ready; });
            ready[block] = std::move(result);
            ++ready_count;
            lock.unlock();
            consumer_cv.notify_all();
        }
    };

    std::vector<std::thread> workers;
    workers.reserve(threads);
    for (unsigned i = 0; i < threads; ++i) workers.emplace_back(worker);

    std::ofstream output(output_path, std::ios::binary | std::ios::trunc);
    if (!output) throw std::runtime_error("cannot open output stream: " + output_path);
    Sha256 sha;
    Counts total;
    std::uint64_t monotonic_decreases = 0;
    std::uint32_t previous = 0;
    bool have_previous = false;
    std::uint64_t input_index = 0;
    for (std::uint64_t block = 0; block < block_count; ++block) {
        std::unique_lock lock(mutex);
        consumer_cv.wait(lock, [&] { return ready[block] != nullptr; });
        auto result = std::move(ready[block]);
        --ready_count;
        lock.unlock();
        producer_cv.notify_all();
        total += result->counts;
        for (const auto word : result->output) {
            const std::uint8_t bytes[4] = {
                static_cast<std::uint8_t>(word),
                static_cast<std::uint8_t>(word >> 8),
                static_cast<std::uint8_t>(word >> 16),
                static_cast<std::uint8_t>(word >> 24)};
            sha.update(bytes, sizeof(bytes));
            output.write(reinterpret_cast<const char*>(bytes), sizeof(bytes));
            if (!output) throw std::runtime_error("write failed for output stream");
            if (have_previous) {
                const auto x = static_cast<std::uint32_t>(input_index);
                if (x < 0x80000000u && x != 0u && is_main_path(x - 1u) && is_main_path(x) &&
                    word < previous) {
                    ++monotonic_decreases;
                }
                if (x > 0x80000000u && is_main_path(x - 1u) && is_main_path(x) &&
                    previous < word) {
                    ++monotonic_decreases;
                }
            }
            previous = word;
            have_previous = true;
            ++input_index;
        }
    }
    output.close();
    for (auto& worker_thread : workers) worker_thread.join();

    std::cout << "DET_EXP_TWIN_RECEIPT\n"
              << "inputs=" << kTotal << "\n"
              << "threads=" << threads << "\n"
              << "block_size=" << kBlockSize << "\n"
              << "sha256=" << sha.final_hex() << "\n"
              << "nan_outputs=" << total.nan_outputs << "\n"
              << "positive_infinity=" << total.positive_infinity << "\n"
              << "zeros=" << total.zeros << "\n"
              << "flushed_subnormals=" << total.flushed_subnormals << "\n"
              << "preflush_subnormals=" << total.preflush_subnormals << "\n"
              << "preflush_subnormal_x_range=";
    if (total.preflush_subnormals == 0) {
        std::cout << "none\n";
    } else {
        std::cout << hex8(static_cast<std::uint32_t>(total.preflush_min_x)) << "-"
                  << hex8(static_cast<std::uint32_t>(total.preflush_max_x)) << "\n";
    }
    std::cout << "negative_outputs=" << total.negative_outputs << "\n"
              << "main_path_inputs=" << total.main_path_inputs << "\n"
              << "monotonic_decreases=" << monotonic_decreases << "\n"
              << "raw_msl_diff=" << total.raw_msl_diff << "\n"
              << "raw_msl_nan_inputs=" << total.raw_msl_nan_inputs << "\n"
              << "raw_msl_diffs_only_on_nan_inputs="
              << (total.raw_msl_diff <= total.raw_msl_nan_inputs ? "true" : "false") << "\n";
}

void run_post_pass(const std::string& input_path) {
    std::ifstream input(input_path, std::ios::binary);
    if (!input) throw std::runtime_error("cannot open output stream: " + input_path);
    Sha256 sha;
    std::uint64_t count = 0;
    std::uint64_t nan_inputs = 0;
    std::uint64_t nan_to_canonical = 0;
    std::uint64_t zeros_to_one = 0;
    std::uint64_t subnormal_to_one = 0;
    std::uint64_t positive_infinity_inputs = 0;
    std::uint64_t negative_infinity_to_zero = 0;
    std::uint64_t negative_outputs = 0;
    std::uint64_t main_path_inputs = 0;
    std::uint64_t monotonic_decreases = 0;
    std::uint32_t previous = 0;
    bool have_previous = false;
    for (;;) {
        std::uint8_t bytes[4]{};
        input.read(reinterpret_cast<char*>(bytes), sizeof(bytes));
        const auto got = input.gcount();
        if (got == 0) break;
        if (got != 4) throw std::runtime_error("truncated output stream");
        sha.update(bytes, sizeof(bytes));
        const std::uint32_t word = static_cast<std::uint32_t>(bytes[0]) |
                                   (static_cast<std::uint32_t>(bytes[1]) << 8) |
                                   (static_cast<std::uint32_t>(bytes[2]) << 16) |
                                   (static_cast<std::uint32_t>(bytes[3]) << 24);
        const auto x = static_cast<std::uint32_t>(count);
        if (is_nan_bits(x)) {
            ++nan_inputs;
            if (word == kCanonNaN) ++nan_to_canonical;
        }
        if (x == 0x00000000u || x == 0x80000000u) {
            if (word == 0x3f800000u) ++zeros_to_one;
        }
        if (is_subnormal_bits(x)) {
            if (word == 0x3f800000u) ++subnormal_to_one;
        }
        if (x == 0x7f800000u && word == 0x7f800000u) ++positive_infinity_inputs;
        if (x == 0xff800000u && word == 0x00000000u) ++negative_infinity_to_zero;
        if ((word & 0x80000000u) != 0) ++negative_outputs;
        if (is_main_path(x)) ++main_path_inputs;
        if (x == kLo - 1u) std::cout << "low_neighbor_output=" << hex8(word) << "\n";
        if (x == kHi - 1u) std::cout << "high_neighbor_output=" << hex8(word) << "\n";
        if (have_previous) {
            if (x < 0x80000000u && x != 0u && is_main_path(x - 1u) && is_main_path(x) &&
                word < previous) {
                ++monotonic_decreases;
            }
            if (x > 0x80000000u && is_main_path(x - 1u) && is_main_path(x) &&
                previous < word) {
                ++monotonic_decreases;
            }
        }
        previous = word;
        have_previous = true;
        ++count;
    }
    if (count != kTotal) throw std::runtime_error("post-pass input count mismatch");
    std::cout << "DET_EXP_EDGE_POSTPASS\n"
              << "inputs=" << count << "\n"
              << "sha256=" << sha.final_hex() << "\n"
              << "nan_inputs=" << nan_inputs << "\n"
              << "nan_to_canonical=" << nan_to_canonical << "\n"
              << "zeros_to_one=" << zeros_to_one << "\n"
              << "subnormal_to_one=" << subnormal_to_one << "\n"
              << "positive_infinity_inputs=" << positive_infinity_inputs << "\n"
              << "negative_infinity_to_zero=" << negative_infinity_to_zero << "\n"
              << "negative_outputs=" << negative_outputs << "\n"
              << "main_path_inputs=" << main_path_inputs << "\n"
              << "monotonic_decreases=" << monotonic_decreases << "\n";
}

void run_range(std::uint32_t first, std::uint32_t last) {
    if (first > last) throw std::runtime_error("range start is greater than range end");
    std::uint64_t preflush_subnormals = 0;
    std::uint32_t min_x = last;
    std::uint32_t max_x = first;
    for (std::uint64_t i = first; i <= last; ++i) {
        const auto x = static_cast<std::uint32_t>(i);
        const auto eval = exp_eval(x);
        if (eval.preflush_subnormal) {
            ++preflush_subnormals;
            min_x = std::min(min_x, x);
            max_x = std::max(max_x, x);
        }
    }
    std::cout << "DET_EXP_RANGE\n"
              << "first=" << hex8(first) << "\n"
              << "last=" << hex8(last) << "\n"
              << "preflush_subnormals=" << preflush_subnormals << "\n";
    if (preflush_subnormals == 0) {
        std::cout << "preflush_subnormal_x_range=none\n";
    } else {
        std::cout << "preflush_subnormal_x_range=" << hex8(min_x) << "-"
                  << hex8(max_x) << "\n";
    }
}

} // namespace

int main(int argc, char** argv) {
    if (std::fesetround(FE_TONEAREST) != 0) {
        std::cerr << "cannot set FE_TONEAREST\n";
        return 3;
    }
    if (argc >= 2 && std::string(argv[1]) == "--sample") {
        print_sample();
        return 0;
    }
    if (argc == 3 && std::string(argv[1]) == "--post-pass") {
        run_post_pass(argv[2]);
        return 0;
    }
    if (argc == 4 && std::string(argv[1]) == "--range") {
        const auto first = static_cast<std::uint32_t>(std::stoul(argv[2], nullptr, 16));
        const auto last = static_cast<std::uint32_t>(std::stoul(argv[3], nullptr, 16));
        run_range(first, last);
        return 0;
    }
    unsigned threads = 0;
    std::string output_path = "det_exp_outputs.bin";
    if (argc == 3 && std::string(argv[1]) == "--threads") {
        threads = static_cast<unsigned>(std::stoul(argv[2]));
    } else if (argc == 5 && std::string(argv[1]) == "--threads" && std::string(argv[3]) == "--output") {
        threads = static_cast<unsigned>(std::stoul(argv[2]));
        output_path = argv[4];
    } else if (argc == 3 && std::string(argv[1]) == "--output") {
        output_path = argv[2];
    } else if (argc != 1) {
        std::cerr << "usage: exp_twin [--threads N] [--output PATH] | [--sample] | [--post-pass PATH] | [--range HEX HEX]\n";
        return 2;
    }
    run_exhaustive(threads, output_path);
    return 0;
}
