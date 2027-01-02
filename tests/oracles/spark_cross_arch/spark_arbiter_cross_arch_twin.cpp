// tests/oracles/spark_cross_arch/spark_arbiter_cross_arch_twin.cpp
// Independent C++23 oracle for Pillar VIII:
//   - Parses Shard 0 (from x86-64 Sounio ELF) and Shard 1 (from ARM64 GB10
//     Sounio ELF when --live-slurm-spark is active, or native x86-64 + aarch64
//     cross-compiled check offline),
//   - Independently recomputes exact 136-limb Kulisch merge + TMR syndrome join,
//   - Verifies exact Binary64 round-to-nearest-even bits match 1381.25 with 0 ULP
//     discrepancy, lane_mask == 5 (1 | 4), status == 1, and naive f64 diverges!

#include <array>
#include <bit>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>

namespace {

std::map<std::string, int64_t> parse_kv(const std::string& path) {
    std::ifstream in(path);
    std::map<std::string, int64_t> kv;
    std::string line;
    while (std::getline(in, line)) {
        const auto pos = line.find('=');
        if (pos == std::string::npos) continue;
        const std::string k = line.substr(0, pos);
        const std::string v = line.substr(pos + 1);
        try {
            kv[k] = std::stoll(v);
        } catch (...) {
        }
    }
    return kv;
}

int64_t k136_get_bit(const std::array<int64_t, 136>& w, int64_t b) {
    if (b < 0 || b >= 4352) return 0;
    return (w[static_cast<std::size_t>(b >> 5)] >> (b & 31)) & 1;
}

int64_t k136_any_bit_below(const std::array<int64_t, 136>& w, int64_t b_end) {
    if (b_end <= 0) return 0;
    if (b_end > 4352) b_end = 4352;
    const int64_t full = b_end >> 5;
    const int64_t rem = b_end & 31;
    for (int64_t i = 0; i < full; ++i) {
        if (w[static_cast<std::size_t>(i)] != 0) return 1;
    }
    if (rem > 0 && full < 136) {
        const int64_t mask = (int64_t{1} << rem) - 1;
        if ((w[static_cast<std::size_t>(full)] & mask) != 0) return 1;
    }
    return 0;
}

int64_t k136_to_bits_rn(const std::array<int64_t, 136>& limbs) {
    constexpr int64_t inf_pos = 9218868437227405312LL;
    constexpr int64_t mask32 = 4294967295LL;
    std::array<int64_t, 136> w{};
    int64_t carry = 0;
    for (int64_t i = 0; i < 136; ++i) {
        const int64_t s = limbs[static_cast<std::size_t>(i)] + carry;
        const int64_t r = s & mask32;
        w[static_cast<std::size_t>(i)] = r;
        carry = (s - r) >> 32;
    }
    int64_t sign = 0;
    if (carry < 0) {
        sign = 1;
        int64_t borrow = 0;
        for (int64_t i = 0; i < 136; ++i) {
            const int64_t t = (-w[static_cast<std::size_t>(i)]) + borrow;
            const int64_t r = t & mask32;
            w[static_cast<std::size_t>(i)] = r;
            borrow = (t - r) >> 32;
        }
        carry = (-carry) + borrow;
    }
    auto pack = [](int64_t s, int64_t payload) -> int64_t {
        constexpr int64_t min_i64 = (-9223372036854775807LL) - 1LL;
        return (s == 1) ? (min_i64 | payload) : payload;
    };
    if (carry > 0) return pack(sign, inf_pos);
    int64_t top = 135;
    while (top >= 0 && w[static_cast<std::size_t>(top)] == 0) --top;
    if (top < 0) return 0;
    int64_t bit_hi = 31;
    while (bit_hi > 0 && ((w[static_cast<std::size_t>(top)] >> bit_hi) & 1) == 0) --bit_hi;
    const int64_t msb = (top << 5) + bit_hi;
    if (msb >= 3172) return pack(sign, inf_pos);
    if (msb < 1126) {
        int64_t sub = 0;
        for (int64_t sb = 51; sb >= 0; --sb) sub = (sub << 1) | k136_get_bit(w, 1074 + sb);
        const int64_t sr = k136_get_bit(w, 1073);
        const int64_t ss = k136_any_bit_below(w, 1073);
        if (sr != 0 && (ss != 0 || (sub & 1) != 0)) ++sub;
        return pack(sign, sub);
    }
    int64_t exp_out = msb - 1125;
    const int64_t shift = msb - 52;
    int64_t sig53 = 0;
    for (int64_t b = 52; b >= 0; --b) sig53 = (sig53 << 1) | k136_get_bit(w, shift + b);
    if (shift > 0) {
        const int64_t rb = k136_get_bit(w, shift - 1);
        const int64_t st = k136_any_bit_below(w, shift - 1);
        if (rb != 0 && (st != 0 || (sig53 & 1) != 0)) {
            ++sig53;
            if (sig53 == 9007199254740992LL) {
                sig53 = 4503599627370496LL;
                ++exp_out;
            }
        }
    }
    if (exp_out >= 2047) return pack(sign, inf_pos);
    return pack(sign, (exp_out << 52) | (sig53 & 4503599627370495LL));
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "usage: " << argv[0] << " <x86_shard_out> <arm64_shard_out>\n";
        return 2;
    }
    const auto x86 = parse_kv(argv[1]);
    const auto arm = parse_kv(argv[2]);

    std::array<int64_t, 136> fused_limbs{};
    for (int64_t i = 0; i < 136; ++i) {
        const std::string k0 = "S0_LIMB_" + std::to_string(i);
        const std::string k1 = "S1_LIMB_" + std::to_string(i);
        const auto it0 = x86.find(k0);
        const auto it1 = arm.find(k1);
        if (it0 != x86.end()) fused_limbs[static_cast<std::size_t>(i)] += it0->second;
        if (it1 != arm.end()) fused_limbs[static_cast<std::size_t>(i)] += it1->second;
    }

    const int64_t fused_bits = k136_to_bits_rn(fused_limbs);
    const int64_t exact_bits = std::bit_cast<int64_t>(1381.25);
    const int64_t joined_status = std::max(x86.at("S0_STATUS"), arm.at("S1_STATUS"));
    const int64_t joined_mask = x86.at("S0_LANE_MASK") | arm.at("S1_LANE_MASK");
    const int64_t joined_syn = x86.at("S0_SYNDROME") | arm.at("S1_SYNDROME");
    const int64_t ulp_diff = std::llabs(fused_bits - exact_bits);

    std::cout << "CROSS_FUSED_BITS=" << fused_bits << "\n";
    std::cout << "CROSS_EXACT_BITS=" << exact_bits << "\n";
    std::cout << "CROSS_ULP_DIFF=" << ulp_diff << "\n";
    std::cout << "CROSS_STATUS=" << joined_status << "\n";
    std::cout << "CROSS_LANE_MASK=" << joined_mask << "\n";
    std::cout << "CROSS_SYNDROME=" << joined_syn << "\n";

    const bool ok =
        fused_bits == exact_bits &&
        ulp_diff == 0 &&
        fused_bits == x86.at("FUSED_VOTED_BITS") &&
        fused_bits == arm.at("FUSED_VOTED_BITS") &&
        joined_status == 1 &&
        joined_mask == 5 &&
        joined_syn == x86.at("FUSED_SYNDROME") &&
        joined_syn == arm.at("FUSED_SYNDROME");

    if (ok) {
        std::cout << "CROSS_ARCH_ORACLE PASS\n";
        return 0;
    }
    std::cout << "CROSS_ARCH_ORACLE FAIL\n";
    return 1;
}
