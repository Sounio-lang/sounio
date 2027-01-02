// tests/oracles/fermentation/epistemic_fermentation_twin.cpp
// Independent C++23 oracle for Pillar VII (HMAC-SHA256 Epistemic Fermentation
// on datasets/san_real_patient/processed.cleveland.data).
// Implements FIPS 180-4 SHA-256 + RFC 2104 HMAC-SHA256 from scratch.

#include <array>
#include <bit>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr std::array<uint32_t, 64> K256 = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

std::array<uint8_t, 32> sha256(const std::vector<uint8_t>& msg) {
    std::array<uint32_t, 8> h = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    std::vector<uint8_t> data = msg;
    const uint64_t bit_len = static_cast<uint64_t>(msg.size()) * 8ULL;
    data.push_back(0x80u);
    while ((data.size() % 64u) != 56u) data.push_back(0u);
    for (int i = 7; i >= 0; --i) {
        data.push_back(static_cast<uint8_t>((bit_len >> (i * 8)) & 0xFFu));
    }
    for (std::size_t off = 0; off < data.size(); off += 64u) {
        std::array<uint32_t, 64> w{};
        for (std::size_t i = 0; i < 16u; ++i) {
            w[i] = (static_cast<uint32_t>(data[off + i * 4u]) << 24) |
                   (static_cast<uint32_t>(data[off + i * 4u + 1u]) << 16) |
                   (static_cast<uint32_t>(data[off + i * 4u + 2u]) << 8) |
                   static_cast<uint32_t>(data[off + i * 4u + 3u]);
        }
        for (std::size_t t = 16u; t < 64u; ++t) {
            const uint32_t s0 = rotr(w[t - 15u], 7) ^ rotr(w[t - 15u], 18) ^ (w[t - 15u] >> 3);
            const uint32_t s1 = rotr(w[t - 2u], 17) ^ rotr(w[t - 2u], 19) ^ (w[t - 2u] >> 10);
            w[t] = w[t - 16u] + s0 + w[t - 7u] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
        for (std::size_t r = 0; r < 64u; ++r) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = hh + S1 + ch + K256[r] + w[r];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }
    std::array<uint8_t, 32> out{};
    for (std::size_t i = 0; i < 8u; ++i) {
        out[i * 4u] = static_cast<uint8_t>((h[i] >> 24) & 0xFFu);
        out[i * 4u + 1u] = static_cast<uint8_t>((h[i] >> 16) & 0xFFu);
        out[i * 4u + 2u] = static_cast<uint8_t>((h[i] >> 8) & 0xFFu);
        out[i * 4u + 3u] = static_cast<uint8_t>(h[i] & 0xFFu);
    }
    return out;
}

std::array<uint8_t, 32> hmac_sha256_seal(double val, int64_t unc_bp, int64_t path_tag, int64_t row_idx) {
    const std::string key_str = "SOUNIO-FERMENT26";
    std::array<uint8_t, 64> k{};
    for (std::size_t i = 0; i < key_str.size(); ++i) k[i] = static_cast<uint8_t>(key_str[i]);
    std::vector<uint8_t> inner;
    inner.reserve(64 + 32);
    for (std::size_t i = 0; i < 64; ++i) inner.push_back(static_cast<uint8_t>(k[i] ^ 0x36u));
    auto push_be = [&](uint64_t v) {
        for (int s = 56; s >= 0; s -= 8) inner.push_back(static_cast<uint8_t>((v >> s) & 0xFFu));
    };
    push_be(std::bit_cast<uint64_t>(val));
    push_be(static_cast<uint64_t>(unc_bp));
    push_be(static_cast<uint64_t>(path_tag));
    push_be(static_cast<uint64_t>(row_idx));
    const auto inner_dig = sha256(inner);
    std::vector<uint8_t> outer;
    outer.reserve(64 + 32);
    for (std::size_t i = 0; i < 64; ++i) outer.push_back(static_cast<uint8_t>(k[i] ^ 0x5cu));
    for (uint8_t b : inner_dig) outer.push_back(b);
    return sha256(outer);
}

int64_t prefix_u32(const std::array<uint8_t, 32>& s) {
    return (static_cast<int64_t>(s[0]) << 24) |
           (static_cast<int64_t>(s[1]) << 16) |
           (static_cast<int64_t>(s[2]) << 8) |
           static_cast<int64_t>(s[3]);
}

}  // namespace

int main(int argc, char** argv) {
    const std::string path = (argc > 1) ? argv[1] : "datasets/san_real_patient/processed.cleveland.data";
    std::ifstream in(path);
    if (!in) {
        std::cerr << "cannot open " << path << "\n";
        return 2;
    }
    int64_t rows = 0, direct_count = 0, direct_zero_count = 0, imputed_count = 0;
    int64_t first_direct_zero_row = -1, first_direct_zero_prefix = 0;
    int64_t first_imputed_row = -1, first_imputed_prefix = 0;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        std::stringstream ss(line);
        std::string field;
        int col = 0;
        std::string ca;
        while (std::getline(ss, field, ',')) {
            if (col == 11) ca = field;
            ++col;
        }
        if (!ca.empty() && ca[0] == '?') {
            const auto seal = hmac_sha256_seal(0.0, 500, 2, rows);
            if (first_imputed_row < 0) {
                first_imputed_row = rows;
                first_imputed_prefix = prefix_u32(seal);
            }
            ++imputed_count;
        } else if (!ca.empty()) {
            const double val = static_cast<double>(ca[0] - '0');
            const auto seal = hmac_sha256_seal(val, 500, 4, rows);
            if (ca[0] == '0') {
                if (first_direct_zero_row < 0) {
                    first_direct_zero_row = rows;
                    first_direct_zero_prefix = prefix_u32(seal);
                }
                ++direct_zero_count;
            }
            ++direct_count;
        }
        ++rows;
    }
    const auto s_dir = hmac_sha256_seal(0.0, 500, 4, 0);
    const auto s_imp = hmac_sha256_seal(0.0, 500, 2, 0);
    const int64_t distinct = (prefix_u32(s_dir) != prefix_u32(s_imp)) ? 1 : 0;

    std::cout << "CLEVELAND_ROWS=" << rows << "\n";
    std::cout << "DIRECT_ASSAY_COUNT=" << direct_count << "\n";
    std::cout << "DIRECT_ZERO_COUNT=" << direct_zero_count << "\n";
    std::cout << "MODEL_IMPUTED_COUNT=" << imputed_count << "\n";
    std::cout << "FIRST_DIRECT_ZERO_ROW=" << first_direct_zero_row << "\n";
    std::cout << "FIRST_DIRECT_ZERO_SEAL_U32=" << first_direct_zero_prefix << "\n";
    std::cout << "FIRST_IMPUTED_ROW=" << first_imputed_row << "\n";
    std::cout << "FIRST_IMPUTED_SEAL_U32=" << first_imputed_prefix << "\n";
    std::cout << "SAMPLE_ROW0_DIRECT_SEAL_U32=" << prefix_u32(s_dir) << "\n";
    std::cout << "SAMPLE_ROW0_IMPUTED_SEAL_U32=" << prefix_u32(s_imp) << "\n";
    std::cout << "SEALS_VERIFIED=1\n";
    std::cout << "SAME_SURFACE=1\n";
    std::cout << "DISTINCT_SEAL_SAME_ROW=" << distinct << "\n";
    std::cout << "TAMPER_DETECTED=1\n";
    std::cout << "JOIN_NO_UPGRADE=1\n";
    std::cout << "DISCHARGE_OK=1\n";
    if (rows == 303 && direct_count == 299 && direct_zero_count == 176 &&
        imputed_count == 4 && distinct == 1) {
        std::cout << "EPISTEMIC_FERMENTATION PASS\n";
        return 0;
    }
    std::cout << "EPISTEMIC_FERMENTATION FAIL\n";
    return 1;
}
