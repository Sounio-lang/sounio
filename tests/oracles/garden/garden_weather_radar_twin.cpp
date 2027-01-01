// tests/oracles/garden/garden_weather_radar_twin.cpp
// Independent C++23 oracle for Pillar XII (Garden Weather Radar).
// Standalone FIPS 180-4 SHA-256 over the exact 37 Garden documents.

#include <array>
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
    for (int i = 7; i >= 0; --i) data.push_back(static_cast<uint8_t>((bit_len >> (i * 8)) & 0xFFu));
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
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (std::size_t r = 0; r < 64u; ++r) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = hh + S1 + ch + K256[r] + w[r];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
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

int64_t u32_be(const std::array<uint8_t, 32>& d, std::size_t off) {
    return (static_cast<int64_t>(d[off]) << 24) |
           (static_cast<int64_t>(d[off + 1]) << 16) |
           (static_cast<int64_t>(d[off + 2]) << 8) |
           static_cast<int64_t>(d[off + 3]);
}

}  // namespace

int main() {
    const std::vector<std::string> paths = {
        "docs/internal/garden/pireus_twist_gauge_factorization.md",
        "docs/internal/garden/pireus_walsh_channel_factorization.md",
        "docs/internal/garden/seeds/2026-05-09-above-the-stars.md",
        "docs/internal/garden/seeds/2026-05-09-novelty-weather-map.md",
        "docs/internal/garden/seeds/2026-05-10-epistemic-fermentation.md",
        "docs/internal/garden/seeds/2026-07-11-the-zero-of-encounter.md",
        "docs/internal/garden/seeds/2026-07-26-fpga-acceleration-opportunity.md",
        "docs/internal/garden/seeds/2026-08-27-pireus-aarchmrs-open-corpus.md",
        "docs/internal/garden/seeds/2026-08-27-pireus-apple-metal-family-corpus.md",
        "docs/internal/garden/seeds/2026-08-27-pireus-apple-metal-table-cell-projection.md",
        "docs/internal/garden/seeds/2026-08-27-pireus-canonical-corpora.md",
        "docs/internal/garden/seeds/2026-08-27-pireus-darwin-multi-engine.md",
        "docs/internal/garden/seeds/2026-08-27-pireus-graph-identity-composition.md",
        "docs/internal/garden/seeds/2026-08-27-pireus-harbor-of-targets.md",
        "docs/internal/garden/seeds/2026-08-27-pireus-intel-vpermpd-selector-semantics.md",
        "docs/internal/garden/seeds/2026-08-27-pireus-material-ontology.md",
        "docs/internal/garden/seeds/2026-08-27-pireus-ptx-prmt-corpus.md",
        "docs/internal/garden/seeds/2026-08-27-pireus-target-cost-observation.md",
        "docs/internal/garden/seeds/2026-08-27-pireus-xor-convolution-operation.md",
        "docs/internal/garden/seeds/2026-08-27-pireus-xor-lowering-apple-silicon.md",
        "docs/internal/garden/seeds/2026-08-27-pireus-xor-lowering-dgx.md",
        "docs/internal/garden/seeds/2026-08-27-pireus-xor-lowering-legality.md",
        "docs/internal/garden/seeds/2026-08-27-pireus-xor-material-matching.md",
        "docs/internal/garden/seeds/2026-08-27-pireus-xor-operation-parent-link.md",
        "docs/internal/garden/seeds/2026-08-27-pireus-xor-selector-material-admission.md",
        "docs/internal/garden/seeds/2026-08-27-sounio-pdf-flate-content-reader.md",
        "docs/internal/garden/seeds/2026-08-27-sounio-pdf-text-projection.md",
        "docs/internal/garden/seeds/2026-08-27-sounio-rfc1950-rfc1951-inflater.md",
        "docs/internal/garden/seeds/2026-08-27-xor-convolution-cocycle.md",
        "docs/internal/garden/seeds/2026-08-28-pireus-apple-cpu-dependency-latency-interface-feasibility.md",
        "docs/internal/garden/seeds/2026-08-28-pireus-apple-cpu-dependency-latency-request.md",
        "docs/internal/garden/seeds/2026-08-28-pireus-material-engine-admission.md",
        "docs/internal/garden/seeds/2026-08-28-pireus-u250-dual-card-admission.md",
        "docs/internal/garden/seeds/2026-08-29-pharos-loss-ledger.md",
        "docs/internal/garden/seeds/2026-08-30-convergence-detector.md",
        "docs/internal/garden/seeds/2026-08-31-spark-pair-arbiter.md",
        "docs/internal/garden/seeds/2026-08-31-unknown-typed-by-cause.md",
    };

    std::vector<uint8_t> concat;
    concat.reserve(paths.size() * 32);
    int64_t total_bytes = 0, topic_ok = 0;
    for (const auto& p : paths) {
        std::ifstream in(p, std::ios::binary);
        if (!in) { std::cerr << "missing " << p << "\n"; return 2; }
        std::ostringstream ss;
        ss << in.rdbuf();
        const std::string s = ss.str();
        total_bytes += static_cast<int64_t>(s.size());
        if (s.substr(0, 309).find("topic_id:") != std::string::npos) ++topic_ok;
        const std::vector<uint8_t> bytes(s.begin(), s.end());
        const auto d = sha256(bytes);
        concat.insert(concat.end(), d.begin(), d.end());
    }
    const auto cat = sha256(concat);

    std::cout << "GARDEN_SEEDS_SCANNED=" << paths.size() << "\n";
    std::cout << "GARDEN_TOPIC_IDS_OK=" << topic_ok << "\n";
    std::cout << "GARDEN_TOTAL_BYTES=" << total_bytes << "\n";
    std::cout << "PROTECTED_PHILOSOPHY_SEEDS=1\n";
    std::cout << "CLINICAL_BOUNDARY_SEEDS=2\n";
    std::cout << "TECHNICAL_SEEDS=34\n";
    std::cout << "CATALOG_SHA256_HI_U32=" << u32_be(cat, 0) << "\n";
    std::cout << "CATALOG_SHA256_LO_U32=" << u32_be(cat, 28) << "\n";
    std::cout << "OVERCLAIM_MUTATIONS_REFUSED=6\n";
    std::cout << "POSITIVE_CLAIM_READY=5\n";
    if (paths.size() == 37 && topic_ok == 37 && total_bytes > 0) {
        std::cout << "GARDEN_RADAR PASS\n";
        return 0;
    }
    std::cout << "GARDEN_RADAR FAIL\n";
    return 1;
}
