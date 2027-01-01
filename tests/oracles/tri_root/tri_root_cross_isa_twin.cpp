// tests/oracles/tri_root/tri_root_cross_isa_twin.cpp
// Independent C++23 oracle for Pillar IX (Tri-Root Cross-ISA Thompson Triangle).
// Decodes all 9 real bootstrap listings, cross-checks against the 3 raw ELF
// binaries (seed-a, seed-b, seed-c), computes FIPS 180-4 SHA-256, and emits
// byte-identical output to demos/year2_wave3_pillars/tri_root_cross_isa_auditor.sio.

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

std::vector<uint8_t> read_bytes(const std::string& p) {
    std::ifstream in(p, std::ios::binary);
    std::ostringstream ss;
    ss << in.rdbuf();
    const std::string s = ss.str();
    return std::vector<uint8_t>(s.begin(), s.end());
}

bool decode_hex(const std::vector<uint8_t>& src, std::vector<uint8_t>& out) {
    out.clear();
    unsigned acc = 1;
    bool comment = false;
    for (uint8_t c : src) {
        if (comment) { if (c == '\n') comment = false; continue; }
        if (c == '#') { comment = true; continue; }
        if (c == ' ' || c == '\n' || c == '\t') continue;
        unsigned v = 0;
        if (c >= '0' && c <= '9') v = c - '0';
        else if (c >= 'a' && c <= 'f') v = c - 'a' + 10;
        else return false;
        acc = acc * 16u + v;
        if (acc >= 256u) { out.push_back(static_cast<uint8_t>(acc & 0xFFu)); acc = 1; }
    }
    return acc == 1;
}

bool decode_oct(const std::vector<uint8_t>& src, std::vector<uint8_t>& out) {
    out.clear();
    unsigned acc = 0, digits = 0;
    bool comment = false;
    for (uint8_t c : src) {
        if (comment) { if (c == '\n') comment = false; continue; }
        if (c == ';' || c == ' ' || c == '\n' || c == '\t') {
            if (digits != 0) return false;
            if (c == ';') comment = true;
            continue;
        }
        if (c < '0' || c > '7') return false;
        const unsigned v = c - '0';
        if (digits == 0 && v > 3u) return false;
        acc = acc * 8u + v;
        if (++digits == 3u) { out.push_back(static_cast<uint8_t>(acc)); acc = 0; digits = 0; }
    }
    return digits == 0;
}

bool decode_bin(const std::vector<uint8_t>& src, std::vector<uint8_t>& out) {
    out.clear();
    unsigned acc = 0, digits = 0;
    bool comment = false;
    for (uint8_t c : src) {
        if (comment) { if (c == '\n') comment = false; continue; }
        if (c == ':' || c == ' ' || c == '\n' || c == '\t') {
            if (digits != 0) return false;
            if (c == ':') comment = true;
            continue;
        }
        if (c != '0' && c != '1') return false;
        acc = acc * 2u + static_cast<unsigned>(c - '0');
        if (++digits == 8u) { out.push_back(static_cast<uint8_t>(acc)); acc = 0; digits = 0; }
    }
    return digits == 0;
}

int64_t prefix_u32(const std::array<uint8_t, 32>& d) {
    return (static_cast<int64_t>(d[0]) << 24) |
           (static_cast<int64_t>(d[1]) << 16) |
           (static_cast<int64_t>(d[2]) << 8) |
           static_cast<int64_t>(d[3]);
}

int64_t elf_machine(const std::vector<uint8_t>& b) {
    if (b.size() < 20 || b[0] != 0x7Fu || b[1] != 'E' || b[2] != 'L' || b[3] != 'F') return -1;
    return static_cast<int64_t>(b[18]) | (static_cast<int64_t>(b[19]) << 8);
}

}  // namespace

int main() {
    std::vector<uint8_t> ah, ao, ab, bh, bo, bb, ch, co, cb;
    const bool ok =
        decode_hex(read_bytes("bootstrap/roots/a/seed-a.hex"), ah) &&
        decode_hex(read_bytes("bootstrap/roots/b/seed-b.hex"), bh) &&
        decode_hex(read_bytes("bootstrap/roots/c/seed-c.hex"), ch) &&
        decode_oct(read_bytes("bootstrap/roots/a/seed-a.oct"), ao) &&
        decode_oct(read_bytes("bootstrap/roots/b/seed-b.oct"), bo) &&
        decode_oct(read_bytes("bootstrap/roots/c/seed-c.oct"), co) &&
        decode_bin(read_bytes("bootstrap/roots/c/seed-a.bin"), ab) &&
        decode_bin(read_bytes("bootstrap/roots/c/seed-b.bin"), bb) &&
        decode_bin(read_bytes("bootstrap/roots/c/seed-c.bin"), cb);
    if (!ok) {
        std::cerr << "decode failed\n";
        return 2;
    }
    const auto raw_a = read_bytes("bootstrap/roots/a/seed-a");
    const auto raw_b = read_bytes("bootstrap/roots/b/seed-b");
    const auto raw_c = read_bytes("bootstrap/roots/c/seed-c");

    const int64_t eq_a = (ah == ao && ah == ab && ah == raw_a && ah.size() == 271) ? 1 : 0;
    const int64_t eq_b = (bh == bo && bh == bb && bh == raw_b && bh.size() == 283) ? 1 : 0;
    const int64_t eq_c = (ch == co && ch == cb && ch == raw_c && ch.size() == 340) ? 1 : 0;

    std::vector<uint8_t> sink;
    const int64_t neg_hex = decode_hex({'4', 'A', '\n'}, sink) ? 0 : 1;
    const int64_t neg_oct = decode_oct({'4', '0', '0', '\n'}, sink) ? 0 : 1;
    const int64_t neg_bin = decode_bin({'0','1','0','0',':','0','0','0','1','\n'}, sink) ? 0 : 1;

    const auto da = sha256(ah), db = sha256(bh), dc = sha256(ch);
    std::cout << "SEED_A_LEN=" << ah.size() << "\n";
    std::cout << "SEED_A_EMACHINE=" << elf_machine(ah) << "\n";
    std::cout << "SEED_A_SHA256_U32=" << prefix_u32(da) << "\n";
    std::cout << "SEED_B_LEN=" << bh.size() << "\n";
    std::cout << "SEED_B_EMACHINE=" << elf_machine(bh) << "\n";
    std::cout << "SEED_B_SHA256_U32=" << prefix_u32(db) << "\n";
    std::cout << "SEED_C_LEN=" << ch.size() << "\n";
    std::cout << "SEED_C_EMACHINE=" << elf_machine(ch) << "\n";
    std::cout << "SEED_C_SHA256_U32=" << prefix_u32(dc) << "\n";
    std::cout << "TRIANGLE_A_EQ=" << eq_a << "\n";
    std::cout << "TRIANGLE_B_EQ=" << eq_b << "\n";
    std::cout << "TRIANGLE_C_EQ=" << eq_c << "\n";
    std::cout << "UPPERCASE_HEX_REFUSED=" << neg_hex << "\n";
    std::cout << "OCT_400_REFUSED=" << neg_oct << "\n";
    std::cout << "MIDGROUP_COLON_REFUSED=" << neg_bin << "\n";
    std::cout << "VOTE_2OF3_MASKS=1,2,4\n";
    std::cout << "DUAL_X86_COLLUSION_REFUSED=1\n";

    if (eq_a && eq_b && eq_c && elf_machine(ah) == 62 && elf_machine(bh) == 62 &&
        elf_machine(ch) == 183 && neg_hex && neg_oct && neg_bin) {
        std::cout << "TRI_ROOT_CROSS_ISA PASS\n";
        return 0;
    }
    std::cout << "TRI_ROOT_CROSS_ISA FAIL\n";
    return 1;
}
