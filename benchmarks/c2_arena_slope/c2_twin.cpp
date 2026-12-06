// benchmarks/c2_arena_slope/c2_twin.cpp
// Independent C++23 FIPS 180-4 SHA-256 reference twin for C2 arena growth arms A, B, C.
// Standard library only; no OpenSSL or third-party libraries.

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string_view>
#include <vector>

namespace {

constexpr std::array<uint32_t, 8> kIV = {
    0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
    0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
};

constexpr std::array<uint32_t, 64> kK = {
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
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
};

inline uint32_t rotr32(uint32_t x, unsigned n) {
    return (x >> n) | (x << (32u - n));
}

std::array<uint32_t, 8> sha256_compress(
    const std::array<uint32_t, 8>& h,
    const std::array<uint8_t, 64>& block
) {
    uint32_t w[64]{};
    for (int i = 0; i < 16; ++i) {
        w[i] = (static_cast<uint32_t>(block[i * 4 + 0]) << 24) |
               (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
               (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
               static_cast<uint32_t>(block[i * 4 + 3]);
    }
    for (int t = 16; t < 64; ++t) {
        uint32_t g1 = rotr32(w[t - 2], 17) ^ rotr32(w[t - 2], 19) ^ (w[t - 2] >> 10);
        uint32_t g0 = rotr32(w[t - 15], 7) ^ rotr32(w[t - 15], 18) ^ (w[t - 15] >> 3);
        w[t] = g1 + w[t - 7] + g0 + w[t - 16];
    }

    uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
    uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];

    for (int r = 0; r < 64; ++r) {
        uint32_t s1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t s0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t1 = hh + s1 + ch + kK[r] + w[r];
        uint32_t t2 = s0 + maj;
        hh = g;
        g = f;
        f = e;
        e = d + t1;
        d = c;
        c = b;
        b = a;
        a = t1 + t2;
    }

    return {
        h[0] + a, h[1] + b, h[2] + c, h[3] + d,
        h[4] + e, h[5] + f, h[6] + g, h[7] + hh,
    };
}

struct SHA256State {
    std::array<uint32_t, 8> h = kIV;
    std::array<uint8_t, 64> buffer{};
    std::size_t buf_len = 0;
    uint64_t total_len = 0;
};

SHA256State sha256_init() {
    return SHA256State{};
}

void sha256_update_byte(SHA256State& s, uint8_t value) {
    s.buffer[s.buf_len] = value;
    ++s.buf_len;
    ++s.total_len;
    if (s.buf_len == 64) {
        s.h = sha256_compress(s.h, s.buffer);
        s.buf_len = 0;
        s.buffer.fill(0);
    }
}

std::array<uint8_t, 32> sha256_finalize(SHA256State s) {
    uint64_t bit_len = s.total_len * 8ULL;
    s.buffer[s.buf_len++] = 0x80u;
    if (s.buf_len > 56) {
        while (s.buf_len < 64) {
            s.buffer[s.buf_len++] = 0;
        }
        s.h = sha256_compress(s.h, s.buffer);
        s.buf_len = 0;
        s.buffer.fill(0);
    }
    while (s.buf_len < 56) {
        s.buffer[s.buf_len++] = 0;
    }
    for (int i = 0; i < 8; ++i) {
        s.buffer[56 + i] = static_cast<uint8_t>((bit_len >> ((7 - i) * 8)) & 0xFFu);
    }
    s.h = sha256_compress(s.h, s.buffer);

    std::array<uint8_t, 32> digest{};
    for (int wi = 0; wi < 8; ++wi) {
        uint32_t w = s.h[wi];
        digest[wi * 4 + 0] = static_cast<uint8_t>((w >> 24) & 0xFFu);
        digest[wi * 4 + 1] = static_cast<uint8_t>((w >> 16) & 0xFFu);
        digest[wi * 4 + 2] = static_cast<uint8_t>((w >> 8) & 0xFFu);
        digest[wi * 4 + 3] = static_cast<uint8_t>(w & 0xFFu);
    }
    return digest;
}

template <std::size_t N>
void print_bytes_hex(const std::array<uint8_t, N>& bytes) {
    static constexpr char kHex[] = "0123456789abcdef";
    for (uint8_t b : bytes) {
        std::putchar(kHex[(b >> 4) & 0x0Fu]);
        std::putchar(kHex[b & 0x0Fu]);
    }
    std::putchar('\n');
}

void print_words_hex(const std::array<uint32_t, 8>& h) {
    static constexpr char kHex[] = "0123456789abcdef";
    for (uint32_t w : h) {
        for (int s = 24; s >= 0; s -= 8) {
            uint8_t b = static_cast<uint8_t>((w >> s) & 0xFFu);
            std::putchar(kHex[(b >> 4) & 0x0Fu]);
            std::putchar(kHex[b & 0x0Fu]);
        }
    }
    std::putchar('\n');
}

std::array<uint8_t, 16> f_hash(
    const std::array<uint32_t, 8>& h_seed,
    const std::array<uint8_t, 22>& adrs,
    const std::array<uint8_t, 16>& m
) {
    std::array<uint8_t, 64> block{};
    for (std::size_t a = 0; a < 22; ++a) {
        block[a] = adrs[a];
    }
    for (std::size_t b = 0; b < 16; ++b) {
        block[22 + b] = m[b];
    }
    block[38] = 0x80u;
    constexpr uint64_t bit_len = (64ULL + 38ULL) * 8ULL;
    for (int i = 0; i < 8; ++i) {
        block[56 + i] = static_cast<uint8_t>((bit_len >> ((7 - i) * 8)) & 0xFFu);
    }
    auto h_out = sha256_compress(h_seed, block);
    std::array<uint8_t, 16> out{};
    for (int wi = 0; wi < 4; ++wi) {
        uint32_t w = h_out[wi];
        out[wi * 4 + 0] = static_cast<uint8_t>((w >> 24) & 0xFFu);
        out[wi * 4 + 1] = static_cast<uint8_t>((w >> 16) & 0xFFu);
        out[wi * 4 + 2] = static_cast<uint8_t>((w >> 8) & 0xFFu);
        out[wi * 4 + 3] = static_cast<uint8_t>(w & 0xFFu);
    }
    return out;
}

int run_selftest() {
    auto s0 = sha256_init();
    auto d0 = sha256_finalize(s0);
    auto format_hex = [](const std::array<uint8_t, 32>& d) {
        static constexpr char kHex[] = "0123456789abcdef";
        char out[65]{};
        for (int i = 0; i < 32; ++i) {
            out[i * 2] = kHex[(d[i] >> 4) & 0x0Fu];
            out[i * 2 + 1] = kHex[d[i] & 0x0Fu];
        }
        return std::array<char, 65>{
            out[0], out[1], out[2], out[3], out[4], out[5], out[6], out[7],
            out[8], out[9], out[10], out[11], out[12], out[13], out[14], out[15],
            out[16], out[17], out[18], out[19], out[20], out[21], out[22], out[23],
            out[24], out[25], out[26], out[27], out[28], out[29], out[30], out[31],
            out[32], out[33], out[34], out[35], out[36], out[37], out[38], out[39],
            out[40], out[41], out[42], out[43], out[44], out[45], out[46], out[47],
            out[48], out[49], out[50], out[51], out[52], out[53], out[54], out[55],
            out[56], out[57], out[58], out[59], out[60], out[61], out[62], out[63],
            '\0'
        };
    };
    auto h0 = format_hex(d0);
    if (std::strcmp(h0.data(), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855") != 0) {
        std::fprintf(stderr, "selftest empty failed: %s\n", h0.data());
        return 1;
    }

    auto s1 = sha256_init();
    sha256_update_byte(s1, 'a');
    sha256_update_byte(s1, 'b');
    sha256_update_byte(s1, 'c');
    auto d1 = sha256_finalize(s1);
    auto h1 = format_hex(d1);
    if (std::strcmp(h1.data(), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") != 0) {
        std::fprintf(stderr, "selftest abc failed: %s\n", h1.data());
        return 1;
    }
    std::printf("SELFTEST_OK\n");
    return 0;
}

void run_arm_a(uint64_t n) {
    auto h = kIV;
    for (uint64_t i = 0; i < n; ++i) {
        std::array<uint8_t, 64> block{};
        for (int k = 0; k < 8; ++k) {
            block[k] = static_cast<uint8_t>((i >> ((7 - k) * 8)) & 0xFFu);
        }
        block[8] = 0x80u;
        block[63] = 0x40u;
        h = sha256_compress(h, block);
    }
    print_words_hex(h);
}

void run_arm_b(uint64_t n_target) {
    std::array<uint8_t, 64> seed_block{};
    for (int sk = 0; sk < 16; ++sk) {
        seed_block[sk] = static_cast<uint8_t>(0x10 + sk);
    }
    auto h_seed = sha256_compress(kIV, seed_block);

    uint64_t outer_reps = (n_target + 262ULL) / 525ULL;
    std::array<uint8_t, 16> m{};
    for (int mi = 0; mi < 16; ++mi) {
        m[mi] = static_cast<uint8_t>(0x20 + mi);
    }

    for (uint64_t rep = 0; rep < outer_reps; ++rep) {
        for (uint64_t chain = 0; chain < 35; ++chain) {
            for (uint64_t step = 0; step < 15; ++step) {
                std::array<uint8_t, 22> adrs{};
                adrs[0] = 0;
                for (int k = 0; k < 8; ++k) {
                    adrs[1 + k] = static_cast<uint8_t>((rep >> ((7 - k) * 8)) & 0xFFu);
                }
                adrs[9] = 0;
                adrs[10] = static_cast<uint8_t>((rep >> 24) & 0xFFu);
                adrs[11] = static_cast<uint8_t>((rep >> 16) & 0xFFu);
                adrs[12] = static_cast<uint8_t>((rep >> 8) & 0xFFu);
                adrs[13] = static_cast<uint8_t>(rep & 0xFFu);
                adrs[17] = static_cast<uint8_t>(chain & 0xFFu);
                adrs[21] = static_cast<uint8_t>(step & 0xFFu);
                m = f_hash(h_seed, adrs, m);
            }
        }
    }
    print_bytes_hex(m);
}

void run_arm_c(uint64_t k_reps) {
    std::array<uint8_t, 32> acc{};
    for (uint64_t rep = 0; rep < k_reps; ++rep) {
        SHA256State state = sha256_init();
        for (uint64_t j = 0; j < 69632ULL; ++j) {
            uint8_t b = static_cast<uint8_t>((j * 31ULL + rep) & 0xFFu);
            sha256_update_byte(state, b);
        }
        auto d = sha256_finalize(state);
        for (std::size_t idx = 0; idx < 32; ++idx) {
            acc[idx] ^= d[idx];
        }
    }
    print_bytes_hex(acc);
}

int run_ols(int argc, char** argv) {
    int rem = argc - 2;
    if (rem < 4 || (rem % 2) != 0) {
        std::fprintf(stderr, "usage: c2_twin --ols x1 y1 x2 y2 ...\n");
        return 2;
    }
    int n = rem / 2;
    std::vector<double> xs(n), ys(n);
    double mx = 0.0, my = 0.0;
    for (int i = 0; i < n; ++i) {
        xs[i] = std::strtod(argv[2 + 2 * i], nullptr);
        ys[i] = std::strtod(argv[2 + 2 * i + 1], nullptr);
        mx += xs[i];
        my += ys[i];
    }
    mx /= static_cast<double>(n);
    my /= static_cast<double>(n);

    double sxx = 0.0, sxy = 0.0, syy = 0.0;
    for (int i = 0; i < n; ++i) {
        double dx = xs[i] - mx;
        double dy = ys[i] - my;
        sxx += dx * dx;
        sxy += dx * dy;
        syy += dy * dy;
    }
    double slope = (sxx > 0.0) ? (sxy / sxx) : 0.0;
    double intercept = my - slope * mx;
    double r2 = 0.0;
    if (sxx > 0.0 && syy > 0.0) {
        double r = sxy / (sxx * syy);
        r2 = r * sxy;
    } else if (syy == 0.0) {
        r2 = 1.0;
    }
    std::printf("slope=%.6f intercept=%.2f r2=%.6f\n", slope, intercept, r2);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: c2_twin --selftest | A <N> | B <N> | C <K> | --ols ...\n");
        return 2;
    }
    std::string_view mode = argv[1];
    if (mode == "--selftest") {
        return run_selftest();
    }
    if (mode == "--ols") {
        return run_ols(argc, argv);
    }
    if (argc < 3) {
        std::fprintf(stderr, "missing count argument for mode %s\n", argv[1]);
        return 2;
    }
    uint64_t val = std::strtoull(argv[2], nullptr, 10);
    if (mode == "A") {
        run_arm_a(val);
        return 0;
    }
    if (mode == "B") {
        run_arm_b(val);
        return 0;
    }
    if (mode == "C") {
        run_arm_c(val);
        return 0;
    }
    std::fprintf(stderr, "unknown mode: %s\n", argv[1]);
    return 2;
}
