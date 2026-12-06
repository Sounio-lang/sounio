// tools/slh_dsa/slh_dsa_twin.cpp
// Independent C++23 verifier for SLH-DSA-SHA2-128s, written directly from
// NIST FIPS 205 (August 2024). It is NOT a port of the Sounio module: it has its
// own SHA-256, a full 32-byte ADRS with the Table 1 setters, the Alg. 2/4 helpers
// and Alg. 5, 8, 13, 14, 17, 20, 24 in the order of the standard.
// VERIFICATION ONLY (no key generation, no signing).
//
// Parameters: FIPS 205 Table 2, SLH-DSA-SHA2-128s:
//   n=16 h=63 d=7 h'=9 a=12 k=14 lg_w=4 m=30, |PK|=32, |SIG|=7856.
// Hash functions: FIPS 205 Sec. 11.2.1 (SHA2, security category 1).
//
// Protocol on stdin/stdout is the same as tools/slh_dsa/sounio_slh_verify_cli.sio:
//   V <id> <E|I> <pk> <ctx> <msg> <sig>              -> R <id> <0|1> <compress>
//   F <id> <E|I> <S|K|M|C> <first> <last> <pk> <ctx> <msg> <sig>
//   R <id> <E|I> <region> <seed> <count> <pk> <ctx> <msg> <sig>   (count LCG-chosen bits)
//                                                    -> FL <id> <region> <first> <last> tested= accepted= first_accepted=
// Build: zig c++ -std=c++23 -O2 -static slh_dsa_twin.cpp -o slh_dsa_twin
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

using Bytes = std::vector<uint8_t>;

// ---------------------------------------------------------------- SHA-256
// FIPS 180-4. Counts every call of the compression function.
static uint64_t g_compress = 0;

struct Sha256 {
    uint32_t h[8];
    uint8_t buf[64];
    size_t blen = 0;
    uint64_t total = 0;
    Sha256() { reset(); }
    void reset() {
        static const uint32_t iv[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                                       0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
        std::memcpy(h, iv, sizeof iv);
        blen = 0;
        total = 0;
    }
    static uint32_t rotr(uint32_t x, int s) { return (x >> s) | (x << (32 - s)); }
    void block(const uint8_t* p) {
        static const uint32_t K[64] = {
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
            0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
            0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
            0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
            0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
            0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
            0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
            0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
        uint32_t w[64];
        for (int t = 0; t < 16; ++t)
            w[t] = uint32_t(p[4 * t]) << 24 | uint32_t(p[4 * t + 1]) << 16 | uint32_t(p[4 * t + 2]) << 8 | p[4 * t + 3];
        for (int t = 16; t < 64; ++t) {
            uint32_t s0 = rotr(w[t - 15], 7) ^ rotr(w[t - 15], 18) ^ (w[t - 15] >> 3);
            uint32_t s1 = rotr(w[t - 2], 17) ^ rotr(w[t - 2], 19) ^ (w[t - 2] >> 10);
            w[t] = w[t - 16] + s0 + w[t - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int t = 0; t < 64; ++t) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ (~e & g);
            uint32_t t1 = hh + S1 + ch + K[t] + w[t];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t mj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + mj;
            hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
        ++g_compress;
    }
    void update(const uint8_t* p, size_t len) {
        total += len;
        while (len > 0) {
            size_t take = std::min(len, size_t(64) - blen);
            std::memcpy(buf + blen, p, take);
            blen += take; p += take; len -= take;
            if (blen == 64) { block(buf); blen = 0; }
        }
    }
    void update(const Bytes& v) { update(v.data(), v.size()); }
    std::array<uint8_t, 32> finish() {
        uint64_t bits = total * 8;
        uint8_t pad = 0x80;
        update(&pad, 1);
        uint8_t z = 0;
        while (blen != 56) update(&z, 1);
        uint8_t lenb[8];
        for (int i = 0; i < 8; ++i) lenb[i] = uint8_t(bits >> (56 - 8 * i));
        update(lenb, 8);
        std::array<uint8_t, 32> out;
        for (int i = 0; i < 8; ++i) {
            out[4 * i] = uint8_t(h[i] >> 24); out[4 * i + 1] = uint8_t(h[i] >> 16);
            out[4 * i + 2] = uint8_t(h[i] >> 8); out[4 * i + 3] = uint8_t(h[i]);
        }
        return out;
    }
};

// ------------------------------------------------------------- parameters
constexpr int N = 16, H = 63, D = 7, HP = 9, A = 12, K = 14, LG_W = 4, W = 16, M = 30;
constexpr int LEN1 = 32, LEN2 = 3, LEN = LEN1 + LEN2;
constexpr size_t PK_BYTES = 2 * N;
constexpr size_t SIG_BYTES = (1 + K * (1 + A) + H + D * LEN) * N;
static_assert(SIG_BYTES == 7856);
static_assert(M == (K * A + 7) / 8 + (H - H / D + 7) / 8 + (H / D + 7) / 8);  // 21 + 7 + 2
static_assert(HP == H / D);
// LEN1 = ceil(8n/lg_w); LEN2 = floor(log2(len1 (w-1)) / lg_w) + 1
static_assert(LEN1 == (8 * N + LG_W - 1) / LG_W);

// ------------------------------------------------------- ADRS (Table 1)
enum AdrsType : uint32_t { WOTS_HASH = 0, WOTS_PK = 1, TREE = 2, FORS_TREE = 3, FORS_ROOTS = 4, WOTS_PRF = 5, FORS_PRF = 6 };
struct Adrs {
    std::array<uint8_t, 32> a{};
    void put32(int off, uint32_t v) { for (int i = 0; i < 4; ++i) a[off + i] = uint8_t(v >> (24 - 8 * i)); }
    uint32_t get32(int off) const { return uint32_t(a[off]) << 24 | uint32_t(a[off + 1]) << 16 | uint32_t(a[off + 2]) << 8 | a[off + 3]; }
    void setLayerAddress(uint32_t l) { put32(0, l); }
    void setTreeAddress(uint64_t t) {  // 12-byte field, big-endian; the top 4 bytes stay 0 here
        for (int i = 0; i < 12; ++i) a[4 + i] = 0;
        for (int i = 0; i < 8; ++i) a[8 + i] = uint8_t(t >> (56 - 8 * i));
    }
    void setTypeAndClear(AdrsType t) { put32(16, t); for (int i = 20; i < 32; ++i) a[i] = 0; }
    void setKeyPairAddress(uint32_t v) { put32(20, v); }
    uint32_t getKeyPairAddress() const { return get32(20); }
    void setChainAddress(uint32_t v) { put32(24, v); }
    void setTreeHeight(uint32_t v) { put32(24, v); }
    void setHashAddress(uint32_t v) { put32(28, v); }
    void setTreeIndex(uint32_t v) { put32(28, v); }
    uint32_t getTreeIndex() const { return get32(28); }
    // ADRSc = ADRS[3] || ADRS[8:16] || ADRS[19] || ADRS[20:32]
    Bytes compressed() const {
        Bytes c;
        c.push_back(a[3]);
        for (int i = 8; i < 16; ++i) c.push_back(a[i]);
        c.push_back(a[19]);
        for (int i = 20; i < 32; ++i) c.push_back(a[i]);
        return c;
    }
};

// ----------------------------------------------------- hash functions (SHA2)
struct Hashers {
    Bytes pk_seed;
    Sha256 base;  // SHA-256 state after PK.seed || toByte(0, 64-n)
    explicit Hashers(const Bytes& seed) : pk_seed(seed) {
        base.update(seed);
        Bytes z(64 - N, 0);
        base.update(z);
    }
    Bytes trunc_hash(const Adrs& adrs, const Bytes& m) const {
        Sha256 s = base;
        Bytes ac = adrs.compressed();
        s.update(ac);
        s.update(m);
        auto d = s.finish();
        return Bytes(d.begin(), d.begin() + N);
    }
    Bytes F(const Adrs& adrs, const Bytes& m1) const { return trunc_hash(adrs, m1); }
    Bytes Hh(const Adrs& adrs, const Bytes& m1, const Bytes& m2) const {
        Bytes m = m1; m.insert(m.end(), m2.begin(), m2.end());
        return trunc_hash(adrs, m);
    }
    Bytes T(const Adrs& adrs, const std::vector<Bytes>& ms) const {
        Bytes m;
        for (auto& x : ms) m.insert(m.end(), x.begin(), x.end());
        return trunc_hash(adrs, m);
    }
};

// MGF1 with SHA-256 (RFC 8017, B.2.1)
static Bytes mgf1(const Bytes& seed, size_t len) {
    Bytes out;
    for (uint32_t counter = 0; out.size() < len; ++counter) {
        Sha256 s;
        s.update(seed);
        uint8_t c[4] = {uint8_t(counter >> 24), uint8_t(counter >> 16), uint8_t(counter >> 8), uint8_t(counter)};
        s.update(c, 4);
        auto d = s.finish();
        out.insert(out.end(), d.begin(), d.end());
    }
    out.resize(len);
    return out;
}

// H_msg(R, PK.seed, PK.root, M) = MGF1-SHA-256(R || PK.seed || SHA-256(R || PK.seed || PK.root || M), m)
static Bytes H_msg(const Bytes& R, const Bytes& pk_seed, const Bytes& pk_root, const Bytes& msg) {
    Sha256 s;
    s.update(R); s.update(pk_seed); s.update(pk_root); s.update(msg);
    auto inner = s.finish();
    Bytes seed = R;
    seed.insert(seed.end(), pk_seed.begin(), pk_seed.end());
    seed.insert(seed.end(), inner.begin(), inner.end());
    return mgf1(seed, M);
}

// ---------------------------------------------------- Alg. 2/3/4 helpers
static uint64_t toInt(const uint8_t* x, size_t len) {
    uint64_t t = 0;
    for (size_t i = 0; i < len; ++i) t = (t << 8) + x[i];
    return t;
}
static Bytes toByte(uint64_t x, size_t len) {
    Bytes s(len);
    for (size_t i = 0; i < len; ++i) s[len - 1 - i] = uint8_t(x >> (8 * i));
    return s;
}
// Alg. 4
static std::vector<uint32_t> base_2b(const Bytes& X, int b, int out_len) {
    std::vector<uint32_t> baseb(out_len);
    size_t in = 0; int bits = 0; uint64_t total = 0;
    for (int out = 0; out < out_len; ++out) {
        while (bits < b) { total = (total << 8) + X[in]; ++in; bits += 8; }
        bits -= b;
        baseb[out] = uint32_t((total >> bits) & ((1u << b) - 1));
        total &= (uint64_t(1) << bits) - 1;
    }
    return baseb;
}

// ------------------------------------------------------------ Alg. 5: chain
static Bytes chain(const Hashers& hs, Bytes X, uint32_t i, uint32_t s, Adrs adrs) {
    Bytes tmp = X;
    for (uint32_t j = i; j < i + s; ++j) {
        adrs.setHashAddress(j);
        tmp = hs.F(adrs, tmp);
    }
    return tmp;
}

// ------------------------------------------------- Alg. 8: wots_pkFromSig
static Bytes wots_pkFromSig(const Hashers& hs, const uint8_t* sig, const Bytes& Mn, Adrs adrs) {
    uint32_t csum = 0;
    auto msg = base_2b(Mn, LG_W, LEN1);
    for (int i = 0; i < LEN1; ++i) csum += W - 1 - msg[i];
    csum <<= (8 - ((LEN2 * LG_W) % 8)) % 8;
    auto cs = base_2b(toByte(csum, (LEN2 * LG_W + 7) / 8), LG_W, LEN2);
    msg.insert(msg.end(), cs.begin(), cs.end());
    std::vector<Bytes> tmp(LEN);
    for (int i = 0; i < LEN; ++i) {
        adrs.setChainAddress(i);
        Bytes sigi(sig + i * N, sig + (i + 1) * N);
        tmp[i] = chain(hs, sigi, msg[i], W - 1 - msg[i], adrs);
    }
    Adrs wotspk = adrs;
    wotspk.setTypeAndClear(WOTS_PK);
    wotspk.setKeyPairAddress(adrs.getKeyPairAddress());
    return hs.T(wotspk, tmp);
}

// ----------------------------------------------- Alg. 13: xmss_pkFromSig
static Bytes xmss_pkFromSig(const Hashers& hs, uint32_t idx, const uint8_t* sig_xmss, const Bytes& Mn, Adrs adrs) {
    adrs.setTypeAndClear(WOTS_HASH);
    adrs.setKeyPairAddress(idx);
    const uint8_t* auth = sig_xmss + LEN * N;
    Bytes node0 = wots_pkFromSig(hs, sig_xmss, Mn, adrs), node1;
    adrs.setTypeAndClear(TREE);
    adrs.setTreeIndex(idx);
    for (uint32_t k = 0; k < uint32_t(HP); ++k) {
        adrs.setTreeHeight(k + 1);
        Bytes au(auth + k * N, auth + (k + 1) * N);
        if ((idx >> k) % 2 == 0) {
            adrs.setTreeIndex(adrs.getTreeIndex() / 2);
            node1 = hs.Hh(adrs, node0, au);
        } else {
            adrs.setTreeIndex((adrs.getTreeIndex() - 1) / 2);
            node1 = hs.Hh(adrs, au, node0);
        }
        node0 = node1;
    }
    return node0;
}

// ---------------------------------------------------------- Alg. 14: ht_verify
static bool ht_verify(const Hashers& hs, const Bytes& Mn, const uint8_t* sig_ht, uint64_t idx_tree, uint32_t idx_leaf, const Bytes& pk_root) {
    Adrs adrs;
    adrs.setTreeAddress(idx_tree);
    Bytes node = xmss_pkFromSig(hs, idx_leaf, sig_ht, Mn, adrs);
    for (uint32_t j = 1; j < uint32_t(D); ++j) {
        idx_leaf = uint32_t(idx_tree & ((uint64_t(1) << HP) - 1));
        idx_tree >>= HP;
        adrs.setLayerAddress(j);
        adrs.setTreeAddress(idx_tree);
        node = xmss_pkFromSig(hs, idx_leaf, sig_ht + j * (HP + LEN) * N, node, adrs);
    }
    return node == pk_root;
}

// ---------------------------------------------------- Alg. 17: fors_pkFromSig
static Bytes fors_pkFromSig(const Hashers& hs, const uint8_t* sig_fors, const Bytes& md, Adrs adrs) {
    auto indices = base_2b(md, A, K);
    std::vector<Bytes> root(K);
    for (uint32_t i = 0; i < uint32_t(K); ++i) {
        const uint8_t* part = sig_fors + i * (A + 1) * N;
        Bytes sk(part, part + N);
        adrs.setTreeHeight(0);
        adrs.setTreeIndex(i * (1u << A) + indices[i]);
        Bytes node0 = hs.F(adrs, sk), node1;
        const uint8_t* auth = part + N;
        for (uint32_t j = 0; j < uint32_t(A); ++j) {
            adrs.setTreeHeight(j + 1);
            Bytes au(auth + j * N, auth + (j + 1) * N);
            if ((indices[i] >> j) % 2 == 0) {
                adrs.setTreeIndex(adrs.getTreeIndex() / 2);
                node1 = hs.Hh(adrs, node0, au);
            } else {
                adrs.setTreeIndex((adrs.getTreeIndex() - 1) / 2);
                node1 = hs.Hh(adrs, au, node0);
            }
            node0 = node1;
        }
        root[i] = node0;
    }
    Adrs forspk = adrs;
    forspk.setTypeAndClear(FORS_ROOTS);
    forspk.setKeyPairAddress(adrs.getKeyPairAddress());
    return hs.T(forspk, root);
}

// --------------------------------------------- Alg. 20: slh_verify_internal
static bool slh_verify_internal(const Bytes& Mn, const Bytes& sig, const Bytes& pk) {
    if (sig.size() != SIG_BYTES) return false;
    if (pk.size() != PK_BYTES) return false;
    Bytes pk_seed(pk.begin(), pk.begin() + N), pk_root(pk.begin() + N, pk.begin() + 2 * N);
    Bytes R(sig.begin(), sig.begin() + N);
    const uint8_t* sig_fors = sig.data() + N;
    const uint8_t* sig_ht = sig.data() + N + K * (1 + A) * N;
    Hashers hs(pk_seed);
    Bytes digest = H_msg(R, pk_seed, pk_root, Mn);
    const size_t o1 = (K * A + 7) / 8, o2 = o1 + (H - H / D + 7) / 8, o3 = o2 + (H / D + 7) / 8;
    Bytes md(digest.begin(), digest.begin() + o1);
    uint64_t idx_tree = toInt(digest.data() + o1, o2 - o1) & ((uint64_t(1) << (H - H / D)) - 1);
    uint32_t idx_leaf = uint32_t(toInt(digest.data() + o2, o3 - o2) & ((uint64_t(1) << (H / D)) - 1));
    Adrs adrs;
    adrs.setTreeAddress(idx_tree);
    adrs.setTypeAndClear(FORS_TREE);
    adrs.setKeyPairAddress(idx_leaf);
    Bytes pk_fors = fors_pkFromSig(hs, sig_fors, md, adrs);
    return ht_verify(hs, pk_fors, sig_ht, idx_tree, idx_leaf, pk_root);
}

// ------------------------------------------------------ Alg. 24: slh_verify
static bool slh_verify(const Bytes& Mn, const Bytes& sig, const Bytes& ctx, const Bytes& pk) {
    if (ctx.size() > 255) return false;
    Bytes mp;
    mp.push_back(0);
    mp.push_back(uint8_t(ctx.size()));
    mp.insert(mp.end(), ctx.begin(), ctx.end());
    mp.insert(mp.end(), Mn.begin(), Mn.end());
    return slh_verify_internal(mp, sig, pk);
}

// -------------------------------------------------------------- CLI driver
static int nib(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}
static bool unhex(const std::string& s, Bytes& out) {
    out.clear();
    if (s.size() % 2) return false;
    for (size_t i = 0; i < s.size(); i += 2) {
        int a = nib(s[i]), b = nib(s[i + 1]);
        if (a < 0 || b < 0) return false;
        out.push_back(uint8_t(a << 4 | b));
    }
    return true;
}
static std::vector<std::string> split_tab(const std::string& l) {
    std::vector<std::string> f;
    size_t p = 0;
    for (;;) {
        size_t q = l.find('\t', p);
        if (q == std::string::npos) { f.push_back(l.substr(p)); break; }
        f.push_back(l.substr(p, q - p));
        p = q + 1;
    }
    return f;
}

int main() {
    std::ios::sync_with_stdio(false);
    std::string line;
    while (std::getline(std::cin, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty() || line[0] == '#') continue;
        auto f = split_tab(line);
        const bool ext = f.size() > 2 && f[2] == "E";
        if (f[0] == "V" && f.size() >= 7) {
            Bytes pk, ctx, msg, sig;
            if (!unhex(f[3], pk) || !unhex(f[4], ctx) || !unhex(f[5], msg) || !unhex(f[6], sig)) { std::puts("ERR hex"); continue; }
            g_compress = 0;
            bool ok = ext ? slh_verify(msg, sig, ctx, pk) : slh_verify_internal(msg, sig, pk);
            std::printf("R\t%s\t%d\t%llu\n", f[1].c_str(), ok ? 1 : 0, (unsigned long long)g_compress);
        } else if ((f[0] == "F" || f[0] == "R") && f.size() >= 10) {
            const bool rnd = f[0] == "R";
            Bytes pk, ctx, msg, sig;
            if (!unhex(f[6], pk) || !unhex(f[7], ctx) || !unhex(f[8], msg) || !unhex(f[9], sig)) { std::puts("ERR hex"); continue; }
            const char region = f[3][0];
            const long first = std::stol(f[4]), last = std::stol(f[5]);
            Bytes* target = region == 'S' ? &sig : region == 'K' ? &pk : region == 'C' ? &ctx : &msg;
            const long nbits = long(target->size()) * 8;
            long total = rnd ? last : last - first;
            if (nbits <= 0) total = 0;
            long tested = 0, accepted = 0, first_acc = -1;
            uint64_t x = uint64_t(first);
            for (long step = 0; step < total; ++step) {
                long bit = first + step;
                if (rnd) { x = (x * 1103515245ull + 12345ull) & 0x7fffffffull; bit = long(x % uint64_t(nbits)); }
                (*target)[bit >> 3] ^= uint8_t(1u << (bit & 7));
                bool ok = ext ? slh_verify(msg, sig, ctx, pk) : slh_verify_internal(msg, sig, pk);
                (*target)[bit >> 3] ^= uint8_t(1u << (bit & 7));
                ++tested;
                if (ok) { ++accepted; if (first_acc < 0) first_acc = bit; }
            }
            std::printf("FL\t%s\t%c\t%ld\t%ld\ttested=%ld\taccepted=%ld\tfirst_accepted=%ld\n", f[1].c_str(), region, first, last, tested, accepted, first_acc);
        } else {
            std::puts("ERR op");
        }
    }
    return 0;
}
