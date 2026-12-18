// tools/c3-cose/cose_twin.cpp
// Independent C++23 twin of the C3 verifier, written from RFC 9052 (COSE_Sign1,
// Sig_structure), RFC 8949 Section 4.2.1 (deterministic encoding) and the C3
// profile. It is NOT a port of stdlib/crypto/cose_sign1_slh.sio: it decodes
// permissively into a tree, checks determinism by RE-ENCODING and comparing, and
// checks the protected header structurally instead of byte for byte.
// VERIFY ONLY. Line protocol as in cose_verify_cli.sio (V, F, X), plus
//   A <id> <protected> <aad> <payload> <signature> -> E <id> <object> <sig_structure>
// which assembles a COSE_Sign1 envelope for the corpus generator.
// Build: g++ -std=c++23 -O2 -static  |  zig c++ -target x86_64-linux-musl ...
#include "slh_fips205.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

namespace cose {

constexpr size_t MAX_BYTES = 69632;
constexpr size_t SIG_LEN = 7856;
constexpr size_t KID_LEN = 16;
constexpr size_t PK_LEN = 32;

enum Stage { OK = 0, SIZE = 1, CBOR = 2, PROFILE = 3, KID = 4, SIGNATURE = 5 };

// One data item. Nodes are stored in preorder; children are node indices.
struct Node {
    uint8_t major = 0;
    uint64_t arg = 0;         // value, length, count, tag number or simple value
    size_t start = 0, end = 0; // span of the whole item in the input
    size_t content = 0;        // string content offset
    std::vector<uint32_t> kids;
};

static bool utf8_ok(const uint8_t* p, size_t n) {
    size_t i = 0;
    while (i < n) {
        uint32_t c = p[i];
        int extra;
        uint32_t min;
        if (c < 0x80) { ++i; continue; }
        if ((c & 0xe0) == 0xc0) { extra = 1; min = 0x80; c &= 0x1f; }
        else if ((c & 0xf0) == 0xe0) { extra = 2; min = 0x800; c &= 0x0f; }
        else if ((c & 0xf8) == 0xf0) { extra = 3; min = 0x10000; c &= 0x07; }
        else return false;
        if (n - i - 1 < size_t(extra)) return false;
        for (int k = 1; k <= extra; ++k) {
            if ((p[i + k] & 0xc0) != 0x80) return false;
            c = c << 6 | (p[i + k] & 0x3f);
        }
        if (c < min || c > 0x10ffff || (c >= 0xd800 && c <= 0xdfff)) return false;
        i += 1 + extra;
    }
    return true;
}

static void put_head(Bytes& out, uint8_t major, uint64_t arg) {
    const uint8_t m = uint8_t(major << 5);
    int width = 0;
    if (arg < 24) { out.push_back(uint8_t(m | arg)); return; }
    if (arg <= 0xff) { out.push_back(uint8_t(m | 24)); width = 1; }
    else if (arg <= 0xffff) { out.push_back(uint8_t(m | 25)); width = 2; }
    else if (arg <= 0xffffffffull) { out.push_back(uint8_t(m | 26)); width = 4; }
    else { out.push_back(uint8_t(m | 27)); width = 8; }
    for (int i = width - 1; i >= 0; --i) out.push_back(uint8_t(arg >> (8 * i)));
}

static void put_bstr(Bytes& out, const Bytes& b) {
    put_head(out, 2, b.size());
    out.insert(out.end(), b.begin(), b.end());
}

// Decode exactly one item covering the whole input, then require that its
// deterministic re-encoding is the input. Iterative, so nesting depth is bounded
// by memory, not by the C++ stack.
static bool decode(const Bytes& in, std::vector<Node>& nodes) {
    nodes.clear();
    struct Open { uint32_t node; uint64_t remaining; };
    std::vector<Open> stack;
    size_t pos = 0;
    for (;;) {
        if (pos >= in.size()) return false;
        Node n;
        n.start = pos;
        const uint8_t ib = in[pos++];
        n.major = ib >> 5;
        const uint8_t ai = ib & 31;
        if (ai >= 28) return false; // reserved or indefinite
        if (n.major == 7) {
            if (ai < 20 || ai > 22) return false; // only false, true, null
            n.arg = ai;
        } else if (ai < 24) {
            n.arg = ai;
        } else {
            const size_t w = size_t(1) << (ai - 24);
            if (in.size() - pos < w) return false;
            for (size_t i = 0; i < w; ++i) n.arg = n.arg << 8 | in[pos++];
        }
        uint64_t children = 0;
        if (n.major == 2 || n.major == 3) {
            if (n.arg > in.size() - pos) return false;
            n.content = pos;
            if (n.major == 3 && !utf8_ok(in.data() + pos, size_t(n.arg))) return false;
            pos += size_t(n.arg);
        } else if (n.major == 4) {
            if (n.arg > in.size() - pos) return false;
            children = n.arg;
        } else if (n.major == 5) {
            if (n.arg > (in.size() - pos) / 2) return false;
            children = n.arg * 2;
        } else if (n.major == 6) {
            if (n.arg != 18 || !stack.empty()) return false; // root tag 18 only
            children = 1;
        }
        const uint32_t id = uint32_t(nodes.size());
        n.end = pos;
        nodes.push_back(std::move(n));
        if (!stack.empty()) nodes[stack.back().node].kids.push_back(id);
        if (children > 0) {
            stack.push_back({id, children});
            continue;
        }
        while (!stack.empty() && --stack.back().remaining == 0) {
            nodes[stack.back().node].end = pos;
            stack.pop_back();
        }
        if (stack.empty()) break;
    }
    if (pos != in.size()) return false; // trailing bytes

    // Determinism, part 1: minimal heads. Preorder concatenation re-encodes the item.
    Bytes again;
    again.reserve(in.size());
    for (const Node& n : nodes) {
        if (n.major == 7) again.push_back(uint8_t(0xe0 | n.arg));
        else put_head(again, n.major, n.arg);
        if (n.major == 2 || n.major == 3)
            again.insert(again.end(), in.begin() + n.content, in.begin() + n.content + n.arg);
    }
    if (again != in) return false;

    // Determinism, part 2: map keys strictly increasing in bytewise order of encoding.
    for (const Node& n : nodes) {
        if (n.major != 5) continue;
        for (size_t k = 2; k < n.kids.size(); k += 2) {
            const Node& a = nodes[n.kids[k - 2]];
            const Node& b = nodes[n.kids[k]];
            if (!std::lexicographical_compare(in.begin() + a.start, in.begin() + a.end,
                                              in.begin() + b.start, in.begin() + b.end))
                return false;
        }
    }
    return true;
}

static Bytes content(const Bytes& in, const Node& n) {
    return Bytes(in.begin() + n.content, in.begin() + n.content + n.arg);
}

// RFC 9052 Section 4.4: ["Signature1", body_protected, external_aad, payload]
static Bytes sig_structure(const Bytes& prot, const Bytes& aad, const Bytes& payload) {
    Bytes out;
    put_head(out, 4, 4);
    const std::string context = "Signature1";
    put_head(out, 3, context.size());
    out.insert(out.end(), context.begin(), context.end());
    put_bstr(out, prot);
    put_bstr(out, aad);
    put_bstr(out, payload);
    return out;
}

struct Result {
    Stage stage = OK;
    int calls = 0;
    uint64_t compress = 0;
    Bytes payload;
};

static Result verify(const Bytes& obj, const Bytes& aad, const Bytes& pk) {
    Result r;
    auto refuse = [&](Stage s) { r.stage = s; r.payload.clear(); return r; };

    if (obj.size() > MAX_BYTES || aad.size() > MAX_BYTES) return refuse(SIZE);

    std::vector<Node> t;
    if (!decode(obj, t)) return refuse(CBOR);

    // COSE_Sign1_Tagged = #6.18([protected, unprotected, payload, signature])
    if (t[0].major != 6) return refuse(PROFILE);
    const Node& arr = t[t[0].kids[0]];
    if (arr.major != 4 || arr.kids.size() != 4) return refuse(PROFILE);
    const Node& prot = t[arr.kids[0]];
    const Node& unprot = t[arr.kids[1]];
    const Node& payload = t[arr.kids[2]];
    const Node& sig = t[arr.kids[3]];
    if (prot.major != 2) return refuse(PROFILE);
    if (unprot.major != 5 || !unprot.kids.empty()) return refuse(PROFILE);
    if (payload.major != 2) return refuse(PROFILE); // nil = detached: refused
    if (sig.major != 2 || sig.arg != SIG_LEN) return refuse(PROFILE);

    // protected = bstr .cbor { 1 => -51, 4 => bstr .size 16 }
    const Bytes prot_bytes = content(obj, prot);
    std::vector<Node> h;
    if (!decode(prot_bytes, h)) return refuse(PROFILE);
    if (h[0].major != 5 || h[0].kids.size() != 4) return refuse(PROFILE);
    const Node& k_alg = h[h[0].kids[0]];
    const Node& v_alg = h[h[0].kids[1]];
    const Node& k_kid = h[h[0].kids[2]];
    const Node& v_kid = h[h[0].kids[3]];
    if (k_alg.major != 0 || k_alg.arg != 1) return refuse(PROFILE);
    if (v_alg.major != 1 || v_alg.arg != 50) return refuse(PROFILE); // -1 - 50 = -51
    if (k_kid.major != 0 || k_kid.arg != 4) return refuse(PROFILE);
    if (v_kid.major != 2 || v_kid.arg != KID_LEN) return refuse(PROFILE);

    if (pk.size() != PK_LEN) return refuse(KID);
    Sha256 s;
    s.update(pk);
    const auto digest = s.finish();
    if (!std::equal(digest.begin(), digest.begin() + KID_LEN,
                    prot_bytes.begin() + v_kid.content))
        return refuse(KID);

    r.payload = content(obj, payload);
    const Bytes tbs = sig_structure(prot_bytes, aad, r.payload);
    g_compress = 0;
    ++r.calls;
    const bool good = slh_verify(tbs, content(obj, sig), Bytes{}, pk); // empty ctx
    r.compress = g_compress;
    if (!good) return refuse(SIGNATURE);
    return r;
}

} // namespace cose

// -------------------------------------------------------------- CLI driver
static int hex_value(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    return -1;
}
static bool from_hex(const std::string& s, Bytes& out) {
    out.clear();
    if (s.size() % 2) return false;
    out.reserve(s.size() / 2);
    for (size_t i = 0; i < s.size(); i += 2) {
        int a = hex_value(s[i]), b = hex_value(s[i + 1]);
        if (a < 0 || b < 0) return false;
        out.push_back(uint8_t(a << 4 | b));
    }
    return true;
}
static std::string to_hex(const uint8_t* p, size_t n) {
    static const char* d = "0123456789abcdef";
    std::string s;
    s.reserve(2 * n);
    for (size_t i = 0; i < n; ++i) { s += d[p[i] >> 4]; s += d[p[i] & 15]; }
    return s;
}

int main() {
    std::ios::sync_with_stdio(false);
    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::vector<std::string> f;
        for (size_t p = 0;;) {
            size_t q = line.find('\t', p);
            if (q == std::string::npos) { f.push_back(line.substr(p)); break; }
            f.push_back(line.substr(p, q - p));
            p = q + 1;
        }
        if (f[0] == "A" && f.size() == 6) {
            Bytes prot, aad, payload, sig;
            if (!from_hex(f[2], prot) || !from_hex(f[3], aad) || !from_hex(f[4], payload) ||
                !from_hex(f[5], sig)) { std::puts("ERR hex"); continue; }
            Bytes obj;
            cose::put_head(obj, 6, 18);
            cose::put_head(obj, 4, 4);
            cose::put_bstr(obj, prot);
            cose::put_head(obj, 5, 0);
            cose::put_bstr(obj, payload);
            cose::put_bstr(obj, sig);
            const Bytes tbs = cose::sig_structure(prot, aad, payload);
            std::printf("E\t%s\t%s\t%s\n", f[1].c_str(), to_hex(obj.data(), obj.size()).c_str(),
                        to_hex(tbs.data(), tbs.size()).c_str());
            continue;
        }
        size_t pk_field = 0;
        if (f[0] == "V" && f.size() == 5) pk_field = 2;
        if (f[0] == "F" && f.size() == 8) pk_field = 5;
        if (f[0] == "X" && f.size() == 10) pk_field = 7;
        if (!pk_field) { std::puts("ERR fields"); continue; }
        Bytes pk, aad, obj;
        if (!from_hex(f[pk_field], pk) || !from_hex(f[pk_field + 1], aad) ||
            !from_hex(f[pk_field + 2], obj)) { std::puts("ERR hex"); continue; }

        if (f[0] == "V") {
            const cose::Result r = cose::verify(obj, aad, pk);
            std::string sha = "-";
            if (r.stage == cose::OK) {
                Sha256 s;
                s.update(r.payload);
                const auto d = s.finish();
                sha = to_hex(d.data(), d.size());
            }
            std::printf("R\t%s\t%d\t%d\t%d\t%llu\t%zu\t%s\n", f[1].c_str(), r.stage == cose::OK,
                        int(r.stage), r.calls, (unsigned long long)r.compress, r.payload.size(),
                        sha.c_str());
            continue;
        }

        Bytes& target = f[2] == "A" ? aad : obj;
        const bool random = f[0] == "X";
        const long lo = std::stol(f[3]), hi = std::stol(f[4]);
        uint64_t x = random ? std::stoull(f[5]) : 0;
        long total = random ? std::stol(f[6]) : hi - lo;
        if (hi <= lo) total = 0;
        long tested = 0, accepted = 0, calls = 0, silent = 0, first_acc = -1;
        for (long step = 0; step < total; ++step) {
            long bit = lo + step;
            if (random) {
                x = (x * 1103515245ull + 12345ull) & 0x7fffffffull;
                bit = lo + long((x >> 4) % uint64_t(hi - lo));
            }
            target.at(size_t(bit >> 3)) ^= uint8_t(1u << (bit & 7));
            const cose::Result r = cose::verify(obj, aad, pk);
            target.at(size_t(bit >> 3)) ^= uint8_t(1u << (bit & 7));
            ++tested;
            calls += r.calls;
            if ((r.calls == 0) != (r.compress == 0)) ++silent;
            if (r.stage == cose::OK) {
                ++accepted;
                if (first_acc < 0) first_acc = bit;
            }
        }
        std::printf("FL\t%s\t%s\t%ld\t%ld\t%ld\t%ld\t%ld\t%ld\t%ld\n", f[1].c_str(), f[2].c_str(),
                    lo, hi, tested, accepted, calls, silent, first_acc);
    }
    return 0;
}
