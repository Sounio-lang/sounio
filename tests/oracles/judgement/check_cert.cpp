// check_cert.cpp — independent checker for `sounio-judgement v1` certificates.
//
// Certified judgement, slice S3a. This is the C++23 twin of the decision rule in
// stdlib/metrology/judgement.sio: it parses the printed certificate and
// recomputes the outcome from the exact bit patterns of y, u, lo, hi, w and the
// rule, with no code shared with the kernel. It does NOT check that the
// derivation lines are entailed by the ontology: the certificate does not yet
// carry the source axioms (slice S3b). Derivations are shape-checked only, and
// the verdict says so.
//
// Usage:
//   check_cert FILE            exactly one certificate, nothing else in the file
//   check_cert --extract FILE  every certificate found in a larger stream
//                              (a certificate runs from its header line to its
//                              `outcome` line; other lines are ignored)
// Exit: 0 all certificates accepted, 1 at least one rejected, 2 usage / no input.
// Build: g++ -std=c++23 -O2 -Wall -Wextra -o check_cert check_cert.cpp

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace {

// SHA-256 (FIPS 180-4), written here independently of stdlib/crypto/sha256.sio.
[[nodiscard]] std::string sha256_hex(const std::string& m) {
    static const std::uint32_t K[64] = {
        0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
        0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
        0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
        0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
        0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
        0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
        0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
        0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};
    std::uint32_t h[8] = {0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
    std::string d = m;
    d.push_back(static_cast<char>(0x80));
    while (d.size() % 64 != 56) d.push_back('\0');
    const std::uint64_t bits = static_cast<std::uint64_t>(m.size()) * 8;
    for (int i = 7; i >= 0; --i) d.push_back(static_cast<char>((bits >> (8 * i)) & 0xff));
    auto rotr = [](std::uint32_t x, int n) { return std::rotr(x, n); };
    for (std::size_t off = 0; off < d.size(); off += 64) {
        std::uint32_t w[64];
        for (int i = 0; i < 16; ++i)
            w[i] = (std::uint32_t(std::uint8_t(d[off + 4 * i])) << 24) | (std::uint32_t(std::uint8_t(d[off + 4 * i + 1])) << 16) |
                   (std::uint32_t(std::uint8_t(d[off + 4 * i + 2])) << 8) | std::uint32_t(std::uint8_t(d[off + 4 * i + 3]));
        for (int i = 16; i < 64; ++i) {
            const std::uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const std::uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        std::uint32_t a = h[0], b = h[1], c = h[2], dd = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const std::uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const std::uint32_t ch = (e & f) ^ (~e & g);
            const std::uint32_t t1 = hh + S1 + ch + K[i] + w[i];
            const std::uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const std::uint32_t mj = (a & b) ^ (a & c) ^ (b & c);
            const std::uint32_t t2 = S0 + mj;
            hh = g; g = f; f = e; e = dd + t1; dd = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += dd; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }
    char buf[65];
    for (int i = 0; i < 8; ++i) std::snprintf(buf + 8 * i, 9, "%08x", h[i]);
    return std::string(buf, 64);
}

struct Cert {
    std::string rule, item, target, admissibility, outcome;
    long deriv_n = -1;
    std::vector<std::string> steps;
    std::vector<std::string> theory;  // ontology / axiom / fresh lines (S3b)
    std::string digest;               // hex SHA-256 of the theory lines, each + LF
    double dec[6]{};  // y u U_k2 lo hi w (decimal lines, for people)
    std::int64_t bits[5]{};  // y u lo hi w
};

[[nodiscard]] bool starts_with(const std::string& s, const std::string& p) {
    return s.rfind(p, 0) == 0;
}

// Returns the value part of "key value", or nullopt if the line has another key.
[[nodiscard]] std::optional<std::string> take(const std::string& line, const std::string& key) {
    if (!starts_with(line, key + " ")) return std::nullopt;
    return line.substr(key.size() + 1);
}

[[nodiscard]] bool parse_i64(const std::string& s, std::int64_t& out) {
    if (s.empty()) return false;
    std::size_t pos = 0;
    try {
        long long v = std::stoll(s, &pos, 10);
        if (pos != s.size()) return false;
        out = v;
        return true;
    } catch (...) { return false; }
}

[[nodiscard]] bool parse_dec(const std::string& s, double& out) {
    if (s.empty()) return false;
    char* end = nullptr;
    out = std::strtod(s.c_str(), &end);
    return end == s.c_str() + s.size();
}

// The decision rule, written from JCGM 106 and the header of the kernel's contract
// (not from its code): 1 conform, 0 nonconform, 2 indeterminate, 3 refused.
[[nodiscard]] int decide(double y, double u, double lo, double hi, double w, int rule) {
    const bool finite = std::isfinite(y) && std::isfinite(u) && std::isfinite(lo) &&
                        std::isfinite(hi) && std::isfinite(w);
    if (!finite || !(lo <= hi)) return 3;
    if (rule == 1 && !(w >= 0.0)) return 3;
    const double alo = rule == 1 ? lo + w : lo;
    const double ahi = rule == 1 ? hi - w : hi;
    if (y >= alo && y <= ahi) return 1;
    if (y >= lo && y <= hi) return 2;
    return 0;
}

[[nodiscard]] std::string outcome_text(int o) {
    switch (o) {
        case 1: return "conform";
        case 2: return "indeterminate";
        case 3: return "refused (input outside the decision rule's domain)";
        default: return "nonconform";
    }
}

// Parses lines [begin, end) into a Cert. On failure returns an error text.
[[nodiscard]] std::optional<std::string> parse(const std::vector<std::string>& L, Cert& c) {
    std::size_t i = 0;
    auto next = [&]() -> const std::string* { return i < L.size() ? &L[i++] : nullptr; };
    auto expect_key = [&](const char* key, std::string& out) -> std::optional<std::string> {
        const std::string* l = next();
        if (!l) return std::string("missing key `") + key + "`";
        auto v = take(*l, key);
        if (!v) return std::string("expected key `") + key + "`, got `" + *l + "`";
        out = *v;
        return std::nullopt;
    };
    const std::string* h = next();
    if (!h || *h != "sounio-judgement v1") return "unknown or missing header (want `sounio-judgement v1`)";
    if (auto e = expect_key("rule", c.rule)) return e;
    if (c.rule != "simple-acceptance" && c.rule != "guarded-acceptance") return "unknown rule `" + c.rule + "`";
    if (auto e = expect_key("item", c.item)) return e;
    if (auto e = expect_key("target", c.target)) return e;
    if (c.item.empty() || c.target.empty()) return "empty item or target";
    if (auto e = expect_key("admissibility", c.admissibility)) return e;
    if (c.admissibility != "entailed-at-compile-time") return "unknown admissibility `" + c.admissibility + "`";
    std::string tn;
    if (auto e = expect_key("theory", tn)) return e;
    std::int64_t tcount = 0;
    if (!parse_i64(tn, tcount) || tcount < 0 || tcount > 96) return "bad theory count `" + tn + "`";
    for (std::int64_t k = 0; k < tcount; ++k) {
        const std::string* l = next();
        if (!l) return "theory declares " + tn + " lines: certificate ends early";
        c.theory.push_back(*l);
    }
    if (auto e = expect_key("digest", c.digest)) return e;
    std::string dn;
    if (auto e = expect_key("derivation", dn)) return e;
    std::int64_t n = 0;
    if (!parse_i64(dn, n) || n < 0 || n > 48) return "bad derivation count `" + dn + "`";
    c.deriv_n = static_cast<long>(n);
    for (std::int64_t k = 0; k < n; ++k) {
        std::string st;
        if (auto e = expect_key("step", st)) return "derivation declares " + dn + " steps: " + *e;
        c.steps.push_back(st);
    }
    const char* dkeys[6] = {"y", "u", "U_k2", "lo", "hi", "w"};
    for (int k = 0; k < 6; ++k) {
        std::string v;
        if (auto e = expect_key(dkeys[k], v)) return e;
        if (!parse_dec(v, c.dec[k])) return std::string("bad decimal for ") + dkeys[k] + ": `" + v + "`";
    }
    const char* bkeys[5] = {"y_bits", "u_bits", "lo_bits", "hi_bits", "w_bits"};
    for (int k = 0; k < 5; ++k) {
        std::string v;
        if (auto e = expect_key(bkeys[k], v)) return e;
        if (!parse_i64(v, c.bits[k])) return std::string("bad integer for ") + bkeys[k] + ": `" + v + "`";
    }
    if (auto e = expect_key("outcome", c.outcome)) return e;
    if (i != L.size()) return "trailing content after `outcome`: `" + L[i] + "`";
    return std::nullopt;
}

// Duplicate-key and whole-certificate checks that parse() cannot see.
[[nodiscard]] std::optional<std::string> verify(const Cert& c, std::string& note) {
    const double v[5] = {std::bit_cast<double>(c.bits[0]), std::bit_cast<double>(c.bits[1]),
                         std::bit_cast<double>(c.bits[2]), std::bit_cast<double>(c.bits[3]),
                         std::bit_cast<double>(c.bits[4])};
    const int rule = c.rule == "guarded-acceptance" ? 1 : 0;
    const int want = decide(v[0], v[1], v[2], v[3], v[4], rule);
    if (c.outcome != outcome_text(want))
        return "outcome `" + c.outcome + "` but the recomputed decision is `" + outcome_text(want) + "`";
    // The decimal lines are printed to 6 places: they must agree with the exact bits
    // (a finite reference requires a finite decimal within tolerance).
    // (Order in dec[]: y u U_k2 lo hi w; bits[]: y u lo hi w.)
    const double ref[6] = {v[0], v[1], 2.0 * v[1], v[2], v[3], v[4]};
    const char* names[6] = {"y", "u", "U_k2", "lo", "hi", "w"};
    for (int k = 0; k < 6; ++k) {
        if (!std::isfinite(ref[k])) continue;  // text form of non-finite values is not specified
        // Contract: |decimal - exact| <= 1e-6 + 1e-9*|exact| (the kernel prints 6 places;
        // the relative term absorbs rounding at large magnitude). Written as a negated <=
        // so that a NaN decimal (strtod accepts "nan") fails instead of slipping through.
        const double tol = 1.0e-6 + 1.0e-9 * std::fabs(ref[k]);
        if (!(std::fabs(c.dec[k] - ref[k]) <= tol))
            return std::string("decimal line `") + names[k] + "` disagrees with its exact bits";
    }
    if (want == 3 && c.deriv_n != 0) return "refused decision must carry an empty derivation";
    if (want == 3 && !c.theory.empty()) return "refused decision must carry an empty theory";
    // Theory block (S3b): line grammar and the digest over the exact bytes.
    std::string pre;
    for (const std::string& t : c.theory) {
        if (!(starts_with(t, "ontology ") || starts_with(t, "axiom ") || starts_with(t, "fresh ")))
            return "malformed theory line `" + t + "`";
        pre += t;
        pre.push_back('\n');
    }
    if (c.digest != "sha256 " + sha256_hex(pre))
        return "theory digest does not match the theory lines (want sha256 " + sha256_hex(pre) + ")";
    if (c.deriv_n > 0 && c.theory.empty() && c.steps.size() > 0) {
        bool needs = false;
        for (const std::string& s : c.steps) if (s.find("  by INIT") == std::string::npos) needs = true;
        if (needs) return "derivation cites source axioms but the theory is empty";
    }
    if (c.deriv_n > 0) {
        for (const std::string& s : c.steps) {
            if (!(starts_with(s, "S(") || starts_with(s, "R("))) return "malformed derivation step `" + s + "`";
            if (s.find(" by ") == std::string::npos) return "derivation step without a rule name: `" + s + "`";
            if (s.find("  by INIT") != std::string::npos) {
                // INIT is the reflexive start: S(A ⊑ A), no source axiom.
                const std::string sep = " \xE2\x8A\x91 ";
                const auto p = s.find(sep);
                const auto q = s.find(")  by INIT");
                if (!starts_with(s, "S(") || p == std::string::npos || q == std::string::npos || p > q ||
                    s.substr(2, p - 2) != s.substr(p + sep.size(), q - p - sep.size()) || s.size() != q + std::string(")  by INIT").size())
                    return "malformed INIT step `" + s + "`";
                continue;
            }
            if (s.find(" from ") == std::string::npos) return "derivation step without a source: `" + s + "`";
        }
        const std::string concl = "S(" + c.item + " \xE2\x8A\x91 " + c.target + ")";
        if (!starts_with(c.steps.back(), concl + " "))
            return "last derivation step does not conclude `" + concl + "`";
        note = "derivation shape-checked only (" + std::to_string(c.deriv_n) +
               " steps; theory carried and digest checked; replay of the steps is slice S3b-2)";
    } else {
        note = "derivation not carried (direct admissibility); entailment not checked (slice S3b)";
    }
    return std::nullopt;
}

int check_block(const std::vector<std::string>& L, int index) {
    Cert c;
    std::string note;
    if (auto e = parse(L, c)) {
        std::printf("REJECT[%d]: %s\n", index, e->c_str());
        return 1;
    }
    if (auto e = verify(c, note)) {
        std::printf("REJECT[%d]: %s\n", index, e->c_str());
        return 1;
    }
    std::printf("ACCEPT[%d]: %s %s as %s -> %s; %s\n", index, c.rule.c_str(), c.item.c_str(),
                c.target.c_str(), c.outcome.c_str(), note.c_str());
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    bool extract = false;
    const char* path = nullptr;
    for (int a = 1; a < argc; ++a) {
        if (std::string(argv[a]) == "--extract") extract = true;
        else if (!path) path = argv[a];
        else { std::fprintf(stderr, "usage: check_cert [--extract] FILE\n"); return 2; }
    }
    if (!path) { std::fprintf(stderr, "usage: check_cert [--extract] FILE\n"); return 2; }
    std::ifstream in(path, std::ios::binary);
    if (!in) { std::fprintf(stderr, "cannot read %s\n", path); return 2; }
    std::vector<std::string> all;
    for (std::string l; std::getline(in, l);) all.push_back(l);
    if (!extract) {
        while (!all.empty() && all.back().empty()) all.pop_back();
        // Duplicate keys show up as the wrong key at a fixed position, so parse() rejects them.
        return check_block(all, 0);
    }
    int rc = 0, n = 0;
    for (std::size_t i = 0; i < all.size(); ++i) {
        if (all[i] != "sounio-judgement v1") continue;
        std::size_t j = i;
        while (j < all.size() && !starts_with(all[j], "outcome ")) ++j;
        if (j == all.size()) {  // header without an outcome line: a truncated certificate
            std::vector<std::string> blk(all.begin() + static_cast<long>(i), all.end());
            rc |= check_block(blk, n++);
            break;
        }
        std::vector<std::string> blk(all.begin() + static_cast<long>(i), all.begin() + static_cast<long>(j) + 1);
        rc |= check_block(blk, n++);
        i = j;
    }
    if (n == 0) { std::fprintf(stderr, "no certificate found\n"); return 2; }
    std::printf("%d certificate(s), %s\n", n, rc == 0 ? "all accepted" : "REJECTED");
    return rc;
}
