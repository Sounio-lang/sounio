// tools/c3_cose/cose_c3_twin.cpp
// Independent C++23 diversity twin for BRIEF C3:
//   - Strict RFC 8949 deterministic CBOR decoder & canonical COSE_Sign1 assembler
//   - RFC 9052 + draft-ietf-cose-sphincs-plus-11 + C3 exact profile validator
//   - Standalone FIPS 180-4 SHA-256
//   - Standalone FIPS 205 SLH-DSA-SHA2-128s pure-mode verifier (empty context)
// Written directly from RFC 8949, RFC 9052, FIPS 180-4, FIPS 205, and
// draft-ietf-cose-sphincs-plus-11 (not a port of Sounio code).
// Uses ONLY the C++23 standard library.

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace c3_twin {

using Bytes = std::vector<std::uint8_t>;

inline constexpr std::size_t kMaxCoseObjectBytes = 69632;
inline constexpr std::size_t kSlhN = 16;
inline constexpr std::size_t kSlhH = 63;
inline constexpr std::size_t kSlhD = 7;
inline constexpr std::size_t kSlhHp = 9;
inline constexpr std::size_t kSlhA = 12;
inline constexpr std::size_t kSlhK = 14;
inline constexpr std::size_t kSlhLen1 = 32;
inline constexpr std::size_t kSlhLen2 = 3;
inline constexpr std::size_t kSlhLen = 35;
inline constexpr std::size_t kSlhM = 30;
inline constexpr std::size_t kSlhPkBytes = 32;
inline constexpr std::size_t kSlhSigBytes = 7856;
inline constexpr std::size_t kKidBytes = 16;

// ============================================================================
// Hex utilities
// ============================================================================

inline int hex_nibble(char c) noexcept {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

std::optional<Bytes> from_hex(std::string_view hex) {
    if ((hex.size() & 1U) != 0U) return std::nullopt;
    Bytes out;
    out.resize(hex.size() / 2);
    for (std::size_t i = 0; i < out.size(); ++i) {
        const int hi = hex_nibble(hex[2 * i]);
        const int lo = hex_nibble(hex[2 * i + 1]);
        if (hi < 0 || lo < 0) return std::nullopt;
        out[i] = static_cast<std::uint8_t>((hi << 4) | lo);
    }
    return out;
}

std::string to_hex(std::span<const std::uint8_t> data) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.resize(data.size() * 2);
    for (std::size_t i = 0; i < data.size(); ++i) {
        out[2 * i] = kHex[(data[i] >> 4U) & 0x0FU];
        out[2 * i + 1] = kHex[data[i] & 0x0FU];
    }
    return out;
}

std::vector<std::string_view> split_tabs(std::string_view line) {
    std::vector<std::string_view> out;
    std::size_t pos = 0;
    while (pos <= line.size()) {
        const std::size_t tab = line.find('\t', pos);
        if (tab == std::string_view::npos) {
            out.emplace_back(line.substr(pos));
            break;
        }
        out.emplace_back(line.substr(pos, tab - pos));
        pos = tab + 1;
    }
    return out;
}

// ============================================================================
// Standalone FIPS 180-4 SHA-256 (streaming)
// ============================================================================

struct Sha256 {
    static constexpr std::array<std::uint32_t, 64> K = {
        0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U,
        0x3956c25bU, 0x59f111f1U, 0x923f82a4U, 0xab1c5ed5U,
        0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U,
        0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U,
        0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU,
        0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
        0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U,
        0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U,
        0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U,
        0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U,
        0xa2bfe8a1U, 0xa81a664bU, 0xc24b8b70U, 0xc76c51a3U,
        0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
        0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U,
        0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
        0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U,
        0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U
    };

    std::array<std::uint32_t, 8> h{
        0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
        0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U
    };
    std::array<std::uint8_t, 64> buf{};
    std::size_t buf_len = 0;
    std::uint64_t total_len = 0;

    static void compress(std::array<std::uint32_t, 8>& state, const std::uint8_t* blk) noexcept {
        std::array<std::uint32_t, 64> w{};
        for (std::size_t i = 0; i < 16; ++i) {
            const std::size_t j = i * 4;
            w[i] = (static_cast<std::uint32_t>(blk[j]) << 24) |
                   (static_cast<std::uint32_t>(blk[j + 1]) << 16) |
                   (static_cast<std::uint32_t>(blk[j + 2]) << 8) |
                   static_cast<std::uint32_t>(blk[j + 3]);
        }
        for (std::size_t t = 16; t < 64; ++t) {
            const std::uint32_t s0 = std::rotr(w[t - 15], 7) ^ std::rotr(w[t - 15], 18) ^ (w[t - 15] >> 3);
            const std::uint32_t s1 = std::rotr(w[t - 2], 17) ^ std::rotr(w[t - 2], 19) ^ (w[t - 2] >> 10);
            w[t] = w[t - 16] + s0 + w[t - 7] + s1;
        }
        auto [a, b, c, d, e, f, g, hh] = state;
        for (std::size_t r = 0; r < 64; ++r) {
            const std::uint32_t S1 = std::rotr(e, 6) ^ std::rotr(e, 11) ^ std::rotr(e, 25);
            const std::uint32_t ch = (e & f) ^ ((~e) & g);
            const std::uint32_t t1 = hh + S1 + ch + K[r] + w[r];
            const std::uint32_t S0 = std::rotr(a, 2) ^ std::rotr(a, 13) ^ std::rotr(a, 22);
            const std::uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const std::uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        state[0] += a; state[1] += b; state[2] += c; state[3] += d;
        state[4] += e; state[5] += f; state[6] += g; state[7] += hh;
    }

    void update(std::span<const std::uint8_t> data) noexcept {
        total_len += data.size();
        std::size_t off = 0;
        if (buf_len > 0) {
            const std::size_t take = std::min(64 - buf_len, data.size());
            std::memcpy(buf.data() + buf_len, data.data(), take);
            buf_len += take;
            off += take;
            if (buf_len == 64) {
                compress(h, buf.data());
                buf_len = 0;
            }
        }
        while (off + 64 <= data.size()) {
            compress(h, data.data() + off);
            off += 64;
        }
        if (off < data.size()) {
            buf_len = data.size() - off;
            std::memcpy(buf.data(), data.data() + off, buf_len);
        }
    }

    void update_byte(std::uint8_t b) noexcept {
        update(std::span<const std::uint8_t>(&b, 1));
    }

    void update_zeros(std::size_t count) noexcept {
        static constexpr std::array<std::uint8_t, 64> kZeros{};
        while (count > 0) {
            const std::size_t chunk = std::min(count, kZeros.size());
            update(std::span<const std::uint8_t>(kZeros.data(), chunk));
            count -= chunk;
        }
    }

    std::array<std::uint8_t, 32> finish() noexcept {
        const std::uint64_t bit_len = total_len * 8ULL;
        buf[buf_len++] = 0x80U;
        if (buf_len > 56) {
            std::memset(buf.data() + buf_len, 0, 64 - buf_len);
            compress(h, buf.data());
            buf_len = 0;
        }
        std::memset(buf.data() + buf_len, 0, 56 - buf_len);
        for (int i = 0; i < 8; ++i) {
            buf[56 + i] = static_cast<std::uint8_t>((bit_len >> (56 - 8 * i)) & 0xFFU);
        }
        compress(h, buf.data());

        std::array<std::uint8_t, 32> out{};
        for (std::size_t i = 0; i < 8; ++i) {
            out[4 * i + 0] = static_cast<std::uint8_t>((h[i] >> 24) & 0xFFU);
            out[4 * i + 1] = static_cast<std::uint8_t>((h[i] >> 16) & 0xFFU);
            out[4 * i + 2] = static_cast<std::uint8_t>((h[i] >> 8) & 0xFFU);
            out[4 * i + 3] = static_cast<std::uint8_t>(h[i] & 0xFFU);
        }
        return out;
    }

    static std::array<std::uint8_t, 32> digest(std::span<const std::uint8_t> msg) noexcept {
        Sha256 s;
        s.update(msg);
        return s.finish();
    }
};

// ============================================================================
// Strict RFC 8949 Canonical CBOR Decoder & Encoder
// ============================================================================

struct CborSimple { enum class Kind { False, True, Null } kind; };
struct CborUInt { std::uint64_t val; };
struct CborNInt { std::uint64_t raw; };
struct CborBstr { Bytes bytes; };
struct CborTstr { std::string text; };

struct CborNode;
using CborArray = std::vector<CborNode>;
using CborMap = std::vector<std::pair<CborNode, CborNode>>;
struct CborTag18 { std::vector<CborNode> inner; };

struct CborNode {
    std::variant<
        CborSimple,
        CborUInt,
        CborNInt,
        CborBstr,
        CborTstr,
        CborArray,
        CborMap,
        CborTag18
    > v;
};

bool is_valid_utf8(std::span<const std::uint8_t> s) noexcept {
    std::size_t i = 0;
    while (i < s.size()) {
        const std::uint8_t b0 = s[i];
        if (b0 <= 0x7FU) {
            ++i;
        } else if (b0 >= 0xC2U && b0 <= 0xDFU) {
            if (i + 2 > s.size()) return false;
            if ((s[i + 1] & 0xC0U) != 0x80U) return false;
            i += 2;
        } else if (b0 >= 0xE0U && b0 <= 0xEFU) {
            if (i + 3 > s.size()) return false;
            const std::uint8_t b1 = s[i + 1];
            const std::uint8_t b2 = s[i + 2];
            if ((b1 & 0xC0U) != 0x80U || (b2 & 0xC0U) != 0x80U) return false;
            if (b0 == 0xE0U && b1 < 0xA0U) return false;
            if (b0 == 0xEDU && b1 > 0x9FU) return false;
            i += 3;
        } else if (b0 >= 0xF0U && b0 <= 0xF4U) {
            if (i + 4 > s.size()) return false;
            const std::uint8_t b1 = s[i + 1];
            const std::uint8_t b2 = s[i + 2];
            const std::uint8_t b3 = s[i + 3];
            if ((b1 & 0xC0U) != 0x80U || (b2 & 0xC0U) != 0x80U || (b3 & 0xC0U) != 0x80U) return false;
            if (b0 == 0xF0U && b1 < 0x90U) return false;
            if (b0 == 0xF4U && b1 > 0x8FU) return false;
            i += 4;
        } else {
            return false;
        }
    }
    return true;
}

int compare_spans(std::span<const std::uint8_t> a, std::span<const std::uint8_t> b) noexcept {
    const std::size_t n = std::min(a.size(), b.size());
    for (std::size_t i = 0; i < n; ++i) {
        if (a[i] < b[i]) return -1;
        if (a[i] > b[i]) return 1;
    }
    if (a.size() < b.size()) return -1;
    if (a.size() > b.size()) return 1;
    return 0;
}

struct Frame {
    std::uint8_t kind = 0; // 4=array, 5=map, 6=tag18
    std::size_t count = 0;
    std::size_t start_pos = 0;
    CborNode container;
    bool have_key = false;
    CborNode pending_key;
    std::pair<std::size_t, std::size_t> prev_key_span{0, 0};
    bool have_prev_key_span = false;
};

std::optional<CborNode> decode_canonical_cbor(
    std::span<const std::uint8_t> input,
    bool allow_root_tag18
) {
    if (input.empty() || input.size() > kMaxCoseObjectBytes) return std::nullopt;
    std::size_t pos = 0;
    const std::size_t n = input.size();

    auto read_head = [&](std::uint8_t& major, std::uint64_t& arg) -> bool {
        if (pos >= n) return false;
        const std::uint8_t ib = input[pos++];
        major = (ib >> 5U) & 0x07U;
        const std::uint8_t ai = ib & 0x1FU;
        if (ai >= 28U) return false; // reserved 28..30 or indefinite 31
        if (major == 7U) {
            if (ai == 20U || ai == 21U || ai == 22U) {
                arg = ai;
                return true;
            }
            return false;
        }
        if (ai < 24U) {
            arg = ai;
            return true;
        }
        if (ai == 24U) {
            if (pos + 1 > n) return false;
            arg = input[pos++];
            return arg >= 24U;
        }
        if (ai == 25U) {
            if (pos + 2 > n) return false;
            arg = (static_cast<std::uint64_t>(input[pos]) << 8) | input[pos + 1];
            pos += 2;
            return arg > 0xFFULL;
        }
        if (ai == 26U) {
            if (pos + 4 > n) return false;
            arg = (static_cast<std::uint64_t>(input[pos]) << 24) |
                  (static_cast<std::uint64_t>(input[pos + 1]) << 16) |
                  (static_cast<std::uint64_t>(input[pos + 2]) << 8) |
                  static_cast<std::uint64_t>(input[pos + 3]);
            pos += 4;
            return arg > 0xFFFFULL;
        }
        if (pos + 8 > n) return false;
        arg = 0;
        for (int k = 0; k < 8; ++k) {
            arg = (arg << 8) | input[pos++];
        }
        return arg > 0xFFFFFFFFULL;
    };

    std::vector<Frame> stack;
    std::optional<CborNode> root;

    while (true) {
        const std::size_t item_start = pos;
        std::uint8_t major = 0;
        std::uint64_t arg = 0;
        if (!read_head(major, arg)) return std::nullopt;

        std::optional<CborNode> completed;
        if (major == 0U) {
            completed = CborNode{CborUInt{arg}};
        } else if (major == 1U) {
            completed = CborNode{CborNInt{arg}};
        } else if (major == 2U) {
            if (arg > n - pos) return std::nullopt;
            const std::size_t len = static_cast<std::size_t>(arg);
            Bytes b(input.begin() + static_cast<std::ptrdiff_t>(pos),
                    input.begin() + static_cast<std::ptrdiff_t>(pos + len));
            pos += len;
            completed = CborNode{CborBstr{std::move(b)}};
        } else if (major == 3U) {
            if (arg > n - pos) return std::nullopt;
            const std::size_t len = static_cast<std::size_t>(arg);
            auto sp = input.subspan(pos, len);
            if (!is_valid_utf8(sp)) return std::nullopt;
            std::string txt(reinterpret_cast<const char*>(sp.data()), len);
            pos += len;
            completed = CborNode{CborTstr{std::move(txt)}};
        } else if (major == 4U) {
            if (arg > n - pos) return std::nullopt;
            const std::size_t cnt = static_cast<std::size_t>(arg);
            if (cnt == 0U) {
                completed = CborNode{CborArray{}};
            } else {
                Frame f;
                f.kind = 4;
                f.count = cnt;
                f.start_pos = item_start;
                CborArray arr;
                arr.reserve(cnt);
                f.container = CborNode{std::move(arr)};
                stack.push_back(std::move(f));
            }
        } else if (major == 5U) {
            if (arg > (n - pos) / 2U) return std::nullopt;
            const std::size_t cnt = static_cast<std::size_t>(arg);
            if (cnt == 0U) {
                completed = CborNode{CborMap{}};
            } else {
                Frame f;
                f.kind = 5;
                f.count = cnt;
                f.start_pos = item_start;
                CborMap mp;
                mp.reserve(cnt);
                f.container = CborNode{std::move(mp)};
                stack.push_back(std::move(f));
            }
        } else if (major == 6U) {
            if (!allow_root_tag18 || !stack.empty() || arg != 18ULL) return std::nullopt;
            Frame f;
            f.kind = 6;
            f.count = 1;
            f.start_pos = item_start;
            f.container = CborNode{CborTag18{}};
            stack.push_back(std::move(f));
        } else {
            if (arg == 20ULL) completed = CborNode{CborSimple{CborSimple::Kind::False}};
            else if (arg == 21ULL) completed = CborNode{CborSimple{CborSimple::Kind::True}};
            else if (arg == 22ULL) completed = CborNode{CborSimple{CborSimple::Kind::Null}};
            else return std::nullopt;
        }

        std::size_t finished_start = item_start;
        while (completed.has_value()) {
            if (stack.empty()) {
                root = std::move(completed);
                break;
            }
            auto& top = stack.back();
            if (top.kind == 4) {
                auto& arr = std::get<CborArray>(top.container.v);
                arr.push_back(std::move(*completed));
                completed.reset();
                if (arr.size() == top.count) {
                    completed = std::move(top.container);
                    finished_start = top.start_pos;
                    stack.pop_back();
                }
            } else if (top.kind == 5) {
                if (!top.have_key) {
                    const std::size_t klen = pos - finished_start;
                    const auto cur = input.subspan(finished_start, klen);
                    if (top.have_prev_key_span) {
                        const auto prev = input.subspan(top.prev_key_span.first, top.prev_key_span.second);
                        if (compare_spans(prev, cur) >= 0) return std::nullopt;
                    }
                    top.prev_key_span = {finished_start, klen};
                    top.have_prev_key_span = true;
                    top.pending_key = std::move(*completed);
                    top.have_key = true;
                    completed.reset();
                } else {
                    auto& mp = std::get<CborMap>(top.container.v);
                    mp.emplace_back(std::move(top.pending_key), std::move(*completed));
                    top.have_key = false;
                    completed.reset();
                    if (mp.size() == top.count) {
                        completed = std::move(top.container);
                        finished_start = top.start_pos;
                        stack.pop_back();
                    }
                }
            } else {
                auto& tg = std::get<CborTag18>(top.container.v);
                tg.inner.push_back(std::move(*completed));
                completed = std::move(top.container);
                finished_start = top.start_pos;
                stack.pop_back();
            }
        }
        if (root.has_value()) break;
    }

    if (pos != n) return std::nullopt;
    return root;
}

void push_head(Bytes& out, std::uint8_t major, std::uint64_t val) {
    const std::uint8_t pfx = static_cast<std::uint8_t>((major & 0x07U) << 5U);
    if (val < 24ULL) {
        out.push_back(static_cast<std::uint8_t>(pfx | val));
    } else if (val <= 0xFFULL) {
        out.push_back(static_cast<std::uint8_t>(pfx | 24U));
        out.push_back(static_cast<std::uint8_t>(val));
    } else if (val <= 0xFFFFULL) {
        out.push_back(static_cast<std::uint8_t>(pfx | 25U));
        out.push_back(static_cast<std::uint8_t>(val >> 8));
        out.push_back(static_cast<std::uint8_t>(val & 0xFFU));
    } else if (val <= 0xFFFFFFFFULL) {
        out.push_back(static_cast<std::uint8_t>(pfx | 26U));
        for (int s = 24; s >= 0; s -= 8) out.push_back(static_cast<std::uint8_t>((val >> s) & 0xFFU));
    } else {
        out.push_back(static_cast<std::uint8_t>(pfx | 27U));
        for (int s = 56; s >= 0; s -= 8) out.push_back(static_cast<std::uint8_t>((val >> s) & 0xFFU));
    }
}

Bytes assemble_cose_sign1(
    std::span<const std::uint8_t> prot,
    std::span<const std::uint8_t> payload,
    std::span<const std::uint8_t> sig
) {
    Bytes out;
    out.reserve(16 + prot.size() + payload.size() + sig.size());
    push_head(out, 6, 18);
    push_head(out, 4, 4);
    push_head(out, 2, prot.size());
    out.insert(out.end(), prot.begin(), prot.end());
    push_head(out, 5, 0); // unprotected = {}
    push_head(out, 2, payload.size());
    out.insert(out.end(), payload.begin(), payload.end());
    push_head(out, 2, sig.size());
    out.insert(out.end(), sig.begin(), sig.end());
    return out;
}

Bytes build_sig_structure(
    std::span<const std::uint8_t> prot,
    std::span<const std::uint8_t> aad,
    std::span<const std::uint8_t> payload
) {
    Bytes out;
    out.reserve(32 + prot.size() + aad.size() + payload.size());
    push_head(out, 4, 4);
    static constexpr std::string_view kSig1 = "Signature1";
    push_head(out, 3, kSig1.size());
    out.insert(out.end(), kSig1.begin(), kSig1.end());
    push_head(out, 2, prot.size());
    out.insert(out.end(), prot.begin(), prot.end());
    push_head(out, 2, aad.size());
    out.insert(out.end(), aad.begin(), aad.end());
    push_head(out, 2, payload.size());
    out.insert(out.end(), payload.begin(), payload.end());
    return out;
}

// ============================================================================
// Standalone FIPS 205 SLH-DSA-SHA2-128s Pure-Mode Verifier (empty context)
// ============================================================================

struct Adrs {
    std::array<std::uint8_t, 32> raw{};

    void set_layer_address(std::uint32_t layer) noexcept {
        raw[0] = static_cast<std::uint8_t>(layer >> 24);
        raw[1] = static_cast<std::uint8_t>(layer >> 16);
        raw[2] = static_cast<std::uint8_t>(layer >> 8);
        raw[3] = static_cast<std::uint8_t>(layer);
    }

    void set_tree_address(std::uint64_t tree) noexcept {
        std::memset(raw.data() + 4, 0, 4); // upper 4 of 12 bytes = 0 (h-h' = 54 bits)
        for (int i = 0; i < 8; ++i) {
            raw[8 + i] = static_cast<std::uint8_t>((tree >> (56 - 8 * i)) & 0xFFU);
        }
    }

    void set_type_and_clear(std::uint32_t type) noexcept {
        std::memset(raw.data() + 16, 0, 16);
        raw[16] = static_cast<std::uint8_t>(type >> 24);
        raw[17] = static_cast<std::uint8_t>(type >> 16);
        raw[18] = static_cast<std::uint8_t>(type >> 8);
        raw[19] = static_cast<std::uint8_t>(type);
    }

    void set_key_pair_address(std::uint32_t kp) noexcept {
        raw[20] = static_cast<std::uint8_t>(kp >> 24);
        raw[21] = static_cast<std::uint8_t>(kp >> 16);
        raw[22] = static_cast<std::uint8_t>(kp >> 8);
        raw[23] = static_cast<std::uint8_t>(kp);
    }

    void set_chain_or_tree_height(std::uint32_t v) noexcept {
        raw[24] = static_cast<std::uint8_t>(v >> 24);
        raw[25] = static_cast<std::uint8_t>(v >> 16);
        raw[26] = static_cast<std::uint8_t>(v >> 8);
        raw[27] = static_cast<std::uint8_t>(v);
    }

    void set_hash_or_tree_index(std::uint32_t v) noexcept {
        raw[28] = static_cast<std::uint8_t>(v >> 24);
        raw[29] = static_cast<std::uint8_t>(v >> 16);
        raw[30] = static_cast<std::uint8_t>(v >> 8);
        raw[31] = static_cast<std::uint8_t>(v);
    }

    // Compressed 22-byte ADRS^c (FIPS 205 Section 11.2):
    //   raw[3] || raw[8..16) || raw[19] || raw[20..32)
    std::array<std::uint8_t, 22> compress22() const noexcept {
        std::array<std::uint8_t, 22> c{};
        c[0] = raw[3];
        std::memcpy(c.data() + 1, raw.data() + 8, 8);
        c[9] = raw[19];
        std::memcpy(c.data() + 10, raw.data() + 20, 12);
        return c;
    }
};

using Block16 = std::array<std::uint8_t, kSlhN>;

Block16 sha2_t(
    std::span<const std::uint8_t, kSlhN> pk_seed,
    const Adrs& adrs,
    std::span<const std::uint8_t> m
) noexcept {
    Sha256 s;
    s.update(pk_seed);
    s.update_zeros(64 - kSlhN);
    const auto ac = adrs.compress22();
    s.update(ac);
    s.update(m);
    const auto dig = s.finish();
    Block16 out{};
    std::memcpy(out.data(), dig.data(), kSlhN);
    return out;
}

Block16 sha2_h(
    std::span<const std::uint8_t, kSlhN> pk_seed,
    const Adrs& adrs,
    std::span<const std::uint8_t, kSlhN> left,
    std::span<const std::uint8_t, kSlhN> right
) noexcept {
    Sha256 s;
    s.update(pk_seed);
    s.update_zeros(64 - kSlhN);
    const auto ac = adrs.compress22();
    s.update(ac);
    s.update(left);
    s.update(right);
    const auto dig = s.finish();
    Block16 out{};
    std::memcpy(out.data(), dig.data(), kSlhN);
    return out;
}

Block16 wots_pk_from_sig(
    std::span<const std::uint8_t> wots_sig,
    std::span<const std::uint8_t, kSlhN> msg_bytes,
    std::span<const std::uint8_t, kSlhN> pk_seed,
    Adrs adrs
) noexcept {
    std::array<std::uint32_t, kSlhLen> msg{};
    std::uint32_t csum = 0;
    for (std::size_t i = 0; i < kSlhN; ++i) {
        const std::uint32_t hi = (msg_bytes[i] >> 4U) & 0x0FU;
        const std::uint32_t lo = msg_bytes[i] & 0x0FU;
        msg[2 * i] = hi;
        msg[2 * i + 1] = lo;
        csum += (15U - hi) + (15U - lo);
    }
    const std::uint32_t csum_shifted = csum << 4U;
    msg[32] = (csum_shifted >> 12U) & 0x0FU;
    msg[33] = (csum_shifted >> 8U) & 0x0FU;
    msg[34] = (csum_shifted >> 4U) & 0x0FU;

    std::array<std::uint8_t, kSlhLen * kSlhN> tmp{};
    for (std::size_t i = 0; i < kSlhLen; ++i) {
        adrs.set_chain_or_tree_height(static_cast<std::uint32_t>(i));
        Block16 cur{};
        std::memcpy(cur.data(), wots_sig.data() + i * kSlhN, kSlhN);
        for (std::uint32_t j = msg[i]; j < 15U; ++j) {
            adrs.set_hash_or_tree_index(j);
            cur = sha2_t(pk_seed, adrs, cur);
        }
        std::memcpy(tmp.data() + i * kSlhN, cur.data(), kSlhN);
    }

    Adrs pk_adrs = adrs;
    const std::uint32_t kp = (static_cast<std::uint32_t>(adrs.raw[20]) << 24) |
                             (static_cast<std::uint32_t>(adrs.raw[21]) << 16) |
                             (static_cast<std::uint32_t>(adrs.raw[22]) << 8) |
                             static_cast<std::uint32_t>(adrs.raw[23]);
    pk_adrs.set_type_and_clear(1U); // WOTS_PK
    pk_adrs.set_key_pair_address(kp);
    return sha2_t(pk_seed, pk_adrs, tmp);
}

Block16 xmss_pk_from_sig(
    std::uint32_t idx,
    std::span<const std::uint8_t> xmss_sig,
    std::span<const std::uint8_t, kSlhN> msg_bytes,
    std::span<const std::uint8_t, kSlhN> pk_seed,
    Adrs adrs
) noexcept {
    adrs.set_type_and_clear(0U); // WOTS_HASH
    adrs.set_key_pair_address(idx);
    Block16 node = wots_pk_from_sig(xmss_sig.subspan(0, kSlhLen * kSlhN), msg_bytes, pk_seed, adrs);

    adrs.set_type_and_clear(2U); // TREE
    const std::size_t auth_off = kSlhLen * kSlhN;
    for (std::uint32_t k = 0; k < kSlhHp; ++k) {
        adrs.set_chain_or_tree_height(k + 1U);
        adrs.set_hash_or_tree_index(idx >> (k + 1U));
        std::span<const std::uint8_t, kSlhN> auth(xmss_sig.data() + auth_off + k * kSlhN, kSlhN);
        if (((idx >> k) & 1U) == 0U) {
            node = sha2_h(pk_seed, adrs, node, auth);
        } else {
            node = sha2_h(pk_seed, adrs, auth, node);
        }
    }
    return node;
}

Block16 fors_pk_from_sig(
    std::span<const std::uint8_t> fors_sig,
    std::span<const std::uint8_t, 21> md,
    std::span<const std::uint8_t, kSlhN> pk_seed,
    Adrs adrs
) noexcept {
    std::array<std::uint32_t, kSlhK> indices{};
    std::size_t in_idx = 0;
    std::uint32_t bits = 0;
    std::uint32_t acc = 0;
    for (std::size_t i = 0; i < kSlhK; ++i) {
        while (bits < kSlhA) {
            acc = (acc << 8U) | md[in_idx++];
            bits += 8U;
        }
        bits -= kSlhA;
        indices[i] = (acc >> bits) & 0xFFFU;
    }

    const std::uint32_t kp = (static_cast<std::uint32_t>(adrs.raw[20]) << 24) |
                             (static_cast<std::uint32_t>(adrs.raw[21]) << 16) |
                             (static_cast<std::uint32_t>(adrs.raw[22]) << 8) |
                             static_cast<std::uint32_t>(adrs.raw[23]);

    std::array<std::uint8_t, kSlhK * kSlhN> roots{};
    const std::size_t elem_bytes = (1U + kSlhA) * kSlhN;
    for (std::size_t i = 0; i < kSlhK; ++i) {
        const auto elem = fors_sig.subspan(i * elem_bytes, elem_bytes);
        const std::uint32_t idx = indices[i];
        const std::uint32_t leaf_idx = (static_cast<std::uint32_t>(i) << 12U) + idx;

        adrs.set_type_and_clear(3U); // FORS_TREE
        adrs.set_key_pair_address(kp);
        adrs.set_chain_or_tree_height(0U);
        adrs.set_hash_or_tree_index(leaf_idx);
        Block16 node = sha2_t(pk_seed, adrs, elem.subspan(0, kSlhN));

        for (std::uint32_t j = 0; j < kSlhA; ++j) {
            adrs.set_chain_or_tree_height(j + 1U);
            adrs.set_hash_or_tree_index(leaf_idx >> (j + 1U));
            std::span<const std::uint8_t, kSlhN> auth(elem.data() + (1U + j) * kSlhN, kSlhN);
            if (((idx >> j) & 1U) == 0U) {
                node = sha2_h(pk_seed, adrs, node, auth);
            } else {
                node = sha2_h(pk_seed, adrs, auth, node);
            }
        }
        std::memcpy(roots.data() + i * kSlhN, node.data(), kSlhN);
    }

    Adrs root_adrs = adrs;
    root_adrs.set_type_and_clear(4U); // FORS_ROOTS
    root_adrs.set_key_pair_address(kp);
    return sha2_t(pk_seed, root_adrs, roots);
}

bool slh_verify_pure_empty_ctx(
    std::span<const std::uint8_t> msg,
    std::span<const std::uint8_t> sig,
    std::span<const std::uint8_t> pk
) noexcept {
    if (sig.size() != kSlhSigBytes || pk.size() != kSlhPkBytes) return false;
    std::span<const std::uint8_t, kSlhN> r(sig.data(), kSlhN);
    std::span<const std::uint8_t, kSlhN> pk_seed(pk.data(), kSlhN);
    std::span<const std::uint8_t, kSlhN> pk_root(pk.data() + kSlhN, kSlhN);

    // Pure mode with empty context string: M' = 0x00 || 0x00 || M
    Sha256 s_in;
    s_in.update(r);
    s_in.update(pk_seed);
    s_in.update(pk_root);
    s_in.update_byte(0x00U);
    s_in.update_byte(0x00U);
    s_in.update(msg);
    const auto inner = s_in.finish();

    Sha256 s_mgf;
    s_mgf.update(r);
    s_mgf.update(pk_seed);
    s_mgf.update(inner);
    s_mgf.update_zeros(4); // counter = 0x00000000 (m=30 <= 32)
    const auto digest = s_mgf.finish();

    std::span<const std::uint8_t, 21> md(digest.data(), 21);
    std::uint64_t idx_tree = 0;
    for (std::size_t i = 0; i < 7; ++i) {
        idx_tree = (idx_tree << 8U) | digest[21 + i];
    }
    idx_tree &= ((1ULL << 54U) - 1ULL);
    std::uint32_t idx_leaf = ((static_cast<std::uint32_t>(digest[28]) << 8U) | digest[29]) & 0x1FFU;

    Adrs adrs;
    adrs.set_tree_address(idx_tree);
    adrs.set_type_and_clear(3U); // FORS_TREE
    adrs.set_key_pair_address(idx_leaf);

    const std::size_t fors_bytes = kSlhK * (1U + kSlhA) * kSlhN; // 2912
    Block16 node = fors_pk_from_sig(sig.subspan(kSlhN, fors_bytes), md, pk_seed, adrs);

    const std::size_t xmss_bytes = (kSlhLen + kSlhHp) * kSlhN; // 704
    std::size_t ht_off = kSlhN + fors_bytes; // 2928
    for (std::uint32_t layer = 0; layer < kSlhD; ++layer) {
        if (layer > 0U) {
            idx_leaf = static_cast<std::uint32_t>(idx_tree & 0x1FFULL);
            idx_tree >>= 9U;
        }
        Adrs ht_adrs;
        ht_adrs.set_layer_address(layer);
        ht_adrs.set_tree_address(idx_tree);
        node = xmss_pk_from_sig(idx_leaf, sig.subspan(ht_off, xmss_bytes), node, pk_seed, ht_adrs);
        ht_off += xmss_bytes;
    }

    return std::memcmp(node.data(), pk_root.data(), kSlhN) == 0;
}

// ============================================================================
// C3 Profile Verification
// ============================================================================

struct VerifyOutcome {
    bool ok = false;
    std::uint64_t slh_calls = 0;
    std::string reason;
};

VerifyOutcome verify_c3_object(
    std::span<const std::uint8_t> cose_bytes,
    std::span<const std::uint8_t> aad_bytes,
    std::span<const std::uint8_t> pk_bytes
) {
    // 1. Size check
    if (cose_bytes.size() > kMaxCoseObjectBytes || aad_bytes.size() > kMaxCoseObjectBytes) {
        return {false, 0, "size"};
    }

    // 2. Canonical CBOR check
    auto root_opt = decode_canonical_cbor(cose_bytes, true);
    if (!root_opt) {
        return {false, 0, "cbor"};
    }

    // 3. Profile check
    const auto* root_tag = std::get_if<CborTag18>(&root_opt->v);
    if (!root_tag || root_tag->inner.size() != 1) {
        return {false, 0, "profile_root"};
    }
    const auto* arr = std::get_if<CborArray>(&root_tag->inner[0].v);
    if (!arr || arr->size() != 4) {
        return {false, 0, "profile_array"};
    }

    const auto* prot_bs = std::get_if<CborBstr>(&(*arr)[0].v);
    if (!prot_bs || prot_bs->bytes.empty()) {
        return {false, 0, "profile_protected_bstr"};
    }

    // Inner protected map must decode canonically with NO tag 18 allowed at its root.
    auto prot_opt = decode_canonical_cbor(prot_bs->bytes, false);
    if (!prot_opt) {
        return {false, 0, "cbor_protected"};
    }
    const auto* prot_map = std::get_if<CborMap>(&prot_opt->v);
    if (!prot_map || prot_map->size() != 2) {
        return {false, 0, "profile_protected_map"};
    }
    const auto* k0 = std::get_if<CborUInt>(&(*prot_map)[0].first.v);
    const auto* v0 = std::get_if<CborNInt>(&(*prot_map)[0].second.v);
    const auto* k1 = std::get_if<CborUInt>(&(*prot_map)[1].first.v);
    const auto* v1 = std::get_if<CborBstr>(&(*prot_map)[1].second.v);
    if (!k0 || k0->val != 1ULL) {
        return {false, 0, "profile_protected_key0"};
    }
    if (!v0 || v0->raw != 50ULL) { // -1 - 50 == -51
        return {false, 0, "profile_alg"};
    }
    if (!k1 || k1->val != 4ULL) {
        return {false, 0, "profile_protected_key1"};
    }
    if (!v1 || v1->bytes.size() != kKidBytes) {
        return {false, 0, "profile_kid_len"};
    }

    const auto* unprot_map = std::get_if<CborMap>(&(*arr)[1].v);
    if (!unprot_map || !unprot_map->empty()) {
        return {false, 0, "profile_unprotected"};
    }

    const auto* payload_bs = std::get_if<CborBstr>(&(*arr)[2].v);
    if (!payload_bs) {
        return {false, 0, "profile_payload"};
    }

    const auto* sig_bs = std::get_if<CborBstr>(&(*arr)[3].v);
    if (!sig_bs || sig_bs->bytes.size() != kSlhSigBytes) {
        return {false, 0, "profile_sig_len"};
    }

    // 4. PK length & kid == SHA-256(pk)[0..16]
    if (pk_bytes.size() != kSlhPkBytes) {
        return {false, 0, "pk_len"};
    }
    const auto pk_hash = Sha256::digest(pk_bytes);
    if (std::memcmp(v1->bytes.data(), pk_hash.data(), kKidBytes) != 0) {
        return {false, 0, "kid_mismatch"};
    }

    // 5. Sig_structure & SLH-DSA-SHA2-128s pure mode (empty ctx)
    const Bytes sig_struct = build_sig_structure(prot_bs->bytes, aad_bytes, payload_bs->bytes);
    const bool ok = slh_verify_pure_empty_ctx(sig_struct, sig_bs->bytes, pk_bytes);
    return {ok, 1, ok ? "ok" : "sig_verify"};
}

// ============================================================================
// Subcommands: assemble, batch-tsv, p3c-shard
// ============================================================================

int cmd_assemble() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    std::string line;
    while (std::getline(std::cin, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty() || line[0] == '#') continue;
        const auto f = split_tabs(line);
        if (f.size() < 5 || f[0] != "ASSEMBLE") continue;
        auto prot = from_hex(f[2]);
        auto pay = from_hex(f[3]);
        auto sig = from_hex(f[4]);
        if (!prot || !pay || !sig) {
            std::cout << "ERR\t" << f[1] << "\tbad_hex\n";
            continue;
        }
        const Bytes cose = assemble_cose_sign1(*prot, *pay, *sig);
        std::cout << "COSE\t" << f[1] << "\t" << to_hex(cose) << "\n";
    }
    return 0;
}

int cmd_batch_tsv() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    std::string line;
    while (std::getline(std::cin, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty() || line[0] == '#') continue;
        const auto f = split_tabs(line);
        if (f.size() < 5 || f[0] != "VERIFY") continue;
        auto pk = from_hex(f[2]);
        auto aad = from_hex(f[3]);
        auto cose = from_hex(f[4]);
        if (!pk || !aad || !cose) {
            std::cout << "RESULT\t" << f[1] << "\tREJECT\t0\tbad_hex\n";
            continue;
        }
        const auto res = verify_c3_object(*cose, *aad, *pk);
        std::cout << "RESULT\t" << f[1] << "\t" << (res.ok ? "ACCEPT" : "REJECT")
                  << "\t" << res.slh_calls << "\t" << res.reason << "\n";
    }
    return 0;
}

struct ValidObj {
    std::string id;
    Bytes pk;
    Bytes aad;
    Bytes cose;
    std::size_t prot_off = 0;
    std::size_t prot_len = 0;
    std::size_t pay_off = 0;
    std::size_t pay_len = 0;
    std::size_t sig_off = 0;
    std::size_t sig_len = 0;
};

bool parse_usize(std::string_view sv, std::size_t& out) noexcept {
    if (sv.empty()) return false;
    std::size_t v = 0;
    for (char c : sv) {
        if (c < '0' || c > '9') return false;
        v = v * 10 + static_cast<std::size_t>(c - '0');
    }
    out = v;
    return true;
}

int cmd_p3c_shard(
    const std::string& p3a_path,
    const std::string& tasks_path,
    std::size_t shard_idx,
    std::size_t num_shards,
    const std::string& out_path
) {
    if (num_shards == 0 || shard_idx >= num_shards) {
        std::cerr << "invalid shard arguments\n";
        return 2;
    }

    std::vector<ValidObj> objs;
    {
        std::ifstream fin(p3a_path);
        if (!fin) {
            std::cerr << "cannot open " << p3a_path << "\n";
            return 2;
        }
        std::string line;
        while (std::getline(fin, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty() || line[0] == '#') continue;
            const auto f = split_tabs(line);
            if (f.size() < 10) continue;
            auto pk = from_hex(f[1]);
            auto aad = from_hex(f[2]);
            auto cose = from_hex(f[3]);
            ValidObj obj;
            obj.id = std::string(f[0]);
            if (!pk || !aad || !cose ||
                !parse_usize(f[4], obj.prot_off) || !parse_usize(f[5], obj.prot_len) ||
                !parse_usize(f[6], obj.pay_off) || !parse_usize(f[7], obj.pay_len) ||
                !parse_usize(f[8], obj.sig_off) || !parse_usize(f[9], obj.sig_len)) {
                std::cerr << "malformed p3a row\n";
                return 2;
            }
            obj.pk = std::move(*pk);
            obj.aad = std::move(*aad);
            obj.cose = std::move(*cose);
            objs.push_back(std::move(obj));
        }
    }

    std::ifstream ftasks(tasks_path);
    if (!ftasks) {
        std::cerr << "cannot open " << tasks_path << "\n";
        return 2;
    }
    std::ofstream fout(out_path);
    if (!fout) {
        std::cerr << "cannot open " << out_path << "\n";
        return 2;
    }

    std::uint64_t tested = 0;
    std::uint64_t accepted = 0;
    std::uint64_t refused = 0;
    std::uint64_t zero_slh = 0;
    std::uint64_t one_slh = 0;
    std::size_t task_idx = 0;
    std::string line;
    while (std::getline(ftasks, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty() || line[0] == '#') continue;
        const std::size_t cur_idx = task_idx++;
        if ((cur_idx % num_shards) != shard_idx) continue;

        const auto f = split_tabs(line);
        if (f.size() < 6) continue;
        std::size_t obj_idx = 0;
        std::size_t byte_off = 0;
        std::size_t bit_idx = 0;
        if (!parse_usize(f[0], obj_idx) || !parse_usize(f[4], byte_off) || !parse_usize(f[5], bit_idx)) {
            std::cerr << "malformed p3c task\n";
            return 2;
        }
        if (obj_idx >= objs.size() || bit_idx >= 8) {
            std::cerr << "out of range p3c task\n";
            return 2;
        }
        auto& obj = objs[obj_idx];
        const std::string_view region = f[3];
        const std::uint8_t mask = static_cast<std::uint8_t>(1U << bit_idx);

        VerifyOutcome res;
        if (region == "protected") {
            if (byte_off >= obj.prot_len) return 2;
            const std::size_t pos = obj.prot_off + byte_off;
            obj.cose[pos] ^= mask;
            res = verify_c3_object(obj.cose, obj.aad, obj.pk);
            obj.cose[pos] ^= mask;
        } else if (region == "payload") {
            if (byte_off >= obj.pay_len) return 2;
            const std::size_t pos = obj.pay_off + byte_off;
            obj.cose[pos] ^= mask;
            res = verify_c3_object(obj.cose, obj.aad, obj.pk);
            obj.cose[pos] ^= mask;
        } else if (region == "signature") {
            if (byte_off >= obj.sig_len) return 2;
            const std::size_t pos = obj.sig_off + byte_off;
            obj.cose[pos] ^= mask;
            res = verify_c3_object(obj.cose, obj.aad, obj.pk);
            obj.cose[pos] ^= mask;
        } else if (region == "external_aad") {
            if (byte_off >= obj.aad.size()) return 2;
            obj.aad[byte_off] ^= mask;
            res = verify_c3_object(obj.cose, obj.aad, obj.pk);
            obj.aad[byte_off] ^= mask;
        } else {
            std::cerr << "unknown region " << region << "\n";
            return 2;
        }

        ++tested;
        if (res.ok) ++accepted;
        else ++refused;
        if (res.slh_calls == 0) ++zero_slh;
        else ++one_slh;

        fout << obj.id << "\t" << f[2] << "\t" << region << "\t" << byte_off << "\t" << bit_idx
             << "\t" << (res.ok ? 'A' : 'R') << "\t" << res.slh_calls << "\n";
    }
    fout.flush();
    std::cout << "SHARD_OK\t" << shard_idx << "\t" << tested << "\t" << accepted << "\t"
              << refused << "\t" << zero_slh << "\t" << one_slh << "\n";
    return 0;
}

} // namespace c3_twin

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage: cose_c3_twin <assemble|batch-tsv|p3c-shard>\n";
        return 2;
    }
    const std::string_view cmd(argv[1]);
    if (cmd == "assemble") return c3_twin::cmd_assemble();
    if (cmd == "batch-tsv") return c3_twin::cmd_batch_tsv();
    if (cmd == "p3c-shard" && argc == 7) {
        std::size_t sidx = 0, ns = 0;
        if (!c3_twin::parse_usize(argv[4], sidx) || !c3_twin::parse_usize(argv[5], ns)) return 2;
        return c3_twin::cmd_p3c_shard(argv[2], argv[3], sidx, ns, argv[6]);
    }
    std::cerr << "unknown subcommand\n";
    return 2;
}
