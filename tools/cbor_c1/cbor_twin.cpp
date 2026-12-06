// tools/cbor_c1/cbor_twin.cpp
// Independent C++23 diversity twin for BRIEF C1:
//   - Strict canonical CBOR decoder & re-encoder (uint, nint, bstr, tstr, array, map, tag 18, false/true/null)
//   - Deterministic Sig_structure encoder & COSE_Sign1 profile validator (verify-only, signatures_created=0)
//   - Standalone FIPS 180-4 SHA-256
//   - Pure C++23 stdlib JSON vector extractor for protocol/vectors/*.json
// Uses ONLY the C++23 standard library.

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace c1_twin {

using Bytes = std::vector<std::uint8_t>;
constexpr std::size_t kMaxInputBytes = 69632;

struct CborSimple {
    enum class Kind { False, True, Null } kind;
};
struct CborUInt { std::uint64_t value; };
struct CborNInt { std::uint64_t raw; }; // represents -1 - raw
struct CborBstr { Bytes bytes; };
struct CborTstr { std::string text; };

// Explicit AST with distinct Tag18 type so variant alternatives are unambiguous:
struct Node;
using NodeList = std::vector<Node>;
using MapEntries = std::vector<std::pair<Node, Node>>;
struct Tag18 {
    std::vector<Node> child; // always size 1
};

struct Node {
    std::variant<
        CborSimple,
        CborUInt,
        CborNInt,
        CborBstr,
        CborTstr,
        NodeList,
        MapEntries,
        Tag18
    > v;
};

// ============================================================================
// Hex helpers
// ============================================================================

int hex_nibble(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

std::optional<Bytes> from_hex(std::string_view hex) {
    if ((hex.size() & 1U) != 0U) return std::nullopt;
    Bytes out;
    out.reserve(hex.size() / 2);
    for (std::size_t i = 0; i < hex.size(); i += 2) {
        int hi = hex_nibble(hex[i]);
        int lo = hex_nibble(hex[i + 1]);
        if (hi < 0 || lo < 0) return std::nullopt;
        out.push_back(static_cast<std::uint8_t>((hi << 4) | lo));
    }
    return out;
}

std::string to_hex(std::span<const std::uint8_t> bytes) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.resize(bytes.size() * 2);
    for (std::size_t i = 0; i < bytes.size(); ++i) {
        out[2 * i] = kHex[(bytes[i] >> 4U) & 0x0FU];
        out[2 * i + 1] = kHex[bytes[i] & 0x0FU];
    }
    return out;
}

// ============================================================================
// Standalone FIPS 180-4 SHA-256
// ============================================================================

std::array<std::uint8_t, 32> sha256(std::span<const std::uint8_t> msg) {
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
    auto rotr = [](std::uint32_t x, int n) -> std::uint32_t {
        return (x >> n) | (x << (32 - n));
    };

    std::array<std::uint32_t, 8> H = {
        0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
        0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U
    };

    Bytes padded(msg.begin(), msg.end());
    const std::uint64_t bit_len = static_cast<std::uint64_t>(msg.size()) * 8ULL;
    padded.push_back(0x80U);
    while ((padded.size() % 64U) != 56U) padded.push_back(0x00U);
    for (int shift = 56; shift >= 0; shift -= 8) {
        padded.push_back(static_cast<std::uint8_t>((bit_len >> shift) & 0xFFU));
    }

    for (std::size_t off = 0; off < padded.size(); off += 64) {
        std::array<std::uint32_t, 64> W{};
        for (std::size_t i = 0; i < 16; ++i) {
            const std::size_t b = off + i * 4;
            W[i] = (static_cast<std::uint32_t>(padded[b]) << 24) |
                   (static_cast<std::uint32_t>(padded[b + 1]) << 16) |
                   (static_cast<std::uint32_t>(padded[b + 2]) << 8) |
                   static_cast<std::uint32_t>(padded[b + 3]);
        }
        for (std::size_t t = 16; t < 64; ++t) {
            const std::uint32_t s0 = rotr(W[t - 15], 7) ^ rotr(W[t - 15], 18) ^ (W[t - 15] >> 3);
            const std::uint32_t s1 = rotr(W[t - 2], 17) ^ rotr(W[t - 2], 19) ^ (W[t - 2] >> 10);
            W[t] = W[t - 16] + s0 + W[t - 7] + s1;
        }
        auto [a, b, c, d, e, f, g, h] = H;
        for (std::size_t r = 0; r < 64; ++r) {
            const std::uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const std::uint32_t ch = (e & f) ^ ((~e) & g);
            const std::uint32_t t1 = h + S1 + ch + K[r] + W[r];
            const std::uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const std::uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const std::uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        H[0] += a; H[1] += b; H[2] += c; H[3] += d;
        H[4] += e; H[5] += f; H[6] += g; H[7] += h;
    }

    std::array<std::uint8_t, 32> out{};
    for (std::size_t i = 0; i < 8; ++i) {
        out[4 * i + 0] = static_cast<std::uint8_t>((H[i] >> 24) & 0xFFU);
        out[4 * i + 1] = static_cast<std::uint8_t>((H[i] >> 16) & 0xFFU);
        out[4 * i + 2] = static_cast<std::uint8_t>((H[i] >> 8) & 0xFFU);
        out[4 * i + 3] = static_cast<std::uint8_t>(H[i] & 0xFFU);
    }
    return out;
}

// ============================================================================
// Strict Canonical CBOR Decoder & Encoder (Iterative)
// ============================================================================

bool valid_utf8(std::span<const std::uint8_t> s) {
    std::size_t i = 0;
    const std::size_t n = s.size();
    while (i < n) {
        const std::uint8_t b0 = s[i];
        if (b0 <= 0x7FU) {
            ++i;
        } else if (b0 >= 0xC2U && b0 <= 0xDFU) {
            if (i + 2 > n) return false;
            if ((s[i + 1] & 0xC0U) != 0x80U) return false;
            i += 2;
        } else if (b0 >= 0xE0U && b0 <= 0xEFU) {
            if (i + 3 > n) return false;
            const std::uint8_t b1 = s[i + 1];
            const std::uint8_t b2 = s[i + 2];
            if ((b1 & 0xC0U) != 0x80U || (b2 & 0xC0U) != 0x80U) return false;
            if (b0 == 0xE0U && b1 < 0xA0U) return false;
            if (b0 == 0xEDU && b1 > 0x9FU) return false;
            i += 3;
        } else if (b0 >= 0xF0U && b0 <= 0xF4U) {
            if (i + 4 > n) return false;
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

struct DecodeFrame {
    std::uint8_t kind; // 4 = array, 5 = map, 6 = tag18
    std::size_t expected; // array: N; map: N pairs; tag18: 1
    std::size_t start_pos;
    Node container;
    bool map_have_pending_key = false;
    Node pending_key;
    std::vector<std::pair<std::size_t, std::size_t>> key_spans;
};

int cmp_span(std::span<const std::uint8_t> a, std::span<const std::uint8_t> b) {
    const std::size_t m = std::min(a.size(), b.size());
    for (std::size_t i = 0; i < m; ++i) {
        if (a[i] < b[i]) return -1;
        if (a[i] > b[i]) return 1;
    }
    if (a.size() < b.size()) return -1;
    if (a.size() > b.size()) return 1;
    return 0;
}

std::optional<Node> decode_cbor(std::span<const std::uint8_t> input) {
    if (input.empty() || input.size() > kMaxInputBytes) return std::nullopt;
    const std::size_t n = input.size();
    std::size_t pos = 0;

    auto read_head = [&](std::uint8_t& major, std::uint64_t& arg) -> bool {
        if (pos >= n) return false;
        const std::uint8_t initial = input[pos++];
        major = (initial >> 5U) & 0x07U;
        const std::uint8_t ai = initial & 0x1FU;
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
        // ai == 27
        if (pos + 8 > n) return false;
        arg = 0;
        for (int k = 0; k < 8; ++k) {
            arg = (arg << 8) | input[pos++];
        }
        return arg > 0xFFFFFFFFULL;
    };

    std::vector<DecodeFrame> stack;
    std::optional<Node> root;

    while (true) {
        const std::size_t item_start = pos;
        std::uint8_t major = 0;
        std::uint64_t arg = 0;
        if (!read_head(major, arg)) return std::nullopt;

        std::optional<Node> completed;
        if (major == 0) {
            completed = Node{CborUInt{arg}};
        } else if (major == 1) {
            completed = Node{CborNInt{arg}};
        } else if (major == 2) {
            if (arg > n - pos) return std::nullopt;
            const std::size_t len = static_cast<std::size_t>(arg);
            Bytes b(input.begin() + static_cast<std::ptrdiff_t>(pos),
                    input.begin() + static_cast<std::ptrdiff_t>(pos + len));
            pos += len;
            completed = Node{CborBstr{std::move(b)}};
        } else if (major == 3) {
            if (arg > n - pos) return std::nullopt;
            const std::size_t len = static_cast<std::size_t>(arg);
            auto span = input.subspan(pos, len);
            if (!valid_utf8(span)) return std::nullopt;
            std::string s(reinterpret_cast<const char*>(span.data()), len);
            pos += len;
            completed = Node{CborTstr{std::move(s)}};
        } else if (major == 4) {
            if (arg > n - pos) return std::nullopt;
            const std::size_t cnt = static_cast<std::size_t>(arg);
            if (cnt == 0) {
                completed = Node{NodeList{}};
            } else {
                DecodeFrame f;
                f.kind = 4;
                f.expected = cnt;
                f.start_pos = item_start;
                NodeList vec;
                vec.reserve(cnt);
                f.container = Node{std::move(vec)};
                stack.push_back(std::move(f));
            }
        } else if (major == 5) {
            if (arg > (n - pos) / 2U) return std::nullopt;
            const std::size_t cnt = static_cast<std::size_t>(arg);
            if (cnt == 0) {
                completed = Node{MapEntries{}};
            } else {
                DecodeFrame f;
                f.kind = 5;
                f.expected = cnt;
                f.start_pos = item_start;
                MapEntries entries;
                entries.reserve(cnt);
                f.container = Node{std::move(entries)};
                f.key_spans.reserve(cnt);
                stack.push_back(std::move(f));
            }
        } else if (major == 6) {
            if (!stack.empty() || arg != 18ULL) return std::nullopt;
            DecodeFrame f;
            f.kind = 6;
            f.expected = 1;
            f.start_pos = item_start;
            f.container = Node{Tag18{}};
            stack.push_back(std::move(f));
        } else if (major == 7) {
            if (arg == 20ULL) completed = Node{CborSimple{CborSimple::Kind::False}};
            else if (arg == 21ULL) completed = Node{CborSimple{CborSimple::Kind::True}};
            else if (arg == 22ULL) completed = Node{CborSimple{CborSimple::Kind::Null}};
            else return std::nullopt;
        } else {
            return std::nullopt;
        }

        std::size_t completed_start = item_start;
        while (completed.has_value()) {
            if (stack.empty()) {
                root = std::move(completed);
                break;
            }
            auto& top = stack.back();
            if (top.kind == 4) {
                auto& arr = std::get<NodeList>(top.container.v);
                arr.push_back(std::move(*completed));
                completed.reset();
                if (arr.size() == top.expected) {
                    completed = std::move(top.container);
                    completed_start = top.start_pos;
                    stack.pop_back();
                }
            } else if (top.kind == 5) {
                if (!top.map_have_pending_key) {
                    const std::size_t key_len = pos - completed_start;
                    const auto cur_span = input.subspan(completed_start, key_len);
                    if (!top.key_spans.empty()) {
                        const auto [ps, pl] = top.key_spans.back();
                        if (cmp_span(input.subspan(ps, pl), cur_span) >= 0) {
                            return std::nullopt; // duplicate or out-of-order
                        }
                    }
                    top.key_spans.emplace_back(completed_start, key_len);
                    top.pending_key = std::move(*completed);
                    top.map_have_pending_key = true;
                    completed.reset();
                } else {
                    auto& entries = std::get<MapEntries>(top.container.v);
                    entries.emplace_back(std::move(top.pending_key), std::move(*completed));
                    top.map_have_pending_key = false;
                    completed.reset();
                    if (entries.size() == top.expected) {
                        completed = std::move(top.container);
                        completed_start = top.start_pos;
                        stack.pop_back();
                    }
                }
            } else { // tag18
                auto& t = std::get<Tag18>(top.container.v);
                t.child.push_back(std::move(*completed));
                completed = std::move(top.container);
                completed_start = top.start_pos;
                stack.pop_back();
            }
        }

        if (root.has_value()) break;
    }

    if (pos != n) return std::nullopt;
    return root;
}

void append_head(Bytes& out, std::uint8_t major, std::uint64_t val) {
    const std::uint8_t prefix = static_cast<std::uint8_t>((major & 0x07U) << 5U);
    if (val < 24ULL) {
        out.push_back(static_cast<std::uint8_t>(prefix | val));
    } else if (val <= 0xFFULL) {
        out.push_back(static_cast<std::uint8_t>(prefix | 24U));
        out.push_back(static_cast<std::uint8_t>(val));
    } else if (val <= 0xFFFFULL) {
        out.push_back(static_cast<std::uint8_t>(prefix | 25U));
        out.push_back(static_cast<std::uint8_t>(val >> 8));
        out.push_back(static_cast<std::uint8_t>(val & 0xFFU));
    } else if (val <= 0xFFFFFFFFULL) {
        out.push_back(static_cast<std::uint8_t>(prefix | 26U));
        for (int s = 24; s >= 0; s -= 8) {
            out.push_back(static_cast<std::uint8_t>((val >> s) & 0xFFU));
        }
    } else {
        out.push_back(static_cast<std::uint8_t>(prefix | 27U));
        for (int s = 56; s >= 0; s -= 8) {
            out.push_back(static_cast<std::uint8_t>((val >> s) & 0xFFU));
        }
    }
}

Bytes encode_cbor(const Node& root) {
    Bytes out;
    std::vector<const Node*> stack;
    stack.push_back(&root);
    while (!stack.empty()) {
        const Node* cur = stack.back();
        stack.pop_back();
        if (const auto* u = std::get_if<CborUInt>(&cur->v)) {
            append_head(out, 0, u->value);
        } else if (const auto* ni = std::get_if<CborNInt>(&cur->v)) {
            append_head(out, 1, ni->raw);
        } else if (const auto* bs = std::get_if<CborBstr>(&cur->v)) {
            append_head(out, 2, bs->bytes.size());
            out.insert(out.end(), bs->bytes.begin(), bs->bytes.end());
        } else if (const auto* ts = std::get_if<CborTstr>(&cur->v)) {
            append_head(out, 3, ts->text.size());
            out.insert(out.end(), ts->text.begin(), ts->text.end());
        } else if (const auto* arr = std::get_if<NodeList>(&cur->v)) {
            append_head(out, 4, arr->size());
            for (auto it = arr->rbegin(); it != arr->rend(); ++it) {
                stack.push_back(&(*it));
            }
        } else if (const auto* mp = std::get_if<MapEntries>(&cur->v)) {
            append_head(out, 5, mp->size());
            for (auto it = mp->rbegin(); it != mp->rend(); ++it) {
                stack.push_back(&it->second);
                stack.push_back(&it->first);
            }
        } else if (const auto* tg = std::get_if<Tag18>(&cur->v)) {
            append_head(out, 6, 18);
            if (tg->child.size() != 1) throw std::runtime_error("invalid Tag18 AST");
            stack.push_back(&tg->child[0]);
        } else if (const auto* sp = std::get_if<CborSimple>(&cur->v)) {
            if (sp->kind == CborSimple::Kind::False) out.push_back(0xF4U);
            else if (sp->kind == CborSimple::Kind::True) out.push_back(0xF5U);
            else out.push_back(0xF6U);
        }
    }
    return out;
}

// ============================================================================
// Sig_structure & COSE_Sign1 Profile Extractor (verify-only)
// ============================================================================

std::optional<Bytes> encode_sig_structure(
    std::span<const std::uint8_t> prot,
    std::span<const std::uint8_t> aad,
    std::span<const std::uint8_t> payload
) {
    if (prot.size() > kMaxInputBytes || aad.size() > kMaxInputBytes || payload.size() > kMaxInputBytes) {
        return std::nullopt;
    }
    Bytes out;
    out.reserve(16 + prot.size() + aad.size() + payload.size());
    append_head(out, 4, 4);
    static constexpr std::string_view kCtx = "Signature1";
    append_head(out, 3, kCtx.size());
    out.insert(out.end(), kCtx.begin(), kCtx.end());
    append_head(out, 2, prot.size());
    out.insert(out.end(), prot.begin(), prot.end());
    append_head(out, 2, aad.size());
    out.insert(out.end(), aad.begin(), aad.end());
    append_head(out, 2, payload.size());
    out.insert(out.end(), payload.begin(), payload.end());
    return out;
}

std::optional<Bytes> extract_cose_sig_structure(
    std::span<const std::uint8_t> signed_bytes,
    std::span<const std::uint8_t> aad
) {
    auto root_opt = decode_cbor(signed_bytes);
    if (!root_opt) return std::nullopt;
    const auto* tag = std::get_if<Tag18>(&root_opt->v);
    if (!tag || tag->child.size() != 1) return std::nullopt;
    const auto* arr = std::get_if<NodeList>(&tag->child[0].v);
    if (!arr || arr->size() != 4) return std::nullopt;

    const auto* prot_bs = std::get_if<CborBstr>(&(*arr)[0].v);
    const auto* unprot_map = std::get_if<MapEntries>(&(*arr)[1].v);
    const auto* payload_bs = std::get_if<CborBstr>(&(*arr)[2].v);
    const auto* sig_bs = std::get_if<CborBstr>(&(*arr)[3].v);
    if (!prot_bs || !unprot_map || !unprot_map->empty() || !payload_bs || !sig_bs || sig_bs->bytes.size() != 64U) {
        return std::nullopt;
    }

    auto prot_node_opt = decode_cbor(prot_bs->bytes);
    if (!prot_node_opt) return std::nullopt;
    const auto* prot_map = std::get_if<MapEntries>(&prot_node_opt->v);
    if (!prot_map || prot_map->size() != 2) return std::nullopt;

    const auto* k0 = std::get_if<CborUInt>(&(*prot_map)[0].first.v);
    const auto* v0 = std::get_if<CborNInt>(&(*prot_map)[0].second.v);
    const auto* k1 = std::get_if<CborUInt>(&(*prot_map)[1].first.v);
    const auto* v1 = std::get_if<CborBstr>(&(*prot_map)[1].second.v);
    if (!k0 || k0->value != 1ULL || !v0 || v0->raw != 6ULL) return std::nullopt; // 1: -7
    if (!k1 || k1->value != 4ULL || !v1 || v1->bytes.size() != 16U) return std::nullopt; // 4: bstr .size 16

    return encode_sig_structure(prot_bs->bytes, aad, payload_bs->bytes);
}

// ============================================================================
// Pure C++23 JSON Vector Extractor for protocol/vectors/*.json
// ============================================================================

struct JsonScanner {
    std::string_view src;
    std::size_t pos = 0;

    void skip_ws() {
        while (pos < src.size()) {
            const char c = src[pos];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') ++pos;
            else break;
        }
    }

    std::string parse_string() {
        skip_ws();
        if (pos >= src.size() || src[pos] != '"') throw std::runtime_error("expected '\"'");
        ++pos;
        std::string out;
        while (pos < src.size()) {
            const char c = src[pos++];
            if (c == '"') return out;
            if (c == '\\') {
                if (pos >= src.size()) throw std::runtime_error("bad escape");
                const char esc = src[pos++];
                switch (esc) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (pos + 4 > src.size()) throw std::runtime_error("bad \\u escape");
                        pos += 4;
                        out.push_back('?');
                        break;
                    }
                    default: throw std::runtime_error("unknown escape");
                }
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("unterminated string");
    }

    static bool is_vector_key(std::string_view k) {
        return k == "canonical_hex" ||
               k == "cose_hex" ||
               k.ends_with("_cbor_hex") ||
               k.ends_with("_cose_hex");
    }

    static bool is_cose_key(std::string_view k) {
        return k == "cose_hex" || k.ends_with("_cose_hex");
    }

    void walk(
        const std::string& file_name,
        const std::string& path,
        const std::string& last_key,
        std::ostream& vec_out,
        std::ostream* cose_out
    ) {
        skip_ws();
        if (pos >= src.size()) throw std::runtime_error("unexpected EOF in JSON");
        const char c = src[pos];
        if (c == '{') {
            ++pos;
            skip_ws();
            if (pos < src.size() && src[pos] == '}') { ++pos; return; }
            while (true) {
                std::string k = parse_string();
                skip_ws();
                if (pos >= src.size() || src[pos] != ':') throw std::runtime_error("expected ':'");
                ++pos;
                std::string next_path = path.empty() ? k : (path + "." + k);
                walk(file_name, next_path, k, vec_out, cose_out);
                skip_ws();
                if (pos < src.size() && src[pos] == ',') { ++pos; continue; }
                if (pos < src.size() && src[pos] == '}') { ++pos; return; }
                throw std::runtime_error("expected ',' or '}'");
            }
        } else if (c == '[') {
            ++pos;
            skip_ws();
            if (pos < src.size() && src[pos] == ']') { ++pos; return; }
            std::size_t idx = 0;
            while (true) {
                std::string next_path = path + "." + std::to_string(idx++);
                walk(file_name, next_path, last_key, vec_out, cose_out);
                skip_ws();
                if (pos < src.size() && src[pos] == ',') { ++pos; continue; }
                if (pos < src.size() && src[pos] == ']') { ++pos; return; }
                throw std::runtime_error("expected ',' or ']'");
            }
        } else if (c == '"') {
            std::string val = parse_string();
            if (is_vector_key(last_key)) {
                vec_out << "CBOR\t" << file_name << ":" << path << "\tprotocol\t" << val << "\n";
                if (cose_out != nullptr && is_cose_key(last_key) && last_key != "request_malleated_cose_hex") {
                    *cose_out << "COSE\t" << file_name << ":" << path << "\t\t" << val << "\n";
                }
            }
        } else if (c == 't') {
            if (src.substr(pos, 4) != "true") throw std::runtime_error("bad true");
            pos += 4;
        } else if (c == 'f') {
            if (src.substr(pos, 5) != "false") throw std::runtime_error("bad false");
            pos += 5;
        } else if (c == 'n') {
            if (src.substr(pos, 4) != "null") throw std::runtime_error("bad null");
            pos += 4;
        } else if (c == '-' || (c >= '0' && c <= '9')) {
            if (src[pos] == '-') ++pos;
            while (pos < src.size() && ((src[pos] >= '0' && src[pos] <= '9') || src[pos] == '.' || src[pos] == 'e' || src[pos] == 'E' || src[pos] == '+' || src[pos] == '-')) {
                ++pos;
            }
        } else {
            throw std::runtime_error("unexpected JSON char");
        }
    }
};

int run_extract_vectors(const std::string& vec_dir, const std::string& tsv_out_path, const std::string& cose_out_path) {
    std::vector<std::filesystem::path> files;
    for (const auto& entry : std::filesystem::directory_iterator(vec_dir)) {
        if (entry.is_regular_file() && entry.path().extension() == ".json") {
            files.push_back(entry.path());
        }
    }
    std::sort(files.begin(), files.end());

    std::ofstream vec_out(tsv_out_path);
    if (!vec_out) {
        std::cerr << "failed to open " << tsv_out_path << "\n";
        return 1;
    }
    std::unique_ptr<std::ofstream> cose_out;
    if (!cose_out_path.empty()) {
        cose_out = std::make_unique<std::ofstream>(cose_out_path);
        if (!*cose_out) {
            std::cerr << "failed to open " << cose_out_path << "\n";
            return 1;
        }
    }

    for (const auto& p : files) {
        std::ifstream in(p);
        std::ostringstream ss;
        ss << in.rdbuf();
        const std::string text = ss.str();
        JsonScanner scanner{text, 0};
        scanner.walk(p.filename().string(), "", "", vec_out, cose_out.get());
    }
    return 0;
}

int run_cli() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    std::string line;
    while (std::getline(std::cin, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty() || line[0] == '#') continue;

        std::vector<std::string_view> fields;
        std::size_t start = 0;
        while (start <= line.size()) {
            const std::size_t tab = line.find('\t', start);
            if (tab == std::string::npos) {
                fields.emplace_back(line.data() + start, line.size() - start);
                break;
            }
            fields.emplace_back(line.data() + start, tab - start);
            start = tab + 1;
        }
        if (fields.size() < 3) continue;

        if (fields[0] == "CBOR" && fields.size() >= 4) {
            auto bytes_opt = from_hex(fields[3]);
            if (!bytes_opt) {
                std::cout << "CBOR\t" << fields[1] << "\tREJECT\n";
                continue;
            }
            auto node_opt = decode_cbor(*bytes_opt);
            if (!node_opt) {
                std::cout << "CBOR\t" << fields[1] << "\tREJECT\n";
                continue;
            }
            const Bytes reenc = encode_cbor(*node_opt);
            std::cout << "CBOR\t" << fields[1] << "\tACCEPT\t" << to_hex(reenc) << "\n";
        } else if (fields[0] == "SIG" && fields.size() >= 5) {
            auto prot = from_hex(fields[2]);
            auto aad = from_hex(fields[3]);
            auto pay = from_hex(fields[4]);
            if (!prot || !aad || !pay) {
                std::cout << "SIG\t" << fields[1] << "\tREJECT\n";
                continue;
            }
            auto sig_opt = encode_sig_structure(*prot, *aad, *pay);
            if (!sig_opt) {
                std::cout << "SIG\t" << fields[1] << "\tREJECT\n";
                continue;
            }
            const auto dig = sha256(*sig_opt);
            std::cout << "SIG\t" << fields[1] << "\tOK\t" << to_hex(dig) << "\t" << to_hex(*sig_opt) << "\n";
        } else if (fields[0] == "COSE" && fields.size() >= 4) {
            auto aad = from_hex(fields[2]);
            auto cose = from_hex(fields[3]);
            if (!aad || !cose) {
                std::cout << "COSE\t" << fields[1] << "\tREJECT\n";
                continue;
            }
            auto sig_opt = extract_cose_sig_structure(*cose, *aad);
            if (!sig_opt) {
                std::cout << "COSE\t" << fields[1] << "\tREJECT\n";
                continue;
            }
            const auto dig = sha256(*sig_opt);
            std::cout << "COSE\t" << fields[1] << "\tACCEPT\t" << to_hex(dig) << "\t" << to_hex(*sig_opt) << "\n";
        }
    }
    return 0;
}

} // namespace c1_twin

int main(int argc, char** argv) {
    if (argc >= 4 && std::string_view(argv[1]) == "--extract-vectors") {
        std::string cose_out = (argc >= 5) ? argv[4] : "";
        return c1_twin::run_extract_vectors(argv[2], argv[3], cose_out);
    }
    return c1_twin::run_cli();
}
