// C++23 diversity twin. Decode into a flat prefix tree and compute the end
// of every subtree in reverse order. No parser recursion or input-sized reserve
// from wire lengths. All offsets refer to the caller's immutable wire buffer.
#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <span>
#include <string_view>
#include <vector>

namespace {
using Byte = std::uint8_t;
using Bytes = std::vector<Byte>;
using View = std::span<const Byte>;
constexpr std::size_t limit = 69632;
struct Refused {};

struct Item {
    unsigned kind;
    std::uint64_t arg;
    std::size_t begin, body, end, next;
};

void head(Bytes& bytes, unsigned kind, std::uint64_t arg) {
    const auto prefix = kind * 32;
    if (arg < 24) {
        bytes.push_back(static_cast<Byte>(prefix + arg));
        return;
    }
    unsigned n = 1, info = 24;
    while (n < 8 && (arg >> (8 * n)) != 0) {
        n *= 2;
        ++info;
    }
    bytes.push_back(static_cast<Byte>(prefix + info));
    while (n) bytes.push_back(static_cast<Byte>(arg >> (8 * --n)));
}

bool text_ok(View bytes) {
    unsigned left = 0;
    std::uint32_t scalar = 0, minimum = 0;
    for (Byte b : bytes) {
        if (left) {
            if ((b & 0xc0) != 0x80) return false;
            scalar = (scalar << 6) + (b & 63);
            if (--left == 0 && (scalar < minimum || scalar > 0x10ffff ||
                                (scalar >= 0xd800 && scalar <= 0xdfff))) return false;
        } else if (b >= 128) {
            if ((b & 0xe0) == 0xc0)      { left = 1; scalar = b & 31; minimum = 0x80; }
            else if ((b & 0xf0) == 0xe0) { left = 2; scalar = b & 15; minimum = 0x800; }
            else if ((b & 0xf8) == 0xf0) { left = 3; scalar = b & 7; minimum = 0x10000; }
            else return false;
        }
    }
    return left == 0;
}

std::vector<Item> parse(View wire) {
    if (wire.empty() || wire.size() > limit) throw Refused{};
    std::vector<Item> tree;
    for (std::size_t pos = 0; pos < wire.size();) {
        const auto begin = pos;
        const unsigned lead = wire[pos++], kind = lead / 32, info = lead % 32;
        if (info > 27) throw Refused{};
        if (kind == 7 && (info < 20 || info > 22)) throw Refused{};
        std::uint64_t arg = info;
        if (info >= 24) {
            const unsigned n = 1u << (info - 24);
            if (n > wire.size() - pos) throw Refused{};
            arg = 0;
            for (unsigned i = 0; i < n; ++i) arg = arg * 256 + wire[pos++];
            constexpr std::array<std::uint64_t,4> floor{24,256,65536,0x100000000ULL};
            if (arg < floor[info - 24]) throw Refused{};
        }
        const auto body = pos;
        if (kind == 2 || kind == 3) {
            if (arg > wire.size() - pos) throw Refused{};
            if (kind == 3 && !text_ok(wire.subspan(pos, arg))) throw Refused{};
            pos += arg;
        }
        if (kind == 6 && (begin != 0 || arg != 18)) throw Refused{};
        tree.push_back({kind, arg, begin, body, pos, tree.size() + 1});
    }

    for (auto i = tree.size(); i-- > 0;) {
        auto& parent = tree[i];
        if (parent.kind < 4 || parent.kind == 7) continue;
        auto count = parent.kind == 6 ? 1 : parent.arg;
        const unsigned stride = parent.kind == 5 ? 2 : 1;
        if (count > (tree.size() - i - 1) / stride) throw Refused{};
        View previous;
        while (count--) {
            for (unsigned slot = 0; slot < stride; ++slot) {
                if (parent.next >= tree.size()) throw Refused{};
                const auto& child = tree[parent.next];
                if (stride == 2 && slot == 0) {
                    auto key = wire.subspan(child.begin, child.end - child.begin);
                    if (!previous.empty() && !std::ranges::lexicographical_compare(previous, key)) throw Refused{};
                    previous = key;
                }
                parent.next = child.next;
                parent.end = child.end;
            }
        }
    }
    if (tree.front().next != tree.size()) throw Refused{};
    return tree;
}

void string_item(Bytes& out, unsigned kind, View body) {
    head(out, kind, body.size());
    out.insert(out.end(), body.begin(), body.end());
}

Bytes encode(View wire, const std::vector<Item>& tree) {
    Bytes result;
    for (const auto& item : tree) {
        if (item.kind == 2 || item.kind == 3) {
            string_item(result, item.kind, wire.subspan(item.body, item.arg));
        } else {
            head(result, item.kind, item.arg);
        }
    }
    return result;
}

void check_sign1(View wire, const std::vector<Item>& tree) {
    if (tree.size() != 6 || tree[0].kind != 6 || tree[1].kind != 4 || tree[1].arg != 4 ||
        tree[2].kind != 2 || tree[3].kind != 5 || tree[3].arg != 0 ||
        tree[4].kind != 2 || tree[5].kind != 2 || tree[5].arg != 64) throw Refused{};
    const auto p = parse(wire.subspan(tree[2].body, tree[2].arg));
    if (p.size() != 5 || p[0].kind != 5 || p[0].arg != 2 ||
        p[1].kind != 0 || p[1].arg != 1 || p[2].kind != 1 || p[2].arg != 6 ||
        p[3].kind != 0 || p[3].arg != 4 || p[4].kind != 2 || p[4].arg != 16) throw Refused{};
}

Bytes sig_structure(View protected_header, View aad, View payload) {
    Bytes out;
    constexpr std::string_view context = "Signature1";
    head(out, 4, 4);
    head(out, 3, context.size());
    out.insert(out.end(), context.begin(), context.end());
    for (View b : {protected_header, aad, payload}) string_item(out, 2, b);
    return out;
}
}

int main(int argc, char** argv) {
    const std::string_view mode = argc == 2 ? argv[1] : "";
    if (argc > 2 || (argc == 2 && mode != "sign1" && mode != "sig" && mode != "archive")) return 64;
    Bytes wire(limit + 1);
    std::cin.read(reinterpret_cast<char*>(wire.data()), wire.size());
    if (std::cin.bad()) return 74;
    wire.resize(static_cast<std::size_t>(std::cin.gcount()));
    try {
        const auto tree = parse(wire);
        Bytes result;
        if (mode == "sig") {
            if (tree.size() != 4 || tree[0].kind != 4 || tree[0].arg != 3) throw Refused{};
            auto field = [&](unsigned i) {
                if (tree[i].kind != 2) throw Refused{};
                return View{wire}.subspan(tree[i].body, tree[i].arg);
            };
            result = sig_structure(field(1), field(2), field(3));
        } else {
            if (mode == "sign1") check_sign1(wire, tree);
            result = encode(wire, tree);
        }
        std::cout.write(reinterpret_cast<const char*>(result.data()), result.size()).flush();
        return std::cout ? 0 : 74;
    } catch (Refused) {
        return 1;
    }
}
