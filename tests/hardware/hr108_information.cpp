// Logical state counts on a uniform ensemble. No energy or timing measurements.
#include <array>
#include <cstdint>
#include <iostream>
#include <set>
#include <stdexcept>

extern "C" void hr9(int64_t, int64_t *);
using Snapshot = std::array<int64_t, 16>;
constexpr int64_t remove_bit = 1LL << 32, query = 2LL << 32, reset = 3LL << 32;
constexpr int64_t one = 0x3f800000;

static void check(bool condition) {
    if (!condition) throw std::runtime_error("unexpected information loss");
}

static Snapshot send(int64_t cmd) {
    Snapshot out;
    out.fill(-1);
    hr9(cmd, out.data());
    if (cmd != query) for (auto word : out) check(word == -1);
    return out;
}

int main() {
    std::set<Snapshot> initial, translated, restored, cleared;
    std::set<int64_t> rounded;
    for (int64_t x = 1; x <= 256; ++x) {
        send(reset);
        send(x); // positive binary32 subnormal x * 2^-149
        auto before = send(query);
        check(before[0] == x && before[15] == x);
        initial.insert(before);
        send(one);
        auto after = send(query);
        check(after[0] == x && after[15] == one && send(query) == after);
        translated.insert(after);
        rounded.insert(after[15]);
        send(remove_bit + one);
        auto back = send(query);
        check(back == before);
        restored.insert(back);
        send(reset);
        auto zero = send(query);
        check(zero == Snapshot{});
        cleared.insert(zero);
    }
    check(initial.size() == 256 && translated.size() == 256 && restored.size() == 256);
    check(rounded.size() == 1 && cleared.size() == 1);
    std::cout << "HR108_INFORMATION_PASS initial=256 translated=256 rounded=1 restored=256 reset=1\n";
}
