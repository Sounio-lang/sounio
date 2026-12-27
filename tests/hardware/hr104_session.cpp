// Link the two unmodified HR10.3 outputs as independent compute units.
#include "f32_session.hpp"
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <thread>

extern "C" void hr9(int64_t, int64_t *);
extern "C" void audit_stream(int64_t, int64_t *);

using namespace sounio::f32;
enum class Fault { none, lost, late, slow, skipped, corrupt, stale, bad_high };
struct Device {
    void (*top)(int64_t, int64_t *);
    Fault fault = Fault::none;
    std::optional<int64_t> pending{};
    std::vector<int64_t> log{};
    bool blocked = false;
};

struct Queue {
    Device &d;
    explicit Queue(Device &device) : d(device) {}
    void fence(Millis) {
        if (d.blocked) throw Timeout();
        if (d.pending) {
            Snapshot scratch{};
            d.top(*d.pending, scratch.data());
            d.pending.reset();
        }
    }
    Snapshot exchange(int64_t cmd, Snapshot seed, Millis timeout) {
        assert(!d.pending);
        d.log.push_back(cmd);
        auto fault = std::exchange(d.fault, Fault::none);
        if (fault == Fault::late) {
            d.pending = cmd;
            throw Timeout();
        }
        if (fault == Fault::skipped) return seed;
        d.top(cmd, seed.data());
        if (fault == Fault::lost) throw Timeout();
        if (fault == Fault::slow) std::this_thread::sleep_for(timeout + Millis(2));
        if (fault == Fault::corrupt) ++seed[0];
        if (fault == Fault::stale) seed.fill(0);
        if (fault == Fault::bad_high) seed[15] |= remove_bit;
        return seed;
    }
};
using Client = Session<Queue>;

template<class Error, class Action>
void fails(Action action) {
    try { action(); } catch (const Error &) { return; }
    throw std::runtime_error("expected failure");
}

void faults(const char *path) {
    Device d{hr9};
    Snapshot raw{};
    hr9(7, raw.data());
    d.fault = Fault::skipped;
    fails<std::runtime_error>([&]{ Client bad(path, Inventory::checked, Millis(50), d); });
    d.log.clear();
    Client s(path, Inventory::checked, Millis(50), d);
    fails<std::system_error>([&]{ Client other(path, Inventory::checked, Millis(50), d); });
    for (int64_t cmd : {-1L, query+1, reset+1, remove_bit})
        fails<std::invalid_argument>([&]{ s.send(cmd); });
    assert((d.log == std::vector<int64_t>{reset, query}));
    s.send(1);
    s.send(3);
    auto equal = s.send(query);
    s.send(remove_bit+1);
    s.send(reset);
    s.send(2);
    s.send(2);
    assert(equal == s.send(query));
    auto count = d.log.size();
    fails<std::invalid_argument>([&]{ s.send(remove_bit+1); });
    assert(d.log.size() == count);
    s.send(0x80000000);
    s.send(0x7fc00001);
    fails<std::invalid_argument>([&]{ s.send(remove_bit); });
    fails<std::invalid_argument>([&]{ s.send(remove_bit+0x7fc00002); });
    const auto confirmed = s.send(query);
    assert((*confirmed)[15] == 0x7fc00000);
    d.fault = Fault::late;
    fails<Timeout>([&]{ s.send(remove_bit+2); });
    assert(s.phase() == Phase::uncertain && s.confirmed_size() == 4);
    count = d.log.size();
    for (auto cmd : {remove_bit+2, int64_t(1), reset, query})
        fails<std::logic_error>([&]{ s.send(cmd); });
    d.blocked = true;
    fails<Timeout>([&]{ s.recover(); });
    assert(d.log.size() == count);
    d.blocked = false;
    d.fault = Fault::lost; // RESET completed but recovery itself timed out.
    fails<Timeout>([&]{ s.recover(); });
    assert(s.phase() == Phase::uncertain);
    s.recover();
    assert(s.send(query) == confirmed);
    for (auto fault : {Fault::lost, Fault::slow, Fault::corrupt, Fault::skipped,
                       Fault::stale, Fault::bad_high}) {
        d.fault = fault;
        const auto cmd = fault == Fault::lost ? remove_bit+2 :
                         fault == Fault::slow || fault == Fault::corrupt ? 7 : query;
        if (fault == Fault::slow || fault == Fault::lost)
            fails<Timeout>([&]{ s.send(cmd); });
        else fails<std::runtime_error>([&]{ s.send(cmd); });
        assert(s.phase() == Phase::uncertain && s.confirmed_size() == 4);
        s.recover();
        assert(s.send(query) == confirmed);
    }
    d.fault = Fault::lost;
    fails<Timeout>([&]{ s.send(reset); });
    assert(s.phase() == Phase::uncertain && s.confirmed_size() == 4);
    s.recover();
    assert(s.send(query) == confirmed);
    s.send(remove_bit+2);
    s.send(remove_bit+2);
    fails<std::invalid_argument>([&]{ s.send(remove_bit+2); });
    s.send(reset);
    auto insert = [&]{ for (int i=0; i<2048; ++i) s.send(1); };
    std::thread worker(insert);
    insert();
    worker.join();
    fails<std::length_error>([&]{ s.send(1); });
    assert((*s.send(query))[0] == 4096);
    s.close();
    fails<std::logic_error>([&]{ s.send(query); });
    Client caller(path, Inventory::caller_owned, Millis(50), d);
    assert(caller.send(query) == Snapshot{});
    caller.send(5);
    caller.send(remove_bit+5);
    d.fault = Fault::lost;
    fails<Timeout>([&]{ caller.send(7); });
    fails<std::logic_error>([&]{ caller.recover(); });
    caller.close();
    Client next(path, Inventory::checked, Millis(50), d);
    assert(next.send(query) == Snapshot{});
    puts("HR104_SESSION_PASS");
}

int main(int argc, char **argv) {
    if (argc == 2) { faults(argv[1]); return 0; }
    FILE *f = fopen("events", "rb");
    if (!f) return 1;
    Device a{hr9}, b{audit_stream};
    Client left("events", Inventory::checked, Millis(5000), a);
    Client right(".", Inventory::checked, Millis(5000), b);
    char row[19] = {};
    int n = 0;
    while (fread(row, 1, 18, f) == 18) {
        if (row[0] != 'A' && row[0] != 'B') return 2;
        char *end;
        const int64_t cmd = strtoll(row+1, &end, 16);
        if (end != row+18) return 3;
        auto &client = row[0] == 'A' ? left : right;
        if (cmd < 0 || (cmd > query && cmd != reset)) {
            // The raw protocol ignores reserved words. The session must reject.
            fails<std::invalid_argument>([&]{ client.send(cmd); });
        } else if (auto out = client.send(cmd)) {
            for (auto word : *out) printf("%lld ", (long long)word);
            puts("");
        }
        ++n;
    }
    if (ferror(f) || ftell(f) != 18L*n) return 4;
    fclose(f);
    printf("%d\n", n);
}
