#include "f32_xrt.hpp"
#include <iostream>
using namespace sounio::f32;

static void check(bool ok) {
    if (!ok) throw std::runtime_error("HR107 session invariant failed");
}

// Simulate losing the acknowledgment after a real completed removal.
struct DropAck : XrtQueue {
    using XrtQueue::XrtQueue;
    bool inject = true;
    Snapshot exchange(int64_t cmd, Snapshot seed, Millis timeout) {
        auto result = XrtQueue::exchange(cmd, seed, timeout);
        if (cmd == remove_bit + 1 && inject) {
            inject = false;
            throw Timeout();
        }
        return result;
    }
};

int main(int argc, char **argv) {
    check(argc == 4);
    const auto path = argv[1];
    const std::string bdf = argv[2];
    const xrt::uuid uuid(argv[3]);
    xrt::device device(bdf);
    check(device.get_xclbin_uuid().to_string() == uuid.to_string());
    check(device.register_xclbin(xrt::xclbin(std::string("hr9.hw.xclbin"))).to_string() == uuid.to_string());
    try {
        XrtSession mismatch(path, Inventory::checked, Millis(5000), device, xrt::uuid{});
        check(false);
    } catch (const std::runtime_error &err) {
        check(std::string(err.what()) == "image changed: close session");
    }
    Session<DropAck> s(path, Inventory::checked, Millis(5000), device, uuid);
    try { Lease duplicate(path); check(false); }
    catch (const std::system_error &err) { check(err.code().value() == EWOULDBLOCK); }
    s.send(1);
    auto expected = s.send(query).value();
    check(expected[15] == 1);
    for (auto cmd : {query+1, remove_bit+2}) {
        try { s.send(cmd); check(false); }
        catch (const std::invalid_argument &) {}
    }
    try { s.send(remove_bit+1); check(false); }
    catch (const Timeout &) {}
    check(s.phase() == Phase::uncertain && s.confirmed_size() == 1);
    try { s.send(remove_bit+1); check(false); }
    catch (const std::logic_error &) {}
    s.recover();
    check(s.send(query).value() == expected);
    s.send(remove_bit+1);
    check(s.send(query).value() == Snapshot{});
    s.send(1);
    s.close();
    check(s.phase() == Phase::ended);
    XrtSession next(path, Inventory::checked, Millis(5000), device, uuid);
    check(next.send(query).value() == Snapshot{});
    std::cout << "HR107_SESSION_PASS uuid lease reserved absent injected_ack_loss recovery reopen\n";
}
