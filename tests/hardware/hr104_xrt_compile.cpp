// Compile-only API smoke test. Requires the preloaded image to run.
#include "f32_xrt.hpp"

void check_api(const char *path, const std::string &bdf, const xrt::uuid &uuid) {
    using namespace sounio::f32;
    XrtSession session(path, Inventory::checked, Millis(5000), bdf, uuid);
    try {
        session.send(1);
        session.send(query);
    } catch (const Timeout &) {
        session.recover();
    }
    session.close();
}
