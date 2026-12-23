#pragma once

// HR10.4 ordered host protocol for the HR10.3 ABI. Queue owns an exclusive
// transport until destruction, including any late completion after a timeout.
#include <algorithm>
#include <array>
#include <chrono>
#include <cerrno>
#include <cstdint>
#include <fcntl.h>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <sys/file.h>
#include <system_error>
#include <unistd.h>
#include <utility>
#include <vector>

namespace sounio::f32 {
using Snapshot = std::array<int64_t, 16>;
using Millis = std::chrono::milliseconds;
constexpr int64_t remove_bit = 1LL << 32;
constexpr int64_t query = 2LL << 32;
constexpr int64_t reset = 3LL << 32;
enum class Phase { closed, initializing, ready, uncertain, ended };
enum class Inventory { checked, caller_owned };
struct Timeout : std::runtime_error { Timeout() : runtime_error("completion uncertain") {} };

class Lease {
    int fd;
public:
    // All cooperating clients use the same existing device inode. Never
    // unlink it. XRT also enforces exclusive access on the selected CU.
    explicit Lease(const char *path) : fd(::open(path, O_RDONLY | O_CLOEXEC)) {
        if (fd < 0) throw std::system_error(errno, std::generic_category(), "open lease");
        if (::flock(fd, LOCK_EX | LOCK_NB)) {
            int error = errno;
            ::close(fd);
            throw std::system_error(error, std::generic_category(), "CU lease unavailable");
        }
    }
    Lease(const Lease &) = delete;
    Lease &operator=(const Lease &) = delete;
    ~Lease() { ::close(fd); }
};

// Independent, constant-space check of the 15 raw coordinates. A length
// check alone cannot distinguish replacement of one live word by another.
inline void translate(Snapshot &s, uint32_t bits, int64_t op) {
    const unsigned exp = (bits >> 23) & 255;
    const unsigned frac = bits & 0x7fffff;
    if (exp == 255) {
        s[frac ? 10 : 11 + (bits >> 31)] += op;
    } else if (bits == 0x80000000u) {
        s[13] += op;
    } else {
        s[14] += op;
        const unsigned shift = exp ? exp - 1 : 0;
        const uint64_t mant = exp ? 0x800000u | frac : frac;
        const uint64_t w = mant << (shift % 32);
        const int64_t sign = bits >> 31 ? -op : op;
        s[shift / 32] += sign * int64_t(uint32_t(w));
        s[shift / 32 + 1] += sign * int64_t(w >> 32);
    }
}

template<class Queue>
class Session {
    mutable std::mutex lock;
    std::optional<Lease> lease;
    std::unique_ptr<Queue> queue;
    Phase phase_ = Phase::closed;
    const Millis timeout;
    const pid_t owner = ::getpid();
    std::optional<std::vector<uint32_t>> live;
    size_t size_ = 0;
    Snapshot expected{};
    uint32_t serial = 0;

    void check_owner() const {
        if (::getpid() != owner) throw std::logic_error("inherited session");
    }

    Snapshot transfer(int64_t cmd) {
        Snapshot seed;
        ++serial;
        for (size_t i = 0; i < seed.size(); ++i)
            seed[i] = -(1LL << 50) - int64_t(serial) * 16 - int64_t(i);
        const auto start = std::chrono::steady_clock::now();
        Snapshot result = queue->exchange(cmd, seed, timeout);
        if (std::chrono::steady_clock::now() - start >= timeout) throw Timeout();
        if (cmd != query && result != seed)
            throw std::runtime_error("unexpected non-query write");
        return result;
    }

    Snapshot read(const Snapshot &ref) {
        auto result = transfer(query);
        if (!std::equal(ref.begin(), ref.begin() + 15, result.begin()) ||
            result[15] < 0 || result[15] >= remove_bit)
            throw std::runtime_error("missing or stale snapshot");
        return result;
    }

    void clear_and_check() {
        transfer(reset);
        if (read(Snapshot{}) != Snapshot{}) throw std::runtime_error("nonempty RESET");
    }

    void ready() const {
        if (phase_ != Phase::ready) throw std::logic_error("session is not ready");
    }

public:
    // Lease precedes transport construction. On failure, unwind the queue
    // before dropping the lease. One session owns exactly one ordered queue.
    template<class... Args>
    Session(const char *path, Inventory inventory, Millis deadline, Args&&... args)
        : timeout(deadline) {
        if (deadline.count() <= 0) throw std::invalid_argument("positive deadline required");
        if (inventory == Inventory::checked) {
            live.emplace();
            live->reserve(4096);
        }
        lease.emplace(path);
        phase_ = Phase::initializing;
        queue = std::make_unique<Queue>(std::forward<Args>(args)...);
        clear_and_check();
        phase_ = Phase::ready;
    }

    Phase phase() const { std::lock_guard<std::mutex> guard(lock); return phase_; }
    size_t confirmed_size() const { std::lock_guard<std::mutex> guard(lock); return size_; }

    std::optional<Snapshot> send(int64_t cmd) {
        check_owner();
        std::lock_guard<std::mutex> guard(lock);
        ready();
        if (cmd < 0 || (cmd > query && cmd != reset))
            throw std::invalid_argument("reserved command");
        const auto word = uint32_t(cmd);
        size_t pos = 0;
        if (cmd < remove_bit) {
            if (size_ == 4096) throw std::length_error("session full");
        } else if (cmd < query) {
            if (!size_) throw std::invalid_argument("empty removal");
            if (live) {
                auto it = std::find(live->begin(), live->end(), word);
                if (it == live->end()) throw std::invalid_argument("absent word");
                pos = size_t(it - live->begin());
            }
        }

        // No inventory changes before ordered completion. No allocation in
        // the commit path: live storage was reserved during construction.
        phase_ = Phase::uncertain;
        if (cmd == reset) {
            clear_and_check();
            if (live) live->clear();
            expected = {};
            size_ = 0;
        } else if (cmd == query) {
            auto result = read(expected);
            phase_ = Phase::ready;
            return result;
        } else {
            transfer(cmd);
            if (cmd < remove_bit) {
                if (live) live->push_back(word);
                ++size_;
                translate(expected, word, 1);
            } else {
                if (live) {
                    (*live)[pos] = live->back();
                    live->pop_back();
                }
                --size_;
                translate(expected, word, -1);
            }
        }
        phase_ = Phase::ready;
        return std::nullopt;
    }

    // A timeout never authorizes resubmission. Fence the previous run first.
    // Restore the confirmed multiset, even if the lost command actually ran.
    void recover() {
        check_owner();
        std::lock_guard<std::mutex> guard(lock);
        if (phase_ != Phase::uncertain || !live)
            throw std::logic_error("recovery requires an uncertain checked session");
        queue->fence(timeout);
        clear_and_check();
        for (auto word : *live) transfer(word);
        read(expected);
        phase_ = Phase::ready;
    }

    // Also used for external reload, power loss or a change of compute unit.
    void close() {
        check_owner();
        std::lock_guard<std::mutex> guard(lock);
        phase_ = Phase::ended;
        queue.reset();
        lease.reset();
    }
};
} // namespace sounio::f32
