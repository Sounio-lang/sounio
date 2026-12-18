// Independent freestanding C++23 twin of stdlib/os/process_observe.sio (L8-1).
// Zero libc: uses only raw Linux x86-64 syscalls via inline asm and _start entry.
// Build (g++ or zig c++):
//   g++ -std=c++23 -O2 -Wall -Wextra -Werror -ffreestanding -nostdlib -fno-exceptions -fno-rtti -static tests/twins/process_observe.cpp -o process_observe_twin

#include <stddef.h>
#include <stdint.h>

extern "C" void* memcpy(void* dst, const void* src, size_t n) {
    auto* d = static_cast<uint8_t*>(dst);
    const auto* s = static_cast<const uint8_t*>(src);
    for (size_t i = 0; i < n; ++i) {
        d[i] = s[i];
    }
    return dst;
}

extern "C" void* memset(void* dst, int c, size_t n) {
    auto* d = static_cast<uint8_t*>(dst);
    const auto v = static_cast<uint8_t>(c);
    for (size_t i = 0; i < n; ++i) {
        d[i] = v;
    }
    return dst;
}

namespace {

inline int64_t syscall6(
    int64_t nr,
    int64_t a1,
    int64_t a2,
    int64_t a3,
    int64_t a4,
    int64_t a5,
    int64_t a6
) {
    int64_t ret = 0;
    register int64_t r10 asm("r10") = a4;
    register int64_t r8 asm("r8") = a5;
    register int64_t r9 asm("r9") = a6;
    asm volatile(
        "syscall"
        : "=a"(ret)
        : "a"(nr), "D"(a1), "S"(a2), "d"(a3), "r"(r10), "r"(r8), "r"(r9)
        : "rcx", "r11", "memory"
    );
    return ret;
}

constexpr int64_t SYS_READ = 0;
constexpr int64_t SYS_WRITE = 1;
constexpr int64_t SYS_CLOSE = 3;
constexpr int64_t SYS_POLL = 7;
constexpr int64_t SYS_DUP2 = 33;
constexpr int64_t SYS_CLONE = 56;
constexpr int64_t SYS_EXECVE = 59;
constexpr int64_t SYS_WAIT4 = 61;
constexpr int64_t SYS_KILL = 62;
constexpr int64_t SYS_FCNTL = 72;
constexpr int64_t SYS_SETPGID = 109;
constexpr int64_t SYS_PRCTL = 157;
constexpr int64_t SYS_CLOCK_GETTIME = 228;
constexpr int64_t SYS_EXIT_GROUP = 231;
constexpr int64_t SYS_OPENAT = 257;
constexpr int64_t SYS_PIPE2 = 293;
constexpr int64_t SYS_PIDFD_SEND_SIGNAL = 424;
constexpr int64_t SYS_PIDFD_OPEN = 434;

constexpr int64_t O_RDONLY = 0;
constexpr int64_t O_NONBLOCK = 2048;
constexpr int64_t O_CLOEXEC = 524288;
constexpr int64_t AT_FDCWD = -100;
constexpr int64_t F_SETFD = 2;
constexpr int64_t F_SETFL = 4;
constexpr int64_t F_DUPFD_CLOEXEC = 1030;
constexpr int16_t K_POLLIN = 0x0001;
constexpr int16_t K_POLLERR = 0x0008;
constexpr int16_t K_POLLHUP = 0x0010;
constexpr int64_t WNOHANG = 1;
constexpr int64_t CLOCK_MONOTONIC = 1;
constexpr int64_t SIGKILL = 9;
constexpr int64_t SIGCHLD = 17;
constexpr int64_t PR_SET_CHILD_SUBREAPER = 36;
constexpr int64_t PR_GET_CHILD_SUBREAPER = 37;

constexpr int64_t EINTR = 4;
constexpr int64_t EIO = 5;
constexpr int64_t EAGAIN = 11;
constexpr int64_t EINVAL = 22;
constexpr int64_t ESRCH = 3;

constexpr int64_t POBS_MAX_CAP = 4096;
constexpr int64_t POBS_MAX_ARGS = 16;
constexpr int64_t POBS_MAX_ENV = 16;

struct KernelPollFd {
    int32_t fd;
    int16_t events;
    int16_t revents;
};
static_assert(sizeof(KernelPollFd) == 8);

struct KernelTimespec {
    int64_t tv_sec;
    int64_t tv_nsec;
};
static_assert(sizeof(KernelTimespec) == 16);

struct KernelTimeval {
    int64_t tv_sec;
    int64_t tv_usec;
};

struct KernelRusage {
    KernelTimeval ru_utime;
    KernelTimeval ru_stime;
    int64_t ru_maxrss;
    int64_t ru_ixrss;
    int64_t ru_idrss;
    int64_t ru_isrss;
    int64_t ru_minflt;
    int64_t ru_majflt;
    int64_t ru_nswap;
    int64_t ru_inblock;
    int64_t ru_oublock;
    int64_t ru_msgsnd;
    int64_t ru_msgrcv;
    int64_t ru_nsignals;
    int64_t ru_nvcsw;
    int64_t ru_nivcsw;
};
static_assert(sizeof(KernelRusage) == 144);
static_assert(offsetof(KernelRusage, ru_maxrss) == 32);

enum class SenderKind : uint8_t { Us, NotUs };

struct SignalSender {
    SenderKind kind = SenderKind::NotUs;
    int64_t limit_ms = 0;
};

enum class OutcomeKind : uint8_t { Exited, Signaled, NotStarted, InstrumentFault };

struct ProcessOutcome {
    OutcomeKind kind = OutcomeKind::InstrumentFault;
    int64_t code_or_sig_or_err = EIO;
    bool core_dumped = false;
    SignalSender sender{};
};

struct ProcessSpec {
    const char* path = nullptr;
    const char* args[POBS_MAX_ARGS]{};
    int64_t argc = 0;
    const char* envp[POBS_MAX_ENV]{};
    int64_t envc = 0;
    int64_t limit_ms = 0;
    int64_t stdout_cap = 0;
    int64_t stderr_cap = 0;
};

struct ProcessObservation {
    ProcessOutcome outcome{};
    uint8_t stdout_data[POBS_MAX_CAP]{};
    int64_t stdout_len = 0;
    bool stdout_truncated = false;
    uint8_t stderr_data[POBS_MAX_CAP]{};
    int64_t stderr_len = 0;
    bool stderr_truncated = false;
    int64_t max_rss_kb = 0;
    int64_t user_time_us = 0;
    int64_t sys_time_us = 0;
    int64_t orphan_count = 0;
};

ProcessObservation make_fault(int64_t err) {
    ProcessObservation obs{};
    obs.outcome.kind = OutcomeKind::InstrumentFault;
    obs.outcome.code_or_sig_or_err = err;
    return obs;
}

ProcessObservation make_not_started(int64_t err) {
    ProcessObservation obs{};
    obs.outcome.kind = OutcomeKind::NotStarted;
    obs.outcome.code_or_sig_or_err = err;
    return obs;
}

void write_all_stdout(const char* buf, size_t n) {
    size_t off = 0;
    while (off < n) {
        int64_t w = syscall6(
            SYS_WRITE,
            1,
            reinterpret_cast<int64_t>(buf + off),
            static_cast<int64_t>(n - off),
            0, 0, 0
        );
        if (w < 0) {
            if (w == -EINTR) continue;
            return;
        }
        if (w == 0) return;
        off += static_cast<size_t>(w);
    }
}

void write_cstr(const char* s) {
    size_t n = 0;
    while (s[n] != '\0') ++n;
    write_all_stdout(s, n);
}

void write_i64(int64_t v) {
    char buf[32];
    size_t pos = 0;
    uint64_t uv = 0;
    if (v < 0) {
        write_all_stdout("-", 1);
        uv = static_cast<uint64_t>(-(v + 1)) + 1ULL;
    } else {
        uv = static_cast<uint64_t>(v);
    }
    if (uv == 0) {
        write_all_stdout("0", 1);
        return;
    }
    while (uv > 0) {
        buf[pos++] = static_cast<char>('0' + (uv % 10));
        uv /= 10;
    }
    char rev[32];
    for (size_t i = 0; i < pos; ++i) {
        rev[i] = buf[pos - 1 - i];
    }
    write_all_stdout(rev, pos);
}

void write_hex(const uint8_t* data, int64_t len) {
    static constexpr char HEX[] = "0123456789abcdef";
    char buf[8192];
    int64_t out_n = 0;
    for (int64_t i = 0; i < len && i < POBS_MAX_CAP; ++i) {
        uint8_t b = data[i];
        buf[out_n++] = HEX[(b >> 4) & 0xF];
        buf[out_n++] = HEX[b & 0xF];
    }
    if (out_n > 0) {
        write_all_stdout(buf, static_cast<size_t>(out_n));
    }
}

void close_if_nonneg(int64_t fd) {
    if (fd >= 0) {
        syscall6(SYS_CLOSE, fd, 0, 0, 0, 0, 0);
    }
}

[[noreturn]] void child_fail_and_exit(int64_t exec_w, int32_t kind, int32_t err_no) {
    int32_t msg[2] = {kind, err_no};
    const auto* ptr = reinterpret_cast<const uint8_t*>(msg);
    size_t off = 0;
    while (off < sizeof(msg)) {
        int64_t w = syscall6(
            SYS_WRITE,
            exec_w,
            reinterpret_cast<int64_t>(ptr + off),
            static_cast<int64_t>(sizeof(msg) - off),
            0, 0, 0
        );
        if (w < 0) {
            if (w == -EINTR) continue;
            break;
        }
        if (w == 0) break;
        off += static_cast<size_t>(w);
    }
    syscall6(SYS_CLOSE, exec_w, 0, 0, 0, 0, 0);
    syscall6(SYS_EXIT_GROUP, 127, 0, 0, 0, 0, 0);
    __builtin_unreachable();
}

int64_t monotonic_ns() {
    KernelTimespec ts{};
    int64_t rc = syscall6(SYS_CLOCK_GETTIME, CLOCK_MONOTONIC, reinterpret_cast<int64_t>(&ts), 0, 0, 0, 0);
    if (rc < 0) return rc;
    return ts.tv_sec * 1000000000LL + ts.tv_nsec;
}

int64_t drain_fd(int64_t fd, uint8_t* dst, int64_t& len, bool& truncated, int64_t cap) {
    uint8_t scratch[4096];
    while (true) {
        int64_t n = syscall6(SYS_READ, fd, reinterpret_cast<int64_t>(scratch), sizeof(scratch), 0, 0, 0);
        if (n < 0) {
            if (n == -EINTR) continue;
            if (n == -EAGAIN) return 0;
            return n;
        }
        if (n == 0) return 1;
        int64_t take = 0;
        if (len < cap) {
            int64_t room = cap - len;
            take = n < room ? n : room;
            for (int64_t i = 0; i < take; ++i) {
                dst[len + i] = scratch[i];
            }
            len += take;
        }
        if (n > take) {
            truncated = true;
        }
    }
}

int64_t reap_blocking(int64_t pid, KernelRusage* ru_out, int32_t* wstatus_out) {
    while (true) {
        int32_t st = 0;
        int64_t rc = syscall6(
            SYS_WAIT4,
            pid,
            reinterpret_cast<int64_t>(&st),
            0,
            reinterpret_cast<int64_t>(ru_out),
            0, 0
        );
        if (rc < 0 && rc == -EINTR) continue;
        if (wstatus_out != nullptr) *wstatus_out = st;
        return rc;
    }
}

int64_t reap_pgroup_and_count_orphans(int64_t pgid) {
    while (true) {
        int32_t st = 0;
        int64_t z = syscall6(SYS_WAIT4, -pgid, reinterpret_cast<int64_t>(&st), WNOHANG, 0, 0, 0);
        if (z < 0 && z == -EINTR) continue;
        if (z <= 0) break;
    }
    int64_t krc = syscall6(SYS_KILL, -pgid, SIGKILL, 0, 0, 0, 0);
    int64_t orphans = 0;
    while (true) {
        int32_t st = 0;
        int64_t r = syscall6(SYS_WAIT4, -pgid, reinterpret_cast<int64_t>(&st), 0, 0, 0, 0);
        if (r < 0) {
            if (r == -EINTR) continue;
            break;
        }
        if (r > 0) {
            ++orphans;
            syscall6(SYS_KILL, -pgid, SIGKILL, 0, 0, 0, 0);
        }
    }
    if (krc == 0 && orphans == 0) orphans = 1;
    return orphans;
}

ProcessObservation decode_wait_observation(
    int32_t wstatus,
    bool limit_elapsed,
    bool sent_kill,
    int64_t kill_sig,
    int64_t limit_ms,
    const KernelRusage& ru
) {
    ProcessObservation obs{};
    int32_t termsig = wstatus & 127;
    if (termsig == 0) {
        obs.outcome.kind = OutcomeKind::Exited;
        obs.outcome.code_or_sig_or_err = (wstatus >> 8) & 255;
    } else if (termsig != 127) {
        obs.outcome.kind = OutcomeKind::Signaled;
        obs.outcome.code_or_sig_or_err = termsig;
        obs.outcome.core_dumped = (wstatus & 128) != 0;
        if (limit_elapsed && sent_kill && termsig == kill_sig) {
            obs.outcome.sender.kind = SenderKind::Us;
            obs.outcome.sender.limit_ms = limit_ms;
        } else {
            obs.outcome.sender.kind = SenderKind::NotUs;
            obs.outcome.sender.limit_ms = 0;
        }
    } else {
        obs.outcome.kind = OutcomeKind::InstrumentFault;
        obs.outcome.code_or_sig_or_err = EINVAL;
    }
    obs.max_rss_kb = ru.ru_maxrss;
    obs.user_time_us = ru.ru_utime.tv_sec * 1000000LL + ru.ru_utime.tv_usec;
    obs.sys_time_us = ru.ru_stime.tv_sec * 1000000LL + ru.ru_stime.tv_usec;
    return obs;
}

ProcessObservation observe_process(const ProcessSpec& spec) {
    if (spec.argc < 0 || spec.argc > POBS_MAX_ARGS) return make_fault(EINVAL);
    if (spec.envc < 0 || spec.envc > POBS_MAX_ENV) return make_fault(EINVAL);
    if (spec.limit_ms < 0) return make_fault(EINVAL);
    if (spec.stdout_cap < 0 || spec.stdout_cap > POBS_MAX_CAP) return make_fault(EINVAL);
    if (spec.stderr_cap < 0 || spec.stderr_cap > POBS_MAX_CAP) return make_fault(EINVAL);
    if (spec.path == nullptr || spec.path[0] == '\0') return make_fault(EINVAL);

    const char* argv_ptrs[POBS_MAX_ARGS + 1]{};
    if (spec.argc == 0) {
        argv_ptrs[0] = spec.path;
        argv_ptrs[1] = nullptr;
    } else {
        for (int64_t i = 0; i < spec.argc; ++i) argv_ptrs[i] = spec.args[i];
        argv_ptrs[spec.argc] = nullptr;
    }
    const char* envp_ptrs[POBS_MAX_ENV + 1]{};
    for (int64_t i = 0; i < spec.envc; ++i) envp_ptrs[i] = spec.envp[i];
    envp_ptrs[spec.envc] = nullptr;

    int32_t prev_subreaper = 0;
    int64_t get_sub_rc = syscall6(
        SYS_PRCTL, PR_GET_CHILD_SUBREAPER, reinterpret_cast<int64_t>(&prev_subreaper), 0, 0, 0, 0
    );
    int64_t set_sub_rc = syscall6(SYS_PRCTL, PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0, 0);
    if (set_sub_rc < 0) return make_fault(-set_sub_rc);
    auto restore_sub = [&]() {
        if (get_sub_rc == 0) {
            syscall6(SYS_PRCTL, PR_SET_CHILD_SUBREAPER, prev_subreaper, 0, 0, 0, 0);
        }
    };

    int32_t pfd_out[2]{-1, -1};
    int32_t pfd_err[2]{-1, -1};
    int32_t pfd_exec[2]{-1, -1};
    int64_t p1 = syscall6(SYS_PIPE2, reinterpret_cast<int64_t>(pfd_out), O_CLOEXEC, 0, 0, 0, 0);
    if (p1 < 0) { restore_sub(); return make_fault(-p1); }
    int64_t p2 = syscall6(SYS_PIPE2, reinterpret_cast<int64_t>(pfd_err), O_CLOEXEC, 0, 0, 0, 0);
    if (p2 < 0) {
        close_if_nonneg(pfd_out[0]); close_if_nonneg(pfd_out[1]);
        restore_sub();
        return make_fault(-p2);
    }
    int64_t p3 = syscall6(SYS_PIPE2, reinterpret_cast<int64_t>(pfd_exec), O_CLOEXEC, 0, 0, 0, 0);
    if (p3 < 0) {
        close_if_nonneg(pfd_out[0]); close_if_nonneg(pfd_out[1]);
        close_if_nonneg(pfd_err[0]); close_if_nonneg(pfd_err[1]);
        restore_sub();
        return make_fault(-p3);
    }

    int64_t nb1 = syscall6(SYS_FCNTL, pfd_out[0], F_SETFL, O_NONBLOCK, 0, 0, 0);
    int64_t nb2 = syscall6(SYS_FCNTL, pfd_err[0], F_SETFL, O_NONBLOCK, 0, 0, 0);
    if (nb1 < 0 || nb2 < 0) {
        int64_t err = nb1 < 0 ? -nb1 : -nb2;
        close_if_nonneg(pfd_out[0]); close_if_nonneg(pfd_out[1]);
        close_if_nonneg(pfd_err[0]); close_if_nonneg(pfd_err[1]);
        close_if_nonneg(pfd_exec[0]); close_if_nonneg(pfd_exec[1]);
        restore_sub();
        return make_fault(err);
    }

    int64_t pid = syscall6(SYS_CLONE, SIGCHLD, 0, 0, 0, 0, 0);
    if (pid < 0) {
        close_if_nonneg(pfd_out[0]); close_if_nonneg(pfd_out[1]);
        close_if_nonneg(pfd_err[0]); close_if_nonneg(pfd_err[1]);
        close_if_nonneg(pfd_exec[0]); close_if_nonneg(pfd_exec[1]);
        restore_sub();
        return make_fault(-pid);
    }

    if (pid == 0) {
        close_if_nonneg(pfd_out[0]);
        close_if_nonneg(pfd_err[0]);
        close_if_nonneg(pfd_exec[0]);

        int64_t pgrc = syscall6(SYS_SETPGID, 0, 0, 0, 0, 0, 0);
        if (pgrc < 0) child_fail_and_exit(pfd_exec[1], 2, static_cast<int32_t>(-pgrc));

        static constexpr char DEVNULL[] = "/dev/null";
        int64_t devnull = syscall6(
            SYS_OPENAT, AT_FDCWD, reinterpret_cast<int64_t>(DEVNULL), O_RDONLY | O_CLOEXEC, 0, 0, 0
        );
        if (devnull >= 0) {
            if (devnull != 0) {
                syscall6(SYS_DUP2, devnull, 0, 0, 0, 0, 0);
                syscall6(SYS_CLOSE, devnull, 0, 0, 0, 0, 0);
            } else {
                syscall6(SYS_FCNTL, 0, F_SETFD, 0, 0, 0, 0);
            }
        }

        int64_t safe_err_w = pfd_err[1];
        if (safe_err_w == 1) {
            int64_t moved = syscall6(SYS_FCNTL, safe_err_w, F_DUPFD_CLOEXEC, 3, 0, 0, 0);
            if (moved < 0) child_fail_and_exit(pfd_exec[1], 2, static_cast<int32_t>(-moved));
            syscall6(SYS_CLOSE, safe_err_w, 0, 0, 0, 0, 0);
            safe_err_w = moved;
        }

        if (pfd_out[1] != 1) {
            int64_t d1 = syscall6(SYS_DUP2, pfd_out[1], 1, 0, 0, 0, 0);
            if (d1 < 0) child_fail_and_exit(pfd_exec[1], 2, static_cast<int32_t>(-d1));
            syscall6(SYS_CLOSE, pfd_out[1], 0, 0, 0, 0, 0);
        } else {
            syscall6(SYS_FCNTL, 1, F_SETFD, 0, 0, 0, 0);
        }

        if (safe_err_w != 2) {
            int64_t d2 = syscall6(SYS_DUP2, safe_err_w, 2, 0, 0, 0, 0);
            if (d2 < 0) child_fail_and_exit(pfd_exec[1], 2, static_cast<int32_t>(-d2));
            syscall6(SYS_CLOSE, safe_err_w, 0, 0, 0, 0, 0);
        } else {
            syscall6(SYS_FCNTL, 2, F_SETFD, 0, 0, 0, 0);
        }

        int64_t ex_rc = syscall6(
            SYS_EXECVE,
            reinterpret_cast<int64_t>(spec.path),
            reinterpret_cast<int64_t>(argv_ptrs),
            reinterpret_cast<int64_t>(envp_ptrs),
            0, 0, 0
        );
        child_fail_and_exit(pfd_exec[1], 1, static_cast<int32_t>(-ex_rc));
    }

    syscall6(SYS_SETPGID, pid, pid, 0, 0, 0, 0);
    close_if_nonneg(pfd_out[1]);
    close_if_nonneg(pfd_err[1]);
    close_if_nonneg(pfd_exec[1]);

    int64_t pidfd = syscall6(SYS_PIDFD_OPEN, pid, 0, 0, 0, 0, 0);
    if (pidfd < 0) {
        syscall6(SYS_KILL, -pid, SIGKILL, 0, 0, 0, 0);
        reap_blocking(pid, nullptr, nullptr);
        reap_pgroup_and_count_orphans(pid);
        close_if_nonneg(pfd_exec[0]);
        close_if_nonneg(pfd_out[0]);
        close_if_nonneg(pfd_err[0]);
        restore_sub();
        return make_fault(-pidfd);
    }

    int32_t exec_msg[2]{0, 0};
    auto* exec_bytes = reinterpret_cast<uint8_t*>(exec_msg);
    size_t exec_got = 0;
    int64_t exec_read_err = 0;
    while (exec_got < sizeof(exec_msg)) {
        int64_t er = syscall6(
            SYS_READ,
            pfd_exec[0],
            reinterpret_cast<int64_t>(exec_bytes + exec_got),
            static_cast<int64_t>(sizeof(exec_msg) - exec_got),
            0, 0, 0
        );
        if (er < 0) {
            if (er == -EINTR) continue;
            exec_read_err = -er;
            break;
        }
        if (er == 0) break;
        exec_got += static_cast<size_t>(er);
    }
    close_if_nonneg(pfd_exec[0]);

    if (exec_read_err != 0 || (exec_got > 0 && exec_got < sizeof(exec_msg))) {
        syscall6(SYS_KILL, -pid, SIGKILL, 0, 0, 0, 0);
        reap_blocking(pid, nullptr, nullptr);
        reap_pgroup_and_count_orphans(pid);
        close_if_nonneg(pidfd);
        close_if_nonneg(pfd_out[0]);
        close_if_nonneg(pfd_err[0]);
        restore_sub();
        return make_fault(exec_read_err != 0 ? exec_read_err : EIO);
    }

    if (exec_got == sizeof(exec_msg)) {
        reap_blocking(pid, nullptr, nullptr);
        reap_pgroup_and_count_orphans(pid);
        close_if_nonneg(pidfd);
        close_if_nonneg(pfd_out[0]);
        close_if_nonneg(pfd_err[0]);
        restore_sub();
        if (exec_msg[0] == 1) return make_not_started(exec_msg[1]);
        return make_fault(exec_msg[1]);
    }

    int64_t t0 = monotonic_ns();
    if (t0 < 0) {
        syscall6(SYS_KILL, -pid, SIGKILL, 0, 0, 0, 0);
        reap_blocking(pid, nullptr, nullptr);
        reap_pgroup_and_count_orphans(pid);
        close_if_nonneg(pidfd);
        close_if_nonneg(pfd_out[0]);
        close_if_nonneg(pfd_err[0]);
        restore_sub();
        return make_fault(-t0);
    }
    int64_t deadline_ns = t0 + spec.limit_ms * 1000000LL;

    ProcessObservation obs{};
    bool out_open = true;
    bool err_open = true;
    bool limit_elapsed = false;
    bool sent_kill = false;
    int64_t loop_fault = 0;

    while (true) {
        int64_t now_ns = monotonic_ns();
        if (now_ns < 0) {
            loop_fault = -now_ns;
            break;
        }
        if (now_ns >= deadline_ns) {
            limit_elapsed = true;
            int64_t sr = syscall6(SYS_PIDFD_SEND_SIGNAL, pidfd, SIGKILL, 0, 0, 0, 0);
            if (sr == 0) {
                sent_kill = true;
            } else if (sr != -ESRCH) {
                loop_fault = -sr;
            }
            break;
        }

        int64_t rem_ns = deadline_ns - now_ns;
        int64_t timeout_ms = (rem_ns + 999999LL) / 1000000LL;
        if (timeout_ms < 1) timeout_ms = 1;

        KernelPollFd pfds[3]{
            {out_open ? static_cast<int32_t>(pfd_out[0]) : -1, K_POLLIN, 0},
            {err_open ? static_cast<int32_t>(pfd_err[0]) : -1, K_POLLIN, 0},
            {static_cast<int32_t>(pidfd), K_POLLIN, 0},
        };
        int64_t pr = syscall6(SYS_POLL, reinterpret_cast<int64_t>(pfds), 3, timeout_ms, 0, 0, 0);
        if (pr < 0) {
            if (pr == -EINTR) continue;
            loop_fault = -pr;
            break;
        }

        if (out_open && (pfds[0].revents & (K_POLLIN | K_POLLHUP | K_POLLERR)) != 0) {
            int64_t dr = drain_fd(pfd_out[0], obs.stdout_data, obs.stdout_len, obs.stdout_truncated, spec.stdout_cap);
            if (dr < 0) { loop_fault = -dr; break; }
            if (dr == 1) out_open = false;
        }
        if (err_open && (pfds[1].revents & (K_POLLIN | K_POLLHUP | K_POLLERR)) != 0) {
            int64_t dr = drain_fd(pfd_err[0], obs.stderr_data, obs.stderr_len, obs.stderr_truncated, spec.stderr_cap);
            if (dr < 0) { loop_fault = -dr; break; }
            if (dr == 1) err_open = false;
        }
        if ((pfds[2].revents & (K_POLLIN | K_POLLHUP | K_POLLERR)) != 0) {
            break;
        }
    }

    if (loop_fault != 0) {
        syscall6(SYS_KILL, -pid, SIGKILL, 0, 0, 0, 0);
        reap_blocking(pid, nullptr, nullptr);
        reap_pgroup_and_count_orphans(pid);
        close_if_nonneg(pidfd);
        close_if_nonneg(pfd_out[0]);
        close_if_nonneg(pfd_err[0]);
        restore_sub();
        return make_fault(loop_fault);
    }

    KernelRusage ru{};
    int32_t raw_wstatus = 0;
    int64_t wrc = reap_blocking(pid, &ru, &raw_wstatus);
    if (wrc < 0) {
        syscall6(SYS_KILL, -pid, SIGKILL, 0, 0, 0, 0);
        reap_pgroup_and_count_orphans(pid);
        close_if_nonneg(pidfd);
        close_if_nonneg(pfd_out[0]);
        close_if_nonneg(pfd_err[0]);
        restore_sub();
        return make_fault(-wrc);
    }

    int64_t orphans = reap_pgroup_and_count_orphans(pid);

    if (out_open) {
        int64_t dr1 = drain_fd(pfd_out[0], obs.stdout_data, obs.stdout_len, obs.stdout_truncated, spec.stdout_cap);
        if (dr1 < 0) {
            close_if_nonneg(pidfd);
            close_if_nonneg(pfd_out[0]);
            close_if_nonneg(pfd_err[0]);
            restore_sub();
            return make_fault(-dr1);
        }
    }
    if (err_open) {
        int64_t dr2 = drain_fd(pfd_err[0], obs.stderr_data, obs.stderr_len, obs.stderr_truncated, spec.stderr_cap);
        if (dr2 < 0) {
            close_if_nonneg(pidfd);
            close_if_nonneg(pfd_out[0]);
            close_if_nonneg(pfd_err[0]);
            restore_sub();
            return make_fault(-dr2);
        }
    }

    close_if_nonneg(pidfd);
    close_if_nonneg(pfd_out[0]);
    close_if_nonneg(pfd_err[0]);
    restore_sub();

    ProcessObservation decoded = decode_wait_observation(
        raw_wstatus, limit_elapsed, sent_kill, SIGKILL, spec.limit_ms, ru
    );
    memcpy(decoded.stdout_data, obs.stdout_data, static_cast<size_t>(obs.stdout_len));
    decoded.stdout_len = obs.stdout_len;
    decoded.stdout_truncated = obs.stdout_truncated;
    memcpy(decoded.stderr_data, obs.stderr_data, static_cast<size_t>(obs.stderr_len));
    decoded.stderr_len = obs.stderr_len;
    decoded.stderr_truncated = obs.stderr_truncated;
    decoded.orphan_count = orphans;
    return decoded;
}

void write_outcome(const ProcessOutcome& out) {
    switch (out.kind) {
        case OutcomeKind::Exited:
            write_cstr("Exited(");
            write_i64(out.code_or_sig_or_err);
            write_cstr(")");
            break;
        case OutcomeKind::Signaled:
            write_cstr("Signaled(");
            write_i64(out.code_or_sig_or_err);
            write_cstr(",");
            write_cstr(out.core_dumped ? "true" : "false");
            write_cstr(",");
            if (out.sender.kind == SenderKind::Us) {
                write_cstr("Us(");
                write_i64(out.sender.limit_ms);
                write_cstr(")");
            } else {
                write_cstr("NotUs");
            }
            write_cstr(")");
            break;
        case OutcomeKind::NotStarted:
            write_cstr("NotStarted(");
            write_i64(out.code_or_sig_or_err);
            write_cstr(")");
            break;
        case OutcomeKind::InstrumentFault:
            write_cstr("InstrumentFault(");
            write_i64(out.code_or_sig_or_err);
            write_cstr(")");
            break;
    }
}

void emit_row(const char* name, const ProcessObservation& obs) {
    write_cstr(name);
    write_cstr("\t");
    write_outcome(obs.outcome);
    write_cstr("\t");
    write_i64(obs.stdout_len);
    write_cstr("\t");
    write_cstr(obs.stdout_truncated ? "true" : "false");
    write_cstr("\t");
    write_hex(obs.stdout_data, obs.stdout_len);
    write_cstr("\t");
    write_i64(obs.stderr_len);
    write_cstr("\t");
    write_cstr(obs.stderr_truncated ? "true" : "false");
    write_cstr("\t");
    write_hex(obs.stderr_data, obs.stderr_len);
    write_cstr("\t");
    write_i64(obs.orphan_count);
    write_cstr("\t");
    write_i64(obs.max_rss_kb);
    write_cstr("\t");
    write_i64(obs.user_time_us);
    write_cstr("\t");
    write_i64(obs.sys_time_us);
    write_cstr("\n");
}

void run_fixture_case(
    const char* name,
    const char* path,
    const char* arg1,
    int64_t limit_ms,
    int64_t out_cap,
    int64_t err_cap
) {
    ProcessSpec spec{};
    spec.path = path;
    spec.args[0] = path;
    if (arg1 != nullptr) {
        spec.args[1] = arg1;
        spec.argc = 2;
    } else {
        spec.argc = 1;
    }
    spec.limit_ms = limit_ms;
    spec.stdout_cap = out_cap;
    spec.stderr_cap = err_cap;
    ProcessObservation obs = observe_process(spec);
    emit_row(name, obs);
}

}  // namespace

extern "C" [[noreturn]] void c_entry(const uint64_t* sp) {
    int64_t argc = static_cast<int64_t>(sp[0]);
    const char* const* argv = reinterpret_cast<const char* const*>(&sp[1]);
    if (argc < 2 || argv[1] == nullptr || argv[1][0] == '\0') {
        write_cstr("usage: process_observe_twin <fixture_elf>\n");
        syscall6(SYS_EXIT_GROUP, 2, 0, 0, 0, 0, 0);
        __builtin_unreachable();
    }
    const char* fixture = argv[1];

    write_cstr("fixture\toutcome\tout_len\tout_trunc\tout_hex\terr_len\terr_trunc\terr_hex\torphans\tmax_rss_kb\tuser_time_us\tsys_time_us\n");

    run_fixture_case("exit_0", fixture, "exit_0", 2000, 4096, 4096);
    run_fixture_case("exit_3", fixture, "exit_3", 2000, 4096, 4096);
    run_fixture_case("exit_124", fixture, "exit_124", 2000, 4096, 4096);
    run_fixture_case("exit_127", fixture, "exit_127", 2000, 4096, 4096);
    run_fixture_case("exit_137", fixture, "exit_137", 2000, 4096, 4096);
    run_fixture_case("loop_timeout", fixture, "loop", 100, 4096, 4096);
    run_fixture_case("raise_sigsegv", fixture, "sigsegv", 2000, 4096, 4096);
    run_fixture_case("nonexistent_path", "/nonexistent/sounio_l8_missing_binary", nullptr, 2000, 4096, 4096);
    run_fixture_case("interleaved_stdio", fixture, "interleaved", 2000, 4096, 4096);
    run_fixture_case("interleaved_capped", fixture, "interleaved", 2000, 10, 8);
    run_fixture_case("flood_pipes_capped", fixture, "flood", 5000, 32, 32);
    run_fixture_case("orphan_fork", fixture, "orphan", 2000, 4096, 4096);
    run_fixture_case("rss_touch_8mb", fixture, "rss_touch", 2000, 4096, 4096);

    run_fixture_case("fault_bad_cap", fixture, "exit_0", 100, 5000, 4096);

    KernelRusage ru{};
    emit_row("vec_race_exited_after_kill", decode_wait_observation(0, true, true, SIGKILL, 100, ru));
    emit_row("vec_race_sigsegv_after_kill", decode_wait_observation(128 + 11, true, true, SIGKILL, 100, ru));
    emit_row("vec_timeout_us", decode_wait_observation(SIGKILL, true, true, SIGKILL, 100, ru));
    emit_row("vec_ext_sigkill", decode_wait_observation(SIGKILL, false, false, SIGKILL, 100, ru));

    ru.ru_utime.tv_sec = 1;
    ru.ru_utime.tv_usec = 250;
    ru.ru_stime.tv_sec = 2;
    ru.ru_stime.tv_usec = 500;
    ru.ru_maxrss = 4321;
    emit_row("vec_rusage_exact", decode_wait_observation(7 << 8, false, false, SIGKILL, 100, ru));

    syscall6(SYS_EXIT_GROUP, 0, 0, 0, 0, 0, 0);
    __builtin_unreachable();
}

asm(
    ".text\n"
    ".globl _start\n"
    ".type _start, @function\n"
    "_start:\n"
    "    xor %rbp, %rbp\n"
    "    mov %rsp, %rdi\n"
    "    and $-16, %rsp\n"
    "    call c_entry\n"
    "    ud2\n"
);
