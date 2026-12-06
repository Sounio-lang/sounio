// Independent C++23 conformance harness twin for C1 canonical CBOR (ADR-009).
//
// ADR-009 §1 provenance:
// - Independently authored from the C1 conformance specification, RFC 8259,
//   RFC 8949 §4.2, and FIPS 180-4 (not transliterated from Sounio).
// - Statically typed C++23 (-std=c++23 -O2 -static -Wall -Wextra -Wpedantic -Werror).
// - Pinned toolchain: g++ (Debian 14.2.0-19) 14.2.0.
// - Insufficiency rationale: The Sounio harness is compiled by Madaros, the same
//   compiler under test for codex-sio and agy-sio; an independent C++23 twin is
//   required so shared compiler/codegen/SHA-256/subprocess bugs cannot mask a defect.

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <poll.h>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#include <unordered_map>
#include <variant>
#include <vector>

extern char** environ;

namespace {

using Byte = std::uint8_t;
using Bytes = std::vector<Byte>;

[[noreturn]] void die(const std::string& msg) {
    std::cerr << msg << '\n';
    std::exit(1);
}

// --- FIPS 180-4 SHA-256 ---
class Sha256 {
public:
    Sha256() { reset(); }

    void reset() {
        h_ = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
              0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
        buf_len_ = 0;
        total_bytes_ = 0;
    }

    void update(std::span<const Byte> data) {
        for (Byte b : data) {
            buf_[buf_len_++] = b;
            ++total_bytes_;
            if (buf_len_ == 64) {
                compress(buf_);
                buf_len_ = 0;
            }
        }
    }

    void update(std::string_view sv) {
        update(std::span<const Byte>(reinterpret_cast<const Byte*>(sv.data()), sv.size()));
    }

    std::string final_hex() {
        const std::uint64_t bit_len = total_bytes_ * 8;
        const Byte pad = 0x80;
        update(std::span<const Byte>(&pad, 1));
        const Byte zero = 0;
        while (buf_len_ != 56) update(std::span<const Byte>(&zero, 1));
        for (int shift = 56; shift >= 0; shift -= 8) {
            buf_[buf_len_++] = static_cast<Byte>((bit_len >> shift) & 0xff);
        }
        compress(buf_);
        static constexpr char kHex[] = "012345678";
        (void)kHex;
        static constexpr char hex[] = "0123456789abcdef";
        std::string out(64, '0');
        for (std::size_t i = 0; i < 8; ++i) {
            for (int k = 0; k < 8; ++k) {
                out[i * 8 + static_cast<std::size_t>(k)] = hex[(h_[i] >> ((7 - k) * 4)) & 0xf];
            }
        }
        return out;
    }

    static std::string hash_bytes(std::span<const Byte> data) {
        Sha256 s;
        s.update(data);
        return s.final_hex();
    }

private:
    static constexpr std::array<std::uint32_t, 64> K = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
    };

    static std::uint32_t rotr(std::uint32_t x, unsigned n) {
        return (x >> n) | (x << (32 - n));
    }

    void compress(const std::array<Byte, 64>& blk) {
        std::array<std::uint32_t, 64> w{};
        for (std::size_t i = 0; i < 16; ++i) {
            w[i] = (static_cast<std::uint32_t>(blk[4 * i]) << 24) |
                   (static_cast<std::uint32_t>(blk[4 * i + 1]) << 16) |
                   (static_cast<std::uint32_t>(blk[4 * i + 2]) << 8) |
                   static_cast<std::uint32_t>(blk[4 * i + 3]);
        }
        for (std::size_t i = 16; i < 64; ++i) {
            const std::uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const std::uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        auto [a, b, c, d, e, f, g, h] = h_;
        for (std::size_t i = 0; i < 64; ++i) {
            const std::uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const std::uint32_t ch = (e & f) ^ ((~e) & g);
            const std::uint32_t t1 = h + S1 + ch + K[i] + w[i];
            const std::uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const std::uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const std::uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d;
        h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += h;
    }

    std::array<std::uint32_t, 8> h_{};
    std::array<Byte, 64> buf_{};
    std::size_t buf_len_ = 0;
    std::uint64_t total_bytes_ = 0;
};

int hex_nibble(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    return -1;
}

bool is_even_lower_hex(std::string_view sv) {
    if (sv.empty() || (sv.size() & 1u) != 0) return false;
    for (char c : sv) {
        if (hex_nibble(c) < 0) return false;
    }
    return true;
}

bool is_valid_lower_hex_or_empty(std::string_view sv) {
    if ((sv.size() & 1u) != 0) return false;
    for (char c : sv) {
        if (hex_nibble(c) < 0) return false;
    }
    return true;
}

Bytes decode_hex(std::string_view sv) {
    if ((sv.size() & 1u) != 0) die("odd hex length");
    Bytes out(sv.size() / 2);
    for (std::size_t i = 0; i < out.size(); ++i) {
        const int hi = hex_nibble(sv[2 * i]);
        const int lo = hex_nibble(sv[2 * i + 1]);
        if (hi < 0 || lo < 0) die("invalid hex digit");
        out[i] = static_cast<Byte>((hi << 4) | lo);
    }
    return out;
}

std::string encode_hex(std::span<const Byte> data) {
    static constexpr char hex[] = "0123456789abcdef";
    std::string out(data.size() * 2, '0');
    for (std::size_t i = 0; i < data.size(); ++i) {
        out[2 * i] = hex[data[i] >> 4];
        out[2 * i + 1] = hex[data[i] & 0xf];
    }
    return out;
}

std::vector<std::string> split_tabs(const std::string& line) {
    std::vector<std::string> out;
    std::size_t start = 0;
    while (true) {
        const std::size_t pos = line.find('\t', start);
        if (pos == std::string::npos) {
            out.emplace_back(line.substr(start));
            break;
        }
        out.emplace_back(line.substr(start, pos - start));
        start = pos + 1;
    }
    return out;
}

// --- Fresh-process runner (no shell, stderr never merged with stdout, unique timeout IDs) ---
struct ProcResult {
    bool timed_out = false;
    std::uint64_t timeout_id = 0;
    int wait_status = 0;
    Bytes stdout_bytes;
};

std::uint64_t g_timeout_seq = 0;

std::int64_t monotonic_ms() {
    struct timespec ts{};
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) die("clock_gettime failed");
    return static_cast<std::int64_t>(ts.tv_sec) * 1000 + ts.tv_nsec / 1000000;
}

ProcResult spawn_process(const std::string& bin,
                         const std::vector<std::string>& args,
                         std::span<const Byte> stdin_bytes,
                         int timeout_ms = 60000) {
    struct SigIgnGuard {
        SigIgnGuard() { std::signal(SIGPIPE, SIG_IGN); }
    };
    static SigIgnGuard sig_guard;

    int in_p[2]{-1, -1}, out_p[2]{-1, -1}, err_p[2]{-1, -1};
    if (pipe2(in_p, O_CLOEXEC) != 0 || pipe2(out_p, O_CLOEXEC) != 0 || pipe2(err_p, O_CLOEXEC) != 0) {
        die("pipe2 failed");
    }

    std::vector<std::string> argv_storage;
    argv_storage.reserve(1 + args.size());
    argv_storage.push_back(bin);
    for (const auto& a : args) argv_storage.push_back(a);
    std::vector<char*> c_argv;
    for (auto& s : argv_storage) c_argv.push_back(s.data());
    c_argv.push_back(nullptr);

    const pid_t pid = fork();
    if (pid < 0) die("fork failed");
    if (pid == 0) {
        std::signal(SIGPIPE, SIG_DFL);
        close(in_p[1]);
        close(out_p[0]);
        close(err_p[0]);
        if (in_p[0] != STDIN_FILENO) {
            dup2(in_p[0], STDIN_FILENO);
            close(in_p[0]);
        } else {
            fcntl(STDIN_FILENO, F_SETFD, 0);
        }
        if (out_p[1] != STDOUT_FILENO) {
            dup2(out_p[1], STDOUT_FILENO);
            close(out_p[1]);
        } else {
            fcntl(STDOUT_FILENO, F_SETFD, 0);
        }
        // Stderr (fd 2) is deliberately untouched.
        execve(bin.c_str(), c_argv.data(), environ);
        const char marker[4] = {'E', 'R', 'R', '\n'};
        (void)write(err_p[1], marker, 4);
        _exit(127);
    }

    close(in_p[0]);
    close(out_p[1]);
    close(err_p[1]);
    fcntl(in_p[1], F_SETFL, O_NONBLOCK);
    fcntl(out_p[0], F_SETFL, O_NONBLOCK);

    ProcResult res;
    bool in_open = !stdin_bytes.empty();
    if (!in_open) close(in_p[1]);
    bool out_open = true;
    std::size_t sent = 0;
    const std::int64_t deadline = monotonic_ms() + timeout_ms;
    std::array<Byte, 8192> tmp{};

    while (in_open || out_open) {
        const std::int64_t rem = deadline - monotonic_ms();
        if (rem <= 0) {
            res.timed_out = true;
            break;
        }
        const int wait_slice = static_cast<int>(std::min<std::int64_t>(rem, 100));
        struct pollfd fds[2]{};
        fds[0].fd = in_open ? in_p[1] : -1;
        fds[0].events = in_open ? POLLOUT : 0;
        fds[1].fd = out_open ? out_p[0] : -1;
        fds[1].events = out_open ? POLLIN : 0;
        const int pr = poll(fds, 2, wait_slice);
        if (pr < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (in_open && (fds[0].revents & (POLLOUT | POLLERR | POLLHUP))) {
            const std::size_t chunk = std::min<std::size_t>(stdin_bytes.size() - sent, 8192);
            const ssize_t wn = write(in_p[1], stdin_bytes.data() + sent, chunk);
            if (wn > 0) {
                sent += static_cast<std::size_t>(wn);
                if (sent >= stdin_bytes.size()) {
                    close(in_p[1]);
                    in_open = false;
                }
            } else if (wn < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) {
                close(in_p[1]);
                in_open = false;
            }
        }
        if (out_open && (fds[1].revents & (POLLIN | POLLERR | POLLHUP))) {
            while (true) {
                const ssize_t rn = read(out_p[0], tmp.data(), tmp.size());
                if (rn > 0) {
                    res.stdout_bytes.insert(res.stdout_bytes.end(), tmp.begin(), tmp.begin() + rn);
                } else if (rn == 0) {
                    close(out_p[0]);
                    out_open = false;
                    break;
                } else if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) {
                    break;
                } else {
                    close(out_p[0]);
                    out_open = false;
                    break;
                }
            }
        }
    }

    if (in_open) close(in_p[1]);
    if (out_open) close(out_p[0]);

    char ebuf[4];
    const ssize_t en = read(err_p[0], ebuf, sizeof(ebuf));
    close(err_p[0]);
    if (en > 0) {
        waitpid(pid, &res.wait_status, 0);
        die("execve failed for " + bin);
    }

    if (res.timed_out) {
        res.timeout_id = ++g_timeout_seq;
        kill(pid, SIGKILL);
        waitpid(pid, &res.wait_status, 0);
        return res;
    }

    while (true) {
        const pid_t w = waitpid(pid, &res.wait_status, WNOHANG);
        if (w == pid) break;
        if (monotonic_ms() >= deadline) {
            res.timed_out = true;
            res.timeout_id = ++g_timeout_seq;
            kill(pid, SIGKILL);
            waitpid(pid, &res.wait_status, 0);
            break;
        }
        struct timespec slp{0, 1000000};
        nanosleep(&slp, nullptr);
    }
    return res;
}

// --- Corpus Generator (RFC 8259 JSON parser + xorshift32) ---
struct JsonVal;
using JsonArr = std::vector<JsonVal>;
using JsonObj = std::map<std::string, JsonVal>;
struct JsonVal {
    std::variant<std::monostate, std::string, JsonArr, JsonObj> data;
};

class JsonParser {
public:
    explicit JsonParser(std::string_view src) : src_(src) {}

    JsonVal parse() {
        JsonVal v = parse_value();
        skip_ws();
        if (pos_ != src_.size()) die("trailing bytes in json");
        return v;
    }

private:
    void skip_ws() {
        while (pos_ < src_.size()) {
            char c = src_[pos_];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') ++pos_;
            else break;
        }
    }

    static void append_utf8(std::string& out, std::uint32_t cp) {
        if (cp < 0x80) {
            out.push_back(static_cast<char>(cp));
        } else if (cp < 0x800) {
            out.push_back(static_cast<char>(0xc0 | (cp >> 6)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
        } else if (cp < 0x10000) {
            out.push_back(static_cast<char>(0xe0 | (cp >> 12)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3f)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
        } else {
            out.push_back(static_cast<char>(0xf0 | (cp >> 18)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3f)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3f)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
        }
    }

    std::uint32_t parse_u4() {
        if (pos_ + 4 > src_.size()) die("bad unicode escape");
        std::uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            char c = src_[pos_++];
            int d = -1;
            if (c >= '0' && c <= '9') d = c - '0';
            else if (c >= 'a' && c <= 'f') d = c - 'a' + 10;
            else if (c >= 'A' && c <= 'F') d = c - 'A' + 10;
            if (d < 0) die("bad hex in unicode escape");
            v = (v << 4) | static_cast<std::uint32_t>(d);
        }
        return v;
    }

    std::string parse_string() {
        if (pos_ >= src_.size() || src_[pos_] != '"') die("expected quote");
        ++pos_;
        std::string out;
        while (pos_ < src_.size()) {
            char c = src_[pos_++];
            if (c == '"') return out;
            if (c == '\\') {
                if (pos_ >= src_.size()) die("dangling escape");
                char e = src_[pos_++];
                switch (e) {
                    case '"': case '\\': case '/': out.push_back(e); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        std::uint32_t cp = parse_u4();
                        if (cp >= 0xd800 && cp <= 0xdbff && pos_ + 2 <= src_.size() &&
                            src_[pos_] == '\\' && src_[pos_ + 1] == 'u') {
                            pos_ += 2;
                            std::uint32_t lo = parse_u4();
                            if (lo >= 0xdc00 && lo <= 0xdfff) {
                                cp = 0x10000 + (((cp - 0xd800) << 10) | (lo - 0xdc00));
                            }
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default: die("unknown json escape");
                }
            } else {
                out.push_back(c);
            }
        }
        die("unterminated string");
    }

    JsonVal parse_value() {
        skip_ws();
        if (pos_ >= src_.size()) die("unexpected eof");
        char c = src_[pos_];
        if (c == '"') return JsonVal{parse_string()};
        if (c == '[') {
            ++pos_;
            JsonArr arr;
            skip_ws();
            if (pos_ < src_.size() && src_[pos_] == ']') { ++pos_; return JsonVal{std::move(arr)}; }
            while (true) {
                arr.push_back(parse_value());
                skip_ws();
                if (pos_ >= src_.size()) die("unterminated array");
                if (src_[pos_] == ',') { ++pos_; continue; }
                if (src_[pos_] == ']') { ++pos_; break; }
                die("bad array sep");
            }
            return JsonVal{std::move(arr)};
        }
        if (c == '{') {
            ++pos_;
            JsonObj obj;
            skip_ws();
            if (pos_ < src_.size() && src_[pos_] == '}') { ++pos_; return JsonVal{std::move(obj)}; }
            while (true) {
                skip_ws();
                std::string k = parse_string();
                skip_ws();
                if (pos_ >= src_.size() || src_[pos_] != ':') die("expected colon");
                ++pos_;
                obj.emplace(std::move(k), parse_value());
                skip_ws();
                if (pos_ >= src_.size()) die("unterminated object");
                if (src_[pos_] == ',') { ++pos_; continue; }
                if (src_[pos_] == '}') { ++pos_; break; }
                die("bad object sep");
            }
            return JsonVal{std::move(obj)};
        }
        if (c == 't' && src_.substr(pos_, 4) == "true") { pos_ += 4; return JsonVal{std::monostate{}}; }
        if (c == 'f' && src_.substr(pos_, 5) == "false") { pos_ += 5; return JsonVal{std::monostate{}}; }
        if (c == 'n' && src_.substr(pos_, 4) == "null") { pos_ += 4; return JsonVal{std::monostate{}}; }
        if (c == '-' || (c >= '0' && c <= '9')) {
            while (pos_ < src_.size()) {
                char d = src_[pos_];
                if ((d >= '0' && d <= '9') || d == '-' || d == '+' || d == '.' || d == 'e' || d == 'E') ++pos_;
                else break;
            }
            return JsonVal{std::monostate{}};
        }
        die("unexpected token in json");
    }

    std::string_view src_;
    std::size_t pos_ = 0;
};

std::string head_hex(unsigned kind, std::uint64_t n) {
    Bytes b;
    if (n < 24) {
        b.push_back(static_cast<Byte>(kind * 32 + n));
    } else if (n < 256) {
        b.push_back(static_cast<Byte>(kind * 32 + 24));
        b.push_back(static_cast<Byte>(n));
    } else if (n < 65536) {
        b.push_back(static_cast<Byte>(kind * 32 + 25));
        b.push_back(static_cast<Byte>(n >> 8));
        b.push_back(static_cast<Byte>(n & 0xff));
    } else if (n < 0x100000000ULL) {
        b.push_back(static_cast<Byte>(kind * 32 + 26));
        for (int s = 24; s >= 0; s -= 8) b.push_back(static_cast<Byte>((n >> s) & 0xff));
    } else {
        b.push_back(static_cast<Byte>(kind * 32 + 27));
        for (int s = 56; s >= 0; s -= 8) b.push_back(static_cast<Byte>((n >> s) & 0xff));
    }
    return encode_hex(b);
}

std::string bstr_hex(std::string_view payload_hex) {
    return head_hex(2, payload_hex.size() / 2) + std::string(payload_hex);
}

int cmd_corpus(const std::string& proto_dir) {
    std::uint32_t state = 0xc1cb0526u;
    auto draw = [&]() -> std::uint32_t {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return state;
    };
    auto noise = [&](std::size_t n) -> std::string {
        Bytes b(n);
        for (std::size_t i = 0; i < n; ++i) b[i] = static_cast<Byte>(draw() & 0xffu);
        return encode_hex(b);
    };
    std::string out;
    out.reserve(4 * 1024 * 1024);
    auto row = [&](std::string_view a, std::string_view b, std::string_view c, std::string_view d, std::string_view e) {
        out.append(a); out.push_back('\t');
        out.append(b); out.push_back('\t');
        out.append(c); out.push_back('\t');
        out.append(d); out.push_back('\t');
        out.append(e); out.push_back('\n');
    };
    auto generated = [&](std::string_view id, std::string_view mode, std::string_view exp, std::string_view hex) {
        row("generated", id, mode, exp, hex);
    };

    std::vector<std::filesystem::path> files;
    const auto vec_dir = std::filesystem::path(proto_dir) / "vectors";
    for (const auto& entry : std::filesystem::directory_iterator(vec_dir)) {
        const auto name = entry.path().filename().string();
        if (!name.empty() && name[0] != '.' && name.ends_with(".json")) {
            files.push_back(entry.path());
        }
    }
    std::sort(files.begin(), files.end(), [](const auto& a, const auto& b) {
        return a.filename().string() < b.filename().string();
    });
    if (files.empty()) die("no vector json files");

    std::vector<std::string> archive_rows;
    std::string sample;

    auto walk = [&](auto& self, const JsonVal& node, const std::string& path,
                    const std::string& cat, const std::string& fname) -> void {
        if (const auto* obj = std::get_if<JsonObj>(&node.data)) {
            for (const auto& [k, v] : *obj) {
                std::string ncat = cat;
                if (k == "canonical_hex") ncat = "canonical";
                else if (k == "cose_hex" || k.ends_with("_cose_hex")) ncat = "cose";
                else if (k == "cbor_hex" || k.ends_with("_cbor_hex")) ncat = "cbor";
                self(self, v, path + "/" + k, ncat, fname);
            }
        } else if (const auto* arr = std::get_if<JsonArr>(&node.data)) {
            for (std::size_t i = 0; i < arr->size(); ++i) {
                self(self, (*arr)[i], path + "/" + std::to_string(i), cat, fname);
            }
        } else if (!cat.empty()) {
            const auto* s = std::get_if<std::string>(&node.data);
            if (!s || !is_even_lower_hex(*s)) die("bad wire field " + path);
            row(cat, fname + path, cat == "cose" ? "sign1" : "decode", "=", *s);
            if (cat != "cose") {
                archive_rows.push_back(cat + "-archive\t" + fname + path + "\tarchive\t=\t" + *s + "\n");
            }
        }
    };

    for (const auto& p : files) {
        std::ifstream ifs(p, std::ios::binary);
        if (!ifs) die("cannot open " + p.string());
        std::string raw((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        JsonVal root = JsonParser(raw).parse();
        const std::string name = p.filename().string();
        walk(walk, root, "", "", name);
        if (name == "loom-uneq-bridge-v1.json") {
            if (const auto* obj = std::get_if<JsonObj>(&root.data)) {
                auto it = obj->find("request_cose_hex");
                if (it != obj->end()) {
                    if (const auto* s = std::get_if<std::string>(&it->second.data)) sample = *s;
                }
            }
        }
    }
    if (sample.size() < 128) die("missing signed request fixture");
    const std::string header = sample.substr(6, 42);
    const std::string existing_sig = sample.substr(sample.size() - 128);
    if (!header.starts_with("a201260450")) die("unexpected fixture shape");

    for (std::size_t n : {0u, 1u, 23u, 24u, 25u, 255u, 256u, 65535u, 65536u, 69627u, 69628u}) {
        const std::string s = noise(n);
        generated("bstr-" + std::to_string(n), "decode", n <= 69627 ? "=" : "-", bstr_hex(s));
        std::string t41;
        t41.reserve(2 * n);
        for (std::size_t k = 0; k < n; ++k) t41 += "41";
        generated("text-" + std::to_string(n), "decode", n <= 69627 ? "=" : "-", head_hex(3, n) + t41);
    }

    for (unsigned major : {0u, 1u}) {
        for (std::string_view wire : {"00", "17", "1818", "18ff", "190100", "19ffff",
                                      "1a00010000", "1affffffff", "1b0000000100000000",
                                      "1b7fffffffffffffff", "1b8000000000000000", "1bffffffffffffffff"}) {
            const unsigned lead = major * 32u + static_cast<unsigned>(std::stoul(std::string(wire.substr(0, 2)), nullptr, 16));
            char buf[4];
            std::snprintf(buf, sizeof(buf), "%02x", lead);
            const std::string hex = std::string(buf) + std::string(wire.substr(2));
            generated("integer-" + hex, "decode", "=", hex);
        }
    }

    for (unsigned k = 0; k <= 6; ++k) {
        for (std::string_view h : {"1805", "190018", "1a00000100", "1b0000000000010000", "1c", "1d", "1e", "1f"}) {
            const unsigned lead = k * 32u + static_cast<unsigned>(std::stoul(std::string(h.substr(0, 2)), nullptr, 16));
            char buf[4];
            std::snprintf(buf, sizeof(buf), "%02x", lead);
            std::string body = std::string(buf) + std::string(h.substr(2));
            if (h == "1f") body += "ff";
            generated("bad-head-" + std::to_string(k) + "-" + std::string(h), "decode", "-", body);
        }
    }

    for (unsigned k = 2; k <= 5; ++k) {
        for (std::string_view sz : {"0000000100000000", "8000000000000000", "ffffffffffffffff"}) {
            char buf[4];
            std::snprintf(buf, sizeof(buf), "%02x", k * 32u + 27u);
            generated("impossible-length-" + std::to_string(k) + "-" + std::string(sz),
                      "decode", "-", std::string(buf) + std::string(sz));
        }
    }

    auto repeat_str = [](std::string_view s, std::size_t n) {
        std::string r;
        r.reserve(s.size() * n);
        for (std::size_t i = 0; i < n; ++i) r += s;
        return r;
    };

    const std::vector<std::tuple<std::string, std::string, std::string>> fixed1 = {
        {"lexical", "a21818002000", "="},
        {"length-first", "a22000181800", "-"},
        {"nested-keys", "a2810000810100", "="},
        {"duplicate-arrays", "a2810000810001", "-"},
        {"duplicate-maps", "a2a1000100a1000101", "-"},
        {"utf8", "6af0908080ed9fbfe0a080", "="},
    };
    for (const auto& [id, h, e] : fixed1) generated(id, "decode", e, h);
    for (std::string_view u : {"c080", "c1bf", "c2", "e08080", "eda080", "f0808080", "f4908080", "80", "f5808080"}) {
        generated("utf8-" + std::string(u), "decode", "-", head_hex(3, u.size() / 2) + std::string(u));
    }
    const std::vector<std::tuple<std::string, std::string, std::string>> fixed2 = {
        {"deep", repeat_str("81", 69631) + "00", "="},
        {"deep-truncated", repeat_str("81", 69632), "-"},
        {"wide", "9a00010000" + repeat_str("00", 65536), "="},
        {"tag-scalar", "d212", "="},
        {"empty", "", "-"},
        {"empty-map", "a0", "="},
        {"false", "f4", "="},
        {"null", "f6", "="},
        {"indef-array", "9f01ff", "-"},
        {"indef-map", "bf0000ff", "-"},
        {"indef-bstr", "5f4100ff", "-"},
        {"indef-tstr", "7f6161ff", "-"},
        {"8byte-top-tag", "db000000010000000000", "-"},
    };
    for (const auto& [id, h, e] : fixed2) generated(id, "decode", e, h);

    for (unsigned i = 0; i < 180; ++i) {
        const std::string v = head_hex(i % 2, draw());
        const std::string bytes = bstr_hex(noise(draw() % 100));
        const std::string array = "82" + v + bytes;
        const std::string key = head_hex(0, draw() % 23);
        const std::string map = "a2" + key + array + "20" + v;
        generated("valid-" + std::to_string(i), "decode", "=", map);
        char b28[4];
        std::snprintf(b28, sizeof(b28), "%02x", 28u + (i % 3u));
        const std::array<std::string, 11> bad = {
            "18" + key,
            "9f" + array + "ff",
            "bf" + key + array + "ff",
            "5f" + bytes + "ff",
            "7f6141ff",
            "a2" + key + array + key + v,
            "a220" + v + key + array,
            map + "00",
            map.substr(0, map.size() - 2),
            std::string(b28),
            "d3" + array
        };
        generated("mutation-" + std::to_string(i), "decode", "-", bad[i % bad.size()]);
        generated("random-" + std::to_string(i), "decode", "?", noise(draw() % 65));
    }

    const std::string context = "846a5369676e617475726531";
    for (unsigned i = 0; i < 48; ++i) {
        const std::string p = bstr_hex(noise(i));
        const std::string a = bstr_hex(noise(draw() % 35));
        const std::string b = bstr_hex(noise(i == 47 ? 65536 : (draw() % 285)));
        generated("sig-" + std::to_string(i), "sig", context + p + a + b, "83" + p + a + b);
    }
    const std::vector<std::pair<std::string, std::string>> probes = {
        {"8340404100", context + "40404100"}, {"83404040", context + "404040"},
        {"83404040ff", "-"}, {"8340580000", "-"}, {"834040", "-"},
        {"83404000", "-"}, {"8440404040", "-"}, {"9803404040", "-"}
    };
    for (const auto& [inp, exp] : probes) generated("sig-probe-" + inp, "sig", exp, inp);

    auto env = [](std::string_view h, std::string_view u, std::string_view p, std::string_view s) {
        return "d284" + bstr_hex(h) + std::string(u) + std::string(p) + bstr_hex(s);
    };
    generated("sign1-positive", "sign1", "=", env(header, "a0", "40", existing_sig));
    const std::size_t overhead = env(header, "a0", "5a00000000", existing_sig).size() / 2;
    for (std::size_t n : {std::size_t{69632}, std::size_t{69633}}) {
        generated("signed-size-" + std::to_string(n), "sign1", n == 69632 ? "=" : "-",
                  env(header, "a0", bstr_hex(repeat_str("00", n - overhead)), existing_sig));
    }
    const std::vector<std::tuple<std::string, std::string, std::string, std::string, std::string>> s1_bad = {
        {"alg", "a201270450" + header.substr(10), "a0", "40", existing_sig},
        {"kid", "a20126044f" + header.substr(10, 30), "a0", "40", existing_sig},
        {"protected-order", "a20450" + header.substr(10) + "0126", "a0", "40", existing_sig},
        {"protected-trailing", header + "00", "a0", "40", existing_sig},
        {"map", header, "a10126", "40", existing_sig},
        {"payload", header, "a0", "f6", existing_sig},
        {"signature", header, "a0", "40", existing_sig.substr(2)},
    };
    for (const auto& [lbl, h, u, p, s] : s1_bad) generated("sign1-" + lbl, "sign1", "-", env(h, u, p, s));

    for (const auto& r : archive_rows) out.append(r);

    for (std::string_view hx : {"f3", "f4", "f5", "f6", "f7", "f814", "f815", "f816", "f818", "f90000", "fb0000000000000000", "ff"}) {
        const std::string exp = (hx == "f4" || hx == "f5" || hx == "f6") ? "=" : "-";
        generated("archive-" + std::string(hx), "archive", exp, hx);
        generated("strict-" + std::string(hx), "decode", exp, hx);
    }

    for (unsigned kind = 2; kind <= 5; ++kind) {
        for (std::size_t n : {std::size_t{1}, std::size_t{24}, std::size_t{256}}) {
            const unsigned width = n == 1 ? 1 : (n == 24 ? 2 : 4);
            const unsigned info = width == 1 ? 24 : (width == 2 ? 25 : 26);
            char bad_h[16];
            std::snprintf(bad_h, sizeof(bad_h), "%02x%0*zx", kind * 32u + info, static_cast<int>(2 * width), n);
            std::string body;
            if (kind == 3) body = repeat_str("61", n);
            else if (kind == 5) {
                for (std::size_t m = 0; m < n; ++m) body += head_hex(0, m) + "00";
            } else {
                body = repeat_str("00", n);
            }
            generated("minimal-control-" + std::to_string(kind) + "-" + std::to_string(n), "decode", "=", head_hex(kind, n) + body);
            generated("overlong-" + std::to_string(kind) + "-" + std::to_string(n), "decode", "-", std::string(bad_h) + body);
        }
    }

    for (unsigned info = 0; info <= 23; ++info) {
        char buf[4];
        std::snprintf(buf, sizeof(buf), "%02x", 0xe0u + info);
        generated("amended-simple-" + std::to_string(info), "decode", (info >= 20 && info <= 22) ? "=" : "-", buf);
    }
    for (unsigned arg = 0; arg <= 255; ++arg) {
        char buf[8];
        std::snprintf(buf, sizeof(buf), "f8%02x", arg);
        generated("amended-next-byte-" + std::to_string(arg), "decode", "-", buf);
    }
    for (std::string_view bad : {"f9", "fa", "fb", "fc", "fd", "fe", "ff",
                                 "f93c00", "f97c00", "f97e00", "fa3f800000", "fa7fc00000",
                                 "fb3ff0000000000000", "fb7ff8000000000000",
                                 "f90014", "fa00000015", "fb0000000000000016"}) {
        generated("amended-nested-invalid-" + std::string(bad), "decode", "-", "82f4" + std::string(bad));
    }

    const std::vector<std::tuple<std::string, std::string, std::string>> extra = {
        {"amended-array", "83f4f5f6", "="}, {"amended-map", "a3f4f5f5f6f6f4", "="},
        {"amended-tagged", "d281f6", "="}, {"amended-duplicate", "a2f400f401", "-"},
        {"amended-unordered", "a2f500f400", "-"}, {"amended-trailing", "f4f5", "-"},
        {"amended-opaque", "44f7f8ffff", "="}, {"amended-undefined-in-map", "a1f4f7", "-"},
        {"a2-array", "81d200", "-"}, {"a2-map-value", "a100d200", "-"},
        {"a2-tag-in-tag", "d2d200", "-"}, {"a2-tag-array", "d281d200", "-"},
        {"a2-map-key", "a1d200f6", "-"}, {"a2-map-value-array", "a10081d2f5", "-"},
        {"a2-tag-map-value", "d2a100d2f6", "-"}, {"a2-later-array-item", "8200d280", "-"},
        {"a2-root-tag-map", "d2a100f6", "="}, {"a2-root-tag-bytes", "d242d200", "="},
        {"a2-map-opaque-value", "a10042d200", "="},
    };
    for (const auto& [id, h, e] : extra) generated(id, "decode", e, h);

    std::cout.write(out.data(), static_cast<std::streamsize>(out.size())).flush();
    return std::cout ? 0 : 74;
}

// --- Cross-check ---
struct Outcome {
    std::string tag;
    Bytes out;
};

Outcome cc_run_outcome(const std::string& bin, const Bytes& raw_in, const std::string& hex_in,
                       bool sig, const std::array<std::string, 3>* sig_fields) {
    if (bin.starts_with("codex")) {
        std::vector<std::string> args;
        if (sig) args.emplace_back("sig");
        const ProcResult pr = spawn_process("build/" + bin, args, raw_in);
        if (pr.timed_out) return {"TIMEOUT-" + std::to_string(pr.timeout_id), {}};
        if (WIFSIGNALED(pr.wait_status)) return {"SIGNAL-" + std::to_string(WTERMSIG(pr.wait_status)), pr.stdout_bytes};
        const int code = WEXITSTATUS(pr.wait_status);
        if (code == 0) return {"A", pr.stdout_bytes};
        if (code == 1 && pr.stdout_bytes.empty()) return {"R", {}};
        return {"EXIT-" + std::to_string(code), pr.stdout_bytes};
    }

    std::string line;
    if (sig) {
        line = "SIG\tx\t" + (*sig_fields)[0] + "\t" + (*sig_fields)[1] + "\t" + (*sig_fields)[2] + "\n";
    } else {
        line = "CBOR\tx\tstrict\t" + hex_in + "\n";
    }
    const ProcResult pr = spawn_process("build/" + bin, {},
        std::span<const Byte>(reinterpret_cast<const Byte*>(line.data()), line.size()));
    if (pr.timed_out) return {"TIMEOUT-" + std::to_string(pr.timeout_id), {}};
    if (WIFSIGNALED(pr.wait_status)) return {"SIGNAL-" + std::to_string(WTERMSIG(pr.wait_status)), pr.stdout_bytes};
    const int code = WEXITSTATUS(pr.wait_status);
    if (code != 0) return {"EXIT-" + std::to_string(code), pr.stdout_bytes};

    const std::string reply(reinterpret_cast<const char*>(pr.stdout_bytes.data()), pr.stdout_bytes.size());
    if (!sig) {
        if (reply == "CBOR\tx\tREJECT\n") return {"R", {}};
        constexpr std::string_view pfx = "CBOR\tx\tACCEPT\t";
        if (reply.size() > pfx.size() && reply.starts_with(pfx) && reply.back() == '\n') {
            const std::string_view body(reply.data() + pfx.size(), reply.size() - pfx.size() - 1);
            if (is_valid_lower_hex_or_empty(body)) return {"A", decode_hex(body)};
        }
        return {"BAD-REPLY", pr.stdout_bytes};
    }

    if (reply == "SIG\tx\tREJECT\n") return {"R", {}};
    constexpr std::string_view spfx = "SIG\tx\tOK\t";
    if (reply.size() >= spfx.size() + 66 && reply.starts_with(spfx) &&
        reply[spfx.size() + 64] == '\t' && reply.back() == '\n') {
        const std::string_view dig(reply.data() + spfx.size(), 64);
        const std::string_view body(reply.data() + spfx.size() + 65, reply.size() - spfx.size() - 66);
        if (is_even_lower_hex(dig) && is_valid_lower_hex_or_empty(body)) {
            Bytes dec = decode_hex(body);
            if (Sha256::hash_bytes(dec) == dig) return {"A", std::move(dec)};
        }
    }
    return {"BAD-REPLY", pr.stdout_bytes};
}

struct Tally {
    std::size_t rows = 0;
    std::array<std::size_t, 4> a{};
    std::array<std::size_t, 4> r{};
    std::size_t agree = 0;
    std::size_t exact = 0;
};

int cmd_cross_check(const std::string& out_dir) {
    const std::array<std::string, 4> bins = {"codex-sio", "codex-cpp", "agy-sio", "agy-cpp"};
    std::ofstream results(out_dir + "/results.tsv", std::ios::binary);
    std::ofstream anomalies(out_dir + "/anomalies.tsv", std::ios::binary);
    if (!results || !anomalies) die("cannot open cross-check outputs");
    results << "group\tcase\tinput_sha256\tcodex-sio\tcodex-cpp\tagy-sio\tagy-cpp\tunanimous\texact\n";
    anomalies << "group\tcase\tinput_hex\tcodex-sio\tcodex-cpp\tagy-sio\tagy-cpp\n";
    anomalies.flush();

    std::unordered_map<std::string, std::string> seen;
    std::unordered_map<std::string, Tally> counts;

    auto tally = [&](const std::string& group, const std::array<Outcome, 4>& obs, bool agree, bool exact) {
        auto& t = counts[group];
        ++t.rows;
        for (std::size_t i = 0; i < 4; ++i) {
            if (obs[i].tag == "A") ++t.a[i];
            else if (obs[i].tag == "R") ++t.r[i];
        }
        if (agree) ++t.agree;
        if (exact) ++t.exact;
    };

    auto compare_case = [&](const std::string& group, const std::string& id, const std::string& hex,
                            const std::array<std::string, 3>* sig_fields) {
        if (!is_valid_lower_hex_or_empty(hex)) die("bad hex " + group + "/" + id);
        const Bytes raw = decode_hex(hex);
        std::array<Outcome, 4> obs;
        for (std::size_t i = 0; i < 4; ++i) {
            obs[i] = cc_run_outcome(bins[i], raw, hex, sig_fields != nullptr, sig_fields);
        }
        bool normal = true;
        bool all_same = true;
        for (std::size_t i = 0; i < 4; ++i) {
            if (obs[i].tag != "A" && obs[i].tag != "R") normal = false;
            if (i > 0 && (obs[i].tag != obs[0].tag || obs[i].out != obs[0].out)) all_same = false;
        }
        const bool agree = normal && all_same;

        Bytes want;
        if (sig_fields != nullptr) {
            static constexpr std::string_view ctx = "Signature1";
            want.push_back(0x84);
            want.push_back(0x6a);
            want.insert(want.end(), ctx.begin(), ctx.end());
            want.insert(want.end(), raw.begin() + 1, raw.end());
        } else {
            want = raw;
        }

        bool exact = true;
        bool mismatch_accept = false;
        for (std::size_t i = 0; i < 4; ++i) {
            if (obs[i].tag != "A" || obs[i].out != want) exact = false;
            if (obs[i].tag == "A" && obs[i].out != want) mismatch_accept = true;
        }

        if (!agree || mismatch_accept) {
            anomalies << group << '\t' << id << '\t' << hex;
            for (std::size_t i = 0; i < 4; ++i) {
                anomalies << '\t' << obs[i].tag << ':' << encode_hex(obs[i].out);
            }
            anomalies << '\n';
            anomalies.flush();
        }

        results << group << '\t' << id << '\t' << Sha256::hash_bytes(raw);
        for (std::size_t i = 0; i < 4; ++i) {
            results << '\t' << obs[i].tag << ':' << Sha256::hash_bytes(obs[i].out);
        }
        results << '\t' << (agree ? "yes" : "no") << '\t' << (exact ? "yes" : "no") << '\n';

        tally(group, obs, agree, exact);
        if (sig_fields == nullptr) {
            std::string key;
            for (std::size_t i = 0; i < 4; ++i) {
                if (i > 0) key.push_back('|');
                key += obs[i].tag + ":" + encode_hex(obs[i].out);
            }
            auto [it, inserted] = seen.emplace(hex, key);
            if (!inserted) {
                if (it->second != key) die("inconsistent repeat " + group + "/" + id);
            } else {
                tally("unique-strict", obs, agree, exact);
            }
        }
    };

    for (const std::string& file : {std::string("vectors"), std::string("codex"), std::string("agy")}) {
        std::ifstream ifs(file + ".tsv", std::ios::binary);
        if (!ifs) die("cannot open " + file + ".tsv");
        std::string line;
        while (std::getline(ifs, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            auto f = split_tabs(line);
            if (file == "codex") {
                if (f.size() < 5) die("malformed codex row");
                compare_case(file, f[0] + "/" + f[1], f[4], nullptr);
            } else if (f.size() >= 4 && f[0] == "CBOR") {
                compare_case(file, f[1], f[3], nullptr);
            } else if (file == "agy" && f.size() >= 5 && f[0] == "SIG") {
                std::array<std::string, 3> fields = {f[2], f[3], f[4]};
                const std::string transport = "83" + bstr_hex(f[2]) + bstr_hex(f[3]) + bstr_hex(f[4]);
                compare_case(file, f[1], transport, nullptr);
                compare_case("sig-operation", f[1], transport, &fields);
            } else {
                die("unrecognized " + file + " record");
            }
        }
    }

    results.close();
    anomalies.close();

    std::ofstream summary(out_dir + "/summary.tsv", std::ios::binary);
    if (!summary) die("cannot open summary.tsv");
    summary << "group\trows\tcodex-sio-A\tcodex-sio-R\tcodex-sio-error\tcodex-cpp-A\tcodex-cpp-R\tcodex-cpp-error\tagy-sio-A\tagy-sio-R\tagy-sio-error\tagy-cpp-A\tagy-cpp-R\tagy-cpp-error\tunanimous\texact-accepts\n";
    for (const std::string& g : {std::string("vectors"), std::string("codex"), std::string("agy"), std::string("unique-strict"), std::string("sig-operation")}) {
        const Tally& t = counts[g];
        summary << g << '\t' << t.rows;
        for (std::size_t i = 0; i < 4; ++i) {
            summary << '\t' << t.a[i] << '\t' << t.r[i] << '\t' << (t.rows - t.a[i] - t.r[i]);
        }
        summary << '\t' << t.agree << '\t' << t.exact << '\n';
    }
    return 0;
}

// --- Two-way compare ---
std::string first_simple_cbor(std::span<const Byte> s) {
    std::size_t i = 0;
    while (i < s.size()) {
        const std::size_t pos = i;
        const unsigned lead = s[i++];
        const unsigned k = lead >> 5;
        std::uint64_t n = lead & 31u;
        if (k == 7) {
            char buf[32];
            std::snprintf(buf, sizeof(buf), "%zu:%02x", pos, lead);
            return std::string(buf);
        }
        if (n > 27) return "";
        if (n >= 24) {
            const std::size_t width = std::size_t{1} << (n - 24);
            if (width > s.size() - i) return "";
            n = 0;
            for (std::size_t w = 0; w < width; ++w) n = (n << 8) | s[i++];
        }
        if (k == 2 || k == 3) {
            if (n > s.size() - i) return "";
            i += static_cast<std::size_t>(n);
        }
    }
    return "";
}

int cmd_compare(const std::string& corpus_path, const std::string& sio_bin,
                const std::string& twin_bin, const std::string& res_dir) {
    std::ifstream rows(corpus_path, std::ios::binary);
    std::ofstream report(res_dir + "/results.tsv", std::ios::binary);
    std::ofstream anomaly(res_dir + "/disagreements.tsv", std::ios::binary | std::ios::app);
    if (!rows || !report || !anomaly) die("cannot open compare files");
    report << "origin\tid\tmode\tinput_sha256\tsio_status\ttwin_status\tsio_output_sha256\ttwin_output_sha256\tequal\texpected\tfirst_simple_offset_hex\n";

    std::map<std::string, std::size_t> counts;
    std::unordered_map<std::string, bool> seen;
    std::size_t diff = 0, failed = 0;

    auto run_one = [](const std::string& bin, const std::string& mode, std::span<const Byte> input) -> std::pair<std::string, Bytes> {
        std::vector<std::string> args;
        if (mode != "decode") args.push_back(mode);
        const ProcResult pr = spawn_process(bin, args, input);
        if (pr.timed_out) return {"timeout-" + std::to_string(pr.timeout_id), pr.stdout_bytes};
        if (WIFSIGNALED(pr.wait_status)) return {"signal-" + std::to_string(WTERMSIG(pr.wait_status)), pr.stdout_bytes};
        return {std::to_string(WEXITSTATUS(pr.wait_status)), pr.stdout_bytes};
    };

    std::string line;
    while (std::getline(rows, line)) {
        auto f = split_tabs(line);
        if (f.size() < 5) die("malformed corpus row");
        const auto& origin = f[0];
        const auto& id = f[1];
        const auto& mode = f[2];
        const auto& expect = f[3];
        const auto& hex = f[4];
        if (!seen.emplace(origin + ":" + id, true).second) die("duplicate case " + origin + ":" + id);
        const Bytes input = decode_hex(hex);
        const auto [a, x] = run_one(sio_bin, mode, input);
        const auto [b, y] = run_one(twin_bin, mode, input);
        const bool equal = (a == b && x == y);
        if (!equal) {
            anomaly << origin << '\t' << id << '\t' << mode << '\t' << hex << '\t'
                    << a << '\t' << encode_hex(x) << '\t' << b << '\t' << encode_hex(y) << '\n';
            anomaly.flush();
            ++diff;
        }
        const bool clean = (a == "0" || (a == "1" && x.empty())) &&
                           (b == "0" || (b == "1" && y.empty()));
        Bytes want;
        if (expect == "=") want = input;
        else if (is_even_lower_hex(expect)) want = decode_hex(expect);
        const bool ok = clean && equal && (expect == "?" || (expect == "-" ? a == "1" : (a == "0" && x == want)));
        if (!ok) ++failed;
        const std::string simple = (origin == "canonical" || origin == "cbor") ? first_simple_cbor(input) : "";
        const std::string kind = (a == "0") ? "accept" : (a == "1" ? "refuse" : "abnormal");
        ++counts[origin + "\t" + kind];
        report << origin << '\t' << id << '\t' << mode << '\t' << Sha256::hash_bytes(input) << '\t'
               << a << '\t' << b << '\t' << Sha256::hash_bytes(x) << '\t' << Sha256::hash_bytes(y) << '\t'
               << (equal ? "yes" : "no") << '\t' << (ok ? "pass" : "miss") << '\t'
               << (a == "1" ? simple : "") << '\n';
    }
    for (const auto& [k, v] : counts) std::cout << k << '\t' << v << '\n';
    std::cout << "disagreements=" << diff << " unexpected_or_process_failures=" << failed << " signatures_created=0\n";
    return (diff || failed) ? 1 : 0;
}

// --- Audit ---
int cmd_audit(const std::string& ev_dir, const std::string& pre_a2_path) {
    auto load_rows = [](const std::string& path) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) die("cannot open " + path);
        std::string hdr;
        if (!std::getline(ifs, hdr)) die("missing header in " + path);
        std::map<std::string, std::vector<std::string>> m;
        std::string line;
        while (std::getline(ifs, line)) {
            auto r = split_tabs(line);
            if (r.size() < 9) die("malformed results row");
            const std::string key = r[0] + "\t" + r[1];
            if (!m.emplace(key, std::move(r)).second) die("duplicate case " + key);
        }
        return m;
    };
    auto before = load_rows(pre_a2_path);
    auto after = load_rows(ev_dir + "/results.tsv");
    const std::string refused = "R:" + Sha256::hash_bytes({});
    std::unordered_map<std::string, std::string> unique, past;
    std::unordered_map<std::string, std::size_t> witness;
    std::size_t vectors = 0, sigs = 0, changed = 0;

    for (const auto& [key, r] : after) {
        if (r[7] != "yes" || r[4] != r[3] || r[5] != r[3] || r[6] != r[3]) die(key + " failed agreement");
        if (r[3] != refused && r[8] != "yes") die(key + " failed exactness");
        if (r[0] != "sig-operation") unique[r[2]] = r[3];
        if (r[0] == "vectors" || r[0] == "sig-operation") {
            if (r[8] != "yes") die(key + " refused");
            if (r[0] == "vectors") ++vectors; else ++sigs;
        }
        auto it = before.find(key);
        if (it != before.end()) {
            const auto& b = it->second;
            if (b[2] != r[2] || b[5] != r[5] || b[6] != r[6]) die(key + " changed input or AGY outcome");
            if (r[0] != "sig-operation") past[r[2]] = r[3];
            if (r[3] != b[3] || r[4] != b[4]) {
                if (r[3] != refused || b[7] != "no") die(key + " unexpected change");
                ++witness[r[2]];
                ++changed;
            }
            before.erase(it);
        } else {
            if (r[0] != "codex" || !r[1].starts_with("generated/a2-")) die("unexpected added case " + key);
        }
    }
    if (!before.empty()) die("frozen rows missing");
    for (std::string_view hx : {"81d200", "a100d200", "d2d200", "d281d200"}) {
        const std::string d = Sha256::hash_bytes(decode_hex(hx));
        auto it = witness.find(d);
        if (it == witness.end()) die("missing corrected refusal " + std::string(hx));
        witness.erase(it);
        std::cout << "all_four_refuse=" << hx << '\n';
    }
    if (!witness.empty() || changed != 4 || past.size() != 2056 || vectors != 444 || sigs != 31) die("wrong cohort");
    auto count_ref = [&](const auto& m) {
        std::size_t r = 0;
        for (const auto& [_, v] : m) if (v == refused) ++r;
        return r;
    };
    const std::size_t pr = count_ref(past);
    const std::size_t ur = count_ref(unique);
    std::cout << "pre_a2_union=" << past.size() << " accepted=" << (past.size() - pr) << " refused=" << pr << '\n';
    std::cout << "extended_union=" << unique.size() << " accepted=" << (unique.size() - ur) << " refused=" << ur << '\n';
    std::cout << "vectors_exact=" << vectors << " sig_structures_exact=" << sigs << " changed_pre_a2_occurrences=" << changed << '\n';
    return 0;
}

// --- Reconcile ---
int cmd_reconcile(const std::string& sio_path, const std::string& cpp_path,
                  const std::string& perl_path, const std::string& anom_path) {
    std::unordered_map<std::string, std::string> hex_by_key;
    auto index_file = [&](const std::string& name, int fmt) {
        std::ifstream ifs(name, std::ios::binary);
        if (!ifs) return;
        std::string line;
        while (std::getline(ifs, line)) {
            auto f = split_tabs(line);
            if (fmt == 0 && f.size() >= 4) hex_by_key["vectors\t" + f[1]] = f[3];
            else if (fmt == 1 && f.size() >= 5) hex_by_key["codex\t" + f[0] + "/" + f[1]] = f[4];
            else if (fmt == 2 && f.size() >= 4 && f[0] == "CBOR") hex_by_key["agy\t" + f[1]] = f[3];
            else if (fmt == 2 && f.size() >= 5 && f[0] == "SIG") {
                const std::string tr = "83" + bstr_hex(f[2]) + bstr_hex(f[3]) + bstr_hex(f[4]);
                hex_by_key["agy\t" + f[1]] = tr;
                hex_by_key["sig-operation\t" + f[1]] = tr;
            }
        }
    };
    index_file("vectors.tsv", 0);
    index_file("codex.tsv", 1);
    index_file("agy.tsv", 2);

    std::ifstream f0(sio_path, std::ios::binary), f1(cpp_path, std::ios::binary), f2(perl_path, std::ios::binary);
    std::ofstream anom(anom_path, std::ios::binary);
    if (!f0 || !f1 || !f2 || !anom) die("cannot open reconcile inputs/outputs");
    anom << "row\tgroup\tcase\tinput_hex\tsio_line\tcpp_line\tperl_line\n";
    anom.flush();

    std::size_t row = 0, mismatches = 0;
    while (true) {
        std::string l0, l1, l2;
        const bool g0 = static_cast<bool>(std::getline(f0, l0));
        const bool g1 = static_cast<bool>(std::getline(f1, l1));
        const bool g2 = static_cast<bool>(std::getline(f2, l2));
        if (!g0 && !g1 && !g2) break;
        if (g0 != g1 || g0 != g2 || l0 != l1 || l0 != l2) {
            ++mismatches;
            auto f = split_tabs(g0 ? l0 : (g1 ? l1 : l2));
            const std::string grp = f.size() >= 1 ? f[0] : "";
            const std::string cas = f.size() >= 2 ? f[1] : "";
            auto it = hex_by_key.find(grp + "\t" + cas);
            const std::string hx = (it != hex_by_key.end()) ? it->second : "";
            anom << row << '\t' << grp << '\t' << cas << '\t' << hx << '\t'
                 << l0 << '\t' << l1 << '\t' << l2 << '\n';
            anom.flush();
        }
        ++row;
    }
    return mismatches > 0 ? 1 : 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage: harness-cpp <corpus|cross-check|compare|audit|reconcile> ...\n";
        return 64;
    }
    const std::string_view cmd = argv[1];
    try {
        if (cmd == "corpus") {
            if (argc != 3) return 64;
            return cmd_corpus(argv[2]);
        }
        if (cmd == "cross-check") {
            if (argc != 3) return 64;
            return cmd_cross_check(argv[2]);
        }
        if (cmd == "compare") {
            if (argc != 6) return 64;
            return cmd_compare(argv[2], argv[3], argv[4], argv[5]);
        }
        if (cmd == "audit") {
            if (argc != 4) return 64;
            return cmd_audit(argv[2], argv[3]);
        }
        if (cmd == "reconcile") {
            if (argc != 6) return 64;
            return cmd_reconcile(argv[2], argv[3], argv[4], argv[5]);
        }
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << '\n';
        return 1;
    }
    return 64;
}
