// Linux process acquisition and the C++23 differential oracle. The Sounio
// oracle consumes a second execution of the same ordered input fixture.
#include <array>
#include <cerrno>
#include <csignal>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include "../../tools/pireus/material_sha256.hpp"
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using std::string;
static void require(bool ok, const string& message) {
    if (!ok) throw std::runtime_error(message);
}
static string contents(const fs::path& path) {
    std::ifstream f(path, std::ios::binary);
    require(bool(f), "missing " + path.string());
    std::ostringstream bytes;
    bytes << f.rdbuf();
    require(!f.bad(), "read failed " + path.string());
    return bytes.str();
}
static string hash(const fs::path& path) {
    auto bytes = contents(path);
    pireus::material::Sha256 digest;
    digest.update(reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size());
    return pireus::material::digest_hex(digest.finish());
}
static std::vector<string> fields(const string& line, char delimiter) {
    std::istringstream input(line);
    std::vector<string> parts;
    string value;
    while (std::getline(input, value, delimiter)) parts.push_back(value);
    return parts;
}

// The exec-error pipe distinguishes an ordinary exit 127 from failure to
// launch. Signals (including the deadline alarm) never become exit statuses.
static int execute(std::vector<string> args, const fs::path& stdin_path,
                   const fs::path& cwd, bool argv_fixture) {
    std::vector<char*> raw;
    for (auto& arg : args) raw.push_back(arg.data());
    raw.push_back(nullptr);
    int error_fd[2];
    require(pipe2(error_fd, O_CLOEXEC) == 0, "pipe failed");
    auto pid = fork();
    require(pid >= 0, "fork failed");
    if (!pid) {
        close(error_fd[0]);
        int in = open(stdin_path.c_str(), O_RDONLY);
        int out = open("stdout", O_WRONLY | O_CREAT | O_TRUNC, 0600);
        int err = open("stderr", O_WRONLY | O_CREAT | O_TRUNC, 0600);
        if (in >= 0 && out >= 0 && err >= 0 && dup2(in, 0) >= 0 &&
            dup2(out, 1) >= 0 && dup2(err, 2) >= 0 && chdir(cwd.c_str()) == 0) {
            if (argv_fixture) {
                clearenv();
                setenv("SPOROS_ARGV_SENTINEL", "not an argument", 1);
            }
            alarm(90);
            execv(raw[0], raw.data());
        }
        int saved = errno;
        (void)!write(error_fd[1], &saved, sizeof(saved));
        _exit(127);
    }
    close(error_fd[1]);
    int status, saved;
    while (waitpid(pid, &status, 0) < 0) require(errno == EINTR, "wait failed");
    auto n = read(error_fd[0], &saved, sizeof(saved));
    close(error_fd[0]);
    require(n == 0, "child setup or exec failed for " + args[0]);
    require(WIFEXITED(status), "censored child " + args[0] + " wait_status=" + std::to_string(status));
    return WEXITSTATUS(status);
}
static string file_state(const fs::path& dir) {
    std::map<string,string> sorted;
    for (const auto& p : fs::directory_iterator(dir)) {
        auto name = p.path().filename().string();
        sorted[name] = name == "sparse" && fs::file_size(p) == 4294967303ULL ? "sparse" : hash(p);
    }
    string state;
    for (auto& [name,value] : sorted) state += (state.empty() ? "" : ",") + name + "=" + value;
    return state.empty() ? "-" : state;
}
static void populate(const fs::path& blobs, const string& entries) {
    fs::create_directory("cwd");
    if (entries == "-") return;
    for (auto& entry : fields(entries, ',')) {
        auto pair = fields(entry, '=');
        require(pair.size() == 2 && fs::path(pair[0]).filename() == pair[0], "invalid fixture filename");
        auto path = fs::path("cwd") / pair[0];
        if (pair[1] == "sparse") {
            std::ofstream create(path);
            create.close();
            fs::resize_file(path, 4294967303ULL);
        } else fs::copy_file(blobs / pair[1], path);
    }
}
static string row(const string& identity, const string& status, const string& out,
                  const string& err, const string& product, const string& state) {
    return identity + "\t" + status + "\t" + out + "\t" + err + "\t" + product + "\t" + state;
}
int main(int argc, char** argv) try {
    require(argc == 7, "usage: diff MODE CASES BLOBS VM L2 SEED");
    std::ifstream cases(argv[2]);
    require(bool(cases), "missing corpus");
    fs::path blobs(argv[3]);
    std::ofstream observed("observed.tsv"), evidence("streams.tsv");
    observed.exceptions(std::ios::badbit | std::ios::failbit);
    evidence.exceptions(std::ios::badbit | std::ios::failbit);
    string line, mode(argv[1]);
    unsigned count = 0, disagreements = 0;
    while (std::getline(cases, line)) {
        auto f = fields(line, '\t');
        require(f.size() == 12, "invalid corpus row");
        auto& id = f[0]; auto& group = f[1]; auto& kind = f[2]; auto& input = f[3];
        bool seed = kind == "seed" || kind == "seedrun";
        if ((group == "check_code_capacity") != (mode == "--code-capacity-only")) continue;
        if (mode == "--return-only" && group != "check_returns") continue;
        if (mode != "--differential" && seed) continue;
        fs::remove_all("cwd");
        populate(blobs, f[9]);
        fs::path data = "/dev/null";
        std::vector<string> args;
        if (kind == "compile") {
            data = blobs / input;
            args = {argv[4], argv[5], "268435456"};
        } else if (kind == "seed") {
            fs::remove("seed.elf");
            args = {argv[6], (blobs / input).string(), fs::absolute("seed.elf").string()};
        } else {
            require(kind == "native" || kind == "seedrun", "unknown operation");
            auto exe = fs::absolute(seed ? "seed.elf" : input);
            fs::permissions(exe, fs::perms::owner_exec, fs::perm_options::add);
            args.push_back(exe.string());
            if (f[8] != "-") for (auto& a : fields(f[8], ',')) args.push_back(contents(blobs / a));
        }
        auto rc = execute(args, data, fs::absolute("cwd"), f[11] == "env");
        string out = hash("stdout"), err = hash("stderr"), product = "-";
        if (kind == "compile" && rc == 0 && !fs::exists(out)) fs::copy_file("stdout", out);
        string generated = "-";
        if (kind == "seed" && fs::exists("seed.elf")) {
            generated = hash("seed.elf");
            product = contents("seed.elf").starts_with("\177ELF") ? "elf" : "invalid";
        }
        evidence << id << '\t' << rc << '\t' << out << '\t' << err << '\t' << generated << '\n';
        // The seed's diagnostic text includes temporary filenames. Its reference
        // contract observes status and output existence; both raw streams are logged.
        auto actual = row(id, std::to_string(rc), kind == "seed" ? "*" : out,
                          kind == "seed" ? "*" : err, product, file_state("cwd"));
        auto want = row(id, f[4], f[5], f[6], f[7], f[10]);
        observed << actual << '\n';
        if (actual != want) {
            std::cerr << "case " << id << " expected " << want << " observed " << actual << '\n';
            ++disagreements;
        }
        ++count;
    }
    require(cases.eof() && count > 0, "incomplete corpus");
    observed.close(); evidence.close();
    return disagreements ? 1 : 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 2;
}
