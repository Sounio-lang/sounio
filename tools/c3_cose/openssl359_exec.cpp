// tools/c3_cose/openssl359_exec.cpp
// Relocatable static wrapper for the private OpenSSL 3.5.9 runtime staged on CephFS.
// Resolves its own location via /proc/self/exe so it works identically on t560
// (/var/lib/cephfs-slurm/training/...) and on Slurm workers (/orangefs/training/...).

#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>
#include <unistd.h>

int main(int argc, char** argv) {
    std::error_code ec;
    auto self_path = std::filesystem::read_symlink("/proc/self/exe", ec);
    if (ec) {
        std::cerr << "openssl359: read_symlink(/proc/self/exe) failed: " << ec.message() << "\n";
        return 127;
    }
    auto rt_root = self_path.parent_path().parent_path();
    auto ld_linux = (rt_root / "lib/ld-linux-x86-64.so.2").string();
    auto lib_dir = (rt_root / "lib").string();
    auto openssl_bin = (rt_root / "bin/openssl.real").string();
    auto openssl_conf = (rt_root / "ssl/openssl.cnf").string();
    auto openssl_modules = (rt_root / "lib/ossl-modules").string();

    ::setenv("OPENSSL_CONF", openssl_conf.c_str(), 1);
    ::setenv("OPENSSL_MODULES", openssl_modules.c_str(), 1);

    std::vector<std::string> owned;
    owned.reserve(static_cast<std::size_t>(argc) + 4);
    owned.push_back(ld_linux);
    owned.emplace_back("--library-path");
    owned.push_back(lib_dir);
    owned.push_back(openssl_bin);
    for (int i = 1; i < argc; ++i) {
        owned.emplace_back(argv[i]);
    }

    std::vector<char*> exec_argv;
    exec_argv.reserve(owned.size() + 1);
    for (auto& s : owned) {
        exec_argv.push_back(s.data());
    }
    exec_argv.push_back(nullptr);

    ::execv(ld_linux.c_str(), exec_argv.data());
    std::perror("openssl359: execv failed");
    return 127;
}
