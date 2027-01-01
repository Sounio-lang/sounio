// C++23 independent integer oracle for Sounio-generated typed-memory PTX.
// No CUDA SDK is needed: load the versioned driver entrypoints at runtime.
#include <array>
#include <cstdint>
#include <cstdlib>
#include <dlfcn.h>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

using Ptr = std::uint64_t;
using Handle = void*;
#ifdef TEST_U64
using Word = std::uint64_t;
using Converted = std::uint32_t;
#else
using Word = std::uint32_t;
using Converted = std::uint64_t;
#endif

struct Driver {
    void* library = dlopen("libcuda.so.1", RTLD_NOW);
    template<class T> T symbol(const char* name) {
        if (!library) throw std::runtime_error("libcuda.so.1 unavailable");
        auto p = dlsym(library, name);
        if (!p) throw std::runtime_error(std::string("missing driver symbol: ") + name);
        return reinterpret_cast<T>(p);
    }
    int (*init)(unsigned) = symbol<decltype(init)>("cuInit");
    int (*device)(int*, int) = symbol<decltype(device)>("cuDeviceGet");
    int (*name)(char*, int, int) = symbol<decltype(name)>("cuDeviceGetName");
    int (*version)(int*) = symbol<decltype(version)>("cuDriverGetVersion");
    int (*context)(Handle*, unsigned, int) = symbol<decltype(context)>("cuCtxCreate_v2");
    int (*destroy)(Handle) = symbol<decltype(destroy)>("cuCtxDestroy_v2");
    int (*load)(Handle*, const void*, unsigned, int*, void**) = symbol<decltype(load)>("cuModuleLoadDataEx");
    int (*function)(Handle*, Handle, const char*) = symbol<decltype(function)>("cuModuleGetFunction");
    int (*unload)(Handle) = symbol<decltype(unload)>("cuModuleUnload");
    int (*alloc)(Ptr*, std::size_t) = symbol<decltype(alloc)>("cuMemAlloc_v2");
    int (*free)(Ptr) = symbol<decltype(free)>("cuMemFree_v2");
    int (*upload)(Ptr, const void*, std::size_t) = symbol<decltype(upload)>("cuMemcpyHtoD_v2");
    int (*download)(void*, Ptr, std::size_t) = symbol<decltype(download)>("cuMemcpyDtoH_v2");
    int (*launch)(Handle, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
                  unsigned, Handle, void**, void**) = symbol<decltype(launch)>("cuLaunchKernel");
    int (*sync)() = symbol<decltype(sync)>("cuCtxSynchronize");
    int (*error)(int, const char**) = symbol<decltype(error)>("cuGetErrorName");
    void check(int rc, const char* operation) {
        if (rc == 0) return;
        const char* label = nullptr;
        error(rc, &label);
        throw std::runtime_error(std::string(operation) + ": " + (label ? label : "unknown") +
                                 " (" + std::to_string(rc) + ")");
    }
};

template<class T, std::size_t N>
bool equal(const std::array<T, N>& expected, const std::array<T, N>& actual,
           const char* buffer, std::int64_t n, unsigned repetition) {
    for (std::size_t i = 0; i < N; ++i) {
        if (expected[i] == actual[i]) continue;
        std::cerr << "MISMATCH buffer=" << buffer << " n=" << n << " repetition=" << repetition
                  << " index=" << i << " expected=" << expected[i] << " actual=" << actual[i] << '\n';
        return false;
    }
    return true;
}

int main(int argc, char** argv) {
    if (argc != 2) { std::cerr << "usage: typed-memory-driver kernel.ptx\n"; return 1; }
    try {
        std::ifstream stream(argv[1]);
        if (!stream) throw std::runtime_error("cannot read PTX");
        std::string ptx{std::istreambuf_iterator<char>(stream), {}};
        if (ptx.empty()) throw std::runtime_error("empty PTX");
        Driver d;
        d.check(d.init(0), "cuInit");
        int device = 0, driver_version = 0;
        d.check(d.device(&device, 0), "cuDeviceGet");
        std::array<char, 256> name{};
        d.check(d.name(name.data(), name.size(), device), "cuDeviceGetName");
        d.check(d.version(&driver_version), "cuDriverGetVersion");
        std::cout << "DEVICE name=" << name.data() << " driver=" << driver_version << '\n';
        Handle context = nullptr, module = nullptr, function = nullptr;
        d.check(d.context(&context, 0, device), "cuCtxCreate_v2");
        // CUDA driver enum values CU_JIT_ERROR_LOG_BUFFER=5, SIZE_BYTES=6.
        std::array<char, 8192> jit_log{};
        int options[]{5, 6};
        void* values[]{jit_log.data(), reinterpret_cast<void*>(jit_log.size())};
        int load_rc = d.load(&module, ptx.c_str(), 2, options, values);
        if (load_rc != 0) std::cerr << "JIT_LOG " << jit_log.data() << '\n';
        d.check(load_rc, "cuModuleLoadDataEx");
        d.check(d.function(&function, module, "typed_memory"), "cuModuleGetFunction");
        constexpr std::size_t count = 130; // prefix + 128 lanes + suffix
        constexpr Word sentinel32 = static_cast<Word>(0x98765432a5c39e17ull);
        constexpr Converted sentinel64 = static_cast<Converted>(0x98765432d00df00dull);
#ifdef TEST_U64
        constexpr std::array<Word, 8> patterns{
            0ull, 1ull, 0xffffffffull, 0x100000000ull, 0x7fffffffffffffffull,
            0x8000000000000000ull, 0xfffffffffffffffeull, 0xffffffffffffffffull};
#else
        constexpr std::array<Word, 8> patterns{
            0u, 1u, 65535u, 65536u, 0x7fffffffu, 0x80000000u, 0xfffffffeu, 0xffffffffu};
#endif
        Ptr src = 0, dst = 0, wide = 0;
        d.check(d.alloc(&src, count * sizeof(Word)), "alloc src");
        d.check(d.alloc(&dst, count * sizeof(Word)), "alloc dst");
        d.check(d.alloc(&wide, count * sizeof(Converted)), "alloc converted");
        unsigned cases = 0;
        for (unsigned rep = 0; rep < 3; ++rep) {
            for (std::int64_t n : {0, 1, 31, 32, 33, 127, 128}) {
                std::array<Word, count> input{}, actual_src{}, expected_dst{}, actual_dst{};
                std::array<Converted, count> expected_wide{}, actual_wide{};
                for (std::size_t i = 0; i < count; ++i) input[i] = patterns[(i + rep) % patterns.size()];
                expected_dst.fill(sentinel32);
                expected_wide.fill(sentinel64);
                d.check(d.upload(src, input.data(), sizeof(input)), "upload src");
                d.check(d.upload(dst, expected_dst.data(), sizeof(expected_dst)), "upload dst");
                d.check(d.upload(wide, expected_wide.data(), sizeof(expected_wide)), "upload wide");
                Ptr arg_src = src + sizeof(Word);
                Ptr arg_dst = dst + sizeof(Word);
                Ptr arg_wide = wide + sizeof(Converted);
                void* params[]{&n, &arg_src, &arg_dst, &arg_wide};
                d.check(d.launch(function, 1, 1, 1, 128, 1, 1, 0, nullptr, params, nullptr), "launch");
                d.check(d.sync(), "synchronize");
                for (std::int64_t i = 0; i < n; ++i) {
                    expected_dst[i + 1] = input[i + 1];
                    expected_wide[i + 1] = static_cast<Converted>(input[i + 1]);
                }
                d.check(d.download(actual_src.data(), src, sizeof(actual_src)), "download src");
                d.check(d.download(actual_dst.data(), dst, sizeof(actual_dst)), "download dst");
                d.check(d.download(actual_wide.data(), wide, sizeof(actual_wide)), "download wide");
                if (!equal(input, actual_src, "src", n, rep) ||
                    !equal(expected_dst, actual_dst, "dst", n, rep) ||
                    !equal(expected_wide, actual_wide, "wide", n, rep)) return 2;
                ++cases;
            }
        }
        d.check(d.free(src), "free src");
        d.check(d.free(dst), "free dst");
        d.check(d.free(wide), "free wide");
        d.check(d.unload(module), "unload");
        d.check(d.destroy(context), "destroy context");
        std::cout << "PASS cases=" << cases << " exact_integer_values=1 source_unchanged=1 guards_unchanged=1\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "DRIVER_ERROR " << e.what() << '\n';
        return 1;
    }
}
