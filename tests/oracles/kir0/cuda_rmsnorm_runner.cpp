// tests/oracles/kir0/cuda_rmsnorm_runner.cpp
//
// Runs the production PTX kernel `cuda_rmsnorm` (stdlib/llm/ptx_kernels_sm80.sio, emitted
// by Madaros-compiled Sounio through ptx_rmsnorm_dump.sio) on an NVIDIA GPU over the
// cases of `rmsnorm_cases gen`, and prints its results in the format of `rmsnorm_cases ref`
// so that the two files can be compared byte for byte.
//
//   cuda_rmsnorm_runner <module.ptx> <sm> <cases.txt> [entry] [--force-requires]
//                                                       (results on stdout, log on stderr)
//
// <entry> defaults to cuda_rmsnorm. The kir PTX lowering (self-hosted/gpu/kir/kir0_ptx.sio)
// emits entry `rmsnorm` with the same 8 x u64 ABI and the same launch shape (grid = rows,
// block = 32). --force-requires launches the cases that violate `requires` too (the kernel
// must check the precondition itself and exit with no write: every element U); without it
// they are refused on the host as below.
//
// The module is the one the Sounio LLM runtime loads for compute capability <sm> on a
// driver >= 12.0 (emit_qwen3_cuda_runner_ptx_for_sm(sm, 12000)); the runner refuses a
// device whose capability is not <sm> or a driver older than 12.0, because the runtime
// would have emitted a different module there.
//
// Contract differences between cuda_rmsnorm and the kir kernel, handled here and nowhere
// else:
//   * `requires` (ng < 2^32, dim < 2^30) is a launch precondition. cuda_rmsnorm does not
//     check it, so a case that violates it is not launched (host refusal): its elements
//     are printed as U, which is what the kir semantics writes. Counted as host_refused.
//   * det@0 says every NaN result is 0x7FC00000; the PTX stores whatever NaN the hardware
//     produced. Written NaNs are canonicalised here and counted as nan_canonicalised.
// Each case runs twice with different sentinels; U = kept its sentinel in both passes;
// an element whose two passes differ is counted (exit 5).
//
// libcuda is opened with dlopen (no CUDA toolkit needed to build); the PTX is JIT-compiled
// by the driver.

#include <dlfcn.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

using u32 = std::uint32_t;
using u64 = std::uint64_t;
using CUresult = int;
using CUdevice = int;
using CUcontext = void*;
using CUmodule = void*;
using CUfunction = void*;
using CUdeviceptr = unsigned long long;

struct Cuda {
    CUresult (*Init)(unsigned);
    CUresult (*DriverGetVersion)(int*);
    CUresult (*DeviceGet)(CUdevice*, int);
    CUresult (*DeviceGetAttribute)(int*, int, CUdevice);
    CUresult (*DeviceGetName)(char*, int, CUdevice);
    CUresult (*CtxCreate)(CUcontext*, unsigned, CUdevice);
    CUresult (*ModuleLoadDataEx)(CUmodule*, const void*, unsigned, int*, void**);
    CUresult (*ModuleGetFunction)(CUfunction*, CUmodule, const char*);
    CUresult (*MemAlloc)(CUdeviceptr*, std::size_t);
    CUresult (*MemFree)(CUdeviceptr);
    CUresult (*MemcpyHtoD)(CUdeviceptr, const void*, std::size_t);
    CUresult (*MemcpyDtoH)(void*, CUdeviceptr, std::size_t);
    CUresult (*LaunchKernel)(CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void*,
                             void**, void**);
    CUresult (*CtxSynchronize)();
};

template <class F>
void sym(void* h, F& f, const char* name) {
    f = reinterpret_cast<F>(dlsym(h, name));
    if (!f) { std::fprintf(stderr, "cuda_rmsnorm_runner: libcuda lacks %s\n", name); std::exit(3); }
}

void check(CUresult r, const char* what) {
    if (r != 0) { std::fprintf(stderr, "cuda_rmsnorm_runner: %s failed (CUresult %d)\n", what, r); std::exit(4); }
}

struct Case {
    int id = 0;
    u64 ng = 0, dim = 0, eps = 0, wfmt = 0, pad = 0;
    u32 rows = 0, alloc_dim = 0;
    std::vector<u32> x, w;
};

// same grammar as rmsnorm_cases.cpp read_cases
bool read_cases(const char* path, std::vector<Case>& cs) {
    std::ifstream in(path);
    if (!in) return false;
    std::string line;
    Case c;
    bool open = false;
    auto hexv = [](const std::string& s, size_t width, u64& v) {
        if (s.size() != width || s.find_first_not_of("0123456789abcdef") != std::string::npos) return false;
        v = std::stoull(s, nullptr, 16);
        return true;
    };
    while (std::getline(in, line)) {
        std::istringstream ls(line);
        std::string t;
        ls >> t;
        if (t == "case") {
            if (open) return false;
            std::string k[7], v[7];
            c = Case{};
            if (!(ls >> c.id)) return false;
            for (int i = 0; i < 7; ++i) if (!(ls >> k[i] >> v[i])) return false;
            if (k[0] != "ng" || !hexv(v[0], 16, c.ng) || k[1] != "dim" || !hexv(v[1], 16, c.dim)) return false;
            if (k[2] != "rows" || k[3] != "alloc_dim") return false;
            c.rows = static_cast<u32>(std::stoul(v[2]));
            c.alloc_dim = static_cast<u32>(std::stoul(v[3]));
            if (k[4] != "eps" || !hexv(v[4], 16, c.eps) || k[5] != "wfmt" || !hexv(v[5], 16, c.wfmt)) return false;
            if (k[6] != "pad" || !hexv(v[6], 16, c.pad)) return false;
            open = true;
        } else if (t == "x" || t == "w") {
            if (!open) return false;
            const size_t width = (t == "w" && c.wfmt != 0) ? 4 : 8;
            std::string tok;
            while (ls >> tok) {
                u64 v;
                if (!hexv(tok, width, v)) return false;
                (t == "x" ? c.x : c.w).push_back(static_cast<u32>(v));
            }
        } else if (t == "end") {
            if (!open || c.x.size() != static_cast<size_t>(c.rows) * c.alloc_dim || c.w.size() != c.alloc_dim) return false;
            if ((c.ng >> 32) == 0 && c.dim < 0x40000000ull && c.dim != 0 && c.dim != c.alloc_dim) return false;
            cs.push_back(c);
            open = false;
        } else if (!t.empty()) {
            return false;
        }
    }
    return !open && !cs.empty();
}

bool is_nan(u32 v) { return (v & 0x7F800000u) == 0x7F800000u && (v & 0x7FFFFFu); }

}  // namespace

int main(int argc, char** argv) {
    if (argc < 4 || argc > 6) {
        std::fprintf(stderr, "usage: cuda_rmsnorm_runner <module.ptx> <sm> <cases.txt> [entry] [--force-requires]\n");
        return 2;
    }
    const char* entry = argc >= 5 ? argv[4] : "cuda_rmsnorm";
    bool force = false;
    if (argc == 6) {
        if (std::strcmp(argv[5], "--force-requires") != 0) { std::fprintf(stderr, "cuda_rmsnorm_runner: unknown flag %s\n", argv[5]); return 2; }
        force = true;
    }
    std::string ptx;
    {
        std::ifstream f(argv[1], std::ios::binary);
        if (!f) { std::fprintf(stderr, "cuda_rmsnorm_runner: cannot read %s\n", argv[1]); return 2; }
        std::ostringstream s;
        s << f.rdbuf();
        ptx = s.str();
    }
    const int want_sm = std::atoi(argv[2]);
    std::vector<Case> cases;
    if (!read_cases(argv[3], cases)) { std::fprintf(stderr, "cuda_rmsnorm_runner: malformed cases\n"); return 2; }

    void* h = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!h) { std::fprintf(stderr, "cuda_rmsnorm_runner: dlopen libcuda.so.1: %s\n", dlerror()); return 3; }
    Cuda cu{};
    sym(h, cu.Init, "cuInit");
    sym(h, cu.DriverGetVersion, "cuDriverGetVersion");
    sym(h, cu.DeviceGet, "cuDeviceGet");
    sym(h, cu.DeviceGetAttribute, "cuDeviceGetAttribute");
    sym(h, cu.DeviceGetName, "cuDeviceGetName");
    sym(h, cu.CtxCreate, "cuCtxCreate_v2");
    sym(h, cu.ModuleLoadDataEx, "cuModuleLoadDataEx");
    sym(h, cu.ModuleGetFunction, "cuModuleGetFunction");
    sym(h, cu.MemAlloc, "cuMemAlloc_v2");
    sym(h, cu.MemFree, "cuMemFree_v2");
    sym(h, cu.MemcpyHtoD, "cuMemcpyHtoD_v2");
    sym(h, cu.MemcpyDtoH, "cuMemcpyDtoH_v2");
    sym(h, cu.LaunchKernel, "cuLaunchKernel");
    sym(h, cu.CtxSynchronize, "cuCtxSynchronize");

    check(cu.Init(0), "cuInit");
    int drv = 0;
    check(cu.DriverGetVersion(&drv), "cuDriverGetVersion");
    CUdevice dev = 0;
    check(cu.DeviceGet(&dev, 0), "cuDeviceGet");
    int ccmaj = 0, ccmin = 0;
    check(cu.DeviceGetAttribute(&ccmaj, 75, dev), "cc major");
    check(cu.DeviceGetAttribute(&ccmin, 76, dev), "cc minor");
    char name[256] = {};
    check(cu.DeviceGetName(name, sizeof name - 1, dev), "cuDeviceGetName");
    const int sm = ccmaj * 10 + ccmin;
    std::fprintf(stderr, "# device %s sm_%d driver %d module_for sm_%d\n", name, sm, drv, want_sm);
    if (sm != want_sm) { std::fprintf(stderr, "cuda_rmsnorm_runner: device is sm_%d, module is for sm_%d\n", sm, want_sm); return 6; }
    if (drv < 12000) { std::fprintf(stderr, "cuda_rmsnorm_runner: driver %d < 12000: the runtime emits another module\n", drv); return 6; }
    CUcontext ctx = nullptr;
    check(cu.CtxCreate(&ctx, 0, dev), "cuCtxCreate");

    std::vector<char> log(1 << 16, 0);
    int opts[2] = {5 /* CU_JIT_ERROR_LOG_BUFFER */, 6 /* CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES */};
    void* vals[2] = {log.data(), reinterpret_cast<void*>(static_cast<std::uintptr_t>(log.size() - 1))};
    CUmodule mod = nullptr;
    if (cu.ModuleLoadDataEx(&mod, ptx.c_str(), 2, opts, vals) != 0) {
        std::fprintf(stderr, "cuda_rmsnorm_runner: PTX JIT failed: %s\n", log.data());
        return 4;
    }
    CUfunction fn = nullptr;
    check(cu.ModuleGetFunction(&fn, mod, entry), "cuModuleGetFunction");
    std::fprintf(stderr, "# entry %s force_requires %d\n", entry, force ? 1 : 0);

    const auto t0 = std::chrono::steady_clock::now();
    u64 untouched = 0, differ = 0, nan_canon = 0, launches = 0, refused = 0;
    const u32 sentinel[2] = {0xDEADBEEFu, 0x21524110u};
    for (const Case& c : cases) {
        const u64 nx = static_cast<u64>(c.rows) * c.alloc_dim;
        const u64 total = nx + 32;
        const bool bf16 = c.wfmt != 0;
        const bool req_ok = force || ((c.ng >> 32) == 0 && c.dim < 0x40000000ull);
        std::vector<u32> first(total), po(total);
        if (req_ok) {
            std::vector<std::uint16_t> wh;
            if (bf16) for (u32 v : c.w) wh.push_back(static_cast<std::uint16_t>(v));
            const std::size_t xb = nx * 4 + 4, wb = bf16 ? c.w.size() * 2 + 4 : c.w.size() * 4 + 4, ob = total * 4;
            CUdeviceptr dx = 0, dw = 0, dout = 0;
            check(cu.MemAlloc(&dx, xb), "alloc x");
            check(cu.MemAlloc(&dw, wb), "alloc w");
            check(cu.MemAlloc(&dout, ob), "alloc out");
            if (nx) check(cu.MemcpyHtoD(dx, c.x.data(), nx * 4), "h2d x");
            if (!c.w.empty()) check(bf16 ? cu.MemcpyHtoD(dw, wh.data(), wh.size() * 2) : cu.MemcpyHtoD(dw, c.w.data(), c.w.size() * 4), "h2d w");
            for (int pass = 0; pass < 2; ++pass) {
                for (u64 i = 0; i < total; ++i) po[i] = sentinel[pass];
                check(cu.MemcpyHtoD(dout, po.data(), ob), "h2d out");
                u64 a[8] = {dx, dw, dout, c.ng, c.dim, c.eps, c.wfmt, c.pad};
                void* params[8];
                for (int i = 0; i < 8; ++i) params[i] = &a[i];
                if (c.rows) check(cu.LaunchKernel(fn, c.rows, 1, 1, 32, 1, 1, 0, nullptr, params, nullptr), "launch");
                check(cu.CtxSynchronize(), "sync");
                ++launches;
                check(cu.MemcpyDtoH(po.data(), dout, ob), "d2h out");
                if (pass == 0) first = po;
            }
            cu.MemFree(dx);
            cu.MemFree(dw);
            cu.MemFree(dout);
        } else {
            ++refused;
            for (u64 i = 0; i < total; ++i) { first[i] = sentinel[0]; po[i] = sentinel[1]; }
        }
        std::printf("case %d\n", c.id);
        for (u64 k = 0; k < total; ++k) {
            char buf[9];
            if (first[k] == sentinel[0] && po[k] == sentinel[1]) {
                std::strcpy(buf, "U");
                ++untouched;
            } else {
                if (first[k] != po[k]) ++differ;
                u32 v = po[k];
                if (is_nan(v) && v != 0x7FC00000u) { v = 0x7FC00000u; ++nan_canon; }
                std::snprintf(buf, sizeof buf, "%08x", v);
            }
            std::printf(k % 16 == 15 || k + 1 == total ? "%s\n" : "%s ", buf);
        }
    }
    const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "# cases %zu launches %llu host_refused %llu wall %.3f s differ %llu untouched %llu nan_canonicalised %llu\n",
                 cases.size(), static_cast<unsigned long long>(launches), static_cast<unsigned long long>(refused), wall,
                 static_cast<unsigned long long>(differ), static_cast<unsigned long long>(untouched),
                 static_cast<unsigned long long>(nan_canon));
    return differ ? 5 : 0;
}
