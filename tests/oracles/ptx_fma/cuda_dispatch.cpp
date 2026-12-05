// tests/oracles/ptx_fma/cuda_dispatch.cpp
//
// The NVIDIA leg of the cross-vendor fma witness. Loads the PTX that the
// Madaros-compiled ptx_fma_witness.sio printed (checked against
// witness_{ftz,ieee}.ptx by the script) through the CUDA driver API, resolved
// with dlopen("libcuda.so.1"): no CUDA toolkit, no nvcc, no CUDA headers, no
// runtime library. The driver's PTX JIT is the vendor lock of this leg.
//
// Usage: cuda_dispatch <kernel.ptx> <vectors.txt> <out.txt>
//
// vectors.txt and out.txt use the format of tests/oracles/gfx1201/kfd_dispatch.cpp,
// with the same exact IEEE identities onto the one fma kernel:
//   fma(a,b,c) -> fma(a,b,c); mul(a,b) -> fma(a,b,-0); add(a,b) -> fma(a,1,b);
//   sub(a,b) -> fma(a,1,b ^ sign).
// Every row runs in two complete passes with different sentinels; a row is
// unwritten only if it keeps its pass's sentinel in both, and any other
// difference between the passes is reported as "differ".

#include <dlfcn.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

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
    CUresult (*DeviceGetName)(char*, int, CUdevice);
    CUresult (*DeviceGetAttribute)(int*, int, CUdevice);
    CUresult (*DevicePrimaryCtxRetain)(CUcontext*, CUdevice);
    CUresult (*CtxSetCurrent)(CUcontext);
    CUresult (*ModuleLoadDataEx)(CUmodule*, const void*, unsigned, int*, void**);
    CUresult (*ModuleGetFunction)(CUfunction*, CUmodule, const char*);
    CUresult (*MemAlloc)(CUdeviceptr*, std::size_t);
    CUresult (*MemcpyHtoD)(CUdeviceptr, const void*, std::size_t);
    CUresult (*MemcpyDtoH)(void*, CUdeviceptr, std::size_t);
    CUresult (*LaunchKernel)(CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void*,
                             void**, void**);
    CUresult (*CtxSynchronize)();
};

void* sym(void* h, const char* name) {
    void* p = dlsym(h, name);
    if (!p) { std::fprintf(stderr, "cuda_dispatch: libcuda has no %s\n", name); std::exit(3); }
    return p;
}

void check(CUresult r, const char* what) {
    if (r != 0) { std::fprintf(stderr, "cuda_dispatch: %s failed (CUresult %d)\n", what, r); std::exit(3); }
}

std::string slurp(const std::string& path) {
    std::ifstream f(path);
    if (!f) { std::fprintf(stderr, "cuda_dispatch: cannot read %s\n", path.c_str()); std::exit(2); }
    std::stringstream s;
    s << f.rdbuf();
    return s.str();
}

struct Row { std::string op; std::uint32_t a, b, c, ka, kb, kc; };

bool hex8(const std::string& s, std::uint32_t& v) {
    if (s.size() != 8 || s.find_first_not_of("0123456789abcdefABCDEF") != std::string::npos) return false;
    v = static_cast<std::uint32_t>(std::stoul(s, nullptr, 16));
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 4) { std::fprintf(stderr, "usage: cuda_dispatch <kernel.ptx> <vectors.txt> <out.txt>\n"); return 2; }
    const std::string ptx = slurp(argv[1]);
    if (ptx.find(".entry fma_witness(") == std::string::npos) { std::fprintf(stderr, "cuda_dispatch: no fma_witness entry\n"); return 2; }

    std::vector<Row> rows;
    {
        std::istringstream in(slurp(argv[2]));
        std::string line;
        while (std::getline(in, line)) {
            std::istringstream ls(line);
            Row r;
            std::string sa, sb, sc, sref, extra;
            std::uint32_t ref = 0;
            if (!(ls >> r.op >> sa >> sb >> sc >> sref) || (ls >> extra) || !hex8(sa, r.a) || !hex8(sb, r.b) ||
                !hex8(sc, r.c) || !hex8(sref, ref)) {
                std::fprintf(stderr, "cuda_dispatch: bad vector line %zu '%s'\n", rows.size() + 1, line.c_str());
                return 2;
            }
            if (r.op == "fma") { r.ka = r.a; r.kb = r.b; r.kc = r.c; }
            else if (r.op == "mul") { r.ka = r.a; r.kb = r.b; r.kc = 0x80000000u; }
            else if (r.op == "add") { r.ka = r.a; r.kb = 0x3F800000u; r.kc = r.b; }
            else if (r.op == "sub") { r.ka = r.a; r.kb = 0x3F800000u; r.kc = r.b ^ 0x80000000u; }
            else { std::fprintf(stderr, "cuda_dispatch: op '%s' not mappable onto fma\n", r.op.c_str()); return 2; }
            rows.push_back(r);
        }
    }
    if (rows.empty()) { std::fprintf(stderr, "cuda_dispatch: no vector rows\n"); return 2; }
    const std::uint32_t n = static_cast<std::uint32_t>(rows.size());

    void* h = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!h) { std::fprintf(stderr, "cuda_dispatch: dlopen libcuda.so.1: %s\n", dlerror()); return 3; }
    Cuda cu{};
    cu.Init = reinterpret_cast<decltype(cu.Init)>(sym(h, "cuInit"));
    cu.DriverGetVersion = reinterpret_cast<decltype(cu.DriverGetVersion)>(sym(h, "cuDriverGetVersion"));
    cu.DeviceGet = reinterpret_cast<decltype(cu.DeviceGet)>(sym(h, "cuDeviceGet"));
    cu.DeviceGetName = reinterpret_cast<decltype(cu.DeviceGetName)>(sym(h, "cuDeviceGetName"));
    cu.DeviceGetAttribute = reinterpret_cast<decltype(cu.DeviceGetAttribute)>(sym(h, "cuDeviceGetAttribute"));
    cu.DevicePrimaryCtxRetain = reinterpret_cast<decltype(cu.DevicePrimaryCtxRetain)>(sym(h, "cuDevicePrimaryCtxRetain"));
    cu.CtxSetCurrent = reinterpret_cast<decltype(cu.CtxSetCurrent)>(sym(h, "cuCtxSetCurrent"));
    cu.ModuleLoadDataEx = reinterpret_cast<decltype(cu.ModuleLoadDataEx)>(sym(h, "cuModuleLoadDataEx"));
    cu.ModuleGetFunction = reinterpret_cast<decltype(cu.ModuleGetFunction)>(sym(h, "cuModuleGetFunction"));
    cu.MemAlloc = reinterpret_cast<decltype(cu.MemAlloc)>(sym(h, "cuMemAlloc_v2"));
    cu.MemcpyHtoD = reinterpret_cast<decltype(cu.MemcpyHtoD)>(sym(h, "cuMemcpyHtoD_v2"));
    cu.MemcpyDtoH = reinterpret_cast<decltype(cu.MemcpyDtoH)>(sym(h, "cuMemcpyDtoH_v2"));
    cu.LaunchKernel = reinterpret_cast<decltype(cu.LaunchKernel)>(sym(h, "cuLaunchKernel"));
    cu.CtxSynchronize = reinterpret_cast<decltype(cu.CtxSynchronize)>(sym(h, "cuCtxSynchronize"));

    check(cu.Init(0), "cuInit");
    int drv = 0;
    check(cu.DriverGetVersion(&drv), "cuDriverGetVersion");
    CUdevice dev = 0;
    check(cu.DeviceGet(&dev, 0), "cuDeviceGet");
    char name[128] = {0};
    check(cu.DeviceGetName(name, sizeof name - 1, dev), "cuDeviceGetName");
    int major = 0, minor = 0;
    check(cu.DeviceGetAttribute(&major, 75, dev), "compute capability major");
    check(cu.DeviceGetAttribute(&minor, 76, dev), "compute capability minor");
    CUcontext ctx = nullptr;
    check(cu.DevicePrimaryCtxRetain(&ctx, dev), "cuDevicePrimaryCtxRetain");
    check(cu.CtxSetCurrent(ctx), "cuCtxSetCurrent");

    char log[8192] = {0};
    int opts[2] = {5, 6};  // CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES
    void* vals[2] = {log, reinterpret_cast<void*>(static_cast<std::uintptr_t>(sizeof log))};
    CUmodule mod = nullptr;
    if (cu.ModuleLoadDataEx(&mod, ptx.c_str(), 2, opts, vals) != 0) {
        std::fprintf(stderr, "cuda_dispatch: PTX JIT failed: %s\n", log);
        return 3;
    }
    CUfunction fn = nullptr;
    check(cu.ModuleGetFunction(&fn, mod, "fma_witness"), "cuModuleGetFunction");

    std::vector<std::uint32_t> ha(n), hb(n), hc(n), ho(n), first(n);
    for (std::uint32_t i = 0; i < n; ++i) { ha[i] = rows[i].ka; hb[i] = rows[i].kb; hc[i] = rows[i].kc; }
    const std::size_t bytes = static_cast<std::size_t>(n) * 4;
    CUdeviceptr da = 0, db = 0, dc = 0, dout = 0;
    check(cu.MemAlloc(&da, bytes), "cuMemAlloc a");
    check(cu.MemAlloc(&db, bytes), "cuMemAlloc b");
    check(cu.MemAlloc(&dc, bytes), "cuMemAlloc c");
    check(cu.MemAlloc(&dout, bytes), "cuMemAlloc out");
    check(cu.MemcpyHtoD(da, ha.data(), bytes), "copy a");
    check(cu.MemcpyHtoD(db, hb.data(), bytes), "copy b");
    check(cu.MemcpyHtoD(dc, hc.data(), bytes), "copy c");

    const std::uint32_t sentinel[2] = {0xDEADBEEFu, 0x21524110u};
    const unsigned block = 256, grid = (n + block - 1) / block;
    for (int pass = 0; pass < 2; ++pass) {
        std::vector<std::uint32_t> fill(n, sentinel[pass]);
        check(cu.MemcpyHtoD(dout, fill.data(), bytes), "fill out");
        std::uint32_t nn = n;
        void* params[5] = {&da, &db, &dc, &dout, &nn};
        check(cu.LaunchKernel(fn, grid, 1, 1, block, 1, 1, 0, nullptr, params, nullptr), "cuLaunchKernel");
        check(cu.CtxSynchronize(), "cuCtxSynchronize");
        check(cu.MemcpyDtoH(ho.data(), dout, bytes), "copy out");
        if (pass == 0) first = ho;
    }
    std::uint64_t untouched = 0, differ = 0;
    for (std::uint32_t i = 0; i < n; ++i) {
        if (first[i] == sentinel[0] && ho[i] == sentinel[1]) ++untouched;
        else if (first[i] != ho[i]) ++differ;
    }

    std::FILE* out = std::fopen(argv[3], "w");
    if (!out) { std::fprintf(stderr, "cuda_dispatch: cannot write %s\n", argv[3]); return 3; }
    for (std::uint32_t i = 0; i < n; ++i)
        std::fprintf(out, "%s %08x %08x %08x %08x\n", rows[i].op.c_str(), rows[i].a, rows[i].b, rows[i].c, ho[i]);
    std::fclose(out);
    std::printf("# device %s sm_%d%d driver %d rows %u x 2 passes differ %llu sentinel-left %llu\n", name, major, minor,
                drv, n, static_cast<unsigned long long>(differ), static_cast<unsigned long long>(untouched));
    return 0;
}
