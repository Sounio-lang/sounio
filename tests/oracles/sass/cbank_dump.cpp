// tests/oracles/sass/cbank_dump.cpp -- MEASUREMENT ONLY (C++23, libcuda via dlopen).
//
//   cbank_dump <dump.cubin> <sm>
//
// Loads a carrier cubin whose .text is the constant-bank dump program (tests/oracles/sass/
// cbank_dump_sm<sm>.tsv, encoded by our encoder): one warp copies c[0x0][0x000..0x1ff] to the
// buffer passed as parameter k0. Launches it through NVIDIA libcuda with marker values in the
// other seven u64 parameters and prints every dword with its offset, plus the buffer address,
// so the bytes the CUDA driver writes into constant bank 0 (the global-memory descriptor at
// 0x118 that ULDC.64 UR4 reads on sm_89, the parameter area at 0x160..0x19f, the rest) are
// known before the Sounio ioctl runtime has to write them itself.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <sstream>
#include <string>

using CUresult = int; using CUdevice = int; using CUdeviceptr = unsigned long long;
using CUcontext = void*; using CUmodule = void*; using CUfunction = void*;
template <class F> static void sym(void* h, F& f, const char* n) {
  f = reinterpret_cast<F>(dlsym(h, n));
  if (!f) { std::fprintf(stderr, "cbank_dump: missing %s\n", n); std::exit(3); }
}
static void check(CUresult r, const char* what) {
  if (r != 0) { std::fprintf(stderr, "cbank_dump: %s failed (%d)\n", what, r); std::exit(4); }
}

int main(int argc, char** argv) {
  if (argc != 3) { std::fprintf(stderr, "usage: cbank_dump <dump.cubin> <sm>\n"); return 2; }
  std::string img;
  { std::ifstream f(argv[1], std::ios::binary); if (!f) return 2; std::ostringstream s; s << f.rdbuf(); img = s.str(); }
  void* h = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
  if (!h) { std::fprintf(stderr, "cbank_dump: dlopen libcuda.so.1: %s\n", dlerror()); return 3; }
  CUresult (*Init)(unsigned); CUresult (*DeviceGet)(CUdevice*, int);
  CUresult (*Attr)(int*, int, CUdevice); CUresult (*CtxCreate)(CUcontext*, unsigned, CUdevice);
  CUresult (*Load)(CUmodule*, const void*); CUresult (*GetFn)(CUfunction*, CUmodule, const char*);
  CUresult (*Alloc)(CUdeviceptr*, size_t); CUresult (*HtoD)(CUdeviceptr, const void*, size_t);
  CUresult (*DtoH)(void*, CUdeviceptr, size_t); CUresult (*Sync)();
  CUresult (*Launch)(CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void*, void**, void**);
  sym(h, Init, "cuInit"); sym(h, DeviceGet, "cuDeviceGet"); sym(h, Attr, "cuDeviceGetAttribute");
  sym(h, CtxCreate, "cuCtxCreate_v2"); sym(h, Load, "cuModuleLoadData"); sym(h, GetFn, "cuModuleGetFunction");
  sym(h, Alloc, "cuMemAlloc_v2"); sym(h, HtoD, "cuMemcpyHtoD_v2"); sym(h, DtoH, "cuMemcpyDtoH_v2");
  sym(h, Sync, "cuCtxSynchronize"); sym(h, Launch, "cuLaunchKernel");
  check(Init(0), "cuInit");
  CUdevice dev = 0; check(DeviceGet(&dev, 0), "cuDeviceGet");
  int ma = 0, mi = 0; check(Attr(&ma, 75, dev), "cc major"); check(Attr(&mi, 76, dev), "cc minor");
  if (ma * 10 + mi != std::atoi(argv[2])) { std::fprintf(stderr, "cbank_dump: device is sm_%d%d\n", ma, mi); return 6; }
  CUcontext ctx = nullptr; check(CtxCreate(&ctx, 0, dev), "cuCtxCreate");
  CUmodule mod = nullptr; check(Load(&mod, img.data()), "cuModuleLoadData");
  CUfunction fn = nullptr; check(GetFn(&fn, mod, "rmsnorm"), "cuModuleGetFunction");
  CUdeviceptr out = 0; check(Alloc(&out, 512), "cuMemAlloc");
  uint32_t fill[128]; for (auto& v : fill) v = 0xabababab;
  check(HtoD(out, fill, sizeof fill), "HtoD");
  unsigned long long a[8]; a[0] = out;
  for (int i = 1; i < 8; ++i) a[i] = 0x1000000000000000ull * (unsigned long long)i + 0x0101010101010101ull * (unsigned long long)i;
  void* p[8]; for (int i = 0; i < 8; ++i) p[i] = &a[i];
  check(Launch(fn, 1, 1, 1, 32, 1, 1, 0, nullptr, p, nullptr), "cuLaunchKernel");
  check(Sync(), "cuCtxSynchronize");
  uint32_t got[128]; check(DtoH(got, out, sizeof got), "DtoH");
  std::printf("# sm_%d%d buffer 0x%016llx; params k1..k7 = 0x1i1i1i1i1i1i1i1i markers\n", ma, mi, out);
  for (int i = 0; i < 128; ++i) std::printf("0x%03x %08x\n", i * 4, got[i]);
  return 0;
}
