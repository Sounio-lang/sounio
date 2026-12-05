// tests/oracles/sass/nv_ioctl_divsqrt.cpp -- dense silicon sweep of the integer-recurrence div and
// sqrt SASS routines (C++23), launched with no NVIDIA userspace.
//
//   nv_ioctl_divsqrt <words.txt> <sm> [chunks]   (summary on stdout, log on stderr)
//
// The words are `kir0_sass --divsqrt <sm>` encoded by sass_encode.sio: one element per thread,
// out_div[i] = det.div(a[i], b[i]) and out_sqrt[i] = det.sqrt(a[i]) by the very emit_div /
// emit_sqrt sequences the rmsnorm lowering uses. The GPU is driven exactly as
// nv_ioctl_rmsnorm.cpp drives it (the RM / UVM / GPFIFO / QMD code below is that file's,
// copied unchanged): ioctls on /dev/nvidiactl and /dev/nvidia-uvm, no libcuda, no ptxas.
//
// Reference: x86 SSE divss / sqrtss with MXCSR FTZ and DAZ set (round to nearest even), every
// NaN result replaced by the canonical 0x7FC00000 (the f32@Det rule). Each chunk is 2^24
// elements; the chunk index c selects the inputs:
//   S  c in [0, 256):   a = all 2^32 patterns in order (sqrt exhaustive), b = rotl(a, 13) ^ 0x5bd1e995
//   R  c in [256, 512): a = 1.0f, b = all 2^32 patterns (reciprocal exhaustive)
//   X  c in [512, 768): a, b = the two halves of splitmix64(global index) (random pairs, specials included)
//   B  c in [768, 832): normal a, b with the quotient exponent forced near the FTZ and overflow edges
// Counted per phase: mismatches of div and of sqrt, untouched outputs (the sentinel survived where
// the reference is not the sentinel). Exit: 0 all equal, 2 usage, 3 driver object, 4 timeout,
// 5 mismatch or untouched, 6 wrong device, 7 libcuda mapped.
#include "nv_rm_abi.hpp"

#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>

#include <immintrin.h>
#include <vector>

using namespace nvrm;

namespace {

[[noreturn]] void die(int code, const char* what, long a = 0, long b = 0) {
  std::fprintf(stderr, "nv_ioctl_divsqrt: %s (%ld, 0x%lx)\n", what, a, b);
  std::exit(code);
}

struct Rm {
  int ctl = -1, uvm = -1, uvm2 = -1, dev = -1, minor = -1;
  u32 root = 0, device = 0, subdevice = 0, virtmem = 0, vaspace = 0;
  uuid gpu{};
  u64 low_va = 0x1000000000ull, high_va = 0x2000000000ull;
  u32 host_handle = 0x1000;

  template <class T> void esc(int fd, u32 nr, T& p, const char* what) {
    if (ioctl(fd, iowr(nr, sizeof(T)), &p) != 0) die(3, what, errno, nr);
  }
  u32 alloc(u32 parent, u32 cls, void* params = nullptr, u32 hroot = 0xFFFFFFFFu) {
    NVOS21 a{}; a.hRoot = hroot == 0xFFFFFFFFu ? root : hroot; a.hObjectParent = parent; a.hClass = cls;
    a.pAllocParms = reinterpret_cast<u64>(params);
    esc(ctl, ESC_RM_ALLOC, a, "RM_ALLOC ioctl");
    if (a.status != 0) die(3, "RM_ALLOC status", a.status, cls);
    return a.hObjectNew;
  }
  void control(u32 obj, u32 cmd, void* params, u32 size) {
    NVOS54 c{}; c.hClient = root; c.hObject = obj; c.cmd = cmd; c.params = reinterpret_cast<u64>(params); c.paramsSize = size;
    esc(ctl, ESC_RM_CONTROL, c, "RM_CONTROL ioctl");
    if (c.status != 0) die(3, "RM_CONTROL status", c.status, cmd);
  }
  template <class T> void uvmio(int fd, unsigned long cmd, T& p, const char* what, bool tolerate = false) {
    if (ioctl(fd, cmd, &p) != 0) die(3, what, errno, static_cast<long>(cmd));
    if (p.rmStatus != 0 && !tolerate) die(3, what, p.rmStatus, static_cast<long>(cmd));
  }
  int new_dev_fd() {
    char path[32]; std::snprintf(path, sizeof path, "/dev/nvidia%d", minor);
    int fd = open(path, O_RDWR | O_CLOEXEC);
    if (fd < 0) die(3, "open /dev/nvidiaN", errno, minor);
    register_fd r{ctl};
    esc(fd, ESC_REGISTER_FD, r, "REGISTER_FD");
    return fd;
  }
  void* map_cpu(u32 hmem, u64 size, void* target, u32 flags) {
    int fd = new_dev_fd();
    NVOS33_fd m{}; m.params.hClient = root; m.params.hDevice = device; m.params.hMemory = hmem; m.params.length = size;
    m.params.flags = flags; m.fd = fd;
    esc(ctl, ESC_RM_MAP_MEMORY, m, "RM_MAP_MEMORY ioctl");
    if (m.params.status != 0) die(3, "RM_MAP_MEMORY status", m.params.status, hmem);
    void* p = mmap(target, size, PROT_READ | PROT_WRITE, MAP_SHARED | (target ? MAP_FIXED : 0), fd, 0);
    if (p == MAP_FAILED) die(3, "mmap of RM memory", errno, hmem);
    return p;
  }
  void gpu_map(u64 va, u64 size, u32 hmem) {
    UVM_EXT_RANGE r{}; r.base = va; r.length = size;
    uvmio(uvm, UVM_CREATE_EXTERNAL_RANGE, r, "UVM_CREATE_EXTERNAL_RANGE");
    NVOS46 d{}; d.hClient = root; d.hDevice = device; d.hDma = virtmem; d.hMemory = hmem; d.length = size;
    d.flags = NVOS46_FLAGS_4KB_SNOOP_FIXED; d.dmaOffset = va;
    esc(ctl, ESC_RM_MAP_MEMORY_DMA, d, "RM_MAP_MEMORY_DMA ioctl");
    if (d.status != 0 || d.dmaOffset != va) die(3, "RM_MAP_MEMORY_DMA status", d.status, static_cast<long>(d.dmaOffset));
    static UVM_MAP_EXT m;  // ~9 KiB
    std::memset(&m, 0, sizeof m);
    m.base = va; m.length = size; m.perGpuAttributes[0].gpuUuid = gpu; m.perGpuAttributes[0].gpuMappingType = 1;
    m.gpuAttributesCount = 1; m.rmCtrlFd = ctl; m.hClient = root; m.hMemory = hmem;
    uvmio(uvm, UVM_MAP_EXTERNAL_ALLOCATION, m, "UVM_MAP_EXTERNAL_ALLOCATION");
  }
  static u64 up(u64 v, u64 a) { return (v + a - 1) / a * a; }
  // host memory, same address for the CPU and the GPU
  u8* host(u64 size) {
    size = up(size, 0x1000);
    const u64 va = low_va; low_va += up(size, 0x10000);
    void* p = mmap(reinterpret_cast<void*>(va), size, PROT_READ | PROT_WRITE,
                   MAP_FIXED_NOREPLACE | MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    if (p != reinterpret_cast<void*>(va)) die(3, "anon mmap at fixed address", errno, static_cast<long>(va));
    std::memset(p, 0, size);
    NVOS02_fd a{}; a.params.hRoot = root; a.params.hObjectParent = device; a.params.hObjectNew = ++host_handle;
    a.params.hClass = NV01_MEMORY_SYSTEM_OS_DESCRIPTOR; a.params.flags = NVOS02_FLAGS_NONCONTIG_CACHED_NOMAP;
    a.params.pMemory = va; a.params.limit = size - 1; a.fd = -1;
    esc(dev, ESC_RM_ALLOC_MEMORY, a, "RM_ALLOC_MEMORY ioctl");
    if (a.params.status != 0) die(3, "RM_ALLOC_MEMORY status", a.params.status, static_cast<long>(va));
    gpu_map(va, size, a.params.hObjectNew);
    return static_cast<u8*>(p);
  }
  // device memory (vidmem) or uncached system memory; returns {gpu va, cpu pointer or null, handle}
  struct Mem { u64 va; u8* cpu; u32 h; };
  Mem rm_mem(u64 size, bool sysmem_uncached, bool contiguous, bool cpu_access, u32 map_flags) {
    size = up(size, 0x1000);
    MEMORY_ALLOC p{}; p.owner = root; p.alignment = 0x1000; p.limit = size - 1; p.format = 6; p.size = size;
    p.type = sysmem_uncached ? NVOS32_TYPE_NOTIFIER : NVOS32_TYPE_IMAGE;
    p.attr = (contiguous ? NVOS32_ATTR_PHYS_CONTIGUOUS : NVOS32_ATTR_PHYS_ALLOW_NONCONTIGUOUS) |
             (sysmem_uncached ? NVOS32_ATTR_LOCATION_PCI : 0u);
    p.attr2 = (sysmem_uncached ? NVOS32_ATTR2_GPU_CACHEABLE_NO : NVOS32_ATTR2_GPU_CACHEABLE_YES) | NVOS32_ATTR2_ZBC_PREFER_NO_ZBC;
    p.flags = NVOS32_ALLOC_FLAGS_MAP_NOT_REQUIRED | NVOS32_ALLOC_FLAGS_MEMORY_HANDLE_PROVIDED |
              NVOS32_ALLOC_FLAGS_ALIGNMENT_FORCE | NVOS32_ALLOC_FLAGS_IGNORE_BANK_PLACEMENT |
              (sysmem_uncached ? 0u : NVOS32_ALLOC_FLAGS_PERSISTENT_VIDMEM);
    const u32 h = alloc(device, sysmem_uncached ? NV1_MEMORY_SYSTEM : NV1_MEMORY_USER, &p);
    u64& bump = cpu_access ? low_va : high_va;
    const u64 va = bump; bump += up(size, 0x10000);
    u8* cpu = nullptr;
    if (cpu_access) cpu = static_cast<u8*>(map_cpu(h, size, reinterpret_cast<void*>(va), map_flags));
    gpu_map(va, size, h);
    return {va, cpu, h};
  }
};

// QMD V03_00 (open-gpu-doc classes/compute/clc9c0qmd.h): 64 words, fields by bit range
struct Qmd {
  u32 w[64]{};
  void set(int hi, int lo, u64 v) {
    for (int b = lo; b <= hi; ++b) {
      const u32 bit = static_cast<u32>((v >> (b - lo)) & 1u);
      w[b / 32] = (w[b / 32] & ~(1u << (b % 32))) | (bit << (b % 32));
    }
  }
};

u32 method(int subc, u32 mthd, int count) { return (2u << 28) | (static_cast<u32>(count) << 16) | (static_cast<u32>(subc) << 13) | (mthd >> 2); }


bool libcuda_mapped() {
  std::ifstream m("/proc/self/maps"); std::string l;
  while (std::getline(m, l)) if (l.find("libcuda") != std::string::npos || l.find("libnvidia-") != std::string::npos) return true;
  return false;
}

u32 canon(u32 v) { return ((v & 0x7F800000u) == 0x7F800000u && (v & 0x7FFFFFu)) ? 0x7FC00000u : v; }

u32 ref_div(u32 a, u32 b) {
  float x, y; std::memcpy(&x, &a, 4); std::memcpy(&y, &b, 4);
  const float r = _mm_cvtss_f32(_mm_div_ss(_mm_set_ss(x), _mm_set_ss(y)));
  u32 o; std::memcpy(&o, &r, 4); return canon(o);
}

u32 ref_sqrt(u32 a) {
  float x; std::memcpy(&x, &a, 4);
  const float r = _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(x)));
  u32 o; std::memcpy(&o, &r, 4); return canon(o);
}

u64 splitmix(u64 x) {
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}

u32 rotl(u32 v, int s) { return (v << s) | (v >> (32 - s)); }

constexpr u64 CH = 1ull << 24;
constexpr u32 NCHUNK = 832;

void inputs(u32 c, u32* A, u32* B) {
  for (u64 j = 0; j < CH; ++j) {
    const u64 g = static_cast<u64>(c) * CH + j;
    u32 a, b;
    if (c < 256) { a = static_cast<u32>(g); b = rotl(a, 13) ^ 0x5bd1e995u; }
    else if (c < 512) { a = 0x3F800000u; b = static_cast<u32>(g - (256ull << 24)); }
    else if (c < 768) { const u64 r = splitmix(g); a = static_cast<u32>(r); b = static_cast<u32>(r >> 32); }
    else {
      const u64 r = splitmix(g ^ 0xB0B0B0B0B0B0B0B0ull);
      const u32 ma = static_cast<u32>(r & 0x7FFFFF), mb = static_cast<u32>((r >> 23) & 0x7FFFFF);
      const int ea = 1 + static_cast<int>((r >> 46) % 254);
      static constexpr int te[8] = {-1, 0, 1, 2, 253, 254, 255, 256};
      int eb = ea - te[(r >> 56) & 7] + 127;
      if (eb < 1) eb = 1;
      if (eb > 254) eb = 254;
      a = (static_cast<u32>((r >> 62) & 1) << 31) | (static_cast<u32>(ea) << 23) | ma;
      b = (static_cast<u32>((r >> 63) & 1) << 31) | (static_cast<u32>(eb) << 23) | mb;
    }
    A[j] = a; B[j] = b;
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3 || argc > 4) { std::fprintf(stderr, "usage: nv_ioctl_divsqrt <words.txt> <sm> [chunks]\n"); return 2; }
  const int want_sm = std::atoi(argv[2]);
  const u32 nchunk = argc == 4 ? static_cast<u32>(std::atoi(argv[3])) : NCHUNK;
  if (nchunk == 0 || nchunk > NCHUNK) return 2;
  std::vector<u64> words;
  { std::FILE* f = std::fopen(argv[1], "r"); if (!f) return 2; unsigned long long lo, hi;
    while (std::fscanf(f, "%llx %llx", &lo, &hi) == 2) { words.push_back(lo); words.push_back(hi); } std::fclose(f); }
  if (words.empty()) return 2;
  _mm_setcsr(_mm_getcsr() | 0x8040u);  // FTZ (bit 15) and DAZ (bit 6); rounding stays nearest-even
  if (want_sm != 89 && want_sm != 75) { std::fprintf(stderr, "nv_ioctl_divsqrt: sm_%d not supported\n", want_sm); return 6; }
  const bool ada = want_sm == 89;
  const u32 compute_class = ada ? ADA_COMPUTE_A : TURING_COMPUTE_A;
  const u32 gpfifo_class = ada ? AMPERE_CHANNEL_GPFIFO_A : TURING_CHANNEL_GPFIFO_A;

  Rm rm;
  rm.ctl = open("/dev/nvidiactl", O_RDWR | O_CLOEXEC);
  rm.uvm = open("/dev/nvidia-uvm", O_RDWR | O_CLOEXEC);
  rm.uvm2 = open("/dev/nvidia-uvm", O_RDWR | O_CLOEXEC);
  if (rm.ctl < 0 || rm.uvm < 0 || rm.uvm2 < 0) die(3, "open nvidiactl / nvidia-uvm", errno);
  rm.root = rm.alloc(0, NV01_ROOT_CLIENT, nullptr, 0);
  { UVM_INIT p{}; rm.uvmio(rm.uvm, UVM_INITIALIZE, p, "UVM_INITIALIZE"); }
  { UVM_MM_INIT p{}; p.uvmFd = rm.uvm; rm.uvmio(rm.uvm2, UVM_MM_INITIALIZE, p, "UVM_MM_INITIALIZE", true); }
  static card_info cards[64];
  std::memset(cards, 0, sizeof cards);
  if (ioctl(rm.ctl, iowr(ESC_CARD_INFO, sizeof cards), cards) != 0) die(3, "CARD_INFO", errno);

  // the first valid card this job may open (the Slurm cgroup hides the others) whose newest compute
  // class is the one of <sm>: ADA_COMPUTE_A for 89, TURING_COMPUTE_A for 75 (compute classes end in C0)
  bool found = false;
  for (auto& ci : cards) {
    if (!ci.valid) continue;
    char path[32]; std::snprintf(path, sizeof path, "/dev/nvidia%u", ci.minor_number);
    const int fd = open(path, O_RDWR | O_CLOEXEC);
    if (fd < 0) continue;
    rm.dev = fd; rm.minor = static_cast<int>(ci.minor_number);
    register_fd r{rm.ctl}; rm.esc(fd, ESC_REGISTER_FD, r, "REGISTER_FD");
    GET_ID_INFO_V2 id{}; id.gpuId = ci.gpu_id;
    rm.control(rm.root, NV0000_CTRL_CMD_GPU_GET_ID_INFO_V2, &id, sizeof id);
    NV0080_ALLOC dp{}; dp.deviceId = id.deviceInstance; dp.hClientShare = rm.root; dp.vaMode = 0;
    rm.device = rm.alloc(rm.root, NV01_DEVICE_0, &dp);
    GET_CLASSLIST cl{}; rm.control(rm.device, NV0080_CTRL_CMD_GPU_GET_CLASSLIST, &cl, sizeof cl);
    std::vector<u32> classes(cl.numClasses);
    cl.classList = reinterpret_cast<u64>(classes.data());
    rm.control(rm.device, NV0080_CTRL_CMD_GPU_GET_CLASSLIST, &cl, sizeof cl);
    u32 newest = 0;
    for (u32 c : classes) if ((c & 0xFFu) == 0xC0u && c >= 0xC000u && c > newest) newest = c;
    std::fprintf(stderr, "# card minor %u pci %04x:%02x:%02x.%x device_id 0x%04x classes %u compute 0x%x\n", ci.minor_number,
                 ci.domain, ci.bus, ci.slot, ci.function, ci.device_id, cl.numClasses, newest);
    if (newest == compute_class) { found = true; break; }
    NVOS00 fr{}; fr.hRoot = rm.root; fr.hObjectParent = rm.root; fr.hObjectOld = rm.device;
    rm.esc(rm.ctl, ESC_RM_FREE, fr, "RM_FREE");
    close(fd); rm.dev = -1;
  }
  if (!found) { std::fprintf(stderr, "nv_ioctl_divsqrt: no accessible sm_%d GPU\n", want_sm); return 6; }

  NV2080_ALLOC sp{}; rm.subdevice = rm.alloc(rm.device, NV20_SUBDEVICE_0, &sp);
  MEMORY_VIRTUAL_ALLOC vm{}; vm.limit = 0x1ffffffffffffull; rm.virtmem = rm.alloc(rm.device, NV01_MEMORY_VIRTUAL, &vm);
  const u32 usermode = rm.alloc(rm.subdevice, TURING_USERMODE_A);
  volatile u32* mmio = static_cast<volatile u32*>(rm.map_cpu(usermode, 0x10000, nullptr, 0));
  VASPACE_ALLOC va{}; va.vaBase = 0x1000; va.vaSize = 0x1fffffb000000ull; va.flags = VASPACE_FLAGS_EXTERNALLY_OWNED_PAGE_FAULTING;
  rm.vaspace = rm.alloc(rm.device, FERMI_VASPACE_A, &va);
  GET_GID_INFO gid{}; gid.flags = GID_FLAGS_FORMAT_BINARY; gid.length = 16;
  rm.control(rm.subdevice, NV2080_CTRL_CMD_GPU_GET_GID_INFO, &gid, sizeof gid);
  std::memcpy(rm.gpu.b, gid.data, 16);
  { UVM_REG_GPU p{}; p.gpu_uuid = rm.gpu; p.rmCtrlFd = -1; rm.uvmio(rm.uvm, UVM_REGISTER_GPU, p, "UVM_REGISTER_GPU"); }
  { UVM_REG_VASPACE p{}; p.gpuUuid = rm.gpu; p.rmCtrlFd = rm.ctl; p.hClient = rm.root; p.hVaSpace = rm.vaspace;
    rm.uvmio(rm.uvm, UVM_REGISTER_GPU_VASPACE, p, "UVM_REGISTER_GPU_VASPACE"); }
  CHANNEL_GROUP_ALLOC cg{}; cg.engineType = ENGINE_TYPE_GRAPHICS;
  const u32 group = rm.alloc(rm.device, KEPLER_CHANNEL_GROUP_A, &cg);
  CTXSHARE_ALLOC cs{}; cs.hVASpace = rm.vaspace; cs.flags = CTXSHARE_FLAGS_SUBCONTEXT_ASYNC;
  const u32 ctxshare = rm.alloc(group, FERMI_CONTEXT_SHARE_A, &cs);

  constexpr u32 ENTRIES = 0x400;
  const auto fifo = rm.rm_mem(0x200000, false, true, true, NVOS33_FLAGS_CACHING_WRITECOMBINED);
  const auto notifier = rm.rm_mem(0x100000, true, false, false, 0);
  static CHANNEL_ALLOC ch;
  std::memset(&ch, 0, sizeof ch);
  ch.gpFifoOffset = fifo.va; ch.gpFifoEntries = ENTRIES; ch.hObjectError = notifier.h; ch.hObjectBuffer = fifo.h;
  ch.hUserdMemory[0] = fifo.h; ch.userdOffset[0] = ENTRIES * 8; ch.engineType = 0; ch.hContextShare = ctxshare;
  const u32 gpfifo = rm.alloc(group, gpfifo_class, &ch);
  (void)rm.alloc(gpfifo, compute_class);
  WORK_SUBMIT_TOKEN tok{0xFFFFFFFFu};
  rm.control(gpfifo, NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN, &tok, sizeof tok);
  { UVM_REG_CHANNEL p{}; p.gpuUuid = rm.gpu; p.rmCtrlFd = rm.ctl; p.hClient = rm.root; p.hChannel = gpfifo;
    p.base = rm.low_va; p.length = 0x4000000; rm.low_va += 0x4000000;
    rm.uvmio(rm.uvm, UVM_REGISTER_CHANNEL, p, "UVM_REGISTER_CHANNEL"); }
  GPFIFO_SCHEDULE sch{1, 0, 0};
  rm.control(group, NVA06C_CTRL_CMD_GPFIFO_SCHEDULE, &sch, sizeof sch);
  std::fprintf(stderr, "# rm objects: root 0x%x device 0x%x channel 0x%x token 0x%x\n", rm.root, rm.device, gpfifo, tok.workSubmitToken);

  volatile u64* ring = reinterpret_cast<volatile u64*>(fifo.cpu);
  volatile u32* gpput = reinterpret_cast<volatile u32*>(fifo.cpu + ENTRIES * 8 + 0x8c);
  u32 put = 0;
  u8* sem_page = rm.host(0x1000);
  volatile u64* sem = reinterpret_cast<volatile u64*>(sem_page);
  const u64 sem_va = reinterpret_cast<u64>(sem_page);
  u64 sem_value = 0;

  // run one push buffer and wait for its semaphore release (WFI: the engine is idle when it lands)
  auto submit = [&](std::vector<u32> cmds) {
    ++sem_value;
    cmds.push_back(method(0, 0x5c, 5));  // NVC56F_SEM_ADDR_LO .. SEM_EXECUTE
    cmds.push_back(static_cast<u32>(sem_va)); cmds.push_back(static_cast<u32>(sem_va >> 32));
    cmds.push_back(static_cast<u32>(sem_value)); cmds.push_back(static_cast<u32>(sem_value >> 32));
    cmds.push_back(1u | (1u << 20) | (1u << 24));  // OPERATION_RELEASE | RELEASE_WFI_EN | PAYLOAD_SIZE_64BIT
    u8* pb = rm.host(cmds.size() * 4);
    std::memcpy(pb, cmds.data(), cmds.size() * 4);
    const u64 pbva = reinterpret_cast<u64>(pb);
    if (put + 1 >= ENTRIES) die(3, "gpfifo ring full");
    ring[put] = pbva | (static_cast<u64>(cmds.size()) << 42) | (1ull << 41);
    ++put;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    *gpput = put;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    mmio[0x90 / 4] = tok.workSubmitToken;
    const auto t0 = std::chrono::steady_clock::now();
    while (*sem < sem_value) {
      if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(10)) die(4, "semaphore timeout", static_cast<long>(sem_value), static_cast<long>(*sem));
      std::this_thread::yield();
    }
  };

  constexpr u64 LOCAL_WINDOW = 0x729300000000ull, SHARED_WINDOW = 0x729400000000ull;
  // local memory: the words use none; sized for 0x240 bytes per thread on at most 64 TPCs of 2 SMs x 48 warps
  const u64 slm = 0x240, lmem_per_tpc = Rm::up(Rm::up(slm * 32, 0x200) * 48 * 2, 0x8000), lmem_size = lmem_per_tpc * 64;
  const auto lmem = rm.rm_mem(lmem_size, false, false, false, 0);
  submit({method(1, 0x0, 1), compute_class,
          method(1, 0x7b0, 2), static_cast<u32>(LOCAL_WINDOW >> 32), static_cast<u32>(LOCAL_WINDOW),
          method(1, 0x2a0, 2), static_cast<u32>(SHARED_WINDOW >> 32), static_cast<u32>(SHARED_WINDOW)});
  std::fprintf(stderr, "# channel up: SET_OBJECT 0x%x released semaphore %llu\n", compute_class, static_cast<unsigned long long>(*sem));

  u8* code = rm.host(words.size() * 8 + 0x1000);
  std::memcpy(code, words.data(), words.size() * 8);
  const u64 code_va = reinterpret_cast<u64>(code), prog_sz = words.size() * 8;
  constexpr u32 REGS = 64;

  auto launch = [&](u32 rows, const u64 a[8]) {
    u8* qmdbuf = rm.host(0x100 + 0x2000);  // QMD, then constant bank 0 at +0x100
    u8* cb = qmdbuf + 0x100;
    const u64 qmd_va = reinterpret_cast<u64>(qmdbuf), cb_va = qmd_va + 0x100;
    u32* c32 = reinterpret_cast<u32*>(cb);
    c32[0] = 32; c32[1] = 1; c32[2] = 1; c32[3] = rows; c32[4] = 1; c32[5] = 1;
    c32[6] = static_cast<u32>(SHARED_WINDOW); c32[7] = static_cast<u32>(SHARED_WINDOW >> 32);
    c32[8] = static_cast<u32>(LOCAL_WINDOW); c32[9] = static_cast<u32>(LOCAL_WINDOW >> 32); c32[10] = 0xfffdc0;
    std::memcpy(cb + 0x160, a, 64);  // 0x118 (descriptor) stays 0, as measured
    // fields common to QMD V03_00 (clc9c0qmd.h) and V02_03 (clc5c0qmd.h), same bit positions in both
    Qmd q;
    q.set(133, 128, 0x3f); q.set(134, 134, 1);                    // QMD_GROUP_ID, SM_GLOBAL_CACHING_ENABLE
    q.set(186, 186, 1); q.set(187, 187, 1); q.set(188, 188, 1); q.set(189, 189, 1);  // INVALIDATE_TEXTURE_*, SHADER_DATA
    q.set(369, 368, 1); q.set(378, 378, 1); q.set(382, 382, 1);   // CWD_MEMBAR_TYPE L1_SYSMEMBAR, CALL_LIMIT, SAMPLER_INDEX
    q.set(415, 384, rows); q.set(431, 416, 1); q.set(463, 448, 1);  // CTA_RASTER_WIDTH/HEIGHT/DEPTH
    q.set(561, 544, 0x400);                                         // SHARED_MEMORY_SIZE
    q.set(607, 592, 32); q.set(623, 608, 1); q.set(639, 624, 1);   // CTA_THREAD_DIMENSION0..2
    q.set(640, 640, 1); q.set(656, 648, REGS);                      // CONSTANT_BUFFER_VALID(0), REGISTER_COUNT_V
    q.set(1055, 1024, cb_va & 0xffffffffu); q.set(1072, 1056, cb_va >> 32);  // CONSTANT_BUFFER_ADDR(0)
    q.set(1074, 1074, 1); q.set(1087, 1075, 0x200);                 // CONSTANT_BUFFER_INVALIDATE(0), SIZE_SHIFTED4(0)
    q.set(1567, 1536, code_va & 0xffffffffu); q.set(1584, 1568, code_va >> 32);  // PROGRAM_ADDRESS
    q.set(287, 256, (code_va >> 8) & 0xffffffffu);                  // PROGRAM_PREFETCH_ADDR_LOWER_SHIFTED
    if (ada) {  // V03_00
      q.set(567, 562, 9); q.set(574, 569, 0x1a); q.set(662, 657, 9);  // MIN / MAX / TARGET_SM_CONFIG_SHARED_MEM_SIZE
      q.set(579, 576, 0); q.set(583, 580, 3);                         // QMD_VERSION 0, QMD_MAJOR_VERSION 3
      q.set(767, 763, 1); q.set(1623, 1600, slm);                     // BARRIER_COUNT, SHADER_LOCAL_MEMORY_HIGH_SIZE
      q.set(1640, 1632, code_va >> 40); q.set(1649, 1641, std::min<u64>(prog_sz >> 8, 0x1ff));  // PREFETCH upper, size
      q.set(1663, 1656, 0x89);                                        // SASS_VERSION
    } else {    // V02_03 (Turing: shared memory up to 64 KiB, so MAX = 64 KiB / 4 KiB + 1)
      q.set(568, 562, 9); q.set(575, 569, 0x11); q.set(663, 657, 9);
      q.set(579, 576, 3); q.set(583, 580, 2);                         // QMD_VERSION 3, QMD_MAJOR_VERSION 2
      q.set(959, 955, 1); q.set(983, 960, slm);
      q.set(1000, 992, code_va >> 40); q.set(1009, 1001, std::min<u64>(prog_sz >> 8, 0x1ff));
      q.set(1023, 1016, 0x75);
    }
    std::memcpy(qmdbuf, q.w, sizeof q.w);
    std::vector<u32> cmds = {method(1, 0x790, 2), static_cast<u32>(lmem.va >> 32), static_cast<u32>(lmem.va),
                             method(1, 0x2e4, 3), static_cast<u32>(lmem_per_tpc >> 32), static_cast<u32>(lmem_per_tpc), 0xff,
                             method(1, 0x2b4, 1), static_cast<u32>(qmd_va >> 8)};
    if (ada) { cmds.push_back(method(1, 0x2c0, 1)); cmds.push_back(9u); }   // SEND_SIGNALING_PCAS2_B PREFETCH_SCHEDULE
    else     { cmds.push_back(method(1, 0x2bc, 1)); cmds.push_back(3u); }   // SEND_SIGNALING_PCAS_B INVALIDATE | SCHEDULE
    submit(std::move(cmds));
  };


  u32* A = reinterpret_cast<u32*>(rm.host(CH * 4));
  u32* B = reinterpret_cast<u32*>(rm.host(CH * 4));
  u32* D = reinterpret_cast<u32*>(rm.host(CH * 4));
  u32* S = reinterpret_cast<u32*>(rm.host(CH * 4));
  const char* name[4] = {"S", "R", "X", "B"};
  u64 mis_d[4]{}, mis_s[4]{}, untouched[4]{}, elems[4]{}, hd[4], hs[4];
  for (int p = 0; p < 4; ++p) { hd[p] = 0xcbf29ce484222325ull; hs[p] = 0xcbf29ce484222325ull; }
  auto fnv = [](u64& h, u32 v) { for (int k = 0; k < 4; ++k) { h ^= (v >> (8 * k)) & 0xFFu; h *= 0x100000001b3ull; } };
  int shown = 0;
  const auto t0 = std::chrono::steady_clock::now();
  for (u32 c = 0; c < nchunk; ++c) {
    const int ph = c < 256 ? 0 : c < 512 ? 1 : c < 768 ? 2 : 3;
    inputs(c, A, B);
    const u32 sent = (c & 1) ? 0x21524110u : 0xDEADBEEFu;
    for (u64 j = 0; j < CH; ++j) { D[j] = sent; S[j] = sent; }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    const u64 a[8] = {reinterpret_cast<u64>(A), reinterpret_cast<u64>(B), reinterpret_cast<u64>(D),
                      reinterpret_cast<u64>(S), CH, 0, 0, 0};
    launch(static_cast<u32>(CH / 32), a);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    for (u64 j = 0; j < CH; ++j) {
      const u32 rd = ref_div(A[j], B[j]), rs = ref_sqrt(A[j]);
      const u32 gd = D[j], gs = S[j];
      fnv(hd[ph], gd); fnv(hs[ph], gs);
      if ((gd == sent && rd != sent) || (gs == sent && rs != sent)) ++untouched[ph];
      if (gd != rd) { ++mis_d[ph];
        if (shown < 20) { ++shown; std::fprintf(stderr, "# mismatch div %s a %08x b %08x gpu %08x ref %08x\n", name[ph], A[j], B[j], gd, rd); } }
      if (gs != rs) { ++mis_s[ph];
        if (shown < 20) { ++shown; std::fprintf(stderr, "# mismatch sqrt %s a %08x gpu %08x ref %08x\n", name[ph], A[j], gs, rs); } }
    }
    elems[ph] += CH;
    if ((c & 63) == 63) std::fprintf(stderr, "# chunk %u done, %.1f s\n", c + 1, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  }
  const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  const bool cuda = libcuda_mapped();
  u64 bad = 0;
  for (int p = 0; p < 4; ++p) {
    if (!elems[p]) continue;
    std::printf("phase %s elems %llu div_mismatch %llu sqrt_mismatch %llu untouched %llu hash_div %016llx hash_sqrt %016llx\n",
                name[p], static_cast<unsigned long long>(elems[p]), static_cast<unsigned long long>(mis_d[p]),
                static_cast<unsigned long long>(mis_s[p]), static_cast<unsigned long long>(untouched[p]),
                static_cast<unsigned long long>(hd[p]), static_cast<unsigned long long>(hs[p]));
    bad += mis_d[p] + mis_s[p] + untouched[p];
  }
  std::printf("total chunks %u bad %llu wall %.1f libcuda_mapped %d\n", nchunk, static_cast<unsigned long long>(bad), wall, cuda ? 1 : 0);
  if (cuda) return 7;
  return bad ? 5 : 0;
}
