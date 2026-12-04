// tests/oracles/sass/nv_ioctl_rmsnorm.cpp -- the Sounio NVIDIA runtime without libcuda (C++23).
//
//   nv_ioctl_rmsnorm <words.txt> <sm> <cases.txt> [--force-requires]   (results on stdout, log on stderr)
//
// Runs SASS instruction words (the output of self-hosted/gpu/sass_encode.sio for the program
// lowered from rmsnorm.kir by kir0_sass.sio, "<lo> <hi>" per instruction) on an NVIDIA GPU by
// talking to the nvidia / nvidia-uvm kernel modules directly: RM objects (root client, device,
// subdevice, VA space, channel group, context share, GPFIFO channel, compute object) through
// ioctls on /dev/nvidiactl, GPU mappings through /dev/nvidia-uvm, work through a GPFIFO entry,
// the USERD put pointer and the usermode doorbell. No libcuda, no ptxas, no CUDA toolkit; the
// struct layouts are nv_rm_abi.hpp (transcribed, checked by nv_rm_abi_check.cpp).
//
// The case loop, the two sentinel passes, the output format and the counters are those of
// tests/oracles/kir0/cuda_rmsnorm_runner.cpp, so gpu.txt can be compared byte for byte with
// `rmsnorm_cases ref`. Constant bank 0 is written as job 34140 measured the CUDA driver write it
// (block and grid sizes at 0x0..0x14, windows at 0x18..0x2c, descriptor 0 at 0x118, the eight u64
// parameters at 0x160); the words read only the parameters and 0x118.
//
// Supported: sm_89 (ADA_COMPUTE_A, AMPERE_CHANNEL_GPFIFO_A, QMD V03_00 of clc9c0qmd.h,
// SEND_SIGNALING_PCAS2_B) and sm_75 (TURING_COMPUTE_A, TURING_CHANNEL_GPFIFO_A, QMD V02_03 of
// clc5c0qmd.h, SEND_SIGNALING_PCAS_B). Exit: 0 ok, 2 usage/input, 3 driver object, 4 timeout, 5 differ,
// 6 wrong device, 7 libcuda mapped.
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
#include <vector>

using namespace nvrm;

namespace {

[[noreturn]] void die(int code, const char* what, long a = 0, long b = 0) {
  std::fprintf(stderr, "nv_ioctl_rmsnorm: %s (%ld, 0x%lx)\n", what, a, b);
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

struct Case {
  int id = 0;
  u64 ng = 0, dim = 0, eps = 0, wfmt = 0, pad = 0;
  u32 rows = 0, alloc_dim = 0;
  std::vector<u32> x, w;
};

// same grammar as rmsnorm_cases.cpp read_cases (copied from cuda_rmsnorm_runner.cpp)
bool read_cases(const char* path, std::vector<Case>& cs) {
  std::ifstream in(path);
  if (!in) return false;
  std::string line; Case c; bool open = false;
  auto hexv = [](const std::string& s, size_t width, u64& v) {
    if (s.size() != width || s.find_first_not_of("0123456789abcdef") != std::string::npos) return false;
    v = std::stoull(s, nullptr, 16); return true;
  };
  while (std::getline(in, line)) {
    std::istringstream ls(line); std::string t; ls >> t;
    if (t == "case") {
      if (open) return false;
      std::string k[7], v[7]; c = Case{};
      if (!(ls >> c.id)) return false;
      for (int i = 0; i < 7; ++i) if (!(ls >> k[i] >> v[i])) return false;
      if (k[0] != "ng" || !hexv(v[0], 16, c.ng) || k[1] != "dim" || !hexv(v[1], 16, c.dim)) return false;
      if (k[2] != "rows" || k[3] != "alloc_dim") return false;
      c.rows = static_cast<u32>(std::stoul(v[2])); c.alloc_dim = static_cast<u32>(std::stoul(v[3]));
      if (k[4] != "eps" || !hexv(v[4], 16, c.eps) || k[5] != "wfmt" || !hexv(v[5], 16, c.wfmt)) return false;
      if (k[6] != "pad" || !hexv(v[6], 16, c.pad)) return false;
      open = true;
    } else if (t == "x" || t == "w") {
      if (!open) return false;
      const size_t width = (t == "w" && c.wfmt != 0) ? 4 : 8;
      std::string tok;
      while (ls >> tok) { u64 v; if (!hexv(tok, width, v)) return false; (t == "x" ? c.x : c.w).push_back(static_cast<u32>(v)); }
    } else if (t == "end") {
      if (!open || c.x.size() != static_cast<size_t>(c.rows) * c.alloc_dim || c.w.size() != c.alloc_dim) return false;
      if ((c.ng >> 32) == 0 && c.dim < 0x40000000ull && c.dim != 0 && c.dim != c.alloc_dim) return false;
      cs.push_back(c); open = false;
    } else if (!t.empty()) {
      return false;
    }
  }
  return !open && !cs.empty();
}

bool is_nan(u32 v) { return (v & 0x7F800000u) == 0x7F800000u && (v & 0x7FFFFFu); }

bool libcuda_mapped() {
  std::ifstream m("/proc/self/maps"); std::string l;
  while (std::getline(m, l)) if (l.find("libcuda") != std::string::npos || l.find("libnvidia-") != std::string::npos) return true;
  return false;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 4 || argc > 5) { std::fprintf(stderr, "usage: nv_ioctl_rmsnorm <words.txt> <sm> <cases.txt> [--force-requires]\n"); return 2; }
  bool force = false;
  if (argc == 5) { if (std::strcmp(argv[4], "--force-requires") != 0) return 2; force = true; }
  const int want_sm = std::atoi(argv[2]);
  std::vector<u64> words;
  { std::FILE* f = std::fopen(argv[1], "r"); if (!f) return 2; unsigned long long lo, hi;
    while (std::fscanf(f, "%llx %llx", &lo, &hi) == 2) { words.push_back(lo); words.push_back(hi); } std::fclose(f); }
  if (words.empty()) return 2;
  std::vector<Case> cases;
  if (!read_cases(argv[3], cases)) { std::fprintf(stderr, "nv_ioctl_rmsnorm: malformed cases\n"); return 2; }
  if (want_sm != 89 && want_sm != 75) { std::fprintf(stderr, "nv_ioctl_rmsnorm: sm_%d not supported\n", want_sm); return 6; }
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
  if (!found) { std::fprintf(stderr, "nv_ioctl_rmsnorm: no accessible sm_%d GPU\n", want_sm); return 6; }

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

  const auto t0 = std::chrono::steady_clock::now();
  u64 untouched = 0, differ = 0, nan_canon = 0, launches = 0, refused = 0;
  const u32 sentinel[2] = {0xDEADBEEFu, 0x21524110u};
  for (const Case& c : cases) {
    const u64 nx = static_cast<u64>(c.rows) * c.alloc_dim, total = nx + 32;
    const bool bf16 = c.wfmt != 0;
    const bool req_ok = force || ((c.ng >> 32) == 0 && c.dim < 0x40000000ull);
    std::vector<u32> first(total), po(total);
    if (req_ok) {
      // fresh buffers per case and per pass: no address is ever read twice, so no cache can be stale
      u8* dx = rm.host(nx * 4 + 4);
      u8* dw = rm.host(bf16 ? c.w.size() * 2 + 4 : c.w.size() * 4 + 4);
      if (nx) std::memcpy(dx, c.x.data(), nx * 4);
      if (bf16) for (size_t i = 0; i < c.w.size(); ++i) { const std::uint16_t h = static_cast<std::uint16_t>(c.w[i]); std::memcpy(dw + 2 * i, &h, 2); }
      else if (!c.w.empty()) std::memcpy(dw, c.w.data(), c.w.size() * 4);
      for (int pass = 0; pass < 2; ++pass) {
        u8* dout = rm.host(total * 4);
        for (u64 i = 0; i < total; ++i) std::memcpy(dout + 4 * i, &sentinel[pass], 4);
        const u64 a[8] = {reinterpret_cast<u64>(dx), reinterpret_cast<u64>(dw), reinterpret_cast<u64>(dout), c.ng, c.dim, c.eps, c.wfmt, c.pad};
        if (c.rows) launch(c.rows, a);
        ++launches;
        std::memcpy(po.data(), dout, total * 4);
        if (pass == 0) first = po;
      }
    } else {
      ++refused;
      for (u64 i = 0; i < total; ++i) { first[i] = sentinel[0]; po[i] = sentinel[1]; }
    }
    std::printf("case %d\n", c.id);
    for (u64 k = 0; k < total; ++k) {
      char buf[9];
      if (first[k] == sentinel[0] && po[k] == sentinel[1]) { std::strcpy(buf, "U"); ++untouched; }
      else {
        if (first[k] != po[k]) ++differ;
        u32 v = po[k];
        if (is_nan(v) && v != 0x7FC00000u) { v = 0x7FC00000u; ++nan_canon; }
        std::snprintf(buf, sizeof buf, "%08x", v);
      }
      std::printf(k % 16 == 15 || k + 1 == total ? "%s\n" : "%s ", buf);
    }
  }
  const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  const bool cuda = libcuda_mapped();
  std::fprintf(stderr, "# cases %zu launches %llu host_refused %llu wall %.3f s differ %llu untouched %llu nan_canonicalised %llu libcuda_mapped %d\n",
               cases.size(), static_cast<unsigned long long>(launches), static_cast<unsigned long long>(refused), wall,
               static_cast<unsigned long long>(differ), static_cast<unsigned long long>(untouched),
               static_cast<unsigned long long>(nan_canon), cuda ? 1 : 0);
  if (cuda) return 7;
  return differ ? 5 : 0;
}
