// tests/oracles/kir0/kfd_rmsnorm.cpp
//
// Run the kir-lowered rmsnorm kernel (self-hosted/gpu/kir/rmsnorm.kir through
// kir0_gfx1201.sio and the Sounio gfx1201 encoder) on an AMD RDNA4 (gfx1201) GPU through
// the amdkfd ioctl interface alone: no HIP, ROCr, libhsakmt, comgr or LLVM, and no ELF
// (a 64-byte AMDHSA kernel descriptor, code at +256). The KFD layer is the one of
// tests/oracles/gfx1201/kfd_dispatch.cpp (measured on this card, 2026-12-02).
//
// Usage: kfd_rmsnorm <words.txt> <vgprs> <cases.txt> > gpu.txt
//   cases.txt: tests/oracles/kir0/rmsnorm_cases.cpp `gen` format. Each case is one
//   dispatch of rows x 32 lanes (workgroup 32 = one wave32 per grid row), kernarg = the
//   case's eight u64 slots verbatim (x, w, out, ng, dim, eps, wfmt, pad), FP32 flush mode.
//   The output buffer has rows * alloc_dim elements plus a 32-element tail; every case
//   runs twice with different sentinels. gpu.txt has the format of `rmsnorm_cases ref`:
//   per element 8 hex, or U when the element kept its sentinel in both passes (not
//   written). An element whose two passes differ is counted (exit 5).
//
// The struct layouts and ioctl numbers are written from the kernel UAPI
// (include/uapi/linux/kfd_ioctl.h); checked against the system header when present.

#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace kfd {

struct GetVersion { std::uint32_t major, minor; };
struct CreateQueue {
    std::uint64_t ring_base_address, write_pointer_address, read_pointer_address, doorbell_offset;
    std::uint32_t ring_size, gpu_id, queue_type, queue_percentage, queue_priority, queue_id;
    std::uint64_t eop_buffer_address, eop_buffer_size, ctx_save_restore_address;
    std::uint32_t ctx_save_restore_size, ctl_stack_size, sdma_engine_id, pad;
};
struct DestroyQueue { std::uint32_t queue_id, pad; };
struct AcquireVm { std::uint32_t drm_fd, gpu_id; };
struct AllocMem { std::uint64_t va_addr, size, handle, mmap_offset; std::uint32_t gpu_id, flags; };
struct FreeMem { std::uint64_t handle; };
struct MapMem { std::uint64_t handle, device_ids_array_ptr; std::uint32_t n_devices, n_success; };
struct MemoryPolicy { std::uint64_t alternate_aperture_base, alternate_aperture_size; std::uint32_t gpu_id, default_policy, alternate_policy, pad; };
struct RuntimeEnable { std::uint64_t r_debug; std::uint32_t mode_mask, capabilities_mask; };

constexpr unsigned long kGetVersion  = _IOR('K', 0x01, GetVersion);
constexpr unsigned long kCreateQueue = _IOWR('K', 0x02, CreateQueue);
constexpr unsigned long kDestroyQueue = _IOWR('K', 0x03, DestroyQueue);
constexpr unsigned long kAcquireVm   = _IOW('K', 0x15, AcquireVm);
constexpr unsigned long kAllocMem    = _IOWR('K', 0x16, AllocMem);
constexpr unsigned long kFreeMem     = _IOW('K', 0x17, FreeMem);
constexpr unsigned long kMapMem      = _IOWR('K', 0x18, MapMem);
constexpr unsigned long kSetMemoryPolicy = _IOW('K', 0x04, MemoryPolicy);
constexpr unsigned long kRuntimeEnable = _IOWR('K', 0x25, RuntimeEnable);

constexpr std::uint32_t kMemVram = 1u << 0, kMemGtt = 1u << 1;
constexpr std::uint32_t kMemWritable = 1u << 31, kMemExecutable = 1u << 30;
constexpr std::uint32_t kMemNoSubstitute = 1u << 28, kMemCoherent = 1u << 26, kMemUncached = 1u << 25;
constexpr std::uint32_t kQueueComputeAql = 2;

}  // namespace kfd

#if __has_include(<linux/kfd_ioctl.h>)
#include <linux/kfd_ioctl.h>
static_assert(sizeof(kfd::CreateQueue) == sizeof(kfd_ioctl_create_queue_args));
static_assert(offsetof(kfd::CreateQueue, ctx_save_restore_size) == offsetof(kfd_ioctl_create_queue_args, ctx_save_restore_size));
static_assert(offsetof(kfd::CreateQueue, queue_id) == offsetof(kfd_ioctl_create_queue_args, queue_id));
static_assert(sizeof(kfd::AllocMem) == sizeof(kfd_ioctl_alloc_memory_of_gpu_args));
static_assert(sizeof(kfd::MapMem) == sizeof(kfd_ioctl_map_memory_to_gpu_args));
static_assert(kfd::kGetVersion == AMDKFD_IOC_GET_VERSION);
static_assert(kfd::kCreateQueue == AMDKFD_IOC_CREATE_QUEUE);
static_assert(kfd::kDestroyQueue == AMDKFD_IOC_DESTROY_QUEUE);
static_assert(kfd::kAcquireVm == AMDKFD_IOC_ACQUIRE_VM);
static_assert(kfd::kAllocMem == AMDKFD_IOC_ALLOC_MEMORY_OF_GPU);
static_assert(kfd::kFreeMem == AMDKFD_IOC_FREE_MEMORY_OF_GPU);
static_assert(kfd::kMapMem == AMDKFD_IOC_MAP_MEMORY_TO_GPU);
static_assert(kfd::kSetMemoryPolicy == AMDKFD_IOC_SET_MEMORY_POLICY);
static_assert(kfd::kRuntimeEnable == AMDKFD_IOC_RUNTIME_ENABLE);
static_assert(sizeof(kfd::MemoryPolicy) == sizeof(kfd_ioctl_set_memory_policy_args));
static_assert(sizeof(kfd::RuntimeEnable) == sizeof(kfd_ioctl_runtime_enable_args));
#define KFD_U32(x) static_cast<std::uint32_t>(x)
static_assert(kfd::kMemGtt == KFD_U32(KFD_IOC_ALLOC_MEM_FLAGS_GTT) && kfd::kMemWritable == KFD_U32(KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE));
static_assert(kfd::kMemExecutable == KFD_U32(KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE) && kfd::kMemCoherent == KFD_U32(KFD_IOC_ALLOC_MEM_FLAGS_COHERENT));
static_assert(kfd::kMemUncached == KFD_U32(KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED) && kfd::kMemNoSubstitute == KFD_U32(KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE));
static_assert(kfd::kQueueComputeAql == KFD_U32(KFD_IOC_QUEUE_TYPE_COMPUTE_AQL));
#define KFD_HEADER_CHECKED 1
#else
#define KFD_HEADER_CHECKED 0
#endif

namespace {

[[noreturn]] void die(const char* what) {
    std::fprintf(stderr, "kfd_rmsnorm: %s (errno %d: %s)\n", what, errno, std::strerror(errno));
    std::exit(3);
}

std::string slurp(const std::string& path) {
    std::ifstream f(path);
    if (!f) { std::fprintf(stderr, "kfd_rmsnorm: cannot read %s\n", path.c_str()); std::exit(2); }
    std::stringstream s;
    s << f.rdbuf();
    return s.str();
}

long prop(const std::string& node, const char* key) {
    std::istringstream in(slurp(node + "/properties"));
    std::string k;
    long v;
    while (in >> k >> v) if (k == key) return v;
    std::fprintf(stderr, "kfd_rmsnorm: property %s missing in %s\n", key, node.c_str());
    std::exit(3);
}

constexpr std::uint64_t align_up(std::uint64_t x, std::uint64_t a) { return (x + a - 1) / a * a; }

struct Device {
    int kfd = -1, drm = -1;
    std::uint32_t gpu_id = 0;
};

struct Bo {
    std::uint64_t va = 0, size = 0, handle = 0;
    void* cpu = nullptr;
};

Bo alloc(const Device& d, std::uint64_t size, std::uint32_t flags, bool cpu_map) {
    Bo b;
    b.size = align_up(size, 4096);
    void* r = mmap(nullptr, b.size, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (r == MAP_FAILED) die("mmap reserve");
    b.va = reinterpret_cast<std::uint64_t>(r);
    kfd::AllocMem a{};
    a.va_addr = b.va;
    a.size = b.size;
    a.gpu_id = d.gpu_id;
    a.flags = flags;
    if (ioctl(d.kfd, kfd::kAllocMem, &a) != 0) die("AMDKFD_IOC_ALLOC_MEMORY_OF_GPU");
    b.handle = a.handle;
    if (cpu_map) {
        void* m = mmap(r, b.size, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, d.drm, static_cast<off_t>(a.mmap_offset));
        if (m == MAP_FAILED || m != r) die("mmap of GTT buffer through the render node");
        b.cpu = m;
        std::memset(m, 0, b.size);
    }
    std::uint32_t ids[1] = {d.gpu_id};
    kfd::MapMem mm{};
    mm.handle = b.handle;
    mm.device_ids_array_ptr = reinterpret_cast<std::uint64_t>(ids);
    mm.n_devices = 1;
    if (ioctl(d.kfd, kfd::kMapMem, &mm) != 0 || mm.n_success != 1) die("AMDKFD_IOC_MAP_MEMORY_TO_GPU");
    return b;
}

// AMDHSA kernel descriptor (LLVM AMDGPUUsage, "Kernel Descriptor"), 64 bytes.
struct KernelDescriptor {
    std::uint32_t group_segment_fixed_size;
    std::uint32_t private_segment_fixed_size;
    std::uint32_t kernarg_size;
    std::uint8_t reserved0[4];
    std::int64_t kernel_code_entry_byte_offset;
    std::uint8_t reserved1[20];
    std::uint32_t compute_pgm_rsrc3;
    std::uint32_t compute_pgm_rsrc1;
    std::uint32_t compute_pgm_rsrc2;
    std::uint16_t kernel_code_properties;
    std::uint16_t kernarg_preload;
    std::uint8_t reserved2[4];
};
static_assert(sizeof(KernelDescriptor) == 64);
static_assert(offsetof(KernelDescriptor, compute_pgm_rsrc3) == 44);
static_assert(offsetof(KernelDescriptor, kernel_code_properties) == 56);

// HSA kernel dispatch packet, 64 bytes.
struct DispatchPacket {
    std::uint16_t header, setup;
    std::uint16_t workgroup_size_x, workgroup_size_y, workgroup_size_z, reserved0;
    std::uint32_t grid_size_x, grid_size_y, grid_size_z;
    std::uint32_t private_segment_size, group_segment_size;
    std::uint64_t kernel_object, kernarg_address, reserved2, completion_signal;
};
static_assert(sizeof(DispatchPacket) == 64);

// amd_signal_t (ROCr ABI the CP firmware writes), 64 bytes.
struct AmdSignal {
    std::int64_t kind;
    std::int64_t value;
    std::uint64_t event_mailbox_ptr;
    std::uint32_t event_id, reserved1;
    std::uint64_t start_ts, end_ts, queue_ptr;
    std::uint32_t reserved3[2];
};
static_assert(sizeof(AmdSignal) == 64);

struct Case {
    int id = 0;
    std::uint64_t ng = 0, dim = 0, eps = 0, wfmt = 0, pad = 0;
    std::uint32_t rows = 0, alloc_dim = 0;
    std::vector<std::uint32_t> x, w;
};

bool read_cases(const std::string& text, std::vector<Case>& cs) {
    std::istringstream in(text);
    std::string line;
    Case c;
    bool open = false;
    auto hexv = [](const std::string& s, std::size_t width, std::uint64_t& v) {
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
            c.rows = static_cast<std::uint32_t>(std::stoul(v[2]));
            c.alloc_dim = static_cast<std::uint32_t>(std::stoul(v[3]));
            if (k[4] != "eps" || !hexv(v[4], 16, c.eps) || k[5] != "wfmt" || !hexv(v[5], 16, c.wfmt)) return false;
            if (k[6] != "pad" || !hexv(v[6], 16, c.pad)) return false;
            if (c.rows == 0 || c.rows > 4096 || c.alloc_dim == 0 || c.alloc_dim > (1u << 20)) return false;
            open = true;
        } else if (t == "x" || t == "w") {
            if (!open) return false;
            const std::size_t width = (t == "w" && c.wfmt != 0) ? 4 : 8;
            std::string tok;
            while (ls >> tok) {
                std::uint64_t v;
                if (!hexv(tok, width, v)) return false;
                (t == "x" ? c.x : c.w).push_back(static_cast<std::uint32_t>(v));
            }
        } else if (t == "end") {
            if (!open || c.x.size() != static_cast<std::size_t>(c.rows) * c.alloc_dim || c.w.size() != c.alloc_dim) return false;
            // a case that can write must lay its rows out with its real dim (buffers are alloc_dim wide)
            if ((c.ng >> 32) == 0 && c.dim < 0x40000000ull && c.dim != 0 && c.dim != c.alloc_dim) return false;
            cs.push_back(c);
            open = false;
        } else if (!t.empty()) {
            return false;
        }
    }
    return !open && !cs.empty();
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 4) {
        std::fprintf(stderr, "usage: kfd_rmsnorm <words.txt> <vgprs> <cases.txt>   (results on stdout)\n");
        return 2;
    }
    std::vector<std::uint32_t> words;
    {
        std::istringstream in(slurp(argv[1]));
        std::string t;
        while (in >> t) {
            if (t.size() != 8 || t.find_first_not_of("0123456789abcdefABCDEF") != std::string::npos) {
                std::fprintf(stderr, "kfd_rmsnorm: bad word token '%s'\n", t.c_str());
                return 2;
            }
            words.push_back(static_cast<std::uint32_t>(std::stoul(t, nullptr, 16)));
            if (words.size() > (1u << 20)) { std::fprintf(stderr, "kfd_rmsnorm: kernel too long\n"); return 2; }
        }
        if (words.empty() || words.back() != 0xBFB00000u) { std::fprintf(stderr, "kfd_rmsnorm: kernel must end in s_endpgm\n"); return 2; }
    }
    const long vgprs = std::strtol(argv[2], nullptr, 10);
    if (vgprs < 1 || vgprs > 256) { std::fprintf(stderr, "kfd_rmsnorm: vgprs out of range\n"); return 2; }
    std::vector<Case> cases;
    if (!read_cases(slurp(argv[3]), cases)) { std::fprintf(stderr, "kfd_rmsnorm: malformed cases\n"); return 2; }

    std::string node;
    for (int i = 0; i < 64 && node.empty(); ++i) {
        std::string p = "/sys/class/kfd/kfd/topology/nodes/" + std::to_string(i);
        if (access((p + "/properties").c_str(), R_OK) != 0) continue;
        std::ifstream pf(p + "/properties");
        std::string k; long v; bool hit = false;
        while (pf >> k >> v) if (k == "gfx_target_version" && v == 120001) hit = true;
        if (hit) node = p;
    }
    if (node.empty()) { std::fprintf(stderr, "kfd_rmsnorm: no gfx1201 node visible in KFD topology\n"); return 3; }
    Device d;
    d.gpu_id = static_cast<std::uint32_t>(std::stoul(slurp(node + "/gpu_id")));
    const long render_minor = prop(node, "drm_render_minor");
    const std::uint64_t cwsr_size = static_cast<std::uint64_t>(prop(node, "cwsr_size"));
    const std::uint64_t ctl_stack = static_cast<std::uint64_t>(prop(node, "ctl_stack_size"));
    const long simd = prop(node, "simd_count"), simd_per_cu = prop(node, "simd_per_cu");
    std::uint64_t debug_mem = align_up(static_cast<std::uint64_t>(simd / simd_per_cu) * 32u * 32u, 64);
    const std::uint64_t eop_size = 4096;

    d.kfd = open("/dev/kfd", O_RDWR | O_CLOEXEC);
    if (d.kfd < 0) die("open /dev/kfd");
    kfd::GetVersion ver{};
    if (ioctl(d.kfd, kfd::kGetVersion, &ver) != 0) die("AMDKFD_IOC_GET_VERSION");
    const std::string drm_path = "/dev/dri/renderD" + std::to_string(render_minor);
    d.drm = open(drm_path.c_str(), O_RDWR | O_CLOEXEC);
    if (d.drm < 0) die("open render node");
    kfd::AcquireVm av{static_cast<std::uint32_t>(d.drm), d.gpu_id};
    if (ioctl(d.kfd, kfd::kAcquireVm, &av) != 0) die("AMDKFD_IOC_ACQUIRE_VM");
    {
        kfd::MemoryPolicy mp{0x200000ull, 0x7FFFFFE00000ull, d.gpu_id, 1, 0, 0};
        if (ioctl(d.kfd, kfd::kSetMemoryPolicy, &mp) != 0) die("AMDKFD_IOC_SET_MEMORY_POLICY");
        kfd::RuntimeEnable re{0, 1, 0};
        if (ioctl(d.kfd, kfd::kRuntimeEnable, &re) != 0) die("AMDKFD_IOC_RUNTIME_ENABLE");
    }
    std::fprintf(stderr, "# kfd ioctl %u.%u, header-checked %d, node %s, gpu_id %u, %s\n", ver.major, ver.minor,
                KFD_HEADER_CHECKED, node.c_str(), d.gpu_id, drm_path.c_str());

    const std::uint32_t host = kfd::kMemGtt | kfd::kMemWritable | kfd::kMemNoSubstitute | kfd::kMemCoherent | kfd::kMemUncached;

    // Code object: descriptor at +0, code at +256.
    const std::uint32_t granule = static_cast<std::uint32_t>((vgprs + 7) / 8 - 1);
    const std::uint32_t rsrc1 = granule | (0u << 16) | (3u << 18) | (1u << 29) | (1u << 30) | (1u << 31);
    Bo code = alloc(d, 256 + words.size() * 4, host | kfd::kMemExecutable, true);
    {
        KernelDescriptor kd{};
        kd.kernarg_size = 64;
        kd.kernel_code_entry_byte_offset = 256;
        // RSRC1: VGPR granule from the lowering's count (wave32 granule 8), RNE, FP32 flush
        // (FLOAT_DENORM_MODE_32 = 0, the det@0 contract), FP16/64 no flush, WGP_MODE,
        // MEM_ORDERED, FWD_PROGRESS.
        kd.compute_pgm_rsrc1 = rsrc1;
        // RSRC2: USER_SGPR_COUNT = 2 (kernarg pointer s[0:1]), workgroup id X enabled (read from
        // ttmp9: gfx12 architected SGPRs), no LDS.
        kd.compute_pgm_rsrc2 = (2u << 1) | (1u << 7);
        kd.compute_pgm_rsrc3 = 0;
        kd.kernel_code_properties = (1u << 3) | (1u << 10);
        std::memcpy(code.cpu, &kd, sizeof kd);
        std::memcpy(static_cast<char*>(code.cpu) + 256, words.data(), words.size() * 4);
    }

    // Queue.
    const std::uint32_t slots = 64;
    Bo ring = alloc(d, slots * 64, host | kfd::kMemExecutable, true);
    for (std::uint32_t i = 0; i < slots; ++i) static_cast<DispatchPacket*>(ring.cpu)[i].header = 1;
    Bo ptrs = alloc(d, 4096, host, true);
    auto* aq = static_cast<char*>(ptrs.cpu);
    auto put32 = [&](std::size_t off, std::uint32_t v) { std::memcpy(aq + off, &v, 4); };
    auto put64 = [&](std::size_t off, std::uint64_t v) { std::memcpy(aq + off, &v, 8); };
    put32(0, 0); put32(4, 1); put64(8, ring.va); put32(24, slots);
    put32(72, static_cast<std::uint32_t>(simd / simd_per_cu - 1));
    put32(76, static_cast<std::uint32_t>(prop(node, "max_waves_per_simd") * simd_per_cu - 1));
    put32(136, 128); put32(180, 1u << 1);
    auto* wptr = reinterpret_cast<std::uint64_t*>(aq + 56);
    auto* rptr = reinterpret_cast<std::uint64_t*>(aq + 128);
    Bo eop = alloc(d, eop_size, kfd::kMemVram | kfd::kMemWritable | kfd::kMemExecutable | kfd::kMemNoSubstitute, false);
    Bo cwsr = alloc(d, align_up(cwsr_size + debug_mem, 4096), kfd::kMemGtt | kfd::kMemWritable | kfd::kMemNoSubstitute, true);
    {
        auto* h = static_cast<std::uint32_t*>(cwsr.cpu);
        h[4] = static_cast<std::uint32_t>(cwsr_size);
        h[5] = static_cast<std::uint32_t>(debug_mem);
    }
    Bo sig = alloc(d, 4096, host, true);
    auto* signal = static_cast<AmdSignal*>(sig.cpu);
    signal->kind = 1;
    kfd::CreateQueue q{};
    q.ring_base_address = ring.va;
    q.write_pointer_address = reinterpret_cast<std::uint64_t>(wptr);
    q.read_pointer_address = reinterpret_cast<std::uint64_t>(rptr);
    q.ring_size = slots * 64;
    q.gpu_id = d.gpu_id;
    q.queue_type = kfd::kQueueComputeAql;
    q.queue_percentage = 100;
    q.queue_priority = 7;
    q.eop_buffer_address = eop.va;
    q.eop_buffer_size = eop_size;
    q.ctx_save_restore_address = cwsr.va;
    q.ctx_save_restore_size = static_cast<std::uint32_t>(cwsr_size);
    q.ctl_stack_size = static_cast<std::uint32_t>(ctl_stack);
    if (ioctl(d.kfd, kfd::kCreateQueue, &q) != 0) die("AMDKFD_IOC_CREATE_QUEUE");
    const std::uint64_t db_base = q.doorbell_offset & ~0x1FFFull;
    void* dbm = mmap(nullptr, 0x2000, PROT_READ | PROT_WRITE, MAP_SHARED, d.kfd, static_cast<off_t>(db_base));
    if (dbm == MAP_FAILED) die("mmap doorbell");
    auto* doorbell = reinterpret_cast<volatile std::uint64_t*>(static_cast<char*>(dbm) + (q.doorbell_offset & 0x1FFF));

    Bo karg = alloc(d, 4096, host, true);
    std::uint64_t write_index = 0;
    std::uint64_t untouched_total = 0, differ_total = 0;
    const std::uint32_t sentinel[2] = {0xDEADBEEFu, 0x21524110u};
    const auto t0 = std::chrono::steady_clock::now();
    for (const Case& c : cases) {
        const std::uint64_t nel = static_cast<std::uint64_t>(c.rows) * c.alloc_dim;
        const std::uint64_t total = nel + 32;  // + a tail that must never be written
        Bo bx = alloc(d, nel * 4, host, true);
        Bo bw = alloc(d, c.alloc_dim * (c.wfmt ? 2u : 4u), host, true);
        Bo bo = alloc(d, total * 4, host, true);
        std::memcpy(bx.cpu, c.x.data(), nel * 4);
        if (c.wfmt) {
            auto* pw = static_cast<std::uint16_t*>(bw.cpu);
            for (std::uint32_t i = 0; i < c.alloc_dim; ++i) pw[i] = static_cast<std::uint16_t>(c.w[i]);
        } else {
            std::memcpy(bw.cpu, c.w.data(), c.alloc_dim * 4);
        }
        auto* p = static_cast<std::uint64_t*>(karg.cpu);
        p[0] = bx.va; p[1] = bw.va; p[2] = bo.va; p[3] = c.ng; p[4] = c.dim; p[5] = c.eps; p[6] = c.wfmt; p[7] = c.pad;
        auto* po = static_cast<std::uint32_t*>(bo.cpu);
        std::vector<std::uint32_t> first(total);
        for (int pass = 0; pass < 2; ++pass) {
            for (std::uint64_t i = 0; i < total; ++i) po[i] = sentinel[pass];
            __atomic_store_n(&signal->value, static_cast<std::int64_t>(1), __ATOMIC_RELEASE);
            auto* pk = static_cast<DispatchPacket*>(ring.cpu) + (write_index % slots);
            DispatchPacket body{};
            body.workgroup_size_x = 32; body.workgroup_size_y = 1; body.workgroup_size_z = 1;
            body.grid_size_x = c.rows * 32u; body.grid_size_y = 1; body.grid_size_z = 1;
            body.kernel_object = code.va;
            body.kernarg_address = karg.va;
            body.completion_signal = sig.va;
            std::memcpy(reinterpret_cast<char*>(pk) + 4, reinterpret_cast<char*>(&body) + 4, 60);
            const std::uint32_t hs = (2u | (1u << 8) | (2u << 9) | (2u << 11)) | (1u << 16);
            __atomic_store_n(reinterpret_cast<std::uint32_t*>(pk), hs, __ATOMIC_RELEASE);
            __atomic_store_n(wptr, write_index + 1, __ATOMIC_RELEASE);
            std::atomic_thread_fence(std::memory_order_seq_cst);
            *doorbell = write_index;
            ++write_index;
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
            while (__atomic_load_n(&signal->value, __ATOMIC_ACQUIRE) > 0) {
                if (std::chrono::steady_clock::now() > deadline) {
                    std::fprintf(stderr, "kfd_rmsnorm: TIMEOUT case %d rptr=%llu wptr=%llu\n", c.id,
                                 static_cast<unsigned long long>(*rptr), static_cast<unsigned long long>(*wptr));
                    kfd::DestroyQueue dq{q.queue_id, 0};
                    ioctl(d.kfd, kfd::kDestroyQueue, &dq);
                    return 4;
                }
                std::this_thread::sleep_for(std::chrono::microseconds(50));
            }
            if (pass == 0) std::memcpy(first.data(), po, total * 4);
        }
        std::printf("case %d\n", c.id);
        for (std::uint64_t k = 0; k < total; ++k) {
            char buf[9];
            if (first[k] == sentinel[0] && po[k] == sentinel[1]) { std::strcpy(buf, "U"); ++untouched_total; }
            else {
                if (first[k] != po[k]) ++differ_total;
                std::snprintf(buf, sizeof buf, "%08x", po[k]);
            }
            std::printf(k % 16 == 15 || k + 1 == total ? "%s\n" : "%s ", buf);
        }
    }
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    kfd::DestroyQueue dq{q.queue_id, 0};
    if (ioctl(d.kfd, kfd::kDestroyQueue, &dq) != 0) die("AMDKFD_IOC_DESTROY_QUEUE");
    std::fprintf(stderr, "# rsrc1 0x%08x cases %zu dispatches %llu wall %.3f s differ %llu untouched %llu\n", rsrc1,
                 cases.size(), static_cast<unsigned long long>(write_index), secs,
                 static_cast<unsigned long long>(differ_total), static_cast<unsigned long long>(untouched_total));
    return differ_total ? 5 : 0;
}
