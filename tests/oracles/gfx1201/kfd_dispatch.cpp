// tests/oracles/gfx1201/kfd_dispatch.cpp
//
// Dispatch the Det.Gfx1201 witness kernel, out[i] = fma(a[i], b[i], c[i]), on an
// AMD RDNA4 (gfx1201) GPU through the amdkfd ioctl interface alone. No HIP, no
// ROCr/libhsa, no libhsakmt (thunk), no comgr, no LLVM: the process talks to
// /dev/kfd and to the GPU's DRM render node with open/ioctl/mmap, and the GPU
// runs instruction words read from a file (the Madaros-compiled emitter's
// output). There is no ELF: the "code object" is a 64-byte AMDHSA kernel
// descriptor followed, at +256, by the kernel words.
//
// Usage:
//   kfd_dispatch <words.txt> <vectors.txt> <flush|ieee> <out.txt>
//
// vectors.txt: lines "<op> <a> <b> <c> <ref>" (hex), the format of
// tests/oracles/binary32_det/x86_ftz_daz_vectors.cpp. Every op runs through the
// one fma kernel by an IEEE-754 identity that is exact under both modes:
//   fma(a,b,c) -> fma(a, b, c)
//   mul(a,b)   -> fma(a, b, -0)        (x*y + -0 rounds once, signs of zero kept)
//   add(a,b)   -> fma(a, 1, b)         (a*1 is exact; DAZ reads a the same way)
//   sub(a,b)   -> fma(a, 1, b ^ sign)  (a - b is defined as a + (-b))
// out.txt: lines "<op> <a> <b> <c> <gpu>", ready for det-binary32-check.
//
// Mode: flush = COMPUTE_PGM_RSRC1.FLOAT_DENORM_MODE_32 = 0 (flush source and
// destination; the f32@Det contract), ieee = 3 (no flush).
//
// The struct layouts and ioctl numbers below are written from the kernel UAPI
// (include/uapi/linux/kfd_ioctl.h, KFD ioctl 1.17). When the system header is
// present they are checked against it at compile time; the program never
// includes it for its own use.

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
    std::fprintf(stderr, "kfd_dispatch: %s (errno %d: %s)\n", what, errno, std::strerror(errno));
    std::exit(3);
}

std::string slurp(const std::string& path) {
    std::ifstream f(path);
    if (!f) { std::fprintf(stderr, "kfd_dispatch: cannot read %s\n", path.c_str()); std::exit(2); }
    std::stringstream s;
    s << f.rdbuf();
    return s.str();
}

long prop(const std::string& node, const char* key) {
    std::istringstream in(slurp(node + "/properties"));
    std::string k;
    long v;
    while (in >> k >> v) if (k == key) return v;
    std::fprintf(stderr, "kfd_dispatch: property %s missing in %s\n", key, node.c_str());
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

struct Row { std::string op; std::uint32_t a, b, c; std::uint32_t ka, kb, kc; };

}  // namespace

int main(int argc, char** argv) {
    if (argc != 5) {
        std::fprintf(stderr, "usage: kfd_dispatch <words.txt> <vectors.txt> <flush|ieee> <out.txt>\n");
        return 2;
    }
    const std::string mode = argv[3];
    if (mode != "flush" && mode != "ieee") { std::fprintf(stderr, "kfd_dispatch: mode must be flush or ieee\n"); return 2; }
    const std::uint32_t denorm32 = mode == "flush" ? 0u : 3u;

    // Kernel words.
    std::vector<std::uint32_t> words;
    {
        std::istringstream in(slurp(argv[1]));
        std::string t;
        while (in >> t) {
            if (t.size() != 8 || t.find_first_not_of("0123456789abcdefABCDEF") != std::string::npos) {
                std::fprintf(stderr, "kfd_dispatch: bad word token '%s'\n", t.c_str());
                return 2;
            }
            words.push_back(static_cast<std::uint32_t>(std::stoul(t, nullptr, 16)));
            if (words.size() > (1u << 20)) { std::fprintf(stderr, "kfd_dispatch: kernel longer than 2^20 words\n"); return 2; }
        }
        if (words.empty() || words.back() != 0xBFB00000u) { std::fprintf(stderr, "kfd_dispatch: kernel must end in s_endpgm\n"); return 2; }
    }

    // Vectors, mapped onto the fma kernel.
    std::vector<Row> rows;
    {
        std::istringstream in(slurp(argv[2]));
        std::string line;
        // Every field is validated before conversion: exactly five tokens, and
        // the four operands/reference are 8-digit hex (no partial tokens, no
        // values wider than 32 bits), so the output never normalizes bad input.
        auto hex8 = [](const std::string& s, std::uint32_t& v) {
            if (s.size() != 8 || s.find_first_not_of("0123456789abcdefABCDEF") != std::string::npos) return false;
            v = static_cast<std::uint32_t>(std::stoul(s, nullptr, 16));
            return true;
        };
        while (std::getline(in, line)) {
            std::istringstream ls(line);
            Row r;
            std::string sa, sb, sc, sref, extra;
            std::uint32_t ref = 0;
            if (!(ls >> r.op >> sa >> sb >> sc >> sref) || (ls >> extra) || !hex8(sa, r.a) || !hex8(sb, r.b) ||
                !hex8(sc, r.c) || !hex8(sref, ref)) {
                std::fprintf(stderr, "kfd_dispatch: bad vector line %zu '%s'\n", rows.size() + 1, line.c_str());
                return 2;
            }
            if (r.op == "fma") { r.ka = r.a; r.kb = r.b; r.kc = r.c; }
            else if (r.op == "mul") { r.ka = r.a; r.kb = r.b; r.kc = 0x80000000u; }
            else if (r.op == "add") { r.ka = r.a; r.kb = 0x3F800000u; r.kc = r.b; }
            else if (r.op == "sub") { r.ka = r.a; r.kb = 0x3F800000u; r.kc = r.b ^ 0x80000000u; }
            else { std::fprintf(stderr, "kfd_dispatch: op '%s' not mappable onto fma\n", r.op.c_str()); return 2; }
            rows.push_back(r);
        }
    }
    if (rows.empty()) { std::fprintf(stderr, "kfd_dispatch: no vector rows\n"); return 2; }
    const std::uint32_t wg = 256;
    const std::uint64_t n = rows.size();
    const std::uint64_t dispatches = (n + wg - 1) / wg;
    const std::uint64_t padded = dispatches * wg;

    // Topology: the gfx1201 node.
    std::string node;
    for (int i = 0; i < 64 && node.empty(); ++i) {
        std::string p = "/sys/class/kfd/kfd/topology/nodes/" + std::to_string(i);
        if (access((p + "/properties").c_str(), R_OK) != 0) continue;
        std::ifstream pf(p + "/properties");
        std::string k; long v; bool hit = false;
        while (pf >> k >> v) if (k == "gfx_target_version" && v == 120001) hit = true;
        if (hit) node = p;
    }
    if (node.empty()) { std::fprintf(stderr, "kfd_dispatch: no gfx1201 node visible in KFD topology\n"); return 3; }
    Device d;
    d.gpu_id = static_cast<std::uint32_t>(std::stoul(slurp(node + "/gpu_id")));
    const long render_minor = prop(node, "drm_render_minor");
    const std::uint64_t cwsr_size = static_cast<std::uint64_t>(prop(node, "cwsr_size"));
    const std::uint64_t ctl_stack = static_cast<std::uint64_t>(prop(node, "ctl_stack_size"));
    const long simd = prop(node, "simd_count"), simd_per_cu = prop(node, "simd_per_cu");
    // kfd_queue_ctx_save_restore_size(): wave_num = cu * 32 on gfx >= 10.1;
    // debug_memory_size = ALIGN(wave_num * 32, 64).
    std::uint64_t debug_mem = align_up(static_cast<std::uint64_t>(simd / simd_per_cu) * 32u * 32u, 64);
    if (const char* e = std::getenv("KFD_DEBUG_MEM")) debug_mem = std::strtoull(e, nullptr, 0);
    // The node's eop_buffer_size is not in sysfs; on this gfx1201 / KFD 1.22
    // CREATE_QUEUE accepted 4096 and refused 2048 (measured 2026-12-02).
    std::uint64_t eop_size = 4096;
    if (const char* e = std::getenv("KFD_EOP_SIZE")) eop_size = std::strtoull(e, nullptr, 0);

    d.kfd = open("/dev/kfd", O_RDWR | O_CLOEXEC);
    if (d.kfd < 0) die("open /dev/kfd");
    kfd::GetVersion ver{};
    if (ioctl(d.kfd, kfd::kGetVersion, &ver) != 0) die("AMDKFD_IOC_GET_VERSION");
    const std::string drm_path = "/dev/dri/renderD" + std::to_string(render_minor);
    d.drm = open(drm_path.c_str(), O_RDWR | O_CLOEXEC);
    if (d.drm < 0) die("open render node");
    kfd::AcquireVm av{static_cast<std::uint32_t>(d.drm), d.gpu_id};
    if (ioctl(d.kfd, kfd::kAcquireVm, &av) != 0) die("AMDKFD_IOC_ACQUIRE_VM");
    // SET_MEMORY_POLICY and RUNTIME_ENABLE, as ROCr issues them. Measured on
    // gfx1201 / KFD 1.22: with neither call, the first process of a fresh srun
    // step never started its queue (3 of 3), later processes did (9 of 9);
    // with either call, no failure was seen. Unexplained; the env switches
    // reproduce it.
    if (!std::getenv("KFD_NO_POLICY")) {
        // Default policy non-coherent, the whole user range as a coherent alternate aperture.
        kfd::MemoryPolicy mp{0x200000ull, 0x7FFFFFE00000ull, d.gpu_id, 1, 0, 0};
        if (ioctl(d.kfd, kfd::kSetMemoryPolicy, &mp) != 0) die("AMDKFD_IOC_SET_MEMORY_POLICY");
    }
    if (!std::getenv("KFD_NO_RUNTIME")) {
        kfd::RuntimeEnable re{0, 1, 0};  // KFD_RUNTIME_ENABLE_MODE_ENABLE_MASK
        if (ioctl(d.kfd, kfd::kRuntimeEnable, &re) != 0) die("AMDKFD_IOC_RUNTIME_ENABLE");
    }

    std::printf("# kfd ioctl %u.%u, header-checked %d, node %s, gpu_id %u, %s\n", ver.major, ver.minor,
                KFD_HEADER_CHECKED, node.c_str(), d.gpu_id, drm_path.c_str());
    std::printf("# cwsr %llu ctl_stack %llu debug_mem %llu\n", static_cast<unsigned long long>(cwsr_size),
                static_cast<unsigned long long>(ctl_stack), static_cast<unsigned long long>(debug_mem));

    const std::uint32_t host = kfd::kMemGtt | kfd::kMemWritable | kfd::kMemNoSubstitute | kfd::kMemCoherent | kfd::kMemUncached;

    // Code object: descriptor at +0, code at +256.
    // Sized from the parsed kernel, so any accepted word count fits after +256.
    Bo code = alloc(d, 256 + words.size() * 4, host | kfd::kMemExecutable, true);
    {
        KernelDescriptor kd{};
        kd.kernarg_size = 32;
        kd.kernel_code_entry_byte_offset = 256;
        // RSRC1: VGPR granule 0 (4 VGPRs, wave32 granule 8), SGPR field 0 (gfx10+),
        // RNE for f32 and f16/f64, FLOAT_DENORM_MODE_32 per mode, 16/64 no flush,
        // WGP_MODE, MEM_ORDERED, FWD_PROGRESS.
        kd.compute_pgm_rsrc1 = (denorm32 << 16) | (3u << 18) | (1u << 29) | (1u << 30) | (1u << 31);
        // RSRC2: USER_SGPR_COUNT = 2 (kernarg pointer in s[0:1]), workgroup id X enabled,
        // VGPR workitem id X only (packed into v0 on gfx11+; y = z = 0 here).
        kd.compute_pgm_rsrc2 = (2u << 1) | (1u << 7);
        kd.compute_pgm_rsrc3 = 0;
        // kernel_code_properties: ENABLE_SGPR_KERNARG_SEGMENT_PTR | ENABLE_WAVEFRONT_SIZE32.
        kd.kernel_code_properties = (1u << 3) | (1u << 10);
        std::memcpy(code.cpu, &kd, sizeof kd);
        std::memcpy(static_cast<char*>(code.cpu) + 256, words.data(), words.size() * 4);
    }

    // Data buffers.
    Bo ba = alloc(d, padded * 4, host, true), bb = alloc(d, padded * 4, host, true);
    Bo bc = alloc(d, padded * 4, host, true), bo = alloc(d, padded * 4, host, true);
    auto* pa = static_cast<std::uint32_t*>(ba.cpu);
    auto* pb = static_cast<std::uint32_t*>(bb.cpu);
    auto* pc = static_cast<std::uint32_t*>(bc.cpu);
    auto* po = static_cast<std::uint32_t*>(bo.cpu);
    for (std::uint64_t i = 0; i < n; ++i) { pa[i] = rows[i].ka; pb[i] = rows[i].kb; pc[i] = rows[i].kc; }
    for (std::uint64_t i = 0; i < padded; ++i) po[i] = 0xDEADBEEFu;

    // Kernel arguments: four pointers per dispatch, 64-byte stride.
    Bo karg = alloc(d, dispatches * 64, host, true);
    for (std::uint64_t k = 0; k < dispatches; ++k) {
        auto* p = reinterpret_cast<std::uint64_t*>(static_cast<char*>(karg.cpu) + k * 64);
        p[0] = ba.va + k * wg * 4;
        p[1] = bb.va + k * wg * 4;
        p[2] = bc.va + k * wg * 4;
        p[3] = bo.va + k * wg * 4;
    }

    // Queue: ring, read/write pointers (one page), EOP buffer, CWSR area.
    const std::uint32_t slots = 1024;
    // The ring must be mapped EXECUTABLE: without it the CP never fetched a
    // packet, on AQL or PM4 queues (bisected 2026-12-02 against ROCr's flags).
    Bo ring = alloc(d, slots * 64, host | kfd::kMemExecutable, true);
    for (std::uint32_t i = 0; i < slots; ++i) static_cast<DispatchPacket*>(ring.cpu)[i].header = 1;  // INVALID
    // amd_queue_t, laid out as ROCr's amd_hsa_queue.h: the read/write pointers
    // live inside one at their ABI offsets, with the fields ROCr sets that do not
    // need scratch. Which of them the CP firmware reads is NOT ESTABLISHED.
    Bo ptrs = alloc(d, 4096, host, true);
    auto* aq = static_cast<char*>(ptrs.cpu);
    auto put32 = [&](std::size_t off, std::uint32_t v) { std::memcpy(aq + off, &v, 4); };
    auto put64 = [&](std::size_t off, std::uint64_t v) { std::memcpy(aq + off, &v, 8); };
    put32(0, 0);                       // hsa_queue.type = MULTIPLE
    put32(4, 1);                       // hsa_queue.features = KERNEL_DISPATCH
    put64(8, ring.va);                 // hsa_queue.base_address
    put32(24, slots);                  // hsa_queue.size (packets)
    put32(72, static_cast<std::uint32_t>(simd / simd_per_cu - 1));                     // max_cu_id
    put32(76, static_cast<std::uint32_t>(prop(node, "max_waves_per_simd") * simd_per_cu - 1));  // max_wave_id
    put32(136, 128);                   // read_dispatch_id_field_base_byte_offset
    put32(180, 1u << 1);               // queue_properties = IS_PTR64
    auto* wptr = reinterpret_cast<std::uint64_t*>(aq + 56);    // write_dispatch_id
    auto* rptr = reinterpret_cast<std::uint64_t*>(aq + 128);   // read_dispatch_id
    // Mapped at least as large as the size advertised to CREATE_QUEUE.
    Bo eop = alloc(d, std::max<std::uint64_t>(eop_size, 4096), kfd::kMemVram | kfd::kMemWritable | kfd::kMemExecutable | kfd::kMemNoSubstitute, false);
    Bo cwsr = alloc(d, align_up(cwsr_size + debug_mem, 4096), kfd::kMemGtt | kfd::kMemWritable | kfd::kMemNoSubstitute, true);
    {
        // HsaUserContextSaveAreaHeader: the debugger fields libhsakmt fills.
        auto* h = static_cast<std::uint32_t*>(cwsr.cpu);
        h[4] = static_cast<std::uint32_t>(cwsr_size);  // DebugOffset
        h[5] = static_cast<std::uint32_t>(debug_mem);  // DebugSize
    }
    Bo sig = alloc(d, 4096, host, true);
    auto* signal = static_cast<AmdSignal*>(sig.cpu);
    signal->kind = 1;  // AMD_SIGNAL_KIND_USER


    kfd::CreateQueue q{};
    q.ring_base_address = ring.va;
    q.write_pointer_address = reinterpret_cast<std::uint64_t>(wptr);
    q.read_pointer_address = reinterpret_cast<std::uint64_t>(rptr);
    q.ring_size = slots * 64;
    q.gpu_id = d.gpu_id;
    q.queue_type = kfd::kQueueComputeAql;
    q.queue_percentage = 100;
    q.queue_priority = 7;
    q.eop_buffer_address = eop_size ? eop.va : 0;
    q.eop_buffer_size = eop_size;
    q.ctx_save_restore_address = cwsr.va;
    q.ctx_save_restore_size = static_cast<std::uint32_t>(cwsr_size);
    q.ctl_stack_size = static_cast<std::uint32_t>(ctl_stack);
    if (ioctl(d.kfd, kfd::kCreateQueue, &q) != 0) die("AMDKFD_IOC_CREATE_QUEUE");
    const std::uint64_t db_base = q.doorbell_offset & ~0x1FFFull;
    void* dbm = mmap(nullptr, 0x2000, PROT_READ | PROT_WRITE, MAP_SHARED, d.kfd, static_cast<off_t>(db_base));
    if (dbm == MAP_FAILED) die("mmap doorbell");
    auto* doorbell = reinterpret_cast<volatile std::uint64_t*>(static_cast<char*>(dbm) + (q.doorbell_offset & 0x1FFF));
    std::printf("# queue %u, doorbell offset 0x%llx\n", q.queue_id, static_cast<unsigned long long>(q.doorbell_offset));

    // Two complete passes over every row, each with the output pre-filled with
    // a different sentinel. Any sentinel is also a valid binary32 result
    // (0xDEADBEEF is a normal number), so a row counts as unwritten only when
    // it still holds its pass's sentinel in BOTH passes; a row whose two
    // results differ otherwise is a determinism failure. The output file is
    // the second pass.
    const std::uint32_t sentinel[2] = {0xDEADBEEFu, 0x21524110u};
    std::vector<std::uint32_t> first(n);
    std::uint64_t write_index = 0;
    double secs = 0;
    for (int pass = 0; pass < 2; ++pass) {
    for (std::uint64_t i = 0; i < padded; ++i) po[i] = sentinel[pass];
    // Submit in batches of at most slots/2 packets; one completion signal per batch.
    const auto t0 = std::chrono::steady_clock::now();
    for (std::uint64_t k0 = 0; k0 < dispatches; k0 += slots / 2) {
        const std::uint64_t kn = std::min<std::uint64_t>(slots / 2, dispatches - k0);
        __atomic_store_n(&signal->value, static_cast<std::int64_t>(kn), __ATOMIC_RELEASE);
        for (std::uint64_t k = k0; k < k0 + kn; ++k) {
            auto* p = static_cast<DispatchPacket*>(ring.cpu) + (write_index % slots);
            DispatchPacket body{};
            body.workgroup_size_x = wg; body.workgroup_size_y = 1; body.workgroup_size_z = 1;
            body.grid_size_x = wg; body.grid_size_y = 1; body.grid_size_z = 1;
            body.kernel_object = code.va;
            body.kernarg_address = karg.va + k * 64;
            body.completion_signal = sig.va;
            std::memcpy(reinterpret_cast<char*>(p) + 4, reinterpret_cast<char*>(&body) + 4, 60);
            // header: KERNEL_DISPATCH(2) | barrier | acquire SYSTEM | release SYSTEM; setup: 1 dimension.
            const std::uint32_t hs = (2u | (1u << 8) | (2u << 9) | (2u << 11)) | (1u << 16);
            __atomic_store_n(reinterpret_cast<std::uint32_t*>(p), hs, __ATOMIC_RELEASE);
            __atomic_store_n(wptr, write_index + 1, __ATOMIC_RELEASE);
            std::atomic_thread_fence(std::memory_order_seq_cst);
            *doorbell = write_index;  // AQL semantics: the id of the packet just written
            ++write_index;
        }
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
        while (__atomic_load_n(&signal->value, __ATOMIC_ACQUIRE) > 0) {
            if (std::chrono::steady_clock::now() > deadline) {
                std::fprintf(stderr, "kfd_dispatch: TIMEOUT signal=%lld rptr=%llu wptr=%llu\n",
                             static_cast<long long>(signal->value), static_cast<unsigned long long>(*rptr),
                             static_cast<unsigned long long>(*wptr));
                std::fprintf(stderr, "amd_queue:");
                for (int i = 0; i < 64; ++i) std::fprintf(stderr, " %08x", reinterpret_cast<std::uint32_t*>(aq)[i]);
                std::fprintf(stderr, "\ncwsr:");
                for (int i = 0; i < 16; ++i) std::fprintf(stderr, " %08x", static_cast<std::uint32_t*>(cwsr.cpu)[i]);
                std::fprintf(stderr, "\nring0:");
                for (int i = 0; i < 16; ++i) std::fprintf(stderr, " %08x", static_cast<std::uint32_t*>(ring.cpu)[i]);
                std::fprintf(stderr, "\n");
                kfd::DestroyQueue dq{q.queue_id, 0};
                ioctl(d.kfd, kfd::kDestroyQueue, &dq);
                return 4;
            }
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
    }
    secs += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (pass == 0) std::memcpy(first.data(), po, n * 4);
    }
    std::uint64_t untouched = 0, differ = 0;
    for (std::uint64_t i = 0; i < n; ++i) {
        if (first[i] == sentinel[0] && po[i] == sentinel[1]) ++untouched;
        else if (first[i] != po[i]) ++differ;
    }

    std::FILE* out = std::fopen(argv[4], "w");
    if (!out) die("open output");
    for (std::uint64_t i = 0; i < n; ++i)
        std::fprintf(out, "%s %08x %08x %08x %08x\n", rows[i].op.c_str(), rows[i].a, rows[i].b, rows[i].c, po[i]);
    std::fclose(out);

    kfd::DestroyQueue dq{q.queue_id, 0};
    if (ioctl(d.kfd, kfd::kDestroyQueue, &dq) != 0) die("AMDKFD_IOC_DESTROY_QUEUE");
    std::printf("# mode %s rsrc1 0x%08x rows %llu dispatches %llu x 2 passes rptr %llu wall %.3f s differ %llu sentinel-left %llu\n",
                mode.c_str(), (denorm32 << 16) | (3u << 18) | (1u << 29) | (1u << 30) | (1u << 31),
                static_cast<unsigned long long>(n), static_cast<unsigned long long>(dispatches),
                static_cast<unsigned long long>(*rptr), secs, static_cast<unsigned long long>(differ),
                static_cast<unsigned long long>(untouched));
    return 0;
}
