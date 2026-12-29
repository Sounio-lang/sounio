// Strict ISO C++23 System V AMD64 ABI callee-saved canary harness for Madaros
// native_v2_compile ELF64 executables.
//
// Parses ELF64 `.symtab` + `.strtab` + `.text`, copies `.text` into an
// executable mmap region, and invokes compiled Sounio functions through pure
// x86-64 System V AMD64 assembly trampolines that load distinct canary values
// into ALL callee-saved GPRs (rbx, rbp, r12, r13, r14, r15), enforce 16-byte
// stack alignment (rsp % 16 == 0 before `call`), and verify on return:
//   - rbx == 0xdeadbeefcafebabeULL
//   - r12 == 0x1212121212121212ULL
//   - r13 == 0x1313131313131313ULL
//   - r14 == 0x1414141414141414ULL
//   - r15 == 0x1515151515151515ULL
//   - rbp unchanged
//   - rsp unchanged
//   - exact return values across abi_leaf_add_cmp, abi_nested_caller, and
//     2,000 deterministic vectors for epistemic_gate_mgy.

#include <cstdint>
#include <cstring>
#include <elf.h>
#include <fstream>
#include <iostream>
#include <string>
#include <sys/mman.h>
#include <vector>

struct AbiResult {
    std::int64_t rax;
    std::uint64_t rbx;
    std::uint64_t r12;
    std::uint64_t r13;
    std::uint64_t r14;
    std::uint64_t r15;
    std::uint64_t rbp_after;
    std::uint64_t rsp_after;
    std::uint64_t rbp_before;
    std::uint64_t rsp_before;
};

extern "C" void trampoline_sysv_3(
    void* fn, std::int64_t a0, std::int64_t a1, std::int64_t a2, AbiResult* out
);
extern "C" void trampoline_sysv_4(
    void* fn, std::int64_t a0, std::int64_t a1, std::int64_t a2, std::int64_t a3, AbiResult* out
);
extern "C" void trampoline_sysv_9(
    void* fn, const std::int64_t* args9, AbiResult* out
);

// On entry to trampoline_*: rsp % 16 == 8.
// push rbp (16B) + push rbx,r12,r13,r14,r15 (40B) + push out (8B) = 64B => rsp % 16 == 0!
asm(
    ".text\n"
    ".globl trampoline_sysv_3\n"
    ".type trampoline_sysv_3, @function\n"
    "trampoline_sysv_3:\n"
    "  push %rbp\n"
    "  mov %rsp, %rbp\n"
    "  push %rbx\n"
    "  push %r12\n"
    "  push %r13\n"
    "  push %r14\n"
    "  push %r15\n"
    "  push %r8\n"             // [rbp - 48] = AbiResult* out; rsp % 16 == 0
    "  mov %rbp, 64(%r8)\n"    // out->rbp_before
    "  mov %rsp, 72(%r8)\n"    // out->rsp_before
    "  mov %rdi, %r11\n"       // fn
    "  mov %rsi, %rdi\n"       // a0
    "  mov %rdx, %rsi\n"       // a1
    "  mov %rcx, %rdx\n"       // a2
    "  movabs $0xdeadbeefcafebabe, %rbx\n"
    "  movabs $0x1212121212121212, %r12\n"
    "  movabs $0x1313131313131313, %r13\n"
    "  movabs $0x1414141414141414, %r14\n"
    "  movabs $0x1515151515151515, %r15\n"
    "  call *%r11\n"
    "  mov -48(%rbp), %r10\n"
    "  mov %rax, 0(%r10)\n"
    "  mov %rbx, 8(%r10)\n"
    "  mov %r12, 16(%r10)\n"
    "  mov %r13, 24(%r10)\n"
    "  mov %r14, 32(%r10)\n"
    "  mov %r15, 40(%r10)\n"
    "  mov %rbp, 48(%r10)\n"
    "  mov %rsp, 56(%r10)\n"
    "  pop %r10\n"
    "  pop %r15\n"
    "  pop %r14\n"
    "  pop %r13\n"
    "  pop %r12\n"
    "  pop %rbx\n"
    "  pop %rbp\n"
    "  ret\n"
    ".size trampoline_sysv_3, .-trampoline_sysv_3\n"

    ".globl trampoline_sysv_4\n"
    ".type trampoline_sysv_4, @function\n"
    "trampoline_sysv_4:\n"
    "  push %rbp\n"
    "  mov %rsp, %rbp\n"
    "  push %rbx\n"
    "  push %r12\n"
    "  push %r13\n"
    "  push %r14\n"
    "  push %r15\n"
    "  push %r9\n"             // [rbp - 48] = AbiResult* out; rsp % 16 == 0
    "  mov %rbp, 64(%r9)\n"    // out->rbp_before
    "  mov %rsp, 72(%r9)\n"    // out->rsp_before
    "  mov %rdi, %r11\n"       // fn
    "  mov %rsi, %rdi\n"       // a0
    "  mov %rdx, %rsi\n"       // a1
    "  mov %rcx, %rdx\n"       // a2
    "  mov %r8,  %rcx\n"       // a3
    "  movabs $0xdeadbeefcafebabe, %rbx\n"
    "  movabs $0x1212121212121212, %r12\n"
    "  movabs $0x1313131313131313, %r13\n"
    "  movabs $0x1414141414141414, %r14\n"
    "  movabs $0x1515151515151515, %r15\n"
    "  call *%r11\n"
    "  mov -48(%rbp), %r10\n"
    "  mov %rax, 0(%r10)\n"
    "  mov %rbx, 8(%r10)\n"
    "  mov %r12, 16(%r10)\n"
    "  mov %r13, 24(%r10)\n"
    "  mov %r14, 32(%r10)\n"
    "  mov %r15, 40(%r10)\n"
    "  mov %rbp, 48(%r10)\n"
    "  mov %rsp, 56(%r10)\n"
    "  pop %r10\n"
    "  pop %r15\n"
    "  pop %r14\n"
    "  pop %r13\n"
    "  pop %r12\n"
    "  pop %rbx\n"
    "  pop %rbp\n"
    "  ret\n"
    ".size trampoline_sysv_4, .-trampoline_sysv_4\n"

    ".globl trampoline_sysv_9\n"
    ".type trampoline_sysv_9, @function\n"
    "trampoline_sysv_9:\n"
    "  push %rbp\n"
    "  mov %rsp, %rbp\n"
    "  push %rbx\n"
    "  push %r12\n"
    "  push %r13\n"
    "  push %r14\n"
    "  push %r15\n"
    "  push %rdx\n"            // [rbp - 48] = AbiResult* out; rsp % 16 == 0
    "  sub $8, %rsp\n"         // pad so 3 stack args (24B) keep rsp % 16 == 0
    "  push 64(%rsi)\n"        // a8 -> [rsp+16] at callee entry ([rbp+32])
    "  push 56(%rsi)\n"        // a7 -> [rsp+8]  at callee entry ([rbp+24])
    "  push 48(%rsi)\n"        // a6 -> [rsp+0]  at callee entry ([rbp+16])
    "  mov %rbp, 64(%rdx)\n"   // out->rbp_before
    "  mov %rsp, 72(%rdx)\n"   // out->rsp_before
    "  mov %rdi, %r11\n"       // fn
    "  mov %rsi, %r10\n"       // args9
    "  mov 0(%r10),  %rdi\n"   // a0
    "  mov 8(%r10),  %rsi\n"   // a1
    "  mov 16(%r10), %rdx\n"   // a2
    "  mov 24(%r10), %rcx\n"   // a3
    "  mov 32(%r10), %r8\n"    // a4
    "  mov 40(%r10), %r9\n"    // a5
    "  movabs $0xdeadbeefcafebabe, %rbx\n"
    "  movabs $0x1212121212121212, %r12\n"
    "  movabs $0x1313131313131313, %r13\n"
    "  movabs $0x1414141414141414, %r14\n"
    "  movabs $0x1515151515151515, %r15\n"
    "  call *%r11\n"
    "  mov -48(%rbp), %r10\n"
    "  mov %rax, 0(%r10)\n"
    "  mov %rbx, 8(%r10)\n"
    "  mov %r12, 16(%r10)\n"
    "  mov %r13, 24(%r10)\n"
    "  mov %r14, 32(%r10)\n"
    "  mov %r15, 40(%r10)\n"
    "  mov %rbp, 48(%r10)\n"
    "  mov %rsp, 56(%r10)\n"
    "  add $32, %rsp\n"
    "  pop %r10\n"
    "  pop %r15\n"
    "  pop %r14\n"
    "  pop %r13\n"
    "  pop %r12\n"
    "  pop %rbx\n"
    "  pop %rbp\n"
    "  ret\n"
    ".size trampoline_sysv_9, .-trampoline_sysv_9\n"
);

static constexpr std::uint64_t kCanaryRbx = 0xdeadbeefcafebabeULL;
static constexpr std::uint64_t kCanaryR12 = 0x1212121212121212ULL;
static constexpr std::uint64_t kCanaryR13 = 0x1313131313131313ULL;
static constexpr std::uint64_t kCanaryR14 = 0x1414141414141414ULL;
static constexpr std::uint64_t kCanaryR15 = 0x1515151515151515ULL;

static std::int64_t spec_gate_mgy(
    std::int64_t d95_lo, std::int64_t d95_hi,
    std::int64_t oar_lo, std::int64_t oar_hi,
    std::int64_t v10_lo, std::int64_t v10_hi,
    std::int64_t total_voxels, std::int64_t tmr, std::int64_t custody_ok
) {
    if (tmr < 0 || tmr > 1) return 3;
    if (custody_ok != 1) return 3;
    if (total_voxels < 1 || total_voxels > 65535) return 3;
    if (d95_lo < -1000000000LL || d95_lo > 1000000000LL) return 3;
    if (d95_hi < -1000000000LL || d95_hi > 1000000000LL) return 3;
    if (oar_lo < -1000000000LL || oar_lo > 1000000000LL) return 3;
    if (oar_hi < -1000000000LL || oar_hi > 1000000000LL) return 3;
    if (d95_lo > d95_hi || oar_lo > oar_hi) return 3;
    if (v10_lo < 0 || v10_lo > v10_hi || v10_hi > total_voxels) return 3;
    if (d95_hi < 18000 || oar_lo > 12000 || v10_lo * 100 > total_voxels * 15) return 1;
    if (d95_lo < 18000 || oar_hi > 12000 || v10_hi * 100 > total_voxels * 15 || tmr == 0) return 2;
    return 0;
}

static bool check_abi(const char* label, const AbiResult& r, std::int64_t expected_rax) {
    bool ok = true;
    if (r.rax != expected_rax) {
        std::cerr << "FAIL[" << label << "]: rax=" << r.rax << " expected=" << expected_rax << "\n";
        ok = false;
    }
    if (r.rbx != kCanaryRbx) {
        std::cerr << "FAIL[" << label << "]: rbx CLOBBERED got=0x" << std::hex << r.rbx
                  << " expected=0x" << kCanaryRbx << std::dec << "\n";
        ok = false;
    }
    if (r.r12 != kCanaryR12 || r.r13 != kCanaryR13 || r.r14 != kCanaryR14 || r.r15 != kCanaryR15) {
        std::cerr << "FAIL[" << label << "]: r12..r15 CLOBBERED\n";
        ok = false;
    }
    if (r.rbp_after != r.rbp_before || r.rsp_after != r.rsp_before) {
        std::cerr << "FAIL[" << label << "]: rbp/rsp delta nonzero\n";
        ok = false;
    }
    if ((r.rsp_before % 16) != 0) {
        std::cerr << "FAIL[" << label << "]: rsp_before misaligned\n";
        ok = false;
    }
    return ok;
}

static std::uint64_t splitmix64(std::uint64_t& state) {
    state += 0x9e3779b97f4a7c15ULL;
    std::uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

struct SymEntry {
    std::string name;
    std::uint64_t offset = 0;
};

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "usage: " << argv[0] << " <elf64_path>\n";
        return 2;
    }
    std::ifstream ifs(argv[1], std::ios::binary);
    if (!ifs) {
        std::cerr << "error: cannot open " << argv[1] << "\n";
        return 2;
    }
    std::vector<std::uint8_t> elf((std::istreambuf_iterator<char>(ifs)), {});
    if (elf.size() < sizeof(Elf64_Ehdr)) return 2;

    Elf64_Ehdr eh{};
    std::memcpy(&eh, elf.data(), sizeof(eh));
    if (std::memcmp(eh.e_ident, ELFMAG, SELFMAG) != 0 || eh.e_ident[EI_CLASS] != ELFCLASS64) {
        std::cerr << "error: not ELF64\n";
        return 2;
    }
    std::uint64_t exec_vaddr = 0, data_vaddr = 0, code_off = 0, code_size = 0;
    std::int64_t off_leaf = -1, off_nest = -1, off_gate = -1;

    if (eh.e_phoff + static_cast<std::uint64_t>(eh.e_phnum) * eh.e_phentsize > elf.size()) {
        std::cerr << "error: truncated program headers\n";
        return 2;
    }

    struct MappedSeg {
        void* addr;
        std::size_t len;
        int final_prot;
    };
    std::vector<MappedSeg> mapped;
    static std::uint64_t fake_runtime_ctx[128] = {};
    alignas(64) static std::uint8_t fake_region_buf[65536] = {};

    for (std::uint16_t i = 0; i < eh.e_phnum; ++i) {
        Elf64_Phdr ph{};
        std::memcpy(&ph, elf.data() + eh.e_phoff + static_cast<std::size_t>(i) * eh.e_phentsize, sizeof(ph));
        if (ph.p_type != PT_LOAD || ph.p_memsz == 0) continue;
        if (ph.p_offset + ph.p_filesz > elf.size()) {
            std::cerr << "error: truncated PT_LOAD segment\n";
            return 2;
        }
        const std::uint64_t page_start = ph.p_vaddr & ~static_cast<std::uint64_t>(4095);
        const std::uint64_t page_off = ph.p_vaddr - page_start;
        const std::size_t map_len = static_cast<std::size_t>((page_off + ph.p_memsz + 4095) & ~static_cast<std::uint64_t>(4095));
        int prot = PROT_READ | PROT_WRITE;
        int final_prot = 0;
        if (ph.p_flags & PF_R) final_prot |= PROT_READ;
        if (ph.p_flags & PF_W) final_prot |= PROT_WRITE;
        if (ph.p_flags & PF_X) {
            final_prot |= PROT_EXEC;
            exec_vaddr = ph.p_vaddr;
            code_off = ph.p_offset;
            code_size = ph.p_filesz;
        } else if ((ph.p_flags & PF_W) && ph.p_filesz >= 8 && data_vaddr == 0) {
            data_vaddr = ph.p_vaddr;
        }
        void* seg = mmap(reinterpret_cast<void*>(page_start), map_len, prot,
                         MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
        if (seg == MAP_FAILED) {
            std::cerr << "error: mmap PT_LOAD at 0x" << std::hex << page_start << std::dec << " failed\n";
            return 2;
        }
        std::memcpy(static_cast<std::uint8_t*>(seg) + page_off, elf.data() + ph.p_offset, ph.p_filesz);
        mapped.push_back(MappedSeg{seg, map_len, final_prot});
    }
    if (data_vaddr != 0) {
        // Initialize RuntimeContext* slot (done by _start in standalone execution)
        // so region/arena enter hooks (`__rgn_enter`) have a valid arena buffer.
        fake_runtime_ctx[2] = reinterpret_cast<std::uint64_t>(&fake_region_buf[0]);
        auto* ctx_slot = reinterpret_cast<std::uint64_t*>(data_vaddr);
        if (*ctx_slot == 0) {
            *ctx_slot = reinterpret_cast<std::uint64_t>(&fake_runtime_ctx[0]);
        }
    }
    if (exec_vaddr == 0 || code_size < 16) {
        std::cerr << "error: no executable PT_LOAD segment\n";
        return 2;
    }
    for (const auto& s : mapped) {
        if (mprotect(s.addr, s.len, s.final_prot) != 0) {
            std::cerr << "error: mprotect failed\n";
            return 2;
        }
    }

    // Scan `push rbp; mov rbp, rsp` (55 48 89 e5) function prologues in source order.
    std::vector<std::int64_t> prologues;
    for (std::uint64_t i = 0; i + 4 <= code_size; ++i) {
        if (elf[code_off + i] == 0x55 &&
            elf[code_off + i + 1] == 0x48 &&
            elf[code_off + i + 2] == 0x89 &&
            elf[code_off + i + 3] == 0xe5) {
            prologues.push_back(static_cast<std::int64_t>(i));
        }
    }
    if (prologues.size() != 4) {
        std::cerr << "error: expected 4 function prologues in PT_LOAD, got " << prologues.size() << "\n";
        return 2;
    }
    off_leaf = prologues[0];
    off_nest = prologues[1];
    off_gate = prologues[2];
    std::cout << "[rbx-abi-canary] exec_vaddr=0x" << std::hex << exec_vaddr
              << " size=" << std::dec << code_size
              << " prologues=0x" << std::hex << prologues[0]
              << ",0x" << prologues[1]
              << ",0x" << prologues[2]
              << ",0x" << prologues[3] << std::dec << "\n";

    auto* base = reinterpret_cast<std::uint8_t*>(exec_vaddr);
    void* fn_leaf = base + off_leaf;
    void* fn_nest = base + off_nest;
    void* fn_gate = base + off_gate;

    bool all_ok = true;
    int fails = 0;

    AbiResult rl{};
    trampoline_sysv_3(fn_leaf, 10, 20, 5, &rl);
    if (!check_abi("abi_leaf_add_cmp(10,20,5)", rl, 37)) { all_ok = false; ++fails; }

    AbiResult rn{};
    trampoline_sysv_4(fn_nest, 10, 20, 5, 40, &rn);
    if (!check_abi("abi_nested_caller(10,20,5,40)", rn, -15)) { all_ok = false; ++fails; }

    const struct { std::int64_t a[9]; std::int64_t exp; const char* lbl; } cases[] = {
        {{18500, 19000, 11000, 12000, 79, 79, 533, 1, 1}, 0, "gate_DELIVER"},
        {{18500, 19000, 11000, 12000, 80, 80, 533, 1, 1}, 1, "gate_ABORT_80_533"},
        {{17900, 18200, 11000, 12000, 79, 79, 533, 1, 1}, 2, "gate_REACQUIRE"},
        {{18500, 19000, 11000, 12000, 79, 79, 533, -1, 1}, 3, "gate_FAIL_tmr_neg1"},
    };
    for (const auto& c : cases) {
        AbiResult r{};
        trampoline_sysv_9(fn_gate, c.a, &r);
        if (!check_abi(c.lbl, r, c.exp)) { all_ok = false; ++fails; }
    }

    std::uint64_t rng = 0x2026122812345678ULL;
    std::size_t hist[4] = {0, 0, 0, 0};
    for (int i = 0; i < 2000; ++i) {
        const std::int64_t tot = static_cast<std::int64_t>((splitmix64(rng) % 600) + 1);
        const std::int64_t dlo = 17500 + static_cast<std::int64_t>(splitmix64(rng) % 2000);
        const std::int64_t dhi = dlo + static_cast<std::int64_t>(splitmix64(rng) % 500);
        const std::int64_t olo = 11000 + static_cast<std::int64_t>(splitmix64(rng) % 1500);
        const std::int64_t ohi = olo + static_cast<std::int64_t>(splitmix64(rng) % 500);
        const std::int64_t vlo = static_cast<std::int64_t>(splitmix64(rng) % static_cast<std::uint64_t>(tot + 1));
        const std::int64_t vhi = vlo + static_cast<std::int64_t>(splitmix64(rng) % static_cast<std::uint64_t>(tot - vlo + 1));
        const std::int64_t tmr = static_cast<std::int64_t>(splitmix64(rng) % 3) - 1;
        const std::int64_t cok = (splitmix64(rng) % 5 == 0) ? 0 : 1;
        const std::int64_t a[9] = {dlo, dhi, olo, ohi, vlo, vhi, tot, tmr, cok};
        const std::int64_t exp = spec_gate_mgy(dlo, dhi, olo, ohi, vlo, vhi, tot, tmr, cok);
        AbiResult r{};
        trampoline_sysv_9(fn_gate, a, &r);
        if (!check_abi("gate_rand", r, exp)) {
            all_ok = false;
            ++fails;
            if (fails >= 6) break;
        }
        if (exp >= 0 && exp <= 3) ++hist[exp];
    }

    for (const auto& s : mapped) {
        munmap(s.addr, s.len);
    }
    if (!all_ok) {
        std::cerr << "SYSV_RBX_ABI_CANARY=FAIL (failures=" << fails << ")\n";
        return 1;
    }
    std::cout << "SYSV_RBX_ABI_CANARY=PASS vectors=2000 hist="
              << hist[0] << "," << hist[1] << "," << hist[2] << "," << hist[3]
              << " rbx=0x" << std::hex << kCanaryRbx << std::dec << "\n";
    return 0;
}
