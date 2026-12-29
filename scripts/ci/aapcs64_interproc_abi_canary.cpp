// Strict ISO C++23 AAPCS64 interprocedural callee-saved ABI canary for Madaros
// `aarch64-linux` preview ELF64 executables (ADR-132).
//
// Maps all PT_LOAD segments of the AArch64 ELF64 binary preserving relative
// virtual offsets (for PC-relative ADRP/ADD .rodata references), flushes the
// instruction cache, and invokes `leaf_v10_dose` (9 args), `indirect_dispatch_9`
// (9 args via IrCallIndirect), and `outer_gate` (3-level call graph, 10 args
// across [fp+16]/[fp+24], f64 locals, direct + indirect calls) across 2,000
// deterministic vectors.
//
// Every call seeds distinct canaries into x19..x28 and d8..d15, records x29 (fp),
// expected return x30 (lr), and sp, and verifies zero clobber on return.

#include <array>
#include <cstdint>
#include <cstring>
#include <elf.h>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <sys/mman.h>
#include <vector>

#if !defined(__aarch64__)
#error "aapcs64_interproc_abi_canary.cpp must be compiled and run on AArch64"
#endif

struct AbiResult {
    std::int64_t x0;
    std::uint64_t x[10];      // x19..x28
    std::uint64_t fp_after;   // x29
    std::uint64_t lr_after;   // x30
    std::uint64_t sp_after;
    std::uint64_t fp_before;
    std::uint64_t lr_expect;
    std::uint64_t sp_before;
    std::uint64_t d[8];       // d8..d15 raw IEEE-754 bits
};

static constexpr std::array<std::uint64_t, 10> kXCanary = {
    0x1919191919191919ULL,
    0x2020202020202020ULL,
    0x2121212121212121ULL,
    0x2222222222222222ULL,
    0x2323232323232323ULL,
    0x2424242424242424ULL,
    0x2525252525252525ULL,
    0x2626262626262626ULL,
    0x2727272727272727ULL,
    0x2828282828282828ULL,
};

static constexpr std::array<std::uint64_t, 8> kDCanary = {
    0x4020000011111111ULL,
    0x4022000022222222ULL,
    0x4024000033333333ULL,
    0x4026000044444444ULL,
    0x4028000055555555ULL,
    0x402a000066666666ULL,
    0x402c000077777777ULL,
    0x402e000088888888ULL,
};

extern "C" void trampoline_a64_9(void* fn, const std::int64_t* args9, AbiResult* out);
extern "C" void trampoline_a64_10(void* fn, const std::int64_t* args10, AbiResult* out);

// Offsets inside AbiResult:
//   0: x0
//   8..87: x[0..9] (x19..x28)
//   88: fp_after
//   96: lr_after
//   104: sp_after
//   112: fp_before
//   120: lr_expect
//   128: sp_before
//   136..199: d[0..7] (d8..d15)
asm(
    ".text\n"
    ".align 4\n"
    ".globl trampoline_a64_9\n"
    ".type trampoline_a64_9, @function\n"
    "trampoline_a64_9:\n"
    "  stp x29, x30, [sp, #-16]!\n"
    "  mov x29, sp\n"
    "  stp x19, x20, [sp, #-16]!\n"
    "  stp x21, x22, [sp, #-16]!\n"
    "  stp x23, x24, [sp, #-16]!\n"
    "  stp x25, x26, [sp, #-16]!\n"
    "  stp x27, x28, [sp, #-16]!\n"
    "  stp d8, d9, [sp, #-16]!\n"
    "  stp d10, d11, [sp, #-16]!\n"
    "  stp d12, d13, [sp, #-16]!\n"
    "  stp d14, d15, [sp, #-16]!\n"
    "  stp x2, xzr, [sp, #-16]!\n"      // save out ptr
    "  mov x15, x0\n"                    // fn
    "  mov x16, x1\n"                    // args9
    "  mov x17, x2\n"                    // out
    "  mov x9, sp\n"
    "  sub x9, x9, #16\n"
    "  str x29, [x17, #112]\n"           // fp_before
    "  adr x10, .Lret_a64_9\n"
    "  str x10, [x17, #120]\n"           // lr_expect
    "  str x9,  [x17, #128]\n"           // sp_before (after stack-arg alloc)
    // Load canary values into x19..x28 and d8..d15 from local literal pool
    "  ldr x19, .LkX0\n"
    "  ldr x20, .LkX1\n"
    "  ldr x21, .LkX2\n"
    "  ldr x22, .LkX3\n"
    "  ldr x23, .LkX4\n"
    "  ldr x24, .LkX5\n"
    "  ldr x25, .LkX6\n"
    "  ldr x26, .LkX7\n"
    "  ldr x27, .LkX8\n"
    "  ldr x28, .LkX9\n"
    "  ldr d8,  .LkD0\n"
    "  ldr d9,  .LkD1\n"
    "  ldr d10, .LkD2\n"
    "  ldr d11, .LkD3\n"
    "  ldr d12, .LkD4\n"
    "  ldr d13, .LkD5\n"
    "  ldr d14, .LkD6\n"
    "  ldr d15, .LkD7\n"
    // Push stack arg 8 (16-byte aligned)
    "  sub sp, sp, #16\n"
    "  ldr x10, [x16, #64]\n"
    "  str x10, [sp, #0]\n"
    // Load register args x0..x7
    "  ldp x0, x1, [x16, #0]\n"
    "  ldp x2, x3, [x16, #16]\n"
    "  ldp x4, x5, [x16, #32]\n"
    "  ldp x6, x7, [x16, #48]\n"
    "  blr x15\n"
    ".Lret_a64_9:\n"
    "  mov x10, x30\n"
    "  mov x11, sp\n"
    "  add sp, sp, #16\n"
    "  ldp x17, xzr, [sp], #16\n"        // restore out ptr
    "  str x0,  [x17, #0]\n"
    "  stp x19, x20, [x17, #8]\n"
    "  stp x21, x22, [x17, #24]\n"
    "  stp x23, x24, [x17, #40]\n"
    "  stp x25, x26, [x17, #56]\n"
    "  stp x27, x28, [x17, #72]\n"
    "  str x29, [x17, #88]\n"
    "  str x10, [x17, #96]\n"
    "  str x11, [x17, #104]\n"
    "  stp d8,  d9,  [x17, #136]\n"
    "  stp d10, d11, [x17, #152]\n"
    "  stp d12, d13, [x17, #168]\n"
    "  stp d14, d15, [x17, #184]\n"
    "  ldp d14, d15, [sp], #16\n"
    "  ldp d12, d13, [sp], #16\n"
    "  ldp d10, d11, [sp], #16\n"
    "  ldp d8,  d9,  [sp], #16\n"
    "  ldp x27, x28, [sp], #16\n"
    "  ldp x25, x26, [sp], #16\n"
    "  ldp x23, x24, [sp], #16\n"
    "  ldp x21, x22, [sp], #16\n"
    "  ldp x19, x20, [sp], #16\n"
    "  ldp x29, x30, [sp], #16\n"
    "  ret\n"
    ".size trampoline_a64_9, .-trampoline_a64_9\n"

    ".align 4\n"
    ".globl trampoline_a64_10\n"
    ".type trampoline_a64_10, @function\n"
    "trampoline_a64_10:\n"
    "  stp x29, x30, [sp, #-16]!\n"
    "  mov x29, sp\n"
    "  stp x19, x20, [sp, #-16]!\n"
    "  stp x21, x22, [sp, #-16]!\n"
    "  stp x23, x24, [sp, #-16]!\n"
    "  stp x25, x26, [sp, #-16]!\n"
    "  stp x27, x28, [sp, #-16]!\n"
    "  stp d8, d9, [sp, #-16]!\n"
    "  stp d10, d11, [sp, #-16]!\n"
    "  stp d12, d13, [sp, #-16]!\n"
    "  stp d14, d15, [sp, #-16]!\n"
    "  stp x2, xzr, [sp, #-16]!\n"
    "  mov x15, x0\n"
    "  mov x16, x1\n"
    "  mov x17, x2\n"
    "  mov x9, sp\n"
    "  sub x9, x9, #16\n"
    "  str x29, [x17, #112]\n"
    "  adr x10, .Lret_a64_10\n"
    "  str x10, [x17, #120]\n"
    "  str x9,  [x17, #128]\n"
    "  ldr x19, .LkX0\n"
    "  ldr x20, .LkX1\n"
    "  ldr x21, .LkX2\n"
    "  ldr x22, .LkX3\n"
    "  ldr x23, .LkX4\n"
    "  ldr x24, .LkX5\n"
    "  ldr x25, .LkX6\n"
    "  ldr x26, .LkX7\n"
    "  ldr x27, .LkX8\n"
    "  ldr x28, .LkX9\n"
    "  ldr d8,  .LkD0\n"
    "  ldr d9,  .LkD1\n"
    "  ldr d10, .LkD2\n"
    "  ldr d11, .LkD3\n"
    "  ldr d12, .LkD4\n"
    "  ldr d13, .LkD5\n"
    "  ldr d14, .LkD6\n"
    "  ldr d15, .LkD7\n"
    "  sub sp, sp, #16\n"
    "  ldp x10, x11, [x16, #64]\n"
    "  stp x10, x11, [sp, #0]\n"
    "  ldp x0, x1, [x16, #0]\n"
    "  ldp x2, x3, [x16, #16]\n"
    "  ldp x4, x5, [x16, #32]\n"
    "  ldp x6, x7, [x16, #48]\n"
    "  blr x15\n"
    ".Lret_a64_10:\n"
    "  mov x10, x30\n"
    "  mov x11, sp\n"
    "  add sp, sp, #16\n"
    "  ldp x17, xzr, [sp], #16\n"
    "  str x0,  [x17, #0]\n"
    "  stp x19, x20, [x17, #8]\n"
    "  stp x21, x22, [x17, #24]\n"
    "  stp x23, x24, [x17, #40]\n"
    "  stp x25, x26, [x17, #56]\n"
    "  stp x27, x28, [x17, #72]\n"
    "  str x29, [x17, #88]\n"
    "  str x10, [x17, #96]\n"
    "  str x11, [x17, #104]\n"
    "  stp d8,  d9,  [x17, #136]\n"
    "  stp d10, d11, [x17, #152]\n"
    "  stp d12, d13, [x17, #168]\n"
    "  stp d14, d15, [x17, #184]\n"
    "  ldp d14, d15, [sp], #16\n"
    "  ldp d12, d13, [sp], #16\n"
    "  ldp d10, d11, [sp], #16\n"
    "  ldp d8,  d9,  [sp], #16\n"
    "  ldp x27, x28, [sp], #16\n"
    "  ldp x25, x26, [sp], #16\n"
    "  ldp x23, x24, [sp], #16\n"
    "  ldp x21, x22, [sp], #16\n"
    "  ldp x19, x20, [sp], #16\n"
    "  ldp x29, x30, [sp], #16\n"
    "  ret\n"
    ".size trampoline_a64_10, .-trampoline_a64_10\n"
    ".align 3\n"
    ".LkX0: .quad 0x1919191919191919\n"
    ".LkX1: .quad 0x2020202020202020\n"
    ".LkX2: .quad 0x2121212121212121\n"
    ".LkX3: .quad 0x2222222222222222\n"
    ".LkX4: .quad 0x2323232323232323\n"
    ".LkX5: .quad 0x2424242424242424\n"
    ".LkX6: .quad 0x2525252525252525\n"
    ".LkX7: .quad 0x2626262626262626\n"
    ".LkX8: .quad 0x2727272727272727\n"
    ".LkX9: .quad 0x2828282828282828\n"
    ".LkD0: .quad 0x4020000011111111\n"
    ".LkD1: .quad 0x4022000022222222\n"
    ".LkD2: .quad 0x4024000033333333\n"
    ".LkD3: .quad 0x4026000044444444\n"
    ".LkD4: .quad 0x4028000055555555\n"
    ".LkD5: .quad 0x402a000066666666\n"
    ".LkD6: .quad 0x402c000077777777\n"
    ".LkD7: .quad 0x402e000088888888\n"
);

static std::int64_t ref_leaf_v10_dose(
    std::int64_t d95_lo, std::int64_t d95_hi,
    std::int64_t oar_lo, std::int64_t oar_hi,
    std::int64_t v10_lo, std::int64_t v10_hi,
    std::int64_t total_voxels, std::int64_t tmr, std::int64_t custody_ok
) {
    if (tmr < 0 || tmr > 1 || custody_ok != 1) return 3;
    if (total_voxels < 1 || total_voxels > 65535) return 3;
    if (d95_lo < -1000000000 || d95_lo > 1000000000) return 3;
    if (d95_hi < -1000000000 || d95_hi > 1000000000) return 3;
    if (oar_lo < -1000000000 || oar_lo > 1000000000) return 3;
    if (oar_hi < -1000000000 || oar_hi > 1000000000) return 3;
    if (d95_lo > d95_hi || oar_lo > oar_hi) return 3;
    if (v10_lo < 0 || v10_lo > v10_hi || v10_hi > total_voxels) return 3;
    if (d95_hi < 18000 || oar_lo > 12000) return 1;
    const std::int64_t max_v10_scaled = total_voxels * 15;
    if (v10_lo * 100 > max_v10_scaled) return 1;
    if (d95_lo < 18000 || oar_hi > 12000) return 2;
    if (v10_hi * 100 > max_v10_scaled || tmr == 0) return 2;
    return 0;
}

static bool check_canaries(const AbiResult& r, const char* label, std::size_t vec) {
    for (std::size_t i = 0; i < kXCanary.size(); ++i) {
        if (r.x[i] != kXCanary[i]) {
            std::cerr << "CLOBBER " << label << " vec=" << vec << " x" << (19 + i)
                      << " got=0x" << std::hex << r.x[i] << " expect=0x" << kXCanary[i]
                      << std::dec << "\n";
            return false;
        }
    }
    for (std::size_t i = 0; i < kDCanary.size(); ++i) {
        if (r.d[i] != kDCanary[i]) {
            std::cerr << "CLOBBER " << label << " vec=" << vec << " d" << (8 + i)
                      << " got=0x" << std::hex << r.d[i] << " expect=0x" << kDCanary[i]
                      << std::dec << "\n";
            return false;
        }
    }
    if (r.fp_after != r.fp_before) {
        std::cerr << "CLOBBER " << label << " vec=" << vec << " x29(fp)\n";
        return false;
    }
    if (r.lr_after != r.lr_expect) {
        std::cerr << "CLOBBER " << label << " vec=" << vec << " x30(lr)\n";
        return false;
    }
    if (r.sp_after != r.sp_before) {
        std::cerr << "CLOBBER " << label << " vec=" << vec << " sp\n";
        return false;
    }
    return true;
}

static std::vector<std::uint8_t> read_file(const char* path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        throw std::runtime_error(std::string("failed to open ") + path);
    }
    const auto sz = static_cast<std::size_t>(ifs.tellg());
    ifs.seekg(0);
    std::vector<std::uint8_t> buf(sz);
    ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(sz));
    return buf;
}

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "usage: " << argv[0] << " <aarch64-elf>\n";
        return 2;
    }
    const auto elf = read_file(argv[1]);
    if (elf.size() < sizeof(Elf64_Ehdr)) {
        std::cerr << "ELF too small\n";
        return 2;
    }
    Elf64_Ehdr eh{};
    std::memcpy(&eh, elf.data(), sizeof(eh));
    if (std::memcmp(eh.e_ident, ELFMAG, SELFMAG) != 0 || eh.e_machine != EM_AARCH64) {
        std::cerr << "not an AArch64 ELF64 binary (e_machine=" << eh.e_machine << ")\n";
        return 2;
    }

    // Compute spanning range across all PT_LOAD segments so PC-relative ADRP works.
    std::uint64_t min_vaddr = std::numeric_limits<std::uint64_t>::max();
    std::uint64_t max_vaddr = 0;
    for (std::uint16_t i = 0; i < eh.e_phnum; ++i) {
        Elf64_Phdr ph{};
        std::memcpy(&ph, elf.data() + eh.e_phoff + static_cast<std::size_t>(i) * eh.e_phentsize, sizeof(ph));
        if (ph.p_type != PT_LOAD) continue;
        if (ph.p_vaddr < min_vaddr) min_vaddr = ph.p_vaddr;
        const std::uint64_t end = ph.p_vaddr + ph.p_memsz;
        if (end > max_vaddr) max_vaddr = end;
    }
    if (min_vaddr >= max_vaddr) {
        std::cerr << "no valid PT_LOAD segments\n";
        return 2;
    }
    constexpr std::uint64_t kPage = 4096ULL;
    const std::uint64_t map_base_va = min_vaddr & ~(kPage - 1ULL);
    const std::size_t map_size = static_cast<std::size_t>(((max_vaddr - map_base_va) + kPage - 1ULL) & ~(kPage - 1ULL));
    void* mapped = mmap(nullptr, map_size, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mapped == MAP_FAILED) {
        std::cerr << "mmap failed\n";
        return 2;
    }
    auto* base = static_cast<std::uint8_t*>(mapped);
    for (std::uint16_t i = 0; i < eh.e_phnum; ++i) {
        Elf64_Phdr ph{};
        std::memcpy(&ph, elf.data() + eh.e_phoff + static_cast<std::size_t>(i) * eh.e_phentsize, sizeof(ph));
        if (ph.p_type != PT_LOAD || ph.p_filesz == 0) continue;
        std::memcpy(base + (ph.p_vaddr - map_base_va), elf.data() + ph.p_offset, ph.p_filesz);
    }
    __builtin___clear_cache(reinterpret_cast<char*>(base), reinterpret_cast<char*>(base + map_size));

    // Locate symbols from .symtab / .strtab
    Elf64_Shdr symtab_sh{};
    Elf64_Shdr strtab_sh{};
    bool found_symtab = false;
    for (std::uint16_t i = 0; i < eh.e_shnum; ++i) {
        Elf64_Shdr sh{};
        std::memcpy(&sh, elf.data() + eh.e_shoff + static_cast<std::size_t>(i) * eh.e_shentsize, sizeof(sh));
        if (sh.sh_type == SHT_SYMTAB) {
            symtab_sh = sh;
            std::memcpy(&strtab_sh, elf.data() + eh.e_shoff + static_cast<std::size_t>(sh.sh_link) * eh.e_shentsize, sizeof(strtab_sh));
            found_symtab = true;
            break;
        }
    }
    if (!found_symtab) {
        std::cerr << "missing SHT_SYMTAB\n";
        return 2;
    }
    auto find_sym = [&](const std::string& target) -> void* {
        const std::size_t n = symtab_sh.sh_size / sizeof(Elf64_Sym);
        for (std::size_t i = 0; i < n; ++i) {
            Elf64_Sym sym{};
            std::memcpy(&sym, elf.data() + symtab_sh.sh_offset + i * sizeof(Elf64_Sym), sizeof(sym));
            const char* nm = reinterpret_cast<const char*>(elf.data() + strtab_sh.sh_offset + sym.st_name);
            if (target == nm && sym.st_value >= map_base_va && sym.st_value < map_base_va + map_size) {
                return base + (sym.st_value - map_base_va);
            }
        }
        return nullptr;
    };

    void* fn_leaf = find_sym("leaf_v10_dose");
    void* fn_indir = find_sym("indirect_dispatch_9");
    void* fn_outer = find_sym("outer_gate");
    if (!fn_leaf || !fn_indir || !fn_outer) {
        std::cerr << "missing required symbols: leaf=" << fn_leaf
                  << " indir=" << fn_indir << " outer=" << fn_outer << "\n";
        return 2;
    }

    // Deterministic 2,000-vector xorshift64 sweep across all 3 functions.
    std::uint64_t rng = 0xA64C12E5DEADBEEFULL;
    auto next_u64 = [&]() -> std::uint64_t {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        return rng;
    };

    for (std::size_t i = 0; i < 2000; ++i) {
        std::int64_t d95_lo = 17000 + static_cast<std::int64_t>(next_u64() % 3000);
        std::int64_t d95_hi = d95_lo + static_cast<std::int64_t>(next_u64() % 800);
        std::int64_t oar_lo = 10500 + static_cast<std::int64_t>(next_u64() % 2200);
        std::int64_t oar_hi = oar_lo + static_cast<std::int64_t>(next_u64() % 900);
        std::int64_t total_voxels = 100 + static_cast<std::int64_t>(next_u64() % 1200);
        std::int64_t v10_lo = static_cast<std::int64_t>(next_u64() % static_cast<std::uint64_t>(total_voxels / 4 + 2));
        std::int64_t v10_hi = v10_lo + static_cast<std::int64_t>(next_u64() % 12);
        std::int64_t tmr = static_cast<std::int64_t>(next_u64() % 3) - 1;
        std::int64_t custody_ok = (next_u64() % 10 == 0) ? 0 : 1;
        std::int64_t bias = static_cast<std::int64_t>(next_u64() % 9);

        if (i % 25 == 0) {
            // Exercise boundary/invalid ranges too
            d95_hi = d95_lo - 5;
        }
        const std::array<std::int64_t, 10> args = {
            d95_lo, d95_hi, oar_lo, oar_hi, v10_lo, v10_hi, total_voxels, tmr, custody_ok, bias
        };
        const std::int64_t exp_leaf = ref_leaf_v10_dose(
            d95_lo, d95_hi, oar_lo, oar_hi, v10_lo, v10_hi, total_voxels, tmr, custody_ok
        );
        const std::int64_t exp_outer = exp_leaf * 10 + bias + 7;

        AbiResult r_leaf{};
        trampoline_a64_9(fn_leaf, args.data(), &r_leaf);
        if (!check_canaries(r_leaf, "leaf_v10_dose", i) || r_leaf.x0 != exp_leaf) {
            std::cerr << "FAIL leaf_v10_dose vec=" << i << " got=" << r_leaf.x0 << " expect=" << exp_leaf << "\n";
            return 1;
        }

        AbiResult r_indir{};
        trampoline_a64_9(fn_indir, args.data(), &r_indir);
        if (!check_canaries(r_indir, "indirect_dispatch_9", i) || r_indir.x0 != exp_leaf) {
            std::cerr << "FAIL indirect_dispatch_9 vec=" << i << " got=" << r_indir.x0 << " expect=" << exp_leaf << "\n";
            return 1;
        }

        AbiResult r_outer{};
        trampoline_a64_10(fn_outer, args.data(), &r_outer);
        if (!check_canaries(r_outer, "outer_gate", i) || r_outer.x0 != exp_outer) {
            std::cerr << "FAIL outer_gate vec=" << i << " got=" << r_outer.x0 << " expect=" << exp_outer << "\n";
            return 1;
        }
    }

    munmap(mapped, map_size);
    std::cout << "AAPCS64_INTERPROC_CANARY_OK vectors=2000 funcs=leaf_v10_dose,indirect_dispatch_9,outer_gate regs=x19..x28,x29,x30,sp,d8..d15\n";
    return 0;
}
