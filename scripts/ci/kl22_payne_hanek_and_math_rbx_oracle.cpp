// KL-22 1280-bit Payne-Hanek tan(x) oracle (libquadmath tanq) + System V AMD64
// callee-saved rbx/r12..r15 canary across ALL native math builtins.
//
// Compiled with:
//   g++-14 -std=gnu++23 -O2 -Wall -Wextra -Werror -fPIE -pie
//     scripts/ci/kl22_payne_hanek_and_math_rbx_oracle.cpp -lquadmath
// (Uses gnu++23 because __float128 / libquadmath is a GNU extension rejected by
// -pedantic-errors; -fPIE -pie keeps 0x400000 free for MAP_FIXED_NOREPLACE.)
//
// Maps every PT_LOAD segment of a Madaros-compiled ELF64 executable at its
// fixed p_vaddr (mirroring scripts/ci/sysv_rbx_abi_canary.cpp, since Madaros
// emits stripped section headers with e_shnum == 0), scans `push rbp; mov rbp, rsp`
// prologues, locates the 15 `probe_*` wrappers (or the 9 non-libm wrappers in
// `--expect-red` mode) by matching ALL expected reference values to <1e-12 rel
// error, and verifies:
//   1. System V AMD64 callee-saved rbx/r12..r15/rbp/rsp canary across all 15
//      native math builtins (tan small/Kahan/DBL_MAX, atan, atan2, asin, acos,
//      tanh, pow, tgamma, sin, cos, exp, log, sqrt, floor, ceil).
//   2. 52,087 deterministic log-uniform + adversarial f64 values for tan(x)
//      spanning [2^50, DBL_MAX] and [-DBL_MAX, -2^50], Kahan's
//      6381956970095103 * 2^797, all +-2^k (k=50..1023), boundary around 2^50,
//      and IEEE-754 specials (+-0, +-inf, NaN) vs __float128 tanq.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <elf.h>
#include <fstream>
#include <iostream>
#include <limits>
#include <quadmath.h>
#include <string>
#include <sys/mman.h>
#include <vector>

struct AbiResult {
    std::uint64_t rax;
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

extern "C" void trampoline_math_2(
    void* fn, std::uint64_t a0, std::uint64_t a1, AbiResult* out
);

asm(
    ".text\n"
    ".globl trampoline_math_2\n"
    ".type trampoline_math_2, @function\n"
    "trampoline_math_2:\n"
    "  push %rbp\n"
    "  mov %rsp, %rbp\n"
    "  push %rbx\n"
    "  push %r12\n"
    "  push %r13\n"
    "  push %r14\n"
    "  push %r15\n"
    "  push %rcx\n"
    "  mov %rbp, 64(%rcx)\n"
    "  mov %rsp, 72(%rcx)\n"
    "  mov %rdi, %r11\n"
    "  mov %rsi, %rdi\n"
    "  mov %rdx, %rsi\n"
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
    ".size trampoline_math_2, .-trampoline_math_2\n"
);

static constexpr std::uint64_t K_RBX = 0xdeadbeefcafebabeULL;
static constexpr std::uint64_t K_R12 = 0x1212121212121212ULL;
static constexpr std::uint64_t K_R13 = 0x1313131313131313ULL;
static constexpr std::uint64_t K_R14 = 0x1414141414141414ULL;
static constexpr std::uint64_t K_R15 = 0x1515151515151515ULL;

static std::uint64_t f2b(double x) {
    std::uint64_t b = 0;
    std::memcpy(&b, &x, 8);
    return b;
}

static double b2f(std::uint64_t b) {
    double x = 0.0;
    std::memcpy(&x, &b, 8);
    return x;
}

static bool is_nan_bits(std::uint64_t b) {
    return (b & 0x7FFFFFFFFFFFFFFFULL) > 0x7FF0000000000000ULL;
}

static std::uint64_t ulp_dist(std::uint64_t a, std::uint64_t b) {
    if (a == b) return 0;
    if ((a ^ b) & 0x8000000000000000ULL) return 0xFFFFFFFFFFFFFFFFULL;
    return (a > b) ? (a - b) : (b - a);
}

static std::uint64_t xorshift64(std::uint64_t& s) {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
}

struct MappedSeg {
    void* addr;
    std::size_t len;
    int final_prot;
};

static bool abi_ok(const AbiResult& r) {
    return r.rbx == K_RBX && r.r12 == K_R12 && r.r13 == K_R13 &&
           r.r14 == K_R14 && r.r15 == K_R15 &&
           r.rbp_after == r.rbp_before && r.rsp_after == r.rsp_before;
}

struct ProbeSpec {
    const char* name;
    bool uses_libm_pre_fix;
    double a0;
    double a1;
    double expect_val;
};

// Locate the contiguous sequence of prologues whose return values match every
// entry in `subset` by verifying against the first element's `match` check.
// To avoid calling non-function prologues that might touch pointers, we only
// match against functions in the executable segment whose exact sequence starts
// with `push rbp; mov rbp, rsp; ...` AND whose probe outputs match strictly.
// For Madaros, user functions appear right after the tiny runtime preamble, so
// scanning forward from prologue 0 finds them within a few indices.
static bool match_exact_f64(double got, double want, double tol = 1e-12) {
    if (!std::isfinite(got)) return false;
    const double rel = std::fabs(got - want) / (std::fabs(want) + 1e-30);
    return rel < tol;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage: " << argv[0] << " <elf> [--expect-red]\n";
        return 2;
    }
    const bool expect_red = (argc >= 3 && std::string(argv[2]) == "--expect-red");

    std::ifstream f(argv[1], std::ios::binary | std::ios::ate);
    if (!f) {
        std::cerr << "cannot open " << argv[1] << "\n";
        return 2;
    }
    const auto fsize = static_cast<std::size_t>(f.tellg());
    f.seekg(0);
    std::vector<std::uint8_t> elf(fsize);
    if (!f.read(reinterpret_cast<char*>(elf.data()), static_cast<std::streamsize>(fsize))) {
        std::cerr << "cannot read " << argv[1] << "\n";
        return 2;
    }
    if (fsize < sizeof(Elf64_Ehdr)) return 2;
    Elf64_Ehdr eh{};
    std::memcpy(&eh, elf.data(), sizeof(eh));
    if (std::memcmp(eh.e_ident, ELFMAG, SELFMAG) != 0 || eh.e_ident[EI_CLASS] != ELFCLASS64) {
        std::cerr << "not ELF64\n";
        return 2;
    }

    bool has_pt_interp = false;
    std::uint64_t exec_vaddr = 0, data_vaddr = 0, code_off = 0, code_size = 0;
    std::vector<MappedSeg> mapped;
    static std::uint64_t fake_runtime_ctx[128] = {};
    alignas(64) static std::uint8_t fake_region_buf[65536] = {};

    for (std::uint16_t i = 0; i < eh.e_phnum; ++i) {
        Elf64_Phdr ph{};
        std::memcpy(&ph, elf.data() + eh.e_phoff + static_cast<std::size_t>(i) * eh.e_phentsize, sizeof(ph));
        if (ph.p_type == PT_INTERP) has_pt_interp = true;
        if (ph.p_type != PT_LOAD || ph.p_memsz == 0) continue;
        const std::uint64_t page_start = ph.p_vaddr & ~0xFFFULL;
        const std::uint64_t page_off = ph.p_vaddr - page_start;
        const std::size_t map_len = static_cast<std::size_t>((page_off + ph.p_memsz + 0xFFFULL) & ~0xFFFULL);
        int final_prot = 0;
        if (ph.p_flags & PF_R) final_prot |= PROT_READ;
        if (ph.p_flags & PF_W) final_prot |= PROT_WRITE;
        if (ph.p_flags & PF_X) {
            final_prot |= PROT_EXEC;
            if (code_size == 0) {
                exec_vaddr = ph.p_vaddr;
                code_off = ph.p_offset;
                code_size = ph.p_filesz;
            }
        } else if ((ph.p_flags & PF_W) && ph.p_filesz >= 8 && data_vaddr == 0) {
            data_vaddr = ph.p_vaddr;
        }
        void* seg = mmap(reinterpret_cast<void*>(page_start), map_len,
                         PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
        if (seg == MAP_FAILED) {
            std::perror("mmap MAP_FIXED_NOREPLACE");
            return 2;
        }
        if (ph.p_filesz > 0) {
            std::memcpy(static_cast<std::uint8_t*>(seg) + page_off, elf.data() + ph.p_offset, ph.p_filesz);
        }
        mapped.push_back(MappedSeg{seg, map_len, final_prot});
    }
    if (data_vaddr != 0) {
        fake_runtime_ctx[2] = reinterpret_cast<std::uint64_t>(&fake_region_buf[0]);
        auto* ctx_slot = reinterpret_cast<std::uint64_t*>(data_vaddr);
        if (*ctx_slot == 0) *ctx_slot = reinterpret_cast<std::uint64_t>(&fake_runtime_ctx[0]);
    }
    for (const auto& s : mapped) {
        if (mprotect(s.addr, s.len, s.final_prot) != 0) {
            std::perror("mprotect");
            return 2;
        }
    }

    // Collect `push rbp; mov rbp, rsp` prologues in .text order.
    std::vector<std::uint64_t> prologues;
    for (std::uint64_t i = 0; i + 4 <= code_size; ++i) {
        if (elf[code_off + i] == 0x55 &&
            elf[code_off + i + 1] == 0x48 &&
            elf[code_off + i + 2] == 0x89 &&
            elf[code_off + i + 3] == 0xe5) {
            prologues.push_back(exec_vaddr + i);
        }
    }

    const std::vector<ProbeSpec> probes = {
        {"probe_tan",    true,  1.2345, 0.0,     std::tan(1.2345)},
        {"probe_atan",   true,  1.2345, 0.0,     std::atan(1.2345)},
        {"probe_atan2",  true,  1.2345, -2.3456, std::atan2(1.2345, -2.3456)},
        {"probe_asin",   true,  0.5,    0.0,     std::asin(0.5)},
        {"probe_acos",   true,  0.5,    0.0,     std::acos(0.5)},
        {"probe_tanh",   true,  0.75,   0.0,     std::tanh(0.75)},
        {"probe_pow",    false, 2.5,    3.25,    std::pow(2.5, 3.25)},
        {"probe_tgamma", false, 5.5,    0.0,     std::tgamma(5.5)},
        {"probe_sin",    false, 1.2345, 0.0,     std::sin(1.2345)},
        {"probe_cos",    false, 1.2345, 0.0,     std::cos(1.2345)},
        {"probe_exp",    false, 2.5,    0.0,     std::exp(2.5)},
        {"probe_log",    false, 2.5,    0.0,     std::log(2.5)},
        {"probe_sqrt",   false, 2.5,    0.0,     std::sqrt(2.5)},
        {"probe_floor",  false, 2.75,   0.0,     std::floor(2.75)},
        {"probe_ceil",   false, 2.25,   0.0,     std::ceil(2.25)},
    };

    std::printf("ELF_INFO: pt_interp=%d prologues=%zu\n", has_pt_interp ? 1 : 0, prologues.size());

    // Locate each probe wrapper among the small user-wrapper prologues (0x70..0xe0 bytes)
    // by matching its exact unique reference output to <1e-12 relative error.
    // On pre-fix Madaros (PT_INTERP=1), skip any wrapper calling a libm GOT stub.
    std::vector<std::uint64_t> wrapper_prologues;
    for (std::size_t i = 0; i < prologues.size() && i < 24; ++i) {
        const std::uint64_t next_p = (i + 1 < prologues.size()) ? prologues[i + 1] : (exec_vaddr + code_size);
        const std::uint64_t span = next_p - prologues[i];
        if (span >= 0x40 && span <= 0x100) {
            wrapper_prologues.push_back(prologues[i]);
        }
    }
    std::printf("WRAPPER_PROLOGUES: count=%zu\n", wrapper_prologues.size());

    // On pre-fix Madaros (PT_INTERP=1), any libm adapter uses `ff 15` (call [rip+got])
    // or `ff 25` (jmp [rip+got]) inside itself or a callee; detect both before calling.
    auto target_uses_got = [&](std::uint64_t p) -> bool {
        const std::uint64_t off = (p - exec_vaddr) + code_off;
        for (std::size_t d = 0; d + 6 <= 0x100 && off + d + 6 <= code_off + code_size; ++d) {
            if (elf[off + d] == 0xFF && (elf[off + d + 1] == 0x15 || elf[off + d + 1] == 0x25)) return true;
            if (elf[off + d] == 0xE8) {
                std::int32_t rel = 0;
                std::memcpy(&rel, &elf[off + d + 1], 4);
                const std::int64_t tgt_off = static_cast<std::int64_t>(off + d + 5) + rel;
                if (tgt_off >= static_cast<std::int64_t>(code_off) &&
                    tgt_off + 2 <= static_cast<std::int64_t>(code_off + code_size)) {
                    for (std::size_t q = 0; q + 1 < 0x80 && static_cast<std::uint64_t>(tgt_off) + q + 1 < code_off + code_size; ++q) {
                        if (elf[tgt_off + q] == 0xFF &&
                            (elf[tgt_off + q + 1] == 0x15 || elf[tgt_off + q + 1] == 0x25)) return true;
                    }
                }
            }
        }
        return false;
    };

    std::vector<void*> matched(probes.size(), nullptr);
    for (std::size_t pi = 0; pi < probes.size(); ++pi) {
        const auto& ps = probes[pi];
        if (expect_red && has_pt_interp && ps.uses_libm_pre_fix) {
            std::printf("[SKIP-LIBM-RED] %s (dynamically linked via PT_INTERP pre-fix)\n", ps.name);
            continue;
        }
        for (std::uint64_t p : wrapper_prologues) {
            if (expect_red && has_pt_interp && target_uses_got(p)) continue;
            AbiResult r{};
            trampoline_math_2(reinterpret_cast<void*>(p), f2b(ps.a0), f2b(ps.a1), &r);
            if (match_exact_f64(b2f(r.rax), ps.expect_val)) {
                matched[pi] = reinterpret_cast<void*>(p);
                break;
            }
        }
    }

    int rbx_clobbers = 0;
    int other_clobbers = 0;
    int matched_count = 0;
    int missing_count = 0;
    for (std::size_t pi = 0; pi < probes.size(); ++pi) {
        const auto& ps = probes[pi];
        if (expect_red && has_pt_interp && ps.uses_libm_pre_fix) continue;
        if (!matched[pi]) {
            ++missing_count;
            std::printf("[MISSING]     %s\n", ps.name);
            continue;
        }
        ++matched_count;
        AbiResult r{};
        trampoline_math_2(matched[pi], f2b(ps.a0), f2b(ps.a1), &r);
        if (r.rbx != K_RBX) {
            ++rbx_clobbers;
            std::printf("[RBX-CLOBBER] %s @ %p: rbx=0x%016llx\n",
                        ps.name, matched[pi], (unsigned long long)r.rbx);
        } else {
            std::printf("[ABI-OK]      %s @ %p: got=%.17e\n",
                        ps.name, matched[pi], b2f(r.rax));
        }
        if (r.r12 != K_R12 || r.r13 != K_R13 || r.r14 != K_R14 || r.r15 != K_R15 ||
            r.rbp_after != r.rbp_before || r.rsp_after != r.rsp_before) {
            ++other_clobbers;
            std::printf("[OTHER-CLOBBER] %s\n", ps.name);
        }
    }

    if (expect_red) {
        std::printf("ABI_SUMMARY_RED: matched=%d missing=%d rbx_clobbers=%d other_clobbers=%d pt_interp=%d\n",
                    matched_count, missing_count, rbx_clobbers, other_clobbers, has_pt_interp ? 1 : 0);
        const bool is_red = (rbx_clobbers > 0) && (missing_count == 0);
        std::printf("EXPECTED_RED: %s\n", is_red ? "CONFIRMED" : "NOT_RED");
        return is_red ? 0 : 1;
    }

    if (missing_count > 0) {
        std::printf("[FAIL] missing %d probes\n", missing_count);
        return 2;
    }
    if (has_pt_interp) {
        std::printf("[FAIL] rebuilt ELF unexpectedly has PT_INTERP (libm dynlink still active!)\n");
        return 1;
    }

    void* fn_tan = matched[0];

    std::vector<double> xs;
    xs.reserve(55000);
    xs.push_back(0.0);
    xs.push_back(-0.0);
    xs.push_back(std::numeric_limits<double>::infinity());
    xs.push_back(-std::numeric_limits<double>::infinity());
    xs.push_back(std::numeric_limits<double>::quiet_NaN());
    const double p50 = std::ldexp(1.0, 50);
    for (int d = -16; d <= 16; ++d) {
        double v = p50;
        if (d < 0) for (int k = 0; k < -d; ++k) v = std::nextafter(v, 0.0);
        if (d > 0) for (int k = 0; k < d; ++k) v = std::nextafter(v, INFINITY);
        xs.push_back(v);
        xs.push_back(-v);
    }
    const double kahan = std::ldexp(6381956970095103.0, 797);
    xs.push_back(kahan);
    xs.push_back(-kahan);
    for (int d = -8; d <= 8; ++d) {
        double v = kahan;
        if (d < 0) for (int k = 0; k < -d; ++k) v = std::nextafter(v, 0.0);
        if (d > 0) for (int k = 0; k < d; ++k) v = std::nextafter(v, INFINITY);
        xs.push_back(v);
        xs.push_back(-v);
    }
    const double dbl_max = b2f(0x7FEFFFFFFFFFFFFFULL);
    for (int k = 0; k < 16; ++k) {
        double v = dbl_max;
        for (int j = 0; j < k; ++j) v = std::nextafter(v, 0.0);
        xs.push_back(v);
        xs.push_back(-v);
    }
    for (int e = 50; e <= 1023; ++e) {
        double v = std::ldexp(1.0, e);
        xs.push_back(v);
        xs.push_back(-v);
    }
    std::uint64_t rng = 0x20261229CAFEBABEULL;
    for (int i = 0; i < 50000; ++i) {
        const std::uint64_t r1 = xorshift64(rng);
        const std::uint64_t r2 = xorshift64(rng);
        const std::uint64_t exp_b = 1073ULL + (r1 % (2046ULL - 1073ULL + 1ULL));
        const std::uint64_t sign = (r1 >> 63) << 63;
        const std::uint64_t mant = r2 & 0x000FFFFFFFFFFFFFULL;
        xs.push_back(b2f(sign | (exp_b << 52) | mant));
    }

    std::uint64_t max_ulp = 0;
    double max_ulp_frac = 0.0;
    std::uint64_t hist[5] = {0, 0, 0, 0, 0};
    double worst_x = 0.0;
    std::uint64_t worst_got = 0;
    std::uint64_t worst_want = 0;
    int nan_failures = 0;
    int special_failures = 0;
    int tan_abi_failures = 0;
    std::uint64_t kahan_got = 0;
    const std::uint64_t kahan_want = f2b(static_cast<double>(tanq(static_cast<__float128>(kahan))));

    for (double x : xs) {
        const std::uint64_t xb = f2b(x);
        AbiResult r{};
        trampoline_math_2(fn_tan, xb, 0, &r);
        if (!abi_ok(r)) ++tan_abi_failures;
        const std::uint64_t got = r.rax;
        if (xb == f2b(kahan)) kahan_got = got;

        if (is_nan_bits(xb) || (xb & 0x7FFFFFFFFFFFFFFFULL) == 0x7FF0000000000000ULL) {
            if (!is_nan_bits(got)) ++special_failures;
            continue;
        }
        if ((xb & 0x7FFFFFFFFFFFFFFFULL) == 0ULL) {
            if (got != xb) ++special_failures;
            continue;
        }

        const __float128 want_q = tanq(static_cast<__float128>(x));
        const double want_d = static_cast<double>(want_q);
        const std::uint64_t want = f2b(want_d);
        if (is_nan_bits(got)) {
            ++nan_failures;
            if (nan_failures <= 3) {
                std::printf("[NAN] x=0x%016llx (%+.17e) want=0x%016llx (%+.17e)\n",
                            (unsigned long long)xb, x, (unsigned long long)want, want_d);
            }
            continue;
        }
        const std::uint64_t d = ulp_dist(got, want);
        hist[d < 4 ? d : 4]++;
        const double ulp_sz = std::fabs(std::nextafter(want_d, INFINITY) - want_d);
        const double uf = (ulp_sz > 0.0) ? static_cast<double>(fabsq(static_cast<__float128>(b2f(got)) - want_q)) / ulp_sz : 0.0;
        if (uf > max_ulp_frac) max_ulp_frac = uf;
        if (d > max_ulp) {
            max_ulp = d;
            worst_x = x;
            worst_got = got;
            worst_want = want;
        }
    }

    const std::uint64_t kahan_ulp = is_nan_bits(kahan_got) ? 0xFFFFFFFFFFFFFFFFULL : ulp_dist(kahan_got, kahan_want);
    std::printf("ABI_SUMMARY: probes=%d rbx_clobbers=%d other_clobbers=%d tan_abi_failures=%d\n",
                matched_count, rbx_clobbers, other_clobbers, tan_abi_failures);
    std::printf("TAN_SUMMARY: total=%zu max_ulp=%llu max_ulp_frac=%.4f hist=[%llu,%llu,%llu,%llu,%llu] nan_failures=%d special_failures=%d kahan_got=0x%016llx kahan_want=0x%016llx kahan_ulp=%llu\n",
                xs.size(), (unsigned long long)max_ulp, max_ulp_frac,
                (unsigned long long)hist[0], (unsigned long long)hist[1],
                (unsigned long long)hist[2], (unsigned long long)hist[3],
                (unsigned long long)hist[4],
                nan_failures, special_failures,
                (unsigned long long)kahan_got, (unsigned long long)kahan_want,
                (unsigned long long)kahan_ulp);
    if (max_ulp > 0) {
        std::printf("WORST_CASE: x=0x%016llx (%+.17e) got=0x%016llx (%+.17e) want=0x%016llx (%+.17e) ulp=%llu\n",
                    (unsigned long long)f2b(worst_x), worst_x,
                    (unsigned long long)worst_got, b2f(worst_got),
                    (unsigned long long)worst_want, b2f(worst_want),
                    (unsigned long long)max_ulp);
    }

    const bool ok = (rbx_clobbers == 0) && (other_clobbers == 0) && (tan_abi_failures == 0) &&
                    (nan_failures == 0) && (special_failures == 0) && (max_ulp <= 3) &&
                    (max_ulp_frac < 3.0) && (kahan_ulp <= 2);
    std::printf("VERDICT: %s\n", ok ? "GREEN" : "FAIL");
    return ok ? 0 : 1;
}
