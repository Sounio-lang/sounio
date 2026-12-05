// tests/oracles/sass/cubin_splice.cpp -- MEASUREMENT ONLY (C++23).
//
//   cubin_splice <carrier.cubin> <kernel> <words.txt> <out.cubin>
//
// Writes the instruction words of words.txt ("<lo> <hi>" per line, the encoder output) at the
// start of section .text.<kernel> of a carrier cubin produced by NVIDIA ptxas, fills the rest
// of the section with NOP, and writes the result. The carrier only lends the ELF container the
// CUDA driver expects (parameter bank layout, register count >= what the words use, no
// attribute that names instruction offsets other than EXIT); none of its code survives.
//
// This is how the SASS of kir0_sass.sio is put on the silicon BEFORE the Sounio ioctl runtime
// exists: the words are ours, the loader (libcuda) is NVIDIA's. It isolates encoder and
// lowering defects from runtime defects; it is not the milestone claim (no libcuda, no ptxas).
//
// Refuses (exit 1): no such section, words longer than the section, a carrier register count
// (section sh_info bits 24..31) below --min-regs (default 60), or a carrier .nv.info carrying
// EIATTR_COOP_GROUP_INSTR_OFFSETS or EIATTR_S2RCTAID_INSTR_OFFSETS (instruction offsets the
// driver could act on, which would point into our code).
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>
#include <elf.h>

static std::vector<unsigned char> slurp(const char* p) {
  std::ifstream f(p, std::ios::binary);
  return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}

int main(int argc, char** argv) {
  if (argc < 5) { std::fprintf(stderr, "usage: cubin_splice <carrier.cubin> <kernel> <words.txt> <out.cubin> [--min-regs N]\n"); return 2; }
  int min_regs = 60;
  if (argc == 7 && std::strcmp(argv[5], "--min-regs") == 0) min_regs = std::atoi(argv[6]);
  auto e = slurp(argv[1]);
  if (e.size() < sizeof(Elf64_Ehdr) || std::memcmp(e.data(), ELFMAG, SELFMAG) != 0) { std::fprintf(stderr, "not an ELF file\n"); return 1; }
  Elf64_Ehdr eh; std::memcpy(&eh, e.data(), sizeof eh);
  if (eh.e_ident[EI_CLASS] != ELFCLASS64 || eh.e_shoff + (uint64_t)eh.e_shnum * sizeof(Elf64_Shdr) > e.size()) { std::fprintf(stderr, "bad ELF64 header\n"); return 1; }
  std::vector<Elf64_Shdr> sh(eh.e_shnum);
  std::memcpy(sh.data(), e.data() + eh.e_shoff, eh.e_shnum * sizeof(Elf64_Shdr));
  const Elf64_Shdr& strs = sh[eh.e_shstrndx];
  auto name = [&](const Elf64_Shdr& s) { return std::string((const char*)e.data() + strs.sh_offset + s.sh_name); };
  std::string want = std::string(".text.") + argv[2], info = std::string(".nv.info.") + argv[2];
  int ti = -1;
  for (size_t i = 0; i < sh.size(); ++i) {
    if (name(sh[i]) == want) ti = (int)i;
    if (name(sh[i]) == info) {
      // .nv.info records: u8 format, u8 attribute, u16 size (format 0x04) then payload
      size_t off = sh[i].sh_offset, end = off + sh[i].sh_size;
      while (off + 4 <= end) {
        unsigned fmt = e[off], attr = e[off + 1];
        unsigned len = fmt == 0x04 ? (unsigned)(e[off + 2] | (e[off + 3] << 8)) : (fmt == 0x03 ? 0u : 0u);
        if (attr == 0x28 || attr == 0x1d) { std::fprintf(stderr, "carrier has instruction-offset attribute 0x%02x: refused\n", attr); return 1; }
        off += 4 + len;
      }
    }
  }
  if (ti < 0) { std::fprintf(stderr, "no section %s\n", want.c_str()); return 1; }
  unsigned regs = (unsigned)(sh[ti].sh_info >> 24);
  if ((int)regs < min_regs) { std::fprintf(stderr, "carrier allocates %u registers, need >= %d\n", regs, min_regs); return 1; }
  std::vector<uint64_t> w;
  { std::FILE* f = std::fopen(argv[3], "r"); if (!f) return 2; unsigned long long lo, hi;
    while (std::fscanf(f, "%llx %llx", &lo, &hi) == 2) { w.push_back(lo); w.push_back(hi); } std::fclose(f); }
  uint64_t bytes = w.size() * 8, cap = sh[ti].sh_size;
  if (w.empty() || bytes > cap) { std::fprintf(stderr, "words (%llu bytes) do not fit section (%llu bytes)\n", (unsigned long long)bytes, (unsigned long long)cap); return 1; }
  const uint64_t NOP_LO = 0x0000000000007918ull, NOP_HI = 0x000fc00000000000ull;
  for (uint64_t o = 0; o < cap; o += 16) {
    uint64_t lo = o < bytes ? w[o / 8] : NOP_LO, hi = o < bytes ? w[o / 8 + 1] : NOP_HI;
    std::memcpy(e.data() + sh[ti].sh_offset + o, &lo, 8);
    std::memcpy(e.data() + sh[ti].sh_offset + o + 8, &hi, 8);
  }
  std::ofstream o(argv[4], std::ios::binary);
  o.write((const char*)e.data(), (std::streamsize)e.size());
  std::fprintf(stderr, "spliced %llu instructions into %s (%llu bytes, carrier registers %u)\n",
               (unsigned long long)(bytes / 16), want.c_str(), (unsigned long long)cap, regs);
  return o ? 0 : 1;
}
