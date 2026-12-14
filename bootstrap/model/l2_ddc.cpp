// Independent ELF64 range verifier. Normalized FN_OFF records are sorted by
// (offset,index) before either implementation sees them.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <elf.h>
#include <fstream>
#include <iostream>
#include <iterator>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

static void require(bool ok) {
    if (!ok) throw std::runtime_error("invalid ELF or function map");
}

template<class T>
static T read_at(std::ifstream& input, std::uint64_t offset) {
    T value{};
    input.seekg(offset);
    require(bool(input.read(reinterpret_cast<char*>(&value), sizeof(value))));
    return value;
}

struct Function {
    std::uint64_t start, index;
    std::string name;
};

int main(int argc, char** argv) try {
    if (argc == 2) {
        std::ifstream stream(argv[1]);
        std::vector<std::string> hashes;
        std::string line;
        while (std::getline(stream, line)) {
            require(line.size() == 64 && line.find_first_not_of("0123456789abcdef") == line.npos);
            hashes.push_back(line);
        }
        require(stream.eof() && hashes.size() == 15 && hashes[0] != hashes[1]);
        return std::all_of(hashes.begin()+3, hashes.end(),
                           [&](const auto& hash) { return hash == hashes[2]; }) ? 0 : 1;
    }
    require(argc == 3);
    std::ifstream elf(argv[1], std::ios::binary | std::ios::ate);
    const auto length = elf.tellg();
    require(length >= 64);
    const auto size = static_cast<std::uint64_t>(length);
    auto h = read_at<Elf64_Ehdr>(elf, 0);
    require(std::memcmp(h.e_ident, "\177ELF\2\1", 6) == 0 && h.e_machine == EM_X86_64);
    require(h.e_phentsize >= sizeof(Elf64_Phdr) && h.e_phoff <= size &&
            std::uint64_t(h.e_phnum) * h.e_phentsize <= size - h.e_phoff);
    std::uint64_t base = 0, cut = 0, suffix = 0;
    for (unsigned i = 0; i < h.e_phnum; ++i) {
        auto p = read_at<Elf64_Phdr>(elf, h.e_phoff + i * h.e_phentsize);
        if (p.p_type != PT_LOAD || p.p_flags != (PF_R | PF_X)) continue;
        require(!base && p.p_offset <= size && p.p_filesz <= size - p.p_offset &&
                h.e_entry >= p.p_vaddr);
        auto entry = h.e_entry - p.p_vaddr;
        require(entry > 4096 && entry < p.p_filesz);
        base = p.p_offset + 4096;
        cut = entry - 4096;
        suffix = p.p_filesz - entry;
    }
    require(base != 0);
    std::ifstream map(argv[2]);
    std::size_t count;
    require(bool(map >> count) && count > 0 && count <= 65536);
    std::vector<Function> functions;
    std::set<std::uint64_t> indices;
    Function f;
    while (functions.size() < count) {
        require(bool(map >> f.start >> f.index));
        require(map.get() == '\n' && bool(std::getline(map, f.name)));
        require(f.start < cut && f.index < count && indices.insert(f.index).second);
        functions.push_back(f);
    }
    require(map.peek() == std::char_traits<char>::eof());
    for (std::size_t i = 0; i < count; ++i) {
        const auto& fn = functions[i];
        auto end = i + 1 < count ? functions[i+1].start : cut;
        require(end >= fn.start);
        std::cout << fn.index << '\t' << fn.name << '\t' << fn.start << '\t'
                  << end - fn.start << '\t' << base + fn.start << '\n';
    }
    std::cout << "bounds\t" << functions.front().start << '\t' << suffix << '\n';
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
