#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace {

struct Sha256 {
    static constexpr std::array<uint32_t, 64> K = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
        0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
        0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
        0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
        0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
        0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
        0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
        0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
        0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
    };

    static inline uint32_t rotr(uint32_t x, uint32_t n) {
        return (x >> n) | (x << (32u - n));
    }

    static std::string hash_hex(const uint8_t* data, size_t len) {
        std::array<uint32_t, 8> h = {
            0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
            0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
        };
        uint64_t bit_len = static_cast<uint64_t>(len) * 8ULL;
        size_t full_blocks = len / 64;
        std::array<uint32_t, 64> w{};

        auto compress = [&](const uint8_t* blk) {
            for (size_t t = 0; t < 16; t++) {
                w[t] = (static_cast<uint32_t>(blk[t * 4]) << 24) |
                       (static_cast<uint32_t>(blk[t * 4 + 1]) << 16) |
                       (static_cast<uint32_t>(blk[t * 4 + 2]) << 8) |
                       static_cast<uint32_t>(blk[t * 4 + 3]);
            }
            for (size_t t = 16; t < 64; t++) {
                uint32_t s0 = rotr(w[t - 15], 7) ^ rotr(w[t - 15], 18) ^ (w[t - 15] >> 3);
                uint32_t s1 = rotr(w[t - 2], 17) ^ rotr(w[t - 2], 19) ^ (w[t - 2] >> 10);
                w[t] = w[t - 16] + s0 + w[t - 7] + s1;
            }
            uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
            uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
            for (size_t t = 0; t < 64; t++) {
                uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
                uint32_t ch = (e & f) ^ ((~e) & g);
                uint32_t temp1 = hh + S1 + ch + K[t] + w[t];
                uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
                uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
                uint32_t temp2 = S0 + maj;
                hh = g; g = f; f = e; e = d + temp1;
                d = c; c = b; b = a; a = temp1 + temp2;
            }
            h[0] += a; h[1] += b; h[2] += c; h[3] += d;
            h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
        };

        for (size_t b = 0; b < full_blocks; b++) {
            compress(data + b * 64);
        }

        size_t rem = len - full_blocks * 64;
        std::array<uint8_t, 128> tail{};
        for (size_t i = 0; i < rem; i++) tail[i] = data[full_blocks * 64 + i];
        tail[rem] = 0x80u;
        size_t total_tail = (rem + 1 + 8 <= 64) ? 64 : 128;
        for (int b = 0; b < 8; b++) {
            tail[total_tail - 1 - b] = static_cast<uint8_t>((bit_len >> (b * 8)) & 0xffu);
        }
        compress(tail.data());
        if (total_tail == 128) compress(tail.data() + 64);

        static constexpr char hex[] = "0123456789abcdef";
        std::string out(64, '0');
        for (int i = 0; i < 8; i++) {
            for (int nib = 0; nib < 8; nib++) {
                out[i * 8 + nib] = hex[(h[i] >> ((7 - nib) * 4)) & 0xfu];
            }
        }
        return out;
    }
};

static bool read_bytes(const std::string& path, std::vector<uint8_t>& out) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) return false;
    std::streamsize sz = ifs.tellg();
    if (sz < 0) return false;
    out.resize(static_cast<size_t>(sz));
    ifs.seekg(0, std::ios::beg);
    if (sz > 0 && !ifs.read(reinterpret_cast<char*>(out.data()), sz)) return false;
    return true;
}

static uint16_t rd16(const std::vector<uint8_t>& b, size_t off) {
    return static_cast<uint16_t>(b[off]) | (static_cast<uint16_t>(b[off + 1]) << 8);
}

static uint32_t rd32(const std::vector<uint8_t>& b, size_t off) {
    return static_cast<uint32_t>(b[off]) |
           (static_cast<uint32_t>(b[off + 1]) << 8) |
           (static_cast<uint32_t>(b[off + 2]) << 16) |
           (static_cast<uint32_t>(b[off + 3]) << 24);
}

static uint64_t rd64(const std::vector<uint8_t>& b, size_t off) {
    uint64_t v = 0;
    for (int i = 0; i < 8; i++) v |= static_cast<uint64_t>(b[off + i]) << (i * 8);
    return v;
}

struct ElfTextInfo {
    uint64_t e_entry = 0;
    uint64_t text_vaddr = 0;
    uint64_t text_file_off = 0;
    uint64_t text_filesz = 0;
    uint64_t text_end = 0;
};

static bool parse_elf_text(const std::vector<uint8_t>& elf, ElfTextInfo& info, std::string& err) {
    if (elf.size() < 64) { err = "ELF too small"; return false; }
    if (elf[0] != 0x7f || elf[1] != 'E' || elf[2] != 'L' || elf[3] != 'F') { err = "Bad ELF magic"; return false; }
    if (elf[4] != 2 || elf[5] != 1) { err = "Not ELF64 little-endian"; return false; }
    info.e_entry = rd64(elf, 24);
    uint64_t e_phoff = rd64(elf, 32);
    uint16_t e_phentsize = rd16(elf, 54);
    uint16_t e_phnum = rd16(elf, 56);
    if (e_phentsize != 56) { err = "Unexpected e_phentsize"; return false; }
    if (e_phoff + static_cast<uint64_t>(e_phnum) * 56ULL > elf.size()) { err = "Program headers out of range"; return false; }

    bool found = false;
    for (uint16_t i = 0; i < e_phnum; i++) {
        size_t ph = static_cast<size_t>(e_phoff + static_cast<uint64_t>(i) * 56ULL);
        uint32_t p_type = rd32(elf, ph + 0);
        uint32_t p_flags = rd32(elf, ph + 4);
        if (p_type == 1 && (p_flags & 1u) != 0) {
            info.text_file_off = rd64(elf, ph + 8);
            info.text_vaddr = rd64(elf, ph + 16);
            info.text_filesz = rd64(elf, ph + 32);
            info.text_end = info.text_vaddr + info.text_filesz;
            found = true;
            break;
        }
    }
    if (!found) { err = "No executable PT_LOAD segment"; return false; }
    if (info.text_file_off + info.text_filesz > elf.size()) { err = "Text segment exceeds file"; return false; }
    return true;
}

struct SymEntry {
    uint64_t vaddr = 0;
    size_t orig_idx = 0;
    std::string name;
};

static bool parse_hex_u64(const std::string& s, uint64_t& out) {
    size_t i = 0;
    if (s.size() >= 2 && s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) i = 2;
    if (i >= s.size()) return false;
    uint64_t v = 0;
    for (; i < s.size(); i++) {
        char c = s[i];
        uint64_t d = 0;
        if (c >= '0' && c <= '9') d = static_cast<uint64_t>(c - '0');
        else if (c >= 'a' && c <= 'f') d = static_cast<uint64_t>(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') d = static_cast<uint64_t>(c - 'A' + 10);
        else return false;
        v = (v << 4) | d;
    }
    out = v;
    return true;
}

static bool parse_symbol_map(const std::string& path, std::vector<SymEntry>& entries, std::string& err) {
    std::ifstream ifs(path);
    if (!ifs) { err = "Cannot open map file"; return false; }
    std::string line;
    size_t idx = 0;
    while (std::getline(ifs, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        size_t p = 0;
        while (p < line.size() && (line[p] == ' ' || line[p] == '\t')) p++;
        if (p >= line.size()) continue;
        size_t q = p;
        while (q < line.size() && line[q] != ' ' && line[q] != '\t') q++;
        uint64_t vaddr = 0;
        if (!parse_hex_u64(line.substr(p, q - p), vaddr)) { err = "Bad hex vaddr in map"; return false; }
        while (q < line.size() && (line[q] == ' ' || line[q] == '\t')) q++;
        size_t r = line.size();
        while (r > q && (line[r - 1] == ' ' || line[r - 1] == '\t')) r--;
        if (q >= r) continue;
        entries.push_back({vaddr, idx++, line.substr(q, r - q)});
    }
    std::sort(entries.begin(), entries.end(), [](const SymEntry& a, const SymEntry& b) {
        if (a.vaddr != b.vaddr) return a.vaddr < b.vaddr;
        return a.orig_idx < b.orig_idx;
    });
    return true;
}

static std::string hex_u64(uint64_t v) {
    if (v == 0) return "0x0";
    static constexpr char hex[] = "0123456789abcdef";
    std::string s;
    while (v > 0) {
        s.push_back(hex[v & 0xfu]);
        v >>= 4;
    }
    std::reverse(s.begin(), s.end());
    return "0x" + s;
}

struct SlicedFn {
    std::string name;
    uint64_t start = 0;
    uint64_t size = 0;
    std::string sha256;
};

static bool slice_binary(const std::string& elf_path, const std::string& map_path,
                         ElfTextInfo& info, uint64_t& fn_region_end,
                         std::vector<SymEntry>& raw_syms, std::vector<SlicedFn>& out,
                         std::string& err) {
    std::vector<uint8_t> elf;
    if (!read_bytes(elf_path, elf)) { err = "Cannot read ELF"; return false; }
    if (!parse_elf_text(elf, info, err)) return false;
    if (!parse_symbol_map(map_path, raw_syms, err)) return false;

    if (!raw_syms.empty() && info.e_entry >= raw_syms.back().vaddr && info.e_entry <= info.text_end) {
        fn_region_end = info.e_entry;
    } else {
        fn_region_end = info.text_end;
    }

    out.clear();
    for (size_t i = 0; i < raw_syms.size(); i++) {
        uint64_t start = raw_syms[i].vaddr;
        uint64_t next_start = (i + 1 < raw_syms.size()) ? raw_syms[i + 1].vaddr : fn_region_end;
        if (start < info.text_vaddr || next_start > info.text_end || next_start < start) {
            err = "Symbol range out of text segment";
            return false;
        }
        uint64_t sz = next_start - start;
        if (sz == 0) continue;
        size_t file_off = static_cast<size_t>(info.text_file_off + (start - info.text_vaddr));
        std::string dig = Sha256::hash_hex(elf.data() + file_off, static_cast<size_t>(sz));
        out.push_back({raw_syms[i].name, start, sz, dig});
    }
    return true;
}

static bool load_slice_table(const std::string& path, std::map<std::string, std::string>& tbl, std::string& err) {
    std::ifstream ifs(path);
    if (!ifs) { err = "Cannot open table: " + path; return false; }
    std::string line;
    while (std::getline(ifs, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        std::istringstream iss(line);
        std::string name, start_s, size_s, sha;
        if (!(iss >> name >> start_s >> size_s >> sha)) {
            err = "Malformed table line in " + path;
            return false;
        }
        tbl[name] = sha;
    }
    return true;
}

static std::string classify_seq(const std::vector<std::string>& seq) {
    size_t M = seq.size();
    bool all_same = true;
    for (size_t i = 1; i < M; i++) {
        if (seq[i] != seq[0]) { all_same = false; break; }
    }
    if (all_same) return "FIXED_AT_GEN2";

    for (size_t idx = 1; idx + 1 < M; idx++) {
        bool tail_same = true;
        for (size_t t = idx + 1; t < M; t++) {
            if (seq[t] != seq[idx]) { tail_same = false; break; }
        }
        if (tail_same) {
            return "DELAYED_FIXED_AT_GEN" + std::to_string(idx + 2);
        }
    }

    for (size_t idx = 0; idx + 2 < M; idx++) {
        for (size_t p = 2; idx + p < M; p++) {
            bool periodic = true;
            for (size_t t = idx; t + p < M; t++) {
                if (seq[t] != seq[t + p]) { periodic = false; break; }
            }
            if (periodic) {
                return "PERIODIC_P" + std::to_string(p) + "_AT_GEN" + std::to_string(idx + 2);
            }
        }
    }
    return "UNSTABILIZED_THROUGH_GEN" + std::to_string(M + 1);
}

static std::string classify_table_seq(const std::vector<std::map<std::string, std::string>>& tables) {
    size_t M = tables.size();
    auto eq_tbl = [&](size_t a, size_t b) { return tables[a] == tables[b]; };

    bool all_same = true;
    for (size_t i = 1; i < M; i++) {
        if (!eq_tbl(i, 0)) { all_same = false; break; }
    }
    if (all_same) return "FIXED_AT_GEN2";

    for (size_t idx = 1; idx + 1 < M; idx++) {
        bool tail_same = true;
        for (size_t t = idx + 1; t < M; t++) {
            if (!eq_tbl(t, idx)) { tail_same = false; break; }
        }
        if (tail_same) {
            return "DELAYED_FIXED_AT_GEN" + std::to_string(idx + 2);
        }
    }

    for (size_t idx = 0; idx + 2 < M; idx++) {
        for (size_t p = 2; idx + p < M; p++) {
            bool periodic = true;
            for (size_t t = idx; t + p < M; t++) {
                if (!eq_tbl(t, t + p)) { periodic = false; break; }
            }
            if (periodic) {
                return "PERIODIC_P" + std::to_string(p) + "_AT_GEN" + std::to_string(idx + 2);
            }
        }
    }
    return "UNSTABILIZED_THROUGH_GEN" + std::to_string(M + 1);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage: orbit_slice [slice|audit] <elf> <map> | diff <a.tbl> <b.tbl> | classify <gen2.tbl> <gen3.tbl> ...\n";
        return 2;
    }

    std::string cmd = argv[1];
    std::string err;

    if (cmd == "audit") {
        if (argc != 4) { std::cerr << "usage: orbit_slice audit <elf> <map>\n"; return 2; }
        ElfTextInfo info;
        uint64_t fn_region_end = 0;
        std::vector<SymEntry> raw_syms;
        std::vector<SlicedFn> fns;
        if (!slice_binary(argv[2], argv[3], info, fn_region_end, raw_syms, fns, err)) {
            std::cerr << "error: " << err << "\n";
            return 1;
        }
        uint64_t bss_zero = raw_syms.size() - fns.size();
        uint64_t covered = 0;
        uint64_t inter_gaps = 0;
        uint64_t overlaps = 0;
        for (size_t i = 0; i < fns.size(); i++) {
            covered += fns[i].size;
            if (i > 0) {
                uint64_t prev_end = fns[i - 1].start + fns[i - 1].size;
                if (fns[i].start < prev_end) overlaps++;
                else inter_gaps += (fns[i].start - prev_end);
            }
        }
        uint64_t leading_gap = fns.empty() ? (fn_region_end - info.text_vaddr) : (fns.front().start - info.text_vaddr);
        uint64_t trailing_gap = fns.empty() ? 0 : (fn_region_end - (fns.back().start + fns.back().size));
        uint64_t trampoline_bytes = info.text_end - fn_region_end;
        int p0 = (overlaps == 0 && leading_gap == 0 && trailing_gap == 0 && inter_gaps == 0) ? 1 : 0;
        std::cout << "text_vaddr=" << hex_u64(info.text_vaddr) << "\n"
                  << "e_entry=" << hex_u64(info.e_entry) << "\n"
                  << "text_end=" << hex_u64(info.text_end) << "\n"
                  << "fn_region_end=" << hex_u64(fn_region_end) << "\n"
                  << "map_entries=" << raw_syms.size() << "\n"
                  << "bss_zero_size_entries=" << bss_zero << "\n"
                  << "function_entries=" << fns.size() << "\n"
                  << "covered_function_bytes=" << covered << "\n"
                  << "inter_function_gap_bytes=" << inter_gaps << "\n"
                  << "leading_gap_bytes=" << leading_gap << "\n"
                  << "trailing_gap_bytes=" << trailing_gap << "\n"
                  << "overlap_count=" << overlaps << "\n"
                  << "unmapped_entry_trampoline_bytes=" << trampoline_bytes << "\n"
                  << "p0_tiles_fn_region=" << p0 << "\n";
        return 0;
    }

    if (cmd == "diff") {
        if (argc != 4) { std::cerr << "usage: orbit_slice diff <a.tbl> <b.tbl>\n"; return 2; }
        std::map<std::string, std::string> a, b;
        if (!load_slice_table(argv[2], a, err) || !load_slice_table(argv[3], b, err)) {
            std::cerr << "error: " << err << "\n";
            return 1;
        }
        std::vector<std::string> names;
        for (const auto& kv : a) names.push_back(kv.first);
        for (const auto& kv : b) if (a.find(kv.first) == a.end()) names.push_back(kv.first);
        std::sort(names.begin(), names.end());
        struct DiffRow { std::string tag, name, ha, hb; };
        std::vector<DiffRow> diffs;
        for (const auto& nm : names) {
            auto ita = a.find(nm);
            auto itb = b.find(nm);
            if (ita == a.end()) diffs.push_back({"ADDED", nm, "-", itb->second});
            else if (itb == b.end()) diffs.push_back({"REMOVED", nm, ita->second, "-"});
            else if (ita->second != itb->second) diffs.push_back({"CHANGED", nm, ita->second, itb->second});
        }
        std::cout << "fnchanged " << diffs.size() << "\n";
        for (const auto& d : diffs) {
            std::cout << d.tag << " " << d.name << " " << d.ha << " " << d.hb << "\n";
        }
        return 0;
    }

    if (cmd == "classify") {
        if (argc < 4) { std::cerr << "usage: orbit_slice classify <gen2.tbl> <gen3.tbl> ...\n"; return 2; }
        size_t M = static_cast<size_t>(argc - 2);
        std::vector<std::map<std::string, std::string>> tables(M);
        for (size_t i = 0; i < M; i++) {
            if (!load_slice_table(argv[2 + i], tables[i], err)) {
                std::cerr << "error: " << err << "\n";
                return 1;
            }
        }
        std::cout << "generations " << M << "\n";
        std::map<std::string, int> all_names_map;
        for (const auto& t : tables) {
            for (const auto& kv : t) all_names_map[kv.first] = 1;
        }
        for (size_t g = 1; g < M; g++) {
            size_t chg = 0;
            for (const auto& kv : all_names_map) {
                auto it_prev = tables[g - 1].find(kv.first);
                auto it_cur = tables[g].find(kv.first);
                std::string hp = (it_prev == tables[g - 1].end()) ? "-" : it_prev->second;
                std::string hc = (it_cur == tables[g].end()) ? "-" : it_cur->second;
                if (hp != hc) chg++;
            }
            std::cout << "fnchanged_gen" << (g + 2) << " " << chg << "\n";
        }
        std::cout << "binary_table_orbit " << classify_table_seq(tables) << "\n";
        size_t cnt_fixed2 = 0, cnt_delayed = 0, cnt_periodic = 0, cnt_unstab = 0;
        std::vector<std::pair<std::string, std::string>> per_fn;
        per_fn.reserve(all_names_map.size());
        for (const auto& kv : all_names_map) {
            std::vector<std::string> seq(M);
            for (size_t g = 0; g < M; g++) {
                auto it = tables[g].find(kv.first);
                seq[g] = (it == tables[g].end()) ? "-" : it->second;
            }
            std::string cls = classify_seq(seq);
            if (cls == "FIXED_AT_GEN2") cnt_fixed2++;
            else if (cls.rfind("DELAYED_FIXED_", 0) == 0) cnt_delayed++;
            else if (cls.rfind("PERIODIC_", 0) == 0) cnt_periodic++;
            else cnt_unstab++;
            per_fn.push_back({kv.first, cls});
        }
        std::cout << "total_functions " << per_fn.size() << "\n"
                  << "count_FIXED_AT_GEN2 " << cnt_fixed2 << "\n"
                  << "count_DELAYED_FIXED " << cnt_delayed << "\n"
                  << "count_PERIODIC " << cnt_periodic << "\n"
                  << "count_UNSTABILIZED " << cnt_unstab << "\n";
        for (const auto& p : per_fn) {
            std::cout << p.first << " " << p.second << "\n";
        }
        return 0;
    }

    std::string elf_path, map_path;
    if (cmd == "slice") {
        if (argc != 4) { std::cerr << "usage: orbit_slice slice <elf> <map>\n"; return 2; }
        elf_path = argv[2];
        map_path = argv[3];
    } else {
        if (argc != 3) { std::cerr << "usage: orbit_slice [slice] <elf> <map>\n"; return 2; }
        elf_path = argv[1];
        map_path = argv[2];
    }

    ElfTextInfo info;
    uint64_t fn_region_end = 0;
    std::vector<SymEntry> raw_syms;
    std::vector<SlicedFn> fns;
    if (!slice_binary(elf_path, map_path, info, fn_region_end, raw_syms, fns, err)) {
        std::cerr << "error: " << err << "\n";
        return 1;
    }
    for (const auto& f : fns) {
        std::cout << f.name << " " << hex_u64(f.start) << " " << f.size << " " << f.sha256 << "\n";
    }
    return 0;
}
