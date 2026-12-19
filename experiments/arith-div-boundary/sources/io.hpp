#pragma once
#include <charconv>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using Word = std::uint32_t;
struct Row { std::string op; Word x, y; };
inline Word word(const std::string& s) {
    Word w{};
    auto [end, err] = std::from_chars(s.data(), s.data()+s.size(), w, 16);
    if (s.size()!=8 || err!=std::errc{} || end!=s.data()+8)
        throw std::runtime_error("invalid hex word: " + s);
    return w;
}
inline std::vector<std::string> fields(const std::string& line) {
    std::istringstream in(line);
    std::vector<std::string> v;
    for (std::string s; in >> s;) v.push_back(s);
    return v;
}
inline std::ifstream readFile(const char* path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error(path);
    return in;
}
inline std::vector<Row> vectors() {
    auto in = readFile("vectors.txt");
    std::vector<Row> rows;
    for (std::string line; std::getline(in,line);) {
        auto f = fields(line);
        if (f.size()==3 && f[0]=="div") rows.push_back({f[0],word(f[1]),word(f[2])});
        else if (f.size()==2 && f[0]=="sqrt") rows.push_back({f[0],word(f[1]),0});
        else throw std::runtime_error("invalid vector: " + line);
    }
    if (!in.eof() || rows.empty()) throw std::runtime_error("incomplete vectors");
    return rows;
}
inline std::string hexword(Word w) {
    std::ostringstream out;
    out << std::hex << std::setfill('0') << std::setw(8) << w;
    return out.str();
}
inline std::string key(const Row& r) {
    return r.op + " " + hexword(r.x) + (r.op=="div" ? " "+hexword(r.y) : "");
}
