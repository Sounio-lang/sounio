#include "io.hpp"
#include <array>
#include <algorithm>
#include <map>
// Exit 0 for a complete match, 1 for data mismatches, 2 for malformed input.
int main(int argc,char** argv) try {
    if (argc!=3 || std::string(argv[1]).size()!=1) throw std::runtime_error("usage: compare A|B|C|G results.txt");
    const std::string names="ABCG";
    auto selected=names.find(argv[1]);
    if (selected==names.npos) throw std::runtime_error("unknown reference");
    auto ref=readFile("reference.txt"), actual=readFile(argv[2]), groups=readFile("classes.txt");
    using Counts=std::array<unsigned,5>; // count, mismatches A/B/C/G
    std::map<std::string,Counts> counts;
    Counts total{};
    for (const Row& r : vectors()) {
        std::string a,b,g;
        if (!std::getline(ref,a) || !std::getline(actual,b) || !std::getline(groups,g) || g.empty())
            throw std::runtime_error("short file");
        auto expected=fields(a), observed=fields(b), k=fields(key(r));
        if (expected.size()!=k.size()+4 || observed.size()!=k.size()+1 ||
            !std::equal(k.begin(),k.end(),expected.begin()) || !std::equal(k.begin(),k.end(),observed.begin()))
            throw std::runtime_error("row key or column count at " + key(r));
        ++counts[g][0]; ++total[0];
        for (int j=0;j<4;++j) {
            if (word(observed.back())!=word(expected[k.size()+j])) {
                ++counts[g][j+1]; ++total[j+1];
                if (j==int(selected) && total[j+1]<=3)
                    std::cerr << key(r) << " expected " << expected[k.size()+j] << " observed " << observed.back() << '\n';
            }
        }
    }
    for (auto* f : {&ref,&actual,&groups}) {
        std::string extra;
        if (std::getline(*f,extra) || !f->eof()) throw std::runtime_error("trailing data or read error");
    }
    counts["TOTAL"]=total;
    std::cout << "class rows mismatch_A mismatch_B mismatch_C mismatch_G\n";
    for (auto& [g,c] : counts) {
        std::cout << g;
        for (auto n : c) std::cout << ' ' << n;
        std::cout << '\n';
    }
    return total[selected+1]!=0;
} catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 2; }
