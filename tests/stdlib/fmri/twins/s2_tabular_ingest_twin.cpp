// Independent C++23 reference twin for ADR-036 Station S2 (Tabular Ingest & 10^6-row 17g Round-Trip).
// Compiled with: g++ -std=c++23 -O2 -Wall -Wextra -Werror
// Usage:
//   s2_tabular_ingest_twin <in.csv> <cpp_out.csv>
// Ingests all rows into std::vector<double>, re-emits with %.17g, and prints
// exact byte count and deterministic parity check marker.

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "usage: " << argv[0] << " <in.csv> <out.csv>\n";
        return 1;
    }
    std::ifstream in(argv[1], std::ios::binary);
    if (!in) {
        std::cerr << "cannot open input: " << argv[1] << "\n";
        return 2;
    }
    std::ofstream out(argv[2], std::ios::binary);
    if (!out) {
        std::cerr << "cannot open output: " << argv[2] << "\n";
        return 3;
    }

    std::string header;
    if (!std::getline(in, header)) {
        std::cerr << "empty input csv\n";
        return 4;
    }
    if (!header.empty() && header.back() == '\r') header.pop_back();
    out << header << '\n';

    std::size_t n_cols = 1;
    for (char ch : header) {
        if (ch == ',') ++n_cols;
    }

    std::vector<double> chunk;
    chunk.reserve(65536 * n_cols);
    std::size_t total_rows = 0;
    std::string line;
    char fmt_buf[64];

    auto flush_chunk = [&]() {
        const std::size_t rows = chunk.size() / n_cols;
        for (std::size_t r = 0; r < rows; ++r) {
            for (std::size_t c = 0; c < n_cols; ++c) {
                if (c > 0) out.put(',');
                int n = std::snprintf(fmt_buf, sizeof(fmt_buf), "%.17g", chunk[r * n_cols + c]);
                out.write(fmt_buf, n);
            }
            out.put('\n');
        }
        chunk.clear();
    };

    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        const char* p = line.c_str();
        std::size_t col = 0;
        while (*p != '\0' && col < n_cols) {
            char* endp = nullptr;
            double v = std::strtod(p, &endp);
            if (endp == p) {
                std::cerr << "parse failure at row " << total_rows << " col " << col << "\n";
                return 5;
            }
            chunk.push_back(v);
            ++col;
            if (*endp == ',') {
                p = endp + 1;
            } else {
                p = endp;
            }
        }
        if (col != n_cols) {
            std::cerr << "column count mismatch at row " << total_rows << "\n";
            return 6;
        }
        ++total_rows;
        if (chunk.size() >= 65536 * n_cols) {
            flush_chunk();
        }
    }
    if (!chunk.empty()) flush_chunk();
    out.flush();

    std::cout << "CPP_S2_ROWS=" << total_rows << "\n";
    std::cout << "CPP_S2_COLS=" << n_cols << "\n";
    std::cout << "S2_CPP23_ROUNDTRIP_DONE\n";
    return 0;
}
