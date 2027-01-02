// Exact first-order GUM oracle for tests/run-pass/knowledge_value_reads_share_channel.sio.
//
// h = 1.78 with u(h) = 0.01 read twice is one source: u(f) = |df/dh_1 + df/dh_2| u(h).
// Two separate measurements add in quadrature. Build and run:
//   g++ -std=c++23 -O2 tests/oracles/knowledge_value_shared_source.cpp -o /tmp/o && /tmp/o
#include <cmath>
#include <cstdio>

int main() {
    const double h = 1.78;
    const double u = 0.01;
    const auto one_source = [u](double d1, double d2) { return std::fabs(d1 + d2) * u; };
    std::printf("add=%.6f\n", one_source(1.0, 1.0));
    std::printf("sub=%.6f\n", one_source(1.0, -1.0));
    std::printf("mul=%.6f\n", one_source(h, h));
    std::printf("div=%.6f\n", one_source(1.0 / h, -h / (h * h)));
    std::printf("two=%.6f\n", std::hypot(u, u));
}
