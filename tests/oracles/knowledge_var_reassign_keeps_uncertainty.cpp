// Exact first-order GUM oracle for tests/run-pass/knowledge_var_reassign_keeps_uncertainty.sio.
//
// `a` is read from v while u(v) = 0.01, `b` after v is replaced by an independent
// measurement with u = 0.5, so u(a) = 0.01, u(b) = 0.5 and u(a + b) adds in
// quadrature. Reads of one value are one source: u(a - a') = 0. Build and run:
//   g++ -std=c++23 -O2 tests/oracles/knowledge_var_reassign_keeps_uncertainty.cpp -o /tmp/o && /tmp/o
#include <cmath>
#include <cstdio>

int main() {
    const double u_old = 0.01;
    const double u_new = 0.5;
    std::printf("a=%.6f\n", u_old);
    std::printf("b=%.6f\n", u_new);
    std::printf("ab=%.6f\n", std::hypot(u_old, u_new));
    std::printf("equal_eps_ab=%.6f\n", std::hypot(u_old, u_old));
    std::printf("same_source_diff=%.6f\n", std::fabs(1.0 - 1.0) * u_old);
    std::printf("scaled=%.6f\n", 10.0 * u_old);
    std::printf("certain=%.6f\n", 0.0);
    std::printf("inline_quarter=%.6f\n", 0.25);
    // y = 1 + m1 + m2 + m3 + m4, independent measurements with u = 0.1.
    std::printf("four_draws=%.6f\n", std::sqrt(4.0 * 0.1 * 0.1));
    // Variances: fully correlated sum, and a value minus itself.
    std::printf("loop_corr=%.6f\n", (0.1 + 0.2) * (0.1 + 0.2));
    std::printf("loop_cancel=%.6f\n", 0.0);
    // E2[x^2] = mu^2 + var(x) for x = sum of two draws with u = 0.2.
    std::printf("so_square=%.6f\n", 2.0 * 2.0 + 2.0 * 0.2 * 0.2);
    std::printf("so_diff=%.6f\n", 0.0);
}
