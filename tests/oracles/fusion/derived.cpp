// C++23, independent of the fusion library and of any choice of GLS weights.
// Rebuild the original errors and evaluate the returned estimator directly.
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>

int main() {
    std::int64_t seed = 12345;
    int zeros = 0;
    long double worst = 0;
    for (int trial = 0; trial < 256; ++trial) {
        long double amp[3], residual[3], value[3];
        for (int i = 0; i < 3; ++i) {
            seed = seed * 48271 % 2147483647;
            amp[i] = (seed % 7) / 4.L;
            residual[i] = (seed / 7 % 16 + 1) / 8.L;
            value[i] = (seed / 112 % 97) / 8.L;
            zeros += amp[i] == 0;
        }
        for (int kind = 0; kind < 5; ++kind) {
            long long bits[5];
            if (std::scanf(" ROW %lld %lld %lld %lld %lld", &bits[0], &bits[1],
                           &bits[2], &bits[3], &bits[4]) != 5) return 2;
            long double shared = 0, noise = 0, mean = 0, sum = 0;
            for (int i = 0; i < 3; ++i) {
                const long double w = std::bit_cast<double>(bits[i]);
                shared += w * amp[i];
                noise += w * w * residual[i];
                mean += w * value[i];
                sum += w;
            }
            const auto variance = noise + shared * shared;
            const auto error = std::abs(variance - std::bit_cast<double>(bits[4]));
            if (!(error <= 2e-13L * variance &&
                  std::abs(mean - std::bit_cast<double>(bits[3])) <= 2e-12L &&
                  (kind == 4 || std::abs(sum - 1) <= 2e-14L))) {
                std::printf("failure trial=%d kind=%d expected=%Lg got=%.17g\n",
                            trial, kind, variance, std::bit_cast<double>(bits[4]));
                return 1;
            }
            if (error / variance > worst) worst = error / variance;
        }
    }
    char extra;
    if (std::scanf(" %c", &extra) != EOF || !zeros) return 3;
    std::printf("PASS rows=1280 zero_amplitudes=%d max_relative_error=%.10Lg\n", zeros, worst);
}
