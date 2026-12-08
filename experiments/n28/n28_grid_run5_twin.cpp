// experiments/n28/n28_grid_run5_twin.cpp — C++23 twin of n28_grid_run5.sio (diversity rule).
// Re-implements, independently of the Sounio toolchain, the exact computation of the .sio file:
//   - xoshiro256** seeded by SplitMix64 (reference algorithm, logical shifts on uint64_t),
//   - stdlib/random/xoshiro.sio uniform(): (out >> 11) * 2^-53,
//   - stdlib normal(): Box-Muller with clamp u1 >= 1e-10 and the stdlib SERIES sqrt/ln/cos
//     (sqrt_rng, ln_rng, cos_rng, copied operation for operation), not libm,
//   - the same draw order, operation order and accumulators as the .sio file.
// Build with: g++ -std=c++23 -O2 -ffp-contract=off (no FMA contraction, SSE2 double).
// PREDICTION P5 (see the .sio header): the CELL lines printed here equal the .sio CELL lines exactly.
// This file adds EVAL lines (P1-P4) that the .sio does not print.
#include <cstdint>
#include <cstdio>
#include <cmath>
#include <cstdlib>

static uint64_t S[4];
static inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static uint64_t next_u64() {
  uint64_t r = rotl(S[1] * 5, 7) * 9, t = S[1] << 17;
  S[2] ^= S[0]; S[3] ^= S[1]; S[1] ^= S[2]; S[0] ^= S[3]; S[2] ^= t; S[3] = rotl(S[3], 45);
  return r;
}
static void seed(uint64_t s) {
  for (int i = 0; i < 4; i++) {
    s += 0x9e3779b97f4a7c15ULL; uint64_t z = s;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL; z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    S[i] = z ^ (z >> 31);
  }
}
static double sqrt_rng(double x) {
  if (x <= 0.0) return 0.0;
  double y = x; for (int i = 0; i < 20; i++) y = 0.5 * (y + x / y); return y;
}
static double ln_rng(double x) {
  if (x <= 0.0) return 0.0 - 1.0e30;
  if (x == 1.0) return 0.0;
  double m = x; int e = 0;
  while (m >= 2.0) { m = m / 2.0; e = e + 1; }
  while (m < 0.5) { m = m * 2.0; e = e - 1; }
  double t = (m - 1.0) / (m + 1.0), t2 = t * t, sum = t, term = t;
  for (int k = 1; k < 30; k++) { term = term * t2; sum = sum + term / (double)(2 * k + 1); }
  return 2.0 * sum + (double)e * 0.6931471805599453;
}
static double cos_rng(double x) {
  double a = x; const double twopi = 6.28318530717958647692;
  while (a >= twopi) a = a - twopi;
  while (a < 0.0) a = a + twopi;
  if (a > 3.14159265358979323846) a = a - twopi;
  double a2 = a * a, sum = 1.0, term = 1.0;
  for (int n = 1; n < 15; n++) { term = 0.0 - term * a2 / (double)((2 * n - 1) * 2 * n); sum = sum + term; }
  return sum;
}
static double uniform() { return (double)(int64_t)(next_u64() >> 11) * 1.1102230246251565e-16; }
static double stdnorm() {
  double u1 = uniform(); if (u1 < 1.0e-10) u1 = 1.0e-10;
  double u2 = uniform();
  double z = sqrt_rng(0.0 - 2.0 * ln_rng(u1)) * cos_rng(2.0 * 3.14159265358979323846 * u2);
  return 0.0 + 1.0 * z;
}
static long long scaled(double v) { return (long long)(int64_t)(v * 1000000000.0); }
static double mcse(double s, double s2, double rf) { double m = s / rf; return sqrt_rng((s2 / rf - m * m) / rf); }

int main(int argc, char** argv) {
  const int R = argc > 1 ? std::atoi(argv[1]) : 2000, N = 80, K = 100;
  const double lx = 0.67, rf = (double)R, nf = (double)N, kf = (double)K, kd = (double)(K - 1), zcrit = 1.959964;
  const double LY[3] = {0.35, 0.50, 0.70}, RHO[3] = {0.1, 0.2, 0.4};
  seed(202612085ULL);
  double X[80], Y[80], cx[80], cxy[80];
  int pass1 = 0, pass2 = 0, pass3 = 0;
  for (int li = 0; li < 3; li++) for (int ri = 0; ri < 3; ri++) {
    const double ly = LY[li], rho = RHO[ri];
    const double vx = (1.0 - lx) / lx, vy = (1.0 - ly) / ly, sx = sqrt_rng(vx), sy = sqrt_rng(vy), sq = sqrt_rng(1.0 - rho * rho);
    double sr = 0, sr2 = 0, s0 = 0, s02 = 0, s1 = 0, s12 = 0, s2 = 0, s22 = 0; int rej = 0;
    for (int rep = 0; rep < R; rep++) {
      for (int i = 0; i < N; i++) {
        double x = stdnorm(); double y = stdnorm(); double z1 = stdnorm();
        double z2 = rho * z1 + sq * stdnorm();
        X[i] = x + sx * z1; Y[i] = y + sy * z2;
        double a1 = 0, a2 = 0, b1 = 0, ab = 0;
        for (int k = 0; k < K; k++) {
          double u1 = stdnorm(); double u2 = rho * u1 + sq * stdnorm();
          double ex = sx * u1, ey = sy * u2;
          a1 = a1 + ex; a2 = a2 + ex * ex; b1 = b1 + ey; ab = ab + ex * ey;
        }
        double m1 = a1 / kf, n1 = b1 / kf;
        cx[i] = (a2 - kf * m1 * m1) / kd; cxy[i] = (ab - kf * m1 * n1) / kd;
      }
      double mx = 0, my = 0;
      for (int i = 0; i < N; i++) { mx = mx + X[i]; my = my + Y[i]; }
      mx = mx / nf; my = my / nf;
      double vX = 0, vY = 0, c = 0, mvx = 0, mcv = 0;
      for (int i = 0; i < N; i++) {
        double dx = X[i] - mx, dy = Y[i] - my;
        vX = vX + dx * dx; vY = vY + dy * dy; c = c + dx * dy; mvx = mvx + cx[i]; mcv = mcv + cxy[i];
      }
      vX = vX / (nf - 1.0); vY = vY / (nf - 1.0); c = c / (nf - 1.0); mvx = mvx / nf; mcv = mcv / nf;
      double r = c / sqrt_rng(vX * vY), b0 = c / vX, b1v = c / (vX - mvx), b2v = (c - mcv) / (vX - mvx);
      double at = 0.5 * ln_rng((1.0 + r) / (1.0 - r)); if (at < 0.0) at = 0.0 - at;
      if (at * sqrt_rng(nf - 3.0) > zcrit) rej = rej + 1;
      sr = sr + r; sr2 = sr2 + r * r; s0 = s0 + b0; s02 = s02 + b0 * b0;
      s1 = s1 + b1v; s12 = s12 + b1v * b1v; s2 = s2 + b2v; s22 = s22 + b2v * b2v;
    }
    std::printf("CELL %d %d r %lld r_se %lld naive %lld eivind %lld eivdep %lld eivdep_se %lld rej %d\n",
      li, ri, scaled(sr / rf), scaled(mcse(sr, sr2, rf)), scaled(s0 / rf), scaled(s1 / rf), scaled(s2 / rf),
      scaled(mcse(s2, s22, rf)), rej);
    const double mr = sr / rf, er = mcse(sr, sr2, rf), m2 = s2 / rf, e2 = mcse(s2, s22, rf), ratio = (s1 / rf) / (s0 / rf);
    const double rp = rho * std::sqrt((1 - lx) * (1 - ly)), ce = rho * std::sqrt(vx * vy), dp = -2.0 * ce * (1 + vx) / (N - 1);
    const double z1v = (mr - rp) / er, z3v = (m2 - dp) / e2;
    const bool p1 = std::fabs(z1v) <= 3.0, p2 = ratio >= 1.35 && ratio <= 1.65, p3 = std::fabs(z3v) <= 3.0;
    pass1 += p1; pass2 += p2; pass3 += p3;
    std::printf("EVAL %d %d ly=%.2f rho=%.1f P1 r=%.5f pred=%.5f z=%+.2f %s | P2 ratio=%.3f %s | P3 eivdep=%.5f pred=%.5f z=%+.2f %s | P4 FPR=%.3f\n",
      li, ri, ly, rho, mr, rp, z1v, p1 ? "held" : "FAILED", ratio, p2 ? "held" : "FAILED", m2, dp, z3v, p3 ? "held" : "FAILED", (double)rej / rf);
  }
  std::printf("EVAL_SUMMARY P1 %d/9 P2 %d/9 P3 %d/9\n", pass1, pass2, pass3);
  std::printf("N28_RUN5_DONE\n");
}
