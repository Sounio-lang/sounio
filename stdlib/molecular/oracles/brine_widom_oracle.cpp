// stdlib/molecular/oracles/brine_widom_oracle.cpp -- independent reference for
// molecular::brine::br_widom_frame: the same GRO frame, the same insertion points
// (molecular::lj's xorshift128+, re-implemented here from its definition), every
// sum in long double. Written separately from brine.sio; shares only the model
// (Buch H2, Lorentz-Berthelot from the diagonals listed below, rc = 10 A plus the
// uniform-density tail, minimum image with round-half-away-from-zero).
// usage: brine_widom_oracle frame.gro seed nins
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static uint64_t A, B;
static void seed(int64_t s) {
  if (s <= 0) s = 987654321;
  int64_t a = (1103515245LL * s + 12345) % 2147483648LL, b = (1103515245LL * a + 12345) % 2147483648LL;
  A = (uint64_t)(a * 65536 + 314159265); B = (uint64_t)(b * 65536 + 271828182);
  for (int i = 0; i < 16; ++i) { uint64_t x = A, y = B; A = y; x ^= x << 23; x ^= (x >> 17); x ^= y ^ (y >> 26); B = x; }
}
static double uni() {
  uint64_t x = A, y = B; A = y; x ^= x << 23; x ^= (x >> 17); x ^= y ^ (y >> 26); B = x;
  return (double)((x + y) >> 11) / 9007199254740992.0;
}
static void rd(char* ln, int n, std::FILE* f) { if (!std::fgets(ln, n, f)) { std::fprintf(stderr, "FAIL: truncated frame\n"); std::exit(3); } }
static long double rnd(long double v) { return v >= 0 ? (long double)(int64_t)(v + 0.5L) : -(long double)(int64_t)(-v + 0.5L); }

int main(int argc, char** argv) {
  if (argc < 4) return 2;
  const double SIG[11] = {3.15890, 2.21737, 2.66560, 1.16290, 4.69906, 1.43970, 2.30140, 3.05000, 3.26560, 2.99498, 3.521013};
  const double EPS[11] = {0.774908, 1.472356, 0.507200, 3.651900, 0.076923, 0.435090, 1.985740, 0.455000, 0.405000, 1.862314, 0.3759596};
  const char* NM[11] = {"OW", "NA", "CA", "MG", "CL", "LI", "K", "SR", "BA", "RB", "CS"};
  std::FILE* f = std::fopen(argv[1], "r"); if (!f) return 2;
  char ln[512]; rd(ln, sizeof ln, f); rd(ln, sizeof ln, f); int na = std::atoi(ln);
  std::vector<long double> x; std::vector<int> ty;
  for (int i = 0; i < na; ++i) {
    rd(ln, sizeof ln, f); std::string s(ln), a = s.substr(10, 5);
    a.erase(0, a.find_first_not_of(' ')); a.erase(a.find_last_not_of(" \n") + 1);
    int t = -1; for (int k = 0; k < 11; ++k) if (a == NM[k]) t = k;
    if (t < 0) { if (a.rfind("HW", 0) == 0 || a.rfind("MW", 0) == 0) continue; std::fprintf(stderr, "unknown %s\n", a.c_str()); return 3; }
    // coordinates as the decimal strings, scaled exactly as the module does (10 * value)
    for (int c = 0; c < 3; ++c) x.push_back(10.0L * (long double)std::strtod(s.substr(20 + 8 * c, 8).c_str(), 0));
    ty.push_back(t);
  }
  rd(ln, sizeof ln, f); double bx = std::strtod(ln, 0); std::fclose(f);
  const long double L = 10.0L * bx, V = L * L * L, RG = 0.00831446261815324L, beta = 1.0L / (RG * 298.15L), rc = 10.0L;
  const long double rc2 = rc * rc, c3 = rc * rc * rc, c9 = c3 * c3 * c3, pi = 3.14159265358979323846L;
  long double sg[11], ep[11], ct[11] = {0};
  for (int t = 0; t < 11; ++t) { sg[t] = 0.5L * (2.96L + SIG[t]); ep[t] = std::sqrt(34.2L * RG * (long double)EPS[t]); }
  const int n = (int)ty.size(); for (int t : ty) ct[t] += 1;
  auto sp = [](int t) { return t == 0 ? 0 : (t == 4 ? 1 : 2); };
  long double trep = 0, tatt = 0, tsp[3] = {0, 0, 0};
  for (int t = 0; t < 11; ++t) if (ct[t] > 0) { long double s3 = sg[t] * sg[t] * sg[t], s6 = s3 * s3, a = 16 * pi * (ct[t] / V) * ep[t];
    trep += a * s6 * s6 / (9 * c9); tatt -= a * s6 / (3 * c3); tsp[sp(t)] += a * (s6 * s6 / (9 * c9) - s6 / (3 * c3)); }
  long gO = 0, gC = 0; // total counts within 10 A (bins checked by the test as a total)
  for (int i = 0; i < n; ++i) { if (ty[i] == 0 || ty[i] == 4) continue;
    for (int j = 0; j < n; ++j) { if (ty[j] != 0 && ty[j] != 4) continue; long double d[3];
      for (int c = 0; c < 3; ++c) { d[c] = x[3 * i + c] - x[3 * j + c]; d[c] -= L * rnd(d[c] / L); }
      long double r = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]); if ((int64_t)(r / 0.05L) < 200) { if (ty[j] == 0) ++gO; else ++gC; } } }
  seed(std::atoll(argv[2])); long nins = std::atol(argv[3]);
  long double sV = 0, sw = 0, swr = 0, sm[3] = {0, 0, 0}, nb[121] = {0};
  for (long k = 0; k < nins; ++k) {
    long double p[3]; p[0] = uni() * (double)L; p[1] = uni() * (double)L; p[2] = uni() * (double)L;
    long double ur = trep, ua = tatt, dmc2 = 1e30L, us[3] = {tsp[0], tsp[1], tsp[2]};
    for (int j = 0; j < n; ++j) { long double d[3];
      for (int c = 0; c < 3; ++c) { d[c] = p[c] - x[3 * j + c]; d[c] -= L * rnd(d[c] / L); }
      long double r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2]; int t = ty[j];
      if (t != 0 && t != 4 && r2 < dmc2) dmc2 = r2;
      if (r2 < rc2) { long double q = sg[t] * sg[t] / r2, s6 = q * q * q, rep = 4 * ep[t] * s6 * s6, att = 4 * ep[t] * s6; ur += rep; ua -= att; us[sp(t)] += rep - att; } }
    long double u = ur + ua;
    sV += V; if (beta * u < 700) sw += V * std::exp(-beta * u); if (beta * ur < 700) swr += V * std::exp(-beta * ur);
    for (int m = 0; m < 3; ++m) { long double um = us[(m + 1) % 3] + us[(m + 2) % 3]; if (beta * um < 700) sm[m] += V * std::exp(-beta * um); }
    long double dc = std::sqrt(dmc2); int ic = dc < 12.0L ? (int)(dc / 0.1L) : 120; nb[ic] += 1;
  }
  int nonempty = 0; for (int i = 0; i <= 120; ++i) if (nb[i] > 0) ++nonempty;
  std::printf("sites %d L %.17Lg\nsV %.20Lg\nsw %.20Lg\nswr %.20Lg\nsmO %.20Lg\nsmCl %.20Lg\nsmCat %.20Lg\nmu %.17Lg\ngO %ld gC %ld\nnb0_119 %.0Lf overflow %.0Lf nonempty %d\n",
    n, L, sV, sw, swr, sm[0], sm[1], sm[2], -std::log(sw / sV) / beta, gO, gC, nb[0], nb[120], nonempty);
}
