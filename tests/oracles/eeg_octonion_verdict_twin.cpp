// tests/oracles/eeg_octonion_verdict_twin.cpp
//
// Independent C++23 scientific oracle for the pre-registered PhysioNet EEGMMIDB
// (120 raw binary .edf files, 30 real humans, 64 channels) non-associative
// Cayley-Dickson octonion + Dd64 verdict.

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr int N_SUBJ = 30;
constexpr int N_DISC_SUBJ = 15;
constexpr int N_RUNS = 4;
constexpr std::int64_t OCT_OFF = 120;
constexpr double SIGMA_ELEC = 1.0;

using Oct = std::array<double, 8>;
using OctI = std::array<std::int64_t, 8>;

Oct oct_mul(const Oct& a, const Oct& b) {
  return {
    a[0]*b[0] - a[1]*b[1] - a[2]*b[2] - a[3]*b[3] - a[4]*b[4] - a[5]*b[5] - a[6]*b[6] - a[7]*b[7],
    a[0]*b[1] + a[1]*b[0] + a[2]*b[3] - a[3]*b[2] + a[4]*b[5] - a[5]*b[4] - a[6]*b[7] + a[7]*b[6],
    a[0]*b[2] + a[2]*b[0] - a[1]*b[3] + a[3]*b[1] + a[4]*b[6] - a[6]*b[4] + a[5]*b[7] - a[7]*b[5],
    a[0]*b[3] + a[3]*b[0] + a[1]*b[2] - a[2]*b[1] + a[4]*b[7] - a[7]*b[4] - a[5]*b[6] + a[6]*b[5],
    a[0]*b[4] + a[4]*b[0] - a[1]*b[5] + a[5]*b[1] - a[2]*b[6] + a[6]*b[2] - a[3]*b[7] + a[7]*b[3],
    a[0]*b[5] + a[5]*b[0] + a[1]*b[4] - a[4]*b[1] - a[2]*b[7] + a[7]*b[2] + a[3]*b[6] - a[6]*b[3],
    a[0]*b[6] + a[6]*b[0] + a[1]*b[7] - a[7]*b[1] + a[2]*b[4] - a[4]*b[2] - a[3]*b[5] + a[5]*b[3],
    a[0]*b[7] + a[7]*b[0] - a[1]*b[6] + a[6]*b[1] + a[2]*b[5] - a[5]*b[2] + a[3]*b[4] - a[4]*b[3],
  };
}

OctI oct_mul_i(const OctI& a, const OctI& b) {
  return {
    a[0]*b[0] - a[1]*b[1] - a[2]*b[2] - a[3]*b[3] - a[4]*b[4] - a[5]*b[5] - a[6]*b[6] - a[7]*b[7],
    a[0]*b[1] + a[1]*b[0] + a[2]*b[3] - a[3]*b[2] + a[4]*b[5] - a[5]*b[4] - a[6]*b[7] + a[7]*b[6],
    a[0]*b[2] + a[2]*b[0] - a[1]*b[3] + a[3]*b[1] + a[4]*b[6] - a[6]*b[4] + a[5]*b[7] - a[7]*b[5],
    a[0]*b[3] + a[3]*b[0] + a[1]*b[2] - a[2]*b[1] + a[4]*b[7] - a[7]*b[4] - a[5]*b[6] + a[6]*b[5],
    a[0]*b[4] + a[4]*b[0] - a[1]*b[5] + a[5]*b[1] - a[2]*b[6] + a[6]*b[2] - a[3]*b[7] + a[7]*b[3],
    a[0]*b[5] + a[5]*b[0] + a[1]*b[4] - a[4]*b[1] - a[2]*b[7] + a[7]*b[2] + a[3]*b[6] - a[6]*b[3],
    a[0]*b[6] + a[6]*b[0] + a[1]*b[7] - a[7]*b[1] + a[2]*b[4] - a[4]*b[2] - a[3]*b[5] + a[5]*b[3],
    a[0]*b[7] + a[7]*b[0] - a[1]*b[6] + a[6]*b[1] + a[2]*b[5] - a[5]*b[2] + a[3]*b[4] - a[4]*b[3],
  };
}

double oct_nsq(const Oct& a) {
  double s = 0.0;
  for (double x : a) s += x * x;
  return s;
}

std::int64_t assoc_sq_i(const OctI& a, const OctI& b, const OctI& c) {
  auto l = oct_mul_i(oct_mul_i(a, b), c);
  auto r = oct_mul_i(a, oct_mul_i(b, c));
  std::int64_t s = 0;
  for (int k = 0; k < 8; ++k) {
    auto d = l[k] - r[k];
    s += d * d;
  }
  return s;
}

int match_canon(const std::string& raw) {
  std::size_t s = 0, e = raw.size();
  while (s < e && raw[s] == ' ') ++s;
  while (e > s && (raw[e - 1] == ' ' || raw[e - 1] == '.')) --e;
  std::string t = raw.substr(s, e - s);
  for (auto& ch : t) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  if (t == "cz") return 0;
  if (t == "c3") return 1;
  if (t == "c4") return 2;
  if (t == "fc3") return 3;
  if (t == "fc4") return 4;
  if (t == "o1") return 5;
  if (t == "o2") return 6;
  if (t == "oz") return 7;
  return -1;
}

std::string cert_line(const OctI& a, const OctI& b, const OctI& c,
                      std::int64_t asq, std::int64_t nsq) {
  std::ostringstream oss;
  for (int k = 0; k < 8; ++k) { if (k) oss << " "; oss << (a[k] + OCT_OFF); }
  for (int k = 0; k < 8; ++k) oss << " " << (b[k] + OCT_OFF);
  for (int k = 0; k < 8; ++k) oss << " " << (c[k] + OCT_OFF);
  oss << " " << asq << " " << nsq << "\n";
  return oss.str();
}

} // namespace

int main(int argc, char** argv) {
  std::string compare_path;
  std::string cert_alpha_path;
  std::string cert_artin_path;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--compare" && i + 1 < argc) compare_path = argv[++i];
    else if (a == "--cert-alpha" && i + 1 < argc) cert_alpha_path = argv[++i];
    else if (a == "--cert-artin" && i + 1 < argc) cert_artin_path = argv[++i];
  }

  struct Rec {
    bool trunc = false;
    long long actual = 0, expected = 0;
    int m = 0;
    double rho = 0, u = 0, k = 0, artin = 0;
  };
  std::array<std::array<Rec, N_RUNS + 1>, N_SUBJ + 1> recs{};
  OctI best_a{}, best_b{}, best_c{}, art_a{}, art_b{}, art_c{};
  std::int64_t best_asq = 0, best_nsq = 0;
  bool art_found = false;

  for (int s = 1; s <= N_SUBJ; ++s) {
    for (int r = 1; r <= N_RUNS; ++r) {
      char path[128];
      std::snprintf(path, sizeof(path), "data/eegmmidb/S%03dR%02d.edf", s, r);
      std::ifstream in(path, std::ios::binary);
      if (!in) { std::fprintf(stderr, "cannot open %s\n", path); return 2; }
      std::string buf((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
      int hb = std::stoi(buf.substr(184, 8));
      int nrec = std::stoi(buf.substr(236, 8));
      int ns = std::stoi(buf.substr(252, 4));
      int off_lbl = 256;
      int off_pmin = 256 + (16 + 80 + 8) * ns;
      int off_pmax = off_pmin + 8 * ns;
      int off_dmin = off_pmax + 8 * ns;
      int off_dmax = off_dmin + 8 * ns;
      int off_spr = off_dmax + (8 + 80) * ns;
      std::array<int, 8> cmap{}; cmap.fill(-1);
      std::vector<int> spr(ns), coff(ns);
      std::array<double, 8> pmin{}, dmin{}, gain{};
      int rwords = 0;
      for (int c = 0; c < ns; ++c) {
        spr[c] = std::stoi(buf.substr(off_spr + 8 * c, 8));
        coff[c] = rwords;
        rwords += spr[c];
        int canon = match_canon(buf.substr(off_lbl + 16 * c, 16));
        if (canon >= 0) {
          cmap[canon] = c;
          double pmn = std::stod(buf.substr(off_pmin + 8 * c, 8));
          double pmx = std::stod(buf.substr(off_pmax + 8 * c, 8));
          double dmn = std::stod(buf.substr(off_dmin + 8 * c, 8));
          double dmx = std::stod(buf.substr(off_dmax + 8 * c, 8));
          pmin[canon] = pmn; dmin[canon] = dmn;
          gain[canon] = (pmx - pmn) / (dmx - dmn);
        }
      }
      long long expected_fsz = static_cast<long long>(hb) + 2LL * static_cast<long long>(nrec) * static_cast<long long>(rwords);
      if (static_cast<long long>(buf.size()) != expected_fsz) {
        recs[s][r].trunc = true;
        recs[s][r].actual = static_cast<long long>(buf.size());
        recs[s][r].expected = expected_fsz;
        continue;
      }
      double max_g = 0.0;
      for (int k = 0; k < 8; ++k) max_g = std::max(max_g, std::fabs(gain[k]));
      int sp = spr[cmap[0]];
      int total_t = nrec * sp;
      std::vector<Oct> sig(total_t);
      Oct mean{};
      for (int ri = 0; ri < nrec; ++ri) {
        int rb = hb + 2 * ri * rwords;
        for (int si = 0; si < sp; ++si) {
          int ti = ri * sp + si;
          for (int k = 0; k < 8; ++k) {
            int ch = cmap[k];
            int woff = rb + 2 * (coff[ch] + si);
            std::int16_t dv = static_cast<std::int16_t>(
              static_cast<unsigned char>(buf[woff]) |
              (static_cast<unsigned char>(buf[woff + 1]) << 8));
            double uv = pmin[k] + (static_cast<double>(dv) - dmin[k]) * gain[k];
            sig[ti][k] = uv;
            mean[k] += uv;
          }
        }
      }
      for (int k = 0; k < 8; ++k) mean[k] /= total_t;
      for (int ti = 0; ti < total_t; ++ti)
        for (int k = 0; k < 8; ++k) sig[ti][k] -= mean[k];

      double sigma_adc = max_g / std::sqrt(12.0);
      double sigma_chan = std::sqrt(sigma_adc * sigma_adc + SIGMA_ELEC * SIGMA_ELEC);
      double delta_lsb = 0.5 * max_g;

      long double sa = 0.0L, sp_sum = 0.0L, ss = 0.0L;
      double artin_s = 0.0;
      int m = 0;
      for (int ti = 4; ti < total_t - 4; ti += 4) {
        const Oct& oa = sig[ti - 4];
        const Oct& ob = sig[ti];
        const Oct& oc = sig[ti + 4];
        Oct ol = oct_mul(oct_mul(oa, ob), oc);
        Oct orr = oct_mul(oa, oct_mul(ob, oc));
        double asq = 0.0;
        for (int k = 0; k < 8; ++k) { double d = ol[k] - orr[k]; asq += d * d; }
        double na2 = oct_nsq(oa), nb2 = oct_nsq(ob), nc2 = oct_nsq(oc);
        double sens = std::sqrt(na2)*std::sqrt(nb2) + std::sqrt(nb2)*std::sqrt(nc2) + std::sqrt(na2)*std::sqrt(nc2);
        sa += asq;
        sp_sum += na2 * nb2 * nc2;
        ss += sens;

        Oct a2{}, b2{}, c2{};
        a2[0] = oa[0]; a2[1] = oa[5];
        b2[0] = ob[0]; b2[1] = ob[5];
        c2[0] = oc[0]; c2[1] = oc[5];
        Oct l2 = oct_mul(oct_mul(a2, b2), c2);
        Oct r2 = oct_mul(a2, oct_mul(b2, c2));
        for (int k = 0; k < 8; ++k) { double d = l2[k] - r2[k]; artin_s += d * d; }

        if (s > N_DISC_SUBJ && r == 2) {
          OctI ia{}, ib{}, ic{};
          bool ok = true;
          for (int k = 0; k < 8; ++k) {
            ia[k] = std::llround(oa[k]);
            ib[k] = std::llround(ob[k]);
            ic[k] = std::llround(oc[k]);
            if (ia[k] < -OCT_OFF || ia[k] > OCT_OFF ||
                ib[k] < -OCT_OFF || ib[k] > OCT_OFF ||
                ic[k] < -OCT_OFF || ic[k] > OCT_OFF) ok = false;
          }
          if (ok) {
            if (!art_found) {
              art_found = true;
              art_a[0] = ia[0]; art_a[1] = ia[5];
              art_b[0] = ib[0]; art_b[1] = ib[5];
              art_c[0] = ic[0]; art_c[1] = ic[5];
            }
            auto iasq = assoc_sq_i(ia, ib, ic);
            double sr = (2.0 * std::sqrt(6.0) * sigma_chan + 4.0 * delta_lsb) * sens;
            auto nsq = static_cast<std::int64_t>(std::ceil(sr * sr));
            if (iasq > nsq && iasq > best_asq) {
              best_asq = iasq; best_nsq = nsq;
              best_a = ia; best_b = ib; best_c = ic;
            }
          }
        }
        ++m;
      }
      double v_a = std::sqrt(static_cast<double>(sa / m));
      double v_p = std::sqrt(static_cast<double>(sp_sum / m));
      double ms = static_cast<double>(ss / m);
      double u_v = (2.0 * std::sqrt(6.0) * sigma_chan * ms) / std::sqrt(m);
      double k_v = (4.0 * delta_lsb * ms) / std::sqrt(m);
      recs[s][r] = {false, 0, 0, m, v_a / v_p, u_v / v_p, k_v / v_p, artin_s};
    }
  }

  std::string ca = cert_line(best_a, best_b, best_c, best_asq, best_nsq);
  std::string c0 = cert_line(art_a, art_b, art_c, 0, best_nsq);
  if (!cert_alpha_path.empty()) std::ofstream(cert_alpha_path, std::ios::binary) << ca;
  if (!cert_artin_path.empty()) std::ofstream(cert_artin_path, std::ios::binary) << c0;
  if (compare_path.empty()) { std::printf("TWIN_ONLY best_asq=%lld\n", (long long)best_asq); return 0; }

  std::ifstream rep(compare_path);
  int seen = 0, seen_trunc = 0, cert_exact = 0;
  double max_diff = 0.0;
  std::string line;
  while (std::getline(rep, line)) {
    if (line.rfind("REC_REFUSED_TRUNCATED S", 0) == 0) {
      int s = 0, r = 0;
      long long act = 0, exp = 0;
      if (std::sscanf(line.c_str(), "REC_REFUSED_TRUNCATED S%d R%d actual=%lld expected=%lld",
                      &s, &r, &act, &exp) == 4) {
        const auto& er = recs[s][r];
        if (!er.trunc || er.actual != act || er.expected != exp) {
          std::fprintf(stderr, "TRUNC mismatch S%dR%d\n", s, r); return 1;
        }
        ++seen_trunc;
      }
    } else if (line.rfind("REC S", 0) == 0) {
      int s = 0, r = 0, m = 0, dec = 0;
      double rho = 0, u = 0, k = 0, artin = 0;
      if (std::sscanf(line.c_str(), "REC S%d R%d M=%d rho=%lf u=%lf k=%lf dec=%d artin=%lf",
                      &s, &r, &m, &rho, &u, &k, &dec, &artin) == 8) {
        const auto& er = recs[s][r];
        if (er.trunc) { std::fprintf(stderr, "unexpected non-trunc S%dR%d\n", s, r); return 1; }
        if (m != er.m) { std::fprintf(stderr, "M mismatch S%dR%d\n", s, r); return 1; }
        max_diff = std::max(max_diff, std::fabs(rho - er.rho));
        max_diff = std::max(max_diff, std::fabs(u - er.u));
        max_diff = std::max(max_diff, std::fabs(k - er.k));
        max_diff = std::max(max_diff, std::fabs(artin - er.artin));
        ++seen;
      }
    } else if (line.rfind("CERT_ALPHA ", 0) == 0) {
      if (line.substr(11) + "\n" == ca) ++cert_exact;
      else { std::fprintf(stderr, "CERT_ALPHA mismatch\n"); return 1; }
    } else if (line.rfind("CERT_ARTIN2D ", 0) == 0) {
      if (line.substr(13) + "\n" == c0) ++cert_exact;
      else { std::fprintf(stderr, "CERT_ARTIN2D mismatch\n"); return 1; }
    }
  }
  constexpr double TOL = 1.0e-9;
  if (seen + seen_trunc != N_SUBJ * N_RUNS || max_diff >= TOL || cert_exact != 2) {
    std::fprintf(stderr, "TWIN_FAIL recs=%d trunc=%d max_diff=%.3e cert_exact=%d/2\n", seen, seen_trunc, max_diff, cert_exact);
    return 1;
  }
  std::printf("TWIN_PASS recs=%d trunc_refused=%d max_diff=%.3e tol=%.3e cert_exact=%d/2\n", seen, seen_trunc, max_diff, TOL, cert_exact);
  return 0;
}
