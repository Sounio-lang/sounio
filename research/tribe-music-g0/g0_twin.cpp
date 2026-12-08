// TRIBE music demo, Station G0.
// Independent C++23 twin of g0_sounio.sio.  Keep operation order explicit.

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace g0 {

constexpr int SUBJECTS = 5;
constexpr int RUNS = 6;
constexpr int HALVES = 2;
constexpr int REPS = 4;
constexpr int CLIPS = 10;
constexpr int CLIP_SECONDS = 15;
constexpr int TRS_PER_RUN = 400;
constexpr int TRS_PER_REP = 100;
constexpr int NETS = 7;
constexpr int PMAX = 200;
constexpr int P200_CELL = 31;
constexpr double PI = 3.141592653589793238462643383279502884;

struct Cell {
  int id{};
  int ri{};
  int ai{};
  int Ri{};
  int rhoi{};
  double r{};
  double a{};
  double R{};
  double rho{};
  int P{};
};

struct Rng {
  std::uint64_t s0{}, s1{}, s2{}, s3{};

  static std::uint64_t sm64(std::uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    std::uint64_t z = x;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }

  explicit Rng(std::uint64_t seed) {
    s0 = sm64(seed);
    s1 = sm64(s0);
    s2 = sm64(s1);
    s3 = sm64(s2);
  }

  std::uint64_t next() {
    const std::uint64_t result = std::rotl(s1 * 5ULL, 7) * 9ULL;
    const std::uint64_t t = s1 << 17;
    s2 ^= s0;
    s3 ^= s1;
    s1 ^= s2;
    s0 ^= s3;
    s2 ^= t;
    s3 = std::rotl(s3, 45);
    return result;
  }

  double uniform() {
    return static_cast<double>(next() >> 11) * 0x1.0p-53;
  }

  double normal() {
    double u1 = uniform();
    if (u1 < 1.0e-12) u1 = 1.0e-12;
    const double u2 = uniform();
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * PI * u2);
  }
};

std::uint64_t hash_cell(const Cell& c, int rep) {
  std::uint64_t h = 0x243f6a8885a308d3ULL;
  auto absorb = [&](std::int64_t v) {
    h ^= static_cast<std::uint64_t>(v) + 0x9e3779b97f4a7c15ULL +
         (h << 6) + (h >> 2);
    h = Rng::sm64(h);
  };
  absorb(c.ri); absorb(c.ai); absorb(c.Ri); absorb(c.rhoi);
  absorb(c.P); absorb(rep);
  return h;
}

std::uint64_t stream_seed(std::uint64_t base, std::uint64_t tag,
                          int subject = 0, int run = 0, int rep = 0) {
  std::uint64_t x = base ^ (tag * 0x9e3779b97f4a7c15ULL);
  x ^= static_cast<std::uint64_t>(subject + 1) * 0xbf58476d1ce4e5b9ULL;
  x ^= static_cast<std::uint64_t>(run + 1) * 0x94d049bb133111ebULL;
  x ^= static_cast<std::uint64_t>(rep + 1) * 0xd6e8feb86659fd93ULL;
  return Rng::sm64(x);
}

Cell cell_from_id(int id) {
  if (id < 0 || id >= 54) throw std::runtime_error("G0_CELL outside 0..53");
  static constexpr double rs[] = {0.1, 0.3, 0.5};
  static constexpr double as[] = {0.0, 0.5, 1.0};
  static constexpr double Rs[] = {0.5, 1.0, 2.0};
  static constexpr double rhos[] = {0.3, 0.6};
  Cell c;
  c.id = id;
  c.ri = id / 18;
  c.ai = (id / 6) % 3;
  c.Ri = (id / 2) % 3;
  c.rhoi = id % 2;
  c.r = rs[c.ri]; c.a = as[c.ai]; c.R = Rs[c.Ri]; c.rho = rhos[c.rhoi];
  c.P = id == P200_CELL ? 200 : 100;
  return c;
}

template <class T> T clampv(T x, T lo, T hi) {
  return x < lo ? lo : (x > hi ? hi : x);
}

double powi(double x, int n) {
  double y = 1.0;
  for (int i = 0; i < n; ++i) y *= x;
  return y;
}

std::array<double, 32> hrf() {
  std::array<double, 32> h{};
  for (int t = 0; t < 32; ++t) {
    const double x = static_cast<double>(t);
    const double g1 = powi(x, 5) * std::exp(-x) / 120.0;
    const double g2 = powi(x, 15) * std::exp(-x) / 1307674368000.0;
    h[t] = g1 - 0.35 * g2;
  }
  double norm = 0.0;
  for (double v : h) norm += v;
  for (double& v : h) v /= norm;
  return h;
}

std::vector<double> latent_convolved(Rng& rng, const std::array<double, 32>& kernel) {
  std::vector<double> raw(CLIPS * CLIP_SECONDS);
  for (int clip = 0; clip < CLIPS; ++clip) {
    double state = rng.normal();
    for (int j = 0; j < CLIP_SECONDS; ++j) {
      state = 0.85 * state + std::sqrt(1.0 - 0.85 * 0.85) * rng.normal();
      raw[clip * CLIP_SECONDS + j] = state;
    }
  }
  std::vector<double> conv(raw.size(), 0.0);
  for (int t = 0; t < static_cast<int>(raw.size()); ++t) {
    double acc = 0.0;
    const int lim = std::min(t, static_cast<int>(kernel.size()) - 1);
    for (int k = 0; k <= lim; ++k) acc += raw[t - k] * kernel[k];
    conv[t] = acc;
  }
  std::vector<double> out(TRS_PER_RUN);
  for (int clip = 0; clip < CLIPS; ++clip) {
    for (int q = 0; q < TRS_PER_REP / CLIPS; ++q) {
      const int grid = (3 * q) / 2;
      const double frac = (3 * q % 2) == 0 ? 0.0 : 0.5;
      const double v0 = conv[clip * CLIP_SECONDS + grid];
      const double v1 = conv[clip * CLIP_SECONDS + std::min(grid + 1, CLIP_SECONDS - 1)];
      const double v = v0 + frac * (v1 - v0);
      for (int rep = 0; rep < REPS; ++rep)
        out[rep * TRS_PER_REP + clip * (TRS_PER_REP / CLIPS) + q] = v;
    }
  }
  return out;
}

struct Data {
  int P{};
  std::vector<double> E, N, X, I, Z, Y, EHAT;
  double R_obs{};

  std::size_t ep(int run, int t, int p) const {
    return (static_cast<std::size_t>(run) * TRS_PER_RUN + t) * P + p;
  }
  std::size_t yp(int s, int run, int t, int p) const {
    return ((static_cast<std::size_t>(s) * RUNS + run) * TRS_PER_RUN + t) * P + p;
  }
};

std::vector<std::array<double, NETS>> make_loadings(std::uint64_t seed, int P) {
  std::vector<std::array<double, NETS>> out(P);
  Rng rng(seed);
  for (int p = 0; p < P; ++p) {
    double norm = 0.0;
    for (int k = 0; k < NETS; ++k) { out[p][k] = rng.normal(); norm += out[p][k] * out[p][k]; }
    norm = std::sqrt(norm);
    for (int k = 0; k < NETS; ++k) out[p][k] /= norm;
  }
  return out;
}

std::vector<double> make_parcel_noise(std::uint64_t seed, int P) {
  Rng rng(seed);
  std::vector<double> out(P);
  for (int p = 0; p < P; ++p) out[p] = rng.normal();
  return out;
}

void make_evoked_run(std::uint64_t seed, int P,
                     const std::vector<std::array<double, NETS>>& loading,
                     const std::vector<double>& parcel_noise,
                     std::vector<double>& out) {
  const auto kernel = hrf();
  std::array<std::vector<double>, NETS> factors;
  for (int k = 0; k < NETS; ++k) { Rng r(stream_seed(seed, 0x100 + k)); factors[k] = latent_convolved(r, kernel); }
  Rng parcel_rng(stream_seed(seed, 0x200));
  const auto parcel = latent_convolved(parcel_rng, kernel);
  out.assign(static_cast<std::size_t>(TRS_PER_RUN) * P, 0.0);
  for (int t = 0; t < TRS_PER_RUN; ++t) {
    for (int p = 0; p < P; ++p) {
      double v = 0.0;
      for (int k = 0; k < NETS; ++k) v += loading[p][k] * factors[k][t];
      v = std::sqrt(0.8) * v + std::sqrt(0.2) * parcel_noise[p] * parcel[t];
      out[static_cast<std::size_t>(t) * P + p] = v;
    }
  }
}

void make_intrinsic_run(std::uint64_t seed, int P, double rho,
                        const std::vector<std::array<double, NETS>>& group,
                        const std::vector<std::array<double, NETS>>& ind,
                        std::vector<double>& out) {
  const double innovation = std::sqrt(1.0 - rho * rho);
  std::array<std::vector<double>, NETS> gf, inf;
  for (int k = 0; k < NETS; ++k) {
    gf[k].resize(TRS_PER_RUN); inf[k].resize(TRS_PER_RUN);
    Rng gr(stream_seed(seed, 0x300 + k)), ir(stream_seed(seed, 0x400 + k));
    double gs = gr.normal(), is = ir.normal();
    for (int t = 0; t < TRS_PER_RUN; ++t) {
      gs = rho * gs + innovation * gr.normal();
      is = rho * is + innovation * ir.normal();
      gf[k][t] = gs; inf[k][t] = is;
    }
  }
  out.assign(static_cast<std::size_t>(TRS_PER_RUN) * P, 0.0);
  for (int p = 0; p < P; ++p) {
    Rng dr(stream_seed(seed, 0x500, p));
    double ds = dr.normal();
    for (int t = 0; t < TRS_PER_RUN; ++t) {
      ds = rho * ds + innovation * dr.normal();
      double v = std::sqrt(0.3) * ds;
      double vg = 0.0, vi = 0.0;
      for (int k = 0; k < NETS; ++k) {
        vg += group[p][k] * gf[k][t];
        vi += ind[p][k] * inf[k][t];
      }
      v += std::sqrt(0.4) * vg + std::sqrt(0.3) * vi;
      out[static_cast<std::size_t>(t) * P + p] = v;
    }
  }
}

double variance(const std::vector<double>& x) {
  double sum = 0.0, sum2 = 0.0;
  for (double v : x) { sum += v; sum2 += v * v; }
  const double n = static_cast<double>(x.size());
  return std::max(0.0, sum2 / n - (sum / n) * (sum / n));
}

Data generate(const Cell& c, int rep) {
  const std::uint64_t base = hash_cell(c, rep);
  const int P = c.P;
  Data d;
  d.P = P;
  const std::size_t ecount = static_cast<std::size_t>(RUNS) * TRS_PER_RUN * P;
  const std::size_t ycount = static_cast<std::size_t>(SUBJECTS) * ecount;
  d.E.resize(ecount); d.N.resize(ecount); d.X.resize(ycount); d.I.resize(ycount);
  d.Z.resize(ycount); d.Y.resize(ycount); d.EHAT.resize(ecount);

  const auto group = make_loadings(0x4d55534943475031ULL, P);
  std::array<std::vector<std::array<double, NETS>>, SUBJECTS> ind;
  std::array<std::vector<double>, SUBJECTS> parcel_i;
  for (int s = 0; s < SUBJECTS; ++s) {
    ind[s] = make_loadings(0x4d55534943494e00ULL + s, P);
    parcel_i[s] = make_parcel_noise(0x4d55534943504900ULL + s, P);
  }
  const auto parcel_e = make_parcel_noise(0x4d55534943504500ULL, P);

  std::vector<double> tmp;
  for (int run = 0; run < RUNS; ++run) {
    make_evoked_run(stream_seed(base, 0x10, 0, run), P, group, parcel_e, tmp);
    for (int t = 0; t < TRS_PER_RUN; ++t) for (int p = 0; p < P; ++p) d.E[d.ep(run,t,p)] = tmp[static_cast<std::size_t>(t)*P+p];
    make_evoked_run(stream_seed(base, 0x20, 0, run), P, group, parcel_e, tmp);
    for (int t = 0; t < TRS_PER_RUN; ++t) for (int p = 0; p < P; ++p) d.N[d.ep(run,t,p)] = tmp[static_cast<std::size_t>(t)*P+p];
  }
  for (int s = 0; s < SUBJECTS; ++s) {
    for (int run = 0; run < RUNS; ++run) {
      make_evoked_run(stream_seed(base, 0x30, s, run), P, ind[s], parcel_i[s], tmp);
      for (int t = 0; t < TRS_PER_RUN; ++t) for (int p = 0; p < P; ++p) d.I[d.yp(s,run,t,p)] = tmp[static_cast<std::size_t>(t)*P+p];
      for (int phase = 0; phase < REPS; ++phase) {
        make_intrinsic_run(stream_seed(base, 0x40, s, run, phase), P, c.rho, group, ind[s], tmp);
        for (int j = 0; j < TRS_PER_REP; ++j) for (int p = 0; p < P; ++p) {
          const int t = phase * TRS_PER_REP + j;
          d.X[d.yp(s,run,t,p)] = tmp[static_cast<std::size_t>(t)*P+p];
        }
      }
    }
  }

  const double ve = variance(d.E);
  const double vn = variance(d.N);
  std::vector<double> all_i, all_x;
  all_i.reserve(ycount); all_x.reserve(ycount);
  for (std::size_t i = 0; i < ycount; ++i) { all_i.push_back(d.I[i]); all_x.push_back(d.X[i]); }
  const double si = std::sqrt(ve / std::max(variance(all_i), 1.0e-18));
  const double sx = std::sqrt(c.R * ve / std::max(variance(all_x), 1.0e-18));
  for (std::size_t i = 0; i < ecount; ++i) { d.E[i] /= std::sqrt(ve); d.N[i] /= std::sqrt(vn); }

  double signal_sum = 0.0, signal_sum2 = 0.0;
  for (int s = 0; s < SUBJECTS; ++s) for (int run = 0; run < RUNS; ++run) for (int t = 0; t < TRS_PER_RUN; ++t) for (int p = 0; p < P; ++p) {
    const std::size_t i = d.yp(s,run,t,p);
    d.X[i] *= sx; d.I[i] *= si; d.Z[i] = d.X[i] + c.a * d.I[i];
    const double signal = d.E[d.ep(run,t,p)] + c.a * d.I[i] + d.X[i];
    d.Y[i] = signal; signal_sum += signal; signal_sum2 += signal * signal;
  }
  const double nsignal = static_cast<double>(ycount);
  const double vsignal = std::max(0.0, signal_sum2 / nsignal - (signal_sum / nsignal) * (signal_sum / nsignal));
  const double eps_sd = std::sqrt(0.25 * vsignal);
  for (int s = 0; s < SUBJECTS; ++s) for (int run = 0; run < RUNS; ++run) for (int t = 0; t < TRS_PER_RUN; ++t) {
    Rng er(stream_seed(base, 0x60, s, run, t));
    for (int p = 0; p < P; ++p) d.Y[d.yp(s,run,t,p)] += eps_sd * er.normal();
  }
  std::vector<double> mean_e(P,0.0), mean_n(P,0.0), ss_e(P,0.0), ss_n(P,0.0);
  for (int run=0;run<RUNS;++run) for (int t=0;t<TRS_PER_RUN;++t) for(int p=0;p<P;++p){
    const double e=d.E[d.ep(run,t,p)], n=d.N[d.ep(run,t,p)]; mean_e[p]+=e; ss_e[p]+=e*e; mean_n[p]+=n; ss_n[p]+=n*n;
  }
  const double nt = static_cast<double>(RUNS*TRS_PER_RUN);
  for (int p=0;p<P;++p) {
    mean_e[p]/=nt; mean_n[p]/=nt;
    ss_e[p]=std::sqrt(std::max(0.0, ss_e[p]/nt-mean_e[p]*mean_e[p]));
    ss_n[p]=std::sqrt(std::max(0.0, ss_n[p]/nt-mean_n[p]*mean_n[p]));
  }
  const double rs = std::sqrt(1.0-c.r*c.r);
  for (int run=0;run<RUNS;++run) for(int t=0;t<TRS_PER_RUN;++t) for(int p=0;p<P;++p){
    const double ez=(d.E[d.ep(run,t,p)]-mean_e[p])/std::max(ss_e[p],1e-12);
    const int null_run = (run/3)*3 + ((run+1)%3);
    const double nz=(d.N[d.ep(null_run,t,p)]-mean_n[p])/std::max(ss_n[p],1e-12);
    d.EHAT[d.ep(run,t,p)] = c.r*ez + rs*nz;
  }
  double repv=0.0, evv=0.0; std::int64_t count=0;
  for(int s=0;s<SUBJECTS;++s) for(int half=0;half<2;++half) for(int run=half*3;run<half*3+3;++run) for(int j=0;j<TRS_PER_REP;++j){
    double mean=0.0; for(int rr=0;rr<REPS;++rr) for(int p=0;p<P;++p) mean += d.Y[d.yp(s,run,rr*TRS_PER_REP+j,p)];
    mean /= static_cast<double>(REPS*P);
    double ev=0.0; for(int p=0;p<P;++p) ev += d.Y[d.yp(s,run,j,p)]; ev /= P;
    repv += (mean-ev)*(mean-ev); evv += ev*ev; ++count;
  }
  d.R_obs = (repv/static_cast<double>(count))/std::max(evv/static_cast<double>(count),1e-12);
  return d;
}

struct Fit { std::vector<double> beta, mean, invsd; };

double regressor(const Data& d, const Cell&, int estimator, int subject, int run, int t, int p) {
  if (estimator == 1) return d.EHAT[d.ep(run,t,p)]; // E_T
  if (estimator == 4) { const int nr=(run/3)*3+((run+1)%3); return d.EHAT[d.ep(nr,t,p)]; } // N
  const int within = t % TRS_PER_REP;
  if (estimator == 2) { // E_L
    double v=0.0;
    for(int other=0;other<SUBJECTS;++other) if(other!=subject) for(int rr=0;rr<REPS;++rr) v += d.Y[d.yp(other,run,rr*TRS_PER_REP+within,p)];
    return v / static_cast<double>((SUBJECTS-1)*REPS);
  }
  double v=0.0;
  for(int rr=0;rr<REPS;++rr) if(rr != t/TRS_PER_REP) v += d.Y[d.yp(subject,run,rr*TRS_PER_REP+within,p)];
  return v / static_cast<double>(REPS-1); // E_O
}

Fit fit(const Data& d, const Cell& c, int subject, int estimator, int train_half) {
  const int P=d.P; const int r0=train_half*3;
  Fit f{std::vector<double>(P),std::vector<double>(P),std::vector<double>(P)};
  const int n=3*TRS_PER_RUN;
  for(int p=0;p<P;++p){
    double sum=0.0;
    for(int run=r0;run<r0+3;++run) for(int t=0;t<TRS_PER_RUN;++t) sum += regressor(d,c,estimator,subject,run,t,p);
    f.mean[p]=sum/n;
    double ss=0.0; for(int run=r0;run<r0+3;++run) for(int t=0;t<TRS_PER_RUN;++t){const double z=regressor(d,c,estimator,subject,run,t,p)-f.mean[p]; ss+=z*z;}
    f.invsd[p] = 1.0/std::sqrt(std::max(ss/n,1e-18));
    double num=0.0, den=0.0;
    for(int run=r0;run<r0+3;++run) for(int t=0;t<TRS_PER_RUN;++t){const double z=(regressor(d,c,estimator,subject,run,t,p)-f.mean[p])*f.invsd[p]; num+=z*d.Y[d.yp(subject,run,t,p)]; den+=z*z;}
    f.beta[p]=num/std::max(den,1e-18);
  }
  return f;
}

using FVec = std::vector<double>;

FVec fc_signal(const Data& d, const Cell& c, int subject, int half, int estimator, const Fit* fitp) {
  const int P=d.P, n=3*TRS_PER_RUN;
  FVec sum(P,0.0), sum2(P,0.0), cross(static_cast<std::size_t>(P)*P,0.0), row(P);
  const int r0=half*3;
  for(int run=r0;run<r0+3;++run) for(int t=0;t<TRS_PER_RUN;++t){
    for(int p=0;p<P;++p){
      double v;
      if(estimator==-1) v=d.X[d.yp(subject,run,t,p)];
      else if(estimator==-2) v=d.Z[d.yp(subject,run,t,p)];
      else if(estimator==0) v=d.Y[d.yp(subject,run,t,p)];
      else { const double z=(regressor(d,c,estimator,subject,run,t,p)-fitp->mean[p])*fitp->invsd[p]; v=d.Y[d.yp(subject,run,t,p)]-fitp->beta[p]*z; }
      row[p]=v; sum[p]+=v; sum2[p]+=v*v;
    }
    for(int p=0;p<P;++p) for(int q=p+1;q<P;++q) cross[static_cast<std::size_t>(p)*P+q] += row[p]*row[q];
  }
  FVec out(static_cast<std::size_t>(P)*P,0.0);
  for(int p=0;p<P;++p) for(int q=p+1;q<P;++q){
    const double cov=cross[static_cast<std::size_t>(p)*P+q]-sum[p]*sum[q]/n;
    const double va=std::max(sum2[p]-sum[p]*sum[p]/n,1e-30), vb=std::max(sum2[q]-sum[q]*sum[q]/n,1e-30);
    const double corr=clampv(cov/std::sqrt(va*vb),-0.999999999999,0.999999999999);
    out[static_cast<std::size_t>(p)*P+q]=0.5*std::log((1.0+corr)/(1.0-corr));
  }
  return out;
}

double vec_corr(const FVec& a, const FVec& b, const std::vector<int>& edges) {
  double sa=0.0,sb=0.0; for(int e:edges){sa+=a[e];sb+=b[e];}
  const double n=static_cast<double>(edges.size()); const double ma=sa/n,mb=sb/n;
  double aa=0.0,bb=0.0,ab=0.0; for(int e:edges){const double x=a[e]-ma,y=b[e]-mb;aa+=x*x;bb+=y*y;ab+=x*y;}
  if(aa<=1e-30||bb<=1e-30) return 0.0;
  return ab/std::sqrt(aa*bb);
}

double idiff(const std::array<FVec,SUBJECTS>& A, const std::array<FVec,SUBJECTS>& B,
             const std::vector<int>& edges) {
  std::array<std::array<double,SUBJECTS>,SUBJECTS> I{};
  double diag=0.0, off=0.0; int noff=0;
  for(int s=0;s<SUBJECTS;++s) for(int q=0;q<SUBJECTS;++q) I[s][q]=vec_corr(A[s],B[q],edges);
  for(int s=0;s<SUBJECTS;++s){diag+=I[s][s];for(int q=0;q<SUBJECTS;++q)if(q!=s){off+=I[s][q];++noff;}}
  return diag/SUBJECTS-off/noff;
}

std::vector<int> all_edges(int P) { std::vector<int> e; for(int p=0;p<P;++p)for(int q=p+1;q<P;++q)e.push_back(p*P+q); return e; }
std::vector<int> net_edges(int P,int net){ std::vector<int> e; const int lo=net*P/NETS, hi=(net+1)*P/NETS; for(int p=lo;p<hi;++p)for(int q=p+1;q<hi;++q)e.push_back(p*P+q); return e; }

struct Row { int cell,rep,P; std::int64_t seed; double robs,truth_x,truth_xi,e0,et,el,eo,n; };

struct FCSet { std::array<FVec,SUBJECTS> A, B; };

FCSet make_fcset(const Data& d, const Cell& c, int estimator) {
  FCSet set;
  for(int s=0;s<SUBJECTS;++s){
    if(estimator>=1 && estimator<=4){auto f0=fit(d,c,s,estimator,1); auto f1=fit(d,c,s,estimator,0); set.A[s]=fc_signal(d,c,s,0,estimator,&f0); set.B[s]=fc_signal(d,c,s,1,estimator,&f1);}
    else {set.A[s]=fc_signal(d,c,s,0,estimator,nullptr);set.B[s]=fc_signal(d,c,s,1,estimator,nullptr);}
  }
  return set;
}

double metric(const FCSet& set, const std::vector<int>& edges) {
  return idiff(set.A,set.B,edges);
}

std::array<double,7> metrics(const Data& d,const Cell& c,int estimator,const std::vector<int>& edges){
  std::array<FVec,SUBJECTS> A,B;
  for(int s=0;s<SUBJECTS;++s){
    A[s]=fc_signal(d,c,s,0,estimator,nullptr); B[s]=fc_signal(d,c,s,1,estimator,nullptr);
  }
  return {idiff(A,B,edges),0,0,0,0,0,0};
}

std::array<double,2> run_metric(const Data& d,const Cell& c,int estimator,const std::vector<int>& edges){
  std::array<FVec,SUBJECTS> A,B;
  for(int s=0;s<SUBJECTS;++s){
    if(estimator>=1 && estimator<=4){auto f0=fit(d,c,s,estimator,1); auto f1=fit(d,c,s,estimator,0); A[s]=fc_signal(d,c,s,0,estimator,&f0); B[s]=fc_signal(d,c,s,1,estimator,&f1);}
    else {A[s]=fc_signal(d,c,s,0,estimator,nullptr);B[s]=fc_signal(d,c,s,1,estimator,nullptr);}
  }
  return {idiff(A,B,edges),0.0};
}

double median(std::vector<double> x){if(x.empty())return 0;std::sort(x.begin(),x.end());return x[x.size()/2];}
double quantile(std::vector<double> x,double q){if(x.empty())return 0;std::sort(x.begin(),x.end());const double pos=q*(x.size()-1);const std::size_t lo=static_cast<std::size_t>(pos);const std::size_t hi=std::min(lo+1,x.size()-1);return x[lo]+(pos-lo)*(x[hi]-x[lo]);}

void print_row(const Row& r){
  std::cout<<"G0ROW\t"<<r.cell<<'\t'<<r.rep<<'\t'<<r.P<<'\t'<<r.seed<<'\t'<<std::scientific<<std::setprecision(15)
           <<r.robs<<'\t'<<r.truth_x<<'\t'<<r.truth_xi<<'\t'<<r.e0<<'\t'<<r.et<<'\t'<<r.el<<'\t'<<r.eo<<'\t'<<r.n<<'\n';
}

int run(const Cell& c,int reps){
  std::cout<<"G0META\tcell\trep\tP\tseed\tR_obs\ttruth_x\ttruth_xi\tE0\tE_T\tE_L\tE_O\tN\n";
  std::vector<Row> rows; rows.reserve(reps);
  const auto edges=all_edges(c.P);
  for(int rep=0;rep<reps;++rep){
    const Data d=generate(c,rep);
    const FCSet truth_x_set=make_fcset(d,c,-1), truth_xi_set=make_fcset(d,c,-2);
    std::array<FCSet,5> estimates;
    for(int m=0;m<5;++m) estimates[m]=make_fcset(d,c,m);
    const double tx=metric(truth_x_set,edges), txi=metric(truth_xi_set,edges);
    const double e0=metric(estimates[0],edges), et=metric(estimates[1],edges), el=metric(estimates[2],edges), eo=metric(estimates[3],edges), nn=metric(estimates[4],edges);
    Row r{c.id,rep,c.P,static_cast<std::int64_t>(hash_cell(c,rep)),d.R_obs,tx,txi,e0,et,el,eo,nn};
    print_row(r); rows.push_back(r);
    for(int net=0;net<NETS;++net){const auto ne=net_edges(c.P,net);std::cout<<"G0NET\t"<<c.id<<'\t'<<rep<<'\t'<<net<<'\t'<<std::scientific<<std::setprecision(15)<<metric(truth_x_set,ne)<<'\t'<<metric(truth_xi_set,ne)<<'\t'<<metric(estimates[0],ne)<<'\t'<<metric(estimates[1],ne)<<'\t'<<metric(estimates[2],ne)<<'\t'<<metric(estimates[3],ne)<<'\t'<<metric(estimates[4],ne)<<'\n';}
  }
  const char* names[]={"E0","E_T","E_L","E_O","N"};
  std::cout<<"G0SUMMARY\tcell\tP\tmethod\ttruth\tmedian_bias_x\tiqr_bias_x\tmedian_bias_xi\tiqr_bias_xi\n";
  for(int m=0;m<5;++m){std::vector<double> bx,bxi;for(const auto&r:rows){double v=0.0;if(m==0)v=r.e0;else if(m==1)v=r.et;else if(m==2)v=r.el;else if(m==3)v=r.eo;else v=r.n;bx.push_back(v-r.truth_x);bxi.push_back(v-r.truth_xi);}std::cout<<"G0SUMMARY\t"<<c.id<<'\t'<<c.P<<'\t'<<names[m]<<"\tall\t"<<std::scientific<<std::setprecision(15)<<median(bx)<<'\t'<<quantile(bx,.75)-quantile(bx,.25)<<'\t'<<median(bxi)<<'\t'<<quantile(bxi,.75)-quantile(bxi,.25)<<'\n';}
  return 0;
}

std::vector<std::string> lines(const std::string& path){std::ifstream f(path);if(!f)throw std::runtime_error("cannot open "+path);std::vector<std::string> x;std::string l;while(std::getline(f,l))if(l.rfind("G0ROW",0)==0)x.push_back(l);return x;}
int compare(const std::string&a,const std::string&b){
  auto la=lines(a),lb=lines(b);if(la.size()!=lb.size())throw std::runtime_error("row count disagreement"); double max_abs=0,max_rel=0;std::size_t fields=0;
  for(std::size_t i=0;i<la.size();++i){std::istringstream sa(la[i]),sb(lb[i]);std::string ta,tb;std::getline(sa,ta,'\t');std::getline(sb,tb,'\t');if(ta!=tb)throw std::runtime_error("row tag disagreement"); std::string xa,xb; while(std::getline(sa,xa,'\t')&&std::getline(sb,xb,'\t')){const double va=std::stod(xa),vb=std::stod(xb);const double ad=std::abs(va-vb),rd=ad/std::max({std::abs(va),std::abs(vb),1e-300});max_abs=std::max(max_abs,ad);max_rel=std::max(max_rel,rd);++fields;}}
  std::cout<<"G0_AGREEMENT\trows="<<la.size()<<"\tfields="<<fields<<"\tmax_abs="<<std::scientific<<std::setprecision(15)<<max_abs<<"\tmax_rel="<<max_rel<<"\n";return max_rel<=1e-9?0:2;
}

} // namespace g0

int main(int argc,char**argv){
  try{
    if(argc==4&&std::string(argv[1])=="--compare")return g0::compare(argv[2],argv[3]);
    const char* ce=std::getenv("G0_CELL"); const char* re=std::getenv("G0_REPS");
    const int cell=ce?std::stoi(ce):0, reps=re?std::stoi(re):1;
    if(reps<1||reps>200)throw std::runtime_error("G0_REPS outside 1..200");
    const auto c=g0::cell_from_id(cell);
    std::cout<<"G0_CONFIG\tcell="<<c.id<<"\tP="<<c.P<<"\tr="<<c.r<<"\ta_i="<<c.a<<"\tR="<<c.R<<"\trho="<<c.rho<<"\treps="<<reps<<"\n";
    return g0::run(c,reps);
  }catch(const std::exception&e){std::cerr<<"G0_ERROR\t"<<e.what()<<'\n';return 2;}
}
