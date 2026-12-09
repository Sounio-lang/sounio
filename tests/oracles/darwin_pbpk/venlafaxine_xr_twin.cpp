// ADR-009 verified foreign reference: independent C++23 twin for the
// dissertation PBPK28 venlafaxine XR arm.
//
// This file is deliberately self-contained.  It does not include Sounio,
// JavaScript, or generated output, and was authored from the published gate
// contract and the PBPK28 equations.  The Sounio scenario remains the witness;
// this separate arithmetic/control-flow implementation is the foreign clock
// for the Cases 10-13 parity claim.

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>

namespace {

constexpr int N = 14;
constexpr double Dose = 75.0;
constexpr double Tau = 24.0;
constexpr double Ka = 0.63;
constexpr double FOral = 0.45;
constexpr double MatrixK = 0.199;
constexpr double MatrixN = 0.65;

struct Params {
  std::array<double, N> v;
  std::array<double, N> vf;
  std::array<double, N> kp;
  std::array<double, N> ps;
  std::array<double, N> q;
  double cl;
};

struct State {
  std::array<double, N> cv{};
  std::array<double, N> ct{};
  double gut = 0.0;
  double last_absorbed = 0.0;
  double last_formed = 0.0;
};

const Params Parent{
    {5.0, 1.8, 0.31, 1.45, 0.33, 1.1, 28.0, 20.0, 1.2, 3.6, 6.6,
     0.18, 0.09, 3.7},
    {1.000, 0.210, 0.160, 0.037, 0.262, 0.262, 0.040, 0.050, 0.024,
     0.019, 0.041, 0.282, 0.180, 0.050},
    {1.00, 4.20, 3.50, 1.20, 2.00, 2.80, 1.80, 1.20, 2.40, 1.50, 0.80,
     2.00, 1.60, 0.90},
    {0.0, 900.0, 600.0, 120.0, 200.0, 8000.0, 250.0, 80.0, 500.0,
     100.0, 40.0, 120.0, 80.0, 60.0},
    {350.0, 90.0, 74.0, 44.0, 16.0, 350.0, 42.0, 10.0, 55.0, 21.0,
     17.0, 10.0, 8.0, 13.0},
    57.0};

const Params Odv{
    Parent.v,
    Parent.vf,
    {1.00, 3.50, 3.00, 1.00, 1.60, 2.20, 1.40, 0.90, 2.00, 1.20, 0.70,
     1.60, 1.30, 0.70},
    {0.0, 700.0, 450.0, 90.0, 150.0, 6000.0, 200.0, 60.0, 400.0, 80.0,
     30.0, 100.0, 70.0, 50.0},
    Parent.q,
    28.0};

double matrix_fraction(double t) {
  if (t <= 0.0) return 0.0;
  return std::min(1.0, MatrixK * std::pow(t, MatrixN));
}

double matrix_step(double t, double dt) {
  return Dose * (matrix_fraction(t + dt) - matrix_fraction(t));
}

double organ_average(const State& s, const Params& p, int i) {
  return p.vf[i] * s.cv[i] + (1.0 - p.vf[i]) * s.ct[i];
}

double body_mass(const State& s, const Params& p) {
  double m = p.v[0] * s.cv[0];
  for (int i = 1; i < N; ++i) {
    m += p.v[i] * (p.vf[i] * s.cv[i] + (1.0 - p.vf[i]) * s.ct[i]);
  }
  return m;
}

double state_mass_delta(const State& a, const State& b, const Params& p) {
  double d = p.v[0] * std::abs(a.cv[0] - b.cv[0]);
  for (int i = 1; i < N; ++i) {
    d += p.v[i] * (p.vf[i] * std::abs(a.cv[i] - b.cv[i]) +
                   (1.0 - p.vf[i]) * std::abs(a.ct[i] - b.ct[i]));
  }
  return d;
}

// Fully coupled Crank-Nicolson PBPK28 step, reduced by the blood Schur
// complement.  The liver formation sink is included in both liver diagonal
// entries, so the returned removed mass is the exact ODV input for this step.
double cn_step(State& s, const Params& p, double input_rate, double dt,
               int sink_organ, double sink_cl) {
  const double h = 0.5 * dt;
  const bool has_sink = sink_organ >= 1 && sink_organ < N && sink_cl > 0.0;
  const double old_avg = has_sink ? organ_average(s, p, sink_organ) : 0.0;
  double sum_q = 0.0;
  for (int i = 1; i < N; ++i) sum_q += p.q[i];
  const double vb = p.v[0];
  const double big_s = h * (sum_q + p.cl) / vb;
  const double cb_old = s.cv[0];
  double rhs0 = (1.0 - big_s) * cb_old + dt * input_rate / vb;
  std::array<double, N> av{};
  std::array<double, N> bv{};
  std::array<double, N> at{};
  std::array<double, N> bt{};
  double sum_beta_a = 0.0;
  double sum_beta_b = 0.0;

  for (int i = 1; i < N; ++i) {
    const double vi = p.v[i];
    const double vv = std::max(vi * p.vf[i], 1.0e-30);
    const double vt = std::max(vi * (1.0 - p.vf[i]), 1.0e-30);
    const double ks = has_sink && i == sink_organ ? sink_cl / vi : 0.0;
    const double beta = h * p.q[i] / vb;
    const double gamma = h * p.q[i] / vv;
    const double pp = 1.0 + h * (p.q[i] + p.ps[i]) / vv + h * ks;
    const double qq = h * p.ps[i] / (vv * p.kp[i]);
    const double rr = h * p.ps[i] / vt;
    const double sb = 1.0 + h * p.ps[i] / (vt * p.kp[i]) + h * ks;
    const double det = pp * sb - qq * rr;
    rhs0 += beta * s.cv[i];
    const double rhs_v = gamma * cb_old +
        (1.0 - h * (p.q[i] + p.ps[i]) / vv - h * ks) * s.cv[i] +
        qq * s.ct[i];
    const double rhs_t = rr * s.cv[i] +
        (1.0 - h * p.ps[i] / (vt * p.kp[i]) - h * ks) * s.ct[i];
    av[i] = (sb * rhs_v + qq * rhs_t) / det;
    bv[i] = sb * gamma / det;
    at[i] = (rr * rhs_v + pp * rhs_t) / det;
    bt[i] = rr * gamma / det;
    sum_beta_a += beta * av[i];
    sum_beta_b += beta * bv[i];
  }

  const double cb_new = (rhs0 + sum_beta_a) / ((1.0 + big_s) - sum_beta_b);
  s.cv[0] = std::max(cb_new, 0.0);
  for (int i = 1; i < N; ++i) {
    s.cv[i] = std::max(av[i] + bv[i] * cb_new, 0.0);
    s.ct[i] = std::max(at[i] + bt[i] * cb_new, 0.0);
  }
  const double new_avg = has_sink ? organ_average(s, p, sink_organ) : 0.0;
  return has_sink ? h * sink_cl * (old_avg + new_avg) : 0.0;
}

struct CoupledState {
  State parent;
  State odv;
};

void coupled_step(CoupledState& s, double released, double dt) {
  s.parent.gut += released;
  const double absorbed = FOral * s.parent.gut * (1.0 - std::exp(-Ka * dt));
  s.parent.gut = std::max(0.0, s.parent.gut - absorbed);
  const double formed = cn_step(s.parent, Parent, absorbed / dt, dt, 1, 43.0);
  cn_step(s.odv, Odv, formed / dt, dt, 0, 0.0);
  s.parent.last_absorbed = absorbed;
  s.parent.last_formed = formed;
}

void advance_to(CoupledState& s, double& t, double target, double dt) {
  while (t + 1.0e-12 < target) {
    coupled_step(s, matrix_step(t, dt), dt);
    t += dt;
  }
}

void print_profile(const CoupledState& s, double t, double released) {
  std::cout << "VPARENT|t=" << t << '\n';
  for (int i = 0; i < N; ++i) {
    std::cout << "VPARENT|i=" << i << '\n';
    std::cout << "VPARENT|cv=" << s.parent.cv[i] << '\n';
    std::cout << "VPARENT|ct=" << s.parent.ct[i] << '\n';
    std::cout << "VPARENT|cavg=" << organ_average(s.parent, Parent, i) << '\n';
  }
  std::cout << "VODV|t=" << t << '\n';
  for (int i = 0; i < N; ++i) {
    std::cout << "VODV|i=" << i << '\n';
    std::cout << "VODV|cv=" << s.odv.cv[i] << '\n';
    std::cout << "VODV|ct=" << s.odv.ct[i] << '\n';
    std::cout << "VODV|cavg=" << organ_average(s.odv, Odv, i) << '\n';
  }
  std::cout << "VMATRIX|t=" << t << '\n';
  std::cout << "VMATRIX|rel=" << released << '\n';
  std::cout << "VMASS|p=" << body_mass(s.parent, Parent) << '\n';
  std::cout << "VMASS|o=" << body_mass(s.odv, Odv) << '\n';
}

struct Steady {
  double auc_parent;
  double auc_odv;
  double err_parent;
  double err_odv;
  double residual_parent;
  double residual_odv;
};

double regimen_release(int step, int steps_per_tau, double dt) {
  double released = 0.0;
  for (int k = 0; k < 10; ++k) {
    const int age_steps = step - k * steps_per_tau;
    if (age_steps >= 0) released += matrix_step(age_steps * dt, dt);
  }
  return released;
}

Steady steady_interval(double dt) {
  const int steps_per_tau = static_cast<int>(std::llround(Tau / dt));
  CoupledState s;
  for (int n = 0; n < 9 * steps_per_tau; ++n) {
    coupled_step(s, regimen_release(n, steps_per_tau, dt), dt);
  }
  const State parent_start = s.parent;
  const State odv_start = s.odv;
  double auc_p = 0.0;
  double auc_o = 0.0;
  double residual_p = 0.0;
  double residual_o = 0.0;
  const double h = 0.5 * dt;
  for (int n = 9 * steps_per_tau; n < 10 * steps_per_tau; ++n) {
    const double old_mp = body_mass(s.parent, Parent);
    const double old_mo = body_mass(s.odv, Odv);
    const double old_cb = s.parent.cv[0];
    const double old_co = s.odv.cv[0];
    coupled_step(s, regimen_release(n, steps_per_tau, dt), dt);
    auc_p += h * (old_cb + s.parent.cv[0]);
    auc_o += h * (old_co + s.odv.cv[0]);
    const double formed = s.parent.last_formed;
    const double absorbed = s.parent.last_absorbed;
    const double new_mp = body_mass(s.parent, Parent);
    const double new_mo = body_mass(s.odv, Odv);
    residual_p += std::abs(new_mp - (old_mp + absorbed -
        h * Parent.cl * (old_cb + s.parent.cv[0]) - formed));
    residual_o += std::abs(new_mo - (old_mo + formed -
        h * Odv.cl * (old_co + s.odv.cv[0])));
  }
  const double per_p = state_mass_delta(s.parent, parent_start, Parent);
  const double per_o = state_mass_delta(s.odv, odv_start, Odv);
  return {auc_p, auc_o,
          (residual_p + per_p) / Parent.cl + h * residual_p / Parent.v[0],
          (residual_p + per_p + residual_o + per_o) / Odv.cl +
              h * residual_o / Odv.v[0],
          residual_p, residual_o};
}

void print_steady(double dt) {
  const Steady iv = steady_interval(dt);
  const double ratio = iv.auc_odv / iv.auc_parent;
  const double clf = 43.0;
  const double v = Parent.v[1];
  const double vv = v * Parent.vf[1];
  const double vt = v * (1.0 - Parent.vf[1]);
  const double tau_t = Parent.ps[1] /
      (Parent.ps[1] / Parent.kp[1] + (clf / v) * vt);
  const double phi = (vv + vt * tau_t) / v;
  const double cf = (clf / Odv.cl) * (phi * Parent.q[1] /
      (Parent.q[1] + clf * phi));
  const double lo = std::max(0.0, (iv.auc_odv - iv.err_odv) /
      (iv.auc_parent + iv.err_parent));
  const double hi = iv.auc_parent - iv.err_parent <= 0.0
      ? std::numeric_limits<double>::infinity()
      : (iv.auc_odv + iv.err_odv) / (iv.auc_parent - iv.err_parent);
  const bool certified = iv.auc_parent > iv.err_parent && lo <= cf && cf <= hi;
  const double rel_err = std::abs(ratio - cf) / std::abs(cf) * 1.0e12;
  const double halfwidth = (std::isinf(hi) ? 1.0e300 : (hi - lo) * 0.5) /
      std::abs(cf) * 1.0e12;
  std::cout << "VSS|dt=" << dt << '\n';
  std::cout << "VSS|auc_parent=" << iv.auc_parent << '\n';
  std::cout << "VSS|auc_odv=" << iv.auc_odv << '\n';
  std::cout << "VSS|ratio=" << ratio << '\n';
  std::cout << "VSS|cf=" << cf << '\n';
  std::cout << "VSS|rel_err_cf_e12=" << rel_err << '\n';
  std::cout << "VSS|rel_halfwidth_e12=" << halfwidth << '\n';
  std::cout << "VSS|residual_mg_parent_e12=" << iv.residual_parent * 1.0e12 << '\n';
  std::cout << "VSS|residual_mg_odv_e12=" << iv.residual_odv * 1.0e12 << '\n';
  std::cout << "VSS|certified=" << (certified ? 1 : 0) << '\n';
  if (!certified) std::cerr << "C++23 twin failed its closed-form certification\n";
}

}  // namespace

int main() {
  std::cout << std::fixed << std::setprecision(6);
  std::cout << "DISSERTATION_PBPK28_VENLAFAXINE_PARITY_CPP23 v1\n";
  std::cout << "compartments=14\n";
  std::cout << "dt=0.5\n";
  std::cout << "dose_mg=75.0\n";
  std::cout << "matrix_n=0.65\n";
  std::cout << "matrix_k=0.199\n";
  std::cout << "F_oral_xr=0.45\n";
  std::cout << "ka_h_inv=0.63\n";
  std::cout << "integrator=fully_coupled_CN_27state_x2\n";
  std::cout << "drug=venlafaxine\n";
  std::cout << "release=korsmeyer_peppas\n";
  std::cout << "samples=12\n";
  std::cout << "formation=implicit_liver_sink\n";
  std::cout << "ratio_readout=ss_cavg_q24h_interval10\n";
  std::cout << "model=cpp23_independent\n";

  CoupledState s;
  double t = 0.0;
  constexpr std::array<double, 12> samples =
      {1.0, 2.0, 4.0, 6.0, 8.0, 12.0, 18.0, 24.0, 36.0, 48.0, 72.0, 96.0};
  for (const double target : samples) {
    advance_to(s, t, target, 0.5);
    print_profile(s, t, Dose * matrix_fraction(t));
  }
  print_steady(0.5);
  print_steady(0.25);
  std::cout << "DISSERTATION_PBPK28_VENLAFAXINE_PARITY_DONE\n";
  return 0;
}
