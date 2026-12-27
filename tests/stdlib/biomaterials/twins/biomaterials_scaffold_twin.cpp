// Independent C++23 reference twin for stdlib/biomaterials (Pitt 1981 / Wang-Pan 2008 + percolation + 4x4 epistemic safety).
// Compiled with: g++ -std=c++23 -O2 -Wall -Wextra -Werror
// Pass test_biomaterials_scaffold_e2e.sio stdout path as argv[1] to verify < 1e-12 relative parity across all 4 polymers.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numbers>
#include <string>

namespace {

enum class PolymerKind : int { PLLA = 0, PLGA_50_50 = 1, PLGA_75_25 = 2, PCL = 3 };

struct PolymerProps {
    PolymerKind kind;
    double unit_mass;
    double density;
    double k1;
    double k2;
    double d_eff0;
    double crystallinity0;
    double bulk_modulus;
    double mn_crit;
    double pka;
};

PolymerProps preset(PolymerKind k) {
    switch (k) {
        case PolymerKind::PLLA:
            return {k, 72.064, 1240.0, 3.5e-5, 2.2e-4, 0.040, 0.35, 3200.0, 8.0, 3.86};
        case PolymerKind::PLGA_50_50:
            return {k, 65.050, 1340.0, 1.4e-3, 1.4e-2, 0.050, 0.0, 2100.0, 6.0, 3.86};
        case PolymerKind::PLGA_75_25:
            return {k, 68.557, 1300.0, 4.0e-4, 3.6e-3, 0.045, 0.12, 2600.0, 6.5, 3.86};
        case PolymerKind::PCL:
            return {k, 114.14, 1145.0, 1.2e-5, 8.0e-5, 0.055, 0.45, 450.0, 8.0, 3.86};
    }
    return {k, 114.14, 1145.0, 1.2e-5, 8.0e-5, 0.055, 0.45, 450.0, 8.0, 3.86};
}

struct ScaffoldSpec {
    PolymerProps poly;
    double mn0;
    double mw0;
    double p0;
    double l_char;
    double tau_regen;
    double e_tissue_max;
    double e_load_min;
};

double solve_ph(double ca, double pka) {
    if (ca <= 0.0) return 7.4;
    const double ka = std::pow(10.0, -pka);
    const double kb = std::pow(10.0, -6.10);
    const double kw = 1.0e-14;
    const double btot = 0.0252;
    const double h0 = std::pow(10.0, -7.40);
    const double s_cat = btot * kb / (kb + h0) + kw / h0 - h0;

    double lo = -8.0, hi = 0.0;
    for (int it = 0; it < 80; ++it) {
        double mid = 0.5 * (lo + hi);
        double h = std::pow(10.0, mid);
        double f = h + s_cat - kw / h - btot * kb / (kb + h) - ca * ka / (ka + h);
        if (f > 0.0) hi = mid;
        else lo = mid;
    }
    return -0.5 * (lo + hi);
}

struct CoupledResult {
    double mn_end;
    double mw_end;
    double por_end;
    double max_mass_rel;
    double ph_min;
    double e_min;
};

CoupledResult simulate(const ScaffoldSpec& sp, double t_end, std::int64_t n_steps) {
    const double m_unit = sp.poly.unit_mass;
    const double m0 = (1.0 - sp.p0) * sp.poly.density;
    const double ctot0 = m0 / m_unit;
    const double dp0 = (sp.mn0 * 1000.0) / m_unit;
    const double ce0 = ctot0 * (1.0 - 1.0 / dp0);
    const double dt = t_end / static_cast<double>(n_steps);

    auto rhs = [&](double ce, double cs, double cm) -> std::array<double, 4> {
        double ce_c = std::min(std::max(0.0, ce), ce0);
        double cs_c = std::max(0.0, cs);
        double cm_c = std::max(0.0, cm);
        double p = std::clamp(1.0 - (1.0 - sp.p0) * (cs_c / ctot0), sp.p0, 0.9999);
        double ca = cm_c / std::max(p, 1.0e-4);
        double r_sciss = ce_c * (sp.poly.k1 + sp.poly.k2 * std::sqrt(ca));
        double s = std::max(0.0, 1.0 - ce_c / ce0);
        double f_rel = 2.8 * (std::pow(s, 1.15) + 0.02) * (cs_c / ctot0);
        double r_oligo = f_rel * r_sciss;
        double d_eff = sp.poly.d_eff0 * std::pow(p / sp.p0, 1.5);
        double k_diff = (std::numbers::pi * std::numbers::pi) * d_eff / (4.0 * sp.l_char * sp.l_char);
        double r_clear = k_diff * cm_c;
        return {-r_sciss, -r_oligo, r_oligo - r_clear, r_clear};
    };

    double ce = ce0, cs = ctot0, cm = 0.0, ccl = 0.0;
    double ph_min = 7.4, e_min = 1.0e18, max_mass_err = 0.0;
    double mn_end = sp.mn0, mw_end = sp.mw0, por_end = sp.p0;
    const double fc = std::clamp(sp.poly.mn_crit / sp.mn0, 0.05, 0.45);

    for (std::int64_t step = 0; step <= n_steps; ++step) {
        double t = static_cast<double>(step) * dt;
        double cs_frac = cs / ctot0;
        double p = 1.0 - (1.0 - sp.p0) * cs_frac;
        double s = std::max(0.0, 1.0 - ce / ce0);
        double mn_t = sp.mn0, mw_t = sp.mw0;
        if (step > 0) {
            mn_t = (sp.mn0 * cs_frac) / (1.0 + dp0 * s);
            double disp0 = sp.mw0 / sp.mn0;
            double disp_t = 2.0 + (disp0 - 2.0) * std::exp(-0.5 * dp0 * s);
            mw_t = disp_t * mn_t;
        }
        mn_end = mn_t;
        mw_end = mw_t;
        por_end = p;

        double solid_frac = std::max(0.0, 1.0 - p);
        double u = (mn_t / sp.mn0) - fc;
        double phi = (0.5 * (u + std::sqrt(u * u + 1.0e-6))) / (1.0 - fc);
        double e_scaf = sp.poly.bulk_modulus * solid_frac * solid_frac * ((phi > 0.0) ? std::pow(phi, 1.6) : 0.0);
        double e_tis = (t > 0.0) ? sp.e_tissue_max * (1.0 - std::exp(-std::pow(t / sp.tau_regen, 2.0))) : 0.0;
        e_min = std::min(e_min, e_scaf + e_tis);

        double ca = cm / std::max(p, 1.0e-4);
        ph_min = std::min(ph_min, solve_ph(ca, sp.poly.pka));

        double m_err = std::abs(m_unit * (cs + cm + ccl) - m0) / m0;
        max_mass_err = std::max(max_mass_err, m_err);
        if (step == n_steps) break;

        auto k1 = rhs(ce, cs, cm);
        auto k2 = rhs(ce + 0.5 * dt * k1[0], cs + 0.5 * dt * k1[1], cm + 0.5 * dt * k1[2]);
        auto k3 = rhs(ce + 0.5 * dt * k2[0], cs + 0.5 * dt * k2[1], cm + 0.5 * dt * k2[2]);
        auto k4 = rhs(ce + dt * k3[0], cs + dt * k3[1], cm + dt * k3[2]);
        const double w = dt / 6.0;
        ce  += w * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0]);
        cs  += w * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1]);
        cm  += w * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2]);
        ccl += w * (k1[3] + 2.0 * k2[3] + 2.0 * k3[3] + k4[3]);
    }

    return {mn_end, mw_end, por_end, max_mass_err, ph_min, e_min};
}

struct EpistemicOut {
    CoupledResult nom;
    double ph_low95;
    double e_low95;
    int verdict;
};

EpistemicOut evaluate_epistemic(const ScaffoldSpec& sp, double t_end, std::int64_t n_steps, std::array<double, 4> sigmas) {
    auto nom = simulate(sp, t_end, n_steps);
    std::array<double, 4> j_ph{}, j_e{};
    auto get_p = [&](int idx) {
        if (idx == 0) return sp.mn0;
        if (idx == 1) return sp.poly.k2;
        if (idx == 2) return sp.l_char;
        return sp.tau_regen;
    };
    auto perturb = [&](int idx, double d) {
        ScaffoldSpec out = sp;
        if (idx == 0) {
            double mn_new = out.mn0 + d;
            out.mw0 *= (mn_new / out.mn0);
            out.mn0 = mn_new;
        } else if (idx == 1) {
            out.poly.k2 += d;
        } else if (idx == 2) {
            out.l_char += d;
        } else {
            out.tau_regen += d;
        }
        return out;
    };
    for (int i = 0; i < 4; ++i) {
        double th = get_p(i);
        double h = std::max(1.0e-4 * std::abs(th), 1.0e-7);
        auto rp = simulate(perturb(i, h), t_end, n_steps);
        auto rm = simulate(perturb(i, -h), t_end, n_steps);
        j_ph[i] = (rp.ph_min - rm.ph_min) / (2.0 * h);
        j_e[i] = (rp.e_min - rm.e_min) / (2.0 * h);
    }
    double var_ph = 0.0, var_e = 0.0;
    for (int i = 0; i < 4; ++i) {
        double v = sigmas[i] * sigmas[i];
        var_ph += j_ph[i] * j_ph[i] * v;
        var_e += j_e[i] * j_e[i] * v;
    }
    constexpr double z95 = 1.6448536269514722;
    double ph_low95 = nom.ph_min - z95 * std::sqrt(var_ph);
    double e_low95 = nom.e_min - z95 * std::sqrt(var_e);
    int verdict = 0;
    if (nom.max_mass_rel > 1.0e-12) verdict = 4;
    else if (ph_low95 < 6.20) verdict = 1;
    else if (e_low95 < sp.e_load_min) verdict = 2;
    return {nom, ph_low95, e_low95, verdict};
}

struct DrugSpec {
    ScaffoldSpec sc;
    double dose;
    double f_burst;
    double k_burst;
    double d_drug0;
    double k_erode_max;
    double v_local;
    double v_plasma;
    double k_abs;
    double cl_sys;
    double mec_local;
    double mtc_local;
    double mtc_plasma;
    double t_early;
    double t_eff_s;
    double t_eff_e;
};

struct DrugSummary {
    double early_max;
    double late_max;
    double plasma_max;
    double win_min;
    double mass_rel;
};

DrugSummary simulate_drug(const DrugSpec& sp, double t_end, std::int64_t n_steps) {
    const double m_unit = sp.sc.poly.unit_mass;
    const double m0 = (1.0 - sp.sc.p0) * sp.sc.poly.density;
    const double ctot0 = m0 / m_unit;
    const double dp0 = (sp.sc.mn0 * 1000.0) / m_unit;
    const double ce0 = ctot0 * (1.0 - 1.0 / dp0);
    const double dt = t_end / static_cast<double>(n_steps);

    auto rhs = [&](const std::array<double, 9>& st) -> std::array<double, 9> {
        double ce_c = std::min(std::max(0.0, st[0]), ce0);
        double cs_c = std::max(0.0, st[1]);
        double cm_c = std::max(0.0, st[2]);
        double p = std::clamp(1.0 - (1.0 - sp.sc.p0) * (cs_c / ctot0), sp.sc.p0, 0.9999);
        double ca = cm_c / std::max(p, 1.0e-4);
        double r_sciss = ce_c * (sp.sc.poly.k1 + sp.sc.poly.k2 * std::sqrt(ca));
        double s = std::max(0.0, 1.0 - ce_c / ce0);
        double r_oligo = 2.8 * (std::pow(s, 1.15) + 0.02) * (cs_c / ctot0) * r_sciss;
        double d_eff_p = sp.sc.poly.d_eff0 * std::pow(p / sp.sc.p0, 1.5);
        double r_cl_p = ((std::numbers::pi * std::numbers::pi) * d_eff_p / (4.0 * sp.sc.l_char * sp.sc.l_char)) * cm_c;

        double mn_t = (sp.sc.mn0 * (cs_c / ctot0)) / (1.0 + dp0 * s);
        double arg = std::clamp((mn_t - 1.35 * sp.sc.poly.mn_crit) / (0.20 * sp.sc.poly.mn_crit), -60.0, 60.0);
        double s_erode = 1.0 / (1.0 + std::exp(arg));

        double ms = std::max(0.0, st[4]), mm = std::max(0.0, st[5]), ml = std::max(0.0, st[6]), mp = std::max(0.0, st[7]);
        double r_burst = sp.k_burst * ms;
        double r_diff = (sp.d_drug0 * std::pow(p / sp.sc.p0, 1.5) / (sp.sc.l_char * sp.sc.l_char)) * mm;
        double r_erode = (sp.k_erode_max * s_erode + 2.0 * (r_oligo / ctot0)) * mm;
        double r_abs = sp.k_abs * ml;
        double r_cl_s = (sp.cl_sys / sp.v_plasma) * mp;
        return {-r_sciss, -r_oligo, r_oligo - r_cl_p, r_cl_p, -r_burst, -(r_diff + r_erode), (r_burst + r_diff + r_erode - r_abs), (r_abs - r_cl_s), r_cl_s};
    };

    std::array<double, 9> st{ce0, ctot0, 0.0, 0.0, sp.f_burst * sp.dose, (1.0 - sp.f_burst) * sp.dose, 0.0, 0.0, 0.0};
    double c_early = 0.0, c_late = 0.0, c_pla = 0.0, c_win = 1.0e18, max_err = 0.0;
    bool win_seen = false;
    for (std::int64_t step = 0; step <= n_steps; ++step) {
        double t = static_cast<double>(step) * dt;
        double cl = st[6] / sp.v_local;
        double cp = st[7] / sp.v_plasma;
        if (t <= sp.t_early + 1.0e-12) c_early = std::max(c_early, cl);
        else c_late = std::max(c_late, cl);
        c_pla = std::max(c_pla, cp);
        if (t >= sp.t_eff_s - 1.0e-12 && t <= sp.t_eff_e + 1.0e-12) {
            c_win = win_seen ? std::min(c_win, cl) : cl;
            win_seen = true;
        }
        double d_tot = st[4] + st[5] + st[6] + st[7] + st[8];
        max_err = std::max(max_err, std::abs(d_tot - sp.dose) / sp.dose);
        if (step == n_steps) break;
        auto k1 = rhs(st);
        std::array<double, 9> s2{}, s3{}, s4{};
        for (int i = 0; i < 9; ++i) s2[i] = st[i] + 0.5 * dt * k1[i];
        auto k2 = rhs(s2);
        for (int i = 0; i < 9; ++i) s3[i] = st[i] + 0.5 * dt * k2[i];
        auto k3 = rhs(s3);
        for (int i = 0; i < 9; ++i) s4[i] = st[i] + dt * k3[i];
        auto k4 = rhs(s4);
        const double w = dt / 6.0;
        for (int i = 0; i < 9; ++i) st[i] += w * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
    }
    return {c_early, c_late, c_pla, win_seen ? c_win : 0.0, max_err};
}

struct DrugOut {
    DrugSummary nom;
    double early_u95;
    double late_u95;
    double plasma_u95;
    double win_l95;
    int verdict;
};

DrugOut evaluate_drug(const DrugSpec& sp, double t_end, std::int64_t n_steps, std::array<double, 4> sigmas) {
    auto nom = simulate_drug(sp, t_end, n_steps);
    std::array<double, 4> je{}, jl{}, jp{}, jw{};
    auto get_p = [&](int idx) {
        if (idx == 0) return sp.dose;
        if (idx == 1) return sp.sc.poly.k2;
        if (idx == 2) return sp.sc.l_char;
        return sp.cl_sys;
    };
    auto pert = [&](int idx, double d) {
        DrugSpec out = sp;
        if (idx == 0) out.dose += d;
        else if (idx == 1) out.sc.poly.k2 += d;
        else if (idx == 2) out.sc.l_char += d;
        else out.cl_sys += d;
        return out;
    };
    for (int i = 0; i < 4; ++i) {
        double th = get_p(i);
        double h = std::max(1.0e-4 * std::abs(th), 1.0e-7);
        auto rp = simulate_drug(pert(i, h), t_end, n_steps);
        auto rm = simulate_drug(pert(i, -h), t_end, n_steps);
        je[i] = (rp.early_max - rm.early_max) / (2.0 * h);
        jl[i] = (rp.late_max - rm.late_max) / (2.0 * h);
        jp[i] = (rp.plasma_max - rm.plasma_max) / (2.0 * h);
        jw[i] = (rp.win_min - rm.win_min) / (2.0 * h);
    }
    double ve = 0.0, vl = 0.0, vp = 0.0, vw = 0.0;
    for (int i = 0; i < 4; ++i) {
        double v = sigmas[i] * sigmas[i];
        ve += je[i] * je[i] * v;
        vl += jl[i] * jl[i] * v;
        vp += jp[i] * jp[i] * v;
        vw += jw[i] * jw[i] * v;
    }
    constexpr double z95 = 1.6448536269514722;
    double eu = nom.early_max + z95 * std::sqrt(ve);
    double lu = nom.late_max + z95 * std::sqrt(vl);
    double pu = nom.plasma_max + z95 * std::sqrt(vp);
    double wl = nom.win_min - z95 * std::sqrt(vw);
    int verdict = 0;
    if (nom.mass_rel > 1.0e-12) verdict = 5;
    else if (eu > sp.mtc_local) verdict = 1;
    else if (lu > sp.mtc_local || pu > sp.mtc_plasma) verdict = 2;
    else if (wl < sp.mec_local) verdict = 3;
    return {nom, eu, lu, pu, wl, verdict};
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) return 1;
    std::ifstream in(argv[1]);
    if (!in) return 2;

    std::map<std::string, double> sio;
    std::string line;
    while (std::getline(in, line)) {
        if ((line.rfind("BIO_", 0) == 0 && line.rfind("BIO_CASE=", 0) != 0) || line.rfind("DRUG_", 0) == 0) {
            auto eq = line.find('=');
            if (eq != std::string::npos) sio[line.substr(0, eq)] = std::stod(line.substr(eq + 1));
        }
    }

    struct CaseCfg {
        std::string tag;
        ScaffoldSpec spec;
        double t_end;
        std::int64_t n_steps;
        std::array<double, 4> sigmas;
        int expected_verdict;
    };

    std::array<CaseCfg, 5> cases{{
        {"PLLA", {preset(PolymerKind::PLLA), 120.0, 210.0, 0.70, 0.25, 35.0, 180.0, 50.0}, 180.0, 720, {6.0, 2.2e-5, 0.02, 4.0}, 0},
        {"PCL", {preset(PolymerKind::PCL), 80.0, 140.0, 0.60, 0.25, 35.0, 180.0, 25.0}, 180.0, 720, {4.0, 8.0e-6, 0.02, 4.0}, 0},
        {"PLGA7525", {preset(PolymerKind::PLGA_75_25), 70.0, 120.0, 0.70, 0.30, 30.0, 160.0, 10.0}, 120.0, 480, {3.5, 3.6e-4, 0.02, 3.0}, 0},
        {"PLGA5050_ACID", {preset(PolymerKind::PLGA_50_50), 55.0, 95.0, 0.70, 2.50, 30.0, 160.0, 20.0}, 90.0, 360, {2.5, 1.4e-3, 0.10, 3.0}, 1},
        {"PLGA5050_COLLAPSE", {preset(PolymerKind::PLGA_50_50), 35.0, 60.0, 0.75, 0.20, 56.0, 150.0, 40.0}, 120.0, 480, {2.0, 1.4e-3, 0.015, 5.0}, 2},
    }};

    double max_rel = 0.0;
    for (const auto& c : cases) {
        auto out = evaluate_epistemic(c.spec, c.t_end, c.n_steps, c.sigmas);
        if (out.verdict != c.expected_verdict) {
            std::cerr << "VERDICT MISMATCH " << c.tag << " cpp=" << out.verdict << " expected=" << c.expected_verdict << "\n";
            return 3;
        }
        if (out.nom.max_mass_rel > 1.0e-12 || sio["BIO_" + c.tag + "_MASS_REL"] > 1.0e-12) {
            std::cerr << "MASS BALANCE FAIL " << c.tag << "\n";
            return 4;
        }
        if (static_cast<int>(std::llround(sio["BIO_" + c.tag + "_VERDICT"])) != out.verdict) {
            std::cerr << "SIO VERDICT MISMATCH " << c.tag << "\n";
            return 5;
        }

        std::array<std::pair<std::string, double>, 7> metrics{{
            {"DEG_MN_END", out.nom.mn_end},
            {"DEG_MW_END", out.nom.mw_end},
            {"DEG_POR_END", out.nom.por_end},
            {"PH_MIN", out.nom.ph_min},
            {"PH_LOW95", out.ph_low95},
            {"E_MIN", out.nom.e_min},
            {"E_LOW95", out.e_low95},
        }};
        for (const auto& [mkey, cpp_val] : metrics) {
            std::string full_k = "BIO_" + c.tag + "_" + mkey;
            double sio_val = sio.at(full_k);
            double rel = std::abs(cpp_val - sio_val) / std::max(1.0e-12, std::abs(cpp_val));
            max_rel = std::max(max_rel, rel);
            if (rel >= 1.0e-12) {
                std::cerr << "MISMATCH " << full_k << " cpp=" << std::setprecision(17) << cpp_val
                          << " sio=" << sio_val << " rel=" << rel << "\n";
                return 6;
            }
        }
        std::cout << "CPP_CASE " << c.tag
                  << " Mn_end=" << std::fixed << std::setprecision(4) << out.nom.mn_end
                  << " pH_min=" << out.nom.ph_min << " (low95=" << out.ph_low95 << ")"
                  << " E_min=" << out.nom.e_min << " (low95=" << out.e_low95 << ")"
                  << " verdict=" << out.verdict << "\n";
    }

    struct DrugCfg {
        std::string tag;
        DrugSpec spec;
        std::array<double, 4> sigmas;
        int expected_verdict;
    };

    std::array<DrugCfg, 4> dcases{{
        {"SAFE",  {{preset(PolymerKind::PLGA_75_25), 70.0, 120.0, 0.70, 0.25, 30.0, 160.0, 10.0}, 28.0, 0.10, 2.0, 0.0025, 0.05, 0.05, 3.0, 0.8, 12.0, 4.0, 65.0, 0.50, 3.0, 1.0, 28.0}, {1.2, 3.6e-4, 0.012, 0.8}, 0},
        {"BURST", {{preset(PolymerKind::PLGA_75_25), 70.0, 120.0, 0.70, 0.25, 30.0, 160.0, 10.0}, 28.0, 0.45, 3.0, 0.0025, 0.05, 0.05, 3.0, 0.8, 12.0, 4.0, 65.0, 0.50, 3.0, 1.0, 28.0}, {1.2, 3.6e-4, 0.012, 0.8}, 1},
        {"LATE",  {{preset(PolymerKind::PLGA_75_25), 90.0, 155.0, 0.70, 0.50, 30.0, 160.0, 10.0}, 50.0, 0.05, 2.0, 0.0010, 0.85, 0.05, 3.0, 0.8, 12.0, 4.0, 65.0, 0.50, 3.0, 1.0, 28.0}, {2.5, 3.6e-4, 0.025, 0.8}, 2},
        {"SUB",   {{preset(PolymerKind::PLLA),       120.0,210.0, 0.70, 0.25, 35.0, 180.0, 50.0}, 6.0,  0.08, 2.0, 0.0010, 0.05, 0.05, 3.0, 0.8, 12.0, 4.0, 65.0, 0.50, 3.0, 1.0, 28.0}, {0.3, 2.2e-5, 0.012, 0.8}, 3},
    }};

    for (const auto& dc : dcases) {
        auto out = evaluate_drug(dc.spec, 60.0, 480, dc.sigmas);
        if (out.verdict != dc.expected_verdict) {
            std::cerr << "DRUG VERDICT MISMATCH " << dc.tag << " cpp=" << out.verdict << " exp=" << dc.expected_verdict << "\n";
            return 7;
        }
        if (out.nom.mass_rel > 1.0e-12 || sio["DRUG_" + dc.tag + "_MASS_REL"] > 1.0e-12) {
            std::cerr << "DRUG MASS BALANCE FAIL " << dc.tag << "\n";
            return 8;
        }
        if (static_cast<int>(std::llround(sio["DRUG_" + dc.tag + "_VERDICT"])) != out.verdict) {
            std::cerr << "DRUG SIO VERDICT MISMATCH " << dc.tag << "\n";
            return 9;
        }
        std::array<std::pair<std::string, double>, 8> dmetrics{{
            {"EARLY", out.nom.early_max}, {"EARLY_U95", out.early_u95},
            {"LATE", out.nom.late_max}, {"LATE_U95", out.late_u95},
            {"PLASMA", out.nom.plasma_max}, {"PLASMA_U95", out.plasma_u95},
            {"WIN_MIN", out.nom.win_min}, {"WIN_L95", out.win_l95},
        }};
        for (const auto& [mk, cv] : dmetrics) {
            std::string fk = "DRUG_" + dc.tag + "_" + mk;
            double sv = sio.at(fk);
            double rel = std::abs(cv - sv) / std::max(1.0e-12, std::abs(cv));
            max_rel = std::max(max_rel, rel);
            if (rel >= 1.0e-12) {
                std::cerr << "MISMATCH " << fk << " cpp=" << std::setprecision(17) << cv << " sio=" << sv << " rel=" << rel << "\n";
                return 10;
            }
        }
        std::cout << "CPP_DRUG " << dc.tag
                  << " early_u95=" << std::fixed << std::setprecision(4) << out.early_u95
                  << " late_u95=" << out.late_u95
                  << " plasma_u95=" << out.plasma_u95
                  << " win_l95=" << out.win_l95
                  << " verdict=" << out.verdict << "\n";
    }

    std::cout << "BIOMATERIALS_CPP23_TWIN_PARITY_PASS max_rel_delta="
              << std::scientific << std::setprecision(3) << max_rel << "\n";
    return 0;
}
