// C++23. Read the instrument's binary64 stream. The reference constructs
// the entire covariance independently of both streaming implementations.
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

using Real = long double;
using Vec = std::vector<Real>;
using Matrix = std::vector<Vec>;
struct Row { int group, tick; double y, a, r; };
struct Answer { Real mean, variance; Vec w; };

static void require(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

static Matrix covariance(const std::vector<Row>& rows, Real phi, Real d) {
    Matrix c(rows.size(), Vec(rows.size()));
    for (size_t i = 0; i < rows.size(); ++i) {
        auto x = rows[i];
        for (size_t j = 0; j <= i; ++j) {
            auto y = rows[j];
            if (x.group == y.group)
                c[i][j] = c[j][i] = d*x.a*y.a*std::pow(phi, x.tick-y.tick);
        }
        c[i][i] += x.r;
    }
    return c;
}

// Cholesky solve for C^-1 1. Positive private variances imply C > 0.
static Answer gls(Matrix c, const std::vector<Row>& rows) {
    int n = int(c.size());
    Vec w(n, 1);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            Real x = c[i][j];
            for (int k = 0; k < j; ++k) x -= c[i][k]*c[j][k];
            if (j == i) {
                require(x > 0, "pivot");
                c[i][i] = std::sqrt(x);
            } else {
                c[i][j] = x/c[j][j];
                w[i] -= c[i][j]*w[j];
            }
        }
        w[i] /= c[i][i];
    }
    for (int i = n-1; i >= 0; --i) {
        for (int j = i+1; j < n; ++j) w[i] -= c[j][i]*w[j];
        w[i] /= c[i][i];
    }
    Real v = 1/std::accumulate(w.begin(), w.end(), 0.L), m = 0;
    for (int i = 0; i < n; ++i) {
        w[i] *= v;
        m += w[i]*rows[i].y;
    }
    return {m,v,w};
}

static Real actual(const Matrix& c, const Vec& w) {
    Real v = 0;
    for (size_t i = 0; i < w.size(); ++i)
        v += w[i]*std::inner_product(w.begin(), w.end(), c[i].begin(), 0.L);
    return v;
}

struct Group {
    int tick = -1;
    double m = 0, z = 0, b = 0, v = 0, d = 0;
    void add(Row x, double y, double phi, double stationary) {
        if (tick < 0) {
            m = y; b = x.a; d = stationary; v = x.r;
        } else {
            double rho = std::pow(phi, x.tick-tick);
            double q = stationary*(1-rho)*(1+rho);
            double pred = rho*rho*d+q;
            v += b*b*d*(q/pred);
            b *= rho*d/pred;
            z *= rho;
            d = pred;
            double h = x.a-b, t = v+x.r, s = t+h*h*d, e = y-m-x.a*z;
            m += (v-b*h*d)/s*e;
            z += h*d/s*e;
            b = v > x.r ? x.a - (x.r/t)*h : b + (v/t)*h;
            v *= x.r/t;
            d *= t/s;
        }
        tick = x.tick;
    }
};

static Answer twin(const std::vector<Row>& rows, double phi, double d) {
    int n = int(rows.size());
    Answer out{0,0,Vec(n)};
    for (int basis = -1; basis < n; ++basis) {
        Group groups[4];
        for (int i = 0; i < n; ++i) {
            Row x = rows[i];
            groups[x.group-1].add(x, basis < 0 ? x.y : double(i == basis), phi, d);
        }
        double info = 0, score = 0;
        for (auto g : groups) if (g.tick >= 0) {
            double v = g.v+g.b*g.b*g.d;
            info += 1/v;
            score += g.m/v;
        }
        if (basis < 0) { out.mean = score/info; out.variance = 1/info; }
        else out.w[basis] = score/info;
    }
    return out;
}

struct Errors {
    Real sum = 0, weight = 0, mean = 0, truth = 0, optimum = 0;
    void check(const Answer& x, const Answer& ref, const Matrix& c) {
        auto update = [](Real& maximum, Real delta) {
            require(std::isfinite(delta), "nonfinite");
            maximum = std::max(maximum, std::abs(delta));
        };
        update(sum, std::accumulate(x.w.begin(), x.w.end(), 0.L)-1);
        for (size_t i = 0; i < x.w.size(); ++i) update(weight, x.w[i]-ref.w[i]);
        update(mean, x.mean-ref.mean);
        update(truth, x.variance/actual(c,x.w)-1);
        update(optimum, x.variance/ref.variance-1);
    }
    void report(const char* name) const {
        std::cout << name << " max sum=" << sum << " weight=" << weight
                  << " mean=" << mean << " relative_true=" << truth
                  << " relative_min=" << optimum << std::endl;
        require(std::max({sum,weight,mean,truth,optimum}) < 1e-9L, "invariant");
    }
};

static double bits() {
    std::int64_t raw;
    require(bool(std::cin >> raw), "missing bits");
    double x = std::bit_cast<double>(raw);
    require(std::isfinite(x), "invalid bits");
    return x;
}

static void witnesses() {
    // Best scalar pair at each step, including the true covariance with
    // the next reading. Earlier weights can change only by a common scale.
    std::vector<Row> rows;
    for (int i = 0; i < 40; ++i) rows.push_back({1,i,0,1,0.05});
    auto c = covariance(rows,0.9L,1);
    Vec w(rows.size());
    w[0] = 1;
    Real v = c[0][0];
    for (size_t i = 1; i < w.size(); ++i) {
        Real cross = std::inner_product(w.begin(),w.end(),c[i].begin(),0.L);
        Real k = (v-cross)/(v+c[i][i]-2*cross);
        for (auto& x : w) x *= 1-k;
        w[i] = k;
        v = (1-k)*v+k*cross;
    }
    auto opt = gls(c,rows);
    require(std::abs(v/actual(c,w)-1) < 1e-12L && v > opt.variance, "scalar loss");
    std::cout << "scalar u / joint u " << std::sqrt(v/opt.variance) << '\n';

    rows.resize(2);
    auto truth = covariance(rows,0.75L,1);
    for (Real phi : {0.L,0.5L,1.L}) {
        auto fit = twin(rows,phi,1);
        Real error = fit.variance-actual(truth,fit.w);
        require(phi < 0.75L ? error < 0 : error > 0, "phi direction");
    }
    // Equal marginal variances chosen to reproduce the late reuse warning.
    Real shared = 2*(1.096L*1.096L-0.858L*0.858L);
    for (auto& x : rows) x.r = double(2*0.858L*0.858L-shared);
    auto late = covariance(rows,1,shared);
    rows[1].group = 2;
    auto wrong = gls(covariance(rows,1,shared),rows);
    require(std::abs(std::sqrt(wrong.variance)-0.858L) < 1e-12L &&
            std::abs(std::sqrt(actual(late,wrong.w))-1.096L) < 1e-12L, "late reuse");
}

int main() {
    witnesses();
    Errors sio, cpp;
    std::string tag;
    while (std::cin >> tag && tag != "CASE") {} // compiler banner
    for (int id = 0; id < 98; ++id) {
        int got, n;
        require(tag == "CASE" && (std::cin >> got >> n) && got == id &&
                n == (id >= 96 ? 400 : 6+id%19), "case header");
        double phi = bits(), d = bits();
        std::vector<Row> rows(n);
        for (auto& x : rows) {
            std::cin >> x.group >> x.tick;
            x.y = bits(); x.a = bits(); x.r = bits();
            require(x.group >= 1 && x.group <= 4 && x.r > 0, "row");
        }
        require((std::cin >> tag) && tag == "RESULT", "result");
        Answer measured{bits(),bits(),Vec(n)};
        require(bits() >= 0, "rounding");
        for (auto& x : measured.w) x = bits();
        auto c = covariance(rows,phi,d);
        auto ref = gls(c,rows);
        sio.check(measured,ref,c);
        cpp.check(twin(rows,phi,d),ref,c);
        std::cin >> tag;
    }
    require(tag == "END", "truncated");
    sio.report("Sounio");
    cpp.report("C++23");
    std::cout << "98 CASES PASS\n";
}
