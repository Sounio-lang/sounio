// Small arithmetic fixtures. Binary64 model with independent exact rational references.
// This file is self-contained and uses only the C++23 standard library.

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <compare>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <functional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

class BigInt {
    static constexpr std::uint32_t base = 1000000000U;
    bool negative_ = false;
    std::vector<std::uint32_t> limbs_;

    void trim() {
        while (!limbs_.empty() && limbs_.back() == 0) limbs_.pop_back();
        if (limbs_.empty()) negative_ = false;
    }

    static int abs_compare(const BigInt& x, const BigInt& y) {
        if (x.limbs_.size() != y.limbs_.size())
            return x.limbs_.size() < y.limbs_.size() ? -1 : 1;
        for (std::size_t i = x.limbs_.size(); i-- > 0;) {
            if (x.limbs_[i] != y.limbs_[i])
                return x.limbs_[i] < y.limbs_[i] ? -1 : 1;
        }
        return 0;
    }

    static BigInt abs_add(const BigInt& x, const BigInt& y) {
        BigInt out;
        const std::size_t n = std::max(x.limbs_.size(), y.limbs_.size());
        out.limbs_.resize(n);
        std::uint64_t carry = 0;
        for (std::size_t i = 0; i < n; ++i) {
            const std::uint64_t sum = carry + (i < x.limbs_.size() ? x.limbs_[i] : 0)
                + (i < y.limbs_.size() ? y.limbs_[i] : 0);
            out.limbs_[i] = static_cast<std::uint32_t>(sum % base);
            carry = sum / base;
        }
        if (carry) out.limbs_.push_back(static_cast<std::uint32_t>(carry));
        return out;
    }

    // Requires |x| >= |y|.
    static BigInt abs_sub(const BigInt& x, const BigInt& y) {
        BigInt out;
        out.limbs_.resize(x.limbs_.size());
        std::int64_t borrow = 0;
        for (std::size_t i = 0; i < x.limbs_.size(); ++i) {
            std::int64_t value = static_cast<std::int64_t>(x.limbs_[i])
                - (i < y.limbs_.size() ? y.limbs_[i] : 0) - borrow;
            if (value < 0) {
                value += base;
                borrow = 1;
            } else {
                borrow = 0;
            }
            out.limbs_[i] = static_cast<std::uint32_t>(value);
        }
        out.trim();
        return out;
    }

public:
    BigInt() = default;

    explicit BigInt(std::uint64_t value) {
        while (value) {
            limbs_.push_back(static_cast<std::uint32_t>(value % base));
            value /= base;
        }
    }

    static BigInt from_signed(std::int64_t value) {
        if (value >= 0) return BigInt(static_cast<std::uint64_t>(value));
        BigInt out(static_cast<std::uint64_t>(-(value + 1)) + 1);
        out.negative_ = true;
        return out;
    }

    static BigInt pow2(unsigned bits) {
        BigInt out(1);
        for (unsigned i = 0; i < bits; ++i) out *= 2U;
        return out;
    }

    bool is_zero() const { return limbs_.empty(); }
    bool negative() const { return negative_; }

    friend int compare_to(const BigInt& x, const BigInt& y) {
        if (x.negative_ != y.negative_) return x.negative_ ? -1 : 1;
        const int magnitude = abs_compare(x, y);
        return x.negative_ ? -magnitude : magnitude;
    }

    BigInt operator-() const {
        BigInt out = *this;
        if (!out.is_zero()) out.negative_ = !out.negative_;
        return out;
    }

    friend BigInt operator+(const BigInt& x, const BigInt& y) {
        if (x.negative_ == y.negative_) {
            BigInt out = abs_add(x, y);
            out.negative_ = x.negative_;
            return out;
        }
        const int cmp = abs_compare(x, y);
        if (cmp == 0) return BigInt();
        BigInt out = cmp > 0 ? abs_sub(x, y) : abs_sub(y, x);
        out.negative_ = cmp > 0 ? x.negative_ : y.negative_;
        return out;
    }

    friend BigInt operator-(const BigInt& x, const BigInt& y) { return x + (-y); }

    friend BigInt operator*(const BigInt& x, const BigInt& y) {
        if (x.is_zero() || y.is_zero()) return BigInt();
        BigInt out;
        out.limbs_.assign(x.limbs_.size() + y.limbs_.size(), 0);
        for (std::size_t i = 0; i < x.limbs_.size(); ++i) {
            std::uint64_t carry = 0;
            for (std::size_t j = 0; j < y.limbs_.size(); ++j) {
                const std::uint64_t cur = out.limbs_[i + j]
                    + static_cast<std::uint64_t>(x.limbs_[i]) * y.limbs_[j] + carry;
                out.limbs_[i + j] = static_cast<std::uint32_t>(cur % base);
                carry = cur / base;
            }
            std::size_t k = i + y.limbs_.size();
            while (carry) {
                const std::uint64_t cur = out.limbs_[k] + carry;
                out.limbs_[k] = static_cast<std::uint32_t>(cur % base);
                carry = cur / base;
                ++k;
                if (k == out.limbs_.size() && carry) out.limbs_.push_back(0);
            }
        }
        out.negative_ = x.negative_ != y.negative_;
        out.trim();
        return out;
    }

    BigInt& operator*=(std::uint32_t value) {
        if (is_zero() || value == 1) return *this;
        if (value == 0) {
            limbs_.clear();
            negative_ = false;
            return *this;
        }
        std::uint64_t carry = 0;
        for (auto& limb : limbs_) {
            const std::uint64_t cur = static_cast<std::uint64_t>(limb) * value + carry;
            limb = static_cast<std::uint32_t>(cur % base);
            carry = cur / base;
        }
        if (carry) limbs_.push_back(static_cast<std::uint32_t>(carry));
        return *this;
    }

    long double to_long_double() const {
        long double value = 0;
        for (std::size_t i = limbs_.size(); i-- > 0;)
            value = value * static_cast<long double>(base) + limbs_[i];
        return negative_ ? -value : value;
    }
};

class Rational {
    BigInt numerator_;
    BigInt denominator_;

    static int compare(const Rational& x, const Rational& y) {
        const BigInt left = x.numerator_ * y.denominator_;
        const BigInt right = y.numerator_ * x.denominator_;
        return compare_to(left, right);
    }

public:
    Rational() : numerator_(0), denominator_(1) {}
    explicit Rational(BigInt numerator) : numerator_(std::move(numerator)), denominator_(1) {}
    Rational(BigInt numerator, BigInt denominator)
        : numerator_(std::move(numerator)), denominator_(std::move(denominator)) {
        assert(!denominator_.is_zero());
        if (denominator_.negative()) {
            denominator_ = -denominator_;
            numerator_ = -numerator_;
        }
    }

    explicit Rational(std::uint64_t value) : numerator_(value), denominator_(1) {}

    static Rational from_double(double value) {
        assert(std::isfinite(value));
        const std::uint64_t bits = [&] {
            std::uint64_t out;
            static_assert(sizeof out == sizeof value);
            std::memcpy(&out, &value, sizeof out);
            return out;
        }();
        const bool negative = (bits >> 63) != 0;
        const std::uint64_t exponent = (bits >> 52) & 0x7ffU;
        const std::uint64_t fraction = bits & ((std::uint64_t{1} << 52) - 1);
        std::uint64_t mantissa;
        int shift;
        if (exponent == 0) {
            mantissa = fraction;
            shift = -1074;
        } else {
            mantissa = (std::uint64_t{1} << 52) | fraction;
            shift = static_cast<int>(exponent) - 1023 - 52;
        }
        BigInt numerator(mantissa);
        BigInt denominator(1);
        if (shift >= 0) numerator = numerator * BigInt::pow2(static_cast<unsigned>(shift));
        else denominator = BigInt::pow2(static_cast<unsigned>(-shift));
        if (negative) numerator = -numerator;
        return Rational(std::move(numerator), std::move(denominator));
    }

    bool is_zero() const { return numerator_.is_zero(); }
    long double to_long_double() const {
        return numerator_.to_long_double() / denominator_.to_long_double();
    }

    friend Rational operator-(const Rational& x) { return Rational(-x.numerator_, x.denominator_); }
    friend Rational operator+(const Rational& x, const Rational& y) {
        return Rational(x.numerator_ * y.denominator_ + y.numerator_ * x.denominator_,
                        x.denominator_ * y.denominator_);
    }
    friend Rational operator-(const Rational& x, const Rational& y) { return x + (-y); }
    friend Rational operator*(const Rational& x, const Rational& y) {
        return Rational(x.numerator_ * y.numerator_, x.denominator_ * y.denominator_);
    }
    friend Rational operator/(const Rational& x, const Rational& y) {
        assert(!y.numerator_.is_zero());
        return Rational(x.numerator_ * y.denominator_, x.denominator_ * y.numerator_);
    }
    friend Rational abs(const Rational& x) { return x.numerator_.negative() ? -x : x; }
    friend bool operator<=(const Rational& x, const Rational& y) { return compare(x, y) <= 0; }
    friend bool operator<(const Rational& x, const Rational& y) { return compare(x, y) < 0; }
    friend bool operator>=(const Rational& x, const Rational& y) { return compare(x, y) >= 0; }
    friend bool operator>(const Rational& x, const Rational& y) { return compare(x, y) > 0; }
};

std::string format_g(double value, int precision) {
    std::ostringstream out;
    out << std::defaultfloat << std::setprecision(precision) << value;
    return out.str();
}

struct Unavailable : std::runtime_error {
    explicit Unavailable(const char* message) : std::runtime_error(message) {}
};

double outward(double value, double direction, bool exact_zero = false) {
    if (exact_zero) return 0.0;
    const double stepped = std::nextafter(value, direction);
    if (!std::isfinite(value) || !std::isfinite(stepped)) throw Unavailable("range");
    if (value == 0.0 && std::signbit(value) != std::signbit(direction)) return 0.0;
    return stepped;
}

struct B {
    double l;
    double h;

    B operator-() const { return {-h, -l}; }
    B operator+(const B& other) const {
        return {outward(l + other.l, -std::numeric_limits<double>::infinity(), l == -other.l),
                outward(h + other.h, std::numeric_limits<double>::infinity(), h == -other.h)};
    }
    B operator-(const B& other) const { return *this + -other; }
    B operator*(const B& other) const {
        const std::array<double, 4> values = {l * other.l, l * other.h, h * other.l, h * other.h};
        const std::array<bool, 4> exact = {l == 0 || other.l == 0, l == 0 || other.h == 0,
                                           h == 0 || other.l == 0, h == 0 || other.h == 0};
        double low = std::numeric_limits<double>::infinity();
        double high = -std::numeric_limits<double>::infinity();
        for (std::size_t i = 0; i < values.size(); ++i) {
            low = std::min(low, outward(values[i], -std::numeric_limits<double>::infinity(), exact[i]));
            high = std::max(high, outward(values[i], std::numeric_limits<double>::infinity(), exact[i]));
        }
        return {low, high};
    }
    B operator/(const B& other) const {
        if (other.l <= 0) throw Unavailable("denominator");
        return *this * B{outward(1 / other.h, -std::numeric_limits<double>::infinity()),
                         outward(1 / other.l, std::numeric_limits<double>::infinity())};
    }
    B root() const {
        if (l < 0) throw Unavailable("sqrt");
        return {outward(std::sqrt(l), -std::numeric_limits<double>::infinity(), l == 0),
                outward(std::sqrt(h), std::numeric_limits<double>::infinity(), h == 0)};
    }
};

B pt(double value) { return {value, value}; }

B le(const B& a, const B& b, const std::function<B()>& yes, const std::function<B()>& no) {
    if (a.h <= b.l) return yes();
    if (b.h < a.l) return no();
    const B x = yes();
    const B y = no();
    return {std::min(x.l, y.l), std::max(x.h, y.h)};
}

B eq(const B& a, const B& b, const std::function<B()>& yes, const std::function<B()>& no) {
    return le(a, b, [&] { return le(b, a, yes, no); }, no);
}

double width(double m, const B& box) {
    return std::max(outward(m - box.l, std::numeric_limits<double>::infinity(), m == box.l),
                    outward(box.h - m, std::numeric_limits<double>::infinity(), m == box.h));
}

const B Z = pt(0.0);
const B O = pt(1.0);
const B T = pt(2.0);
constexpr double CUT = 1e-7;

void report(const std::string& name, double m, const Rational& ref, const B& box,
            const std::string& path) {
    const double a = width(m, box);
    const Rational error = abs(Rational::from_double(m) - ref);
    assert(Rational::from_double(box.l) <= ref && ref <= Rational::from_double(box.h));
    assert(error <= Rational::from_double(a));
    const std::string ratio = error.is_zero() ? "exact"
        : format_g(static_cast<double>((Rational::from_double(a) / error).to_long_double()), 5);
    std::cout << std::left << std::setw(20) << name << ' ' << std::setw(17) << path << ' '
              << format_g(m, 16) << ' ' << format_g(static_cast<double>(error.to_long_double()), 6) << ' '
              << format_g(a, 6) << ' ' << ratio << '\n';
}

Rational q(double value) { return Rational::from_double(value); }
Rational q_uint(std::uint64_t value) { return Rational(value); }
Rational max_rat(const Rational& x, const Rational& y) { return x < y ? y : x; }

void seq(const std::string& name, double a, double b, double x, double y,
         bool shared = true, bool duplicate = false, bool mismatch = false) {
    const double vx0 = a * a, vy0 = b * b;
    const double c0 = shared ? a * b : 0.0;
    const double scale0 = std::max(vx0, vy0);
    const double v0 = vy0 / scale0, s0 = c0 / scale0;
    const double d0 = vx0 / scale0 + v0 - 2 * s0;
    double w0;
    std::string path;
    if (d0 <= CUT) {
        const double sd = std::sqrt(scale0);
        const double delta = (b - a) / sd;
        const double den = delta * delta;
        assert(shared);
        w0 = den ? (b / sd) * delta / den : 0.5;
        path = den ? "diff" : "tie";
    } else if (vx0 == c0) {
        w0 = 1.0;
        path = "endpoint";
    } else {
        w0 = (v0 - s0) / d0;
        path = "direct";
    }
    const double m0 = w0 * x + (1 - w0) * y;

    const Rational A = q(a), B0 = q(b), C = shared ? A * B0 : q_uint(0);
    const Rational D = A * A + B0 * B0 - q_uint(2) * C;
    const bool direct = D > q(CUT) * max_rat(A * A, B0 * B0);
    const std::string target = direct ? "direct" : (D.is_zero() ? "tie" : "diff");
    assert(((path == "direct") != direct) == mismatch);
    const Rational W = D.is_zero() ? Rational(BigInt(1), BigInt(2)) : (B0 * B0 - C) / D;
    const Rational ref = W * q(x) + (Rational(q_uint(1)) - W) * q(y);

    const B aa = pt(a), bb = pt(b);
    const B vx = aa * aa, vy = bb * bb;
    B c;
    if (duplicate) c = Z + (Z + O * O * pt(1));
    else c = shared ? (Z + aa * bb) + Z : Z;
    const B scale = le(vx, vy, [&] { return vy; }, [&] { return vx; });
    const B v = vy / scale, s = c / scale;
    const B d = vx / scale + v - T * s;

    const auto difference = [&] {
        const B delta = (bb - aa) / scale.root();
        const B den = (Z + delta * delta) + Z;
        const B num = (Z + bb / scale.root() * delta) + Z;
        const auto tie = [&] {
            B numer = Z, denom = Z;
            if (duplicate) {
                const B diff = O - O;
                numer = numer + -(O * diff);
                denom = denom + diff * diff;
            } else {
                const std::array<B, 2> left = {O, Z}, right = {Z, O};
                for (std::size_t i = 0; i < 2; ++i) {
                    const B diff = left[i] - right[i];
                    numer = numer + -(right[i] * diff);
                    denom = denom + diff * diff;
                }
            }
            return eq(denom, Z, [&] { return pt(.5); }, [&] { return numer / denom; });
        };
        return eq(den, Z, tie, [&] { return num / den; });
    };
    const B w = le(d, pt(CUT), difference, [&] {
        return eq(vx, c, [&] { return O; }, [&] { return (v - s) / d; });
    });
    report(name, m0, ref, w * pt(x) + (O - w) * pt(y), path + "/" + target);
}

void correction(double a, double b, double c, double x, double y, double z, const std::string& name) {
    const double vx0 = a * a, vy0 = b * b, vc0 = c * c;
    double m0;
    Rational ref;
    if (!vx0 || !vy0) {
        m0 = !vx0 ? x : y;
        ref = q(m0);
    } else {
        const double s0 = std::min({vx0, vy0, vc0});
        const double i0 = s0 / vx0, j0 = s0 / vy0, k0 = s0 / vc0;
        const double d0 = i0 + j0 - k0;
        m0 = i0 / d0 * x + j0 / d0 * y - k0 / d0 * z;
        const Rational i = Rational(q_uint(1)) / (q(a) * q(a));
        const Rational j = Rational(q_uint(1)) / (q(b) * q(b));
        const Rational k = Rational(q_uint(1)) / (q(c) * q(c));
        ref = (i * q(x) + j * q(y) - k * q(z)) / (i + j - k);
    }

    const B vx = pt(a) * pt(a), vy = pt(b) * pt(b), vc = pt(c) * pt(c);
    const auto formula = [&] {
        const auto low = [](const B& p, const B& qv) {
            return le(p, qv, [&] { return p; }, [&] { return qv; });
        };
        const B s = low(vc, low(vx, vy));
        const B i = s / vx, j = s / vy, k = s / vc;
        const B d = i + j - k;
        return i / d * pt(x) + j / d * pt(y) + -(k / d) * pt(z);
    };
    const B box = eq(vx, Z, [&] { return pt(x); }, [&] {
        return eq(vy, Z, [&] { return pt(y); }, formula);
    });
    report(name, m0, ref, box, "correction");
}

void joint(const std::string& name, double a, double b, double c, double x, double y) {
    const double u0 = std::sqrt(a * a), v0 = std::sqrt(b * b);
    const double off0 = c / u0 / v0;
    double p0 = a * a / u0 / u0, r0 = b * b / v0 / v0;
    double co0 = 1.0, sn0 = 0.0;
    if (off0 > 2.3e-16) {
        const double tau = (r0 - p0) / (2 * off0);
        const double t = (tau < 0 ? -1.0 : 1.0) / (std::abs(tau) + std::sqrt(1 + tau * tau));
        co0 = 1 / std::sqrt(1 + t * t);
        sn0 = t * co0;
        p0 = p0 - t * off0;
        r0 = r0 + t * off0;
    }
    assert(std::min(p0, r0) > 0);

    const auto mean_double = [](double u, double v, double small, double co, double sn,
                                double p, double r, double x, double y) {
        const double aa = small / u, bb = small / v;
        const double P = co * aa - sn * bb, R = sn * aa + co * bb;
        const double i = P / p, j = R / r;
        const double total = i * P + j * R;
        const double w = (i * co * aa + j * sn * aa) / total;
        const double z = (i * (-sn) * bb + j * co * bb) / total;
        return w * x + z * y;
    };
    const auto mean = [](const B& u, const B& v, const B& small, const B& co, const B& sn,
                         const B& p, const B& r, const B& x, const B& y) {
        const B aa = small / u, bb = small / v;
        B P = Z + co * aa + (-sn) * bb;
        B R = Z + sn * aa + co * bb;
        const B i = P / p, j = R / r;
        const B total = Z + i * P + j * R;
        const B w = (Z + i * co * aa + j * sn * aa) / total;
        const B z = (Z + i * (-sn) * bb + j * co * bb) / total;
        return Z + w * x + z * y;
    };
    const double m0 = mean_double(u0, v0, std::min(u0, v0), co0, sn0, p0, r0, x, y);

    const Rational A = q(a) * q(a), B0 = q(b) * q(b), C = q(c);
    assert(A * B0 > C * C && (C.is_zero() || C > q(2.3e-16) * q(a) * q(b)));
    const Rational ref = ((B0 - C) * q(x) + (A - C) * q(y)) / (A + B0 - q_uint(2) * C);
    const B u = pt(a) * pt(a), v = pt(b) * pt(b);
    const B ur = u.root(), vr = v.root();
    const B h = (Z + O * pt(c)) + Z;
    const B normalized_h = h / vr / ur;
    const B small = le(ur, vr, [&] { return ur; }, [&] { return vr; });
    B co, sn, p, r;
    if (normalized_h.h <= 2.3e-16) {
        co = O; sn = Z; p = O; r = O;
    } else {
        assert(normalized_h.l > 2.3e-16);
        const B tau = (O - O) / (T * normalized_h);
        const B t = O / (tau + (O + tau * tau).root());
        co = O / (O + t * t).root();
        sn = t * co;
        p = O - t * normalized_h;
        r = O + t * normalized_h;
    }
    const B box = mean(ur, vr, small, co, sn, p, r, pt(x), pt(y));
    report(name, m0, ref, box, "joint2");
}

template <typename Function>
void refuse(const std::string& name, Function&& function) {
    try {
        function();
    } catch (const Unavailable& error) {
        std::cout << name << " NOT ESTABLISHED " << error.what() << '\n';
        return;
    }
    assert(false && "expected unavailable fixture");
}

void endpoint() {
    const B vx = O * O, vy = T * T, c = (Z + O * O) + Z;
    const B v = vy / vy, s = c / vy, d = vx / vy + v - T * s;
    assert(d.l > CUT);
    const B w = eq(vx, c, [&] { return O; }, [&] { return (v - s) / d; });
    report("endpoint", 7.0, q(7), w * pt(7) + (O - w) * pt(3), "vx=c");
}

void nested() {
    const Rational left = q_uint(1) + Rational(BigInt(1), BigInt::pow2(54));
    const Rational right = q_uint(1) - Rational(BigInt(1), BigInt::pow2(54));
    const Rational w(BigInt::pow2(24));
    const Rational target = w * left + (q_uint(1) - w) * right;
    const double m = 1.0;
    double a = 0.0;
    for (const Rational& k : {q_uint(1) - w, w}) {
        a = outward(a + outward(std::abs(static_cast<double>(k.to_long_double())) * std::ldexp(1.0, -54),
                                std::numeric_limits<double>::infinity()),
                    std::numeric_limits<double>::infinity());
    }
    assert(Rational(BigInt(2), BigInt::pow2(54)) < abs(q(m) - target));
    assert(abs(q(m) - target) <= q(a));
    std::cout << "nested signed weights error " << format_g(static_cast<double>(abs(q(m) - target).to_long_double()), 17)
              << " width " << format_g(a, 17) << '\n';
}

class SeededRandom {
    std::array<std::uint32_t, 624> state_{};
    std::size_t index_ = 624;

    void twist() {
        for (std::size_t i = 0; i < 624; ++i) {
            const std::uint32_t y = (state_[i] & 0x80000000U) | (state_[(i + 1) % 624] & 0x7fffffffU);
            state_[i] = state_[(i + 397) % 624] ^ (y >> 1);
            if (y & 1U) state_[i] ^= 0x9908b0dfU;
        }
        index_ = 0;
    }

    std::uint32_t next_uint32() {
        if (index_ >= 624) twist();
        std::uint32_t y = state_[index_++];
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c5680U;
        y ^= (y << 15) & 0xefc60000U;
        y ^= y >> 18;
        return y;
    }

public:
    explicit SeededRandom(std::uint32_t seed) {
        state_[0] = 19650218U;
        for (std::size_t i = 1; i < state_.size(); ++i)
            state_[i] = 1812433253U * (state_[i - 1] ^ (state_[i - 1] >> 30)) + static_cast<std::uint32_t>(i);
        const std::array<std::uint32_t, 1> key = {seed};
        std::size_t i = 1, j = 0;
        std::size_t k = std::max(state_.size(), key.size());
        for (; k; --k) {
            state_[i] = (state_[i] ^ ((state_[i - 1] ^ (state_[i - 1] >> 30)) * 1664525U))
                + key[j] + static_cast<std::uint32_t>(j);
            ++i; ++j;
            if (i >= state_.size()) { state_[0] = state_[623]; i = 1; }
            if (j >= key.size()) j = 0;
        }
        for (k = state_.size() - 1; k; --k) {
            state_[i] = (state_[i] ^ ((state_[i - 1] ^ (state_[i - 1] >> 30)) * 1566083941U))
                - static_cast<std::uint32_t>(i);
            ++i;
            if (i >= state_.size()) { state_[0] = state_[623]; i = 1; }
        }
        state_[0] = 0x80000000U;
        index_ = 624;
    }

    double random() {
        const std::uint64_t a = next_uint32() >> 5;
        const std::uint64_t b = next_uint32() >> 6;
        return static_cast<double>((a * 67108864ULL + b) * (1.0 / 9007199254740992.0));
    }

    double uniform(double low, double high) { return low + (high - low) * random(); }
};

void main_fixtures() {
    std::cout << "case path(float/real) mean abs_error width width/error\n";
    endpoint();
    seq("direct", 1.0, 2.0, 1.0, 3.0, false);
    seq("large-w", 1.0, 1.0 + 3 * std::ldexp(1.0, -52), 1.0, 3.0);
    seq("near-proportional", 1.0, 1.00000003, -4.0, 7.0);
    seq("switch", 1.0, 0x1.0014bb198bb45p+0, 1.0, 3.0, true, false, true);
    seq("tie-distinct", 1.0, 1.0, 1.0, 3.0);
    seq("tie-duplicate", 1.0, 1.0, 2.0, 2.0, true, true);
    correction(.75, .8, 1.0, 2.0, 5.0, 4.0, "correction");
    correction(0.0, .8, 1.0, 2.0, 5.0, 4.0, "zero variance");
    joint("diagonal", 1.0, 2.0, 0.0, 1.0, 3.0);
    joint("rotated", 1.0, 2.0, .5, 1.0, 3.0);
    joint("ill-conditioned", 1.0, 1.0, 1 - std::ldexp(1.0, -36), 1.0, 3.0);
    refuse("near singular", [] { joint("singular-limit", 1.0, 1.0, 1 - std::ldexp(1.0, -52), 1.0, 3.0); });
    refuse("overflow", [] { (void)(pt(1e308) * pt(2)); });
    const double tiny = std::nextafter(0.0, std::numeric_limits<double>::infinity());
    assert((pt(tiny) * pt(.5)).h == tiny);
    refuse("underflow", [&] { (void)(O / (pt(tiny) * pt(.5))); });
    nested();

    SeededRandom rng(34);
    for (int i = 0; i < 1000; ++i) {
        const double a = rng.uniform(-100, 100);
        const double b = rng.uniform(-100, 100);
        const double m = rng.uniform(-100, 100);
        const B v = (pt(a) + pt(b)) * pt(a) / pt(std::abs(b));
        const Rational ref = (q(a) + q(b)) * q(a) / abs(q(b));
        assert(Rational::from_double(v.l) <= ref && ref <= Rational::from_double(v.h));
        assert(abs(q(m) - ref) <= q(width(m, v)));
    }
    std::cout << "1000 exact rational arithmetic checks passed\n";
}

} // namespace

int main() {
    main_fixtures();
    return 0;
}
