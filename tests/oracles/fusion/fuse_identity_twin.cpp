// Exact Rational C++23 Twin & Oracle for ADR-034 (Knowledge Fusion with Identity)
//
// Build:
//   g++ -std=c++23 -O2 -Wall -Wextra -Werror tests/oracles/fusion/fuse_identity_twin.cpp -o fuse_identity_twin
//
// Run:
//   ./fuse_identity_twin --table witness_table.tsv
//
// ============================================================================
// PREDICTION (written before compiling or running)
// ============================================================================
// Model:
//   - Exact __int128 rational arithmetic (p/q), refusing loudly on overflow.
//   - Two identity levels:
//     (1) Error sources (up to 4 tracked slots: id, sens, u2) + residual_u2,
//         with covariance(a, b) = sum_{id_a == id_b != 0} sens_a * sens_b * u2,
//         matching stdlib/epistemic/correlation.sio.
//     (2) Observation provenance: ordered (obs_id, name, weight, leaf_sources)
//         retained even when weight == 0.
//   - fuse_seq(x, y): binary GLS w = (Var(y) - Cov(x,y)) / (Var(x) + Var(y) - 2*Cov(x,y))
//     when D > 0; when D == 0 (with at most one zero variance), tie-break among
//     minimum-variance unbiased combinations minimising sum_obs w_obs^2.
//   - fuse_joint(x1, ..., xn) for n <= 4: flattens nested joint nodes, computes
//     w = Sigma^-1 * 1 / (1^T * Sigma^-1 * 1), Var = 1 / (1^T * Sigma^-1 * 1).
//   - Chong-Mori node on strict partial overlap (S_c = S_a intersect S_b != empty,
//     S_a != S_a U S_b, S_b != S_a U S_b) when common observations S_c are available
//     as values and distinct observations in S_a U S_b share no error source:
//     I = I_a + I_b - I_c, weights (I_a/I, I_b/I, -I_c/I), recording subtracted
//     observations in provenance.
//   - Refusals:
//     R1: truncated identity set (e.g. 5th error source overflow)
//     R2: partial overlap with common part unavailable as a value
//     R3: partial overlap whose observations share an error source
//     R4: Sigma not PSD, or two or more zero variances
//     R5: more than 4 observations
//
// Predicted Witness Table (name, status, mean, var, weights as p/q):
//   W1_seq_left     OK   2/1    1/2    1/2,0/1,1/2
//   W1_seq_right    OK   2/1    1/2    1/2,0/1,1/2
//   W1_joint        OK   2/1    1/3    2/3,-1/3,2/3
//   W2_AB           OK   2/1    1/1    1/2,1/2
//   W2_ABA_left     OK   2/1    1/1    1/2,1/2
//   W2_ABA_right    OK   2/1    1/1    1/2,1/2
//   W3_chong_mori   OK   16/7   2/7    2/7,1/7,4/7      (subtracted obs: z; 2.2857142857 / 0.2857142857)
//   W3_plain_binary OK   112/45 14/45  2/9,1/15,32/45   (var 14/45 = 0.3111...)
//   W4              R3   NA     NA     NA               (z shares error source with x)
//   W5              R1   NA     NA     NA               (5th-source truncated value)
//
// Predicted Refusal Self-Checks:
//   R2 (missing common value), R4 (non-PSD Sigma and two zero variances), R5 (n=5): all refused.
//
// Predicted 200,000 Random Exact Positive-Definite Instances:
//   (a) fuse_joint permutation-invariant & flattens nested joint nodes: 0 failures / 200,000
//   (b) fuse_joint variance <= min(left binary tree, right binary tree) of 3 estimators: 0 failures / 200,000
//   (c) laminar binary tree of independent observations == fuse_joint of distinct obs: 0 failures / 200,000
//   (d) Chong-Mori node == fuse_joint of union for independent observations: 0 failures / 200,000
// ============================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

__extension__ using i128 = __int128;

constexpr int kMaxSources = 4;
constexpr int kMaxObs = 4;

std::string i128_to_string(i128 v) {
    if (v == 0) return "0";
    bool neg = v < 0;
    unsigned __int128 uv = neg ? static_cast<unsigned __int128>(-(v + 1)) + 1ULL
                               : static_cast<unsigned __int128>(v);
    std::string s;
    while (uv > 0) {
        s.push_back(static_cast<char>('0' + (uv % 10)));
        uv /= 10;
    }
    if (neg) s.push_back('-');
    std::reverse(s.begin(), s.end());
    return s;
}

i128 checked_add(i128 a, i128 b) {
    i128 out = 0;
    if (__builtin_add_overflow(a, b, &out)) {
        throw std::overflow_error("i128 addition overflow");
    }
    return out;
}

i128 checked_sub(i128 a, i128 b) {
    i128 out = 0;
    if (__builtin_sub_overflow(a, b, &out)) {
        throw std::overflow_error("i128 subtraction overflow");
    }
    return out;
}

i128 checked_mul(i128 a, i128 b) {
    i128 out = 0;
    if (__builtin_mul_overflow(a, b, &out)) {
        throw std::overflow_error("i128 multiplication overflow");
    }
    return out;
}

i128 checked_neg(i128 a) {
    return checked_sub(0, a);
}

unsigned __int128 uabs_i128(i128 a) {
    return (a < 0) ? (static_cast<unsigned __int128>(-(a + 1)) + 1ULL)
                   : static_cast<unsigned __int128>(a);
}

unsigned __int128 gcd_u128(unsigned __int128 a, unsigned __int128 b) {
    while (b != 0) {
        unsigned __int128 t = a % b;
        a = b;
        b = t;
    }
    return a;
}

struct Rat {
    i128 num = 0;
    i128 den = 1;

    Rat() = default;
    Rat(i128 n) : num(n), den(1) {}
    Rat(i128 n, i128 d) { assign(n, d); }

    void assign(i128 n, i128 d) {
        if (d == 0) {
            throw std::domain_error("Rat: division by zero");
        }
        if (n == 0) {
            num = 0;
            den = 1;
            return;
        }
        if (d < 0) {
            n = checked_neg(n);
            d = checked_neg(d);
        }
        unsigned __int128 g = gcd_u128(uabs_i128(n), static_cast<unsigned __int128>(d));
        num = n / static_cast<i128>(g);
        den = d / static_cast<i128>(g);
    }

    bool is_zero() const { return num == 0; }

    Rat operator-() const { return Rat(checked_neg(num), den); }

    Rat operator+(const Rat& o) const {
        if (num == 0) return o;
        if (o.num == 0) return *this;
        unsigned __int128 g = gcd_u128(static_cast<unsigned __int128>(den),
                                       static_cast<unsigned __int128>(o.den));
        i128 gi = static_cast<i128>(g);
        i128 d1 = den / gi;
        i128 d2 = o.den / gi;
        i128 lhs = checked_mul(num, d2);
        i128 rhs = checked_mul(o.num, d1);
        i128 new_num = checked_add(lhs, rhs);
        i128 new_den = checked_mul(den, d2);
        return Rat(new_num, new_den);
    }

    Rat operator-(const Rat& o) const { return *this + (-o); }

    Rat operator*(const Rat& o) const {
        if (num == 0 || o.num == 0) return Rat(0);
        unsigned __int128 g1 = gcd_u128(uabs_i128(num), static_cast<unsigned __int128>(o.den));
        unsigned __int128 g2 = gcd_u128(uabs_i128(o.num), static_cast<unsigned __int128>(den));
        i128 a = num / static_cast<i128>(g1);
        i128 d = o.den / static_cast<i128>(g1);
        i128 c = o.num / static_cast<i128>(g2);
        i128 b = den / static_cast<i128>(g2);
        return Rat(checked_mul(a, c), checked_mul(b, d));
    }

    Rat operator/(const Rat& o) const {
        if (o.num == 0) throw std::domain_error("Rat: divide by zero");
        return *this * Rat(o.den, o.num);
    }

    Rat& operator+=(const Rat& o) { *this = *this + o; return *this; }
    Rat& operator-=(const Rat& o) { *this = *this - o; return *this; }
    Rat& operator*=(const Rat& o) { *this = *this * o; return *this; }
    Rat& operator/=(const Rat& o) { *this = *this / o; return *this; }

    bool operator==(const Rat& o) const { return num == o.num && den == o.den; }
    bool operator!=(const Rat& o) const { return !(*this == o); }

    bool operator<(const Rat& o) const {
        if (num == o.num && den == o.den) return false;
        unsigned __int128 g = gcd_u128(static_cast<unsigned __int128>(den),
                                       static_cast<unsigned __int128>(o.den));
        i128 gi = static_cast<i128>(g);
        i128 lhs = checked_mul(num, o.den / gi);
        i128 rhs = checked_mul(o.num, den / gi);
        return lhs < rhs;
    }

    bool operator<=(const Rat& o) const { return *this < o || *this == o; }
    bool operator>(const Rat& o) const { return o < *this; }
    bool operator>=(const Rat& o) const { return o <= *this; }

    std::string str() const {
        return i128_to_string(num) + "/" + i128_to_string(den);
    }

    double to_double() const {
        return static_cast<double>(static_cast<long double>(num) / static_cast<long double>(den));
    }
};

// ============================================================================
// TWO-LEVEL IDENTITY REPRESENTATION
// ============================================================================

struct SourceTerm {
    int64_t id = 0;
    Rat sens = 0;
    Rat u2 = 0;  // variance u_id^2 of this physical error source
};

struct ObsTerm {
    int64_t obs_id = 0;
    std::string name;
    Rat weight = 0;
    std::vector<int64_t> leaf_sources;
};

struct Provenance {
    bool chong_mori = false;
    std::vector<int64_t> subtracted_obs_ids;
    std::vector<std::string> subtracted_obs_names;

    std::string summary() const {
        if (!chong_mori) return "none";
        std::string s = "chong_mori(subtracted=";
        for (size_t i = 0; i < subtracted_obs_names.size(); ++i) {
            if (i > 0) s += ",";
            s += subtracted_obs_names[i];
        }
        s += ")";
        return s;
    }
};

struct Value {
    Rat mean = 0;
    std::array<SourceTerm, kMaxSources> sources{};
    int source_count = 0;
    Rat residual_u2 = 0;

    bool truncated = false;
    std::vector<int64_t> dropped_source_ids;

    std::vector<ObsTerm> obs;
    Provenance prov;

    bool is_joint_node = false;
    std::vector<Value> joint_children;
};

using ObsEnv = std::map<int64_t, Value>;

Value make_leaf_from_sources(int64_t obs_id,
                             std::string name,
                             Rat mean,
                             const std::vector<SourceTerm>& srcs,
                             Rat residual_u2 = Rat(0)) {
    if (static_cast<int>(srcs.size()) > kMaxSources) {
        throw std::invalid_argument("leaf exceeds 4 error sources");
    }
    Value v;
    v.mean = mean;
    v.residual_u2 = residual_u2;
    std::vector<int64_t> leaf_src_ids;
    for (const auto& st : srcs) {
        if (st.id == 0) throw std::invalid_argument("source id must be nonzero");
        if (st.u2 < Rat(0)) throw std::invalid_argument("source u2 must be >= 0");
        v.sources[v.source_count++] = st;
        if (!st.sens.is_zero() && !st.u2.is_zero()) {
            leaf_src_ids.push_back(st.id);
        }
    }
    std::sort(leaf_src_ids.begin(), leaf_src_ids.end());
    leaf_src_ids.erase(std::unique(leaf_src_ids.begin(), leaf_src_ids.end()), leaf_src_ids.end());
    v.obs.push_back(ObsTerm{obs_id, std::move(name), Rat(1), std::move(leaf_src_ids)});
    return v;
}

Value make_leaf_single_source(int64_t obs_id, std::string name, Rat mean, int64_t src_id, Rat u2) {
    return make_leaf_from_sources(obs_id, std::move(name), mean, {SourceTerm{src_id, Rat(1), u2}}, Rat(0));
}

Value make_leaf_independent(int64_t obs_id, std::string name, Rat mean, Rat u2) {
    return make_leaf_from_sources(obs_id, std::move(name), mean, {}, u2);
}

Rat covariance(const Value& a, const Value& b) {
    Rat cov(0);
    for (int i = 0; i < a.source_count; ++i) {
        const auto& sa = a.sources[i];
        if (sa.id == 0) continue;
        for (int j = 0; j < b.source_count; ++j) {
            const auto& sb = b.sources[j];
            if (sb.id == sa.id) {
                if (sa.u2 != sb.u2) {
                    throw std::logic_error("mismatched u2 for shared source id " + std::to_string(sa.id));
                }
                cov += sa.sens * sb.sens * sa.u2;
            }
        }
    }
    return cov;
}

Rat variance(const Value& v) {
    Rat var = v.residual_u2;
    for (int i = 0; i < v.source_count; ++i) {
        const auto& s = v.sources[i];
        if (s.id != 0) {
            var += s.sens * s.sens * s.u2;
        }
    }
    return var;
}

// Replicates stdlib/epistemic/correlation.sio combine_correlated:
// merges sources for ca*a + cb*b, drops exact zero contributions,
// and if > 4 surviving sources remain, absorbs excess into residual_u2
// while flagging truncated=true (so fusion can refuse with R1).
Value combine_correlated_model(const Value& a, const Value& b, Rat ca, Rat cb, Rat new_mean) {
    std::vector<SourceTerm> merged;
    merged.reserve(8);
    for (int i = 0; i < a.source_count; ++i) {
        SourceTerm st = a.sources[i];
        st.sens *= ca;
        merged.push_back(st);
    }
    for (int j = 0; j < b.source_count; ++j) {
        const auto& sb = b.sources[j];
        bool found = false;
        for (auto& st : merged) {
            if (st.id == sb.id) {
                if (st.u2 != sb.u2) {
                    throw std::logic_error("mismatched u2 in combine_correlated_model");
                }
                st.sens += cb * sb.sens;
                found = true;
                break;
            }
        }
        if (!found) {
            merged.push_back(SourceTerm{sb.id, cb * sb.sens, sb.u2});
        }
    }

    std::vector<SourceTerm> surviving;
    for (const auto& st : merged) {
        if (!(st.sens * st.u2).is_zero()) {
            surviving.push_back(st);
        }
    }

    Value out;
    out.mean = new_mean;
    out.truncated = a.truncated || b.truncated;
    out.dropped_source_ids = a.dropped_source_ids;
    out.dropped_source_ids.insert(out.dropped_source_ids.end(),
                                  b.dropped_source_ids.begin(),
                                  b.dropped_source_ids.end());

    Rat overflow_var(0);
    int n_tracked = std::min<int>(static_cast<int>(surviving.size()), kMaxSources);
    for (int i = 0; i < static_cast<int>(surviving.size()); ++i) {
        if (i < kMaxSources) {
            out.sources[i] = surviving[i];
        } else {
            overflow_var += surviving[i].sens * surviving[i].sens * surviving[i].u2;
            out.truncated = true;
            out.dropped_source_ids.push_back(surviving[i].id);
        }
    }
    out.source_count = n_tracked;
    out.residual_u2 = ca * ca * a.residual_u2 + cb * cb * b.residual_u2 + overflow_var;

    // Merge observation provenance
    std::map<int64_t, ObsTerm> obs_map;
    for (const auto& o : a.obs) {
        ObsTerm term = o;
        term.weight *= ca;
        obs_map[o.obs_id] = std::move(term);
    }
    for (const auto& o : b.obs) {
        auto it = obs_map.find(o.obs_id);
        if (it == obs_map.end()) {
            ObsTerm term = o;
            term.weight *= cb;
            obs_map[o.obs_id] = std::move(term);
        } else {
            it->second.weight += cb * o.weight;
        }
    }
    for (auto& [id, term] : obs_map) {
        out.obs.push_back(std::move(term));
    }
    return out;
}

// ============================================================================
// REFUSALS & RESULTS
// ============================================================================

enum class Status { OK, R1, R2, R3, R4, R5 };

std::string status_str(Status s) {
    switch (s) {
        case Status::OK: return "OK";
        case Status::R1: return "R1";
        case Status::R2: return "R2";
        case Status::R3: return "R3";
        case Status::R4: return "R4";
        case Status::R5: return "R5";
    }
    return "UNKNOWN";
}

struct FusionResult {
    Status status = Status::OK;
    Value value;
    std::string diagnostic;
};

FusionResult refuse(Status s, std::string msg) {
    return FusionResult{s, Value{}, std::move(msg)};
}

// Linear combination for fusion operators: never silently truncates (>4 sources -> R1, >4 obs -> R5).
FusionResult linear_combine_exact(const std::vector<const Value*>& terms,
                                  const std::vector<Rat>& weights) {
    if (terms.size() != weights.size() || terms.empty()) {
        throw std::invalid_argument("linear_combine_exact: size mismatch");
    }

    // Check R1 on operands first
    for (size_t idx = 0; idx < terms.size(); ++idx) {
        if (terms[idx]->truncated) {
            std::ostringstream oss;
            oss << "R1: operand " << idx << " has truncated source identity (dropped sources:";
            for (int64_t sid : terms[idx]->dropped_source_ids) oss << " " << sid;
            oss << ")";
            return refuse(Status::R1, oss.str());
        }
    }

    Rat mean(0);
    Rat residual(0);
    std::vector<SourceTerm> merged_sources;
    std::map<int64_t, ObsTerm> obs_map;

    for (size_t k = 0; k < terms.size(); ++k) {
        const Value& v = *terms[k];
        const Rat& w = weights[k];
        mean += w * v.mean;
        residual += w * w * v.residual_u2;

        for (int i = 0; i < v.source_count; ++i) {
            const auto& sv = v.sources[i];
            if (sv.id == 0) continue;
            bool found = false;
            for (auto& ms : merged_sources) {
                if (ms.id == sv.id) {
                    if (ms.u2 != sv.u2) {
                        throw std::logic_error("mismatched u2 in linear_combine_exact");
                    }
                    ms.sens += w * sv.sens;
                    found = true;
                    break;
                }
            }
            if (!found) {
                merged_sources.push_back(SourceTerm{sv.id, w * sv.sens, sv.u2});
            }
        }

        for (const auto& o : v.obs) {
            auto it = obs_map.find(o.obs_id);
            if (it == obs_map.end()) {
                ObsTerm term = o;
                term.weight = w * o.weight;
                obs_map[o.obs_id] = std::move(term);
            } else {
                it->second.weight += w * o.weight;
            }
        }
    }

    if (static_cast<int>(obs_map.size()) > kMaxObs) {
        std::ostringstream oss;
        oss << "R5: observation count " << obs_map.size() << " > 4 (obs ids:";
        for (const auto& [id, term] : obs_map) oss << " " << term.name << "#" << id;
        oss << ")";
        return refuse(Status::R5, oss.str());
    }

    std::vector<SourceTerm> surviving;
    for (const auto& st : merged_sources) {
        if (!st.sens.is_zero() && !st.u2.is_zero()) {
            surviving.push_back(st);
        }
    }
    if (static_cast<int>(surviving.size()) > kMaxSources) {
        std::ostringstream oss;
        oss << "R1: fused result requires " << surviving.size() << " > 4 tracked error sources (ids:";
        for (const auto& st : surviving) oss << " " << st.id;
        oss << ")";
        return refuse(Status::R1, oss.str());
    }

    Value out;
    out.mean = mean;
    out.residual_u2 = residual;
    out.source_count = static_cast<int>(surviving.size());
    for (int i = 0; i < out.source_count; ++i) {
        out.sources[i] = surviving[i];
    }
    for (auto& [id, term] : obs_map) {
        out.obs.push_back(std::move(term));
    }
    return FusionResult{Status::OK, std::move(out), ""};
}

// ============================================================================
// EXACT PSD CHECK & LINEAR ALGEBRA
// ============================================================================

using Mat = std::vector<std::vector<Rat>>;

// Exact symmetric Schur-complement congruence PSD check over Q.
bool is_psd_exact(Mat A) {
    const int n = static_cast<int>(A.size());
    for (int i = 0; i < n; ++i) {
        if (static_cast<int>(A[i].size()) != n) return false;
        for (int j = i + 1; j < n; ++j) {
            if (A[i][j] != A[j][i]) return false;
        }
    }
    std::vector<bool> done(n, false);
    for (int step = 0; step < n; ++step) {
        int piv = -1;
        for (int i = 0; i < n; ++i) {
            if (done[i]) continue;
            if (A[i][i] < Rat(0)) return false;
            if (A[i][i] > Rat(0)) {
                piv = i;
                break;
            }
        }
        if (piv == -1) {
            // All remaining diagonals are 0; PSD iff all remaining off-diagonals are 0.
            for (int i = 0; i < n; ++i) {
                if (done[i]) continue;
                for (int j = 0; j < n; ++j) {
                    if (done[j]) continue;
                    if (!A[i][j].is_zero()) return false;
                }
            }
            return true;
        }
        Rat d = A[piv][piv];
        for (int i = 0; i < n; ++i) {
            if (done[i] || i == piv) continue;
            Rat f = A[i][piv] / d;
            for (int j = 0; j < n; ++j) {
                if (done[j] || j == piv) continue;
                A[i][j] -= f * A[piv][j];
            }
        }
        done[piv] = true;
    }
    return true;
}

std::string check_r4_matrix(const Mat& Sigma) {
    const int n = static_cast<int>(Sigma.size());
    int zero_diag = 0;
    for (int i = 0; i < n; ++i) {
        if (Sigma[i][i].is_zero()) ++zero_diag;
    }
    if (zero_diag >= 2) {
        return "R4: Sigma has " + std::to_string(zero_diag) + " zero variances (>= 2)";
    }
    if (!is_psd_exact(Sigma)) {
        return "R4: Sigma is not positive semi-definite";
    }
    return "";
}

// Exact rational linear solver A * x = b; returns false if singular.
bool solve_linear_exact(Mat A, std::vector<Rat> b, std::vector<Rat>& x) {
    const int n = static_cast<int>(A.size());
    for (int col = 0; col < n; ++col) {
        int piv = -1;
        for (int row = col; row < n; ++row) {
            if (!A[row][col].is_zero()) {
                piv = row;
                break;
            }
        }
        if (piv == -1) return false;
        if (piv != col) {
            std::swap(A[piv], A[col]);
            std::swap(b[piv], b[col]);
        }
        Rat p = A[col][col];
        for (int row = col + 1; row < n; ++row) {
            if (A[row][col].is_zero()) continue;
            Rat f = A[row][col] / p;
            for (int c = col; c < n; ++c) {
                A[row][c] -= f * A[col][c];
            }
            b[row] -= f * b[col];
        }
    }
    x.assign(n, Rat(0));
    for (int row = n - 1; row >= 0; --row) {
        Rat rhs = b[row];
        for (int c = row + 1; c < n; ++c) {
            rhs -= A[row][c] * x[c];
        }
        x[row] = rhs / A[row][row];
    }
    return true;
}

// Generalised exact affine GLS solver on valid PSD Sigma (with <2 zero variances):
// minimises w^T Sigma w subject to 1^T w = 1, breaking nullspace ties by minimising
// sum_obs (sum_i w_i * obs_weight_{i, obs})^2.
std::vector<Rat> solve_gls_weights_exact(const Mat& Sigma,
                                         const std::vector<std::vector<Rat>>& obs_mat) {
    const int n = static_cast<int>(Sigma.size());
    if (n == 1) return {Rat(1)};

    // Fast path: strictly positive-definite Sigma -> solve Sigma * y = 1.
    std::vector<Rat> ones(n, Rat(1));
    std::vector<Rat> y;
    if (solve_linear_exact(Sigma, ones, y)) {
        Rat sum_y(0);
        for (const auto& yi : y) sum_y += yi;
        if (sum_y > Rat(0)) {
            std::vector<Rat> w(n);
            for (int i = 0; i < n; ++i) w[i] = y[i] / sum_y;
            return w;
        }
    }

    // Singular PSD path (e.g. D=0 duplicates or rank-deficient covariance):
    // Parameterize w = e_0 + N * z, where N_{0, j-1} = -1, N_{j, j-1} = 1 (dim m = n-1).
    const int m = n - 1;
    const int k = obs_mat.empty() ? 0 : static_cast<int>(obs_mat[0].size());

    // Build H = N^T Sigma N (m x m) and g = -N^T Sigma e_0 (m).
    Mat H(m, std::vector<Rat>(m, Rat(0)));
    std::vector<Rat> g(m, Rat(0));
    for (int a = 0; a < m; ++a) {
        g[a] = -(Sigma[a + 1][0] - Sigma[0][0]);
        for (int b = 0; b < m; ++b) {
            H[a][b] = Sigma[a + 1][b + 1] - Sigma[a + 1][0] - Sigma[0][b + 1] + Sigma[0][0];
        }
    }

    // Build tie-break matrix Q = (M N)^T (M N) and linear term q = -(M N)^T (M e_0),
    // where (M w)_obs = sum_i w_i * obs_mat[i][obs].
    Mat Q(m, std::vector<Rat>(m, Rat(0)));
    std::vector<Rat> q(m, Rat(0));
    for (int a = 0; a < m; ++a) {
        for (int obs = 0; obs < k; ++obs) {
            Rat col_a = obs_mat[a + 1][obs] - obs_mat[0][obs];
            q[a] -= col_a * obs_mat[0][obs];
            for (int b = 0; b < m; ++b) {
                Rat col_b = obs_mat[b + 1][obs] - obs_mat[0][obs];
                Q[a][b] += col_a * col_b;
            }
        }
    }

    // Find exact basis of null(H) and particular solution H z_0 = g via RREF on [H | g].
    Mat aug(m, std::vector<Rat>(m + 1, Rat(0)));
    for (int r = 0; r < m; ++r) {
        for (int c = 0; c < m; ++c) aug[r][c] = H[r][c];
        aug[r][m] = g[r];
    }
    std::vector<int> piv_col(m, -1);
    int rank = 0;
    for (int c = 0; c < m && rank < m; ++c) {
        int piv = -1;
        for (int r = rank; r < m; ++r) {
            if (!aug[r][c].is_zero()) {
                piv = r;
                break;
            }
        }
        if (piv == -1) continue;
        std::swap(aug[piv], aug[rank]);
        Rat p = aug[rank][c];
        for (int j = c; j <= m; ++j) aug[rank][j] /= p;
        for (int r = 0; r < m; ++r) {
            if (r == rank || aug[r][c].is_zero()) continue;
            Rat f = aug[r][c];
            for (int j = c; j <= m; ++j) aug[r][j] -= f * aug[rank][j];
        }
        piv_col[rank] = c;
        ++rank;
    }

    std::vector<Rat> z0(m, Rat(0));
    std::vector<bool> is_piv(m, false);
    for (int r = 0; r < rank; ++r) {
        z0[piv_col[r]] = aug[r][m];
        is_piv[piv_col[r]] = true;
    }
    std::vector<int> free_cols;
    for (int c = 0; c < m; ++c) {
        if (!is_piv[c]) free_cols.push_back(c);
    }

    std::vector<Rat> z = z0;
    if (!free_cols.empty()) {
        const int d = static_cast<int>(free_cols.size());
        Mat V(m, std::vector<Rat>(d, Rat(0)));
        for (int fi = 0; fi < d; ++fi) {
            int fc = free_cols[fi];
            V[fc][fi] = Rat(1);
            for (int r = 0; r < rank; ++r) {
                V[piv_col[r]][fi] = -aug[r][fc];
            }
        }
        // Minimise (z0 + V t)^T Q (z0 + V t) - 2 q^T (z0 + V t)
        // => (V^T Q V) t = V^T (q - Q z0).
        std::vector<Rat> rhs_z(m, Rat(0));
        for (int r = 0; r < m; ++r) {
            rhs_z[r] = q[r];
            for (int c = 0; c < m; ++c) rhs_z[r] -= Q[r][c] * z0[c];
        }
        Mat A_t(d, std::vector<Rat>(d, Rat(0)));
        std::vector<Rat> b_t(d, Rat(0));
        for (int i = 0; i < d; ++i) {
            for (int r = 0; r < m; ++r) b_t[i] += V[r][i] * rhs_z[r];
            for (int j = 0; j < d; ++j) {
                for (int r = 0; r < m; ++r) {
                    for (int c = 0; c < m; ++c) {
                        A_t[i][j] += V[r][i] * Q[r][c] * V[c][j];
                    }
                }
            }
        }
        std::vector<Rat> t(d, Rat(0));
        if (solve_linear_exact(A_t, b_t, t)) {
            for (int r = 0; r < m; ++r) {
                for (int i = 0; i < d; ++i) z[r] += V[r][i] * t[i];
            }
        }
    }

    std::vector<Rat> w(n, Rat(0));
    Rat sum_z(0);
    for (int i = 0; i < m; ++i) {
        w[i + 1] = z[i];
        sum_z += z[i];
    }
    w[0] = Rat(1) - sum_z;
    return w;
}

// ============================================================================
// FUSION OPERATORS: fuse_joint & fuse_seq (with Chong-Mori + tie-break)
// ============================================================================

void flatten_joint_operands(const Value& v, std::vector<Value>& out) {
    if (v.is_joint_node && !v.joint_children.empty()) {
        for (const auto& ch : v.joint_children) {
            flatten_joint_operands(ch, out);
        }
    } else {
        out.push_back(v);
    }
}

FusionResult fuse_joint(const std::vector<Value>& operands) {
    if (operands.empty()) {
        return refuse(Status::R4, "R4: fuse_joint called with empty operand list");
    }
    for (size_t i = 0; i < operands.size(); ++i) {
        if (operands[i].truncated) {
            return refuse(Status::R1, "R1: operand " + std::to_string(i) + " has truncated identity set");
        }
    }

    std::vector<Value> flat;
    for (const auto& op : operands) {
        flatten_joint_operands(op, flat);
    }
    const int n = static_cast<int>(flat.size());
    if (n > kMaxObs) {
        return refuse(Status::R5, "R5: fuse_joint flattened operand count " + std::to_string(n) + " > 4");
    }

    // Collect distinct observation IDs across flattened operands.
    std::set<int64_t> all_obs_ids;
    for (const auto& v : flat) {
        if (v.truncated) {
            return refuse(Status::R1, "R1: flattened child has truncated identity set");
        }
        for (const auto& o : v.obs) {
            all_obs_ids.insert(o.obs_id);
        }
    }
    if (static_cast<int>(all_obs_ids.size()) > kMaxObs) {
        return refuse(Status::R5, "R5: fuse_joint distinct observations " + std::to_string(all_obs_ids.size()) + " > 4");
    }

    if (n == 1) {
        if (variance(flat[0]) < Rat(0)) {
            return refuse(Status::R4, "R4: negative variance");
        }
        Value out = flat[0];
        out.is_joint_node = true;
        out.joint_children = {flat[0]};
        return FusionResult{Status::OK, std::move(out), ""};
    }

    Mat Sigma(n, std::vector<Rat>(n, Rat(0)));
    for (int i = 0; i < n; ++i) {
        Sigma[i][i] = variance(flat[i]);
        for (int j = i + 1; j < n; ++j) {
            Rat c = covariance(flat[i], flat[j]);
            Sigma[i][j] = c;
            Sigma[j][i] = c;
        }
    }
    std::string r4_msg = check_r4_matrix(Sigma);
    if (!r4_msg.empty()) {
        return refuse(Status::R4, std::move(r4_msg));
    }

    // Build obs weight matrix for tie-break if needed
    std::vector<int64_t> obs_vec(all_obs_ids.begin(), all_obs_ids.end());
    std::vector<std::vector<Rat>> obs_mat(n, std::vector<Rat>(obs_vec.size(), Rat(0)));
    for (int i = 0; i < n; ++i) {
        for (const auto& o : flat[i].obs) {
            auto pos = static_cast<size_t>(std::lower_bound(obs_vec.begin(), obs_vec.end(), o.obs_id) - obs_vec.begin());
            obs_mat[i][pos] = o.weight;
        }
    }

    std::vector<Rat> w = solve_gls_weights_exact(Sigma, obs_mat);

    std::vector<const Value*> ptrs;
    ptrs.reserve(n);
    for (const auto& v : flat) ptrs.push_back(&v);

    FusionResult comb = linear_combine_exact(ptrs, w);
    if (comb.status != Status::OK) return comb;

    comb.value.is_joint_node = true;
    comb.value.joint_children = std::move(flat);
    return comb;
}

// Direct matrix R4 / GLS witness check when covariance matrix is specified explicitly.
FusionResult fuse_joint_matrix(const std::vector<Rat>& means, const Mat& Sigma) {
    const int n = static_cast<int>(means.size());
    if (n == 0 || static_cast<int>(Sigma.size()) != n) {
        return refuse(Status::R4, "R4: invalid matrix dimensions");
    }
    if (n > kMaxObs) {
        return refuse(Status::R5, "R5: more than 4 observations");
    }
    std::string r4_msg = check_r4_matrix(Sigma);
    if (!r4_msg.empty()) {
        return refuse(Status::R4, std::move(r4_msg));
    }
    std::vector<std::vector<Rat>> obs_mat(n, std::vector<Rat>(n, Rat(0)));
    for (int i = 0; i < n; ++i) obs_mat[i][i] = Rat(1);
    std::vector<Rat> w = solve_gls_weights_exact(Sigma, obs_mat);

    Value v;
    Rat mean(0), var(0);
    for (int i = 0; i < n; ++i) {
        mean += w[i] * means[i];
        v.obs.push_back(ObsTerm{i + 1, "m" + std::to_string(i + 1), w[i], {}});
        for (int j = 0; j < n; ++j) {
            var += w[i] * w[j] * Sigma[i][j];
        }
    }
    v.mean = mean;
    v.residual_u2 = var;
    v.is_joint_node = true;
    return FusionResult{Status::OK, std::move(v), ""};
}

// Binary sequential fusion:
//   allow_chong_mori = true (ADR-034 compliant compiler lowering);
//   allow_chong_mori = false (literal binary evaluation for W3 contrast).
FusionResult fuse_seq(const Value& a,
                      const Value& b,
                      const ObsEnv* env = nullptr,
                      bool allow_chong_mori = true) {
    if (a.truncated) {
        std::ostringstream oss;
        oss << "R1: left operand has truncated identity set (dropped sources:";
        for (int64_t sid : a.dropped_source_ids) oss << " " << sid;
        oss << ")";
        return refuse(Status::R1, oss.str());
    }
    if (b.truncated) {
        std::ostringstream oss;
        oss << "R1: right operand has truncated identity set (dropped sources:";
        for (int64_t sid : b.dropped_source_ids) oss << " " << sid;
        oss << ")";
        return refuse(Status::R1, oss.str());
    }

    // Collect observation IDs for A, B, and union U
    std::map<int64_t, ObsTerm> map_a, map_b, map_u;
    for (const auto& o : a.obs) {
        map_a[o.obs_id] = o;
        map_u[o.obs_id] = o;
    }
    for (const auto& o : b.obs) {
        map_b[o.obs_id] = o;
        if (map_u.find(o.obs_id) == map_u.end()) {
            map_u[o.obs_id] = o;
        }
    }

    if (static_cast<int>(map_u.size()) > kMaxObs) {
        std::ostringstream oss;
        oss << "R5: union observation count " << map_u.size() << " > 4";
        return refuse(Status::R5, oss.str());
    }

    std::vector<int64_t> common_ids;
    for (const auto& [id, term] : map_a) {
        if (map_b.find(id) != map_b.end()) {
            common_ids.push_back(id);
        }
    }

    const bool strict_partial_overlap =
        !common_ids.empty() &&
        (map_a.size() < map_u.size()) &&
        (map_b.size() < map_u.size());

    if (allow_chong_mori && strict_partial_overlap) {
        // R2: check that all common observations are available as values
        std::vector<Value> common_vals;
        std::vector<std::string> common_names;
        for (int64_t cid : common_ids) {
            if (env == nullptr || env->find(cid) == env->end()) {
                return refuse(Status::R2,
                              "R2: partial overlap common observation '" +
                              map_u.at(cid).name + "' (#" + std::to_string(cid) +
                              ") not available as a value");
            }
            const Value& cv = env->at(cid);
            if (cv.truncated) {
                return refuse(Status::R1, "R1: common observation has truncated identity set");
            }
            common_vals.push_back(cv);
            common_names.push_back(map_u.at(cid).name);
        }

        // R3: check conditional independence across distinct observations in U
        std::map<int64_t, std::pair<int64_t, std::string>> source_owner;
        for (const auto& [oid, term] : map_u) {
            const std::vector<int64_t>* srcs_ptr = &term.leaf_sources;
            if (env != nullptr && env->find(oid) != env->end()) {
                // Collect active sources from env value if present
                const Value& ov = env->at(oid);
                for (int si = 0; si < ov.source_count; ++si) {
                    const auto& st = ov.sources[si];
                    if (st.id != 0 && !st.sens.is_zero() && !st.u2.is_zero()) {
                        auto it = source_owner.find(st.id);
                        if (it != source_owner.end() && it->second.first != oid) {
                            return refuse(Status::R3,
                                          "R3: partial overlap shares error source " +
                                          std::to_string(st.id) + " between observations '" +
                                          it->second.second + "' and '" + term.name + "'");
                        }
                        source_owner[st.id] = {oid, term.name};
                    }
                }
            } else {
                for (int64_t sid : *srcs_ptr) {
                    auto it = source_owner.find(sid);
                    if (it != source_owner.end() && it->second.first != oid) {
                        return refuse(Status::R3,
                                      "R3: partial overlap shares error source " +
                                      std::to_string(sid) + " between observations '" +
                                      it->second.second + "' and '" + term.name + "'");
                    }
                    source_owner[sid] = {oid, term.name};
                }
            }
        }

        // Build common value c (either single observation or fuse_joint of common_vals)
        Value c_val;
        if (common_vals.size() == 1) {
            c_val = common_vals[0];
        } else {
            FusionResult cj = fuse_joint(common_vals);
            if (cj.status != Status::OK) return cj;
            c_val = std::move(cj.value);
        }

        Rat va = variance(a);
        Rat vb = variance(b);
        Rat vc = variance(c_val);
        int zero_cnt = (va.is_zero() ? 1 : 0) + (vb.is_zero() ? 1 : 0) + (vc.is_zero() ? 1 : 0);
        if (zero_cnt >= 2 || va <= Rat(0) || vb <= Rat(0) || vc <= Rat(0)) {
            return refuse(Status::R4, "R4: non-positive or multiple zero variances in Chong-Mori node");
        }
        Rat Ia = Rat(1) / va;
        Rat Ib = Rat(1) / vb;
        Rat Ic = Rat(1) / vc;
        Rat I = Ia + Ib - Ic;
        if (I <= Rat(0)) {
            return refuse(Status::R4, "R4: combined Chong-Mori information I <= 0");
        }

        std::vector<const Value*> ptrs = {&a, &b, &c_val};
        std::vector<Rat> alphas = {Ia / I, Ib / I, -Ic / I};
        FusionResult res = linear_combine_exact(ptrs, alphas);
        if (res.status != Status::OK) return res;

        res.value.prov.chong_mori = true;
        res.value.prov.subtracted_obs_ids = std::move(common_ids);
        res.value.prov.subtracted_obs_names = std::move(common_names);
        res.value.is_joint_node = false;
        return res;
    }

    // Standard binary GLS (laminar or literal binary step)
    Rat va = variance(a);
    Rat vb = variance(b);
    Rat cov = covariance(a, b);
    Mat Sigma = {{va, cov}, {cov, vb}};
    std::string r4_msg = check_r4_matrix(Sigma);
    if (!r4_msg.empty()) {
        return refuse(Status::R4, std::move(r4_msg));
    }

    Rat D = va + vb - Rat(2) * cov;
    Rat w(0);
    if (D > Rat(0)) {
        w = (vb - cov) / D;
    } else {
        // D == 0 tie-break: minimise sum_{k in U} (w*p_k + (1-w)*q_k)^2
        // = minimise sum_k (q_k + w*(p_k - q_k))^2
        // => w = sum_k q_k * (q_k - p_k) / sum_k (p_k - q_k)^2
        Rat num(0), den(0);
        for (const auto& [oid, unused] : map_u) {
            Rat p = (map_a.find(oid) != map_a.end()) ? map_a.at(oid).weight : Rat(0);
            Rat q = (map_b.find(oid) != map_b.end()) ? map_b.at(oid).weight : Rat(0);
            Rat diff = p - q;
            num += q * (q - p);
            den += diff * diff;
        }
        w = den.is_zero() ? Rat(1, 2) : (num / den);
    }

    std::vector<const Value*> ptrs = {&a, &b};
    std::vector<Rat> weights = {w, Rat(1) - w};
    FusionResult res = linear_combine_exact(ptrs, weights);
    if (res.status != Status::OK) return res;
    res.value.is_joint_node = false;
    return res;
}

// ============================================================================
// WITNESS FORMATTING & ADR-034 WITNESSES W1-W5
// ============================================================================

std::string format_weights_ordered(const Value& v, const std::vector<int64_t>& order) {
    std::string s;
    for (size_t i = 0; i < order.size(); ++i) {
        if (i > 0) s += ",";
        Rat w(0);
        for (const auto& o : v.obs) {
            if (o.obs_id == order[i]) {
                w = o.weight;
                break;
            }
        }
        s += w.str();
    }
    return s;
}

struct WitnessLine {
    std::string name;
    Status status;
    std::string mean_str;
    std::string var_str;
    std::string weights_str;
    std::string prov_str;

    std::string to_line() const {
        return name + "\t" + status_str(status) + "\t" + mean_str + "\t" +
               var_str + "\t" + weights_str + "\t" + prov_str;
    }
};

WitnessLine make_witness_line(std::string name,
                              const FusionResult& res,
                              const std::vector<int64_t>& obs_order,
                              std::string prov_override = "") {
    if (res.status != Status::OK) {
        return WitnessLine{std::move(name), res.status, "NA", "NA", "NA",
                           "refused:" + status_str(res.status)};
    }
    std::string prov = prov_override.empty() ? res.value.prov.summary() : std::move(prov_override);
    return WitnessLine{
        std::move(name),
        Status::OK,
        res.value.mean.str(),
        variance(res.value).str(),
        format_weights_ordered(res.value, obs_order),
        std::move(prov)
    };
}

std::vector<WitnessLine> run_adr_witnesses(bool& all_ok) {
    all_ok = true;
    std::vector<WitnessLine> lines;

    // W1: Sigma = [[1,1,0],[1,3,1],[0,1,1]], canonical means (1,2,3)
    // Realised via 3 unit-variance sources s1, s2, s3:
    //   x1 = eps1, x2 = eps1 + eps2 + eps3, x3 = eps3.
    {
        Value x1 = make_leaf_from_sources(1, "x1", Rat(1), {{1, Rat(1), Rat(1)}});
        Value x2 = make_leaf_from_sources(2, "x2", Rat(2),
                                          {{1, Rat(1), Rat(1)}, {2, Rat(1), Rat(1)}, {3, Rat(1), Rat(1)}});
        Value x3 = make_leaf_from_sources(3, "x3", Rat(3), {{3, Rat(1), Rat(1)}});
        ObsEnv env = {{1, x1}, {2, x2}, {3, x3}};
        std::vector<int64_t> ord = {1, 2, 3};

        auto seq12 = fuse_seq(x1, x2, &env);
        auto w1_left = (seq12.status == Status::OK) ? fuse_seq(seq12.value, x3, &env) : seq12;
        auto seq23 = fuse_seq(x2, x3, &env);
        auto w1_right = (seq23.status == Status::OK) ? fuse_seq(x1, seq23.value, &env) : seq23;
        auto w1_joint = fuse_joint({x1, x2, x3});

        lines.push_back(make_witness_line("W1_seq_left", w1_left, ord, "literal_seq"));
        lines.push_back(make_witness_line("W1_seq_right", w1_right, ord, "literal_seq"));
        lines.push_back(make_witness_line("W1_joint", w1_joint, ord, "joint"));

        if (w1_left.status != Status::OK || w1_left.value.mean != Rat(2) ||
            variance(w1_left.value) != Rat(1, 2) ||
            format_weights_ordered(w1_left.value, ord) != "1/2,0/1,1/2") all_ok = false;
        if (w1_right.status != Status::OK || w1_right.value.mean != Rat(2) ||
            variance(w1_right.value) != Rat(1, 2) ||
            format_weights_ordered(w1_right.value, ord) != "1/2,0/1,1/2") all_ok = false;
        if (w1_joint.status != Status::OK || w1_joint.value.mean != Rat(2) ||
            variance(w1_joint.value) != Rat(1, 3) ||
            format_weights_ordered(w1_joint.value, ord) != "2/3,-1/3,2/3") all_ok = false;
    }

    // W2: D = 0 with distinct observations A, B (shared source s1, u2=1), means (1, 3)
    {
        Value A = make_leaf_single_source(1, "A", Rat(1), 1, Rat(1));
        Value B = make_leaf_single_source(2, "B", Rat(3), 1, Rat(1));
        ObsEnv env = {{1, A}, {2, B}};
        std::vector<int64_t> ord = {1, 2};

        auto ab = fuse_seq(A, B, &env);
        auto ba = fuse_seq(B, A, &env);
        auto aba_left = (ab.status == Status::OK) ? fuse_seq(ab.value, A, &env) : ab;
        auto aba_right = (ba.status == Status::OK) ? fuse_seq(A, ba.value, &env) : ba;

        lines.push_back(make_witness_line("W2_AB", ab, ord, "literal_seq"));
        lines.push_back(make_witness_line("W2_ABA_left", aba_left, ord, "literal_seq"));
        lines.push_back(make_witness_line("W2_ABA_right", aba_right, ord, "literal_seq"));

        for (const auto* r : {&ab, &aba_left, &aba_right}) {
            if (r->status != Status::OK || r->value.mean != Rat(2) ||
                variance(r->value) != Rat(1) ||
                format_weights_ordered(r->value, ord) != "1/2,1/2") all_ok = false;
        }
    }

    // W3: (z*x)*(y*z), independent x, y, z with variances 1, 2, 1/2 and means 1, 2, 3
    {
        Value x = make_leaf_single_source(1, "x", Rat(1), 1, Rat(1));
        Value y = make_leaf_single_source(2, "y", Rat(2), 2, Rat(2));
        Value z = make_leaf_single_source(3, "z", Rat(3), 3, Rat(1, 2));
        ObsEnv env = {{1, x}, {2, y}, {3, z}};
        std::vector<int64_t> ord = {1, 2, 3};

        auto zx = fuse_seq(z, x, &env);
        auto yz = fuse_seq(y, z, &env);
        auto w3_cm = (zx.status == Status::OK && yz.status == Status::OK)
                     ? fuse_seq(zx.value, yz.value, &env, true)
                     : zx;
        auto w3_bin = (zx.status == Status::OK && yz.status == Status::OK)
                      ? fuse_seq(zx.value, yz.value, &env, false)
                      : zx;

        lines.push_back(make_witness_line("W3_chong_mori", w3_cm, ord));
        lines.push_back(make_witness_line("W3_plain_binary", w3_bin, ord, "literal_seq"));

        if (w3_cm.status != Status::OK || w3_cm.value.mean != Rat(16, 7) ||
            variance(w3_cm.value) != Rat(2, 7) ||
            format_weights_ordered(w3_cm.value, ord) != "2/7,1/7,4/7" ||
            !w3_cm.value.prov.chong_mori ||
            w3_cm.value.prov.subtracted_obs_names != std::vector<std::string>{"z"}) {
            all_ok = false;
        }
        if (w3_bin.status != Status::OK || w3_bin.value.mean != Rat(112, 45) ||
            variance(w3_bin.value) != Rat(14, 45) ||
            format_weights_ordered(w3_bin.value, ord) != "2/9,1/15,32/45") {
            all_ok = false;
        }
    }

    // W4: same tree (z*x)*(y*z) with z sharing an error source (s1) with x -> R3
    {
        Value x = make_leaf_single_source(1, "x", Rat(1), 1, Rat(1));
        Value y = make_leaf_single_source(2, "y", Rat(2), 2, Rat(2));
        // z has total var 1/2: shared source s1 (sens=1/2, u2=1 -> 1/4) + private s3 (sens=1, u2=1/4 -> 1/4)
        Value z = make_leaf_from_sources(3, "z", Rat(3),
                                         {{1, Rat(1, 2), Rat(1)}, {3, Rat(1), Rat(1, 4)}});
        ObsEnv env = {{1, x}, {2, y}, {3, z}};
        std::vector<int64_t> ord = {1, 2, 3};

        auto zx = fuse_seq(z, x, &env);
        auto yz = fuse_seq(y, z, &env);
        auto w4 = (zx.status == Status::OK && yz.status == Status::OK)
                  ? fuse_seq(zx.value, yz.value, &env, true)
                  : zx;
        lines.push_back(make_witness_line("W4", w4, ord));
        if (w4.status != Status::R3) all_ok = false;
    }

    // W5: 5th-source truncated value fused -> R1
    {
        Value s1 = make_leaf_single_source(1, "v1", Rat(1), 1, Rat(1));
        Value s2 = make_leaf_single_source(2, "v2", Rat(1), 2, Rat(1));
        Value s3 = make_leaf_single_source(3, "v3", Rat(1), 3, Rat(1));
        Value s4 = make_leaf_single_source(4, "v4", Rat(1), 4, Rat(1));
        Value s5 = make_leaf_single_source(5, "v5", Rat(1), 5, Rat(1));
        Value acc = combine_correlated_model(s1, s2, Rat(1), Rat(1), Rat(2));
        acc = combine_correlated_model(acc, s3, Rat(1), Rat(1), Rat(3));
        acc = combine_correlated_model(acc, s4, Rat(1), Rat(1), Rat(4));
        acc = combine_correlated_model(acc, s5, Rat(1), Rat(1), Rat(5));
        Value other = make_leaf_single_source(6, "other", Rat(2), 6, Rat(1));
        auto w5 = fuse_seq(acc, other, nullptr);
        lines.push_back(make_witness_line("W5", w5, {1, 2, 3, 4, 5, 6}));
        if (!acc.truncated || w5.status != Status::R1) all_ok = false;
    }

    return lines;
}

bool run_refusal_self_checks() {
    // R2: partial overlap with common part unavailable in env
    {
        Value x = make_leaf_single_source(1, "x", Rat(1), 1, Rat(1));
        Value y = make_leaf_single_source(2, "y", Rat(2), 2, Rat(2));
        Value z = make_leaf_single_source(3, "z", Rat(3), 3, Rat(1, 2));
        ObsEnv partial_env = {{1, x}, {2, y}};  // z omitted
        auto zx = fuse_seq(z, x, &partial_env);
        auto yz = fuse_seq(y, z, &partial_env);
        if (zx.status != Status::OK || yz.status != Status::OK) return false;
        auto r2 = fuse_seq(zx.value, yz.value, &partial_env, true);
        if (r2.status != Status::R2) return false;
    }
    // R4a: Sigma not PSD (corr > 1)
    {
        Mat bad_sigma = {{Rat(1), Rat(2)}, {Rat(2), Rat(1)}};
        auto r4a = fuse_joint_matrix({Rat(1), Rat(2)}, bad_sigma);
        if (r4a.status != Status::R4) return false;
    }
    // R4b: two zero variances
    {
        Value d1 = make_leaf_independent(1, "d1", Rat(1), Rat(0));
        Value d2 = make_leaf_independent(2, "d2", Rat(1), Rat(0));
        auto r4b_seq = fuse_seq(d1, d2, nullptr);
        auto r4b_joint = fuse_joint({d1, d2});
        if (r4b_seq.status != Status::R4 || r4b_joint.status != Status::R4) return false;
    }
    // R5: more than 4 observations
    {
        std::vector<Value> five;
        for (int i = 1; i <= 5; ++i) {
            five.push_back(make_leaf_independent(i, "o" + std::to_string(i), Rat(i), Rat(1)));
        }
        auto r5_joint = fuse_joint(five);
        auto f12 = fuse_seq(five[0], five[1], nullptr);
        auto f34 = fuse_seq(five[2], five[3], nullptr);
        auto f1234 = fuse_seq(f12.value, f34.value, nullptr);
        auto r5_seq = fuse_seq(f1234.value, five[4], nullptr);
        if (r5_joint.status != Status::R5 || r5_seq.status != Status::R5) return false;
    }
    return true;
}

// ============================================================================
// 200,000 RANDOM EXACT POSITIVE-DEFINITE INSTANCES
// ============================================================================

struct XorShift64 {
    uint64_t state = 0x202612059E3779B9ULL;
    uint64_t next() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        return state;
    }
    int64_t range(int64_t lo, int64_t hi) {
        return lo + static_cast<int64_t>(next() % static_cast<uint64_t>(hi - lo + 1));
    }
    Rat rat_nonzero(int64_t max_abs_num, int64_t max_den) {
        int64_t n = 0;
        while (n == 0) n = range(-max_abs_num, max_abs_num);
        int64_t d = range(1, max_den);
        return Rat(n, d);
    }
    Rat rat_signed(int64_t max_abs_num, int64_t max_den) {
        return Rat(range(-max_abs_num, max_abs_num), range(1, max_den));
    }
    Rat rat_pos(int64_t max_num, int64_t max_den) {
        return Rat(range(1, max_num), range(1, max_den));
    }
};

bool values_equal_exact(const Value& a, const Value& b) {
    if (a.mean != b.mean) return false;
    if (variance(a) != variance(b)) return false;
    if (a.obs.size() != b.obs.size()) return false;
    for (size_t i = 0; i < a.obs.size(); ++i) {
        if (a.obs[i].obs_id != b.obs[i].obs_id || a.obs[i].weight != b.obs[i].weight) {
            return false;
        }
    }
    return true;
}

struct SuiteReport {
    int64_t total = 200000;
    int64_t fail_a = 0;
    int64_t fail_b = 0;
    int64_t fail_c = 0;
    int64_t fail_d = 0;
};

SuiteReport run_random_pd_suite() {
    SuiteReport rep;
    XorShift64 rng;

    for (int64_t inst = 0; inst < rep.total; ++inst) {
        // ---- (a) fuse_joint permutation-invariant & flattens nested joint nodes ----
        {
            // 4 correlated estimators sharing up to 4 sources + private residual_u2 > 0 => strictly PD
            std::array<Rat, 4> u2 = {
                rng.rat_pos(4, 3), rng.rat_pos(4, 3), rng.rat_pos(4, 3), rng.rat_pos(4, 3)
            };
            std::vector<Value> xs(4);
            for (int i = 0; i < 4; ++i) {
                std::vector<SourceTerm> srcs;
                for (int s = 0; s < 4; ++s) {
                    Rat c = rng.rat_signed(3, 3);
                    if (!c.is_zero()) srcs.push_back(SourceTerm{s + 1, c, u2[s]});
                }
                xs[i] = make_leaf_from_sources(i + 1, "x" + std::to_string(i + 1),
                                               rng.rat_signed(5, 3), srcs, rng.rat_pos(4, 3));
            }
            auto j_base = fuse_joint(xs);
            std::vector<Value> perm = {xs[2], xs[0], xs[3], xs[1]};
            auto j_perm = fuse_joint(perm);
            auto j1 = fuse_joint({xs[0], xs[1]});
            auto j2 = fuse_joint({xs[2], xs[3]});
            auto j_flat = (j1.status == Status::OK && j2.status == Status::OK)
                          ? fuse_joint({j1.value, j2.value})
                          : j1;
            if (j_base.status != Status::OK || j_perm.status != Status::OK || j_flat.status != Status::OK ||
                !values_equal_exact(j_base.value, j_perm.value) ||
                !values_equal_exact(j_base.value, j_flat.value)) {
                ++rep.fail_a;
            }
        }

        // ---- (b) fuse_joint variance <= min(left binary tree, right binary tree) of 3 estimators ----
        {
            // 3 estimators: private sources 1, 2, 3 + shared source 4 (total 4 sources => no truncation)
            Rat u_shared = rng.rat_pos(4, 3);
            std::vector<Value> xs(3);
            for (int i = 0; i < 3; ++i) {
                std::vector<SourceTerm> srcs = {
                    SourceTerm{i + 1, Rat(1), rng.rat_pos(4, 3)},
                    SourceTerm{4, rng.rat_signed(3, 3), u_shared}
                };
                xs[i] = make_leaf_from_sources(i + 1, "e" + std::to_string(i + 1),
                                               rng.rat_signed(5, 3), srcs, Rat(0));
            }
            auto t01 = fuse_seq(xs[0], xs[1], nullptr);
            auto t_left = (t01.status == Status::OK) ? fuse_seq(t01.value, xs[2], nullptr) : t01;
            auto t12 = fuse_seq(xs[1], xs[2], nullptr);
            auto t_right = (t12.status == Status::OK) ? fuse_seq(xs[0], t12.value, nullptr) : t12;
            auto j3 = fuse_joint(xs);
            if (t_left.status != Status::OK || t_right.status != Status::OK || j3.status != Status::OK) {
                ++rep.fail_b;
            } else {
                Rat vj = variance(j3.value);
                if (vj > variance(t_left.value) || vj > variance(t_right.value)) {
                    ++rep.fail_b;
                }
            }
        }

        // ---- (c) laminar binary tree of independent observations == fuse_joint of distinct obs ----
        {
            Value o0 = make_leaf_single_source(1, "o0", rng.rat_signed(5, 3), 1, rng.rat_pos(5, 3));
            Value o1 = make_leaf_single_source(2, "o1", rng.rat_signed(5, 3), 2, rng.rat_pos(5, 3));
            Value o2 = make_leaf_single_source(3, "o2", rng.rat_signed(5, 3), 3, rng.rat_pos(5, 3));
            Value o3 = make_leaf_single_source(4, "o3", rng.rat_signed(5, 3), 4, rng.rat_pos(5, 3));
            ObsEnv env = {{1, o0}, {2, o1}, {3, o2}, {4, o3}};

            bool ok_c = true;
            if ((inst & 1) == 0) {
                // Disjoint laminar tree ((o0 * o1) * (o2 * o3))
                auto a01 = fuse_seq(o0, o1, &env);
                auto a23 = fuse_seq(o2, o3, &env);
                auto tree = (a01.status == Status::OK && a23.status == Status::OK)
                            ? fuse_seq(a01.value, a23.value, &env)
                            : a01;
                auto j = fuse_joint({o0, o1, o2, o3});
                if (tree.status != Status::OK || j.status != Status::OK ||
                    !values_equal_exact(tree.value, j.value)) {
                    ok_c = false;
                }
            } else {
                // Nested laminar tree (((o0 * o1) * o0) * o2) -> distinct obs {o0, o1, o2}
                auto a01 = fuse_seq(o0, o1, &env);
                auto nest = (a01.status == Status::OK) ? fuse_seq(a01.value, o0, &env) : a01;
                auto tree = (nest.status == Status::OK) ? fuse_seq(nest.value, o2, &env) : nest;
                auto j = fuse_joint({o0, o1, o2});
                if (tree.status != Status::OK || j.status != Status::OK ||
                    !values_equal_exact(tree.value, j.value)) {
                    ok_c = false;
                }
            }
            if (!ok_c) ++rep.fail_c;
        }

        // ---- (d) Chong-Mori node == fuse_joint of union for independent observations ----
        {
            Value x = make_leaf_single_source(1, "x", rng.rat_signed(5, 3), 1, rng.rat_pos(5, 3));
            Value y = make_leaf_single_source(2, "y", rng.rat_signed(5, 3), 2, rng.rat_pos(5, 3));
            Value z = make_leaf_single_source(3, "z", rng.rat_signed(5, 3), 3, rng.rat_pos(5, 3));
            if ((inst & 1) == 0) {
                // 3-observation overlap: (z*x)*(y*z)
                ObsEnv env = {{1, x}, {2, y}, {3, z}};
                auto zx = fuse_seq(z, x, &env);
                auto yz = fuse_seq(y, z, &env);
                auto cm = (zx.status == Status::OK && yz.status == Status::OK)
                          ? fuse_seq(zx.value, yz.value, &env, true)
                          : zx;
                auto j = fuse_joint({x, y, z});
                if (cm.status != Status::OK || j.status != Status::OK ||
                    !cm.value.prov.chong_mori ||
                    cm.value.prov.subtracted_obs_ids != std::vector<int64_t>{3} ||
                    !values_equal_exact(cm.value, j.value)) {
                    ++rep.fail_d;
                }
            } else {
                // 4-observation overlap with 2 common observations: ((z*w)*x) * (y*(z*w))
                Value w = make_leaf_single_source(4, "w", rng.rat_signed(5, 3), 4, rng.rat_pos(5, 3));
                ObsEnv env = {{1, x}, {2, y}, {3, z}, {4, w}};
                auto zw = fuse_seq(z, w, &env);
                auto left = (zw.status == Status::OK) ? fuse_seq(zw.value, x, &env) : zw;
                auto right = (zw.status == Status::OK) ? fuse_seq(y, zw.value, &env) : zw;
                auto cm = (left.status == Status::OK && right.status == Status::OK)
                          ? fuse_seq(left.value, right.value, &env, true)
                          : left;
                auto j = fuse_joint({x, y, z, w});
                if (cm.status != Status::OK || j.status != Status::OK ||
                    !cm.value.prov.chong_mori ||
                    cm.value.prov.subtracted_obs_ids != std::vector<int64_t>{3, 4} ||
                    !values_equal_exact(cm.value, j.value)) {
                    ++rep.fail_d;
                }
            }
        }
    }

    return rep;
}

}  // namespace

int main(int argc, char** argv) {
    std::string table_path;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--table") == 0 && i + 1 < argc) {
            table_path = argv[++i];
        } else {
            std::cerr << "Unknown argument: " << argv[i] << "\n";
            return 2;
        }
    }

    bool witnesses_ok = false;
    std::vector<WitnessLine> lines = run_adr_witnesses(witnesses_ok);

    if (!table_path.empty()) {
        std::ofstream ofs(table_path);
        if (!ofs) {
            std::cerr << "Failed to open table output file: " << table_path << "\n";
            return 2;
        }
        for (const auto& l : lines) {
            ofs << l.to_line() << "\n";
        }
    }

    for (const auto& l : lines) {
        std::cout << l.to_line() << "\n";
    }

    const bool refusals_ok = run_refusal_self_checks();
    const SuiteReport rep = run_random_pd_suite();

    std::cout << "# REFUSALS_R2_R4_R5 " << (refusals_ok ? "PASS" : "FAIL") << "\n";
    std::cout << "# WITNESSES_W1_W5 " << (witnesses_ok ? "PASS" : "FAIL") << "\n";
    std::cout << "# RANDOM_PD N=" << rep.total
              << " fail_a=" << rep.fail_a
              << " fail_b=" << rep.fail_b
              << " fail_c=" << rep.fail_c
              << " fail_d=" << rep.fail_d << "\n";

    if (!witnesses_ok || !refusals_ok ||
        rep.fail_a != 0 || rep.fail_b != 0 || rep.fail_c != 0 || rep.fail_d != 0) {
        return 1;
    }
    return 0;
}
