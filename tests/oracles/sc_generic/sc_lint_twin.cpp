// Independent C++23 twin for Generic Sounio Core (SCG) Lint.
// Implemented directly from docs/compiler/SC_GRAMMAR_AND_TYPING.md §1–§7.

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

namespace scg {

// ---------- Fatal syntax / usage / limit error (exit status 2, no verdict) ----------
struct FatalError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// ---------- Static type-checker refusal (exit status 0, "refused CODE\n") ----------
struct Refusal : std::runtime_error {
    std::string code;
    explicit Refusal(std::string c) : std::runtime_error(c), code(std::move(c)) {}
};

// ---------- Arbitrary-precision signed integer (base 2^30) ----------
struct BigInt {
    static constexpr uint32_t BASE = 1u << 30;
    bool neg = false;
    std::vector<uint32_t> limbs; // little-endian; empty iff zero

    BigInt() = default;

    static BigInt from_int64(int64_t v) {
        BigInt r;
        if (v == 0) return r;
        uint64_t mag = 0;
        if (v < 0) {
            r.neg = true;
            mag = static_cast<uint64_t>(-(v + 1)) + 1u;
        } else {
            mag = static_cast<uint64_t>(v);
        }
        while (mag > 0) {
            r.limbs.push_back(static_cast<uint32_t>(mag % BASE));
            mag /= BASE;
        }
        return r;
    }

    static BigInt from_decimal(const std::string& s) {
        if (s.empty()) throw FatalError("empty integer");
        size_t i = 0;
        bool is_neg = false;
        if (s[i] == '-') {
            is_neg = true;
            ++i;
            if (i >= s.size()) throw FatalError("invalid integer");
        }
        if (s.size() - i > 1 && s[i] == '0') throw FatalError("leading zero");
        BigInt r;
        for (; i < s.size(); ++i) {
            char ch = s[i];
            if (ch < '0' || ch > '9') throw FatalError("non-digit in integer");
            uint32_t digit = static_cast<uint32_t>(ch - '0');
            uint64_t carry = digit;
            for (uint32_t& limb : r.limbs) {
                uint64_t cur = static_cast<uint64_t>(limb) * 10u + carry;
                limb = static_cast<uint32_t>(cur % BASE);
                carry = cur / BASE;
            }
            while (carry > 0) {
                r.limbs.push_back(static_cast<uint32_t>(carry % BASE));
                carry /= BASE;
            }
        }
        r.neg = is_neg && !r.limbs.empty();
        return r;
    }

    bool is_zero() const { return limbs.empty(); }

    void normalize() {
        while (!limbs.empty() && limbs.back() == 0) limbs.pop_back();
        if (limbs.empty()) neg = false;
    }

    static int cmp_mag(const BigInt& a, const BigInt& b) {
        if (a.limbs.size() != b.limbs.size())
            return a.limbs.size() < b.limbs.size() ? -1 : 1;
        for (size_t i = a.limbs.size(); i-- > 0;) {
            if (a.limbs[i] != b.limbs[i])
                return a.limbs[i] < b.limbs[i] ? -1 : 1;
        }
        return 0;
    }

    static int cmp(const BigInt& a, const BigInt& b) {
        if (a.neg != b.neg) return a.neg ? -1 : 1;
        int m = cmp_mag(a, b);
        return a.neg ? -m : m;
    }

    bool operator==(const BigInt& o) const { return neg == o.neg && limbs == o.limbs; }
    bool operator!=(const BigInt& o) const { return !(*this == o); }
    bool operator<(const BigInt& o) const { return cmp(*this, o) < 0; }
    bool operator<=(const BigInt& o) const { return cmp(*this, o) <= 0; }

    static BigInt add_mag(const BigInt& a, const BigInt& b) {
        BigInt r;
        size_t n = std::max(a.limbs.size(), b.limbs.size());
        r.limbs.reserve(n + 1);
        uint64_t carry = 0;
        for (size_t i = 0; i < n || carry; ++i) {
            uint64_t sum = carry;
            if (i < a.limbs.size()) sum += a.limbs[i];
            if (i < b.limbs.size()) sum += b.limbs[i];
            if (sum >= BASE) {
                r.limbs.push_back(static_cast<uint32_t>(sum - BASE));
                carry = 1;
            } else {
                r.limbs.push_back(static_cast<uint32_t>(sum));
                carry = 0;
            }
        }
        return r;
    }

    static BigInt sub_mag(const BigInt& a, const BigInt& b) {
        // assumes |a| >= |b|
        BigInt r;
        r.limbs.reserve(a.limbs.size());
        int64_t borrow = 0;
        for (size_t i = 0; i < a.limbs.size(); ++i) {
            int64_t cur = static_cast<int64_t>(a.limbs[i]) - borrow;
            if (i < b.limbs.size()) cur -= static_cast<int64_t>(b.limbs[i]);
            if (cur < 0) {
                cur += static_cast<int64_t>(BASE);
                borrow = 1;
            } else {
                borrow = 0;
            }
            r.limbs.push_back(static_cast<uint32_t>(cur));
        }
        r.normalize();
        return r;
    }

    BigInt negated() const {
        BigInt r = *this;
        if (!r.is_zero()) r.neg = !r.neg;
        return r;
    }

    static BigInt add(const BigInt& a, const BigInt& b) {
        if (a.is_zero()) return b;
        if (b.is_zero()) return a;
        if (a.neg == b.neg) {
            BigInt r = add_mag(a, b);
            r.neg = a.neg;
            r.normalize();
            return r;
        }
        int cm = cmp_mag(a, b);
        if (cm == 0) return BigInt{};
        if (cm > 0) {
            BigInt r = sub_mag(a, b);
            r.neg = a.neg;
            r.normalize();
            return r;
        }
        BigInt r = sub_mag(b, a);
        r.neg = b.neg;
        r.normalize();
        return r;
    }

    static BigInt mul(const BigInt& a, const BigInt& b) {
        if (a.is_zero() || b.is_zero()) return BigInt{};
        BigInt r;
        r.limbs.assign(a.limbs.size() + b.limbs.size(), 0);
        for (size_t i = 0; i < a.limbs.size(); ++i) {
            uint64_t carry = 0;
            for (size_t j = 0; j < b.limbs.size() || carry; ++j) {
                uint64_t cur = static_cast<uint64_t>(r.limbs[i + j]) + carry;
                if (j < b.limbs.size()) {
                    cur += static_cast<uint64_t>(a.limbs[i]) * static_cast<uint64_t>(b.limbs[j]);
                }
                r.limbs[i + j] = static_cast<uint32_t>(cur % BASE);
                carry = cur / BASE;
            }
        }
        r.neg = (a.neg != b.neg);
        r.normalize();
        return r;
    }

    std::string to_string() const {
        if (is_zero()) return "0";
        std::vector<uint32_t> tmp = limbs;
        std::string digits;
        while (!tmp.empty()) {
            uint64_t rem = 0;
            for (size_t i = tmp.size(); i-- > 0;) {
                uint64_t cur = (rem << 30) | tmp[i];
                tmp[i] = static_cast<uint32_t>(cur / 1000000000ull);
                rem = cur % 1000000000ull;
            }
            while (!tmp.empty() && tmp.back() == 0) tmp.pop_back();
            std::string chunk = std::to_string(rem);
            if (!tmp.empty()) {
                chunk = std::string(9 - chunk.size(), '0') + chunk;
            }
            std::reverse(chunk.begin(), chunk.end());
            digits += chunk;
        }
        if (neg) digits.push_back('-');
        std::reverse(digits.begin(), digits.end());
        return digits;
    }
};

// ---------- Sources ----------
enum class SrcKind : int { Quantity = 0, Io = 1, Author = 2, Fresh = 3 };

struct Src {
    SrcKind kind;
    BigInt n;
    BigInt a;                  // io: digest, author: label
    BigInt b;                  // io: row
    std::vector<BigInt> path;  // fresh: innermost site first
    bool has_sym = false;      // fresh: symbolic tail π

    bool is_releasing() const {
        return kind == SrcKind::Quantity || kind == SrcKind::Io;
    }

    static int cmp(const Src& x, const Src& y) {
        if (x.kind != y.kind) return static_cast<int>(x.kind) < static_cast<int>(y.kind) ? -1 : 1;
        if (int c = BigInt::cmp(x.n, y.n); c != 0) return c;
        switch (x.kind) {
            case SrcKind::Quantity: return 0;
            case SrcKind::Io:
                if (int c = BigInt::cmp(x.a, y.a); c != 0) return c;
                return BigInt::cmp(x.b, y.b);
            case SrcKind::Author:
                return BigInt::cmp(x.a, y.a);
            case SrcKind::Fresh: {
                size_t m = std::min(x.path.size(), y.path.size());
                for (size_t i = 0; i < m; ++i) {
                    if (int c = BigInt::cmp(x.path[i], y.path[i]); c != 0) return c;
                }
                if (x.path.size() != y.path.size()) return x.path.size() < y.path.size() ? -1 : 1;
                if (x.has_sym != y.has_sym) return x.has_sym ? 1 : -1;
                return 0;
            }
        }
        return 0;
    }

    bool operator==(const Src& o) const { return cmp(*this, o) == 0; }
    bool operator<(const Src& o) const { return cmp(*this, o) < 0; }

    std::string to_string() const {
        switch (kind) {
            case SrcKind::Quantity: return "q" + n.to_string();
            case SrcKind::Io: return "i" + n.to_string() + "." + a.to_string() + "." + b.to_string();
            case SrcKind::Author: return "a" + n.to_string() + "." + a.to_string();
            case SrcKind::Fresh: {
                std::string s = "r" + n.to_string() + "[";
                for (size_t i = 0; i < path.size(); ++i) {
                    if (i > 0) s.push_back(',');
                    s += path[i].to_string();
                }
                s.push_back(']');
                return s;
            }
        }
        return "";
    }
};

struct Path {
    std::vector<BigInt> sites; // innermost site first
    bool has_sym = false;

    Path extended(const BigInt& site) const {
        Path p;
        p.sites.reserve(sites.size() + 1);
        p.sites.push_back(site);
        for (const auto& s : sites) p.sites.push_back(s);
        p.has_sym = has_sym;
        return p;
    }
};

static Src instantiate_src_path(const Src& s, const Path& tail) {
    if (s.kind != SrcKind::Fresh || !s.has_sym) return s;
    Src out = s;
    out.path.reserve(s.path.size() + tail.sites.size());
    for (const auto& t : tail.sites) out.path.push_back(t);
    out.has_sym = tail.has_sym;
    return out;
}

// ---------- Sets and Forms ----------
struct SrcSet {
    bool unknown = false;
    std::vector<Src> elems; // sorted, deduplicated

    static SrcSet make_empty() { return SrcSet{false, {}}; }
    static SrcSet make_unknown() { return SrcSet{true, {}}; }
    static SrcSet singleton(const Src& s) { return SrcSet{false, {s}}; }

    void canonicalize() {
        std::sort(elems.begin(), elems.end());
        elems.erase(std::unique(elems.begin(), elems.end()), elems.end());
    }

    bool is_empty() const { return !unknown && elems.empty(); }
    bool is_known_nonempty() const { return !unknown && !elems.empty(); }

    bool contains(const Src& s) const {
        return std::binary_search(elems.begin(), elems.end(), s);
    }

    bool operator==(const SrcSet& o) const {
        return unknown == o.unknown && elems == o.elems;
    }

    static SrcSet join(const SrcSet& a, const SrcSet& b) {
        if (a.unknown || b.unknown) return make_unknown();
        SrcSet r;
        r.elems.reserve(a.elems.size() + b.elems.size());
        std::merge(a.elems.begin(), a.elems.end(), b.elems.begin(), b.elems.end(),
                   std::back_inserter(r.elems));
        r.elems.erase(std::unique(r.elems.begin(), r.elems.end()), r.elems.end());
        return r;
    }

    static SrcSet with_src(const SrcSet& a, const Src& s) {
        if (a.unknown) return make_unknown();
        SrcSet r = a;
        auto it = std::lower_bound(r.elems.begin(), r.elems.end(), s);
        if (it == r.elems.end() || !(*it == s)) r.elems.insert(it, s);
        return r;
    }

    static bool disjoint(const SrcSet& a, const SrcSet& b) {
        if (a.unknown || b.unknown) return false;
        size_t i = 0, j = 0;
        while (i < a.elems.size() && j < b.elems.size()) {
            int c = Src::cmp(a.elems[i], b.elems[j]);
            if (c == 0) return false;
            if (c < 0) ++i;
            else ++j;
        }
        return true;
    }

    SrcSet instantiate_path(const Path& tail) const {
        if (unknown) return make_unknown();
        SrcSet r;
        r.elems.reserve(elems.size());
        for (const auto& s : elems) r.elems.push_back(instantiate_src_path(s, tail));
        r.canonicalize();
        return r;
    }

    std::string to_string() const {
        if (unknown) return "?";
        std::string s = "{";
        for (size_t i = 0; i < elems.size(); ++i) {
            if (i > 0) s.push_back(',');
            s += elems[i].to_string();
        }
        s.push_back('}');
        return s;
    }
};

struct RawForm {
    bool known = false;
    std::vector<std::pair<Src, BigInt>> terms;

    static RawForm none() { return RawForm{false, {}}; }
    static RawForm empty() { return RawForm{true, {}}; }

    bool is_known_empty() const { return known && terms.empty(); }

    bool operator==(const RawForm& o) const {
        if (known != o.known) return false;
        if (!known) return true;
        return terms == o.terms;
    }

    static RawForm scale(const BigInt& c, const RawForm& f) {
        if (!f.known) return none();
        RawForm r{true, {}};
        r.terms.reserve(f.terms.size());
        for (const auto& [s, k] : f.terms) r.terms.emplace_back(s, BigInt::mul(c, k));
        return r;
    }

    static RawForm concat(const RawForm& a, const RawForm& b) {
        if (!a.known || !b.known) return none();
        RawForm r{true, {}};
        r.terms.reserve(a.terms.size() + b.terms.size());
        for (const auto& t : a.terms) r.terms.push_back(t);
        for (const auto& t : b.terms) r.terms.push_back(t);
        return r;
    }

    bool is_live() const {
        // Assumes known == true
        std::map<Src, BigInt> releasing_sums;
        for (const auto& [s, coeff] : terms) {
            if (s.is_releasing()) {
                auto it = releasing_sums.find(s);
                if (it == releasing_sums.end()) releasing_sums.emplace(s, coeff);
                else it->second = BigInt::add(it->second, coeff);
            } else {
                if (!coeff.is_zero()) return true;
            }
        }
        for (const auto& [s, sum] : releasing_sums) {
            if (!sum.is_zero()) return true;
        }
        return false;
    }

    RawForm instantiate_path(const Path& tail) const {
        if (!known) return none();
        RawForm r{true, {}};
        r.terms.reserve(terms.size());
        for (const auto& [s, c] : terms) r.terms.emplace_back(instantiate_src_path(s, tail), c);
        return r;
    }

    std::string to_string() const {
        if (!known) return "?";
        std::string s = "[";
        for (size_t i = 0; i < terms.size(); ++i) {
            if (i > 0) s.push_back(',');
            s += terms[i].first.to_string() + ":" + terms[i].second.to_string();
        }
        s.push_back(']');
        return s;
    }
};

// ---------- Types ----------
struct Ty;
using TyPtr = std::shared_ptr<const Ty>;

struct TyNum {};
struct TyDiscard { std::string reason; };
struct TyKnow { SrcSet A; SrcSet K; RawForm f; };
struct TyPair { TyPtr left; TyPtr right; };
struct TyVar { size_t idx; };
struct TySeal { TyPtr inner; }; // normalized: inner is always TyVar
struct TySelf {};

struct Ty {
    std::variant<TyNum, TyDiscard, TyKnow, TyPair, TyVar, TySeal, TySelf> v;
    explicit Ty(decltype(v) val) : v(std::move(val)) {}
};

static TyPtr ty_num() {
    static const TyPtr p = std::make_shared<Ty>(TyNum{});
    return p;
}
static TyPtr ty_self() {
    static const TyPtr p = std::make_shared<Ty>(TySelf{});
    return p;
}
static TyPtr ty_discard(std::string r) {
    return std::make_shared<Ty>(TyDiscard{std::move(r)});
}
static TyPtr ty_know(SrcSet A, SrcSet K, RawForm f) {
    return std::make_shared<Ty>(TyKnow{std::move(A), std::move(K), std::move(f)});
}
static TyPtr ty_top_know() {
    return ty_know(SrcSet::make_unknown(), SrcSet::make_unknown(), RawForm::none());
}
static TyPtr ty_nok_know() {
    return ty_know(SrcSet::make_unknown(), SrcSet::make_empty(), RawForm::empty());
}
static TyPtr ty_exact_know() {
    return ty_know(SrcSet::make_empty(), SrcSet::make_empty(), RawForm::empty());
}
static TyPtr ty_pair(TyPtr l, TyPtr r) {
    return std::make_shared<Ty>(TyPair{std::move(l), std::move(r)});
}
static TyPtr ty_var(size_t idx) {
    return std::make_shared<Ty>(TyVar{idx});
}

static bool ty_eq(const TyPtr& a, const TyPtr& b) {
    if (a->v.index() != b->v.index()) return false;
    if (std::holds_alternative<TyNum>(a->v) || std::holds_alternative<TySelf>(a->v)) return true;
    if (auto* da = std::get_if<TyDiscard>(&a->v)) return da->reason == std::get<TyDiscard>(b->v).reason;
    if (auto* ka = std::get_if<TyKnow>(&a->v)) {
        const auto& kb = std::get<TyKnow>(b->v);
        return ka->A == kb.A && ka->K == kb.K && ka->f == kb.f;
    }
    if (auto* pa = std::get_if<TyPair>(&a->v)) {
        const auto& pb = std::get<TyPair>(b->v);
        return ty_eq(pa->left, pb.left) && ty_eq(pa->right, pb.right);
    }
    if (auto* va = std::get_if<TyVar>(&a->v)) return va->idx == std::get<TyVar>(b->v).idx;
    if (auto* sa = std::get_if<TySeal>(&a->v)) return ty_eq(sa->inner, std::get<TySeal>(b->v).inner);
    return false;
}

static TyPtr apply_seal(const TyPtr& t) {
    if (std::holds_alternative<TyNum>(t->v) || std::holds_alternative<TyDiscard>(t->v)) return t;
    if (std::holds_alternative<TyKnow>(t->v)) return ty_top_know();
    if (auto* p = std::get_if<TyPair>(&t->v)) return ty_pair(apply_seal(p->left), apply_seal(p->right));
    if (std::holds_alternative<TyVar>(t->v)) return std::make_shared<Ty>(TySeal{t});
    if (auto* s = std::get_if<TySeal>(&t->v)) return apply_seal(s->inner);
    throw FatalError("cannot seal Self");
}

static TyPtr subst_self(const TyPtr& t, const TyPtr& rep) {
    if (std::holds_alternative<TySelf>(t->v)) return rep;
    if (auto* p = std::get_if<TyPair>(&t->v)) return ty_pair(subst_self(p->left, rep), subst_self(p->right, rep));
    return t;
}

static TyPtr subst_and_path(const TyPtr& t, const std::vector<TyPtr>& targs, const Path* path_opt) {
    if (std::holds_alternative<TyNum>(t->v) || std::holds_alternative<TyDiscard>(t->v)) return t;
    if (auto* k = std::get_if<TyKnow>(&t->v)) {
        if (!path_opt) return t;
        return ty_know(k->A.instantiate_path(*path_opt),
                       k->K.instantiate_path(*path_opt),
                       k->f.instantiate_path(*path_opt));
    }
    if (auto* p = std::get_if<TyPair>(&t->v)) {
        return ty_pair(subst_and_path(p->left, targs, path_opt),
                       subst_and_path(p->right, targs, path_opt));
    }
    if (auto* v = std::get_if<TyVar>(&t->v)) return targs.at(v->idx);
    if (auto* s = std::get_if<TySeal>(&t->v)) {
        return apply_seal(subst_and_path(s->inner, targs, path_opt));
    }
    throw FatalError("unexpected Self in substitution");
}

static std::string ty_to_string(const TyPtr& t) {
    if (std::holds_alternative<TyNum>(t->v)) return "num";
    if (auto* d = std::get_if<TyDiscard>(&t->v)) return "D(\"" + d->reason + "\")";
    if (auto* k = std::get_if<TyKnow>(&t->v)) {
        return "K[" + k->A.to_string() + ";" + k->K.to_string() + ";" + k->f.to_string() + "]";
    }
    if (auto* p = std::get_if<TyPair>(&t->v)) {
        return "(" + ty_to_string(p->left) + "," + ty_to_string(p->right) + ")";
    }
    throw FatalError("cannot print abstract type");
}

// ---------- Heads ----------
struct Head;
using HeadPtr = std::shared_ptr<const Head>;
struct HeadNum {};
struct HeadDiscard { std::string reason; };
struct HeadKnow {};
struct HeadPair { HeadPtr left; HeadPtr right; };
struct HeadBadClosedK {};

struct Head {
    std::variant<HeadNum, HeadDiscard, HeadKnow, HeadPair, HeadBadClosedK> v;
    explicit Head(decltype(v) val) : v(std::move(val)) {}
};

static bool head_has_bad_k(const HeadPtr& h) {
    if (std::holds_alternative<HeadBadClosedK>(h->v)) return true;
    if (auto* p = std::get_if<HeadPair>(&h->v)) return head_has_bad_k(p->left) || head_has_bad_k(p->right);
    return false;
}

static bool head_has_knowledge(const HeadPtr& h) {
    if (std::holds_alternative<HeadKnow>(h->v)) return true;
    if (auto* p = std::get_if<HeadPair>(&h->v)) return head_has_knowledge(p->left) || head_has_knowledge(p->right);
    return false;
}

static bool head_eq(const HeadPtr& a, const HeadPtr& b) {
    if (a->v.index() != b->v.index()) return false;
    if (std::holds_alternative<HeadNum>(a->v) || std::holds_alternative<HeadKnow>(a->v)) return true;
    if (auto* da = std::get_if<HeadDiscard>(&a->v)) return da->reason == std::get<HeadDiscard>(b->v).reason;
    if (auto* pa = std::get_if<HeadPair>(&a->v)) {
        const auto& pb = std::get<HeadPair>(b->v);
        return head_eq(pa->left, pb.left) && head_eq(pa->right, pb.right);
    }
    return false;
}

static bool head_matches_ty(const HeadPtr& h, const TyPtr& t) {
    if (std::holds_alternative<HeadNum>(h->v)) return std::holds_alternative<TyNum>(t->v);
    if (auto* hd = std::get_if<HeadDiscard>(&h->v)) {
        auto* td = std::get_if<TyDiscard>(&t->v);
        return td && td->reason == hd->reason;
    }
    if (std::holds_alternative<HeadKnow>(h->v)) return std::holds_alternative<TyKnow>(t->v);
    if (auto* hp = std::get_if<HeadPair>(&h->v)) {
        auto* tp = std::get_if<TyPair>(&t->v);
        return tp && head_matches_ty(hp->left, tp->left) && head_matches_ty(hp->right, tp->right);
    }
    return false;
}

static TyPtr head_to_rep(const HeadPtr& h, const SrcSet& know_k) {
    if (std::holds_alternative<HeadNum>(h->v)) return ty_num();
    if (auto* hd = std::get_if<HeadDiscard>(&h->v)) return ty_discard(hd->reason);
    if (std::holds_alternative<HeadKnow>(h->v)) {
        return ty_know(SrcSet::make_unknown(), know_k, RawForm::none());
    }
    if (auto* hp = std::get_if<HeadPair>(&h->v)) {
        return ty_pair(head_to_rep(hp->left, know_k), head_to_rep(hp->right, know_k));
    }
    throw FatalError("invalid head");
}

// ---------- AST ----------
enum class IdKind { Quantity, Io, Author };
struct KnightId {
    IdKind kind;
    BigInt key_a;
    BigInt key_b;
};

enum class ContractKind { Omitted, NoK, Exact, PreservesNoK };

struct Expr;
using ExprPtr = std::shared_ptr<const Expr>;

struct ExprLit { BigInt val; };
struct ExprVar { std::string name; };
struct ExprKnight { BigInt name; BigInt lo; BigInt hi; KnightId id; };
struct ExprGauss { BigInt name; BigInt sd; };
struct ExprLet { std::string name; ExprPtr init; ExprPtr body; };
struct ExprBin { char op; ExprPtr lhs; ExprPtr rhs; }; // '+', '-', ','
struct ExprScale { BigInt c; ExprPtr operand; };
struct ExprMul { BigInt node; ExprPtr lhs; ExprPtr rhs; };
struct ExprUn { std::string op; ExprPtr operand; }; // fst, snd, require, requireExact, opaque
struct ExprApply { std::string fn; BigInt site; std::vector<TyPtr> targs; ExprPtr arg; };
struct ExprMethod { std::string bound; std::string method; bool dispatch_know; TyPtr dispatch_ty; ExprPtr arg; };
struct ExprDrop { ExprPtr operand; std::optional<std::string> reason; };
struct ExprTrunc { ExprPtr operand; std::optional<std::string> method; };
struct ExprIndAdd { ExprPtr lhs; ExprPtr rhs; };
struct ExprRuntimeMix { ExprPtr lhs; ExprPtr rhs; };

struct Expr {
    std::variant<ExprLit, ExprVar, ExprKnight, ExprGauss, ExprLet, ExprBin, ExprScale,
                 ExprMul, ExprUn, ExprApply, ExprMethod, ExprDrop, ExprTrunc,
                 ExprIndAdd, ExprRuntimeMix> v;
    explicit Expr(decltype(v) val) : v(std::move(val)) {}
};

struct MethodDecl {
    std::string name;
    TyPtr input;
    bool is_tracked = false;
    TyPtr output; // null if is_tracked
    ContractKind contract = ContractKind::Omitted;
};

struct BoundDecl {
    std::string name;
    std::vector<MethodDecl> methods;
};

struct ImplMethod {
    std::string name;
    ExprPtr body;
};

struct ImplDecl {
    std::string bound;
    HeadPtr head;
    std::vector<ImplMethod> methods;
};

struct TParam {
    std::string name;
    std::vector<std::string> bounds;
};

struct FnDecl {
    std::string name;
    std::vector<TParam> tparams;
    std::string param_name;
    TyPtr param_ty;
    ExprPtr body;
};

struct Item {
    std::variant<BoundDecl, ImplDecl, FnDecl> v;
};

struct FileAst {
    std::vector<Item> items;
    ExprPtr run_expr;
};

// ---------- Lexer ----------
enum class TokKind {
    Ident, Nat, Str, Arrow,
    Lt, Gt, LParen, RParen, LBracket, RBracket, LBrace, RBrace,
    Comma, Semi, Colon, Dot, Eq, Plus, Minus, At, QMark,
    Eof
};

struct Token {
    TokKind kind;
    std::string text;
    bool adjacent_prev = false;
};

static bool is_reserved_word(const std::string& s) {
    static const std::unordered_set<std::string> reserved = {
        "run", "fn", "bound", "impl", "for", "contract", "tracked",
        "NoK", "Exact", "PreservesNoK", "num", "D", "Knowledge", "Self", "K",
        "let", "in", "scale", "mul", "fst", "snd", "require", "requireExact",
        "opaque", "drop", "trunc", "independentAdd", "runtimeMix",
        "knight", "gauss", "quantity", "io", "author"
    };
    return reserved.count(s) > 0;
}

static bool is_ident_start(char c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == '_';
}
static bool is_ident_char(char c) {
    return is_ident_start(c) || (c >= '0' && c <= '9');
}

static std::vector<Token> tokenize(const std::string& src) {
    size_t pos = 0;
    // Mandatory first line: exactly "# G0" or "# G1"
    if (src.size() < 4 || src[0] != '#' || src[1] != ' ' || src[2] != 'G' ||
        (src[3] != '0' && src[3] != '1')) {
        throw FatalError("missing # G0 / # G1 header");
    }
    pos = 4;
    if (pos < src.size() && src[pos] == '\r') ++pos;
    if (pos >= src.size() || src[pos] != '\n') throw FatalError("invalid header line");
    ++pos;

    std::vector<Token> toks;
    while (pos < src.size()) {
        size_t ws_start = pos;
        while (pos < src.size() &&
               (src[pos] == ' ' || src[pos] == '\t' || src[pos] == '\r' || src[pos] == '\n')) {
            ++pos;
        }
        if (pos >= src.size()) break;
        bool adj = (pos == ws_start) && !toks.empty();
        char c = src[pos];
        if (is_ident_start(c)) {
            size_t start = pos++;
            while (pos < src.size() && is_ident_char(src[pos])) ++pos;
            toks.push_back(Token{TokKind::Ident, src.substr(start, pos - start), adj});
        } else if (c >= '0' && c <= '9') {
            size_t start = pos++;
            while (pos < src.size() && src[pos] >= '0' && src[pos] <= '9') ++pos;
            std::string num = src.substr(start, pos - start);
            if (num.size() > 1 && num[0] == '0') throw FatalError("leading zero in natural");
            toks.push_back(Token{TokKind::Nat, std::move(num), adj});
        } else if (c == '"') {
            ++pos;
            size_t start = pos;
            while (pos < src.size() && src[pos] != '"') {
                unsigned char uc = static_cast<unsigned char>(src[pos]);
                if (uc < 32 || uc > 126 || src[pos] == '\\') throw FatalError("invalid string char");
                ++pos;
            }
            if (pos >= src.size()) throw FatalError("unterminated string");
            toks.push_back(Token{TokKind::Str, src.substr(start, pos - start), adj});
            ++pos;
        } else if (c == '-' && pos + 1 < src.size() && src[pos + 1] == '>') {
            toks.push_back(Token{TokKind::Arrow, "->", adj});
            pos += 2;
        } else {
            TokKind k;
            switch (c) {
                case '<': k = TokKind::Lt; break;
                case '>': k = TokKind::Gt; break;
                case '(': k = TokKind::LParen; break;
                case ')': k = TokKind::RParen; break;
                case '[': k = TokKind::LBracket; break;
                case ']': k = TokKind::RBracket; break;
                case '{': k = TokKind::LBrace; break;
                case '}': k = TokKind::RBrace; break;
                case ',': k = TokKind::Comma; break;
                case ';': k = TokKind::Semi; break;
                case ':': k = TokKind::Colon; break;
                case '.': k = TokKind::Dot; break;
                case '=': k = TokKind::Eq; break;
                case '+': k = TokKind::Plus; break;
                case '-': k = TokKind::Minus; break;
                case '@': k = TokKind::At; break;
                case '?': k = TokKind::QMark; break;
                default: throw FatalError("unexpected character");
            }
            toks.push_back(Token{k, std::string(1, c), adj});
            ++pos;
        }
    }
    toks.push_back(Token{TokKind::Eof, "", false});
    return toks;
}

// ---------- Parser ----------
class Parser {
public:
    explicit Parser(std::vector<Token> toks) : toks_(std::move(toks)) {}

    FileAst parse_file() {
        FileAst ast;
        while (peek().kind == TokKind::Ident && peek().text != "run") {
            ast.items.push_back(parse_item());
        }
        expect_kw("run");
        ast.run_expr = parse_expr();
        if (peek().kind != TokKind::Eof) throw FatalError("expected EOF");
        return ast;
    }

private:
    std::vector<Token> toks_;
    size_t i_ = 0;
    std::vector<std::string> current_tparams_;
    bool allow_self_ = false;

    const Token& peek(size_t off = 0) const {
        if (i_ + off >= toks_.size()) return toks_.back();
        return toks_[i_ + off];
    }
    const Token& consume() { return toks_[i_++]; }
    bool match(TokKind k) {
        if (peek().kind == k) { ++i_; return true; }
        return false;
    }
    bool match_kw(const std::string& kw) {
        if (peek().kind == TokKind::Ident && peek().text == kw) { ++i_; return true; }
        return false;
    }
    void expect(TokKind k) {
        if (peek().kind != k) throw FatalError("unexpected token, got: " + peek().text);
        ++i_;
    }
    void expect_kw(const std::string& kw) {
        if (peek().kind != TokKind::Ident || peek().text != kw) {
            throw FatalError("expected keyword " + kw + ", got: " + peek().text);
        }
        ++i_;
    }
    std::string parse_name() {
        const Token& t = peek();
        if (t.kind != TokKind::Ident || is_reserved_word(t.text)) {
            throw FatalError("expected non-reserved identifier, got: " + t.text);
        }
        ++i_;
        return t.text;
    }
    BigInt parse_nat() {
        const Token& t = peek();
        if (t.kind != TokKind::Nat) throw FatalError("expected natural number");
        ++i_;
        return BigInt::from_decimal(t.text);
    }
    BigInt parse_int() {
        if (peek().kind == TokKind::Minus) {
            consume();
            const Token& n = peek();
            if (n.kind != TokKind::Nat || !n.adjacent_prev) throw FatalError("invalid negative integer");
            ++i_;
            return BigInt::from_decimal("-" + n.text);
        }
        return parse_nat();
    }
    std::string parse_str() {
        const Token& t = peek();
        if (t.kind != TokKind::Str) throw FatalError("expected string literal");
        ++i_;
        return t.text;
    }

    Src parse_src() {
        const Token& t = peek();
        if (t.kind != TokKind::Ident || t.text.size() < 2) throw FatalError("expected source");
        char tag = t.text[0];
        std::string first_digits = t.text.substr(1);
        for (char c : first_digits) {
            if (c < '0' || c > '9') throw FatalError("invalid source digits");
        }
        if (first_digits.size() > 1 && first_digits[0] == '0') throw FatalError("leading zero in src");
        BigInt n = BigInt::from_decimal(first_digits);
        ++i_;
        if (tag == 'q') return Src{SrcKind::Quantity, std::move(n), {}, {}, {}, false};
        if (tag == 'i') {
            expect(TokKind::Dot);
            BigInt d = parse_nat();
            expect(TokKind::Dot);
            BigInt r = parse_nat();
            return Src{SrcKind::Io, std::move(n), std::move(d), std::move(r), {}, false};
        }
        if (tag == 'a') {
            expect(TokKind::Dot);
            BigInt l = parse_nat();
            return Src{SrcKind::Author, std::move(n), std::move(l), {}, {}, false};
        }
        if (tag == 'r') {
            expect(TokKind::LBracket);
            std::vector<BigInt> path;
            if (peek().kind != TokKind::RBracket) {
                path.push_back(parse_nat());
                while (match(TokKind::Comma)) path.push_back(parse_nat());
            }
            expect(TokKind::RBracket);
            return Src{SrcKind::Fresh, std::move(n), {}, {}, std::move(path), false};
        }
        throw FatalError("invalid source tag");
    }

    SrcSet parse_set() {
        if (match(TokKind::QMark)) return SrcSet::make_unknown();
        expect(TokKind::LBrace);
        SrcSet s;
        if (peek().kind != TokKind::RBrace) {
            s.elems.push_back(parse_src());
            while (match(TokKind::Comma)) s.elems.push_back(parse_src());
        }
        expect(TokKind::RBrace);
        s.canonicalize();
        return s;
    }

    RawForm parse_form() {
        if (match(TokKind::QMark)) return RawForm::none();
        expect(TokKind::LBracket);
        RawForm f = RawForm::empty();
        if (peek().kind != TokKind::RBracket) {
            auto parse_entry = [&]() {
                Src s = parse_src();
                expect(TokKind::Colon);
                BigInt c = parse_int();
                f.terms.emplace_back(std::move(s), std::move(c));
            };
            parse_entry();
            while (match(TokKind::Comma)) parse_entry();
        }
        expect(TokKind::RBracket);
        return f;
    }

    TyPtr parse_tracked_ty() {
        expect_kw("K");
        expect(TokKind::LBracket);
        SrcSet A = parse_set();
        expect(TokKind::Semi);
        SrcSet K = parse_set();
        expect(TokKind::Semi);
        RawForm f = parse_form();
        expect(TokKind::RBracket);
        if (f.known && !K.unknown) {
            for (const auto& [s, _] : f.terms) {
                if (!K.contains(s)) throw FatalError("form source not in known K");
            }
        }
        return ty_know(std::move(A), std::move(K), std::move(f));
    }

    TyPtr parse_ty() {
        if (match_kw("num")) return ty_num();
        if (allow_self_ && match_kw("Self")) return ty_self();
        if (match_kw("D")) {
            expect(TokKind::LParen);
            std::string r = parse_str();
            if (r.empty()) throw FatalError("empty discard reason in type");
            expect(TokKind::RParen);
            return ty_discard(std::move(r));
        }
        if (peek().kind == TokKind::Ident && peek().text == "K") {
            return parse_tracked_ty();
        }
        if (match(TokKind::LParen)) {
            TyPtr l = parse_ty();
            expect(TokKind::Comma);
            TyPtr r = parse_ty();
            expect(TokKind::RParen);
            return ty_pair(std::move(l), std::move(r));
        }
        std::string nm = parse_name();
        for (size_t k = 0; k < current_tparams_.size(); ++k) {
            if (current_tparams_[k] == nm) return ty_var(k);
        }
        throw FatalError("unknown type variable: " + nm);
    }

    HeadPtr parse_head() {
        if (match_kw("num")) return std::make_shared<Head>(HeadNum{});
        if (match_kw("Knowledge")) return std::make_shared<Head>(HeadKnow{});
        if (match_kw("D")) {
            expect(TokKind::LParen);
            std::string r = parse_str();
            if (r.empty()) throw FatalError("empty discard reason in head");
            expect(TokKind::RParen);
            return std::make_shared<Head>(HeadDiscard{std::move(r)});
        }
        if (peek().kind == TokKind::Ident && peek().text == "K") {
            (void)parse_tracked_ty();
            return std::make_shared<Head>(HeadBadClosedK{});
        }
        if (match(TokKind::LParen)) {
            HeadPtr l = parse_head();
            expect(TokKind::Comma);
            HeadPtr r = parse_head();
            expect(TokKind::RParen);
            return std::make_shared<Head>(HeadPair{std::move(l), std::move(r)});
        }
        throw FatalError("invalid head syntax");
    }

    KnightId parse_knight_id() {
        if (match_kw("quantity")) return KnightId{IdKind::Quantity, {}, {}};
        if (match_kw("io")) {
            expect(TokKind::LParen);
            BigInt d = parse_nat();
            expect(TokKind::Comma);
            BigInt r = parse_nat();
            expect(TokKind::RParen);
            return KnightId{IdKind::Io, std::move(d), std::move(r)};
        }
        if (match_kw("author")) {
            expect(TokKind::LParen);
            BigInt l = parse_nat();
            expect(TokKind::RParen);
            return KnightId{IdKind::Author, std::move(l), {}};
        }
        throw FatalError("invalid knight id");
    }

    ExprPtr parse_expr() {
        const Token& t = peek();
        if (t.kind == TokKind::Nat || t.kind == TokKind::Minus) {
            return std::make_shared<Expr>(ExprLit{parse_int()});
        }
        if (t.kind == TokKind::LParen) {
            consume();
            ExprPtr e1 = parse_expr();
            if (match(TokKind::Plus)) {
                ExprPtr e2 = parse_expr();
                expect(TokKind::RParen);
                return std::make_shared<Expr>(ExprBin{'+', std::move(e1), std::move(e2)});
            }
            if (match(TokKind::Minus)) {
                ExprPtr e2 = parse_expr();
                expect(TokKind::RParen);
                return std::make_shared<Expr>(ExprBin{'-', std::move(e1), std::move(e2)});
            }
            if (match(TokKind::Comma)) {
                ExprPtr e2 = parse_expr();
                expect(TokKind::RParen);
                return std::make_shared<Expr>(ExprBin{',', std::move(e1), std::move(e2)});
            }
            throw FatalError("expected +, -, or , inside parens");
        }
        if (t.kind == TokKind::Ident) {
            if (t.text == "knight") {
                consume();
                expect(TokKind::LParen);
                BigInt nm = parse_nat();
                expect(TokKind::Comma);
                BigInt lo = parse_int();
                expect(TokKind::Comma);
                BigInt hi = parse_int();
                expect(TokKind::Comma);
                KnightId id = parse_knight_id();
                expect(TokKind::RParen);
                return std::make_shared<Expr>(ExprKnight{std::move(nm), std::move(lo), std::move(hi), std::move(id)});
            }
            if (t.text == "gauss") {
                consume();
                expect(TokKind::LParen);
                BigInt nm = parse_nat();
                expect(TokKind::Comma);
                BigInt sd = parse_int();
                expect(TokKind::RParen);
                return std::make_shared<Expr>(ExprGauss{std::move(nm), std::move(sd)});
            }
            if (t.text == "let") {
                consume();
                std::string nm = parse_name();
                expect(TokKind::Eq);
                ExprPtr init = parse_expr();
                expect_kw("in");
                ExprPtr body = parse_expr();
                return std::make_shared<Expr>(ExprLet{std::move(nm), std::move(init), std::move(body)});
            }
            if (t.text == "scale") {
                consume();
                expect(TokKind::LParen);
                BigInt c = parse_int();
                expect(TokKind::Comma);
                ExprPtr e = parse_expr();
                expect(TokKind::RParen);
                return std::make_shared<Expr>(ExprScale{std::move(c), std::move(e)});
            }
            if (t.text == "mul") {
                consume();
                expect(TokKind::LParen);
                BigInt node = parse_nat();
                expect(TokKind::Comma);
                ExprPtr e1 = parse_expr();
                expect(TokKind::Comma);
                ExprPtr e2 = parse_expr();
                expect(TokKind::RParen);
                return std::make_shared<Expr>(ExprMul{std::move(node), std::move(e1), std::move(e2)});
            }
            if (t.text == "fst" || t.text == "snd" || t.text == "require" ||
                t.text == "requireExact" || t.text == "opaque") {
                std::string op = consume().text;
                expect(TokKind::LParen);
                ExprPtr e = parse_expr();
                expect(TokKind::RParen);
                return std::make_shared<Expr>(ExprUn{std::move(op), std::move(e)});
            }
            if (t.text == "drop") {
                consume();
                expect(TokKind::LParen);
                ExprPtr e = parse_expr();
                std::optional<std::string> reason;
                if (match(TokKind::Comma)) reason = parse_str();
                expect(TokKind::RParen);
                return std::make_shared<Expr>(ExprDrop{std::move(e), std::move(reason)});
            }
            if (t.text == "trunc") {
                consume();
                expect(TokKind::LParen);
                ExprPtr e = parse_expr();
                std::optional<std::string> meth;
                if (match(TokKind::Comma)) {
                    const Token& mt = peek();
                    if (mt.kind != TokKind::Ident ||
                        (mt.text != "declared" && is_reserved_word(mt.text))) {
                        throw FatalError("expected truncation method name");
                    }
                    meth = consume().text;
                }
                expect(TokKind::RParen);
                return std::make_shared<Expr>(ExprTrunc{std::move(e), std::move(meth)});
            }
            if (t.text == "independentAdd") {
                consume();
                expect(TokKind::LParen);
                ExprPtr e1 = parse_expr();
                expect(TokKind::Comma);
                ExprPtr e2 = parse_expr();
                expect(TokKind::RParen);
                return std::make_shared<Expr>(ExprIndAdd{std::move(e1), std::move(e2)});
            }
            if (t.text == "runtimeMix") {
                consume();
                expect(TokKind::LParen);
                ExprPtr e1 = parse_expr();
                expect(TokKind::Comma);
                ExprPtr e2 = parse_expr();
                expect(TokKind::RParen);
                return std::make_shared<Expr>(ExprRuntimeMix{std::move(e1), std::move(e2)});
            }
            std::string nm = parse_name();
            if (match(TokKind::At)) {
                BigInt site = parse_nat();
                expect(TokKind::LBracket);
                std::vector<TyPtr> targs;
                targs.push_back(parse_ty());
                while (match(TokKind::Comma)) targs.push_back(parse_ty());
                expect(TokKind::RBracket);
                expect(TokKind::LParen);
                ExprPtr arg = parse_expr();
                expect(TokKind::RParen);
                return std::make_shared<Expr>(ExprApply{std::move(nm), std::move(site), std::move(targs), std::move(arg)});
            }
            if (match(TokKind::Dot)) {
                std::string m = parse_name();
                expect(TokKind::LBracket);
                bool disp_know = false;
                TyPtr disp_ty;
                if (match_kw("Knowledge")) {
                    disp_know = true;
                } else {
                    disp_ty = parse_ty();
                }
                expect(TokKind::RBracket);
                expect(TokKind::LParen);
                ExprPtr arg = parse_expr();
                expect(TokKind::RParen);
                return std::make_shared<Expr>(ExprMethod{std::move(nm), std::move(m), disp_know, std::move(disp_ty), std::move(arg)});
            }
            return std::make_shared<Expr>(ExprVar{std::move(nm)});
        }
        throw FatalError("unexpected token in expr: " + t.text);
    }

    Item parse_item() {
        if (match_kw("fn")) {
            std::string nm = parse_name();
            expect(TokKind::Lt);
            std::vector<TParam> tps;
            current_tparams_.clear();
            auto parse_tp = [&]() {
                TParam tp;
                tp.name = parse_name();
                if (match(TokKind::Colon)) {
                    tp.bounds.push_back(parse_name());
                    while (match(TokKind::Plus)) tp.bounds.push_back(parse_name());
                }
                current_tparams_.push_back(tp.name);
                tps.push_back(std::move(tp));
            };
            parse_tp();
            while (match(TokKind::Comma)) parse_tp();
            expect(TokKind::Gt);
            expect(TokKind::LParen);
            std::string pname = parse_name();
            expect(TokKind::Colon);
            allow_self_ = false;
            TyPtr pty = parse_ty();
            expect(TokKind::RParen);
            expect(TokKind::Eq);
            ExprPtr body = parse_expr();
            current_tparams_.clear();
            return Item{FnDecl{std::move(nm), std::move(tps), std::move(pname), std::move(pty), std::move(body)}};
        }
        if (match_kw("bound")) {
            std::string nm = parse_name();
            expect(TokKind::LBrace);
            BoundDecl bd;
            bd.name = std::move(nm);
            current_tparams_.clear();
            allow_self_ = true;
            if (peek().kind != TokKind::RBrace) {
                while (true) {
                    MethodDecl md;
                    md.name = parse_name();
                    expect(TokKind::Colon);
                    md.input = parse_ty();
                    expect(TokKind::Arrow);
                    if (match_kw("tracked")) {
                        md.is_tracked = true;
                    } else {
                        md.is_tracked = false;
                        md.output = parse_ty();
                    }
                    if (peek().kind == TokKind::Semi && peek(1).kind == TokKind::Ident && peek(1).text == "contract") {
                        consume();
                        consume();
                        if (!md.is_tracked) throw FatalError("contract only allowed on tracked");
                        if (match_kw("NoK")) md.contract = ContractKind::NoK;
                        else if (match_kw("Exact")) md.contract = ContractKind::Exact;
                        else if (match_kw("PreservesNoK")) md.contract = ContractKind::PreservesNoK;
                        else throw FatalError("invalid contract name");
                    }
                    bd.methods.push_back(std::move(md));
                    if (!match(TokKind::Semi)) break;
                }
            }
            allow_self_ = false;
            expect(TokKind::RBrace);
            return Item{std::move(bd)};
        }
        if (match_kw("impl")) {
            std::string bname = parse_name();
            expect_kw("for");
            HeadPtr head = parse_head();
            expect(TokKind::LBrace);
            ImplDecl id;
            id.bound = std::move(bname);
            id.head = std::move(head);
            current_tparams_.clear();
            allow_self_ = false;
            if (peek().kind != TokKind::RBrace) {
                auto parse_im = [&]() {
                    std::string m = parse_name();
                    expect(TokKind::Eq);
                    ExprPtr body = parse_expr();
                    id.methods.push_back(ImplMethod{std::move(m), std::move(body)});
                };
                parse_im();
                while (match(TokKind::Semi)) parse_im();
            }
            expect(TokKind::RBrace);
            return Item{std::move(id)};
        }
        throw FatalError("expected item declaration");
    }
};

// ---------- Whole-program Knight Consistency Check ----------
static void collect_knights(const ExprPtr& e, std::vector<std::tuple<BigInt, BigInt, BigInt>>& out) {
    if (auto* k = std::get_if<ExprKnight>(&e->v)) out.emplace_back(k->name, k->lo, k->hi);
    else if (auto* l = std::get_if<ExprLet>(&e->v)) { collect_knights(l->init, out); collect_knights(l->body, out); }
    else if (auto* b = std::get_if<ExprBin>(&e->v)) { collect_knights(b->lhs, out); collect_knights(b->rhs, out); }
    else if (auto* s = std::get_if<ExprScale>(&e->v)) collect_knights(s->operand, out);
    else if (auto* m = std::get_if<ExprMul>(&e->v)) { collect_knights(m->lhs, out); collect_knights(m->rhs, out); }
    else if (auto* u = std::get_if<ExprUn>(&e->v)) collect_knights(u->operand, out);
    else if (auto* a = std::get_if<ExprApply>(&e->v)) collect_knights(a->arg, out);
    else if (auto* md = std::get_if<ExprMethod>(&e->v)) collect_knights(md->arg, out);
    else if (auto* d = std::get_if<ExprDrop>(&e->v)) collect_knights(d->operand, out);
    else if (auto* tr = std::get_if<ExprTrunc>(&e->v)) collect_knights(tr->operand, out);
    else if (auto* ia = std::get_if<ExprIndAdd>(&e->v)) { collect_knights(ia->lhs, out); collect_knights(ia->rhs, out); }
    else if (auto* rm = std::get_if<ExprRuntimeMix>(&e->v)) { collect_knights(rm->lhs, out); collect_knights(rm->rhs, out); }
}

static void check_knight_consistency(const FileAst& ast) {
    std::vector<std::tuple<BigInt, BigInt, BigInt>> decls;
    for (const auto& item : ast.items) {
        if (auto* f = std::get_if<FnDecl>(&item.v)) collect_knights(f->body, decls);
        else if (auto* im = std::get_if<ImplDecl>(&item.v)) {
            for (const auto& m : im->methods) collect_knights(m.body, decls);
        }
    }
    collect_knights(ast.run_expr, decls);
    for (size_t i = 0; i < decls.size(); ++i) {
        for (size_t j = i + 1; j < decls.size(); ++j) {
            if (std::get<0>(decls[i]) == std::get<0>(decls[j])) {
                if (std::get<1>(decls[i]) != std::get<1>(decls[j]) ||
                    std::get<2>(decls[i]) != std::get<2>(decls[j])) {
                    throw Refusal("E314");
                }
            }
        }
    }
}

// ---------- Type Checker ----------
struct CheckedFn {
    FnDecl decl;
    TyPtr ret_ty;
};

struct RegisteredImpl {
    std::string bound;
    HeadPtr head;
};

class Checker {
public:
    Checker() {
        // Predeclared built-in structural bound Precise (no methods)
        bounds_.push_back(BoundDecl{"Precise", {}});
    }

    TyPtr check_file(const FileAst& ast) {
        check_knight_consistency(ast);
        for (const auto& item : ast.items) {
            if (auto* b = std::get_if<BoundDecl>(&item.v)) check_bound(*b);
            else if (auto* im = std::get_if<ImplDecl>(&item.v)) check_impl(*im);
            else if (auto* f = std::get_if<FnDecl>(&item.v)) check_fn(*f);
        }
        active_tparams_.clear();
        env_.clear();
        Path empty_path{{}, false};
        return check_expr(ast.run_expr, empty_path);
    }

private:
    std::vector<BoundDecl> bounds_;
    std::vector<RegisteredImpl> impls_;
    std::vector<CheckedFn> fns_;
    std::vector<TParam> active_tparams_;
    std::vector<std::pair<std::string, TyPtr>> env_;

    const BoundDecl* find_bound(const std::string& nm) const {
        for (const auto& b : bounds_) if (b.name == nm) return &b;
        return nullptr;
    }

    const CheckedFn* find_fn(const std::string& nm) const {
        for (const auto& f : fns_) if (f.decl.name == nm) return &f;
        return nullptr;
    }

    bool tparam_has_bound(size_t idx, const std::string& bname) const {
        if (idx >= active_tparams_.size()) return false;
        for (const auto& b : active_tparams_[idx].bounds) {
            if (b == bname) return true;
        }
        return false;
    }

    bool has_impl_matching(const std::string& bname, const TyPtr& t) const {
        for (const auto& im : impls_) {
            if (im.bound == bname && head_matches_ty(im.head, t)) return true;
        }
        return false;
    }

    bool has_exact_knowledge_impl(const std::string& bname) const {
        for (const auto& im : impls_) {
            if (im.bound == bname && std::holds_alternative<HeadKnow>(im.head->v)) return true;
        }
        return false;
    }

    bool satisfies_precise(const TyPtr& t) const {
        if (auto* tv = std::get_if<TyVar>(&t->v)) return tparam_has_bound(tv->idx, "Precise");
        if (std::holds_alternative<TyNum>(t->v) || std::holds_alternative<TyDiscard>(t->v)) return true;
        if (auto* k = std::get_if<TyKnow>(&t->v)) return k->K.is_empty();
        return false;
    }

    bool check_evidence(const std::string& bname, const TyPtr& t) const {
        if (bname == "Precise") return satisfies_precise(t);
        if (auto* tv = std::get_if<TyVar>(&t->v)) return tparam_has_bound(tv->idx, bname);
        if (std::holds_alternative<TySeal>(t->v)) return false;
        return has_impl_matching(bname, t);
    }

    bool preserves_nok_ok(const TyPtr& t) const {
        if (std::holds_alternative<TyNum>(t->v) || std::holds_alternative<TyDiscard>(t->v)) return true;
        if (auto* k = std::get_if<TyKnow>(&t->v)) return k->K.is_empty();
        if (auto* tv = std::get_if<TyVar>(&t->v)) return tparam_has_bound(tv->idx, "Precise");
        if (auto* p = std::get_if<TyPair>(&t->v)) {
            return preserves_nok_ok(p->left) && preserves_nok_ok(p->right);
        }
        return false;
    }

    TyPtr contract_result(ContractKind c, const TyPtr& actual_in) const {
        switch (c) {
            case ContractKind::Omitted: return ty_top_know();
            case ContractKind::NoK: return ty_nok_know();
            case ContractKind::Exact: return ty_exact_know();
            case ContractKind::PreservesNoK:
                return preserves_nok_ok(actual_in) ? ty_nok_know() : ty_top_know();
        }
        return ty_top_know();
    }

    bool match_knowledge_input(const TyPtr& sig_in, const TyPtr& actual) const {
        if (std::holds_alternative<TySelf>(sig_in->v)) {
            return std::holds_alternative<TyKnow>(actual->v);
        }
        if (auto* sp = std::get_if<TyPair>(&sig_in->v)) {
            auto* ap = std::get_if<TyPair>(&actual->v);
            return ap && match_knowledge_input(sp->left, ap->left) &&
                   match_knowledge_input(sp->right, ap->right);
        }
        return ty_eq(sig_in, actual);
    }

    bool check_self_refined(const HeadPtr& h, const TyPtr& res) const {
        if (std::holds_alternative<HeadNum>(h->v)) return std::holds_alternative<TyNum>(res->v);
        if (auto* hd = std::get_if<HeadDiscard>(&h->v)) {
            auto* rd = std::get_if<TyDiscard>(&res->v);
            return rd && rd->reason == hd->reason;
        }
        if (std::holds_alternative<HeadKnow>(h->v)) return std::holds_alternative<TyKnow>(res->v);
        if (auto* hp = std::get_if<HeadPair>(&h->v)) {
            auto* rp = std::get_if<TyPair>(&res->v);
            return rp && check_self_refined(hp->left, rp->left) &&
                   check_self_refined(hp->right, rp->right);
        }
        return false;
    }

    bool check_ordinary_result_refined(const TyPtr& decl, const TyPtr& res, const HeadPtr& h) const {
        if (std::holds_alternative<TySelf>(decl->v)) return check_self_refined(h, res);
        if (auto* dp = std::get_if<TyPair>(&decl->v)) {
            auto* rp = std::get_if<TyPair>(&res->v);
            return rp && check_ordinary_result_refined(dp->left, rp->left, h) &&
                   check_ordinary_result_refined(dp->right, rp->right, h);
        }
        return ty_eq(decl, res);
    }

    void check_bound(const BoundDecl& b) {
        if (b.name == "Precise" || find_bound(b.name) != nullptr) throw Refusal("E315");
        if (b.methods.empty()) throw Refusal("E315");
        std::unordered_set<std::string> seen;
        for (const auto& m : b.methods) {
            if (!seen.insert(m.name).second) throw Refusal("E315");
        }
        bounds_.push_back(b);
    }

    void check_impl(const ImplDecl& im) {
        if (im.bound == "Precise") throw Refusal("E315");
        const BoundDecl* bd = find_bound(im.bound);
        if (!bd) throw Refusal("E315");
        if (head_has_bad_k(im.head)) throw Refusal("E315");
        for (const auto& prev : impls_) {
            if (prev.bound == im.bound && head_eq(prev.head, im.head)) throw Refusal("E315");
        }
        // Must supply each declared method exactly once
        if (im.methods.size() != bd->methods.size()) throw Refusal("E315");
        std::unordered_set<std::string> seen;
        for (const auto& m : im.methods) {
            if (!seen.insert(m.name).second) throw Refusal("E315");
            bool found = false;
            for (const auto& dm : bd->methods) if (dm.name == m.name) { found = true; break; }
            if (!found) throw Refusal("E315");
        }

        bool has_k = head_has_knowledge(im.head);
        TyPtr rep_top = head_to_rep(im.head, SrcSet::make_unknown());
        TyPtr rep_nok = has_k ? head_to_rep(im.head, SrcSet::make_empty()) : nullptr;

        active_tparams_.clear();
        Path sym_path{{}, true};

        for (const auto& m : im.methods) {
            const MethodDecl* dm = nullptr;
            for (const auto& d : bd->methods) if (d.name == m.name) { dm = &d; break; }
            TyPtr in_top = subst_self(dm->input, rep_top);
            env_.clear();
            env_.emplace_back("x", in_top);
            TyPtr res_top = check_expr(m.body, sym_path);
            if (dm->is_tracked) {
                auto* rk = std::get_if<TyKnow>(&res_top->v);
                if (!rk) throw Refusal("E315");
                if (dm->contract == ContractKind::NoK && !rk->K.is_empty()) throw Refusal("E315");
                if (dm->contract == ContractKind::Exact && !(rk->A.is_empty() && rk->K.is_empty())) {
                    throw Refusal("E315");
                }
                if (dm->contract == ContractKind::PreservesNoK) {
                    if (!has_k) {
                        if (preserves_nok_ok(in_top) && !rk->K.is_empty()) throw Refusal("E315");
                    } else {
                        TyPtr in_nok = subst_self(dm->input, rep_nok);
                        env_.clear();
                        env_.emplace_back("x", in_nok);
                        TyPtr res_nok;
                        try {
                            res_nok = check_expr(m.body, sym_path);
                        } catch (const Refusal&) {
                            throw Refusal("E315");
                        }
                        auto* rk2 = std::get_if<TyKnow>(&res_nok->v);
                        if (!rk2) throw Refusal("E315");
                        if (preserves_nok_ok(in_nok) && !rk2->K.is_empty()) throw Refusal("E315");
                    }
                }
            } else {
                if (!has_k) {
                    TyPtr expected = subst_self(dm->output, rep_top);
                    if (!ty_eq(res_top, expected)) throw Refusal("E315");
                } else {
                    if (!check_ordinary_result_refined(dm->output, res_top, im.head)) {
                        throw Refusal("E315");
                    }
                }
            }
        }
        impls_.push_back(RegisteredImpl{im.bound, im.head});
    }

    void check_fn(const FnDecl& f) {
        if (find_fn(f.name) != nullptr) throw Refusal("E315");
        std::unordered_set<std::string> seen;
        for (const auto& tp : f.tparams) {
            if (!seen.insert(tp.name).second) throw Refusal("E315");
            for (const auto& bn : tp.bounds) {
                if (!find_bound(bn)) throw Refusal("E315");
            }
        }
        active_tparams_ = f.tparams;
        env_.clear();
        env_.emplace_back(f.param_name, f.param_ty);
        Path sym_path{{}, true};
        TyPtr ret = check_expr(f.body, sym_path);
        fns_.push_back(CheckedFn{f, std::move(ret)});
    }

    TyPtr add_types(const TyPtr& t1, const TyPtr& t2) const {
        if (std::holds_alternative<TyNum>(t1->v) && std::holds_alternative<TyNum>(t2->v)) {
            return ty_num();
        }
        if (std::holds_alternative<TyNum>(t1->v) && std::holds_alternative<TyKnow>(t2->v)) return t2;
        if (std::holds_alternative<TyKnow>(t1->v) && std::holds_alternative<TyNum>(t2->v)) return t1;
        auto* k1 = std::get_if<TyKnow>(&t1->v);
        auto* k2 = std::get_if<TyKnow>(&t2->v);
        if (k1 && k2) {
            return ty_know(SrcSet::join(k1->A, k2->A),
                           SrcSet::join(k1->K, k2->K),
                           RawForm::concat(k1->f, k2->f));
        }
        throw Refusal("E315");
    }

    TyPtr check_expr(const ExprPtr& e, const Path& path) {
        if (std::holds_alternative<ExprLit>(e->v)) return ty_num();
        if (auto* v = std::get_if<ExprVar>(&e->v)) {
            for (size_t i = env_.size(); i-- > 0;) {
                if (env_[i].first == v->name) return env_[i].second;
            }
            throw Refusal("E315");
        }
        if (auto* k = std::get_if<ExprKnight>(&e->v)) {
            if (!(k->lo <= k->hi)) throw Refusal("E314");
            Src h;
            h.n = k->name;
            if (k->id.kind == IdKind::Quantity) {
                h.kind = SrcKind::Quantity;
            } else if (k->id.kind == IdKind::Io) {
                h.kind = SrcKind::Io;
                h.a = k->id.key_a;
                h.b = k->id.key_b;
            } else {
                h.kind = SrcKind::Author;
                h.a = k->id.key_a;
            }
            RawForm f{true, {{h, BigInt::from_int64(1)}}};
            return ty_know(SrcSet::make_empty(), SrcSet::singleton(h), std::move(f));
        }
        if (auto* g = std::get_if<ExprGauss>(&e->v)) {
            Src h;
            h.kind = SrcKind::Quantity;
            h.n = g->name;
            return ty_know(SrcSet::singleton(h), SrcSet::make_empty(), RawForm::empty());
        }
        if (auto* lt = std::get_if<ExprLet>(&e->v)) {
            TyPtr init_ty = check_expr(lt->init, path);
            env_.emplace_back(lt->name, std::move(init_ty));
            TyPtr body_ty = check_expr(lt->body, path);
            env_.pop_back();
            return body_ty;
        }
        if (auto* bn = std::get_if<ExprBin>(&e->v)) {
            TyPtr t1 = check_expr(bn->lhs, path);
            TyPtr t2 = check_expr(bn->rhs, path);
            if (bn->op == ',') return ty_pair(std::move(t1), std::move(t2));
            if (bn->op == '+') return add_types(t1, t2);
            if (bn->op == '-') {
                if (auto* k2 = std::get_if<TyKnow>(&t2->v)) {
                    t2 = ty_know(k2->A, k2->K, RawForm::scale(BigInt::from_int64(-1), k2->f));
                } else if (!std::holds_alternative<TyNum>(t2->v)) {
                    throw Refusal("E315");
                }
                return add_types(t1, t2);
            }
            throw Refusal("E315");
        }
        if (auto* sc = std::get_if<ExprScale>(&e->v)) {
            TyPtr t = check_expr(sc->operand, path);
            if (std::holds_alternative<TyNum>(t->v)) return t;
            if (auto* k = std::get_if<TyKnow>(&t->v)) {
                return ty_know(k->A, k->K, RawForm::scale(sc->c, k->f));
            }
            throw Refusal("E315");
        }
        if (auto* ml = std::get_if<ExprMul>(&e->v)) {
            TyPtr t1 = check_expr(ml->lhs, path);
            TyPtr t2 = check_expr(ml->rhs, path);
            bool n1 = std::holds_alternative<TyNum>(t1->v);
            bool n2 = std::holds_alternative<TyNum>(t2->v);
            if (n1 && n2) return ty_num();
            if (n1) {
                auto* k2 = std::get_if<TyKnow>(&t2->v);
                if (!k2) throw Refusal("E315");
                return ty_know(k2->A, k2->K, k2->f.is_known_empty() ? RawForm::empty() : RawForm::none());
            }
            if (n2) {
                auto* k1 = std::get_if<TyKnow>(&t1->v);
                if (!k1) throw Refusal("E315");
                return ty_know(k1->A, k1->K, k1->f.is_known_empty() ? RawForm::empty() : RawForm::none());
            }
            auto* k1 = std::get_if<TyKnow>(&t1->v);
            auto* k2 = std::get_if<TyKnow>(&t2->v);
            if (!k1 || !k2) throw Refusal("E315");
            if (k1->A.is_empty() && k1->K.is_empty() && k2->A.is_empty() && k2->K.is_empty()) {
                return ty_exact_know();
            }
            Src fr;
            fr.kind = SrcKind::Fresh;
            fr.n = ml->node;
            fr.path = path.sites;
            fr.has_sym = path.has_sym;
            SrcSet A = SrcSet::with_src(SrcSet::join(k1->A, k2->A), fr);
            SrcSet K = (k1->K.is_empty() && k2->K.is_empty())
                           ? SrcSet::make_empty()
                           : SrcSet::with_src(SrcSet::join(k1->K, k2->K), fr);
            RawForm f = (k1->f.is_known_empty() && k2->f.is_known_empty())
                            ? RawForm::empty()
                            : RawForm::none();
            return ty_know(std::move(A), std::move(K), std::move(f));
        }
        if (auto* u = std::get_if<ExprUn>(&e->v)) {
            TyPtr t = check_expr(u->operand, path);
            if (u->op == "fst") {
                auto* p = std::get_if<TyPair>(&t->v);
                if (!p) throw Refusal("E315");
                return p->left;
            }
            if (u->op == "snd") {
                auto* p = std::get_if<TyPair>(&t->v);
                if (!p) throw Refusal("E315");
                return p->right;
            }
            if (u->op == "opaque") {
                return ty_top_know();
            }
            if (u->op == "require") {
                if (std::holds_alternative<TyNum>(t->v) || std::holds_alternative<TyDiscard>(t->v)) {
                    return ty_num();
                }
                if (auto* tv = std::get_if<TyVar>(&t->v)) {
                    if (tparam_has_bound(tv->idx, "Precise")) return ty_num();
                    throw Refusal("E314");
                }
                if (std::holds_alternative<TySeal>(t->v)) throw Refusal("E314");
                if (auto* k = std::get_if<TyKnow>(&t->v)) {
                    if (k->K.is_empty()) return ty_num();
                    if (k->f.known && !k->f.is_live()) return ty_num();
                    throw Refusal("E314");
                }
                throw Refusal("E315");
            }
            if (u->op == "requireExact") {
                if (std::holds_alternative<TyNum>(t->v)) return ty_num();
                if (std::holds_alternative<TyDiscard>(t->v)) throw Refusal("E352");
                if (std::holds_alternative<TyVar>(t->v) || std::holds_alternative<TySeal>(t->v)) {
                    throw Refusal("E230");
                }
                if (auto* k = std::get_if<TyKnow>(&t->v)) {
                    if (k->A.is_empty() && k->K.is_empty()) return ty_num();
                    throw Refusal("E230");
                }
                throw Refusal("E315");
            }
            throw Refusal("E315");
        }
        if (auto* d = std::get_if<ExprDrop>(&e->v)) {
            TyPtr t = check_expr(d->operand, path);
            if (!std::holds_alternative<TyNum>(t->v) &&
                !std::holds_alternative<TyKnow>(t->v) &&
                !std::holds_alternative<TyDiscard>(t->v)) {
                throw Refusal("E315");
            }
            if (!d->reason.has_value() || d->reason->empty()) throw Refusal("E351");
            return ty_discard(*d->reason);
        }
        if (auto* tr = std::get_if<ExprTrunc>(&e->v)) {
            TyPtr t = check_expr(tr->operand, path);
            if (!std::holds_alternative<TyNum>(t->v) &&
                !std::holds_alternative<TyKnow>(t->v) &&
                !std::holds_alternative<TyDiscard>(t->v)) {
                throw Refusal("E315");
            }
            if (tr->method.has_value()) {
                if (*tr->method == "declared") return t;
                throw Refusal("E353");
            }
            if (auto* k = std::get_if<TyKnow>(&t->v)) {
                if (k->A.is_known_nonempty() || k->K.is_known_nonempty()) throw Refusal("E350");
            }
            return t;
        }
        if (auto* ia = std::get_if<ExprIndAdd>(&e->v)) {
            TyPtr t1 = check_expr(ia->lhs, path);
            TyPtr t2 = check_expr(ia->rhs, path);
            auto* k1 = std::get_if<TyKnow>(&t1->v);
            auto* k2 = std::get_if<TyKnow>(&t2->v);
            if (!k1 || !k2 || !SrcSet::disjoint(k1->A, k2->A)) throw Refusal("E230");
            return add_types(t1, t2);
        }
        if (auto* rm = std::get_if<ExprRuntimeMix>(&e->v)) {
            TyPtr t1 = check_expr(rm->lhs, path);
            TyPtr t2 = check_expr(rm->rhs, path);
            if (std::holds_alternative<TyKnow>(t1->v) && std::holds_alternative<TyNum>(t2->v)) {
                throw Refusal("E313");
            }
            throw Refusal("E315");
        }
        if (auto* ap = std::get_if<ExprApply>(&e->v)) {
            const CheckedFn* cf = find_fn(ap->fn);
            if (!cf) throw Refusal("E315");
            if (ap->targs.size() != cf->decl.tparams.size()) throw Refusal("E315");
            // Check evidence BEFORE checking value operand
            for (size_t i = 0; i < cf->decl.tparams.size(); ++i) {
                for (const auto& bname : cf->decl.tparams[i].bounds) {
                    if (!check_evidence(bname, ap->targs[i])) throw Refusal("E315");
                }
            }
            TyPtr arg_ty = check_expr(ap->arg, path);
            TyPtr expected_param = subst_and_path(cf->decl.param_ty, ap->targs, nullptr);
            if (!ty_eq(arg_ty, expected_param)) throw Refusal("E315");
            Path call_path = path.extended(ap->site);
            return subst_and_path(cf->ret_ty, ap->targs, &call_path);
        }
        if (auto* md = std::get_if<ExprMethod>(&e->v)) {
            const BoundDecl* bd = find_bound(md->bound);
            if (!bd) throw Refusal("E315");
            const MethodDecl* dm = nullptr;
            for (const auto& d : bd->methods) if (d.name == md->method) { dm = &d; break; }
            if (!dm) throw Refusal("E315");
            if (md->dispatch_know) {
                if (!has_exact_knowledge_impl(md->bound)) throw Refusal("E315");
                TyPtr arg_ty = check_expr(md->arg, path);
                if (!match_knowledge_input(dm->input, arg_ty)) throw Refusal("E315");
                if (dm->is_tracked) return contract_result(dm->contract, arg_ty);
                return apply_seal(subst_self(dm->output, ty_top_know()));
            }
            if (!check_evidence(md->bound, md->dispatch_ty)) throw Refusal("E315");
            TyPtr arg_ty = check_expr(md->arg, path);
            TyPtr expected_in = subst_self(dm->input, md->dispatch_ty);
            if (!ty_eq(arg_ty, expected_in)) throw Refusal("E315");
            if (dm->is_tracked) return contract_result(dm->contract, arg_ty);
            return apply_seal(subst_self(dm->output, md->dispatch_ty));
        }
        throw Refusal("E315");
    }
};

} // namespace scg

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "usage: sc_lint_twin <file.scg>\n";
        return 2;
    }
    std::ifstream ifs(argv[1], std::ios::binary);
    if (!ifs) {
        std::cerr << "cannot open file: " << argv[1] << "\n";
        return 2;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    std::string content = oss.str();
    try {
        auto toks = scg::tokenize(content);
        scg::Parser parser(std::move(toks));
        scg::FileAst ast = parser.parse_file();
        scg::Checker checker;
        try {
            scg::TyPtr ty = checker.check_file(ast);
            std::cout << "typed " << scg::ty_to_string(ty) << "\n";
            return 0;
        } catch (const scg::Refusal& r) {
            std::cout << "refused " << r.code << "\n";
            return 0;
        }
    } catch (const scg::FatalError& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 2;
    }
}
