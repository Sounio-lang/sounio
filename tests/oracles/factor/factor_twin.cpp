// Independent C++23 twin for tests/run-pass/factor_stdlib.sio.
// The output is IEEE-754 f64 bit patterns, not decimal text, so the gate
// compares the complete witness results bit-for-bit.

#include <bit>
#include <cstdint>
#include <iostream>
#include <map>
#include <string>

struct F {
  double value;
  double private_var;
  std::map<std::int64_t, double> factors;
};

static F source(double value, std::int64_t id, double level, double coef = 1.0) {
  return {value, 0.0, {{id, level * coef}}};
}

static F add(const F& a, const F& b) {
  F out{a.value + b.value, a.private_var + b.private_var, a.factors};
  for (const auto& [id, amp] : b.factors) out.factors[id] += amp;
  return out;
}

static double variance(const F& x) {
  double out = x.private_var;
  for (const auto& [_, amp] : x.factors) out += amp * amp;
  return out;
}

static double covariance(const F& a, const F& b) {
  double out = 0.0;
  for (const auto& [id, amp] : a.factors) {
    const auto it = b.factors.find(id);
    if (it != b.factors.end()) out += amp * it->second;
  }
  return out;
}

static std::uint64_t bits(double x) {
  return std::bit_cast<std::uint64_t>(x);
}

static void emit(const std::string& label, double x) {
  std::cout << label << bits(x) << '\n';
}

int main() {
  const F x = source(10.0, 7, 2.0);
  const F y = source(20.0, 7, 3.0);

  const F five = add(add(add(add(source(1.0, 1, 1.0),
                                  source(1.0, 2, 2.0)),
                            source(1.0, 3, 3.0)),
                      source(1.0, 4, 4.0)),
                    source(1.0, 5, 5.0));

  // One live carrier: close the group into private variance.
  const F folded{1.0, 4.0, {}};

  // Two live carriers: move the group column to explicit source amplitudes.
  const F moved1 = source(1.0, 200, 2.0, 1.0);
  const F moved2 = source(2.0, 200, 2.0, 2.0);
  const F pop = source(0.0, 900, 1.0);
  const F p1 = add(moved1, pop);
  const F p2 = add(moved2, pop);

  const F a = source(10.0, 0, 1.0);
  const F b = source(20.0, 0, 2.0);
  const F ab = add(a, b);

  emit("COV ", covariance(x, y));
  emit("FIVE_VAR ", variance(five));
  emit("FOLD_VAR ", variance(folded));
  emit("MOVE_COV ", covariance(moved1, moved2));
  emit("POP_COV ", covariance(p1, p2));
  emit("AFF_VAR ", variance(ab));
  emit("AFF_COV ", covariance(a, ab));
  return 0;
}
