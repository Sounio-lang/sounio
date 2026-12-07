#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

struct TseitinBuilder {
  int num_vars = 0;
  std::vector<std::vector<int>> clauses;

  int new_var() { return ++num_vars; }

  void add_clause(std::initializer_list<int> lits) {
    clauses.emplace_back(lits);
  }

  void add_clause_vec(std::vector<int> lits) {
    clauses.push_back(std::move(lits));
  }

  // z <-> (x & y)
  int mk_and(int x, int y) {
    int z = new_var();
    add_clause({-x, -y, z});
    add_clause({x, -z});
    add_clause({y, -z});
    return z;
  }

  // z <-> (x | y)
  int mk_or(int x, int y) {
    int z = new_var();
    add_clause({x, y, -z});
    add_clause({-x, z});
    add_clause({-y, z});
    return z;
  }

  // z <-> (x ^ y)
  int mk_xor(int x, int y) {
    int z = new_var();
    add_clause({-x, -y, -z});
    add_clause({x, y, -z});
    add_clause({-x, y, z});
    add_clause({x, -y, z});
    return z;
  }
};

TseitinBuilder build_adder_miter(int w) {
  TseitinBuilder tb;
  std::vector<int> a(w), b(w);
  for (int i = 0; i < w; ++i) a[i] = tb.new_var();
  for (int i = 0; i < w; ++i) b[i] = tb.new_var();
  int cin_var = tb.new_var();

  // Adder 1: Ripple-Carry Adder RCA(A, B, cin)
  std::vector<int> s1(w), c1(w + 1);
  c1[0] = cin_var;
  for (int i = 0; i < w; ++i) {
    int p1 = tb.mk_xor(a[i], b[i]);
    int g1 = tb.mk_and(a[i], b[i]);
    s1[i] = tb.mk_xor(p1, c1[i]);
    int t1 = tb.mk_and(p1, c1[i]);
    c1[i + 1] = tb.mk_or(g1, t1);
  }

  // Adder 2: Unrolled Carry-Lookahead Adder CLA(B, A, cin)
  std::vector<int> G(w), P(w), X(w), C(w + 1), s2(w);
  C[0] = cin_var;
  for (int i = 0; i < w; ++i) {
    G[i] = tb.mk_and(b[i], a[i]);
    P[i] = tb.mk_or(b[i], a[i]);
    X[i] = tb.mk_and(P[i], -G[i]);
  }
  for (int i = 0; i < w; ++i) {
    std::vector<int> terms;
    terms.push_back(G[i]);
    for (int j = i - 1; j >= 0; --j) {
      int acc = G[j];
      for (int k = j + 1; k <= i; ++k) {
        acc = tb.mk_and(acc, P[k]);
      }
      terms.push_back(acc);
    }
    int acc_cin = cin_var;
    for (int k = 0; k <= i; ++k) {
      acc_cin = tb.mk_and(acc_cin, P[k]);
    }
    terms.push_back(acc_cin);

    while (terms.size() > 1) {
      std::vector<int> next_terms;
      next_terms.reserve((terms.size() + 1) / 2);
      for (size_t idx = 0; idx < terms.size(); idx += 2) {
        if (idx + 1 < terms.size()) {
          next_terms.push_back(tb.mk_or(terms[idx], terms[idx + 1]));
        } else {
          next_terms.push_back(terms[idx]);
        }
      }
      terms = std::move(next_terms);
    }
    C[i + 1] = terms[0];
  }
  for (int i = 0; i < w; ++i) {
    int u = tb.mk_and(X[i], -C[i]);
    int v = tb.mk_and(-X[i], C[i]);
    s2[i] = tb.mk_or(u, v);
  }

  // Miter comparator: assert some output bit differs (UNSAT by construction)
  std::vector<int> diff(w + 1);
  for (int i = 0; i < w; ++i) {
    diff[i] = tb.mk_xor(s1[i], s2[i]);
  }
  diff[w] = tb.mk_xor(c1[w], C[w]);
  tb.add_clause_vec(std::move(diff));
  return tb;
}

bool verify_cnf_miter_exhaustive(int w) {
  TseitinBuilder tb = build_adder_miter(w);
  const int n_inputs = 2 * w + 1;
  const uint64_t total_vecs = 1ULL << n_inputs;
  std::vector<int8_t> val(tb.num_vars + 1, 0);

  for (uint64_t mask = 0; mask < total_vecs; ++mask) {
    std::fill(val.begin(), val.end(), 0);
    for (int b = 0; b < n_inputs; ++b) {
      val[b + 1] = ((mask >> b) & 1ULL) ? 1 : -1;
    }

    bool miter_falsified = false;
    bool progress = true;
    while (progress) {
      progress = false;
      for (const auto &cl : tb.clauses) {
        bool sat = false;
        int unassigned = 0;
        int unit_lit = 0;
        for (int lit : cl) {
          int v = lit > 0 ? lit : -lit;
          int8_t a = val[v];
          if (a != 0) {
            int8_t lv = lit > 0 ? a : static_cast<int8_t>(-a);
            if (lv == 1) {
              sat = true;
              break;
            }
          } else {
            ++unassigned;
            unit_lit = lit;
          }
        }
        if (sat) continue;
        if (unassigned == 0) {
          miter_falsified = true;
          break;
        }
        if (unassigned == 1) {
          int v = unit_lit > 0 ? unit_lit : -unit_lit;
          val[v] = unit_lit > 0 ? 1 : -1;
          progress = true;
        }
      }
      if (miter_falsified) break;
    }
    if (!miter_falsified) {
      std::fprintf(stderr, "selftest FAILED at w=%d mask=%llu\n", w,
                   static_cast<unsigned long long>(mask));
      return false;
    }
    for (int v = 1; v <= tb.num_vars; ++v) {
      if (val[v] == 0) {
        std::fprintf(stderr, "selftest FAILED: var %d undetermined at w=%d\n", v, w);
        return false;
      }
    }
  }
  return true;
}

bool write_dimacs(const TseitinBuilder &tb, int w, const char *out_path) {
  FILE *f = std::fopen(out_path, "wb");
  if (!f) {
    std::perror("fopen");
    return false;
  }
  std::fprintf(f, "c Tseitin adder miter: RCA(A,B,cin) vs unrolled CLA(B,A,cin), w=%d\n", w);
  std::fprintf(f, "p cnf %d %zu\n", tb.num_vars, tb.clauses.size());
  for (const auto &cl : tb.clauses) {
    for (int lit : cl) {
      std::fprintf(f, "%d ", lit);
    }
    std::fprintf(f, "0\n");
  }
  if (std::fclose(f) != 0) {
    std::perror("fclose");
    return false;
  }
  return true;
}

}  // namespace

int main(int argc, char **argv) {
  int w = -1;
  const char *out_path = nullptr;
  bool selftest = false;

  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--width") == 0 && i + 1 < argc) {
      w = std::atoi(argv[++i]);
    } else if (std::strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
      out_path = argv[++i];
    } else if (std::strcmp(argv[i], "--selftest") == 0) {
      selftest = true;
    } else {
      std::fprintf(stderr, "usage: %s [--selftest] [--width W --out PATH]\n", argv[0]);
      return 2;
    }
  }

  if (selftest) {
    if (!verify_cnf_miter_exhaustive(4)) return 1;
    if (!verify_cnf_miter_exhaustive(8)) return 1;
    std::printf("gen_adder_miter selftest PASS (w=4: 512 vecs, w=8: 131072 vecs)\n");
  }

  if (w > 0) {
    if (!out_path) {
      std::fprintf(stderr, "--width requires --out\n");
      return 2;
    }
    TseitinBuilder tb = build_adder_miter(w);
    if (!write_dimacs(tb, w, out_path)) return 1;
    std::printf("w=%d\tvars=%d\tclauses=%zu\n", w, tb.num_vars, tb.clauses.size());
  } else if (!selftest) {
    std::fprintf(stderr, "nothing requested\n");
    return 2;
  }
  return 0;
}
