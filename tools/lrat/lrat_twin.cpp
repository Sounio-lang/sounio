#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

enum class Reason {
  NONE = 0,
  BAD_CLAUSE_ID,
  MISSING_HINT,
  NON_UNIT_HINT,
  DUPLICATE_RAT_HINT,
  RAT_HINT_FAIL,
  NO_CONFLICT,
  NO_EMPTY_CLAUSE,
};

const char *reason_str(Reason r) {
  switch (r) {
    case Reason::BAD_CLAUSE_ID: return "BAD_CLAUSE_ID";
    case Reason::MISSING_HINT: return "MISSING_HINT";
    case Reason::NON_UNIT_HINT: return "NON_UNIT_HINT";
    case Reason::DUPLICATE_RAT_HINT: return "DUPLICATE_RAT_HINT";
    case Reason::RAT_HINT_FAIL: return "RAT_HINT_FAIL";
    case Reason::NO_CONFLICT: return "NO_CONFLICT";
    case Reason::NO_EMPTY_CLAUSE: return "NO_EMPTY_CLAUSE";
    default: return "UNKNOWN";
  }
}

class ByteReader {
 public:
  explicit ByteReader(FILE *f) : f_(f), pos_(0), len_(0), eof_(false) {
    buf_.resize(65536);
  }

  int peek() {
    if (pos_ >= len_) {
      if (!refill()) return -1;
    }
    return static_cast<unsigned char>(buf_[pos_]);
  }

  int get() {
    int c = peek();
    if (c >= 0) ++pos_;
    return c;
  }

 private:
  bool refill() {
    if (eof_) return false;
    pos_ = 0;
    len_ = std::fread(buf_.data(), 1, buf_.size(), f_);
    if (len_ == 0) {
      eof_ = true;
      return false;
    }
    return true;
  }

  FILE *f_;
  std::vector<uint8_t> buf_;
  size_t pos_;
  size_t len_;
  bool eof_;
};

inline bool is_ws(int c) {
  return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

inline bool is_hws(int c) {
  return c == ' ' || c == '\t' || c == '\r';
}

struct ClauseRec {
  std::vector<int32_t> lits;
  bool is_taut = false;
};

class LratTwin {
 public:
  int verdict = 0;  // 0=VERIFIED, 1=REFUTED, 2=MALFORMED
  int64_t refuted_step = 0;
  Reason refuted_reason = Reason::NONE;

  int64_t total_hints = 0;
  int64_t cnf_clauses = 0;
  int64_t added_clauses = 0;
  int64_t deleted_clauses = 0;
  int64_t live_clauses = 0;
  int64_t peak_live_clauses = 0;
  int64_t live_lits = 0;
  int64_t peak_live_lits = 0;

  bool parse_cnf(FILE *f) {
    ByteReader r(f);
    bool at_line_start = true;
    int64_t header_v = 0;
    int64_t header_c = 0;
    bool header_seen = false;

    auto skip_line = [&](int first_c) {
      int c = first_c;
      while (c >= 0 && c != '\n') c = r.get();
      at_line_start = true;
    };

    auto skip_ws_and_comments = [&]() -> int {
      while (true) {
        int c = r.peek();
        if (c < 0) return -1;
        if (is_ws(c)) {
          r.get();
          at_line_start = (c == '\n');
          continue;
        }
        if (at_line_start && c == 'c') {
          r.get();
          skip_line(r.get());
          continue;
        }
        return c;
      }
    };

    int c = skip_ws_and_comments();
    if (c != 'p') return fail_malformed();
    r.get();
    if (!is_hws(r.peek())) return fail_malformed();
    while (is_hws(r.peek())) r.get();
    if (r.get() != 'c' || r.get() != 'n' || r.get() != 'f') return fail_malformed();
    if (!is_hws(r.peek())) return fail_malformed();

    auto read_header_u64 = [&](int64_t &out) -> bool {
      while (is_hws(r.peek())) r.get();
      int ch = r.peek();
      if (ch < '0' || ch > '9') return false;
      int64_t val = 0;
      while (true) {
        ch = r.peek();
        if (ch >= '0' && ch <= '9') {
          r.get();
          int d = ch - '0';
          if (val > 1000000000LL / 10 + 1) return false;
          val = val * 10 + d;
          if (val > 1000000000LL) return false;
        } else if (ch < 0 || is_ws(ch)) {
          break;
        } else {
          return false;
        }
      }
      out = val;
      return true;
    };

    if (!read_header_u64(header_v)) return fail_malformed();
    if (!is_hws(r.peek())) return fail_malformed();
    if (!read_header_u64(header_c)) return fail_malformed();
    while (is_hws(r.peek())) r.get();
    int endc = r.peek();
    if (endc >= 0 && endc != '\n') return fail_malformed();
    if (endc == '\n') {
      r.get();
      at_line_start = true;
    } else {
      at_line_start = false;
    }
    header_seen = true;
    ensure_var_cap(header_v);

    std::vector<int32_t> cur;
    while (true) {
      c = skip_ws_and_comments();
      if (c < 0) break;
      bool neg = false;
      if (c == '-') {
        neg = true;
        r.get();
        c = r.peek();
        if (c < '1' || c > '9') return fail_malformed();
      } else if (c < '0' || c > '9') {
        return fail_malformed();
      }
      int64_t mag = 0;
      while (true) {
        c = r.peek();
        if (c >= '0' && c <= '9') {
          r.get();
          mag = mag * 10 + (c - '0');
          if (mag > 2147483647LL) return fail_malformed();
        } else if (c < 0 || is_ws(c)) {
          break;
        } else {
          return fail_malformed();
        }
      }
      if (neg && mag == 0) return fail_malformed();
      int32_t tok = neg ? static_cast<int32_t>(-mag) : static_cast<int32_t>(mag);
      at_line_start = false;

      if (tok == 0) {
        if (cnf_clauses >= header_c) return fail_malformed();
        ++cnf_clauses;
        max_clause_id_ = cnf_clauses;
        insert_clause(cnf_clauses, cur);
        cur.clear();
      } else {
        if (mag > header_v) return fail_malformed();
        if (cnf_clauses >= header_c) return fail_malformed();
        cur.push_back(tok);
      }
    }

    if (!header_seen || !cur.empty() || cnf_clauses != header_c) {
      return fail_malformed();
    }
    return true;
  }

  bool parse_and_check_lrat(FILE *f) {
    ByteReader r(f);
    bool at_line_start = true;
    bool empty_clause_derived = false;

    auto skip_ws_stmt_start = [&]() -> int {
      while (true) {
        int c = r.peek();
        if (c < 0) return -1;
        if (is_ws(c)) {
          r.get();
          at_line_start = (c == '\n');
          continue;
        }
        if (at_line_start && c == 'c') {
          r.get();
          while (true) {
            int ch = r.get();
            if (ch < 0 || ch == '\n') break;
          }
          at_line_start = true;
          continue;
        }
        return c;
      }
    };

    auto skip_ws_inline = [&]() -> int {
      while (true) {
        int c = r.peek();
        if (c < 0) return -1;
        if (is_ws(c)) {
          r.get();
          at_line_start = (c == '\n');
          continue;
        }
        return c;
      }
    };

    auto read_i64_token = [&](int64_t &out, bool allow_neg) -> bool {
      int c = skip_ws_inline();
      if (c < 0) return false;
      bool neg = false;
      if (c == '-') {
        if (!allow_neg) return false;
        neg = true;
        r.get();
        c = r.peek();
        if (c < '1' || c > '9') return false;
      } else if (c < '0' || c > '9') {
        return false;
      }
      uint64_t mag = 0;
      while (true) {
        c = r.peek();
        if (c >= '0' && c <= '9') {
          r.get();
          uint64_t d = static_cast<uint64_t>(c - '0');
          if (mag > (static_cast<uint64_t>(INT64_MAX) - d) / 10ULL) return false;
          mag = mag * 10ULL + d;
        } else if (c < 0 || is_ws(c)) {
          break;
        } else {
          return false;
        }
      }
      if (neg && mag == 0) return false;
      out = neg ? -static_cast<int64_t>(mag) : static_cast<int64_t>(mag);
      at_line_start = false;
      return true;
    };

    auto read_i32_token = [&](int32_t &out) -> bool {
      int64_t v = 0;
      if (!read_i64_token(v, true)) return false;
      if (v < -2147483647LL || v > 2147483647LL) return false;
      out = static_cast<int32_t>(v);
      return true;
    };

    std::vector<int64_t> del_ids;
    std::vector<int32_t> raw_lits;
    std::vector<int64_t> raw_hints;

    while (true) {
      int c = skip_ws_stmt_start();
      if (c < 0) break;

      if (c < '0' || c > '9') return fail_malformed();
      uint64_t step_mag = 0;
      while (true) {
        c = r.peek();
        if (c >= '0' && c <= '9') {
          r.get();
          uint64_t d = static_cast<uint64_t>(c - '0');
          if (step_mag > (static_cast<uint64_t>(INT64_MAX) - d) / 10ULL) return fail_malformed();
          step_mag = step_mag * 10ULL + d;
        } else if (is_ws(c)) {
          break;
        } else {
          return fail_malformed();
        }
      }
      int64_t step_id = static_cast<int64_t>(step_mag);
      at_line_start = false;

      int next = skip_ws_inline();
      if (next < 0) return fail_malformed();

      if (next == 'd') {
        r.get();
        int after_d = r.peek();
        if (after_d < 0 || !is_ws(after_d)) return fail_malformed();
        del_ids.clear();
        while (true) {
          int64_t cid = 0;
          if (!read_i64_token(cid, false)) return fail_malformed();
          if (cid == 0) break;
          del_ids.push_back(cid);
        }
        for (int64_t cid : del_ids) {
          delete_clause(cid);
        }
      } else {
        if (step_id <= 0) return fail_malformed();
        raw_lits.clear();
        while (true) {
          int32_t lit = 0;
          if (!read_i32_token(lit)) return fail_malformed();
          if (lit == 0) break;
          raw_lits.push_back(lit);
        }
        raw_hints.clear();
        while (true) {
          int64_t hid = 0;
          if (!read_i64_token(hid, true)) return fail_malformed();
          if (hid == 0) break;
          raw_hints.push_back(hid);
        }

        if (!verify_and_add_step(step_id, raw_lits, raw_hints, empty_clause_derived)) {
          return false;
        }
      }
    }

    if (!empty_clause_derived) {
      return fail_refuted(max_clause_id_, Reason::NO_EMPTY_CLAUSE);
    }
    verdict = 0;
    return true;
  }

 private:
  int64_t max_clause_id_ = 0;
  int64_t var_cap_ = 0;
  std::unordered_map<int64_t, ClauseRec> store_;
  std::vector<uint8_t> falsified_;  // indexed by lit_idx(lit)
  std::vector<int64_t> occ_;        // indexed by lit_idx(lit)
  std::vector<uint32_t> stamp_;     // indexed by lit_idx(lit)
  uint32_t stamp_epoch_ = 1;
  std::vector<uint32_t> trail_;

  static inline size_t lit_idx(int32_t lit) {
    uint32_t v = static_cast<uint32_t>(lit > 0 ? lit : -lit);
    return static_cast<size_t>(v) * 2ULL + (lit < 0 ? 1ULL : 0ULL);
  }

  void ensure_var_cap(int64_t max_v) {
    if (max_v < var_cap_) return;
    int64_t nc = var_cap_ > 0 ? var_cap_ : 128;
    while (nc <= max_v) nc *= 2;
    size_t nslots = static_cast<size_t>(nc) * 2ULL;
    falsified_.resize(nslots, 0);
    occ_.resize(nslots, 0);
    stamp_.resize(nslots, 0);
    var_cap_ = nc;
  }

  void next_epoch() {
    ++stamp_epoch_;
    if (stamp_epoch_ == 0) {
      std::fill(stamp_.begin(), stamp_.end(), 0);
      stamp_epoch_ = 1;
    }
  }

  void undo_to(size_t target) {
    while (trail_.size() > target) {
      uint32_t idx = trail_.back();
      trail_.pop_back();
      falsified_[idx] = 0;
    }
  }

  bool fail_malformed() {
    verdict = 2;
    return false;
  }

  bool fail_refuted(int64_t step, Reason r) {
    undo_to(0);
    verdict = 1;
    refuted_step = step;
    refuted_reason = r;
    return false;
  }

  void insert_clause(int64_t cid, const std::vector<int32_t> &raw_lits) {
    int32_t max_v = 0;
    for (int32_t l : raw_lits) {
      int32_t v = l > 0 ? l : -l;
      if (v > max_v) max_v = v;
    }
    ensure_var_cap(max_v);
    next_epoch();

    ClauseRec rec;
    rec.lits.reserve(raw_lits.size());
    for (int32_t l : raw_lits) {
      size_t idx = lit_idx(l);
      if (stamp_[idx] != stamp_epoch_) {
        stamp_[idx] = stamp_epoch_;
        rec.lits.push_back(l);
        if (stamp_[lit_idx(-l)] == stamp_epoch_) {
          rec.is_taut = true;
        }
      }
    }
    for (int32_t l : rec.lits) {
      ++occ_[lit_idx(l)];
    }
    live_lits += static_cast<int64_t>(rec.lits.size());
    if (live_lits > peak_live_lits) peak_live_lits = live_lits;
    ++live_clauses;
    if (live_clauses > peak_live_clauses) peak_live_clauses = live_clauses;
    store_.emplace(cid, std::move(rec));
  }

  void delete_clause(int64_t cid) {
    auto it = store_.find(cid);
    if (it == store_.end()) return;
    for (int32_t l : it->second.lits) {
      --occ_[lit_idx(l)];
    }
    live_lits -= static_cast<int64_t>(it->second.lits.size());
    --live_clauses;
    ++deleted_clauses;
    store_.erase(it);
  }

  // Returns: 0 = ok/no conflict, 1 = conflict, -1 = error (refuted_reason set)
  int replay_pos_hint(int64_t hid, Reason &err) {
    auto it = store_.find(hid);
    if (it == store_.end()) {
      err = Reason::MISSING_HINT;
      return -1;
    }
    const ClauseRec &cl = it->second;
    int32_t unit_lit = 0;
    int unfalsified = 0;
    for (int32_t lit : cl.lits) {
      if (falsified_[lit_idx(lit)]) continue;
      if (unfalsified == 0) {
        unit_lit = lit;
        unfalsified = 1;
      } else if (unit_lit != lit) {
        err = Reason::NON_UNIT_HINT;
        return -1;
      }
    }
    if (unfalsified == 0) return 1;
    size_t neg_idx = lit_idx(-unit_lit);
    if (!falsified_[neg_idx]) {
      falsified_[neg_idx] = 1;
      trail_.push_back(static_cast<uint32_t>(neg_idx));
    }
    return 0;
  }

  bool verify_and_add_step(int64_t step_id,
                           const std::vector<int32_t> &raw_lits,
                           const std::vector<int64_t> &hints,
                           bool &empty_derived) {
    total_hints += static_cast<int64_t>(hints.size());
    if (step_id <= max_clause_id_ || store_.find(step_id) != store_.end()) {
      return fail_refuted(step_id, Reason::BAD_CLAUSE_ID);
    }

    int32_t max_v = 0;
    for (int32_t l : raw_lits) {
      int32_t v = l > 0 ? l : -l;
      if (v > max_v) max_v = v;
    }
    ensure_var_cap(max_v);
    next_epoch();

    std::vector<int32_t> dedup;
    dedup.reserve(raw_lits.size());
    bool is_taut = false;
    for (int32_t l : raw_lits) {
      size_t idx = lit_idx(l);
      if (stamp_[idx] != stamp_epoch_) {
        stamp_[idx] = stamp_epoch_;
        dedup.push_back(l);
        if (stamp_[lit_idx(-l)] == stamp_epoch_) is_taut = true;
      }
    }

    bool verified_step = false;
    if (is_taut) {
      verified_step = true;
    } else {
      trail_.clear();
      bool immediate_conflict = false;
      for (int32_t l : dedup) {
        size_t idx = lit_idx(l);
        size_t nidx = lit_idx(-l);
        if (falsified_[nidx]) {
          immediate_conflict = true;
          break;
        }
        if (!falsified_[idx]) {
          falsified_[idx] = 1;
          trail_.push_back(static_cast<uint32_t>(idx));
        }
      }
      if (immediate_conflict) {
        verified_step = true;
      } else {
        size_t hi = 0;
        Reason err = Reason::NONE;
        while (hi < hints.size() && hints[hi] > 0) {
          int rc = replay_pos_hint(hints[hi], err);
          if (rc < 0) return fail_refuted(step_id, err);
          if (rc == 1) {
            verified_step = true;
            break;
          }
          ++hi;
        }
        if (!verified_step) {
          if (dedup.empty()) {
            return fail_refuted(step_id, Reason::NO_CONFLICT);
          }
          int32_t pivot = raw_lits[0];
          size_t base_trail = trail_.size();
          int64_t verified_neg_p = 0;
          std::unordered_set<int64_t> seen_neg;

          while (hi < hints.size()) {
            int64_t neg_h = hints[hi];
            if (neg_h >= 0) return fail_refuted(step_id, Reason::NO_CONFLICT);
            int64_t cid = -neg_h;
            ++hi;
            if (!seen_neg.insert(cid).second) {
              return fail_refuted(step_id, Reason::DUPLICATE_RAT_HINT);
            }
            auto it = store_.find(cid);
            if (it == store_.end()) {
              return fail_refuted(step_id, Reason::MISSING_HINT);
            }
            undo_to(base_trail);
            const ClauseRec &dcl = it->second;
            bool has_neg_p = false;
            for (int32_t ql : dcl.lits) {
              if (ql == -pivot) {
                has_neg_p = true;
                break;
              }
            }
            if (!has_neg_p) {
              while (hi < hints.size() && hints[hi] > 0) ++hi;
              continue;
            }

            ++verified_neg_p;
            bool res_conflict = dcl.is_taut;
            if (!res_conflict) {
              for (int32_t ql : dcl.lits) {
                if (ql == -pivot) continue;
                size_t qidx = lit_idx(ql);
                size_t nqidx = lit_idx(-ql);
                if (falsified_[nqidx]) {
                  res_conflict = true;
                  break;
                }
                if (!falsified_[qidx]) {
                  falsified_[qidx] = 1;
                  trail_.push_back(static_cast<uint32_t>(qidx));
                }
              }
            }
            while (hi < hints.size() && hints[hi] > 0) {
              if (!res_conflict) {
                int rc = replay_pos_hint(hints[hi], err);
                if (rc < 0) return fail_refuted(step_id, err);
                if (rc == 1) res_conflict = true;
              }
              ++hi;
            }
            if (!res_conflict) {
              return fail_refuted(step_id, Reason::RAT_HINT_FAIL);
            }
          }
          if (verified_neg_p == occ_[lit_idx(-pivot)]) {
            verified_step = true;
          } else {
            return fail_refuted(step_id, Reason::NO_CONFLICT);
          }
        }
      }
      undo_to(0);
    }

    if (!verified_step) {
      return fail_refuted(step_id, Reason::NO_CONFLICT);
    }

    max_clause_id_ = step_id;
    ++added_clauses;
    if (dedup.empty()) empty_derived = true;
    insert_clause(step_id, raw_lits);
    return true;
  }
};

}  // namespace

int main(int argc, char **argv) {
  if (argc != 3) {
    std::fprintf(stderr, "usage: %s <cnf> <lrat>\n", argv[0]);
    return 2;
  }

  auto t0 = std::chrono::steady_clock::now();
  LratTwin checker;

  FILE *fcn = std::fopen(argv[1], "rb");
  if (!fcn) {
    checker.verdict = 2;
  } else {
    checker.parse_cnf(fcn);
    std::fclose(fcn);
  }

  if (checker.verdict == 0) {
    FILE *flrat = std::fopen(argv[2], "rb");
    if (!flrat) {
      checker.verdict = 2;
    } else {
      checker.parse_and_check_lrat(flrat);
      std::fclose(flrat);
    }
  }
  auto t1 = std::chrono::steady_clock::now();
  int64_t dt_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count();

  if (checker.verdict == 0) {
    std::printf("VERIFIED\n");
  } else if (checker.verdict == 1) {
    std::printf("REFUTED(%lld, %s)\n",
                static_cast<long long>(checker.refuted_step),
                reason_str(checker.refuted_reason));
  } else {
    std::printf("MALFORMED\n");
  }
  std::printf("STATS\thints=%lld\tcnf_clauses=%lld\tadded=%lld\tdeleted=%lld\tpeak_live_clauses=%lld\tpeak_live_lits=%lld\tcheck_ns=%lld\tpeak_heap_bytes=0\n",
              static_cast<long long>(checker.total_hints),
              static_cast<long long>(checker.cnf_clauses),
              static_cast<long long>(checker.added_clauses),
              static_cast<long long>(checker.deleted_clauses),
              static_cast<long long>(checker.peak_live_clauses),
              static_cast<long long>(checker.peak_live_lits),
              static_cast<long long>(dt_ns));
  return checker.verdict;
}
