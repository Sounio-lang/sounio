#include "lrat_twin.hpp"

#include <charconv>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace l10::lrat {
namespace {

struct Clause {
  bool active = true;
  std::vector<std::int64_t> literals;
};

struct State {
  std::int64_t variables = 0;
  std::unordered_map<std::int64_t, Clause> clauses;
  std::int64_t live = 0;
  std::int64_t peak_live = 0;
  std::uint64_t hints = 0;
};

struct RupResult {
  bool valid = false;
  std::string reason;
};

Verdict malformed(std::uint64_t step, std::string reason) {
  return Verdict{VerdictCode::Malformed, step, 0, 0, 0, std::move(reason)};
}

bool parse_integer(std::string_view token, std::int64_t &value) {
  if (token.empty()) return false;
  const char *first = token.data();
  const char *last = first + token.size();
  const auto parsed = std::from_chars(first, last, value);
  return parsed.ec == std::errc{} && parsed.ptr == last;
}

std::string_view first_token(std::string_view line) {
  while (!line.empty() && (line.front() == ' ' || line.front() == '\t' || line.front() == '\r')) {
    line.remove_prefix(1);
  }
  const auto end = line.find_first_of(" \t\r\n");
  return line.substr(0, end);
}

bool add_original_clauses(const std::string &path, State &state, std::string &error) {
  std::ifstream input(path);
  if (!input) {
    error = "CNF_OPEN";
    return false;
  }

  std::int64_t expected_clauses = -1;
  std::vector<std::int64_t> pending;
  std::int64_t clause_id = 1;
  std::string line;
  while (std::getline(input, line)) {
    const std::string_view view(line);
    const std::string_view first = first_token(view);
    if (first.empty() || first.front() == 'c') continue;
    if (first.front() == 'p') {
      std::istringstream header(line);
      std::string p;
      std::string format;
      std::int64_t variables = 0;
      std::int64_t clauses = 0;
      if (!(header >> p >> format >> variables >> clauses) || p != "p" ||
          format != "cnf" || variables < 1 || clauses < 1 || expected_clauses >= 0) {
        error = "CNF_HEADER";
        return false;
      }
      state.variables = variables;
      expected_clauses = clauses;
      continue;
    }
    if (expected_clauses < 0) {
      error = "CNF_NO_HEADER";
      return false;
    }

    std::istringstream tokens(line);
    std::string token;
    while (tokens >> token) {
      std::int64_t literal = 0;
      if (!parse_integer(token, literal)) {
        error = "CNF_TOKEN";
        return false;
      }
      if (literal == 0) {
        if (clause_id > expected_clauses) {
          error = "CNF_CLAUSE_COUNT";
          return false;
        }
        for (const auto value : pending) {
          std::int64_t variable = value < 0 ? -value : value;
          if (variable < 1 || variable > state.variables) {
            error = "CNF_VARIABLE";
            return false;
          }
        }
        if (!state.clauses.emplace(clause_id, Clause{true, pending}).second) {
          error = "CNF_DUPLICATE_ID";
          return false;
        }
        state.live = state.live + 1;
        if (state.live > state.peak_live) state.peak_live = state.live;
        pending.clear();
        clause_id = clause_id + 1;
      } else {
        pending.push_back(literal);
      }
    }
  }
  if (expected_clauses < 0 || clause_id != expected_clauses + 1 || !pending.empty()) {
    error = "CNF_CLAUSE_COUNT";
    return false;
  }
  return true;
}

int literal_value(const std::vector<std::int8_t> &assignment, std::int64_t literal) {
  const std::int64_t variable = literal < 0 ? -literal : literal;
  if (variable < 1 || variable >= static_cast<std::int64_t>(assignment.size())) return 0;
  const int value = assignment[static_cast<std::size_t>(variable)];
  return literal < 0 ? -value : value;
}

int assign_literal(std::vector<std::int8_t> &assignment, std::int64_t literal) {
  const std::int64_t variable = literal < 0 ? -literal : literal;
  if (variable < 1 || variable >= static_cast<std::int64_t>(assignment.size())) return -1;
  const std::int8_t wanted = literal < 0 ? -1 : 1;
  auto &slot = assignment[static_cast<std::size_t>(variable)];
  if (slot == 0) {
    slot = wanted;
    return 1;
  }
  return slot == wanted ? 1 : 0;
}

RupResult check_rup(const State &state, const std::vector<std::int64_t> &candidate,
                    const std::vector<std::int64_t> &hints) {
  std::vector<std::int8_t> assignment(static_cast<std::size_t>(state.variables + 1), 0);
  for (const auto literal : candidate) {
    const int assigned = assign_literal(assignment, -literal);
    if (assigned < 0) return RupResult{false, "VARIABLE_RANGE"};
    if (assigned == 0) return RupResult{true, "NEGATED_CANDIDATE_CONFLICT"};
  }

  for (const auto id : hints) {
    const auto found = state.clauses.find(id);
    if (found == state.clauses.end() || !found->second.active) {
      return RupResult{false, "MISSING_OR_DELETED_HINT"};
    }
    const Clause &clause = found->second;
    std::int64_t unknown = 0;
    std::int64_t unit = 0;
    bool satisfied = false;
    for (const auto literal : clause.literals) {
      const int value = literal_value(assignment, literal);
      if (value > 0) satisfied = true;
      if (value == 0) {
        unknown = unknown + 1;
        unit = literal;
      }
    }
    if (!satisfied) {
      if (unknown == 0) return RupResult{true, "CLAUSE_CONFLICT"};
      if (unknown > 1) return RupResult{false, "NON_UNIT_HINT"};
      if (unknown == 1 && assign_literal(assignment, unit) <= 0) {
        return RupResult{true, "UNIT_CONFLICT"};
      }
    }
  }
  return RupResult{false, "HINT_CHAIN_DID_NOT_CONFLICT"};
}

bool delete_clause(State &state, std::int64_t id) {
  const auto found = state.clauses.find(id);
  if (found == state.clauses.end() || !found->second.active) return false;
  found->second.active = false;
  found->second.literals.clear();
  found->second.literals.shrink_to_fit();
  state.live = state.live - 1;
  return true;
}

Verdict check_proof(const std::string &path, State &state) {
  std::ifstream input(path);
  if (!input) return malformed(0, "PROOF_OPEN");
  std::uint64_t step = 0;
  bool empty_seen = false;
  std::string line;
  while (std::getline(input, line)) {
    const std::string_view first = first_token(line);
    if (first.empty() || first.front() == 'c') continue;
    ++step;
    std::istringstream tokens(line);
    std::vector<std::string> fields;
    std::string token;
    while (tokens >> token) fields.push_back(token);
    if (fields.empty()) return malformed(step, "EMPTY_STEP");

    std::size_t index = 0;
    bool deletion = fields[0] == "d";
    std::int64_t id = 0;
    if (deletion) {
      index = 1;
    } else if (fields[0] != "a") {
      if (!parse_integer(fields[0], id) || id <= 0) return malformed(step, "ADD_ID");
      if (fields.size() < 2) return malformed(step, "ADD_BODY");
      deletion = fields[1] == "d";
      index = deletion ? 2 : 1;
    } else {
      index = 1;
    }

    if (deletion) {
      bool ended = false;
      while (index < fields.size()) {
        std::int64_t deleted_id = 0;
        if (!parse_integer(fields[index], deleted_id)) return malformed(step, "DELETE_TOKEN");
        ++index;
        if (deleted_id == 0) {
          ended = true;
          break;
        }
        if (!delete_clause(state, deleted_id)) {
          return malformed(step, "DELETE_UNKNOWN_OR_DELETED");
        }
      }
      if (!ended) return malformed(step, "DELETE_TERMINATOR");
      if (index != fields.size()) return malformed(step, "DELETE_TRAILING_TOKEN");
      continue;
    }

    if (fields[0] == "a") {
      if (index >= fields.size() || !parse_integer(fields[index], id)) return malformed(step, "ADD_ID");
      ++index;
    }
    if (id <= 0) return malformed(step, "ADD_ID");
    if (state.clauses.find(id) != state.clauses.end()) return malformed(step, "DUPLICATE_ID");

    std::vector<std::int64_t> candidate;
    std::vector<std::int64_t> hints;
    bool clause_end = false;
    while (index < fields.size()) {
      std::int64_t value = 0;
      if (!parse_integer(fields[index], value)) return malformed(step, "ADD_LITERAL");
      ++index;
      if (value == 0) {
        clause_end = true;
        break;
      }
      candidate.push_back(value);
    }
    if (!clause_end) return malformed(step, "ADD_LITERAL_TERMINATOR");

    bool hints_end = false;
    while (index < fields.size()) {
      std::int64_t value = 0;
      if (!parse_integer(fields[index], value)) return malformed(step, "ADD_HINT");
      ++index;
      if (value == 0) {
        hints_end = true;
        break;
      }
      if (value < 0) return malformed(step, "ADD_HINT_SIGN");
      hints.push_back(value);
    }
    if (!hints_end) return malformed(step, "ADD_HINT_TERMINATOR");
    if (index != fields.size()) return malformed(step, "ADD_TRAILING_TOKEN");

    const RupResult rup = check_rup(state, candidate, hints);
    state.hints += hints.size();
    if (!rup.valid) {
      return Verdict{VerdictCode::Refuted, step, state.hints,
                     static_cast<std::uint64_t>(state.peak_live), 0, rup.reason};
    }
    state.clauses.emplace(id, Clause{true, std::move(candidate)});
    state.live = state.live + 1;
    if (state.live > state.peak_live) state.peak_live = state.live;
    if (state.clauses.at(id).literals.empty()) empty_seen = true;
  }

  if (!empty_seen) {
    return Verdict{VerdictCode::Refuted, step, state.hints,
                   static_cast<std::uint64_t>(state.peak_live), 0, "NO_EMPTY_CLAUSE"};
  }
  return Verdict{VerdictCode::Verified, step, state.hints,
                 static_cast<std::uint64_t>(state.peak_live), 0, ""};
}

}  // namespace

Verdict check_files(const std::string &cnf_path, const std::string &proof_path) {
  State state;
  std::string error;
  if (!add_original_clauses(cnf_path, state, error)) return malformed(0, error);
  Verdict verdict = check_proof(proof_path, state);
  verdict.peak_live_clauses = static_cast<std::uint64_t>(state.peak_live);
  verdict.hint_count = state.hints;
  std::error_code ec;
  verdict.proof_bytes = std::filesystem::file_size(proof_path, ec);
  if (ec) verdict.proof_bytes = 0;
  return verdict;
}

}  // namespace l10::lrat

#ifndef LRAT_TWIN_NO_MAIN
int main(int argc, char **argv) {
  if (argc != 3) return 2;
  const auto start = std::chrono::steady_clock::now();
  const auto verdict = l10::lrat::check_files(argv[1], argv[2]);
  if (verdict.code == l10::lrat::VerdictCode::Verified) {
    std::cout << "VERIFIED\n";
  } else if (verdict.code == l10::lrat::VerdictCode::Refuted) {
    std::cout << "REFUTED step=" << verdict.step << " reason=" << verdict.reason << "\n";
  } else {
    std::cout << "MALFORMED step=" << verdict.step << " reason=" << verdict.reason << "\n";
  }
  std::cout.flush();
  const auto elapsed = std::chrono::steady_clock::now() - start;
  std::cout << "METRIC hints=" << verdict.hint_count
            << " check_ns=" << std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count()
            << " peak_live=" << verdict.peak_live_clauses
            << " proof_bytes=" << verdict.proof_bytes << "\n";
  return static_cast<int>(verdict.code);
}
#endif
