#pragma once

#include <cstdint>
#include <string>

namespace l10::lrat {

enum class VerdictCode : std::int32_t { Verified = 0, Refuted = 1, Malformed = 2 };

struct Verdict {
  VerdictCode code = VerdictCode::Malformed;
  std::uint64_t step = 0;
  std::uint64_t hint_count = 0;
  std::uint64_t peak_live_clauses = 0;
  std::uint64_t proof_bytes = 0;
  std::string reason;
};

Verdict check_files(const std::string &cnf_path, const std::string &proof_path);

}  // namespace l10::lrat
