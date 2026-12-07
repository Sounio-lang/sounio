#include "../lrat_twin.hpp"

int main() {
  using l10::lrat::VerdictCode;
  const auto good = l10::lrat::check_files(
      "claude/research/l10-lrat-streaming/fixtures/tiny.cnf",
      "claude/research/l10-lrat-streaming/fixtures/tiny.lrat");
  const auto reordered = l10::lrat::check_files(
      "claude/research/l10-lrat-streaming/fixtures/tiny.cnf",
      "claude/research/l10-lrat-streaming/fixtures/tiny-reordered.lrat");
  const auto wrong = l10::lrat::check_files(
      "claude/research/l10-lrat-streaming/fixtures/tiny.cnf",
      "claude/research/l10-lrat-streaming/fixtures/tiny-wrong-hint.lrat");
  const auto trailing = l10::lrat::check_files(
      "claude/research/l10-lrat-streaming/fixtures/tiny.cnf",
      "claude/research/l10-lrat-streaming/fixtures/tiny-trailing.lrat");
  return good.code == VerdictCode::Verified &&
                 reordered.code == VerdictCode::Verified &&
                 wrong.code == VerdictCode::Refuted &&
                 trailing.code == VerdictCode::Malformed
             ? 0
             : 1;
}
