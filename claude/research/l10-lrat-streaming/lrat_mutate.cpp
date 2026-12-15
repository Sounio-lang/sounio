#include <charconv>
#include <cstdint>
#include <fstream>
#include <random>
#include <string>
#include <string_view>
#include <vector>

namespace {

bool parse_integer(const std::string &text, std::int64_t &value) {
  const char *first = text.data();
  const char *last = first + text.size();
  const auto parsed = std::from_chars(first, last, value);
  return parsed.ec == std::errc{} && parsed.ptr == last;
}

std::vector<std::string> split(const std::string &line) {
  std::vector<std::string> result;
  std::string word;
  for (const char character : line) {
    if (character == ' ' || character == '\t' || character == '\r') {
      if (!word.empty()) {
        result.push_back(word);
        word.clear();
      }
    } else {
      word.push_back(character);
    }
  }
  if (!word.empty()) result.push_back(word);
  return result;
}

std::string join(const std::vector<std::string> &fields) {
  std::string result;
  for (std::size_t i = 0; i < fields.size(); ++i) {
    if (i != 0) result.push_back(' ');
    result += fields[i];
  }
  return result;
}

bool add_line(const std::vector<std::string> &fields, std::size_t &id_index,
              std::size_t &clause_begin, std::size_t &clause_end,
              std::size_t &hint_begin, std::size_t &hint_end) {
  if (fields.empty()) return false;
  id_index = 0;
  if (fields[0] == "a") {
    if (fields.size() < 2) return false;
    id_index = 1;
  } else {
    std::int64_t ignored = 0;
    if (!parse_integer(fields[0], ignored) || ignored <= 0) return false;
    if (fields.size() > 1 && fields[1] == "d") return false;
  }
  clause_begin = id_index + 1;
  clause_end = clause_begin;
  while (clause_end < fields.size() && fields[clause_end] != "0") ++clause_end;
  if (clause_end == fields.size()) return false;
  hint_begin = clause_end + 1;
  hint_end = hint_begin;
  while (hint_end < fields.size() && fields[hint_end] != "0") ++hint_end;
  return hint_end < fields.size() && hint_end + 1 == fields.size();
}

bool write_mutation(const std::string &input_path, const std::string &output_path,
                    std::uint64_t seed) {
  std::ifstream input(input_path, std::ios::binary);
  if (!input) return false;
  const std::string source((std::istreambuf_iterator<char>(input)), {});
  std::vector<std::string> lines;
  std::size_t begin = 0;
  while (begin < source.size()) {
    const std::size_t end = source.find('\n', begin);
    lines.push_back(source.substr(begin, end == std::string::npos ? end : end - begin));
    if (end == std::string::npos) break;
    begin = end + 1;
  }
  if (lines.empty()) return false;

  const auto kind = seed % 6;
  std::mt19937_64 rng(seed);
  if (kind >= 4) {
    if (source.size() < 2) return false;
    std::ofstream output(output_path, std::ios::binary);
    if (kind == 4) output.write(source.data(), 1 + rng() % (source.size() - 1));
    else output << source << "junk-" << seed << "\n";
    output.close();
    return static_cast<bool>(output);
  }

  std::vector<std::size_t> candidates;
  for (std::size_t index = 0; index < lines.size(); ++index) {
    const auto fields = split(lines[index]);
    std::size_t id_index = 0;
    std::size_t clause_begin = 0;
    std::size_t clause_end = 0;
    std::size_t hint_begin = 0;
    std::size_t hint_end = 0;
    if (add_line(fields, id_index, clause_begin, clause_end, hint_begin, hint_end)) {
      if (kind == 2 && clause_end == clause_begin) continue;
      if (kind != 2 && hint_end == hint_begin) continue;
      if (kind == 1 && (hint_end - hint_begin < 2 || fields[hint_begin] == fields[hint_begin + 1])) continue;
      candidates.push_back(index);
    }
  }
  if (candidates.empty()) return false;
  const std::size_t selected = candidates[static_cast<std::size_t>(rng() % candidates.size())];
  auto fields = split(lines[selected]);
  std::size_t id_index = 0;
  std::size_t clause_begin = 0;
  std::size_t clause_end = 0;
  std::size_t hint_begin = 0;
  std::size_t hint_end = 0;
  if (!add_line(fields, id_index, clause_begin, clause_end, hint_begin, hint_end)) return false;

  if (kind == 0) {
    fields.erase(fields.begin() + hint_begin + rng() % (hint_end - hint_begin));
  } else if (kind == 1) {
    auto i = hint_begin + rng() % (hint_end - hint_begin);
    auto j = hint_begin + rng() % (hint_end - hint_begin);
    while (fields[i] == fields[j]) j = (j + 1 == hint_end) ? hint_begin : j + 1;
    std::swap(fields[i], fields[j]);
  } else {
    // Flip a candidate literal, or perturb an addition / referenced clause ID.
    const auto target = kind == 2 ? clause_begin + rng() % (clause_end - clause_begin)
        : (rng() % 2 ? id_index : hint_begin + rng() % (hint_end - hint_begin));
    std::int64_t value = 0;
    if (!parse_integer(fields[target], value) || value == INT64_MIN || value == INT64_MAX) return false;
    fields[target] = std::to_string(kind == 2 ? -value : value + 1);
  }
  lines[selected] = join(fields);

  std::ofstream output(output_path, std::ios::binary);
  if (!output) return false;
  for (const auto &line : lines) output << line << '\n';
  output.close();
  return static_cast<bool>(output);
}

}  // namespace

int main(int argc, char **argv) {
  if (argc != 4) return 2;
  std::uint64_t seed = 0;
  const std::string seed_text(argv[3]);
  const auto parsed = std::from_chars(seed_text.data(), seed_text.data() + seed_text.size(), seed);
  if (parsed.ec != std::errc{} || parsed.ptr != seed_text.data() + seed_text.size()) return 2;
  return write_mutation(argv[1], argv[2], seed) ? 0 : 1;
}
