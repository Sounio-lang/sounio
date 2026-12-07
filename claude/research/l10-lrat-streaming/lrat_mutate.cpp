#include <charconv>
#include <cstdint>
#include <fstream>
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

  const std::uint64_t kind = seed % 6;
  if (kind == 4) {
    std::ofstream output(output_path, std::ios::binary);
    if (!output) return false;
    const std::size_t keep = source.size() / 2;
    output.write(source.data(), static_cast<std::streamsize>(keep));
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
      candidates.push_back(index);
    }
  }
  if (candidates.empty()) return false;
  const std::size_t selected = candidates[static_cast<std::size_t>(seed % candidates.size())];
  auto fields = split(lines[selected]);
  std::size_t id_index = 0;
  std::size_t clause_begin = 0;
  std::size_t clause_end = 0;
  std::size_t hint_begin = 0;
  std::size_t hint_end = 0;
  if (!add_line(fields, id_index, clause_begin, clause_end, hint_begin, hint_end)) return false;

  if (kind == 0 || kind == 1) {
    const std::size_t count = hint_end - hint_begin;
    if (kind == 0) {
      if (count != 0) fields.erase(fields.begin() + static_cast<std::ptrdiff_t>(hint_end - 1));
    } else if (count >= 2) {
      std::swap(fields[hint_begin], fields[hint_begin + 1]);
    } else {
      fields.push_back("junk");
    }
  } else if (kind == 2) {
    std::size_t target = clause_begin;
    if (target == clause_end) target = hint_begin;
    if (target < hint_end) {
      std::int64_t value = 0;
      if (parse_integer(fields[target], value) && value != 0) {
        fields[target] = std::to_string(-value);
      }
    }
  } else if (kind == 3) {
    if (hint_begin < hint_end) {
      std::int64_t value = 0;
      if (parse_integer(fields[hint_begin], value)) fields[hint_begin] = std::to_string(value + 1);
    } else {
      fields.push_back("junk");
    }
  } else {
    lines[selected] = join(fields);
  }
  if (kind != 4) lines[selected] = join(fields);

  std::ofstream output(output_path, std::ios::binary);
  if (!output) return false;
  for (const auto &line : lines) output << line << '\n';
  if (kind == 5) output << "junk\n";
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
