// tests/oracles/sass/derive.cpp -- MEASUREMENT ONLY: template = sample words with the form's fields cleared;
// refuses a sample whose words disagree with its assembly at a field, or two samples of one form
// and arch with different templates. Input: samples.txt on stdin.
#include "fields.hpp"
#include <cstdio>
#include <sstream>
#include <iostream>
int main() {
  // form arch lo hi fields...(name=value)
  std::string line; std::map<std::string, W> tmpl; int bad = 0;
  while (std::getline(std::cin, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream s(line); std::string form, arch, slo, shi; s >> form >> arch >> slo >> shi;
    W w{std::stoull(slo, nullptr, 16), std::stoull(shi, nullptr, 16)};
    std::string kv; W t = w;
    while (s >> kv) {
      auto eq = kv.find('='); std::string n = kv.substr(0, eq); uint64_t v = std::stoll(kv.substr(eq + 1), nullptr, 0);
      const Field& f = FIELDS.at(n);
      uint64_t got = get(w, f.lo, f.width);
      uint64_t mask = f.width == 64 ? ~0ull : ((1ull << f.width) - 1);
      if (got != (v & mask) && n != "ctrl") { std::printf("MISMATCH %s %s field %s: word has 0x%llx, asm says 0x%llx\n", form.c_str(), arch.c_str(), n.c_str(), (unsigned long long)got, (unsigned long long)(v & mask)); bad++; }
      put(t, f.lo, f.width, 0);
    }
    std::string key = arch + " " + form;
    auto it = tmpl.find(key);
    if (it == tmpl.end()) { tmpl[key] = t; }
    else if (it->second.lo != t.lo || it->second.hi != t.hi) { std::printf("INCONSISTENT %s: %016llx %016llx vs %016llx %016llx\n", key.c_str(), (unsigned long long)it->second.lo, (unsigned long long)it->second.hi, (unsigned long long)t.lo, (unsigned long long)t.hi); bad++; }
  }
  for (auto& [k, t] : tmpl) std::printf("%s 0x%016llx 0x%016llx\n", k.c_str(), (unsigned long long)t.lo, (unsigned long long)t.hi);
  return bad ? 1 : 0;
}
