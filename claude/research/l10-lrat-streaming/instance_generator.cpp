#include "instance_generator.hpp"

#include <array>
#include <cstdint>
#include <fstream>
#include <initializer_list>
#include <string>
#include <utility>
#include <vector>

namespace l10::instances {
namespace {

using Lit = int;
using Word = std::vector<Lit>;

class Cnf {
 public:
  Cnf() : next_variable_(0) {
    zero_ = new_variable();
    one_ = new_variable();
    add_clause({-zero_});
    add_clause({one_});
  }

  Lit new_variable() {
    ++next_variable_;
    return next_variable_;
  }

  Lit zero() const { return zero_; }
  Lit one() const { return one_; }

  void add_clause(std::initializer_list<Lit> literals) {
    clauses_.emplace_back(literals);
  }

  void add_clause(const std::vector<Lit> &literals) { clauses_.push_back(literals); }

  Lit and_gate(Lit left, Lit right) {
    const Lit output = new_variable();
    add_clause({-left, -right, output});
    add_clause({left, -output});
    add_clause({right, -output});
    return output;
  }

  Lit or_gate(Lit left, Lit right) {
    const Lit output = new_variable();
    add_clause({left, right, -output});
    add_clause({-left, output});
    add_clause({-right, output});
    return output;
  }

  Lit xor_gate(Lit left, Lit right) {
    const Lit output = new_variable();
    add_clause({left, right, -output});
    add_clause({-left, -right, -output});
    add_clause({-left, right, output});
    add_clause({left, -right, output});
    return output;
  }

  Lit not_gate(Lit input) {
    const Lit output = new_variable();
    add_clause({input, output});
    add_clause({-input, -output});
    return output;
  }

  Lit or_many(const std::vector<Lit> &literals) {
    Lit result = zero_;
    for (const Lit literal : literals) result = or_gate(result, literal);
    return result;
  }

  bool write(const std::filesystem::path &output) const {
    std::ofstream file(output);
    if (!file) return false;
    file << "p cnf " << next_variable_ << ' ' << clauses_.size() << '\n';
    for (const auto &clause : clauses_) {
      for (const Lit literal : clause) file << literal << ' ';
      file << "0\n";
    }
    return static_cast<bool>(file);
  }

 private:
  int next_variable_;
  Lit zero_;
  Lit one_;
  std::vector<std::vector<Lit>> clauses_;
};

Word make_word(Cnf &cnf, std::initializer_list<Lit> bits) {
  return Word(bits);
}

Word xor_words(Cnf &cnf, const Word &left, const Word &right) {
  Word result;
  result.reserve(left.size());
  for (std::size_t i = 0; i < left.size(); ++i) result.push_back(cnf.xor_gate(left[i], right[i]));
  return result;
}

Word and_words(Cnf &cnf, const Word &left, const Word &right) {
  Word result;
  result.reserve(left.size());
  for (std::size_t i = 0; i < left.size(); ++i) result.push_back(cnf.and_gate(left[i], right[i]));
  return result;
}

Word or_words(Cnf &cnf, const Word &left, const Word &right) {
  Word result;
  result.reserve(left.size());
  for (std::size_t i = 0; i < left.size(); ++i) result.push_back(cnf.or_gate(left[i], right[i]));
  return result;
}

Word add_words(Cnf &cnf, const Word &left, const Word &right, Lit carry_in) {
  Word result;
  result.reserve(left.size());
  Lit carry = carry_in;
  for (std::size_t i = 0; i < left.size(); ++i) {
    const Lit partial = cnf.xor_gate(left[i], right[i]);
    result.push_back(cnf.xor_gate(partial, carry));
    const Lit both = cnf.and_gate(left[i], right[i]);
    const Lit carry_partial = cnf.and_gate(partial, carry);
    carry = cnf.or_gate(both, carry_partial);
  }
  return result;
}

Word add_words_left(Cnf &cnf, const std::vector<Word> &terms) {
  Word result = terms.front();
  for (std::size_t i = 1; i < terms.size(); ++i) result = add_words(cnf, result, terms[i], cnf.zero());
  return result;
}

Word add_words_reassociated(Cnf &cnf, const std::vector<Word> &terms) {
  if (terms.size() < 4) return add_words_left(cnf, terms);
  const Word first = add_words(cnf, terms[0], terms[1], cnf.zero());
  const Word second = add_words(cnf, terms[2], terms[3], cnf.zero());
  Word result = add_words(cnf, first, second, cnf.zero());
  for (std::size_t i = 4; i < terms.size(); ++i) result = add_words(cnf, result, terms[i], cnf.zero());
  return result;
}

Word ripple_sum(Cnf &cnf, const Word &left, const Word &right) {
  return add_words(cnf, left, right, cnf.zero());
}

Word prefix_sum(Cnf &cnf, const Word &left, const Word &right) {
  const std::size_t width = left.size();
  Word propagate = xor_words(cnf, left, right);
  Word generate = and_words(cnf, left, right);
  std::vector<Word> prefix_p{propagate};
  std::vector<Word> prefix_g{generate};
  for (std::size_t distance = 1; distance < width; distance <<= 1U) {
    Word next_p = prefix_p.back();
    Word next_g = prefix_g.back();
    for (std::size_t i = distance; i < width; ++i) {
      next_p[i] = cnf.and_gate(prefix_p.back()[i], prefix_p.back()[i - distance]);
      const Lit carried = cnf.and_gate(prefix_p.back()[i], prefix_g.back()[i - distance]);
      next_g[i] = cnf.or_gate(prefix_g.back()[i], carried);
    }
    prefix_p.push_back(std::move(next_p));
    prefix_g.push_back(std::move(next_g));
  }
  Word result;
  result.reserve(width);
  for (std::size_t i = 0; i < width; ++i) {
    const Lit carry = i == 0 ? cnf.zero() : prefix_g.back()[i - 1];
    result.push_back(cnf.xor_gate(propagate[i], carry));
  }
  return result;
}

bool write_adder_miter_impl(int width, const std::filesystem::path &output) {
  if (width < 1) return false;
  Cnf cnf;
  Word left;
  Word right;
  left.reserve(static_cast<std::size_t>(width));
  right.reserve(static_cast<std::size_t>(width));
  for (int i = 0; i < width; ++i) left.push_back(cnf.new_variable());
  for (int i = 0; i < width; ++i) right.push_back(cnf.new_variable());
  const Word ripple = ripple_sum(cnf, left, right);
  const Word lookahead = prefix_sum(cnf, left, right);
  std::vector<Lit> differences;
  differences.reserve(static_cast<std::size_t>(width));
  for (int i = 0; i < width; ++i) differences.push_back(cnf.xor_gate(ripple[i], lookahead[i]));
  cnf.add_clause({cnf.or_many(differences)});
  return cnf.write(output);
}

Word constant_word(Cnf &cnf, std::uint32_t value) {
  Word result;
  result.reserve(32);
  for (int bit = 0; bit < 32; ++bit) result.push_back((value & (1U << bit)) != 0U ? cnf.one() : cnf.zero());
  return result;
}

Word message_word(Cnf &cnf) {
  Word result;
  result.reserve(32);
  for (int bit = 0; bit < 32; ++bit) result.push_back(cnf.new_variable());
  return result;
}

Word rotate_right(Cnf &, const Word &word, int amount) {
  Word result(32);
  for (int bit = 0; bit < 32; ++bit) result[static_cast<std::size_t>(bit)] = word[static_cast<std::size_t>((bit + amount) % 32)];
  return result;
}

Word shift_right(Cnf &cnf, const Word &word, int amount) {
  Word result(32, cnf.zero());
  for (int bit = 0; bit + amount < 32; ++bit) result[static_cast<std::size_t>(bit)] = word[static_cast<std::size_t>(bit + amount)];
  return result;
}

Word sigma0(Cnf &cnf, const Word &word) {
  return xor_words(cnf, xor_words(cnf, rotate_right(cnf, word, 7), rotate_right(cnf, word, 18)), shift_right(cnf, word, 3));
}

Word sigma1(Cnf &cnf, const Word &word) {
  return xor_words(cnf, xor_words(cnf, rotate_right(cnf, word, 17), rotate_right(cnf, word, 19)), shift_right(cnf, word, 10));
}

Word big_sigma0(Cnf &cnf, const Word &word) {
  return xor_words(cnf, xor_words(cnf, rotate_right(cnf, word, 2), rotate_right(cnf, word, 13)), rotate_right(cnf, word, 22));
}

Word big_sigma1(Cnf &cnf, const Word &word) {
  return xor_words(cnf, xor_words(cnf, rotate_right(cnf, word, 6), rotate_right(cnf, word, 11)), rotate_right(cnf, word, 25));
}

Word choose(Cnf &cnf, const Word &e, const Word &f, const Word &g, ShaVariant variant) {
  const Word left = and_words(cnf, e, f);
  Word not_e;
  not_e.reserve(32);
  for (const Lit bit : e) not_e.push_back(cnf.not_gate(bit));
  const Word right = and_words(cnf, not_e, g);
  return variant == ShaVariant::S ? xor_words(cnf, left, right) : or_words(cnf, left, right);
}

Word majority(Cnf &cnf, const Word &a, const Word &b, const Word &c, ShaVariant variant) {
  const Word ab = and_words(cnf, a, b);
  const Word ac = and_words(cnf, a, c);
  const Word bc = and_words(cnf, b, c);
  if (variant == ShaVariant::S) return xor_words(cnf, xor_words(cnf, ab, ac), bc);
  return or_words(cnf, or_words(cnf, ab, ac), bc);
}

const std::array<std::uint32_t, 64> K = {
    0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U, 0x3956c25bU, 0x59f111f1U,
    0x923f82a4U, 0xab1c5ed5U, 0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U,
    0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U, 0xe49b69c1U, 0xefbe4786U,
    0x0fc19dc6U, 0x240ca1ccU, 0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
    0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U, 0xc6e00bf3U, 0xd5a79147U,
    0x06ca6351U, 0x14292967U, 0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U,
    0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U, 0xa2bfe8a1U, 0xa81a664bU,
    0xc24b8b70U, 0xc76c51a3U, 0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
    0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U, 0x391c0cb3U, 0x4ed8aa4aU,
    0x5b9cca4fU, 0x682e6ff3U, 0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U,
    0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U};

const std::array<std::uint32_t, 8> IV = {
    0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
    0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U};

std::vector<Word> sha_schedule(Cnf &cnf, const std::vector<Word> &message,
                               ShaVariant variant) {
  std::vector<Word> schedule;
  schedule.reserve(64);
  for (const Word &word : message) schedule.push_back(word);
  for (int t = 16; t < 64; ++t) {
    const Word a = sigma1(cnf, schedule[static_cast<std::size_t>(t - 2)]);
    const Word b = schedule[static_cast<std::size_t>(t - 7)];
    const Word c = sigma0(cnf, schedule[static_cast<std::size_t>(t - 15)]);
    const Word d = schedule[static_cast<std::size_t>(t - 16)];
    const std::vector<Word> terms{a, b, c, d};
    schedule.push_back(variant == ShaVariant::I2 ? add_words_reassociated(cnf, terms) : add_words_left(cnf, terms));
  }
  return schedule;
}

std::vector<Word> sha_schedule_window(Cnf &cnf, const std::vector<Word> &message,
                                      ShaVariant variant) {
  std::array<Word, 16> window;
  for (std::size_t i = 0; i < 16; ++i) window[i] = message[i];
  std::vector<Word> schedule;
  schedule.reserve(64);
  for (int t = 0; t < 64; ++t) {
    if (t >= 16) {
      const std::size_t slot = static_cast<std::size_t>(t % 16);
      const std::vector<Word> terms{
          sigma1(cnf, window[static_cast<std::size_t>((t - 2) % 16)]),
          window[static_cast<std::size_t>((t - 7) % 16)],
          sigma0(cnf, window[static_cast<std::size_t>((t - 15) % 16)]),
          window[static_cast<std::size_t>((t - 16) % 16)]};
      window[slot] = variant == ShaVariant::I2 ? add_words_reassociated(cnf, terms) : add_words_left(cnf, terms);
    }
    schedule.push_back(window[static_cast<std::size_t>(t % 16)]);
  }
  return schedule;
}

std::vector<Word> sha_state(Cnf &cnf, const std::vector<Word> &message,
                            int rounds, ShaVariant variant) {
  const auto schedule = variant == ShaVariant::S ? sha_schedule(cnf, message, variant)
                                                  : sha_schedule_window(cnf, message, variant);
  std::vector<Word> state;
  state.reserve(8);
  for (const std::uint32_t value : IV) state.push_back(constant_word(cnf, value));
  for (int round = 0; round < rounds; ++round) {
    const Word &a = state[0];
    const Word &b = state[1];
    const Word &c = state[2];
    const Word &d = state[3];
    const Word &e = state[4];
    const Word &f = state[5];
    const Word &g = state[6];
    const Word &h = state[7];
    const Word s1 = big_sigma1(cnf, e);
    const Word ch = choose(cnf, e, f, g, variant);
    const Word s0 = big_sigma0(cnf, a);
    const Word maj = majority(cnf, a, b, c, variant);
    const std::vector<Word> t1_terms{h, s1, ch, constant_word(cnf, K[static_cast<std::size_t>(round)]), schedule[static_cast<std::size_t>(round)]};
    const Word t1 = variant == ShaVariant::I2 ? add_words_reassociated(cnf, t1_terms) : add_words_left(cnf, t1_terms);
    const Word t2 = add_words(cnf, s0, maj, cnf.zero());
    std::vector<Word> next;
    next.reserve(8);
    next.push_back(add_words(cnf, t1, t2, cnf.zero()));
    next.push_back(a);
    next.push_back(b);
    next.push_back(c);
    next.push_back(add_words(cnf, d, t1, cnf.zero()));
    next.push_back(e);
    next.push_back(f);
    next.push_back(g);
    state = std::move(next);
  }
  return state;
}

bool write_sha256_miter_impl(int rounds, ShaVariant variant, const std::filesystem::path &output) {
  if (rounds < 1 || rounds > 64) return false;
  Cnf cnf;
  std::vector<Word> message;
  message.reserve(16);
  for (int i = 0; i < 16; ++i) message.push_back(message_word(cnf));
  const auto specification = sha_state(cnf, message, rounds, ShaVariant::S);
  const auto implementation = sha_state(cnf, message, rounds, variant);
  std::vector<Lit> differences;
  differences.reserve(256);
  for (std::size_t word = 0; word < 8; ++word) {
    for (int bit = 0; bit < 32; ++bit) {
      differences.push_back(cnf.xor_gate(specification[word][static_cast<std::size_t>(bit)], implementation[word][static_cast<std::size_t>(bit)]));
    }
  }
  cnf.add_clause({cnf.or_many(differences)});
  return cnf.write(output);
}

}  // namespace

bool write_adder_miter(int width, const std::filesystem::path &output) {
  return write_adder_miter_impl(width, output);
}

bool write_sha256_miter(int rounds, ShaVariant variant, const std::filesystem::path &output) {
  return write_sha256_miter_impl(rounds, variant, output);
}

}  // namespace l10::instances

#ifndef L10_INSTANCE_GENERATOR_NO_MAIN
int main(int argc, char **argv) {
  if (argc == 4 && std::string(argv[1]) == "adder") {
    return l10::instances::write_adder_miter(std::stoi(argv[2]), argv[3]) ? 0 : 1;
  }
  if (argc == 5 && std::string(argv[1]) == "sha") {
    l10::instances::ShaVariant variant = l10::instances::ShaVariant::S;
    if (std::string(argv[3]) == "I1") variant = l10::instances::ShaVariant::I1;
    if (std::string(argv[3]) == "I2") variant = l10::instances::ShaVariant::I2;
    return l10::instances::write_sha256_miter(std::stoi(argv[2]), variant, argv[4]) ? 0 : 1;
  }
  return 2;
}
#endif
