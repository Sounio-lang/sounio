// tests/oracles/sass/fields.hpp -- MEASUREMENT ONLY: field positions shared by derive.cpp
#include <cstdint>
#include <string>
#include <vector>
#include <map>
struct Field { const char* name; int lo; int width; };
// bit positions in the 128-bit word, bit 0 = lsb of the low 64-bit word
static const std::map<std::string, Field> FIELDS = {
  {"g",   {"g", 12, 3}}, {"gn", {"gn", 15, 1}},
  {"d",   {"d", 16, 8}}, {"a",  {"a", 24, 8}}, {"b", {"b", 32, 8}}, {"c", {"c", 64, 8}},
  {"i",   {"i", 32, 32}}, {"k", {"k", 40, 14}},
  {"pd",  {"pd", 81, 3}}, {"pp", {"pp", 87, 3}}, {"ppn", {"ppn", 90, 1}},
  {"lut", {"lut", 72, 8}}, {"sr", {"sr", 72, 8}}, {"lane", {"lane", 53, 5}},
  {"off", {"off", 40, 24}}, {"rel", {"rel", 32, 50}}, {"ctrl", {"ctrl", 105, 23}},
};
struct W { uint64_t lo, hi; };
inline void put(W& w, int lo, int width, uint64_t v) {
  for (int i = 0; i < width; ++i) {
    int bit = lo + i; uint64_t m = (v >> i) & 1;
    if (bit < 64) { w.lo &= ~(1ull << bit); w.lo |= m << bit; }
    else { w.hi &= ~(1ull << (bit - 64)); w.hi |= m << (bit - 64); }
  }
}
inline uint64_t get(const W& w, int lo, int width) {
  uint64_t v = 0;
  for (int i = 0; i < width; ++i) { int bit = lo + i; uint64_t m = bit < 64 ? (w.lo >> bit) & 1 : (w.hi >> (bit - 64)) & 1; v |= m << i; }
  return v;
}
