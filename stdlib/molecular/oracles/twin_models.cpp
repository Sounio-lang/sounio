// Independent twin for molecular::forcefield_models: which (model, pair) does each
// declared set contain? Written from the set list in the module header (and
// claude/novelty N-14), not from the generator or the .sio.
// Types: 0 Ow 1 Na 2 Ca 3 Mg 4 Cl 5 Li 6 K 7 Sr 8 Ba 9 Rb 10 Cs 11 H2.
#include <cstdio>
#include <set>
#include <string>
#include <vector>
int main() {
  const std::set<int> m19 = {0, 1, 2, 3, 4, 5, 6};
  std::set<int> m19x = m19; m19x.insert(9); m19x.insert(10);
  const std::set<int> srba = {0, 4, 7, 8};
  std::vector<std::pair<std::string, std::set<int>>> models = {
    {"ModelMadrid2019", m19}, {"ModelMadrid2019Ext", m19x}, {"ModelSrBa2024", srba}};
  for (int i = 0; i < 3; ++i) { auto s = models[i].second; s.insert(11); models.push_back({models[i].first + "H2", s}); }
  int total = 0;
  for (auto& [name, set] : models)
    for (int a : set) for (int b : set) if (a <= b) { std::printf("%s %d %d\n", name.c_str(), a, b); ++total; }
  std::fprintf(stderr, "total=%d\n", total);
}
