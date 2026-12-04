// tests/oracles/sass/tobin.cpp -- MEASUREMENT ONLY: "<lo> <hi>" hex lines to a raw little-endian
// instruction stream for `nvdisasm -b SM75|SM89`.
#include <cstdio>
#include <cstdint>
int main(int argc, char** argv) { unsigned long long lo, hi; FILE* o = std::fopen(argv[1], "wb");
  while (std::scanf("%llx %llx", &lo, &hi) == 2) { std::fwrite(&lo, 8, 1, o); std::fwrite(&hi, 8, 1, o); } std::fclose(o); }
