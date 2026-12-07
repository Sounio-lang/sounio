#include "../instance_generator.hpp"

#include <filesystem>

int main() {
  const auto dir = std::filesystem::temp_directory_path() / "l10-generator-smoke-out";
  std::filesystem::create_directories(dir);
  if (!l10::instances::write_adder_miter(4, dir / "adder.cnf")) return 1;
  if (!l10::instances::write_sha256_miter(4, l10::instances::ShaVariant::S, dir / "sha.cnf")) return 2;
  return 0;
}
