#pragma once

#include <filesystem>

namespace l10::instances {

enum class ShaVariant { S, I1, I2 };

bool write_adder_miter(int width, const std::filesystem::path &output);
bool write_sha256_miter(int rounds, ShaVariant variant,
                        const std::filesystem::path &output);

}  // namespace l10::instances
