#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "src/cli/logits/rows.hpp"
#include "src/models/qwen/hip/executor.hpp"

namespace superroc::cli::logits {

enum class FamilyRows : std::uint8_t {
  kGlimmer,
  kFlint,
  kLfm2,
  kInkling2,
  kQwen35
};

std::unique_ptr<RowSource> OpenExecutorRows(const std::string& model,
                                            std::uint32_t context,
                                            FamilyRows family,
                                            std::string* error);

}  // namespace superroc::cli::logits
