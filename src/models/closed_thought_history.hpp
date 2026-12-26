#pragma once

#include <string_view>

#include "src/core/env.hpp"

namespace superroc::models {

/// True: with thinking off, an earlier assistant turn without a thought is
/// written the way the engine opened it, with the closed thought.
/// SUPERROC_KEEP_CLOSED_THOUGHT=0 writes it as the model's own template does.
[[nodiscard]] inline bool KeepsClosedThought() {
  const char* value = core::GetEnv("SUPERROC_KEEP_CLOSED_THOUGHT");
  if (value == nullptr) {
    return true;
  }
  return std::string_view(value) != "0";
}

}  // namespace superroc::models
