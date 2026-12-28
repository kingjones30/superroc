#pragma once

#include "src/core/maker_profile.hpp"

namespace superroc::models {

/// Whether an earlier turn that carries no thought is written with the closed
/// thought that the engine put in front of its answer. Only under
/// SUPERROC_FORCE_THINK_OFF=1; the makers' templates write none.
[[nodiscard]] inline bool KeepsClosedThought() {
  return ForceThinkOff();
}

}  // namespace superroc::models
