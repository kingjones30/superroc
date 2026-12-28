#pragma once
#include <string_view>

#include "superroc/compiled_target.hpp"

namespace superroc::amd {
inline constexpr std::string_view kTarget{SUPERROC_COMPILED_TARGET};
inline constexpr bool kPreview = kTarget != "gfx1151";
// Chips that exist only inside a processor and use the system's memory.
constexpr bool Integrated(std::string_view target) {
  return target == "gfx1103" || target == "gfx1150" || target == "gfx1151" ||
         target == "gfx1152";
}
inline constexpr bool kIntegrated = Integrated(kTarget);
constexpr std::string_view Base(std::string_view name) {
  return name.substr(0, name.find(':'));
}
constexpr bool Matches(std::string_view name) {
  return Base(name) == kTarget;
}
}  // namespace superroc::amd
