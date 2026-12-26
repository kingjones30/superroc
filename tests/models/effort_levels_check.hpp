// The reasoning_effort levels a model family lists for clients, compared with
// what its formatter does: every level a request may name goes through the
// real resolve-and-render path, and the list has to be exactly the set of
// prompts that come out.
#pragma once

#include <algorithm>
#include <array>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/core/reasoning.hpp"

namespace superroc::testing {

/// `render(effort)` is the prompt of a request naming that effort. Returns
/// what is wrong with `levels`, empty when nothing is.
template<typename Render>
std::string CheckEffortLevels(const std::vector<std::string>& levels,
                              Render render) {
  constexpr std::array<std::pair<std::string_view, ReasoningEffort>, 6> kNames{{
      {"minimal", ReasoningEffort::kMinimal},
      {"low", ReasoningEffort::kLow},
      {"medium", ReasoningEffort::kMedium},
      {"high", ReasoningEffort::kHigh},
      {"xhigh", ReasoningEffort::kXHigh},
      {"max", ReasoningEffort::kMax},
  }};
  std::vector<std::string> listed;
  auto name = kNames.begin();
  for (const std::string& level : levels) {
    name = std::find_if(name, kNames.end(), [&](const auto& entry) {
      return entry.first == level;
    });
    if (name == kNames.end()) {
      return "'" + level + "' is no level, listed twice or out of order";
    }
    const std::optional<std::string> prompt = render(name->second);
    if (!prompt.has_value()) {
      return "'" + level + "' does not render";
    }
    if (std::find(listed.begin(), listed.end(), *prompt) != listed.end()) {
      return "'" + level + "' renders the same prompt as another listed level";
    }
    listed.push_back(*prompt);
  }
  for (const auto& [text, effort] : kNames) {
    const std::optional<std::string> prompt = render(effort);
    if (!prompt.has_value()) {
      return "'" + std::string(text) + "' does not render";
    }
    if (std::find(listed.begin(), listed.end(), *prompt) == listed.end()) {
      return "'" + std::string(text) + "' renders a prompt no listed level has";
    }
  }
  return {};
}

}  // namespace superroc::testing
