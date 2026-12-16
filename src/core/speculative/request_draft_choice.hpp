#pragma once

#include <cstdint>

namespace superroc::speculative {

/// A request chooses one of two compatible children. Neither the policy nor
/// the token-count comparison depends on a particular model or GPU backend.
struct RequestDraftChoice {
  std::uint32_t child;
  bool fell_back;
};

/// Call with the rendered length (not the current chunk), a validated positive
/// threshold, and the two children's ability to resume the current prefix.
/// At position zero both children start cold. If neither can resume, preserve
/// the preferred child and let the executor enforce its own restore policy.
[[nodiscard]] constexpr RequestDraftChoice SelectRequestChild(
    std::uint64_t prompt_tokens, std::uint32_t threshold,
    std::uint32_t prefix_position = 0, bool first_in_sync = true,
    bool second_in_sync = true) noexcept {
  const std::uint32_t preferred = prompt_tokens >= threshold ? 1U : 0U;
  if (prefix_position != 0 && first_in_sync != second_in_sync) {
    const std::uint32_t available = first_in_sync ? 0U : 1U;
    return {available, available != preferred};
  }
  return {preferred, false};
}

}  // namespace superroc::speculative
