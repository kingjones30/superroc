#ifndef SUPERROC_CORE_REASONING_HPP_
#define SUPERROC_CORE_REASONING_HPP_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>

namespace superroc {

/// Provider-neutral reasoning levels accepted by the HTTP and CLI surfaces.
///
/// Model formatters map these levels onto their native, smaller effort sets.
enum class ReasoningEffort : std::uint8_t {
  kMinimal,
  kLow,
  kMedium,
  kHigh,
  kXHigh,
  kMax,
};

struct ReasoningOptions {
  std::optional<bool> enabled;
  std::optional<ReasoningEffort> effort;
  std::optional<bool> preserve_thinking;
  /// Jinja `reasoning_strength` (Muse Glimmer). Empty means the model
  /// formatter's own default. A request value wins over the serve default.
  std::optional<std::string> reasoning_strength;
  /// Reasoning tokens before the end of thinking is forced (#266).
  std::optional<std::size_t> budget_tokens;
  /// Set at the serve merge: the request itself set enabled and/or effort.
  bool request_think_or_effort = false;
  /// Set at the serve merge: the live reasoning_strength came from the serve
  /// default rather than the request.
  bool strength_from_serve_default = false;
};

}  // namespace superroc

#endif  // SUPERROC_CORE_REASONING_HPP_
