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
  /// The template's own level word or number (`reasoning_strength`). Empty
  /// means the model formatter's own default. It wins over `effort`, and it is
  /// never set together with `enabled == false`.
  std::optional<std::string> reasoning_strength;
  /// Reasoning tokens before the end of thinking is forced (#266).
  std::optional<std::size_t> budget_tokens;
  /// Words in front of an end that is forced, so that a model does not go on
  /// thinking in its answer. Empty writes none; unset leaves it to the family.
  std::optional<std::string> close_message;
  /// Words at the very beginning of the thought. Only the operator sets them.
  std::optional<std::string> open_message;
  /// Thinking was asked for by name: the request itself set a switch, a level
  /// or a limit, or the server was started with --think on. A model without an
  /// off level reads a low effort that nobody asked for as thinking off.
  bool request_think_or_effort = false;
};

}  // namespace superroc

#endif  // SUPERROC_CORE_REASONING_HPP_
