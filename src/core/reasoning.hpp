#ifndef SUPERROC_CORE_REASONING_HPP_
#define SUPERROC_CORE_REASONING_HPP_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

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

/// The server can observe the choice classifier. Only a request may ask
/// for an early end. Neither mode turns thinking on.
enum class ReasoningDecider : std::uint8_t { kOff, kObserve, kClose, kLoops };

[[nodiscard]] constexpr std::string_view ReasoningDeciderName(
    ReasoningDecider mode) noexcept {
  switch (mode) {
    case ReasoningDecider::kClose:
      return "close";
    case ReasoningDecider::kLoops:
      return "loops";
    case ReasoningDecider::kObserve:
      return "observe";
    case ReasoningDecider::kOff:
      return "off";
  }
  return "off";
}

/// Who decided how a reply thinks.
enum class ReasoningSource : std::uint8_t { kMaker, kServer, kRequest, kStuck };

struct MakerProfile;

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
  std::optional<ReasoningDecider> decider;
  /// The loaded model's row of the makers' table, or null for a model that has
  /// none. Only the server sets it; ApplyReasoningDefaults hands it on.
  const MakerProfile* maker = nullptr;
  /// What was asked for: a level as it was written, "on" or "off"; every way of
  /// saying off is "off". Empty when nobody asked. `source` says who did.
  std::string asked;
  ReasoningSource source = ReasoningSource::kMaker;
  /// `budget_tokens` is the server's own limit, not one of the request.
  bool budget_from_server = false;
  /// The server's own limit, where `budget_tokens` is a shorter one that leaves
  /// room for an answer (LeaveRoomForAnswer).
  std::optional<std::size_t> shortened_from;
  /// Nobody set a limit; `budget_tokens` only leaves room for an answer
  /// (ReserveAnswer).
  bool answer_reserve = false;
  /// Server policy only. Never populated from a request.
  std::optional<ReasoningEffort> think_when_stuck;
};

}  // namespace superroc

#endif  // SUPERROC_CORE_REASONING_HPP_
