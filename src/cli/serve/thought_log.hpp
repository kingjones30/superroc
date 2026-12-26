#ifndef SUPERROC_SERVER_THOUGHT_LOG_HPP_
#define SUPERROC_SERVER_THOUGHT_LOG_HPP_

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>

#include "src/cli/serve/reply_spans.hpp"
#include "src/core/json.hpp"
#include "src/core/reasoning.hpp"
#include "src/core/sampling.hpp"

namespace superroc::server {

/// One finished reply that held a thought.
struct ThoughtRecord {
  std::string_view model;
  /// See ThoughtControls.
  json::Value controls;
  std::size_t prompt_tokens{0};
  std::size_t thought_tokens{0};
  std::size_t reply_tokens{0};
  std::string_view finish;
  /// What ended the thought: "none" is the model itself, or the end of the
  /// reply; else "budget", "loop_guard" or "answer_watch".
  std::string_view ended_by{"none"};
  std::optional<double> thought_seconds;
  std::string_view thought;
  /// What followed the thought. The log keeps the first 2,000 characters.
  std::string_view after;
};

/// `SUPERROC_THINK_LOG=<absolute path>`: an opt-in file with one JSON line for
/// every finished reply that held a thought, for the owner of the machine to
/// judge how a model thinks. It holds the content of conversations, so nothing
/// is written unless the variable names a file. The prompt is only counted.
class ThoughtLog {
public:
  /// Opens `path` for appending, creating it readable by the owner only.
  /// Returns the reason on failure; the server runs on without the log. Call
  /// once during startup.
  static std::optional<std::string> Open(const std::string& path);
  /// Closes the file; later records are dropped.
  static void Close();
  /// False when `Write()` would drop the record.
  [[nodiscard]] static bool Enabled() noexcept;
  /// Appends one line with a single write. A failure is reported once and never
  /// reaches the caller.
  static void Write(const ThoughtRecord& record) noexcept;
};

/// The thinking controls that hold for a request, as a JSON object. What is not
/// in force is left out. `opened` are the operator's words at the beginning of
/// the thought.
[[nodiscard]] json::Value ThoughtControls(
    const ReasoningOptions& reasoning, const sampling::SamplingConfig& sampling,
    std::string_view opened);

/// The thoughts of a whole reply, joined by a line break, and everything that
/// is no thought behind the first one's end.
struct SplitReply {
  std::string thought;
  std::string after;
};
[[nodiscard]] SplitReply SplitThoughts(ReplySpans spans, std::string_view text);

}  // namespace superroc::server

#endif  // SUPERROC_SERVER_THOUGHT_LOG_HPP_
