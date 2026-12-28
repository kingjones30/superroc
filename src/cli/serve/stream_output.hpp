#pragma once

#include <atomic>
#include <cstddef>
#include <functional>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include "src/cli/serve/http_server.hpp"
#include "src/core/json.hpp"

namespace superroc::server {

/// How many tokens one message of an event stream carries: this many, or
inline constexpr std::size_t kStreamPerStep = 0;   ///< all of one step
inline constexpr std::size_t kStreamPerToken = 1;  ///< one each, the default
inline constexpr std::size_t kStreamAtEnd =        ///< the whole reply
    std::numeric_limits<std::size_t>::max();

/// Reads `token`, `step`, `end` or a whole number of at least 1. Nothing when
/// `text` is none of them.
[[nodiscard]] inline std::optional<std::size_t> ParseStreamInterval(
    std::string_view text) {
  if (text == "token")
    return kStreamPerToken;
  if (text == "step")
    return kStreamPerStep;
  if (text == "end")
    return kStreamAtEnd;
  std::size_t tokens = 0;
  for (const char digit : text) {
    if (digit < '0' || digit > '9' || tokens > kStreamAtEnd / 10 - 1)
      return std::nullopt;
    tokens = tokens * 10 + static_cast<std::size_t>(digit - '0');
  }
  if (tokens == 0)
    return std::nullopt;
  return tokens;
}

/// The value of `--stream-interval`: what a request gets that names none.
inline std::atomic<std::size_t>& DefaultStreamInterval() {
  static std::atomic<std::size_t> interval{kStreamPerToken};
  return interval;
}

/// Reads the request field `stream_interval`. Absent or null leaves the server
/// default; false when the value is none of the allowed ones.
[[nodiscard]] inline bool ReadStreamInterval(
    const json::Value& body, std::optional<std::size_t>* interval) {
  const json::Value* field = body.find("stream_interval");
  if (field == nullptr || field->is_null())
    return true;
  if (field->is_string())
    *interval = ParseStreamInterval(field->str());
  else if (field->as_size() > 0)
    *interval = field->as_size();
  else
    return false;
  return interval->has_value();
}

inline constexpr const char* kStreamIntervalError =
    "'stream_interval' must be \"token\", \"step\", \"end\" or a whole number "
    "of at least 1";

/// Gathers the messages of one response and hands them to the connection in
/// one write. Whoever fills it flushes before it waits for anything.
class StreamBatch {
public:
  /// `gather`: whether somebody says when to send
  /// (GenerationRequest::reports_drained). Else every message goes at once.
  StreamBatch(HttpResponse::BodyWriter writer, bool gather)
      : writer_(std::move(writer)), limit_(gather ? kFlushBytes : 0) {}

  /// False once a write has failed. True says that the message is taken, not
  /// that it was sent.
  bool Write(std::string_view message) {
    if (!connected_)
      return false;
    pending_.append(message);
    // A reader that never catches up with the model still sends, and what is
    // held stays small.
    return pending_.size() < limit_ || Flush();
  }

  bool Flush() {
    if (connected_ && !pending_.empty()) {
      connected_ = writer_(pending_);
      pending_.clear();
    }
    return connected_;
  }

private:
  static constexpr std::size_t kFlushBytes = std::size_t{16} * 1024;

  HttpResponse::BodyWriter writer_;
  std::size_t limit_;
  std::string pending_;
  bool connected_{true};
};

struct ToolDelta {
  std::size_t index;
  std::string id;
  std::string name;
  std::string arguments;
  bool complete{false};
};

/// Joins the text of neighbouring tokens into one message. It stands behind
/// the readers that find reasoning, tool calls and stop text, never in front
/// of them: they read every token on its own, because some models open a call
/// with a token that prose can spell in several.
class StreamJoin {
public:
  using SendText = std::function<bool(std::string_view text, bool reasoning)>;
  using SendCall = std::function<bool(const ToolDelta& call)>;

  StreamJoin(std::size_t interval, SendText text, SendCall call = {})
      : interval_(interval),
        send_text_(std::move(text)),
        send_call_(std::move(call)) {}

  bool Text(std::string_view text, bool reasoning) {
    if (interval_ == kStreamPerToken)
      return send_text_(text, reasoning);
    if ((call_ || reasoning != reasoning_) && !Send())
      return false;
    reasoning_ = reasoning;
    text_.append(text);
    return true;
  }

  bool Call(const ToolDelta& call) {
    if (interval_ == kStreamPerToken)
      return send_call_(call);
    if (call_ && call.id.empty() && call.index == call_->index) {
      call_->arguments += call.arguments;
      call_->complete = call_->complete || call.complete;
      return true;
    }
    if (!Send())
      return false;
    call_ = call;
    return true;
  }

  /// Behind everything one token gave.
  bool EndToken() {
    if (interval_ <= kStreamPerToken || ++tokens_ < interval_)
      return true;
    return Send();
  }

  /// Behind the last token of a step.
  bool EndStep() { return interval_ != kStreamPerStep || Send(); }

  /// Sends what is held. Every message that does not come through here needs
  /// it first, so the order stays the one of the model.
  bool Send() {
    tokens_ = 0;
    if (call_) {
      const ToolDelta call = std::move(*call_);
      call_.reset();
      return send_call_(call);
    }
    if (text_.empty())
      return true;
    const std::string text = std::exchange(text_, {});
    return send_text_(text, reasoning_);
  }

private:
  std::size_t interval_;
  SendText send_text_;
  SendCall send_call_;
  // At most one of the two holds something.
  std::string text_;
  std::optional<ToolDelta> call_;
  bool reasoning_{false};
  std::size_t tokens_{0};
};

}  // namespace superroc::server
