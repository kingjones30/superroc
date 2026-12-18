#include "src/models/gemma4/reasoning.hpp"

#include <algorithm>
#include <cstddef>
#include <string>
#include <string_view>

namespace superroc::models::gemma4 {
namespace {

constexpr std::string_view kOpen = "<|channel>thought\n";
constexpr std::string_view kClose = "<channel|>";

}  // namespace

std::size_t ReasoningChannelParser::HeldBackLength(std::string_view text,
                                                   std::string_view marker) {
  const std::size_t limit = std::min(text.size(), marker.size() - 1);
  for (std::size_t length = limit; length > 0; --length) {
    if (text.substr(text.size() - length) == marker.substr(0, length)) {
      return length;
    }
  }
  return 0;
}

ReasoningChannelParser::Delta ReasoningChannelParser::Push(
    std::string_view chunk) {
  pending_.append(chunk);
  Delta delta;
  if (start_in_thought_) {
    // The prompt opened the channel. A re-emitted opening marker is
    // skipped; a marker still split across pieces holds the whole pending
    // text until it resolves (a partial one that never completes releases
    // as reasoning at Finish, kept as written).
    if (pending_.starts_with(kOpen)) {
      pending_.erase(0, kOpen.size());
      start_in_thought_ = false;
    } else if (kOpen.starts_with(pending_)) {
      return delta;
    } else {
      start_in_thought_ = false;
    }
  }
  while (true) {
    switch (state_) {
      case State::kBefore: {
        const std::size_t at = pending_.find(kOpen);
        if (at != std::string::npos) {
          delta.content.append(pending_, 0, at);
          pending_.erase(0, at + kOpen.size());
          state_ = State::kReasoning;
          continue;
        }
        const std::size_t hold = HeldBackLength(pending_, kOpen);
        delta.content.append(pending_, 0, pending_.size() - hold);
        pending_.erase(0, pending_.size() - hold);
        return delta;
      }
      case State::kReasoning: {
        const std::size_t at = pending_.find(kClose);
        if (at != std::string::npos) {
          delta.reasoning.append(pending_, 0, at);
          pending_.erase(0, at + kClose.size());
          state_ = State::kAfter;
          continue;
        }
        const std::size_t hold = HeldBackLength(pending_, kClose);
        delta.reasoning.append(pending_, 0, pending_.size() - hold);
        pending_.erase(0, pending_.size() - hold);
        return delta;
      }
      case State::kAfter:
        delta.content += pending_;
        pending_.clear();
        return delta;
    }
  }
}

ReasoningChannelParser::Delta ReasoningChannelParser::Finish() {
  Delta delta;
  switch (state_) {
    case State::kBefore:
    case State::kAfter:
      delta.content += pending_;
      break;
    case State::kReasoning:
      delta.reasoning += pending_;
      break;
  }
  pending_.clear();
  return delta;
}

}  // namespace superroc::models::gemma4
