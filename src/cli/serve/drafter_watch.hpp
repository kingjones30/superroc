#ifndef SUPERROC_SERVER_DRAFTER_WATCH_HPP_
#define SUPERROC_SERVER_DRAFTER_WATCH_HPP_

#include <algorithm>
#include <cstddef>
#include <optional>
#include <string>

#include "src/cli/serve/text_model_runner.hpp"

namespace superroc::server {

/// Notices a drafter that does nothing. Replies stay correct without its help,
/// so a file that does not fit its model shows only as a slow server. The first
/// tokens of a server settle it: a fitting drafter offers some and gets some
/// right on any text. Drafts copied from the request's own text or fixed by a
/// grammar are not the drafter's and do not count.
class DrafterWatch {
public:
  static constexpr std::size_t kFirstTokens = 256;
  static constexpr std::size_t kFirstProposals = 256;

  /// Takes one decode step; returns the line to log, at most one per server.
  [[nodiscard]] std::optional<std::string> Observe(const TextDecodeStep& step) {
    if (settled_) {
      return std::nullopt;
    }
    // Copies from the text and the words of a grammar are drafts of another
    // kind, and in a step that has them the drafter may not have been asked.
    const auto others = step.lookup_tokens + step.grammar_tokens;
    const auto others_right =
        step.lookup_accepted_tokens + step.grammar_accepted_tokens;
    if (others == 0)
      tokens_ += step.selections.size();
    proposed_ += step.draft_tokens - std::min(others, step.draft_tokens);
    accepted_ += step.draft_accepted_tokens -
                 std::min(others_right, step.draft_accepted_tokens);
    if (accepted_ > 0) {
      settled_ = true;
      return std::nullopt;
    }
    const bool silent = proposed_ == 0 && tokens_ >= kFirstTokens;
    const bool wrong = proposed_ >= kFirstProposals;
    if (!silent && !wrong) {
      return std::nullopt;
    }
    settled_ = true;
    return "event=drafter_without_effect tokens=" + std::to_string(tokens_) +
           " proposed=" + std::to_string(proposed_) +
           " accepted=0 replies are correct but no faster than without a "
           "drafter; check that the drafter file was made for this model" +
           (silent ? " (a drafter for greedy requests only also stays silent "
                     "when every request is sampled)"
                   : "");
  }

private:
  bool settled_{false};
  std::size_t tokens_{0};
  std::size_t proposed_{0};
  std::size_t accepted_{0};
};

}  // namespace superroc::server

#endif  // SUPERROC_SERVER_DRAFTER_WATCH_HPP_
