#ifndef SUPERROC_CLI_SERVE_SCORED_TEXTS_HPP_
#define SUPERROC_CLI_SERVE_SCORED_TEXTS_HPP_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <span>
#include <utility>
#include <vector>

#include "src/core/sampling.hpp"

namespace superroc::server {

/// The log probabilities of texts read lately. Evaluation tools ask for one
/// question with each of its answers, and for many questions behind the same
/// examples: the part two texts share is read once.
class ScoredTexts {
public:
  using Report = sampling::CapturedTokenLogprobs;

  /// Reports of the longest start of `tokens` that was read with at least
  /// `top_n` alternatives. Empty when none was.
  [[nodiscard]] std::vector<Report> Find(
      std::span<const sampling::TokenId> tokens, std::uint32_t top_n) {
    const std::lock_guard lock(mutex_);
    std::size_t longest = 0;
    const Text* best = nullptr;
    for (const auto& text : texts_) {
      if (text.top_n < top_n)
        continue;
      const auto shared = Shared(text.tokens, tokens);
      if (shared > longest) {
        longest = shared;
        best = &text;
      }
    }
    if (best == nullptr)
      return {};
    std::vector<Report> reports(
        best->reports.begin(),
        best->reports.begin() + static_cast<std::ptrdiff_t>(longest));
    for (auto& report : reports)
      if (report.top.size() > top_n)
        report.top.resize(top_n);
    return reports;
  }

  /// Keeps one report per token. The oldest texts go when there are too many.
  void Keep(std::span<const sampling::TokenId> tokens,
            const std::vector<Report>& reports, std::uint32_t top_n) {
    if (tokens.empty() || tokens.size() != reports.size() ||
        tokens.size() > kMaxTokens)
      return;
    const std::lock_guard lock(mutex_);
    // What the new text says as well is not kept twice.
    std::erase_if(texts_, [&](const Text& text) {
      const bool covered = text.top_n <= top_n &&
                           Shared(text.tokens, tokens) == text.tokens.size();
      if (covered)
        held_ -= text.tokens.size();
      return covered;
    });
    held_ += tokens.size();
    texts_.push_front({{tokens.begin(), tokens.end()}, reports, top_n});
    while (held_ > kMaxTokens) {
      held_ -= texts_.back().tokens.size();
      texts_.pop_back();
    }
  }

  /// About 20 MB with five alternatives for each token.
  static constexpr std::size_t kMaxTokens = 65536;

private:
  struct Text {
    std::vector<sampling::TokenId> tokens;
    std::vector<Report> reports;
    std::uint32_t top_n{0};
  };

  static std::size_t Shared(std::span<const sampling::TokenId> left,
                            std::span<const sampling::TokenId> right) {
    return static_cast<std::size_t>(std::ranges::mismatch(left, right).in1 -
                                    left.begin());
  }

  std::mutex mutex_;
  std::deque<Text> texts_;
  std::size_t held_{0};
};

}  // namespace superroc::server

#endif  // SUPERROC_CLI_SERVE_SCORED_TEXTS_HPP_
