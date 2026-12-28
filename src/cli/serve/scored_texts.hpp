#ifndef SUPERROC_CLI_SERVE_SCORED_TEXTS_HPP_
#define SUPERROC_CLI_SERVE_SCORED_TEXTS_HPP_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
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

  using Scores = std::shared_ptr<const std::vector<Report>>;

  /// Reuse a complete hit. Copy only a partial or narrower hit into prefix
  /// so a caller can safely append new scores, even after cache eviction.
  [[nodiscard]] Scores Find(std::span<const sampling::TokenId> tokens,
                            std::uint32_t top_n, std::vector<Report>& prefix) {
    prefix.clear();
    std::size_t longest = 0;
    Scores best;
    {
      const std::lock_guard lock(mutex_);
      for (const auto& text : texts_) {
        if (text.top_n < top_n)
          continue;
        const auto shared = Shared(text.tokens, tokens);
        if (shared > longest) {
          longest = shared;
          best = text.reports;
          if (longest == tokens.size())
            break;
        }
      }
    }
    if (!best)
      return {};
    if (longest == tokens.size() && longest == best->size() &&
        std::ranges::none_of(
            *best, [top_n](const Report& r) { return r.top.size() > top_n; }))
      return best;
    prefix.assign(best->begin(),
                  best->begin() + static_cast<std::ptrdiff_t>(longest));
    for (auto& report : prefix)
      if (report.top.size() > top_n)
        report.top.resize(top_n);
    return {};
  }

  /// Keeps one report per token. The oldest texts go when there are too many.
  void Keep(std::span<const sampling::TokenId> tokens, Scores reports,
            std::uint32_t top_n) {
    if (tokens.empty() || !reports || tokens.size() != reports->size() ||
        tokens.size() > kMaxTokens)
      return;
    Text entry{{tokens.begin(), tokens.end()}, std::move(reports), top_n};
    const std::lock_guard lock(mutex_);
    // What the new text says as well is not kept twice.
    std::erase_if(texts_, [&](const Text& text) {
      const bool covered = text.top_n <= top_n &&
                           Shared(text.tokens, tokens) == text.tokens.size();
      if (covered)
        held_ -= text.tokens.size();
      return covered;
    });
    texts_.push_front(std::move(entry));
    held_ += tokens.size();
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
    Scores reports;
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
