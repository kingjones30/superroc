#ifndef SUPERROC_SERVER_GEMMA4_DRAFT_CONTEXT_HPP_
#define SUPERROC_SERVER_GEMMA4_DRAFT_CONTEXT_HPP_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

#include "src/core/speculative/draft_backend.hpp"
#include "src/models/qwen/dflash_policy.hpp"

namespace superroc::server {

/// How a Gemma 4 block drafter drafts, from the options of the command line.
struct Gemma4BlockDrafts {
  speculative::DFlashDraftPolicy policy;
  /// Most tokens drafted for one check.
  std::uint32_t limit;
  /// Fewer than --draft-tokens asked for.
  bool shortened;
};

/// The shortest of what was asked for, the drafter's block without its anchor,
/// the longest draft the length rule gives, and the rows of one check without
/// the confirmed token.
[[nodiscard]] inline Gemma4BlockDrafts ChooseGemma4BlockDrafts(
    speculative::DFlashDraftPolicy policy, std::uint32_t asked,
    std::uint32_t block_size, std::uint32_t check_rows) noexcept {
  const std::uint32_t most =
      std::min({std::max(block_size, 2U) - 1U, std::max(check_rows, 2U) - 1U,
                speculative::DFlashLengthController::kMaxDraftTokens});
  return {policy, std::min(asked, most), asked > most};
}

/// What a Gemma 4 block drafter needs of the prompt: the tokens of the running
/// state, and the target rows captured for the last of them.
///
/// The drafter attends to a bounded number of rows. The prompt steps keep the
/// ones it can still read when the prompt ends, in one ring of that size, so
/// the host memory does not grow with the prompt. The ring outlives the
/// request: a turn restored at an earlier position of the same tokens finds the
/// rows before that position there and drafts from its first token.
class Gemma4DraftContext {
public:
  using Token = tokenization::TokenId;

  /// `capacity` rows of `width` floats, the drafter's history window.
  Gemma4DraftContext(std::size_t capacity, std::size_t width)
      : capacity_(capacity), width_(width) {
    if (capacity == 0 || width == 0)
      throw std::invalid_argument("gemma4 draft context: empty window");
  }

  /// The tokens of the running state, for the drafter's proposals.
  [[nodiscard]] std::span<const Token> tokens() const { return tokens_; }
  /// A decoded token joined the state. Its row goes to the drafter directly.
  void Commit(Token token) { tokens_.push_back(token); }

  /// The target read prompt[start, end) on top of a state that holds the
  /// tokens before `start`, whatever this context saw before (a restored
  /// state, another conversation). `copy(row, rows)` fills `rows` with the
  /// rows captured in that step from `row` on, and says whether it could.
  ///
  /// `armed` says that `drafter` followed this state so far. Returns whether it
  /// does after this step; a drafter that starts over is primed by the step
  /// that ends the prompt. False there means that the reply runs without
  /// drafts: rows its window reads were never captured, or it refused them.
  /// Neither is a fault of the request.
  template<class Copy>
  [[nodiscard]] bool Read(speculative::IDraftBackend& drafter, bool armed,
                          std::span<const Token> prompt, std::size_t start,
                          std::size_t end, Copy copy) {
    const bool live = armed && drafter.TargetContextPosition() == start;
    Follow(prompt, start);
    const bool captured = Capture(prompt, start, end, copy);
    if (captured && !live && end != prompt.size())
      return false;
    try {
      if (captured && Feed(drafter, live))
        return true;
    } catch (const std::exception&) {
      // A drafter reports a break in its own history this way.
    }
    drafter.Reset();
    return false;
  }

private:
  // Drops the rows captured for other tokens, and those at or past `position`.
  void Follow(std::span<const Token> prompt, std::size_t position) {
    const auto held = prompt.first(position);
    if (tokens_.size() >= position &&
        std::equal(held.begin(), held.end(), tokens_.begin())) {
      tokens_.resize(position);
    } else {
      tokens_.assign(held.begin(), held.end());
      end_ = 0;
    }
    end_ = std::min(end_, position);
    if (end_ < position || begin_ > end_)
      begin_ = end_ = position;
  }

  // Keeps the rows that the drafter can still read once the prompt is in.
  template<class Copy>
  bool Capture(std::span<const Token> prompt, std::size_t start,
               std::size_t end, Copy copy) {
    const auto read = prompt.subspan(start, end - start);
    tokens_.insert(tokens_.end(), read.begin(), read.end());
    const std::size_t needed =
        prompt.size() > capacity_ ? prompt.size() - capacity_ : 0;
    begin_ = std::min(std::max(begin_, needed), end);
    end_ = end;
    if (begin_ < end_ && ring_ == nullptr)
      ring_ = std::make_unique_for_overwrite<float[]>(capacity_ * width_);
    for (auto at = std::max(begin_, start); at < end;) {
      const auto to = RunEnd(at);
      if (!copy(at - start, Rows(at, to))) {
        begin_ = end_;
        return false;
      }
      at = to;
    }
    return true;
  }

  // A `live` drafter holds the tokens up to its own position and gets the
  // rest; any other gets everything its window reads.
  bool Feed(speculative::IDraftBackend& drafter, bool live) const {
    if (!live && begin_ != 0 && end_ - begin_ < capacity_)
      return false;
    std::size_t at = live ? drafter.TargetContextPosition().value_or(0) : 0;
    const auto hand = [&](std::size_t to, std::span<const float> rows) {
      const speculative::DraftTargetContext part{
          .prompt_tokens = tokens().subspan(at, to - at),
          .prompt_hidden_states = rows,
          .hidden_size = rows.empty() ? 0 : width_,
          .skip_tokens =
              rows.empty() ? static_cast<std::uint32_t>(to - at) : 0U};
      const bool taken = live ? drafter.AppendTargetContext(
                                    part, static_cast<std::uint32_t>(at))
                              : drafter.PrimeTargetContext(part);
      live = true;
      at = to;
      return taken;
    };
    // Rows before the window only move the drafter's position.
    if (at < begin_ && !hand(begin_, {}))
      return false;
    while (at < end_) {
      const auto to = RunEnd(at);
      if (!hand(to, Rows(at, to)))
        return false;
    }
    return true;
  }

  // The end of the rows that lie behind row `at` without a break in the ring.
  [[nodiscard]] std::size_t RunEnd(std::size_t at) const {
    return std::min(end_, (at / capacity_ + 1) * capacity_);
  }
  [[nodiscard]] std::span<float> Rows(std::size_t at, std::size_t to) const {
    return {ring_.get() + at % capacity_ * width_, (to - at) * width_};
  }

  std::size_t capacity_, width_;
  std::vector<Token> tokens_;
  // Row p sits at slot p % capacity_; the rows [begin_, end_) are held.
  std::unique_ptr<float[]> ring_;
  std::size_t begin_{0}, end_{0};
};

}  // namespace superroc::server

#endif  // SUPERROC_SERVER_GEMMA4_DRAFT_CONTEXT_HPP_
