#ifndef SUPERROC_SERVER_COPY_DRAFTS_HPP_
#define SUPERROC_SERVER_COPY_DRAFTS_HPP_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "src/core/speculative/lookup_draft_backend.hpp"

namespace superroc::server {

/// Drafts that a reply copies out of its own conversation, for the families
/// with a decode step of their own (Gemma 4, NemoChonk).
///
/// The search and its rules are the ones of every other family
/// (LookupDraftBackend). Those families run the shared verifier, which hands
/// the search the tokens of the session; this class keeps them. The target
/// verifies every copied token: a copy changes the speed of a reply, never its
/// text.
class CopyDrafts {
public:
  using Token = tokenization::TokenId;

  /// `numbered` also copies from files the prompt shows with line numbers.
  /// `rows` is the most the target verifies in one pass, the token in front of
  /// the copy included; 0 keeps the copies at the length of a neural draft.
  /// `check` says what such a pass costs.
  explicit CopyDrafts(
      std::unique_ptr<speculative::NumberedSource> numbered = {},
      std::uint32_t rows = 0, const speculative::WideCheck& check = {})
      : search_(nullptr, std::move(numbered)) {
    if (rows != 0)
      search_.SetTargetRowLimit(rows);
    search_.SetWideCheck(check);
  }

  /// The state holds `prompt` and no token of the reply. Called when a prompt
  /// step ends, and for a prompt that a restored state already covers.
  void Start(std::span<const Token> prompt) {
    tokens_.assign(prompt.begin(), prompt.end());
    copy_.clear();
    search_.BeginRequest();
  }

  /// At most `limit` tokens to verify behind `next`, the token that follows
  /// the state at `position`. Empty when the conversation has no source for
  /// them, and when the state does not hold the tokens this class knows.
  /// `sampled`: the request draws its tokens at a temperature.
  [[nodiscard]] std::span<const Token> Propose(Token next,
                                               std::uint32_t position,
                                               std::uint32_t limit,
                                               bool sampled) {
    copy_.clear();
    if (limit == 0 || tokens_.size() != position)
      return copy_;
    tokens_.push_back(next);
    if (auto copy = search_.Copy(tokens_, position, limit, sampled))
      copy_ = std::move(copy->tokens);
    tokens_.pop_back();
    return copy_;
  }

  /// The state took `token` and then the first `kept` of the `drafts` that
  /// were verified behind it, copied or not.
  template<class Draft>
  void Commit(Token token, std::span<const Draft> drafts, std::size_t kept) {
    tokens_.push_back(token);
    for (const auto draft : drafts.first(kept))
      tokens_.push_back(static_cast<Token>(draft));
    search_.AcceptFeedback(
        std::span<const Token>(tokens_).last(copy_.empty() ? 0 : kept),
        Token{0});
    copy_.clear();
  }

  /// The state gave its last `count` tokens back.
  void TakeBack(std::size_t count) {
    tokens_.resize(tokens_.size() - std::min(count, tokens_.size()));
    copy_.clear();
  }

private:
  speculative::LookupDraftBackend search_;
  std::vector<Token> tokens_;
  std::vector<Token> copy_;  ///< the proposal under verification
};

}  // namespace superroc::server

#endif  // SUPERROC_SERVER_COPY_DRAFTS_HPP_
