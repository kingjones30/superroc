// gemma4_lookup.hpp — prompt lookup: draft tokens copied from the session's
// own committed history (CPU, no model file).
//
// The drafter's context (committed tokens plus the cycle's chain so far) ends
// in a key of kKeyTokens tokens; among the most recent earlier occurrences of
// that key, the one whose preceding tokens match the context furthest back
// wins, and the tokens that followed it are the proposals.
//
// A fresh match must cover kMinMatch tokens. Where the last verified copy
// left off, kResumeMinMatch tokens are enough: output that edits a line of
// the text it is copying rejoins it a few tokens later. Only a copy that kept
// at least half of its tokens enables that shorter gate.
//
// A request's first step copies nothing, and the request's start bounds the
// match length: a shared chat wrapper or tool header must not count as a long
// matching answer before that answer has been generated.
//
// Proposals depend only on the prefix, and every proposed token is verified
// before it is emitted. The index is not part of a session snapshot: a
// restored session re-indexes the committed tokens it is handed.

#ifndef SUPERROC_MODELS_GEMMA4_GEMMA4_LOOKUP_HPP_
#define SUPERROC_MODELS_GEMMA4_GEMMA4_LOOKUP_HPP_

#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

namespace superroc::models::gemma4 {

/// Prompt lookup over the committed tokens of one request.
///
/// Extend() indexes committed tokens as they commit, Find() is the match
/// query, Observe() records how a verified copy ended, and Propose() is the
/// whole step: index, match, copy.
class Gemma4Lookup {
public:
  static constexpr std::size_t kKeyTokens = 3;
  static constexpr std::size_t kMinMatch = 12;
  static constexpr std::size_t kMaxMatch = 64;
  static constexpr std::size_t kMaxCandidates = 16;
  static constexpr std::size_t kResumeMinMatch = 5;
  /// A resumed copy continues at most this far past the last copy's end, or
  /// kResumeBack tokens before it (the output repeated a few tokens).
  static constexpr std::size_t kResumeWindow = 512;
  static constexpr std::size_t kResumeBack = 8;

  struct Match {
    std::size_t start{0};   ///< committed index of the first proposal
    std::size_t length{0};  ///< matched context tokens (>= kKeyTokens)
  };

  /// Forgets the index and the request boundary.
  void Clear();

  /// Called when a request starts: nothing to resume yet.
  void BeginRequest();

  /// Called once per decode step; false on a request's first step.
  [[nodiscard]] bool Step(std::size_t position);

  /// Records a verified copy of `proposed` tokens from committed index
  /// `start` of which `accepted` were kept; the copied text continues at
  /// start + accepted. Only a mostly accepted copy enables short matches.
  void Observe(std::size_t start, std::size_t proposed, std::size_t accepted);

  /// Indexes committed tokens appended since the last call. `committed` must
  /// extend what was indexed before; a shorter history, or one whose last
  /// indexed token changed, restarts the index (proposals are verified
  /// anyway, so this only keeps a missed Clear() from proposing stale copies).
  void Extend(std::span<const std::int32_t> committed);

  /// Best match for the context `committed` + `tail` among the indexed
  /// committed tokens, or a zero-length match. `tail` holds the uncommitted
  /// chain; `committed` must extend the indexed prefix.
  [[nodiscard]] Match Find(std::span<const std::int32_t> committed,
                           std::span<const std::int32_t> tail,
                           std::size_t minimum = kMinMatch) const;

  /// Committed tokens the index covers; a copy never starts past them.
  [[nodiscard]] std::size_t IndexedTokens() const;

  /// One decode step: indexes `committed`, then copies the continuation of
  /// the best match into *out (cleared first) and returns how many tokens
  /// were written. Zero on the request's first step, without a match, when
  /// `max_draft` is zero, or when `out` is null. A copy stops at the end of
  /// the committed history; the caller observes the verified length with
  /// Observe().
  std::size_t Propose(std::span<const std::int32_t> committed,
                      std::uint32_t max_draft, std::vector<std::int32_t>* out);

private:
  static constexpr std::size_t kNoResume =
      std::numeric_limits<std::size_t>::max();
  static constexpr std::uint32_t kNone =
      std::numeric_limits<std::uint32_t>::max();

  void ClearIndex();
  [[nodiscard]] bool Continues(std::size_t start) const;

  /// Key -> end of its most recent occurrence: open addressing with linear
  /// probing, at most half full. Clear() keeps the capacity.
  class Heads {
  public:
    /// Sets `key` to `value` and returns its previous value.
    std::uint32_t Exchange(std::uint64_t key, std::uint32_t value);
    [[nodiscard]] std::uint32_t Find(std::uint64_t key) const;
    void Clear();

  private:
    static constexpr std::uint64_t kEmpty = ~std::uint64_t{0};

    [[nodiscard]] std::size_t Slot(std::uint64_t key) const;
    void Grow();

    std::vector<std::uint64_t> keys_;
    std::vector<std::uint32_t> values_;
    std::size_t size_{0};
    unsigned shift_{64};
  };

  static std::uint64_t Key(std::span<const std::int32_t> tokens);

  Heads head_;
  std::vector<std::uint32_t> prev_;
  std::int32_t last_{0};           ///< committed[prev_.size() - 1] when indexed
  std::size_t resume_{kNoResume};  ///< where the last copy's source continues
  std::size_t request_start_{kNoResume};
};

}  // namespace superroc::models::gemma4

#endif  // SUPERROC_MODELS_GEMMA4_GEMMA4_LOOKUP_HPP_
