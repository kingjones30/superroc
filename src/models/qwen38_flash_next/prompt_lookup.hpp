#ifndef SUPERROC_MODELS_QWEN38_FLASH_NEXT_PROMPT_LOOKUP_HPP_
#define SUPERROC_MODELS_QWEN38_FLASH_NEXT_PROMPT_LOOKUP_HPP_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "src/core/speculative/numbered_source.hpp"

namespace superroc::models::qwen38_flash_next {

/// Prompt lookup: proposals copied from the session's own committed tokens.
/// The drafter's context (committed tokens plus the cycle's chain so far)
/// ends in a key of kKeyTokens; among the most recent earlier occurrences
/// of that key, the one whose preceding tokens match the context furthest
/// back wins, and the tokens that followed it are the proposals. Greedy
/// requests require kMinMatch tokens; sampled requests require the longer
/// kSampledMinMatch. Common code syntax and field names alone poorly predict
/// their continuation at temperature and can displace useful neural drafts.
/// Sampled requests index only their starting context: earlier parts of a
/// freshly generated answer are especially poor sources for new prose/code.
/// Greedy requests can also copy repetition within their current answer.
///
/// Where the last verified copy left off, kResumeMinMatch tokens are
/// enough: output that edits a line of the text it is copying rejoins it a
/// few tokens later, and waiting for 12 fresh matching tokens would draft
/// that stretch with MTP alone. A copy that keeps fewer than half of its
/// tokens cannot enable this shorter gate: even a long matching prefix can
/// precede a different field value or a new function body. A run of copies
/// that has already kept kRunTokens is another matter: there a long copy that
/// breaks early is an edited place, and it takes a few such copies in a row to
/// end the run. A new request starts with nothing to resume.
///
/// A request's first speculative step copies nothing. Its position also
/// bounds later query matches: a shared chat wrapper or tool header must not
/// count as a long matching answer before that answer has been generated.
///
/// A file the prompt shows with line numbers is a second source, without the
/// numbers (UseNumberedSource): an answer that rewrites it would otherwise
/// leave the copy at every line. Its positions start at kNumberedBase; read
/// the proposals with Token(). Between two matches of the same length it wins,
/// because the other one ends at the next number. A reply that writes the
/// file escaped starts the prompt again as inside a JSON string. It is added
/// once the reply has written three escaped line ends.
///
/// Proposals depend only on the prefix, so rejection sampling (with the
/// proposal as a point mass) keeps the target distribution exact.
class PromptLookup {
public:
  static constexpr std::size_t kKeyTokens = 3;
  static constexpr std::size_t kMinMatch = 12;
  /// Sampled code and field extraction often share short syntax without
  /// sharing the continuation. Establish a longer match before resuming.
  static constexpr std::size_t kSampledMinMatch = 24;
  static constexpr std::size_t kMaxMatch = 64;
  static constexpr std::size_t kMaxCandidates = 16;
  static constexpr std::size_t kResumeMinMatch = 5;
  /// A resumed copy continues at most this far past the last copy's end,
  /// or kResumeBack tokens before it (the output repeated a few tokens).
  static constexpr std::size_t kResumeWindow = 512;
  static constexpr std::size_t kResumeBack = 8;
  /// A copy earns its width: a fresh match verifies this many tokens, and one
  /// that continues the last mostly accepted copy may fill every row.
  static constexpr std::size_t kFreshCopyTokens = 3;
  /// The kept tokens of copies that went on from each other, from which on a
  /// broken copy no longer ends the run.
  static constexpr std::size_t kRunTokens = 16;

  /// Positions from here on are in the files without line numbers. They only
  /// grow within a request: what stood there keeps its position.
  static constexpr std::size_t kNumberedBase = std::size_t{1} << 31;

  struct Match {
    std::size_t start{0};   ///< position of the first proposal (see Token)
    std::size_t length{0};  ///< matched context tokens (>= kKeyTokens)
  };

  // A greedy anchor can close a short repeated period. Require two full
  // periods in the existing matched suffix, then repeat just that unit.
  // The target still checks every proposal. No unverified output is stored.
  static constexpr std::size_t RepeatPeriod(Match match, std::size_t indexed,
                                            std::size_t committed,
                                            std::size_t chain, bool greedy) {
    if (!greedy || chain != 1 || indexed != committed ||
        match.start >= committed || match.length < kMinMatch ||
        match.length > match.start || committed - match.start >= 8)
      return 0;
    const auto period = committed - match.start + 1;
    return period <= match.length / 2 ? period : 0;
  }

  /// Copy state the index cannot rebuild from the tokens. Session snapshots
  /// carry it, so a restored session copies as the original would have and
  /// seeded sampled output replays.
  struct State {
    std::uint32_t resume{kNoState};         ///< Observe()'s resume point
    std::uint32_t request_start{kNoState};  ///< first speculative position
  };
  static constexpr std::uint32_t kNoState =
      std::numeric_limits<std::uint32_t>::max();

  void Clear() {
    ClearIndex();
    run_ = 0;
    request_start_ = kNoResume;
    escaped_ready_ = false;
    reply_read_ = 0;
    escaped_lines_ = 0;
    after_backslash_ = false;
  }

  /// Also copies from files shown with line numbers (null: never).
  void UseNumberedSource(std::unique_ptr<speculative::NumberedSource> source) {
    numbered_ = std::move(source);
    numbered_index_.Clear();
    numbered_ready_ = false;
    escaped_ready_ = false;
    reply_read_ = 0;
    escaped_lines_ = 0;
    after_backslash_ = false;
  }

  /// Called when a request starts: nothing to resume yet.
  void BeginRequest() {
    resume_ = kNoResume;
    run_ = 0;
    request_start_ = kNoResume;
    numbered_ready_ = false;
    escaped_ready_ = false;
    reply_read_ = 0;
    escaped_lines_ = 0;
    after_backslash_ = false;
  }

  /// Called once per decode step; false on a request's first step.
  [[nodiscard]] bool Step(std::size_t position) {
    if (request_start_ != kNoResume)
      return true;
    request_start_ = position;
    return false;
  }

  [[nodiscard]] State Save() const {
    return {.resume = resume_ == kNoResume
                          ? kNoState
                          : static_cast<std::uint32_t>(resume_),
            .request_start = request_start_ == kNoResume
                                 ? kNoState
                                 : static_cast<std::uint32_t>(request_start_)};
  }
  /// Whether `state` can belong to a history of `tokens` committed tokens.
  [[nodiscard]] static bool Valid(const State& state, std::size_t tokens) {
    return (state.request_start == kNoState || state.request_start <= tokens) &&
           (state.resume == kNoState || state.resume <= tokens ||
            state.resume >= kNumberedBase);
  }
  /// Clears the index and adopts `state` (checked with Valid()).
  void Restore(const State& state) {
    Clear();
    resume_ = state.resume == kNoState ? kNoResume : state.resume;
    request_start_ =
        state.request_start == kNoState ? kNoResume : state.request_start;
    escaped_ready_ = false;
    reply_read_ = 0;
    escaped_lines_ = 0;
    after_backslash_ = false;
  }

  /// Records a verified copy of `proposed` tokens from committed index
  /// `start` of which `accepted` were kept; the copied text continues at
  /// start + accepted. A mostly accepted copy enables short matches, and any
  /// copy of a long run.
  void Observe(std::size_t start, std::size_t proposed, std::size_t accepted) {
    const bool held = 2 * accepted >= proposed;
    if (!Continues(start))
      run_ = 0;
    // What a broken copy leaves of the run: half, so that a few in a row end
    // it however long it was.
    run_ = std::min((held ? run_ : run_ / 2) + accepted, 4 * kRunTokens);
    resume_ = held || run_ >= kRunTokens ? start + accepted : kNoResume;
  }

  /// Indexes committed tokens appended since the last call. `committed`
  /// must extend what was indexed before (Clear() after anything else).
  /// A shorter history, or one whose last indexed token changed, restarts
  /// the index; proposals are verified anyway, so this only keeps a missed
  /// Clear() from proposing stale copies.
  void Extend(std::span<const std::int32_t> committed,
              bool prompt_only = false) {
    const auto full = committed;
    const auto prompt =
        committed.first(std::min(committed.size(), request_start_));
    if (prompt_only) {
      committed = prompt;
    }
    if (committed.size() < index_.prev.size() ||
        (!index_.prev.empty() &&
         committed[index_.prev.size() - 1] != index_.last)) {
      // BeginRequest/Step may already have established the new request's
      // boundary before its shorter restored history is indexed.
      ClearIndex();
    }
    index_.Extend(committed);
    // Only the prompt is read for numbered files, once per request, so a
    // restored session proposes what the original would have.
    if (numbered_ != nullptr && !numbered_ready_) {
      if (!numbered_->Update(prompt) ||
          numbered_index_.prev.size() > numbered_->Tokens().size())
        numbered_index_.Clear();
      numbered_index_.Extend(numbered_->Tokens());
      numbered_ready_ = true;
    }
    // The reply writes escaped lines: after three, hold the prompt again as
    // inside a JSON string. The full history counts, not the sampled cut.
    if (numbered_ != nullptr && !escaped_ready_ &&
        request_start_ != kNoResume && speculative::CopiesEscapedText()) {
      reply_read_ = std::min(reply_read_, full.size());
      const std::size_t start = std::max(request_start_, reply_read_);
      if (start < full.size()) {
        const std::string text = numbered_->Text(full.subspan(start));
        for (std::size_t i = 0; i < text.size(); ++i) {
          if (after_backslash_) {
            after_backslash_ = false;
            if (text[i] == 'n' && ++escaped_lines_ >= 3)
              break;
            continue;
          }
          if (text[i] == '\\') {
            if (i + 1 < text.size()) {
              ++i;
              if (text[i] == 'n' && ++escaped_lines_ >= 3)
                break;
            } else {
              after_backslash_ = true;
            }
          } else if (text[i] == '\n') {
            escaped_lines_ = 0;
          }
        }
        reply_read_ = full.size();
        if (escaped_lines_ >= 3) {
          numbered_->AddEscaped();
          numbered_index_.Extend(numbered_->Tokens());
          escaped_ready_ = true;
        }
      }
    }
  }

  /// Whether a copy starting at `start` continues the last accepted copy.
  [[nodiscard]] bool Continues(std::size_t start) const {
    return resume_ != kNoResume && start + kResumeBack >= resume_ &&
           start <= resume_ + kResumeWindow;
  }

  /// Copies must end inside the indexed source, even when the query's
  /// committed history has grown beyond a sampled request's source boundary.
  [[nodiscard]] std::size_t IndexedTokens() const { return index_.prev.size(); }

  /// How many tokens can be copied from `start`, at most `limit`.
  [[nodiscard]] std::size_t Available(std::size_t start,
                                      std::size_t limit) const {
    if (start < kNumberedBase)
      return std::min(limit,
                      IndexedTokens() - std::min(IndexedTokens(), start));
    const auto files = numbered_->Tokens().subspan(start - kNumberedBase);
    std::size_t count = 0;
    while (count < limit && count < files.size() &&
           files[count] != speculative::NumberedSource::kEnd)
      ++count;
    return count;
  }

  /// The token at a position counted from Match::start.
  [[nodiscard]] std::int32_t Token(std::span<const std::int32_t> committed,
                                   std::size_t position) const {
    return position < kNumberedBase
               ? committed[position]
               : numbered_->Tokens()[position - kNumberedBase];
  }

  /// Best match for the context `committed` + `tail` among the indexed
  /// committed tokens, or a zero-length match. `tail` holds the uncommitted
  /// chain (anchor and drafts); `committed` must extend the indexed prefix.
  [[nodiscard]] Match Find(std::span<const std::int32_t> committed,
                           std::span<const std::int32_t> tail,
                           std::size_t minimum = kMinMatch,
                           bool deep = false) const {
    const std::size_t context = committed.size() + tail.size();
    const std::size_t available =
        request_start_ == kNoResume
            ? context
            : context - std::min(context, request_start_);
    const std::size_t max_match = std::min(kMaxMatch, available);
    if (max_match < kKeyTokens) {
      return {};
    }
    const auto at = [&](std::size_t i) {
      return i < committed.size() ? committed[i] : tail[i - committed.size()];
    };
    std::int32_t key_tokens[kKeyTokens];
    for (std::size_t i = 0; i < kKeyTokens; ++i) {
      key_tokens[i] = at(context - kKeyTokens + i);
    }
    const auto key = Key(key_tokens);
    const std::size_t limit = deep ? 128 : kMaxCandidates;
    const auto search = [&](const Index& index,
                            std::span<const std::int32_t> source,
                            std::size_t base) {
      Match best{};
      // The running copy first, one token past its end: its next token is the
      // one the target wrote itself. In a file of similar parts newer places
      // match as long, or fill the candidates before the chain reaches this
      // one. Another place has to match longer.
      if (resume_ != kNoResume && resume_ >= base &&
          resume_ - base + 1 < index.prev.size()) {
        const std::size_t next = resume_ - base + 1;
        std::size_t length = 0;
        while (length < std::min(max_match, next) &&
               source[next - length - 1] == at(context - length - 1)) {
          ++length;
        }
        if (length >= kResumeMinMatch &&
            (base == 0 || source[next] != speculative::NumberedSource::kEnd))
          best = {base + next, length};
        if (best.length >= max_match)
          return best;
      }
      std::uint32_t end = index.head.Find(key);
      for (std::size_t n = 0; n < limit && end != kNone; ++n) {
        // An occurrence ending at `end` proposes source[end...]. The key
        // itself matched; extend backwards against the context.
        std::size_t length = kKeyTokens;
        while (length < max_match && end > length &&
               source[end - length - 1] == at(context - length - 1)) {
          ++length;
        }
        const bool resumes = Continues(base + end);
        if (end < index.prev.size() && length > best.length &&
            (base == 0 || source[end] != speculative::NumberedSource::kEnd) &&
            (length >= minimum || (resumes && length >= kResumeMinMatch))) {
          best = {base + end, length};
          if (best.length >= max_match) {
            break;
          }
        }
        end = index.prev[end];
      }
      return best;
    };
    const Match file =
        numbered_ready_
            ? search(numbered_index_, numbered_->Tokens(), kNumberedBase)
            : Match{};
    if (file.length >= max_match && Continues(file.start))
      return file;
    const Match text = search(index_, committed, 0);
    // At a tie the copy that is already running goes on, such as a newer
    // version of the file written without numbers. Otherwise the file without
    // its numbers wins: the listing itself ends at the next number.
    const bool take_text =
        text.length > file.length ||
        (text.length == file.length && Continues(text.start));
    return take_text ? text : file;
  }

private:
  void ClearIndex() {
    index_.Clear();
    resume_ = kNoResume;
    numbered_ready_ = false;
    escaped_ready_ = false;
    reply_read_ = 0;
    escaped_lines_ = 0;
    after_backslash_ = false;
  }

  static constexpr std::uint32_t kNone =
      std::numeric_limits<std::uint32_t>::max();
  static constexpr std::size_t kNoResume =
      std::numeric_limits<std::size_t>::max();

  /// Key -> end of its most recent occurrence: open addressing with linear
  /// probing, at most half full. Clear() keeps the capacity, so a session
  /// re-indexing after a restore allocates nothing.
  class Heads {
  public:
    /// Sets `key` to `value` and returns its previous value, or kNone.
    std::uint32_t Exchange(std::uint64_t key, std::uint32_t value) {
      if (2 * (size_ + 1) > keys_.size()) {
        Grow();
      }
      std::size_t i = Slot(key);
      while (keys_[i] != kEmpty && keys_[i] != key) {
        i = (i + 1) & (keys_.size() - 1);
      }
      if (keys_[i] == kEmpty) {
        keys_[i] = key;
        ++size_;
        values_[i] = value;
        return kNone;
      }
      const std::uint32_t previous = values_[i];
      values_[i] = value;
      return previous;
    }

    [[nodiscard]] std::uint32_t Find(std::uint64_t key) const {
      if (size_ == 0) {
        return kNone;
      }
      for (std::size_t i = Slot(key);; i = (i + 1) & (keys_.size() - 1)) {
        if (keys_[i] == key) {
          return values_[i];
        }
        if (keys_[i] == kEmpty) {
          return kNone;
        }
      }
    }

    void Clear() {
      if (size_ != 0) {
        std::fill(keys_.begin(), keys_.end(), kEmpty);
        size_ = 0;
      }
    }

  private:
    /// Keys use 63 bits (three 21-bit ids), so all ones is never a key.
    static constexpr std::uint64_t kEmpty = ~std::uint64_t{0};

    [[nodiscard]] std::size_t Slot(std::uint64_t key) const {
      // Fibonacci hashing: the multiply's top bits index the table.
      return static_cast<std::size_t>((key * 0x9E3779B97F4A7C15ULL) >> shift_);
    }

    void Grow() {
      const std::size_t capacity = keys_.empty() ? 1024 : 2 * keys_.size();
      std::vector<std::uint64_t> keys(capacity, kEmpty);
      std::vector<std::uint32_t> values(capacity);
      keys.swap(keys_);
      values.swap(values_);
      shift_ = 64;
      for (std::size_t c = capacity; c > 1; c >>= 1) {
        --shift_;
      }
      size_ = 0;
      for (std::size_t i = 0; i < keys.size(); ++i) {
        if (keys[i] != kEmpty) {
          std::size_t j = Slot(keys[i]);
          while (keys_[j] != kEmpty) {
            j = (j + 1) & (keys_.size() - 1);
          }
          keys_[j] = keys[i];
          values_[j] = values[i];
          ++size_;
        }
      }
    }

    std::vector<std::uint64_t> keys_;
    std::vector<std::uint32_t> values_;
    std::size_t size_{0};
    unsigned shift_{64};
  };

  /// Token ids fit in 21 bits (vocabularies up to 2M), so a key packs
  /// exactly: equal keys are equal token triples.
  static std::uint64_t Key(std::span<const std::int32_t> tokens) {
    std::uint64_t key = 0;
    for (const auto t : tokens) {
      key = (key << 21) |
            (static_cast<std::uint64_t>(static_cast<std::uint32_t>(t)) &
             0x1FFFFF);
    }
    return key;
  }

  /// Where each key of a token sequence occurs. The newest key, which ends
  /// at the last token, has no continuation yet; it is indexed once the next
  /// token is there.
  struct Index {
    Heads head;
    std::vector<std::uint32_t> prev;
    std::int32_t last{0};  ///< the token at prev.size() - 1 when indexed

    void Clear() {
      head.Clear();
      prev.clear();
    }
    void Extend(std::span<const std::int32_t> tokens) {
      for (std::size_t end = prev.size(); end < tokens.size(); ++end) {
        // prev[end] chains occurrences of the key ending just before `end`.
        std::uint32_t previous = kNone;
        if (end >= kKeyTokens) {
          previous =
              head.Exchange(Key(tokens.subspan(end - kKeyTokens, kKeyTokens)),
                            static_cast<std::uint32_t>(end));
        }
        prev.push_back(previous);
      }
      if (!prev.empty()) {
        last = tokens[prev.size() - 1];
      }
    }
  };

  Index index_;
  std::unique_ptr<speculative::NumberedSource> numbered_;
  Index numbered_index_;           ///< over numbered_->Tokens()
  bool numbered_ready_{false};     ///< numbered_index_ covers this request
  std::size_t resume_{kNoResume};  ///< where the last copy's source continues
  std::size_t run_{0};             ///< tokens kept since the running copy began
  std::size_t request_start_{kNoResume};
  bool escaped_ready_{false};     ///< escaped copy holds this request
  std::size_t reply_read_{0};     ///< reply tokens read for escaped ends
  std::size_t escaped_lines_{0};  ///< escaped line ends seen in the reply
  bool after_backslash_{false};   ///< last reply read ended in a backslash
};

}  // namespace superroc::models::qwen38_flash_next

#endif  // SUPERROC_MODELS_QWEN38_FLASH_NEXT_PROMPT_LOOKUP_HPP_
