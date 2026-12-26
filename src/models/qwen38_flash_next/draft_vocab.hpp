#ifndef SUPERROC_MODELS_QWEN38_FLASH_NEXT_DRAFT_VOCAB_HPP_
#define SUPERROC_MODELS_QWEN38_FLASH_NEXT_DRAFT_VOCAB_HPP_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace superroc::models::qwen38_flash_next {

/// Output rows the MTP draft head scores. Each draft token projects through
/// the output head; over all 248,320 rows that is a 675 MB read, about 3 ms
/// on gfx1151 and 12-18% of decode time. Byte-level BPE numbers tokens in
/// merge order, and in this vocabulary the early merges are the frequent
/// tokens: the first 98,304 cover ~99.8% of the tokens in English code and
/// prose (measured, not guaranteed; other text falls back to the full head).
/// The draft scores those rows in place, plus a small per-request table: the
/// special tokens (chat, thinking and tool-call markers at the end of the
/// vocabulary) and every other token the request has already used.
///
/// Only proposals change. The target verifies every drafted token over the
/// full vocabulary, so greedy output is unchanged. Sampled proposals are
/// corrected against the distribution they were drawn from.
inline constexpr std::uint32_t kMtpDraftVocab = 98304;

/// Optional small projection for the two known draft vocabularies.
/// Keep the legacy 2048-wide option scoped to that model. A separate
/// switch prevents an inherited setting from changing Flash-Next.
inline constexpr std::uint32_t MtpPrefixRows(std::uint32_t hidden,
                                             std::uint32_t vocab,
                                             const char* q4,
                                             const char* flash_next) {
  if (vocab != 248320)
    return kMtpDraftVocab;
  const char* value =
      hidden == 2048 ? q4 : (hidden == 2560 ? flash_next : nullptr);
  if (value) {
    const std::string_view rows(value);
    if (rows == "32768" || rows == "65536")
      return rows == "32768" ? 32768U : 65536U;
  }
  return kMtpDraftVocab;
}

/// Rows of the per-request table: the special tokens, then the request's own
/// tokens above kMtpDraftVocab in first-use order.
inline constexpr std::uint32_t kMtpDraftExtraRows = 1024;

// Opt-in short, single-user, greedy MTP draft prefixes. A larger first
// proposal protects the most important decision. Every shorter prefix still
// scores the request's committed outliers in the same session table.
[[nodiscard]] constexpr unsigned Q4Mtp64Mode(const char* p) noexcept {
  return p && p[0] >= '1' && p[0] <= '3' && p[1] == '\0'
             ? static_cast<unsigned>(p[0] - '0')
             : 0U;
}

[[nodiscard]] constexpr std::uint32_t Q4Mtp64Rows(unsigned mode,
                                                  bool recursive) noexcept {
  if (mode == 1)
    return recursive ? 16384U : 32768U;
  if (mode == 2)
    return recursive ? 8192U : 16384U;
  if (mode == 3)
    return recursive ? 32768U : kMtpDraftVocab;
  return 0;
}

// The table starts with the fixed specials above the ordinary prefix.
// Tokens between the small and ordinary prefixes now need a table slot too.
// When a wider step includes a tabled ID, mask its duplicate before top-k.
[[nodiscard]] constexpr bool Q4Mtp64Common(std::int32_t id, bool ordinary,
                                           unsigned mode) noexcept {
  return ordinary &&
         (!mode || id < static_cast<std::int32_t>(Q4Mtp64Rows(mode, true)) ||
          id >= static_cast<std::int32_t>(kMtpDraftVocab));
}

/// Where the head every draft read projects through comes from. A sidecar
/// that carries its own `output.weight` lets the draft score that copy; the
/// trunk's head then only serves reply text, verify and prefill logits.
enum class DraftHeadSource : std::uint8_t { kTrunk, kMtp };

struct DraftHeadPlan {
  DraftHeadSource source{DraftHeadSource::kTrunk};
  std::uint64_t rows{0};  ///< Vocabulary rows.
  std::uint64_t cols{0};  ///< Hidden size.
  /// False when a sidecar head was bound but does not match the trunk head.
  bool valid{true};
};

/// SUPERROC_FN_DRAFT_HEAD names the output head drafts read when the MTP file
/// carries its own: unset takes the smaller one, `sidecar` the MTP file's,
/// `trunk` or `0` the trunk's; nothing for any other value. Drafts only steer
/// speed: the trunk verifies every token either way, so greedy bytes are
/// unchanged by the choice.
enum class DraftHeadSwitch : std::uint8_t { kSmaller, kTrunk, kSidecar };

[[nodiscard]] inline std::optional<DraftHeadSwitch> ParseDraftHeadSwitch(
    const char* value) noexcept {
  const std::string_view name = value == nullptr ? "" : value;
  if (name.empty())
    return DraftHeadSwitch::kSmaller;
  if (name == "sidecar")
    return DraftHeadSwitch::kSidecar;
  if (name == "trunk" || name == "0")
    return DraftHeadSwitch::kTrunk;
  return std::nullopt;
}

/// Whether drafts read the MTP file's own head, from the bytes of one row of
/// each head on the device (0 = the kernels cannot read that format). A draft
/// token scores 98,304 rows or more, and that read is most of its cost, so the
/// head with fewer bytes per row drafts faster: ROCmFP4 before Q6_K before
/// Q8_0. Equal heads stay on the trunk's.
[[nodiscard]] constexpr bool DraftsReadSidecar(
    DraftHeadSwitch choice, std::size_t trunk_row_bytes,
    std::size_t sidecar_row_bytes) noexcept {
  if (choice != DraftHeadSwitch::kSmaller)
    return choice == DraftHeadSwitch::kSidecar;
  return sidecar_row_bytes != 0 && sidecar_row_bytes < trunk_row_bytes;
}

/// Checks the sidecar's head. `mtp_present` says the sidecar bound its own
/// `output.weight`. That head must have the trunk head's exact shape (rows =
/// vocabulary, cols = hidden): drafts only ever propose, and a mismatched
/// copy would score rows the target does not know. Without one, drafts read
/// the trunk head exactly as before.
[[nodiscard]] constexpr DraftHeadPlan PlanDraftHead(
    bool mtp_present, std::uint64_t trunk_rows, std::uint64_t trunk_cols,
    std::uint64_t mtp_rows, std::uint64_t mtp_cols) noexcept {
  DraftHeadPlan plan;
  plan.rows = trunk_rows;
  plan.cols = trunk_cols;
  if (!mtp_present) {
    return plan;
  }
  plan.source = DraftHeadSource::kMtp;
  plan.valid = mtp_rows == trunk_rows && mtp_cols == trunk_cols;
  return plan;
}

/// Committed tokens the head choice looks back over.
inline constexpr std::size_t kMtpDraftVocabWindow = 32;

/// Whether a request's cycle may draft through the small head; the table then
/// decides per cycle (MtpDraftVocab::Fits). Sampled requests may at any
/// session count, with penalties and constraints: verification corrects
/// their proposals against the full target distribution, and the choice
/// reads only the request's own tokens, so seeded output does not depend on
/// overlapping requests. Greedy constraints keep the full head; greedy
/// penalties may use the small head (the caller passes plain_greedy for them:
/// the target applies the same penalties to every draft it verifies).
/// Other greedy requests use the small head on one session or in a jointly
/// planned batch; unplanned multi-session greedy requests keep the full head.
[[nodiscard]] constexpr bool MtpDraftSubsetAllowed(
    bool sampled, bool plain_greedy, std::uint32_t sessions,
    bool planned_batch) noexcept {
  return sampled || (plain_greedy && (sessions == 1 || planned_batch));
}

/// The request's draft vocabulary and when to use it. A token is a miss when
/// it is outside the prefix, not special and not yet in the request's table
/// (or the table is full). A draft cycle uses the small head when its anchor
/// is not a miss and at most one of the last kMtpDraftVocabWindow committed
/// tokens was, so text that keeps bringing new tokens (a short reply in
/// another script) drafts over the full vocabulary as before, a lone new
/// word does not leave the small head, and a request that repeats its own
/// vocabulary (code and comments in the user's language) gets the small
/// head. Everything is a function of the request's own token history, so
/// batched, isolated and restored sessions draft the same way.
class MtpDraftVocab {
public:
  /// `rare_rows`: table rows left after the special tokens.
  explicit MtpDraftVocab(std::uint32_t rare_rows = 0) : capacity_(rare_rows) {}

  void Reset() {
    rare_.clear();
    known_.clear();
    scanned_ = 0;
    last_miss_.reset();
    prior_miss_.reset();
  }

  /// Takes in `committed[scanned()..]`. Appends the newly tabled tokens to
  /// `added` in table order. `common(id)` is true for prefix and special IDs.
  template<typename Common>
  void CatchUp(std::span<const std::int32_t> committed, Common common,
               std::vector<std::int32_t>* added) {
    for (; scanned_ < committed.size(); ++scanned_) {
      const std::int32_t id = committed[scanned_];
      if (common(id) || Known(id))
        continue;
      prior_miss_ = last_miss_;
      last_miss_ = scanned_;
      if (id < 0 || rare_.size() >= capacity_)
        continue;
      if (known_.size() <= static_cast<std::size_t>(id))
        known_.resize(static_cast<std::size_t>(id) + 1, false);
      known_[static_cast<std::size_t>(id)] = true;
      rare_.push_back(id);
      if (added != nullptr)
        added->push_back(id);
    }
  }

  /// Whether a cycle anchored on `anchor`, after the scanned tokens, drafts
  /// through the small head.
  template<typename Common>
  [[nodiscard]] bool Fits(std::int32_t anchor, Common common) const {
    return (common(anchor) || Known(anchor)) && Quiet();
  }

  // A committed outlier with a slot is covered even after two recent
  // misses. Avoid expanding to all 248,320 rows on every rare identifier.
  // At saturation decline the tier instead of silently losing new IDs.
  [[nodiscard]] bool Q4Mtp64Room() const noexcept {
    return rare_.size() < capacity_;
  }

  /// Whether the window allows the small head; Fits also needs the anchor.
  [[nodiscard]] bool Quiet() const noexcept {
    return !prior_miss_ || *prior_miss_ + kMtpDraftVocabWindow < scanned_;
  }

  [[nodiscard]] std::size_t scanned() const noexcept { return scanned_; }
  /// Tabled rare tokens, in table order.
  [[nodiscard]] std::span<const std::int32_t> rare() const noexcept {
    return rare_;
  }

private:
  [[nodiscard]] bool Known(std::int32_t id) const {
    return id >= 0 && static_cast<std::size_t>(id) < known_.size() &&
           known_[static_cast<std::size_t>(id)];
  }

  std::uint32_t capacity_;
  std::vector<std::int32_t> rare_;
  std::vector<bool> known_;
  std::size_t scanned_{0};
  std::optional<std::size_t> last_miss_;
  std::optional<std::size_t> prior_miss_;  ///< the miss before last_miss_
};

}  // namespace superroc::models::qwen38_flash_next

#endif
