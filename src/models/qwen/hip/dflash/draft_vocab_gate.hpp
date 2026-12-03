#ifndef MODELS_QWEN_HIP_DFLASH_DRAFT_VOCAB_GATE_HPP_
#define MODELS_QWEN_HIP_DFLASH_DRAFT_VOCAB_GATE_HPP_

#include <cstdint>

namespace superroc::hip {

/// Rows of the per-request rare-token table appended to the trimmed DFlash
/// draft head (prefix + special tail). Matches the MTP table size
/// (models::qwen38_flash_next::kMtpDraftExtraRows); the special tokens need
/// no table rows here because the DFlash trim already scores the dense tail
/// that contains them.
inline constexpr std::uint32_t kDFlashDraftTableRows = 1024;

/// SUPERROC_DRAFT_VOCAB_FALLBACK switch value: only "1" enables the opt-in
/// rare-token table and full-head fallback. Anything else (unset included)
/// keeps the current always-trimmed greedy draft head.
[[nodiscard]] inline bool DraftVocabFallbackEnvOn(const char* value) noexcept {
  return value != nullptr && value[0] == '1' && value[1] == '\0';
}

/// Whether a request may draft through the trimmed head plus its rare-token
/// table this cycle; the table then decides from the request's own history
/// (MtpDraftVocab::Fits). The DFlash executor trims greedy blocks only, so
/// sampled requests keep the full head exactly as today. A greedy request
/// qualifies when it decodes alone or in a jointly planned batch, so its
/// head choice never depends on which other requests share the step.
[[nodiscard]] inline bool DFlashDraftSubsetAllowed(
    bool sampled, bool alone_or_planned) noexcept {
  return !sampled && alone_or_planned;
}

/// Whether the trimmed head already scores `id`: the prefix rows
/// [0, head_rows) or the special-token tail [tail_start, vocab). Only called
/// with an active trim, where ConfigureDraftVocab guarantees
/// tail_start > head_rows. A committed token that is not common and not yet
/// tabled is a miss for the selection rule.
[[nodiscard]] inline bool DFlashDraftCommon(std::int32_t id,
                                            std::uint32_t head_rows,
                                            std::uint32_t tail_start) noexcept {
  if (id < 0)
    return false;
  const auto row = static_cast<std::uint32_t>(id);
  return row < head_rows || row >= tail_start;
}

}  // namespace superroc::hip

#endif  // MODELS_QWEN_HIP_DFLASH_DRAFT_VOCAB_GATE_HPP_
