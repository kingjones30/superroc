#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace superroc::models::qwen38_flash_next {

/// Draft-head hidden-state norm. `env` is the text of LFN_MTP_HNORM_GROUPED or
/// nullptr. "1" = one RMS per hyper-connection stream, any other text = one RMS
/// over the whole row. Unset picks the profile's default: the 2048-wide
/// profile drafts better with the whole-row norm, the others per stream.
inline bool MtpHnormPerStream(const char* env, std::uint32_t hidden_size) {
  if (env != nullptr && env[0] != '\0') {
    return env[0] == '1' && env[1] == '\0';
  }
  return hidden_size != 2048;
}

/// Proposal gate. `env` is the text of LFN_MTP_P_MIN or nullptr. A draft whose
/// top probability is below the result is not proposed; a negative result
/// means no gate. A number is clamped to [0, 1]; text that is not a number
/// turns the gate off. Unset picks the profile's default.
inline float MtpProposalGate(const char* env, std::uint32_t hidden_size) {
  if (env != nullptr && env[0] != '\0') {
    char* end = nullptr;
    const float parsed = std::strtof(env, &end);
    if (end == env || !std::isfinite(parsed)) {
      return -1.F;
    }
    return std::min(1.F, std::max(0.F, parsed));
  }
  return hidden_size == 2048 ? 0.5F : -1.F;
}

}  // namespace superroc::models::qwen38_flash_next
