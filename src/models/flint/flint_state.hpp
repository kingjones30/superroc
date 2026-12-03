// Flint: cross-session decode switch shared by the serve layer and the GPU
// rows pass. Header only, no HIP types.
#ifndef SUPERROC_MODELS_FLINT_FLINT_STATE_HPP_
#define SUPERROC_MODELS_FLINT_FLINT_STATE_HPP_

#include <cstdlib>

namespace superroc::models::flint {

/// Cross-session batched decode switch (SUPERROC_FLINT_BATCH_SESSIONS, exact
/// "1"): lets the serve layer advertise kBatched widths and run K sessions'
/// next tokens as one rows pass, each row against its own KV plane at its own
/// position. Read once; unset, "0" or anything else keeps the serial default.
[[nodiscard]] inline bool FlintBatchSessionsEnabled() noexcept {
  static const bool enabled = []() {
    const char* e = std::getenv("SUPERROC_FLINT_BATCH_SESSIONS");
    return e != nullptr && e[0] == '1' && e[1] == '\0';
  }();
  return enabled;
}

}  // namespace superroc::models::flint

#endif  // SUPERROC_MODELS_FLINT_FLINT_STATE_HPP_
