#ifndef SUPERROC_MODELS_QWEN38_FLASH_NEXT_BATCH_SWITCHES_HPP_
#define SUPERROC_MODELS_QWEN38_FLASH_NEXT_BATCH_SWITCHES_HPP_

#include <array>
#include <cstddef>
#include <cstdint>

#include "src/core/env.hpp"

namespace superroc::models::qwen38_flash_next {

/// Switches for two or more requests that decode together. They keep each
/// request's greedy reply. A request alone is not affected unless the line of a
/// switch says so.
enum class BatchSwitch : std::uint8_t {
  kReuse,      ///< one activation quantization for split projections
  kVerify,     ///< accepted tokens of all requests picked on the device
  kFrontier,   ///< only the rows the next round reads are copied back
  kRagged,     ///< draft chains of different lengths share a pass
  kGate,       ///< a shorter candidate list for gated drafts
  kDense,      ///< packed input projection of the linear layers, by mode
  kGain,       ///< bits: 1 output, 2 attention input projections
  kExperts,    ///< one expert plan for more than eight rows
  kOffer,      ///< a lower draft gate while eight requests fill two tiles
  kPenalty,    ///< the presence penalty in the draft's choice
  kOnce,       ///< each weight read once for up to 64 rows, also when the draft
               ///< head of a request alone catches up on three tokens or more
  kAttention,  ///< one launch per attention step for all requests
};

struct BatchSwitchRow {
  const char* key;
  int on;  ///< built-in level where the switch is on by default
};

/// In the order of BatchSwitch.
inline constexpr std::array<BatchSwitchRow, 12> kBatchSwitches{{
    {"SUPERROC_FN_BATCH_REUSE", 1},
    {"SUPERROC_FN_BATCH_VERIFY", 1},
    {"SUPERROC_FN_BATCH_FRONTIER", 1},
    {"SUPERROC_FN_BATCH_RAGGED", 1},
    {"SUPERROC_FN_GATE10", 1},
    {"SUPERROC_Q4_DENSE129", 2},
    {"SUPERROC_Q4_GAIN129", 3},
    {"SUPERROC_Q4_BATCH_EXPERT128", 1},
    {"SUPERROC_MTP_OFFER128", 1},
    {"SUPERROC_MTP_PENALTY128", 1},
    {"SUPERROC_FN_BATCH_ONCE", 1},
    {"SUPERROC_FN_BATCH_ATTENTION", 1},
}};

/// Whether these switches are built in for a model of this width. They were
/// measured on the 2048-wide model; every other width opts in by setting them.
[[nodiscard]] constexpr bool BatchSwitchesBuiltIn(std::uint32_t hidden_size) {
  return hidden_size == 2048;
}

/// The level of a switch: the digit in `env` when the variable is set (0 for
/// any other text), else the built-in one for this width.
[[nodiscard]] constexpr int BatchLevel(BatchSwitch which, const char* env,
                                       std::uint32_t hidden_size) {
  if (env != nullptr)
    return env[0] >= '0' && env[0] <= '9' && env[1] == '\0' ? env[0] - '0' : 0;
  return BatchSwitchesBuiltIn(hidden_size)
             ? kBatchSwitches[static_cast<std::size_t>(which)].on
             : 0;
}

/// The same from the process environment, which is read once.
[[nodiscard]] inline int BatchLevel(BatchSwitch which,
                                    std::uint32_t hidden_size) {
  static const auto text = [] {
    std::array<const char*, kBatchSwitches.size()> values{};
    for (std::size_t i = 0; i < values.size(); ++i)
      values[i] = core::GetEnv(kBatchSwitches[i].key);
    return values;
  }();
  return BatchLevel(which, text[static_cast<std::size_t>(which)], hidden_size);
}

/// On/off switches: only "1" is on.
[[nodiscard]] inline bool BatchOn(BatchSwitch which,
                                  std::uint32_t hidden_size) {
  return BatchLevel(which, hidden_size) == 1;
}

/// Whether a pass of more than eight rows takes the wide form of `step`, which
/// reads each weight once. A step whose own switch is 0 keeps it off.
[[nodiscard]] constexpr bool BatchStepOnce(int once, int step) {
  return once == 1 && step != 0;
}
[[nodiscard]] inline bool BatchStepOnce(BatchSwitch step,
                                        std::uint32_t hidden_size) {
  return BatchStepOnce(BatchLevel(BatchSwitch::kOnce, hidden_size),
                       BatchLevel(step, hidden_size));
}

}  // namespace superroc::models::qwen38_flash_next

#endif  // SUPERROC_MODELS_QWEN38_FLASH_NEXT_BATCH_SWITCHES_HPP_
