#ifndef SUPERROC_MODELS_QWEN_HIP_MTP_KAT_MTP_PMIN_HPP_
#define SUPERROC_MODELS_QWEN_HIP_MTP_KAT_MTP_PMIN_HPP_

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <span>

#include "src/core/env.hpp"
#include "src/models/qwen/state.hpp"

namespace superroc::hip {

// KAT-MTP: the effective SUPERROC_MTP_PMIN for this call, clamped to [0, 1].
// The single source of truth for the greedy p-min gate (mtp/backend.cpp)
// and the /health summary, so the two can never disagree. A draft token whose
// probability under the draft head is below it ends the draft there.
[[nodiscard]] inline float MtpPMinFromEnv() {
  float p_min = 0.0F;
  if (const char* env = ::superroc::core::GetEnv("SUPERROC_MTP_PMIN");
      env != nullptr && *env != '\0') {
    char* end = nullptr;
    p_min = std::strtof(env, &end);
    // Cosmetic: an unparsable value used to parse as 0 and silently
    // disable the gate. Log it once and keep the documented default (0 = no
    // p-min gate) instead of staying silent.
    if (end == env || std::isnan(p_min)) {
      static std::atomic<bool> warned{false};
      if (!warned.exchange(true)) {
        std::fprintf(stderr,
                     "KAT-MTP: SUPERROC_MTP_PMIN='%s' is not a number; using 0 "
                     "(no p-min gate)\n",
                     env);
      }
      p_min = 0.0F;
    }
  }
  if (p_min < 0.0F) {
    p_min = 0.0F;
  } else if (p_min > 1.0F) {
    p_min = 1.0F;
  }
  return p_min;
}

/// The p-min a dense MTP block uses when SUPERROC_MTP_PMIN is unset. With a
/// draft step this cheap next to a verification, a deep draft that stops at
/// the first unsure token beats any fixed depth (Qwen3.8-27B).
inline constexpr float kMtpDensePMinDefault = 0.40F;

/// The same for a MoE block, where a plain token costs little and a wrong
/// draft more of it. Measured on three 35B-A3B models (Agents-A1, KAT-Coder,
/// Cyber-Tiel): 0.5 with up to three tokens beat every ungated depth on prose,
/// code and reasoning; a stop on the probability of the whole draft added
/// nothing on prompts it was not tuned on.
inline constexpr float kMtpMoePMinDefault = 0.50F;

/// The draft length a dense MTP block uses when none is given. A drafted
/// token costs a draft step and a verification row, and the row grows with
/// the context; on Qwen3.8-27B four tokens with the gate above decoded as
/// fast as seven on a chat prompt and faster behind a long prompt.
inline constexpr std::uint32_t kMtpDenseDraftTokensDefault = 4;
inline constexpr std::uint32_t kMtpMoeDraftTokensDefault = 3;

[[nodiscard]] constexpr std::uint32_t MtpDraftTokensDefault(bool moe_block) {
  return moe_block ? kMtpMoeDraftTokensDefault : kMtpDenseDraftTokensDefault;
}

/// Whether a mixture file's own block drafts when no speculative option was
/// given: only with every matrix in Q8_0, as in the files this was measured
/// on. That also keeps out the types the draft kernels refuse (Q4_K, Q6_K,
/// ROCmFP4, ...), so such a file still loads. Another block drafts on request.
[[nodiscard]] inline bool MoeMtpDraftsByDefault(
    const models::QwenLayerWeights& block) {
  const auto q8 = [](const models::QwenTensorRef& tensor) {
    return tensor.data != nullptr && tensor.type == core::GgmlType::kQ8_0;
  };
  const bool shared = !block.ffn_gate_shexp.empty() ||
                      !block.ffn_up_shexp.empty() ||
                      !block.ffn_down_shexp.empty();
  return q8(block.nextn_eh_proj) && q8(block.attn_q) && q8(block.attn_k) &&
         q8(block.attn_v) && q8(block.attn_output) && q8(block.ffn_gate_exps) &&
         q8(block.ffn_up_exps) && q8(block.ffn_down_exps) &&
         (!shared || (q8(block.ffn_gate_shexp) && q8(block.ffn_up_shexp) &&
                      q8(block.ffn_down_shexp)));
}

/// The p-min in force: SUPERROC_MTP_PMIN when set, else `standard`.
[[nodiscard]] inline float MtpEffectivePMinOr(float standard) {
  const char* env = ::superroc::core::GetEnv("SUPERROC_MTP_PMIN");
  return env == nullptr || *env == '\0' ? standard : MtpPMinFromEnv();
}
/// The same with the default for the kind of the block.
[[nodiscard]] inline float MtpEffectivePMin(bool moe_block) {
  return MtpEffectivePMinOr(moe_block ? kMtpMoePMinDefault
                                      : kMtpDensePMinDefault);
}

/// How many tokens of a chain drafted in one go stay in front of the first one
/// the head gives less than `p_min`; all of them without a gate.
[[nodiscard]] inline std::size_t MtpConfidentPrefix(
    std::span<const float> probability, float p_min) {
  std::size_t keep = 0;
  while (keep < probability.size() &&
         !(p_min > 0.0F && probability[keep] < p_min)) {
    ++keep;
  }
  return keep;
}

// Probability of the largest logit under a softmax over all of `logits`.
// The host reference of what the draft computes on the device
// (MtpTop1ProbabilityKernel) for the p-min gate; logits that are not finite
// add nothing.
[[nodiscard]] inline float MtpTop1Probability(std::span<const float> logits) {
  bool found = false;
  float peak = 0.0F;
  for (const float value : logits) {
    if (std::isfinite(value) && (!found || value > peak)) {
      peak = value;
      found = true;
    }
  }
  if (!found) {
    return 0.0F;
  }
  double sum = 0.0;
  for (const float value : logits) {
    if (std::isfinite(value)) {
      sum += std::exp(static_cast<double>(value - peak));
    }
  }
  return static_cast<float>(1.0 / sum);
}

}  // namespace superroc::hip

#endif  // SUPERROC_MODELS_QWEN_HIP_MTP_KAT_MTP_PMIN_HPP_
