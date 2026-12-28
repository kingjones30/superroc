#ifndef SUPERROC_MODELS_QWEN_QWEN_FP4_F16_GATE_HPP_
#define SUPERROC_MODELS_QWEN_QWEN_FP4_F16_GATE_HPP_

// Which prompt route a file with FP4 tensors takes. Type-100 (kQ4_0_ROCMFP4)
// tensors on the fused-epilogue cells (ffn_up kSwiGLU; ffn_down, ssm_out,
// attn_output kResidual) used to be refused, because no file had run them. A
// 27B file with two scales in ffn_gate and ffn_up now has: 10,249 scored
// tokens, KL to the BF16 weights 0.01585 on the F16 route and 0.01600 on the
// old one, prompts of 2K and 8K tokens at 600 instead of 380 tokens/s. This
// header is the whole decision, pure and host-only, so the engine and the host
// test share it exactly. No HIP, no device.

#include <cstddef>
#include <span>

#include "src/core/gguf_reader.hpp"

namespace superroc::models::qwen {

// Values of SUPERROC_QWEN_FP4_F16_PREFILL.
constexpr int kQwenFp4F16PrefillOff = 0;    // kill switch: pre-f85008b dispatch
constexpr int kQwenFp4F16PrefillGated = 1;  // refuses type 100 on epilogues
constexpr int kQwenFp4F16PrefillForce = 2;  // F16 for every FP4 (default)

constexpr bool IsQwenFp4GateType(core::GgmlType type) noexcept {
  return type == core::GgmlType::kQ4_0_ROCMFP4 ||
         type == core::GgmlType::kQ4_0_ROCMFP4_FAST;
}

// Unset/empty/"2" -> F16 for every FP4 type; a leading '0' -> off. "1" and
// unknown values -> gated, they fail closed.
constexpr int ParseQwenFp4F16PrefillMode(const char* env) noexcept {
  if (env == nullptr || env[0] == '\0')
    return kQwenFp4F16PrefillForce;
  if (env[0] == '0')
    return kQwenFp4F16PrefillOff;
  if (env[0] == '2' && env[1] == '\0')
    return kQwenFp4F16PrefillForce;
  return kQwenFp4F16PrefillGated;
}

// One layer's checked tensors, plain GGUF type codes. Same checked set as
// UseQwen27bFp16Prefill: FFN always, mixer per layer kind.
struct QwenFp4F16LayerTypes {
  bool is_full_attention = false;
  core::GgmlType ffn_gate = core::GgmlType::kF32;
  core::GgmlType ffn_up = core::GgmlType::kF32;
  core::GgmlType ffn_down = core::GgmlType::kF32;
  core::GgmlType attn_q = core::GgmlType::kF32;
  core::GgmlType attn_k = core::GgmlType::kF32;
  core::GgmlType attn_v = core::GgmlType::kF32;
  core::GgmlType attn_output = core::GgmlType::kF32;
  core::GgmlType attn_qkv = core::GgmlType::kF32;
  core::GgmlType attn_gate = core::GgmlType::kF32;
  core::GgmlType ssm_alpha = core::GgmlType::kF32;
  core::GgmlType ssm_beta = core::GgmlType::kF32;
  core::GgmlType ssm_out = core::GgmlType::kF32;
};

enum class QwenFp4F16Route : std::uint8_t {
  kLegacy,  // exactly the pre-f85008b dispatch (half_prefill=false)
  kF16,     // the tag engine's F16 route (capability checks still apply)
};

struct QwenFp4F16Decision {
  QwenFp4F16Route route = QwenFp4F16Route::kLegacy;
  bool has_fp4 = false;
  bool refused_by_gate = false;
  const char* family = "";
  int layer = -1;
};

// The route decision. Type 101 anywhere never refuses; files with no FP4
// tensor report has_fp4=false so the caller keeps its old logic verbatim.
constexpr QwenFp4F16Decision DecideQwenFp4F16Prefill(
    int mode, std::span<const QwenFp4F16LayerTypes> layers) noexcept {
  QwenFp4F16Decision decision;
  for (const auto& layer : layers) {
    if (IsQwenFp4GateType(layer.ffn_gate) || IsQwenFp4GateType(layer.ffn_up) ||
        IsQwenFp4GateType(layer.ffn_down)) {
      decision.has_fp4 = true;
      break;
    }
    if (layer.is_full_attention) {
      if (IsQwenFp4GateType(layer.attn_q) || IsQwenFp4GateType(layer.attn_k) ||
          IsQwenFp4GateType(layer.attn_v) ||
          IsQwenFp4GateType(layer.attn_output)) {
        decision.has_fp4 = true;
        break;
      }
    } else if (IsQwenFp4GateType(layer.attn_qkv) ||
               IsQwenFp4GateType(layer.attn_gate) ||
               IsQwenFp4GateType(layer.ssm_alpha) ||
               IsQwenFp4GateType(layer.ssm_beta) ||
               IsQwenFp4GateType(layer.ssm_out)) {
      decision.has_fp4 = true;
      break;
    }
  }
  if (!decision.has_fp4 || mode == kQwenFp4F16PrefillOff)
    return decision;
  if (mode == kQwenFp4F16PrefillForce) {
    decision.route = QwenFp4F16Route::kF16;
    return decision;
  }
  // Gated (mode 1, and any unknown mode): type 100 on a fused-epilogue cell
  // refuses the F16 route. Scan order is layer-ascending, ffn_up, ffn_down,
  // then the layer kind's output projection; the first hit names the log line.
  // Plain-store cells (kStore: ffn_gate, attn_q/k/v, attn_qkv, attn_gate,
  // ssm_alpha/beta) never refuse, whatever their type.
  for (std::size_t i = 0; i < layers.size(); ++i) {
    const auto& layer = layers[i];
    const char* hit = nullptr;
    if (layer.ffn_up == core::GgmlType::kQ4_0_ROCMFP4) {
      hit = "ffn_up";
    } else if (layer.ffn_down == core::GgmlType::kQ4_0_ROCMFP4) {
      hit = "ffn_down";
    } else if (layer.is_full_attention) {
      if (layer.attn_output == core::GgmlType::kQ4_0_ROCMFP4)
        hit = "attn_output";
    } else if (layer.ssm_out == core::GgmlType::kQ4_0_ROCMFP4) {
      hit = "ssm_out";
    }
    if (hit != nullptr) {
      decision.refused_by_gate = true;
      decision.family = hit;
      decision.layer = static_cast<int>(i);
      return decision;
    }
  }
  decision.route = QwenFp4F16Route::kF16;
  return decision;
}

// The routed experts of a mixture-of-experts layer take the F16 prompt route
// (SUPERROC_MOE_F16_EXPERTS=1) only when gate, up and down share one packed
// 4-bit type. Any other file keeps the grouped route, switch or no switch.
constexpr bool QwenMoeExpertsFitF16(core::GgmlType gate, core::GgmlType up,
                                    core::GgmlType down) noexcept {
  return IsQwenFp4GateType(gate) && gate == up && gate == down;
}

// The shapes that route has kernels for; experts of another shape, such as
// Flint's twelve a token, stay on the grouped route.
constexpr bool QwenMoeShapeFitsF16(int hidden, int n_ff, int n_expert,
                                   int n_used) noexcept {
  return hidden % 64 == 0 && n_ff % 64 == 0 && n_expert <= 1024 &&
         n_used >= 1 && n_used <= 8;
}

}  // namespace superroc::models::qwen

#endif  // SUPERROC_MODELS_QWEN_QWEN_FP4_F16_GATE_HPP_
