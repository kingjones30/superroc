// Flint decode step: one-token forward over GQA + sigmoid MoE + ungated shexp.
#ifndef SUPERROC_MODELS_FLINT_HIP_FLINT_DECODE_HPP_
#define SUPERROC_MODELS_FLINT_HIP_FLINT_DECODE_HPP_

#include <cstddef>
#include <cstdint>

#include "src/models/qwen/tokenizer.hpp"

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>

namespace superroc::models {
struct QwenModelWeights;
namespace qwen::vision {
class DeviceInput;
}
}  // namespace superroc::models

namespace superroc::hip {

class QwenGpuArena;

/// Flint: one decode step. Throws before any kernel if an index is illegal.
/// Graph-capture-safe when split-K attention is on: the caller stages
/// {token_id, pos} in the decode scratch first and every position read in
/// the step comes from that device buffer.
void ExecuteFlintDecodeStep(QwenGpuArena& arena,
                            const models::QwenModelWeights& weights,
                            tokenization::TokenId token_id, std::uint32_t pos,
                            bool compute_logits,
                            models::qwen::vision::DeviceInput* image_input);

/// Flint: build the F16 router side copy in the arena (d_flint_router_f16)
/// from the F32 ffn_gate_inp weights, on the arena stream, before any step
/// or graph capture. No-op unless the config is flint, every MoE layer's
/// router is F32, and SUPERROC_FLINT_ROUTER_F16 is not "0".
void PrepareFlintRouterF16(QwenGpuArena& arena,
                           const models::QwenModelWeights& weights);

}  // namespace superroc::hip

#endif  // defined(ENGINE_ENABLE_HIP)

#endif  // SUPERROC_MODELS_FLINT_HIP_FLINT_DECODE_HPP_
