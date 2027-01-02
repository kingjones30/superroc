// Flint decode step: embedding, per-layer RMSNorm, GQA attention with fp32 KV
// and learned sinks, residual, dense SwiGLU or ungated shexp + sigmoid-routed
// FP4 MoE, residual; optional untied-head logits + argmax.
#if defined(ENGINE_ENABLE_HIP)
#include "src/models/flint/hip/flint_decode.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#include "src/core/hip/direct_step.hpp"
#include "src/core/hip/hip_utils.hpp"
#include "src/core/rocm_fp4/superroc_fp4_gemv_q8.hpp"
#include "src/core/rocm_fp4/superroc_fp4_quant.hpp"
#include "src/models/flint/hip/flint_attention.hpp"
#include "src/models/flint/hip/flint_fp5.hpp"
#include "src/models/glimmer/hip/glimmer_decode.hpp"
#include "src/models/lfm2/hip/lfm2_kernels.hpp"
#include "src/models/llama/hip/llama_rope.hpp"
#include "src/models/qwen/hip/executor.hpp"
#include "src/models/qwen/hip/fp4_launch.hpp"
#include "src/models/qwen/hip/ops/gemm.hpp"
#include "src/models/qwen/hip/ops/norm_residual.hpp"
#include "src/models/qwen/hip/ops/step_fuse.hpp"
#include "src/models/qwen/hip/ops/swiglu.hpp"
#include "src/models/qwen/hip/ops/token.hpp"
#include "src/models/qwen/vision/device_input.hpp"

namespace superroc::hip {
namespace {

void Require(const Lfm2LaunchStatus& status) {
  if (!status.ok) {
    throw std::runtime_error(status.error != nullptr ? status.error
                                                     : "flint launch failed");
  }
}

void Require(const GlimmerLaunchStatus& status) {
  if (!status.ok) {
    throw std::runtime_error(status.error != nullptr ? status.error
                                                     : "glimmer launch failed");
  }
}

void Require(const FlintLaunchStatus& status) {
  if (!status.ok) {
    throw std::runtime_error(status.error != nullptr ? status.error
                                                     : "flint launch failed");
  }
}

// One-row projection of an attention matrix; ROCmFP5 takes its own launch.
void LaunchFlintAttnGemv(const models::QwenTensorRef& weight, const float* x,
                         float* y, std::size_t m, std::size_t k,
                         hipStream_t stream, const char* role) {
  if (IsFlintFp5(weight.type)) {
    FlintFp5Rows(weight.data, x, y, 1, m, k, stream, role);
    return;
  }
  LaunchGEMV(weight.data, weight.type, x, y, m, k, stream);
}

}  // namespace

void PrepareFlintRouterF16(QwenGpuArena& arena,
                           const models::QwenModelWeights& weights) {
  const auto& config = weights.config;
  if (!config.flint || !FlintRouterF16Enabled() ||
      arena.d_flint_router_f16 != nullptr) {
    return;
  }
  const std::size_t hidden = config.hidden_size;
  const std::size_t n_expert = config.expert_count;
  if (hidden == 0 || hidden % 8U != 0 || n_expert == 0 ||
      config.num_layers == 0 ||
      weights.layers.size() < config.num_layers) {
    return;
  }
  bool any_moe = false;
  for (std::uint32_t l = 0; l < config.num_layers; ++l) {
    const auto& layer = weights.layers[l];
    if (!layer.is_moe) {
      continue;
    }
    any_moe = true;
    if (layer.ffn_gate_inp.data == nullptr ||
        layer.ffn_gate_inp.type != core::GgmlType::kF32) {
      return;
    }
  }
  if (!any_moe) {
    return;
  }
  const std::size_t layer_elems = n_expert * hidden;
  HIP_CHECK(hipMalloc(&arena.d_flint_router_f16,
                      static_cast<std::size_t>(config.num_layers) *
                          layer_elems * 2U));
  for (std::uint32_t l = 0; l < config.num_layers; ++l) {
    const auto& layer = weights.layers[l];
    if (!layer.is_moe) {
      continue;
    }
    Require(LaunchF32ToF16Copy(
        static_cast<const float*>(layer.ffn_gate_inp.data),
        static_cast<char*>(arena.d_flint_router_f16) +
            static_cast<std::size_t>(l) * layer_elems * 2U,
        layer_elems, arena.stream));
  }
}

void ExecuteFlintDecodeStep(QwenGpuArena& arena,
                            const models::QwenModelWeights& weights,
                            tokenization::TokenId token_id, std::uint32_t pos,
                            bool compute_logits,
                            models::qwen::vision::DeviceInput* image_input) {
  if (image_input != nullptr && image_input->Bytes() != 0) {
    throw std::runtime_error("flint vision is not supported");
  }
  const auto& config = weights.config;
  if (!config.flint) {
    throw std::runtime_error("flint decode called for a non-flint config");
  }
  if (arena.d_kv_cache == nullptr) {
    throw std::runtime_error("flint requires the fp32 KV cache");
  }
  if (pos >= arena.GetMaxContext()) {
    throw std::runtime_error("flint token position exceeds the GPU context");
  }
  const DirectStep step(arena.stream);

  auto scratch = arena.GetScratchView();
  const std::size_t hidden = config.hidden_size;
  const std::size_t attn =
      static_cast<std::size_t>(config.num_attention_heads) * config.head_dim;
  const std::size_t kv = static_cast<std::size_t>(config.num_key_value_heads) *
                         config.head_dim;
  const std::size_t intermediate = config.intermediate_size;
  const std::size_t shexp_ff = config.expert_shared_feed_forward_length;
  if (scratch.decode.hidden.size() < hidden ||
      scratch.decode.normed.size() < hidden ||
      scratch.attention.q.size() < attn || scratch.attention.k.size() < kv ||
      scratch.attention.v.size() < kv ||
      scratch.ssm.out.size() < std::max(hidden, attn) ||
      scratch.attention.output.size() < hidden ||
      scratch.ffn.activation.size() < std::max(intermediate, shexp_ff) ||
      scratch.ffn.out.size() < hidden ||
      scratch.decode.prompt_tokens.size() < 2) {
    throw std::runtime_error("flint decode scratch is short");
  }

  // The caller has already staged {token_id, pos} in
  // scratch.decode.prompt_tokens on this stream (ForwardToken copies before
  // dispatch; ForwardFlintPromptChunk copies per token). Keeping the copy
  // out of the step makes the step HIP-graph-capturable: every position
  // read below comes from that device buffer. `token_id`/`pos` remain for
  // the host audits above.
  (void)token_id;

  LaunchEmbeddingLookup(weights.token_embd.data, weights.token_embd.type,
                        scratch.decode.prompt_tokens.data(),
                        scratch.decode.hidden.data(), hidden, arena.stream);

  const float eps = config.norm_eps_pre;
  const std::uint32_t heads = config.num_attention_heads;
  const std::uint32_t kv_heads = config.num_key_value_heads;
  const std::uint32_t head_dim = config.head_dim;
  const std::uint32_t rotary_dim = config.rotary_dim;
  const float rope_theta = config.rope_theta;
  const std::uint32_t n_expert = config.expert_count;
  const std::uint32_t n_used = config.expert_used_count;
  const std::uint32_t expert_ff = config.expert_feed_forward_length;
  if (config.num_layers != 0) {
    LaunchRMSNorm(scratch.decode.hidden.data(),
                  static_cast<const float*>(weights.layers[0].attn_norm.data),
                  scratch.decode.normed.data(), hidden, eps, arena.stream);
  }
  // SUPERROC_FLINT_FUSE_QUANT: reserve the expert FFN input Q8_1 slot once per
  // step. The post-attention residual-add + RMSNorm then also writes Q8_1 of
  // its output there, and the routed expert reuses it (no separate act-quant
  // launch). The map is a pure lookup after the load-time warmup; a failed
  // reserve drops the whole fusion for this step (the unfused path is intact).
  int8_t* ffn_x_qs = nullptr;
  float* ffn_x_ds = nullptr;
  const bool fuse_quant =
      FlintFuseQuantEnabled() &&
      superroc_fp4_ffn_x_map(static_cast<int>(hidden), arena.stream, &ffn_x_qs,
                             &ffn_x_ds) == SUPERROC_FP4_OK &&
      ffn_x_qs != nullptr && ffn_x_ds != nullptr;
  for (std::uint32_t l = 0; l < config.num_layers; ++l) {
    const auto& layer = weights.layers[l];
    if (config.cohere2moe) {
      // Parallel block: attention and FFN both read the one normed input;
      // the layer output is hidden + attention + FFN. RoPE runs in every
      // layer; the window applies on the windowed layers only. No q/k
      // norm, no sinks, no gate, no shared expert, no router bias.
      LaunchGEMV(layer.attn_q.data, layer.attn_q.type,
                 scratch.decode.normed.data(), scratch.attention.q.data(),
                 attn, hidden, arena.stream);
      LaunchGEMV(layer.attn_k.data, layer.attn_k.type,
                 scratch.decode.normed.data(), scratch.attention.k.data(),
                 kv, hidden, arena.stream);
      LaunchGEMV(layer.attn_v.data, layer.attn_v.type,
                 scratch.decode.normed.data(), scratch.attention.v.data(),
                 kv, hidden, arena.stream);
      const std::uint32_t* d_pos_n = scratch.decode.prompt_tokens.data() + 1;
      if (config.LayerUsesRope(l)) {
        LaunchRoPENorm(scratch.attention.q.data(),
                       scratch.attention.k.data(), heads, kv_heads, head_dim,
                       rotary_dim, d_pos_n, rope_theta, arena.stream);
      }
      // Flint mirrored ring: a ringed window layer stores at its slot (the
      // device word staged beside d_pos) with its own base pointers.
      const auto cache =
          arena.FlintRingCache(l, d_pos_n, arena.d_flint_ring_slot);
      Require(LaunchFlintWriteKvDevPos(
          scratch.attention.k.data(), scratch.attention.v.data(), cache.k,
          cache.v, cache.layer, cache.pos, cache.max_context, kv_heads,
          head_dim, arena.stream, cache.ring_rows));
      const bool kv16_n = (FlintKv16DecodeEnabled() ||
                           Cohere2MoeKvF16Enabled()) &&
                          arena.d_glimmer_kv_f16 != nullptr;
      const bool kv8_n = FlintKv8DecodeEnabled() &&
                         arena.d_flint_kv8_values != nullptr &&
                         arena.d_flint_kv8_scales != nullptr;
      if (kv16_n || kv8_n) {
        Require(LaunchFlintWriteKvF16DevPos(
            scratch.attention.k.data(), scratch.attention.v.data(), cache.f16,
            cache.layer, cache.pos, cache.max_context, kv_heads, head_dim,
            cache.plane, arena.stream, cache.ring_rows));
      }
      if (kv8_n) {
        Require(LaunchFlintWriteKvI8DevPos(
            scratch.attention.k.data(), scratch.attention.v.data(), cache.i8,
            cache.scales, cache.layer, cache.pos, cache.max_context, kv_heads,
            head_dim, cache.plane, cache.scale_plane, arena.stream,
            cache.ring_rows));
      }
      const std::uint32_t window_n = config.LayerSwaWindow(l);
      const std::uint32_t n_splits_n = window_n == 0U
                                           ? FlintSplitsFullForPos(pos)
                                           : FlintSplitsSwaForPos(pos);
      if (kv8_n) {
        const void* k_i8 = cache.i8;
        const void* v_i8 =
            static_cast<const std::int8_t*>(k_i8) + cache.plane;
        const float* k_sc = cache.scales;
        const float* v_sc = k_sc + cache.scale_plane;
        Require(LaunchFlintDecodeAttentionI8(
            scratch.attention.q.data(), k_i8, k_sc, v_i8, v_sc,
            scratch.ssm.out.data(), cache.layer, cache.pos, window_n,
            cache.max_context, heads, kv_heads, head_dim, n_splits_n,
            arena.d_lfm2_attn_partial, nullptr, arena.stream));
      } else if (kv16_n) {
        const void* k_f16 = cache.f16;
        const void* v_f16 =
            static_cast<const std::uint16_t*>(k_f16) + cache.plane;
        Require(LaunchFlintDecodeAttentionF16(
            scratch.attention.q.data(), k_f16, v_f16,
            scratch.ssm.out.data(), cache.layer, cache.pos, window_n,
            cache.max_context, heads, kv_heads, head_dim, n_splits_n,
            arena.d_lfm2_attn_partial, nullptr, arena.stream));
      } else {
        Require(LaunchFlintDecodeAttention(
            scratch.attention.q.data(), cache.k, cache.v,
            scratch.ssm.out.data(), cache.layer, cache.pos, window_n,
            cache.max_context, heads, kv_heads, head_dim, n_splits_n,
            arena.d_lfm2_attn_partial, nullptr, arena.stream));
      }
      LaunchGEMV(layer.attn_output.data, layer.attn_output.type,
                 scratch.ssm.out.data(), scratch.attention.output.data(),
                 hidden, attn, arena.stream);
      if (!layer.is_moe) {
        LaunchFusedSwiGLUGEMV(layer.ffn_gate.data, layer.ffn_gate.type,
                              layer.ffn_up.data, layer.ffn_up.type,
                              scratch.decode.normed.data(),
                              scratch.ffn.activation.data(), intermediate,
                              hidden, arena.stream);
        LaunchGEMV(layer.ffn_down.data, layer.ffn_down.type,
                   scratch.ffn.activation.data(), scratch.ffn.out.data(),
                   hidden, intermediate, arena.stream);
      } else {
        const void* gate_f16_n =
            arena.d_flint_router_f16 != nullptr
                ? static_cast<const void*>(
                      static_cast<const char*>(arena.d_flint_router_f16) +
                      static_cast<std::size_t>(l) * n_expert * hidden * 2U)
                : nullptr;
        if (gate_f16_n == nullptr) {
          throw std::runtime_error(
              "cohere2moe decode requires the F16 router copy");
        }
        Require(LaunchCohere2MoeRouterF16(
            scratch.decode.normed.data(), gate_f16_n,
            static_cast<std::uint32_t>(hidden), n_expert, n_used,
            arena.d_moe_logits, arena.d_moe_ids, arena.d_moe_weights,
            arena.stream));
        const bool fp4_separate =
            !layer.ffn_gate_exps.empty() &&
            IsRocmFp4(layer.ffn_gate_exps.type) &&
            IsRocmFp4(layer.ffn_up_exps.type) &&
            IsRocmFp4(layer.ffn_down_exps.type) &&
            layer.ffn_gate_exps.type == layer.ffn_up_exps.type &&
            layer.ffn_gate_exps.type == layer.ffn_down_exps.type;
        if (fp4_separate) {
          const int rc = superroc_fp4_expert_ffn_dev(
              static_cast<int>(layer.ffn_gate_exps.type),
              layer.ffn_gate_exps.data, layer.ffn_up_exps.data,
              layer.ffn_down_exps.data, scratch.decode.normed.data(),
              arena.d_moe_ids, arena.d_moe_weights,
              static_cast<int>(n_used), static_cast<int>(n_expert),
              static_cast<int>(hidden), static_cast<int>(expert_ff), 0.0F,
              scratch.ffn.out.data(), arena.stream);
          if (rc != SUPERROC_FP4_OK) {
            throw std::runtime_error("cohere2moe decode experts failed");
          }
        } else {
          std::vector<std::int32_t> h_ids(n_used);
          std::vector<float> h_weights(n_used);
          HIP_CHECK(hipMemcpyAsync(h_ids.data(), arena.d_moe_ids,
                                   n_used * sizeof(std::int32_t),
                                   hipMemcpyDeviceToHost, arena.stream));
          HIP_CHECK(hipMemcpyAsync(h_weights.data(), arena.d_moe_weights,
                                   n_used * sizeof(float),
                                   hipMemcpyDeviceToHost, arena.stream));
          HIP_CHECK(hipStreamSynchronize(arena.stream));
          HIP_CHECK(hipMemsetAsync(scratch.ffn.out.data(), 0,
                                   hidden * sizeof(float), arena.stream));
          const std::size_t gate_row_bytes =
              superroc::quant::EncodedSizeBytes(layer.ffn_gate_exps.empty()
                                                    ? layer.ffn_gate_up_exps.type
                                                    : layer.ffn_gate_exps.type,
                                                hidden);
          (void)gate_row_bytes;
          for (std::uint32_t j = 0; j < n_used; ++j) {
            const std::int32_t expert = h_ids[j];
            if (expert < 0 || static_cast<std::uint32_t>(expert) >= n_expert) {
              throw std::runtime_error("cohere2moe router id out of range");
            }
            const std::size_t e = static_cast<std::size_t>(expert);
            const void* gate_ptr = nullptr;
            const void* up_ptr = nullptr;
            core::GgmlType gate_type = layer.ffn_gate_exps.type;
            core::GgmlType up_type = layer.ffn_up_exps.type;
            if (!layer.ffn_gate_exps.empty()) {
              const std::size_t expert_bytes =
                  superroc::quant::EncodedSizeBytes(
                      layer.ffn_gate_exps.type,
                      static_cast<std::size_t>(hidden) * expert_ff);
              gate_ptr = static_cast<const std::uint8_t*>(
                             layer.ffn_gate_exps.data) +
                         e * expert_bytes;
              up_ptr = static_cast<const std::uint8_t*>(
                           layer.ffn_up_exps.data) +
                       e * expert_bytes;
            } else {
              const std::size_t half_bytes =
                  superroc::quant::EncodedSizeBytes(
                      layer.ffn_gate_up_exps.type,
                      static_cast<std::size_t>(hidden) * expert_ff);
              const std::size_t expert_bytes = half_bytes * 2U;
              const auto* base = static_cast<const std::uint8_t*>(
                  layer.ffn_gate_up_exps.data);
              gate_ptr = base + e * expert_bytes;
              up_ptr = base + e * expert_bytes + half_bytes;
              gate_type = layer.ffn_gate_up_exps.type;
              up_type = layer.ffn_gate_up_exps.type;
            }
            const std::size_t down_bytes = superroc::quant::EncodedSizeBytes(
                layer.ffn_down_exps.type,
                static_cast<std::size_t>(expert_ff) * hidden);
            const void* down_ptr =
                static_cast<const std::uint8_t*>(layer.ffn_down_exps.data) +
                e * down_bytes;
            LaunchFusedSwiGLUGEMV(gate_ptr, gate_type, up_ptr, up_type,
                                  scratch.decode.normed.data(),
                                  scratch.ffn.activation.data(), expert_ff,
                                  hidden, arena.stream);
            LaunchGEMV(down_ptr, layer.ffn_down_exps.type,
                       scratch.ffn.activation.data(), scratch.ssm.out.data(),
                       hidden, expert_ff, arena.stream);
            Require(LaunchScaleInPlace(scratch.ssm.out.data(), h_weights[j],
                                       hidden, arena.stream));
            LaunchResidualAdd(scratch.ffn.out.data(),
                              scratch.ssm.out.data(), scratch.ffn.out.data(),
                              hidden, arena.stream);
          }
        }
      }
      const float* next_norm_n =
          l + 1U < config.num_layers
              ? static_cast<const float*>(
                    weights.layers[l + 1U].attn_norm.data)
              : (compute_logits
                     ? static_cast<const float*>(weights.output_norm.data)
                     : nullptr);
      if (next_norm_n != nullptr) {
        Require(LaunchLfm2Add2RMSNorm(
            scratch.decode.hidden.data(), scratch.ffn.out.data(),
            scratch.attention.output.data(), next_norm_n,
            scratch.decode.normed.data(),
            static_cast<std::uint32_t>(hidden), eps, arena.stream));
      } else {
        LaunchResidualAdd(scratch.decode.hidden.data(),
                          scratch.attention.output.data(),
                          scratch.decode.hidden.data(), hidden, arena.stream);
        LaunchResidualAdd(scratch.decode.hidden.data(),
                          scratch.ffn.out.data(), scratch.decode.hidden.data(),
                          hidden, arena.stream);
      }
      if (const auto tap = arena.GetTargetLayerCaptureIndex(l);
          tap.has_value()) {
        if (hipMemcpyAsync(arena.d_target_layer_features + (*tap * hidden),
                           scratch.decode.hidden.data(),
                           hidden * sizeof(float), hipMemcpyDeviceToDevice,
                           arena.stream) != hipSuccess) {
          throw std::runtime_error("cohere2moe target-layer tap copy failed");
        }
      }
      continue;
    }
    const GemvPart qkv_parts[] = {
        {layer.attn_q.data, layer.attn_q.type, scratch.attention.q.data(),
         attn},
        {layer.attn_k.data, layer.attn_k.type, scratch.attention.k.data(), kv},
        {layer.attn_v.data, layer.attn_v.type, scratch.attention.v.data(),
         kv}};
    // Q8_0 q, k and v read the same normed vector: one launch, same outputs.
    const void* const qkv_a[3] = {layer.attn_q.data, layer.attn_k.data,
                                  layer.attn_v.data};
    const core::GgmlType qkv_t[3] = {layer.attn_q.type, layer.attn_k.type,
                                     layer.attn_v.type};
    float* const qkv_y[3] = {scratch.attention.q.data(),
                             scratch.attention.k.data(),
                             scratch.attention.v.data()};
    const std::size_t qkv_m[3] = {attn, kv, kv};
    // SUPERROC_FLINT_QKV_HEADS: q/k/v, the q/k norm, the rope and the cache
    // writes in one launch; a refused launch falls back to the two below.
    // A ringed window layer stores at its slot with its own base pointers.
    const std::uint32_t* d_pos_heads = scratch.decode.prompt_tokens.data() + 1;
    const auto cache_heads =
        arena.FlintRingCache(l, d_pos_heads, arena.d_flint_ring_slot);
    const std::uint32_t* d_slot_heads =
        cache_heads.ring_rows != 0U ? arena.d_flint_ring_slot : nullptr;
    void* kv_f16_heads =
        ((FlintKv16DecodeEnabled() && arena.d_glimmer_kv_f16 != nullptr) ||
         (FlintKv8DecodeEnabled() && arena.d_flint_kv8_values != nullptr &&
          arena.d_flint_kv8_scales != nullptr))
            ? cache_heads.f16
            : nullptr;
    const bool qkv_heads =
        FlintQkvHeadsEnabled() && FlintQkvOneEnabled() &&
        FlintFuseQkRopeEnabled() && !config.minicpm5 &&
        qkv_t[0] == core::GgmlType::kQ8_0 &&
        qkv_t[1] == core::GgmlType::kQ8_0 &&
        qkv_t[2] == core::GgmlType::kQ8_0 &&
        LaunchFlintQkvHeads(
            qkv_a, scratch.decode.normed.data(), hidden, qkv_y[0], qkv_y[1],
            qkv_y[2], static_cast<const float*>(layer.attn_q_norm.data),
            static_cast<const float*>(layer.attn_k_norm.data), cache_heads.k,
            cache_heads.v, kv_f16_heads, cache_heads.layer, d_pos_heads, 1U,
            config.LayerUsesRope(l), cache_heads.max_context, heads, kv_heads,
            head_dim, rotary_dim, rope_theta, eps, cache_heads.plane,
            arena.stream, d_slot_heads, cache_heads.ring_rows)
            .ok ||
        // The same launch with q, k and v in ROCmFP5 blocks.
        (IsFlintFp5(qkv_t[0]) && IsFlintFp5(qkv_t[1]) &&
         IsFlintFp5(qkv_t[2]) && FlintQkvHeadsEnabled() &&
         FlintQkvOneEnabled() && FlintFuseQkRopeEnabled() &&
         !config.minicpm5 &&
         LaunchFlintQkvHeadsFp5(
             qkv_a, scratch.decode.normed.data(), hidden, qkv_y[0], qkv_y[1],
             qkv_y[2], static_cast<const float*>(layer.attn_q_norm.data),
             static_cast<const float*>(layer.attn_k_norm.data), cache_heads.k,
             cache_heads.v, kv_f16_heads, cache_heads.layer, d_pos_heads, 1U,
             config.LayerUsesRope(l), cache_heads.max_context, heads, kv_heads,
             head_dim, rotary_dim, rope_theta, eps, cache_heads.plane,
             arena.stream, d_slot_heads, cache_heads.ring_rows)
             .ok);
    const bool qkv_list =
        !qkv_heads &&
        LaunchGemvParts(qkv_parts, scratch.decode.normed.data(), hidden,
                        SUPERROC_FP4_Q8_SLOT_ATTN_NORM, arena.stream);
    const bool shared_qkv =
        !qkv_heads && !qkv_list && IsRocmFp4(layer.attn_q.type) &&
        IsRocmFp4(layer.attn_k.type) && IsRocmFp4(layer.attn_v.type) &&
        RocmFp4ShapeOk(attn, hidden) &&
        RocmFp4ShapeOk(kv, hidden) &&
        PrepareRocmFp4Act(scratch.decode.normed.data(), hidden,
                          SUPERROC_FP4_Q8_SLOT_ATTN_NORM, arena.stream);
    const bool qkv_one =
        qkv_heads || qkv_list ||
        (!shared_qkv && FlintQkvOneEnabled() &&
         TryLaunchQ8_0Gemv3(qkv_a, qkv_t, qkv_y, qkv_m,
                            scratch.decode.normed.data(), hidden,
                            arena.stream));
    if (!qkv_one &&
        (!shared_qkv ||
         !TryLaunchRocmFp4GemvSlot(layer.attn_q.type, layer.attn_q.data,
                                   SUPERROC_FP4_Q8_SLOT_ATTN_NORM,
                                   scratch.attention.q.data(), attn, hidden,
                                   arena.stream))) {
      LaunchFlintAttnGemv(layer.attn_q, scratch.decode.normed.data(),
                          scratch.attention.q.data(), attn, hidden,
                          arena.stream, "attn_q");
    }
    if (!qkv_one &&
        (!shared_qkv ||
         !TryLaunchRocmFp4GemvSlot(layer.attn_k.type, layer.attn_k.data,
                                   SUPERROC_FP4_Q8_SLOT_ATTN_NORM,
                                   scratch.attention.k.data(), kv, hidden,
                                   arena.stream))) {
      LaunchFlintAttnGemv(layer.attn_k, scratch.decode.normed.data(),
                          scratch.attention.k.data(), kv, hidden,
                          arena.stream, "attn_k");
    }
    if (!qkv_one &&
        (!shared_qkv ||
         !TryLaunchRocmFp4GemvSlot(layer.attn_v.type, layer.attn_v.data,
                                   SUPERROC_FP4_Q8_SLOT_ATTN_NORM,
                                   scratch.attention.v.data(), kv, hidden,
                                   arena.stream))) {
      LaunchFlintAttnGemv(layer.attn_v, scratch.decode.normed.data(),
                          scratch.attention.v.data(), kv, hidden,
                          arena.stream, "attn_v");
    }
    if (config.minicpm5) {
      if (scratch.ssm.gate.size() < attn) {
        throw std::runtime_error("flint decode scratch is short");
      }
      LaunchGEMV(layer.attn_gate.data, layer.attn_gate.type,
                 scratch.decode.normed.data(), scratch.ssm.gate.data(), attn,
                 hidden, arena.stream);
    }
    const std::uint32_t* d_pos = scratch.decode.prompt_tokens.data() + 1;
    const auto cache = arena.FlintRingCache(l, d_pos, arena.d_flint_ring_slot);
    const std::uint32_t* d_slot =
        cache.ring_rows != 0U ? arena.d_flint_ring_slot : nullptr;
    const bool kv16 = FlintKv16DecodeEnabled() &&
                      arena.d_glimmer_kv_f16 != nullptr;
    // K2 int8 takes precedence over KV16 for the reader; writes keep the F16
    // plane fresh too so prefill WMMA (which reads it) stays valid.
    const bool kv8 = FlintKv8DecodeEnabled() &&
                     arena.d_flint_kv8_values != nullptr &&
                     arena.d_flint_kv8_scales != nullptr;
    const bool use_rope = config.LayerUsesRope(l);
    if (qkv_heads) {
      // Ran in the projections' launch.
    } else if (FlintFuseQkRopeEnabled() && !config.minicpm5) {
      // One launch replaces q norm + k norm + rope + fp32 KV write + F16 KV
      // write. Same per-head reduction, rope math and writes; kv_f16 is null
      // exactly when the unfused path would skip the F16 write.
      void* kv_f16 = (kv16 || kv8) ? cache.f16 : nullptr;
      Require(LaunchFlintFusedQkRope(
          scratch.attention.q.data(), scratch.attention.k.data(),
          scratch.attention.v.data(),
          static_cast<const float*>(layer.attn_q_norm.data),
          static_cast<const float*>(layer.attn_k_norm.data), cache.k,
          cache.v, kv_f16, cache.layer, d_pos, use_rope ? 1U : 0U,
          cache.max_context, heads, kv_heads, head_dim, rotary_dim, rope_theta,
          eps, cache.plane, arena.stream, d_slot, cache.ring_rows));
    } else {
      if (!config.minicpm5) {
        LaunchPerHeadRMSNorm(scratch.attention.q.data(),
                             static_cast<const float*>(layer.attn_q_norm.data),
                             scratch.attention.q.data(), heads, head_dim, eps,
                             arena.stream);
        LaunchPerHeadRMSNorm(scratch.attention.k.data(),
                             static_cast<const float*>(layer.attn_k_norm.data),
                             scratch.attention.k.data(), kv_heads, head_dim,
                             eps, arena.stream);
      }
      if (use_rope) {
        LaunchRoPE(scratch.attention.q.data(), scratch.attention.k.data(),
                   heads, kv_heads, head_dim, rotary_dim, d_pos, rope_theta,
                   arena.stream, nullptr);
      }
      Require(LaunchFlintWriteKvDevPos(
          scratch.attention.k.data(), scratch.attention.v.data(), cache.k,
          cache.v, cache.layer, cache.pos, cache.max_context, kv_heads,
          head_dim, arena.stream, cache.ring_rows));
      if (kv16 || kv8) {
        Require(LaunchFlintWriteKvF16DevPos(
            scratch.attention.k.data(), scratch.attention.v.data(), cache.f16,
            cache.layer, cache.pos, cache.max_context, kv_heads, head_dim,
            cache.plane, arena.stream, cache.ring_rows));
      }
    }
    if (kv8) {
      Require(LaunchFlintWriteKvI8DevPos(
          scratch.attention.k.data(), scratch.attention.v.data(), cache.i8,
          cache.scales, cache.layer, cache.pos, cache.max_context, kv_heads,
          head_dim, cache.plane, cache.scale_plane, arena.stream,
          cache.ring_rows));
    }
    if (FlintSplitKEnabled()) {
      // Split counts settable (unset = 32 / 16). AUTO picks the
      // full-layer count from the host pos (window keeps 16); the partial
      // buffer (arena.cpp, 128) already covers the 128 max.
      const std::uint32_t n_splits = config.LayerSwaWindow(l) == 0U
                                         ? FlintSplitsFullForPos(pos)
                                         : FlintSplitsSwaForPos(pos);
      if (kv8) {
        const void* k_i8 = cache.i8;
        const void* v_i8 =
            static_cast<const std::int8_t*>(k_i8) + cache.plane;
        const float* k_sc = cache.scales;
        const float* v_sc = k_sc + cache.scale_plane;
        Require(LaunchFlintDecodeAttentionI8(
            scratch.attention.q.data(), k_i8, k_sc, v_i8, v_sc,
            scratch.ssm.out.data(), cache.layer, cache.pos,
            config.LayerSwaWindow(l), cache.max_context, heads, kv_heads,
            head_dim, n_splits, arena.d_lfm2_attn_partial,
            config.minicpm5
                ? nullptr
                : static_cast<const float*>(layer.attn_sinks.data),
            arena.stream));
      } else if (kv16) {
        const void* k_f16 = cache.f16;
        const void* v_f16 =
            static_cast<const std::uint16_t*>(k_f16) + cache.plane;
        Require(LaunchFlintDecodeAttentionF16(
            scratch.attention.q.data(), k_f16, v_f16,
            scratch.ssm.out.data(), cache.layer, cache.pos,
            config.LayerSwaWindow(l), cache.max_context, heads, kv_heads,
            head_dim, n_splits, arena.d_lfm2_attn_partial,
            config.minicpm5
                ? nullptr
                : static_cast<const float*>(layer.attn_sinks.data),
            arena.stream));
      } else {
        Require(LaunchFlintDecodeAttention(
            scratch.attention.q.data(), cache.k, cache.v,
            scratch.ssm.out.data(), cache.layer, cache.pos,
            config.LayerSwaWindow(l), cache.max_context, heads, kv_heads,
            head_dim, n_splits, arena.d_lfm2_attn_partial,
            config.minicpm5
                ? nullptr
                : static_cast<const float*>(layer.attn_sinks.data),
            arena.stream));
      }
    } else {
      Require(LaunchGlimmerWindowAttention(
          scratch.attention.q.data(), nullptr, cache.k, cache.v,
          scratch.ssm.out.data(), cache.layer,
          arena.FlintRingHostPos(l, pos), config.LayerSwaWindow(l),
          cache.max_context, heads, kv_heads, head_dim, attn, 0, cache.plane,
          scratch.ssm.out.size(), arena.stream,
          config.minicpm5
              ? nullptr
              : static_cast<const float*>(layer.attn_sinks.data)));
    }
    if (config.minicpm5) {
      Require(LaunchSigmoidMulInPlace(scratch.ssm.out.data(),
                                      scratch.ssm.gate.data(), attn,
                                      arena.stream));
    }
    // SUPERROC_FLINT_OPROJ_NORM: projection + add/norm/Q8_1 in one launch.
    const bool oproj_norm_want =
        layer.is_moe && fuse_quant && FlintOprojNormEnabled() &&
        layer.attn_output.type == core::GgmlType::kQ8_0 &&
        hidden % 32U == 0U && attn % 32U == 0U;
    // A refused launch (host audit, nothing queued) falls back to the two.
    const bool oproj_norm =
        oproj_norm_want &&
        LaunchFlintOprojNormQ8(
            layer.attn_output.data, scratch.ssm.out.data(),
            scratch.attention.output.data(), hidden, attn,
            scratch.decode.hidden.data(),
            static_cast<const float*>(layer.ffn_norm.data),
            scratch.decode.normed.data(), ffn_x_qs, ffn_x_ds, eps,
            arena.stream)
            .ok ||
        // The same launch with attn_output in ROCmFP5 blocks.
        (IsFlintFp5(layer.attn_output.type) && layer.is_moe && fuse_quant &&
         FlintOprojNormEnabled() &&
         TryLaunchFlintFp5RowsAddNormQ8(
             layer.attn_output.data, scratch.ssm.out.data(),
             scratch.attention.output.data(), 1, hidden, attn,
             scratch.decode.hidden.data(),
             static_cast<const float*>(layer.ffn_norm.data),
             scratch.decode.normed.data(), eps, ffn_x_qs, ffn_x_ds,
             arena.stream));
    if (!oproj_norm) {
      LaunchFlintAttnGemv(layer.attn_output, scratch.ssm.out.data(),
                          scratch.attention.output.data(), hidden, attn,
                          arena.stream, "attn_output");
    }
    if (oproj_norm) {
      // The add + RMSNorm + Q8_1 ran in the projection launch.
    } else if (layer.is_moe && fuse_quant) {
      // Same add + RMSNorm, plus the exact Q8_1 of its output into FFN_X that
      // the routed expert would otherwise quantise itself.
      Require(LaunchLfm2AddRMSNormQ8(
          scratch.decode.hidden.data(), scratch.attention.output.data(),
          static_cast<const float*>(layer.ffn_norm.data),
          scratch.decode.normed.data(), ffn_x_qs, ffn_x_ds,
          static_cast<std::uint32_t>(hidden), eps, arena.stream));
    } else {
      Require(LaunchLfm2AddRMSNorm(
          scratch.decode.hidden.data(), scratch.attention.output.data(),
          static_cast<const float*>(layer.ffn_norm.data),
          scratch.decode.normed.data(), static_cast<std::uint32_t>(hidden), eps,
          arena.stream));
    }
    const float* next_norm =
        l + 1U < config.num_layers
            ? static_cast<const float*>(weights.layers[l + 1U].attn_norm.data)
            : (compute_logits
                   ? static_cast<const float*>(weights.output_norm.data)
                   : nullptr);
    // SUPERROC_FLINT_FUSE_RESADD: the shared-down + routed residual add and the
    // following residual add + RMSNorm become one launch that adds the two
    // operand pairs in the same order (hidden + (routed + shared)), then norms.
    const bool fused_resadd =
        layer.is_moe && next_norm != nullptr && FlintFuseResAddEnabled();
    // SUPERROC_FLINT_ROWS_FUSED: that launch runs inside the routed experts'
    // down launch when the expert path can take it.
    bool layer_ended = false;
    if (!layer.is_moe) {
      LaunchFusedSwiGLUGEMV(layer.ffn_gate.data, layer.ffn_gate.type,
                            layer.ffn_up.data, layer.ffn_up.type,
                            scratch.decode.normed.data(),
                            scratch.ffn.activation.data(), intermediate, hidden,
                            arena.stream);
      LaunchGEMV(layer.ffn_down.data, layer.ffn_down.type,
                 scratch.ffn.activation.data(), scratch.ffn.out.data(), hidden,
                 intermediate, arena.stream);
    } else {
      const void* gate_f16 =
          arena.d_flint_router_f16 != nullptr
              ? static_cast<const void*>(
                    static_cast<const char*>(arena.d_flint_router_f16) +
                    static_cast<std::size_t>(l) * n_expert * hidden * 2U)
              : nullptr;
      // Stock expert formats take the shared routed helper below. The fused
      // FP4 launches that also carry shared-expert work do not run for them,
      // so the shared down projection must run on its own.
      const bool flint_stock =
          !IsRocmFp4(layer.ffn_gate_exps.type) ||
          !IsRocmFp4(layer.ffn_up_exps.type) ||
          !IsRocmFp4(layer.ffn_down_exps.type);
      const bool shexp_q8 =
          layer.ffn_gate_shexp.type == core::GgmlType::kQ8_0 &&
          layer.ffn_up_shexp.type == core::GgmlType::kQ8_0 &&
          shexp_ff >= 2U && shexp_ff % 2U == 0U && hidden % 32U == 0U;
      // SUPERROC_FLINT_FFN_HEAD: router + shared gate/up in one launch.
      // A refused launch (host audit, nothing queued) falls back to the two.
      const bool ffn_head =
          gate_f16 != nullptr && FlintFuseRouterEnabled() &&
          FlintFfnHeadEnabled() && shexp_q8 &&
          LaunchFlintFfnHead(
              scratch.decode.normed.data(), gate_f16,
              static_cast<const float*>(layer.exp_probs_b.data),
              static_cast<std::uint32_t>(hidden), n_expert, n_used,
              arena.d_moe_logits, arena.d_moe_ids, arena.d_moe_weights,
              layer.ffn_gate_shexp.data, layer.ffn_up_shexp.data,
              scratch.ffn.activation.data(), shexp_ff, arena.stream)
              .ok;
      if (!ffn_head) {
        LaunchFusedSwiGLUGEMV(
            layer.ffn_gate_shexp.data, layer.ffn_gate_shexp.type,
            layer.ffn_up_shexp.data, layer.ffn_up_shexp.type,
            scratch.decode.normed.data(), scratch.ffn.activation.data(),
            shexp_ff, hidden, arena.stream);
      }
      // SUPERROC_FLINT_FFN_TAIL: the shared down runs in the routed down
      // launch; when the expert path cannot take it, it runs after it.
      const bool ffn_tail = fuse_quant && !flint_stock &&
                            FlintFfnTailEnabled() &&
                            layer.ffn_down_shexp.type == core::GgmlType::kQ8_0;
      if (!ffn_tail) {
        LaunchGEMV(layer.ffn_down_shexp.data, layer.ffn_down_shexp.type,
                   scratch.ffn.activation.data(),
                   scratch.attention.output.data(), hidden, shexp_ff,
                   arena.stream);
      }
      if (!ffn_head && gate_f16 != nullptr) {
        if (FlintFuseRouterEnabled()) {
          // One launch: F16 dot blocks + in-kernel last-block top-k.
          Require(LaunchFlintFusedRouterF16(
              scratch.decode.normed.data(), gate_f16,
              static_cast<const float*>(layer.exp_probs_b.data),
              static_cast<std::uint32_t>(hidden), n_expert, n_used,
              arena.d_moe_logits, arena.d_moe_ids, arena.d_moe_weights,
              arena.stream));
        } else {
          Require(LaunchLfm2MoeRouteF16(
              scratch.decode.normed.data(), gate_f16,
              static_cast<const float*>(layer.exp_probs_b.data),
              static_cast<std::uint32_t>(hidden), n_expert, n_used,
              arena.d_moe_logits, arena.d_moe_ids, arena.d_moe_weights,
              arena.stream));
        }
      } else if (!ffn_head) {
        Require(LaunchLfm2MoeRoute(
            scratch.decode.normed.data(),
            static_cast<const float*>(layer.ffn_gate_inp.data),
            static_cast<const float*>(layer.exp_probs_b.data),
            static_cast<std::uint32_t>(hidden), n_expert, n_used,
            arena.d_moe_logits, arena.d_moe_ids, arena.d_moe_weights,
            arena.stream));
      }
      if (config.minicpm5) {
        Require(LaunchScaleInPlace(arena.d_moe_weights,
                                   config.expert_weights_scale, n_used,
                                   arena.stream));
      }
      if (flint_stock) {
        const bool stock_helper_served =
            layer.ffn_gate_exps.type == layer.ffn_up_exps.type &&
            quant::StockExpertsTypeServed(layer.ffn_gate_exps.type, expert_ff,
                                          hidden) &&
            quant::StockExpertsTypeServed(layer.ffn_up_exps.type, expert_ff,
                                          hidden) &&
            quant::StockExpertsTypeServed(layer.ffn_down_exps.type, hidden,
                                          expert_ff);
        if (stock_helper_served) {
          std::string stock_error;
          if (!quant::StockExpertsEnsure(
                  &arena.stock_experts, arena.GetMaxBatch(), n_used, n_expert,
                  static_cast<std::uint32_t>(hidden),
                  static_cast<std::uint32_t>(expert_ff),
                  static_cast<std::uint32_t>(hidden),
                  static_cast<std::uint32_t>(expert_ff),
                  quant::StockActivation::kSwiGlu, arena.stream,
                  &stock_error)) {
            throw std::runtime_error("flint stock experts failed: " +
                                     stock_error);
          }
          quant::StockExpertsRunArgs stock_args;
          stock_args.up.data = layer.ffn_up_exps.data;
          stock_args.up.type = layer.ffn_up_exps.type;
          stock_args.up.rows = expert_ff;
          stock_args.up.cols = hidden;
          stock_args.gate.data = layer.ffn_gate_exps.data;
          stock_args.gate.type = layer.ffn_gate_exps.type;
          stock_args.gate.rows = expert_ff;
          stock_args.gate.cols = hidden;
          stock_args.down.data = layer.ffn_down_exps.data;
          stock_args.down.type = layer.ffn_down_exps.type;
          stock_args.down.rows = hidden;
          stock_args.down.cols = expert_ff;
          stock_args.ids_device = arena.d_moe_ids;
          stock_args.weights_device = arena.d_moe_weights;
          stock_args.rows_device = scratch.decode.normed.data();
          stock_args.rows = 1;
          stock_args.slots = n_used;
          stock_args.n_experts = n_expert;
          stock_args.out_device = scratch.ffn.out.data();
          stock_args.activation = quant::StockActivation::kSwiGlu;
          stock_args.stream = arena.stream;
          if (!quant::StockExpertsRun(&arena.stock_experts, stock_args,
                                      &stock_error)) {
            throw std::runtime_error("flint stock experts failed: " +
                                     stock_error);
          }
        } else {
        std::vector<std::int32_t> h_ids(n_used);
        std::vector<float> h_weights(n_used);
        HIP_CHECK(hipMemcpyAsync(h_ids.data(), arena.d_moe_ids,
                                 n_used * sizeof(std::int32_t),
                                 hipMemcpyDeviceToHost, arena.stream));
        HIP_CHECK(hipMemcpyAsync(h_weights.data(), arena.d_moe_weights,
                                 n_used * sizeof(float),
                                 hipMemcpyDeviceToHost, arena.stream));
        HIP_CHECK(hipStreamSynchronize(arena.stream));
        HIP_CHECK(hipMemsetAsync(scratch.ffn.out.data(), 0,
                                 hidden * sizeof(float), arena.stream));
        for (std::uint32_t j = 0; j < n_used; ++j) {
          const std::int32_t expert = h_ids[j];
          if (expert < 0 || static_cast<std::uint32_t>(expert) >= n_expert) {
            throw std::runtime_error("flint router id out of range");
          }
          const std::size_t e = static_cast<std::size_t>(expert);
          const std::size_t gate_bytes = superroc::quant::EncodedSizeBytes(
              layer.ffn_gate_exps.type,
              static_cast<std::size_t>(hidden) * expert_ff);
          const std::size_t down_bytes = superroc::quant::EncodedSizeBytes(
              layer.ffn_down_exps.type,
              static_cast<std::size_t>(expert_ff) * hidden);
          const void* gate_ptr =
              static_cast<const std::uint8_t*>(layer.ffn_gate_exps.data) +
              e * gate_bytes;
          const void* up_ptr =
              static_cast<const std::uint8_t*>(layer.ffn_up_exps.data) +
              e * gate_bytes;
          const void* down_ptr =
              static_cast<const std::uint8_t*>(layer.ffn_down_exps.data) +
              e * down_bytes;
          LaunchFusedSwiGLUGEMV(gate_ptr, layer.ffn_gate_exps.type, up_ptr,
                                layer.ffn_up_exps.type,
                                scratch.decode.normed.data(),
                                scratch.ffn.activation.data(), expert_ff,
                                hidden, arena.stream);
          LaunchGEMV(down_ptr, layer.ffn_down_exps.type,
                     scratch.ffn.activation.data(), scratch.ssm.out.data(),
                     hidden, expert_ff, arena.stream);
          Require(LaunchScaleInPlace(scratch.ssm.out.data(), h_weights[j],
                                     hidden, arena.stream));
          LaunchResidualAdd(scratch.ffn.out.data(), scratch.ssm.out.data(),
                            scratch.ffn.out.data(), hidden, arena.stream);
        }
        }
      } else {
      // SUPERROC_FLINT_MOE_FOLD: the gate/up launch also quantises its output.
      const bool moe_fold = fuse_quant && FlintMoeFoldEnabled();
      int expert_rc = SUPERROC_FP4_OK;
      if (ffn_tail || moe_fold) {
        superroc_fp4_q8_0_side side{
            layer.ffn_down_shexp.data, scratch.ffn.activation.data(),
            scratch.attention.output.data(), static_cast<int>(hidden),
            static_cast<int>(shexp_ff)};
        if (fused_resadd && FlintRowsFusedEnabled()) {
          side.hidden = scratch.decode.hidden.data();
          side.norm_weight = next_norm;
          side.normed = scratch.decode.normed.data();
          side.eps = eps;
        }
        int side_done = 0;
        expert_rc = superroc_fp4_expert_ffn_dev_xq_side(
            static_cast<int>(layer.ffn_gate_exps.type),
            layer.ffn_gate_exps.data, layer.ffn_up_exps.data,
            layer.ffn_down_exps.data, scratch.decode.normed.data(),
            arena.d_moe_ids, arena.d_moe_weights, static_cast<int>(n_used),
            static_cast<int>(n_expert), static_cast<int>(hidden),
            static_cast<int>(expert_ff), 0.0F, scratch.ffn.out.data(),
            ffn_tail ? &side : nullptr, &side_done, moe_fold ? 1 : 0,
            arena.stream);
        layer_ended = expert_rc == SUPERROC_FP4_OK && side_done == 2;
        if (ffn_tail && expert_rc == SUPERROC_FP4_OK && side_done == 0) {
          LaunchGEMV(layer.ffn_down_shexp.data, layer.ffn_down_shexp.type,
                     scratch.ffn.activation.data(),
                     scratch.attention.output.data(), hidden, shexp_ff,
                     arena.stream);
        }
      } else {
        expert_rc =
            fuse_quant
                ? superroc_fp4_expert_ffn_dev_xq(
                      static_cast<int>(layer.ffn_gate_exps.type),
                      layer.ffn_gate_exps.data, layer.ffn_up_exps.data,
                      layer.ffn_down_exps.data, scratch.decode.normed.data(),
                      arena.d_moe_ids, arena.d_moe_weights,
                      static_cast<int>(n_used), static_cast<int>(n_expert),
                      static_cast<int>(hidden), static_cast<int>(expert_ff),
                      0.0F, scratch.ffn.out.data(), arena.stream)
                : superroc_fp4_expert_ffn_dev(
                      static_cast<int>(layer.ffn_gate_exps.type),
                      layer.ffn_gate_exps.data, layer.ffn_up_exps.data,
                      layer.ffn_down_exps.data, scratch.decode.normed.data(),
                      arena.d_moe_ids, arena.d_moe_weights,
                      static_cast<int>(n_used), static_cast<int>(n_expert),
                      static_cast<int>(hidden), static_cast<int>(expert_ff),
                      0.0F, scratch.ffn.out.data(), arena.stream);
      }
      if (expert_rc != SUPERROC_FP4_OK) {
        throw std::runtime_error("flint decode experts failed");
      }
      }  // stock or FP4 routed experts done
      if (!fused_resadd) {
        LaunchResidualAdd(scratch.ffn.out.data(),
                          scratch.attention.output.data(),
                          scratch.ffn.out.data(), hidden, arena.stream);
      }
    }
    if (layer_ended) {
      // The add + RMSNorm ran in the routed down launch.
    } else if (fused_resadd) {
      Require(LaunchLfm2Add2RMSNorm(
          scratch.decode.hidden.data(), scratch.ffn.out.data(),
          scratch.attention.output.data(), next_norm,
          scratch.decode.normed.data(), static_cast<std::uint32_t>(hidden), eps,
          arena.stream));
    } else if (next_norm != nullptr) {
      Require(LaunchLfm2AddRMSNorm(
          scratch.decode.hidden.data(), scratch.ffn.out.data(), next_norm,
          scratch.decode.normed.data(), static_cast<std::uint32_t>(hidden),
          eps, arena.stream));
    } else {
      LaunchResidualAdd(scratch.decode.hidden.data(), scratch.ffn.out.data(),
                        scratch.decode.hidden.data(), hidden, arena.stream);
    }
    if (const auto tap = arena.GetTargetLayerCaptureIndex(l); tap.has_value()) {
      if (hipMemcpyAsync(arena.d_target_layer_features + (*tap * hidden),
                         scratch.decode.hidden.data(), hidden * sizeof(float),
                         hipMemcpyDeviceToDevice, arena.stream) != hipSuccess) {
        throw std::runtime_error("flint target-layer tap copy failed");
      }
    }
  }

  if (!compute_logits || arena.defer_output_head) {
    return;
  }
  LaunchGEMV(weights.output.data, weights.output.type,
             scratch.decode.normed.data(), scratch.decode.logits.data(),
             config.vocab_size, hidden, arena.stream);
  LaunchBatchedGPUArgmax(scratch.decode.logits.data(),
                         scratch.decode.sampled_token.data(), 1,
                         config.vocab_size, scratch.ffn.out, arena.stream);
}

tokenization::TokenId QwenGpuExecutor::ForwardFlintPromptChunk(
    std::span<const tokenization::TokenId> prompt_tokens,
    std::uint32_t start_pos, bool compute_logits) {
  CheckReset();
  if (vision_input_.Bytes() != 0) {
    throw std::runtime_error("flint vision is not supported");
  }
  const auto& config = weights_.config;
  if (!config.flint) {
    throw std::runtime_error("flint prefill called for a non-flint config");
  }
  const std::size_t batch = prompt_tokens.size();
  if (batch == 0) {
    return 0;
  }
  if (batch > arena_.GetMaxBatch()) {
    throw std::length_error("prompt chunk exceeds the GPU batch length");
  }
  const std::size_t end_pos = static_cast<std::size_t>(start_pos) + batch;
  if (end_pos > arena_.GetMaxContext()) {
    throw std::length_error("prompt exceeds the GPU context length");
  }
  if (config.cohere2moe && batch >= 2) {
    static const bool route_logged = [] {
      std::fprintf(stderr, "north prefill route: %s\n",
                   NorthPrefillRowsEnabled() ? "rows" : "batched");
      return true;
    }();
    (void)route_logged;
    if (!NorthPrefillRowsEnabled()) {
      return ForwardFlintPromptBatch(prompt_tokens, start_pos, compute_logits);
    }
    // Rows prompt route (SUPERROC_NORTH_PREFILL_ROWS=1): sub-chunks of at
    // most eight rows through the rows pass (shared weight reads, per-row
    // positions), which runs the one-token arithmetic per row.
    tokenization::TokenId next = 0;
    std::size_t last_rows = 0;
    for (std::size_t off = 0; off < batch;) {
      const std::size_t rows = models::flint::NorthRowsSubChunk(batch - off);
      const auto predictions = ForwardFlintVerificationRows(
          prompt_tokens.subspan(off, rows),
          start_pos + static_cast<std::uint32_t>(off), true);
      if (!predictions.empty()) {
        next = predictions.back();
      }
      last_rows = rows;
      off += rows;
    }
    if (compute_logits && last_rows != 0) {
      // The rows pass writes its logits into the verification buffer,
      // never into the shared decode slot CopyLastLogits reads. Put the
      // last row's logits into that slot, as the decode step does, so a
      // sampled first token draws from this prompt, not a stale row.
      auto scratch = arena_.GetScratchView();
      HIP_CHECK(hipMemcpyAsync(
          scratch.decode.logits.data(),
          d_verification_logits_ + (last_rows - 1) * config.vocab_size,
          config.vocab_size * sizeof(float), hipMemcpyDeviceToDevice,
          arena_.stream));
    }
    return compute_logits ? next : 0;
  }
  if (batch >= 2) {
    return ForwardFlintPromptBatch(prompt_tokens, start_pos, compute_logits);
  }
  last_hidden_offset_ = 0;
  for (std::size_t i = 0; i < batch; ++i) {
    const std::uint32_t pos = start_pos + static_cast<std::uint32_t>(i);
    // The decode step reads {token, pos} from device scratch (graph-safe);
    // stage them here, as ForwardToken does before dispatch. A ringed window
    // layer reads its slot from the slot buffer staged beside the positions.
    auto step_scratch = arena_.GetScratchView();
    const std::uint32_t params[2] = {prompt_tokens[i], pos};
    HIP_CHECK(hipMemcpyAsync(step_scratch.decode.prompt_tokens.data(), params,
                             sizeof(params), hipMemcpyHostToDevice,
                             arena_.stream));
    if (arena_.FlintRingHalf() != 0U) {
      const std::uint32_t slot = arena_.FlintRingSlot(pos);
      HIP_CHECK(hipMemcpyAsync(arena_.d_flint_ring_slot, &slot, sizeof(slot),
                               hipMemcpyHostToDevice, arena_.stream));
    }
    ExecuteFlintDecodeStep(arena_, weights_, prompt_tokens[i], pos,
                           compute_logits && i + 1 == batch, &vision_input_);
    if (capture_prompt_hidden_) {
      const auto hidden = CopyLastHidden();
      h_prompt_hidden_.insert(h_prompt_hidden_.end(), hidden.begin(),
                              hidden.end());
    }
  }
  if (!compute_logits) {
    return 0;
  }
  auto scratch = arena_.GetScratchView();
  auto* d_out_token = scratch.decode.sampled_token.data();
  std::uint32_t next_token_id = 0;
  HIP_CHECK(hipMemcpyAsync(&next_token_id, d_out_token, sizeof(std::uint32_t),
                           hipMemcpyDeviceToHost, arena_.stream));
  HIP_CHECK(hipStreamSynchronize(arena_.stream));
  return CheckedSampleToken(next_token_id, config.vocab_size);
}

}  // namespace superroc::hip
#endif  // defined(ENGINE_ENABLE_HIP)
