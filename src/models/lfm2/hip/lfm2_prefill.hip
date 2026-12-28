// LFM2 batched prefill for lfm2moe. Batch >= 2; caller handles 1.
#if defined(ENGINE_ENABLE_HIP)
#include "src/models/qwen/hip/executor.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/core/canonical.hpp"
#include "src/core/rocm_fp4/fp4_f16_prefill.hpp"  // LFM2 (F16 dense prompt projections)
#include "src/models/glimmer/hip/glimmer_decode.hpp"  // LFM2 (fp32 KV + attention)
#include "src/models/lfm2/hip/lfm2_attention.hpp"  // LFM2 (short-split decode attention)
#include "src/models/lfm2/hip/lfm2_kernels.hpp"
#include "src/models/lfm2/hip/lfm2_npu.hpp"
#include "src/models/llama/hip/llama_npu.hpp"
#include "src/models/qwen/hip/ops/gemm.hpp"
#include "src/models/qwen/hip/ops/norm_residual.hpp"
#include "src/models/qwen/hip/ops/prefill_fp16.hpp"
#include "src/models/qwen/hip/ops/swiglu.hpp"
#include "src/models/qwen/hip/ops/token.hpp"
#include "src/models/qwen/hip/fp4_launch.hpp"
#include "src/models/qwen/moe/qwen_moe_ffn.hpp"
#include "src/models/qwen/qwen_fp4_f16_gate.hpp"
#include "src/models/qwen/moe/qwen_moe_prefill.hpp"  // LFM2 (grouped experts)
#include "src/models/qwen38_flash_next/kernels/rocm/mmq/qfn_ggml_stubs.h"
#include "src/models/qwen38_flash_next/kernels/rocm/mmq/qfn_mmq.h"

namespace superroc::hip {
namespace {

// LFM2: Glimmer's CheckGpu renamed.
void Lfm2CheckGpu(const char* what) {
  const hipError_t err = hipGetLastError();
  if (err != hipSuccess) {
    throw std::runtime_error(what);
  }
}

// LFM2: Glimmer's WeightScratchElems renamed.
std::size_t Lfm2WeightScratchElems(const core::ModelConfig& config) {
  const std::size_t hidden = config.hidden_size;
  const std::size_t attention = config.AttentionSize();
  const std::size_t kv =
      static_cast<std::size_t>(config.num_key_value_heads) * config.head_dim;
  const std::size_t q_projection = 2 * attention;
  return hidden * std::max<std::size_t>(
                      {q_projection, kv, attention, config.intermediate_size,
                       config.SsmQkvSize(), config.ssm_inner_size,
                       config.ssm_time_step_rank});
}

// LFM2: Glimmer's W8A8 decision renamed.
bool Lfm2UseW8A8() {
  static const bool on = [] {
    const char* env = std::getenv("GLIMMER_W8A8");
    return !(env != nullptr && env[0] == '0' && env[1] == '\0');
  }();
  return on;
}

// Every pass length takes the same dense kernels: a server cuts a prompt finer
// while other requests run, and a reply must not depend on that.
// GLIMMER_W8A8_MAX_BATCH=N still sends passes of more than N rows to BF16.
std::size_t Lfm2W8A8MaxBatch() {
  static const std::size_t rows = [] {
    const char* env = std::getenv("GLIMMER_W8A8_MAX_BATCH");
    if (env != nullptr && env[0] != '\0') {
      return static_cast<std::size_t>(std::strtoul(env, nullptr, 10));
    }
    return std::numeric_limits<std::size_t>::max();
  }();
  return rows;
}

// LFM2: Glimmer's UseW8A8ForChunk renamed.
bool Lfm2UseW8A8ForChunk(std::size_t batch) {
  return Lfm2UseW8A8() && batch <= Lfm2W8A8MaxBatch();
}

// LFM2: the first WMMA prefill attention. With SUPERROC_LFM2_ATTN2=0 (below),
// SUPERROC_LFM2_PF_WMMA=1 (read once) runs the 4-wave WMMA kernel for the 1.2B
// shape (32 heads, 8 KV heads, head_dim 64) over the fp16 token-major planes;
// unset (or anything else) runs the scalar tiled kernel.
bool Lfm2PfWmmaEnabled() {
  static const bool on = [] {
    const char* e = std::getenv("SUPERROC_LFM2_PF_WMMA");
    return e != nullptr && e[0] == '1' && e[1] == '\0';
  }();
  return on;
}

// The prompt attention of the fp16 cache runs the matrix-unit kernel for long
// contexts (LaunchLfm2PromptAttention64) where the shape is the one all
// LFM2.5 models have: 32 heads, 8 KV heads, head_dim 64.
// SUPERROC_LFM2_ATTN2=0 (read once) keeps the older kernels.
bool Lfm2PromptAttentionEnabled() {
  static const bool on =
      Lfm2PromptAttentionChosen(std::getenv("SUPERROC_LFM2_ATTN2"),
                                std::getenv("SUPERROC_LFM2_PF_WMMA"));
  return on;
}

// The F16 kernels run the dense, attention and short-conv projections of a
// prompt pass and the routed experts of ROCmFP4 files. The weights decode to
// F16 inside the kernel, so no second copy of them is kept, and the F16 rows
// reuse the BF16 staging buffer. SUPERROC_LFM2_PF_F16DENSE=0 (read once) takes
// 8-bit activations instead, and the grouped experts.
bool Lfm2PfF16DenseEnabled() {
  return lfm2_npu::HalfDenseEnabled();
}

// Passes of fewer rows run the grouped experts: the F16 launcher declines them.
// With the canonical cache every pass runs those, because there a reply must
// not even depend on where the reused part of a prompt ends.
constexpr std::size_t kF16ExpertRows = 128;

bool Lfm2ExpertsOnF16(const models::QwenModelWeights& weights) {
  const auto* layer = models::FirstExpertLayer(weights.layers);
  return Lfm2PfF16DenseEnabled() && !::superroc::core::CanonicalCacheOn() &&
         layer != nullptr &&
         models::qwen::QwenMoeExpertsFitF16(layer->ffn_gate_exps.type,
                                            layer->ffn_up_exps.type,
                                            layer->ffn_down_exps.type);
}

// LFM2: short-chunk split attention opt-in. SUPERROC_LFM2_SHORT_SPLIT=N (read
// once): chunks of at most N rows (N up to 64) at a start position of at least
// 1024 take the decode-style split form (partials per key tile, then one
// combine per row). Unset (or 0/invalid) keeps today's tiled prefill kernel.
std::uint32_t Lfm2ShortSplitMaxRows() {
  static const std::uint32_t n = [] {
    const char* e = std::getenv("SUPERROC_LFM2_SHORT_SPLIT");
    if (e == nullptr || e[0] == '\0') {
      return 0U;
    }
    char* end = nullptr;
    const long v = std::strtol(e, &end, 10);
    if (end == e || *end != '\0' || v <= 0) {
      return 0U;
    }
    return static_cast<std::uint32_t>(v > 64 ? 64 : v);
  }();
  return n;
}

// LFM2: Glimmer's ArenaQ8ScratchBytes renamed.
std::size_t Lfm2ArenaQ8ScratchBytes(std::size_t batch,
                                    std::size_t row_elems) {
  const std::size_t q8_rows = ((batch + 15) / 16) * 16;
  return ((((q8_rows * row_elems) + 31) / 32) * sizeof(float) * 10) + 4096;
}

// LFM2: Glimmer's Require pattern for LFM2 launch status.
void Lfm2Require(const Lfm2LaunchStatus& status) {
  if (!status.ok) {
    throw std::runtime_error(status.error != nullptr ? status.error
                                                     : "lfm2moe launch failed");
  }
}

// LFM2: Glimmer's Require pattern for Glimmer launch status.
void Lfm2Require(const GlimmerLaunchStatus& status) {
  if (!status.ok) {
    throw std::runtime_error(status.error != nullptr ? status.error
                                                     : "glimmer launch failed");
  }
}

// The dense weights of a layer's short convolution or attention, and of its
// feed-forward part (none in a layer with experts).
Lfm2DenseBlock Lfm2MixerBlock(const models::QwenModelWeights& weights,
                              std::size_t l) {
  const auto& layer = weights.layers[l];
  const std::size_t H = weights.config.hidden_size;
  if (layer.is_shortconv) {
    return {{layer.shortconv_in_proj.type, H},
            {layer.shortconv_out_proj.type, H}};
  }
  const std::size_t attn =
      static_cast<std::size_t>(weights.config.num_attention_heads) *
      weights.config.head_dim;
  return {{layer.attn_q.type, H},
          {layer.attn_k.type, H},
          {layer.attn_v.type, H},
          {layer.attn_output.type, attn}};
}
Lfm2DenseBlock Lfm2FeedForwardBlock(const models::QwenModelWeights& weights,
                                    std::size_t l) {
  const auto& layer = weights.layers[l];
  if (layer.is_moe) {
    return {};
  }
  const std::size_t H = weights.config.hidden_size;
  return {{layer.ffn_gate.type, H},
          {layer.ffn_up.type, H},
          {layer.ffn_down.type, weights.config.intermediate_size}};
}

// LFM2: one dense projection of the F16 rows that already are in
// d_scratch_bf16 (tile 0 <256,128,2,8,1> on every site but the down
// projection: the bench's best on gate, attention and short-conv shapes;
// tile 1 <256,128,1,4,2> on the down projection: the bench's best there).
void Lfm2ProjectHalfRows(QwenGpuArena& arena,
                         const models::QwenTensorRef& weight, float* y,
                         std::size_t batch, std::size_t m, std::size_t k,
                         bool down_tile = false) {
  if (!models::qwen38_flash_next::rocm::Fp4DenseF16GemmTile(
          down_tile ? 1 : 0, weight.data,
          static_cast<const __half*>(arena.d_scratch_bf16), y, batch, m, k,
          weight.type == core::GgmlType::kQ4_0_ROCMFP4_FAST, arena.stream)) {
    throw std::runtime_error("lfm2moe prefill f16dense shape declined");
  }
  Lfm2CheckGpu("lfm2moe prefill f16dense gemm failed");
}

// LFM2: Glimmer's Project renamed (BF16 dequant + hipBLAS, batch 1 via GEMV).
void Lfm2Project(QwenGpuArena& arena, const models::QwenTensorRef& weight,
                 const float* fp32, const void* bf16, float* y,
                 std::size_t batch, std::size_t m, std::size_t k,
                 std::size_t weight_elems) {
  if (m == 0 || k == 0 || batch == 0) {
    throw std::runtime_error("lfm2moe prefill projection is empty");
  }
  if (batch == 1) {
    LaunchGEMV(weight.data, weight.type, fp32, y, m, k, arena.stream);
    Lfm2CheckGpu("lfm2moe prefill gemv failed");
    return;
  }
  if (m * k > weight_elems) {
    throw std::runtime_error("lfm2moe prefill weight scratch is short");
  }
  LaunchDequantizeToBf16(weight.type, weight.data, arena.d_weights_bf16,
                         m * k, arena.stream);
  Lfm2CheckGpu("lfm2moe prefill dequant failed");
  bool ran = false;
  if (arena.hipblaslt_gemm != nullptr && m >= 1024 && k >= 1024) {
    ran = arena.hipblaslt_gemm->RunBf16(arena.d_weights_bf16, bf16, y, batch,
                                        m, k, arena.stream);
  }
  if (!ran) {
    LaunchHipblasGEMMBF16(arena.hipblas_handle, arena.d_weights_bf16, bf16,
                          y, batch, m, k, arena.stream);
  }
  Lfm2CheckGpu("lfm2moe prefill bf16 gemm failed");
}

// LFM2: Glimmer's ProjectQ8 renamed (prequantized W8A8 WMMA).
void Lfm2ProjectQ8(QwenGpuArena& arena, const models::QwenTensorRef& weight,
                    const void* q8, float* y, std::size_t batch,
                    std::size_t m, std::size_t k) {
  if (m == 0 || k == 0 || batch == 0 || q8 == nullptr) {
    throw std::runtime_error("lfm2moe prefill w8a8 projection is empty");
  }
  if (!Lfm2TakesQ8Rows(weight.type)) {
    throw std::runtime_error("lfm2moe prefill w8a8 weight is not native quant");
  }
  LaunchBatchedQuantGEMMPreQuantized(weight.type, weight.data, q8, y, batch,
                                     m, k, arena.stream);
  Lfm2CheckGpu("lfm2moe prefill w8a8 gemm failed");
}

}  // namespace

bool Lfm2PromptExpertsOnF16(const models::QwenModelWeights& weights) {
  return Lfm2ExpertsOnF16(weights);
}

std::string Lfm2PromptRoute(const models::QwenModelWeights& weights) {
  return std::string(Lfm2PfF16DenseEnabled() ? "f16" : "w8") +
         (Lfm2ExpertsOnF16(weights) ? "-f16-experts" : "") + "-v1";
}

std::size_t Lfm2PromptMinRows(const models::QwenModelWeights& weights) {
  // One row alone runs the decode step.
  return Lfm2ExpertsOnF16(weights) ? kF16ExpertRows : 2U;
}

std::string Lfm2F16DenseNote(const models::QwenModelWeights& weights) {
  if (!Lfm2PfF16DenseEnabled()) {
    return {};
  }
  std::size_t blocks = 0;
  std::size_t mixed = 0;
  for (std::size_t l = 0; l < weights.layers.size(); ++l) {
    for (const Lfm2DenseBlock& block :
         {Lfm2MixerBlock(weights, l), Lfm2FeedForwardBlock(weights, l)}) {
      blocks += block.weights != 0 ? 1U : 0U;
      mixed += block.Mixed() ? 1U : 0U;
    }
  }
  if (mixed == 0) {
    return {};
  }
  return "lfm2: " + std::to_string(mixed) + " of " + std::to_string(blocks) +
         " blocks read prompts without the F16 kernels: mixed weight types";
}

// LFM2: batched prefill for lfm2moe, batch >= 2 (caller handles 1).
tokenization::TokenId QwenGpuExecutor::ForwardLfm2PromptBatch(
    std::span<const tokenization::TokenId> prompt_tokens,
    std::uint32_t start_pos, bool compute_logits) {
  CheckReset();
  if (vision_input_.Bytes() != 0) {
    throw std::runtime_error("lfm2moe vision is not supported");
  }
  const auto& config = weights_.config;
  if (!config.lfm2) {
    throw std::runtime_error("lfm2moe prefill called for a non-lfm2 config");
  }
  if (arena_.d_kv_cache == nullptr &&  // LFM2
      arena_.d_attention_kv_f16 == nullptr) {
    throw std::runtime_error("lfm2moe requires a KV cache");
  }
  if (arena_.d_ssm_conv_state == nullptr) {
    throw std::runtime_error("lfm2moe requires ssm conv state");
  }
  const std::size_t batch = prompt_tokens.size();
  if (batch == 0) {
    return 0;
  }
  if (batch < 2) {  // LFM2 (caller handles 1)
    throw std::runtime_error("lfm2moe batched prefill needs batch >= 2");
  }
  if (batch > arena_.GetMaxBatch()) {
    throw std::length_error("prompt chunk exceeds the GPU batch length");
  }
  const std::size_t end_pos = static_cast<std::size_t>(start_pos) + batch;
  if (end_pos > arena_.GetMaxContext()) {
    throw std::length_error("prompt exceeds the GPU context length");
  }

  const std::size_t H = config.hidden_size;
  const std::size_t attn =
      static_cast<std::size_t>(config.num_attention_heads) * config.head_dim;
  const std::size_t kv =
      static_cast<std::size_t>(config.num_key_value_heads) * config.head_dim;
  const std::size_t I = config.intermediate_size;
  const float eps = config.norm_eps_pre;
  const std::uint32_t max_ctx = arena_.GetMaxContext();
  const std::uint32_t heads = config.num_attention_heads;
  const std::uint32_t kv_heads = config.num_key_value_heads;
  const std::uint32_t head_dim = config.head_dim;
  const float rope_theta = config.rope_theta;
  const std::uint32_t n_expert = config.expert_count;
  const std::uint32_t n_used = config.expert_used_count;
  const std::uint32_t expert_ff = config.expert_feed_forward_length;
  const std::uint32_t l_cache = config.shortconv_l_cache;
  const std::size_t weight_elems = Lfm2WeightScratchElems(config);
  const std::size_t plane = arena_.GetAttentionKvPlaneElements();
  // LFM2: fp16 token-major plane when the arena has one, else fp32.
  const bool kv_f16 = arena_.d_attention_kv_f16 != nullptr;
  float* v_cache = kv_f16 ? nullptr : arena_.d_kv_cache + plane;
  auto* k_f16 = static_cast<std::uint16_t*>(arena_.d_attention_kv_f16);
  std::uint16_t* v_f16 = kv_f16 ? k_f16 + plane : nullptr;
  auto* bf16 = static_cast<hip_bfloat16*>(arena_.d_scratch_bf16);
  const bool w8 = Lfm2UseW8A8ForChunk(batch) && !weights_.layers.empty();
  if (w8) {
    const std::size_t q_projection = 2 * attn;
    const std::size_t ssm_qkv = config.SsmQkvSize();
    const std::size_t projection_width = std::max(q_projection, ssm_qkv);
    const std::size_t row = std::max<std::size_t>(
        {I, H, projection_width,
         ssm_qkv + config.ssm_inner_size +
             (2 * static_cast<std::size_t>(config.ssm_time_step_rank))});
    const std::size_t have =
        Lfm2ArenaQ8ScratchBytes(arena_.GetMaxBatch(), row);
    const std::size_t need =
        QuantizedActivationBytes(arena_.GetMaxBatch(), I);
    if (need > have) {
      throw std::runtime_error("lfm2moe prefill q8 scratch is short");
    }
  }

  // LFM2: arena sizes before the loop (bcx + every buffer the steps use).
  const std::size_t max_batch = arena_.GetMaxBatch();
  if (max_batch * I < batch * 3 * H) {  // LFM2 (bcx)
    throw std::runtime_error("lfm2moe prefill batch exceeds ffn scratch (bcx)");
  }
  if (arena_.d_hidden == nullptr || arena_.d_normed == nullptr ||
      arena_.d_q == nullptr || arena_.d_k == nullptr ||
      arena_.d_v == nullptr || arena_.d_attn_out == nullptr ||
      arena_.d_ffn_gate == nullptr || arena_.d_ffn_up == nullptr ||
      arena_.d_ffn_act == nullptr || arena_.d_ffn_out == nullptr ||
      arena_.d_ssm_out == nullptr || arena_.d_prompt_tokens == nullptr ||
      arena_.d_logits == nullptr || arena_.d_alpha_buf == nullptr ||
      arena_.d_scratch_bf16 == nullptr ||
      arena_.d_weights_bf16 == nullptr ||
      (arena_.d_kv_cache == nullptr && !kv_f16) ||  // LFM2
      arena_.d_ssm_conv_state == nullptr) {
    throw std::runtime_error("lfm2moe prefill scratch is short");
  }
  if (max_batch * H < batch * H || max_batch * attn < batch * attn ||
      max_batch * kv < batch * kv || max_batch * I < batch * I) {
    throw std::runtime_error("lfm2moe prefill scratch is short");
  }
  if (config.is_moe || n_expert > 0) {
    if (arena_.d_moe_logits == nullptr || arena_.d_moe_ids == nullptr ||
        arena_.d_moe_weights == nullptr) {
      throw std::runtime_error("lfm2moe prefill moe scratch is short");
    }
    if (max_batch * static_cast<std::size_t>(n_expert) <
            batch * static_cast<std::size_t>(n_expert) ||
        max_batch * static_cast<std::size_t>(n_used) <
            batch * static_cast<std::size_t>(n_used)) {
      throw std::runtime_error("lfm2moe prefill moe scratch is short");
    }
  }

  // A prompt checkpoint inside this chunk: the recurrence leaves its state at
  // that row, and the head below reads that row's logits.
  const std::uint32_t checkpoint_rows =
      prompt_checkpoint_position_ > start_pos &&
              prompt_checkpoint_position_ < start_pos + batch
          ? prompt_checkpoint_position_ - start_pos
          : 0U;
  if (checkpoint_rows != 0 && d_prompt_checkpoint_conv_.get() == nullptr) {
    throw std::logic_error("lfm2moe prompt checkpoint was never armed");
  }

  // LFM2: copy tokens to arena_.d_prompt_tokens.
  std::vector<std::uint32_t> host_tokens(prompt_tokens.begin(),
                                         prompt_tokens.end());
  if (hipMemcpyAsync(arena_.d_prompt_tokens, host_tokens.data(),
                     batch * sizeof(std::uint32_t), hipMemcpyHostToDevice,
                     arena_.stream) != hipSuccess) {
    throw std::runtime_error("lfm2moe prefill token copy failed");
  }
  LaunchBatchedEmbeddingLookup(weights_.token_embd.data,
                               weights_.token_embd.type,
                               arena_.d_prompt_tokens, arena_.d_hidden, batch,
                               H, arena_.stream);
  Lfm2CheckGpu("lfm2moe prefill embedding failed");
  // LFM2: NO norm after the embedding.

  // DSpark taps: [token][tap][hidden] rows for the drafter, laid out
  // exactly as the Qwen prefill capture the verifier primes from.
  const std::size_t target_layer_count =
      arena_.GetTargetLayerCapture().size();
  const std::size_t prompt_capture_offset = h_prompt_hidden_.size();
  if (capture_prompt_hidden_ && target_layer_count > 0) {
    h_prompt_hidden_.resize(prompt_capture_offset +
                            batch * target_layer_count * H);
  }

  const bool experts_f16 = Lfm2ExpertsOnF16(weights_);
  const bool half_rows =
      Lfm2PfF16DenseEnabled() && arena_.d_scratch_bf16 != nullptr;
  // Only the dense half-row FFN is split. Preserve the shared residual
  // addition and DSpark taps below the dense and routed branches.
  llama_npu::Pass npu_pass(glimmer_npu_, batch);
  bool took_short_split = false;
  for (std::uint32_t l = 0; l < config.num_layers; ++l) {
    PrefillLayerCheckpoint(l);
    const auto& layer = weights_.layers[l];
    // F16 dense rows: the norm writes the F16 rows itself (same reduction and
    // rounding as the fp32 norm plus a cast), every projection of the block
    // reads them, and nothing writes BF16 rows that no kernel reads.
    const Lfm2DenseBlock mixer = Lfm2MixerBlock(weights_, l);
    const Lfm2DenseBlock ffn = Lfm2FeedForwardBlock(weights_, l);
    const bool half_mix = half_rows && mixer.OnHalfRows();
    const bool half_ffn = half_rows && ffn.OnHalfRows();
    const bool w8_mix = w8 && !half_mix && mixer.OnQ8Rows();
    const bool w8_ffn = w8 && !half_ffn && ffn.OnQ8Rows();
    if (half_mix) {
      LaunchBatchedRMSNormFp16(arena_.d_hidden, nullptr,
                               static_cast<const float*>(layer.attn_norm.data),
                               nullptr, arena_.d_scratch_bf16, batch, H, eps,
                               arena_.stream);
    } else {
      LaunchBatchedRMSNorm(arena_.d_hidden,
                           static_cast<const float*>(layer.attn_norm.data),
                           arena_.d_normed, bf16, batch, H, eps, arena_.stream);
    }
    Lfm2CheckGpu("lfm2moe prefill attn norm failed");
    if (layer.is_shortconv) {  // LFM2 conv layer
      if (batch * 3 * H > max_batch * I) {  // LFM2 (d_ffn_gate holds batch x I)
        throw std::runtime_error("lfm2moe prefill bcx scratch is short");
      }
      if (w8_mix) {
        LaunchQuantizeActivationQ8_1(bf16, arena_.d_scratch_q8_act, batch, H,
                                     arena_.stream);
        Lfm2CheckGpu("lfm2moe prefill conv q8 failed");
        Lfm2ProjectQ8(arena_, layer.shortconv_in_proj,
                      arena_.d_scratch_q8_act, arena_.d_ffn_gate, batch,
                      3 * H, H);
      } else if (half_mix) {
        Lfm2ProjectHalfRows(arena_, layer.shortconv_in_proj, arena_.d_ffn_gate,
                            batch, 3 * H, H);
      } else {
        Lfm2Project(arena_, layer.shortconv_in_proj, arena_.d_normed, bf16,
                    arena_.d_ffn_gate, batch, 3 * H, H, weight_elems);
      }
      if (checkpoint_rows != 0) {
        // In-pass prompt checkpoint: this layer's state as of the boundary
        // row, from the incoming state and this chunk's rows, before the
        // prefill launch below (and its state kernel) moves the live slot on.
        const std::size_t ckpt_floats = config.Lfm2ConvStateFloats();
        Lfm2Require(LaunchLfm2ShortConvCheckpoint(
            arena_.d_ffn_gate,
            arena_.d_ssm_conv_state +
                config.Lfm2KindIndex(l) * ckpt_floats,
            static_cast<float*>(d_prompt_checkpoint_conv_.get()) +
                config.Lfm2KindIndex(l) * ckpt_floats,
            static_cast<std::uint32_t>(H), l_cache, checkpoint_rows,
            arena_.stream));
      }
      Lfm2Require(LaunchLfm2ShortConvPrefill(
          arena_.d_ffn_gate,
          static_cast<const float*>(layer.shortconv_conv.data),
          arena_.d_ssm_conv_state +
              config.Lfm2KindIndex(l) * config.Lfm2ConvStateFloats(),
          arena_.d_ssm_out, static_cast<std::uint32_t>(H), l_cache,
          static_cast<std::uint32_t>(batch), arena_.stream));
      if (w8_mix) {  // LFM2 (as Glimmer does for attn_output)
        LaunchQuantizeActivationQ8_1FromFp32(
            arena_.d_ssm_out, arena_.d_scratch_q8_act, batch, H,
            arena_.stream);
        Lfm2CheckGpu("lfm2moe prefill conv-out q8 failed");
        Lfm2ProjectQ8(arena_, layer.shortconv_out_proj,
                      arena_.d_scratch_q8_act, arena_.d_attn_out, batch, H,
                      H);
      } else if (half_mix) {
        LaunchFloatToFp16(arena_.d_ssm_out, arena_.d_scratch_bf16, batch * H,
                          arena_.stream);
        Lfm2CheckGpu("lfm2moe prefill conv f16 cast failed");
        Lfm2ProjectHalfRows(arena_, layer.shortconv_out_proj, arena_.d_attn_out,
                            batch, H, H);
      } else {
        LaunchFloatToBfloat16(arena_.d_ssm_out, bf16, batch * H,
                              arena_.stream);
        Lfm2CheckGpu("lfm2moe prefill conv bf16 cast failed");
        Lfm2Project(arena_, layer.shortconv_out_proj, arena_.d_ssm_out, bf16,
                    arena_.d_attn_out, batch, H, H, weight_elems);
      }
    } else {  // LFM2 attention layer
      if (w8_mix) {  // LFM2 (like Glimmer, no attn_gate)
        LaunchQuantizeActivationQ8_1(bf16, arena_.d_scratch_q8_act, batch, H,
                                     arena_.stream);
        Lfm2CheckGpu("lfm2moe prefill attn q8 failed");
        Lfm2ProjectQ8(arena_, layer.attn_q, arena_.d_scratch_q8_act,
                      arena_.d_q, batch, attn, H);
        Lfm2ProjectQ8(arena_, layer.attn_k, arena_.d_scratch_q8_act,
                      arena_.d_k, batch, kv, H);
        Lfm2ProjectQ8(arena_, layer.attn_v, arena_.d_scratch_q8_act,
                      arena_.d_v, batch, kv, H);
      } else if (half_mix) {
        Lfm2ProjectHalfRows(arena_, layer.attn_q, arena_.d_q, batch, attn, H);
        Lfm2ProjectHalfRows(arena_, layer.attn_k, arena_.d_k, batch, kv, H);
        Lfm2ProjectHalfRows(arena_, layer.attn_v, arena_.d_v, batch, kv, H);
      } else {
        Lfm2Project(arena_, layer.attn_q, arena_.d_normed, bf16,
                    arena_.d_q, batch, attn, H, weight_elems);
        Lfm2Project(arena_, layer.attn_k, arena_.d_normed, bf16,
                    arena_.d_k, batch, kv, H, weight_elems);
        Lfm2Project(arena_, layer.attn_v, arena_.d_normed, bf16,
                    arena_.d_v, batch, kv, H, weight_elems);
      }
      LaunchBatchedPerHeadRMSNorm(
          arena_.d_q, static_cast<const float*>(layer.attn_q_norm.data),
          arena_.d_q, batch, heads, head_dim, eps, arena_.stream);
      LaunchBatchedPerHeadRMSNorm(
          arena_.d_k, static_cast<const float*>(layer.attn_k_norm.data),
          arena_.d_k, batch, kv_heads, head_dim, eps, arena_.stream);
      Lfm2CheckGpu("lfm2moe prefill qk norm failed");
      LaunchBatchedRoPE(arena_.d_q, arena_.d_k, batch, heads, kv_heads,
                        head_dim, head_dim, start_pos, rope_theta,
                        arena_.stream, nullptr);  // LFM2 (NEOX, positions start_pos..)
      Lfm2CheckGpu("lfm2moe prefill rope failed");
      // LFM2: short-chunk split attention (SUPERROC_LFM2_SHORT_SPLIT=N, read
      // once). Chunks of at most N rows (N up to 64) at start_pos >= 1024 run
      // the decode split per row: split grid (kv_heads, 32) of 128-thread
      // blocks writes partials per key tile, combine grid (heads) of 64-thread
      // blocks merges them. Unset (or batch over the limit, start below 1024,
      // checkpoint chunk, or shape outside head_dim 64 / group 4) keeps
      // today's tiled prefill kernel.
      const std::uint32_t short_max = Lfm2ShortSplitMaxRows();
      // No checkpoint_rows exclusion: the prompt checkpoint holds the conv
      // state plus the positional KV prefix, both bit-exact under either
      // attention path; only the boundary row's logits change at rounding
      // level. (A chunk carrying a checkpoint still takes the split form
      // when its rows and start qualify: short chunks routinely do.)
      const bool short_split =
          short_max != 0 && batch <= short_max &&
          batch <= 64U && start_pos >= 1024U && head_dim == 64U &&
          kv_heads != 0 && (heads % kv_heads) == 0 &&
          heads / kv_heads == 4U && arena_.d_lfm2_attn_partial != nullptr;
      if (short_split) {
        took_short_split = true;
        if (kv_f16) {  // LFM2 (token-major fp16 plane)
          Lfm2Require(LaunchLfm2BatchedWriteKvF16(
              arena_.d_k, arena_.d_v, k_f16, v_f16, config.Lfm2KindIndex(l),
              start_pos, static_cast<std::uint32_t>(batch), max_ctx,
              static_cast<std::uint32_t>(kv), arena_.stream));
        } else {  // LFM2 (fp32 reference cache)
          Lfm2Require(LaunchGlimmerBatchedWriteKv(
              arena_.d_k, arena_.d_v, arena_.d_kv_cache, v_cache,
              config.Lfm2KindIndex(l), start_pos,
              static_cast<std::uint32_t>(batch), max_ctx, kv_heads, head_dim,
              batch * kv, plane, arena_.stream));
        }
        // LFM2: reuse the token staging as the per-row device positions (the
        // embedding launch above already queued its read on this stream, and
        // batched_decode reuses the same buffer the same way).
        std::vector<std::uint32_t> host_pos(batch);
        for (std::size_t r = 0; r < batch; ++r) {
          host_pos[r] = start_pos + static_cast<std::uint32_t>(r);
        }
        if (hipMemcpyAsync(arena_.d_prompt_tokens, host_pos.data(),
                           batch * sizeof(std::uint32_t), hipMemcpyHostToDevice,
                           arena_.stream) != hipSuccess) {
          throw std::runtime_error("lfm2moe short-split position copy failed");
        }
        constexpr std::uint32_t kShortSplits = 32U;
        for (std::size_t r = 0; r < batch; ++r) {
          const float* q_row =
              arena_.d_q + r * static_cast<std::size_t>(attn);
          float* out_row =
              arena_.d_ssm_out + r * static_cast<std::size_t>(attn);
          const std::uint32_t* row_pos = arena_.d_prompt_tokens + r;
          if (kv_f16) {
            Lfm2Require(LaunchLfm2DecodeAttentionF16(
                q_row, k_f16, v_f16, out_row, config.Lfm2KindIndex(l), row_pos,
                max_ctx, heads, kv_heads, head_dim, kShortSplits,
                arena_.d_lfm2_attn_partial, arena_.stream));
          } else {
            Lfm2Require(LaunchLfm2DecodeAttention(
                q_row, arena_.d_kv_cache, v_cache, out_row,
                config.Lfm2KindIndex(l), row_pos, max_ctx, heads, kv_heads,
                head_dim, kShortSplits, arena_.d_lfm2_attn_partial,
                arena_.stream));
          }
        }
      } else if (kv_f16) {  // LFM2
        Lfm2Require(LaunchLfm2BatchedWriteKvF16(
            arena_.d_k, arena_.d_v, k_f16, v_f16, config.Lfm2KindIndex(l),
            start_pos, static_cast<std::uint32_t>(batch), max_ctx,
            static_cast<std::uint32_t>(kv), arena_.stream));
        Lfm2LaunchStatus attn_st{false, "lfm2 attention not run"};
        if ((Lfm2PfWmmaEnabled() || Lfm2PromptAttentionEnabled()) &&
            heads == 32U && kv_heads == 8U && head_dim == 64U) {
          attn_st = (Lfm2PromptAttentionEnabled()
                         ? LaunchLfm2PromptAttention64
                         : LaunchLfm2WmmaAttention64)(
              arena_.d_q, k_f16, v_f16, arena_.d_ssm_out,
              config.Lfm2KindIndex(l), start_pos,
              static_cast<std::uint32_t>(batch), max_ctx, arena_.stream);
          if (!attn_st.ok) {
            static bool wmma_logged = false;
            if (!wmma_logged) {
              wmma_logged = true;
              std::fprintf(stderr, "lfm2 wmma attention declined (%s)\n",
                           attn_st.error != nullptr ? attn_st.error : "?");
            }
          }
        }
        if (!attn_st.ok) {
          Lfm2Require(
              head_dim == 64U
                  ? LaunchLfm2PrefillAttentionF16(
                        arena_.d_q, k_f16, v_f16, arena_.d_ssm_out,
                        config.Lfm2KindIndex(l), start_pos,
                        static_cast<std::uint32_t>(batch), max_ctx, heads,
                        kv_heads, arena_.stream)
                  : Lfm2LaunchStatus{
                        false,
                        "lfm2 fp16 KV needs head_dim 64 (SUPERROC_LFM2_KV=fp32)"});
        }
      } else {  // LFM2 (fp32 reference cache)
      Lfm2Require(LaunchGlimmerBatchedWriteKv(
          arena_.d_k, arena_.d_v, arena_.d_kv_cache, v_cache,
          config.Lfm2KindIndex(l), start_pos,
          static_cast<std::uint32_t>(batch), max_ctx, kv_heads, head_dim,
          batch * kv, plane, arena_.stream));
      {  // LFM2
        // LFM2: the tiled kernel is head_dim 64 only.
        const Lfm2LaunchStatus lfm2_attn =
            head_dim == 64U
                ? LaunchLfm2PrefillAttention(
                      arena_.d_q, arena_.d_kv_cache, v_cache,
                      arena_.d_ssm_out, config.Lfm2KindIndex(l), start_pos,
                      static_cast<std::uint32_t>(batch), max_ctx, heads,
                      kv_heads, arena_.stream)
                : Lfm2LaunchStatus{false, "head_dim is not 64"};
        if (!lfm2_attn.ok) {
          static bool lfm2_attn_logged = false;  // LFM2 (log once)
          if (!lfm2_attn_logged) {
            lfm2_attn_logged = true;
            std::fprintf(stderr,
                         "lfm2 prefill attention declined (%s); Glimmer fallback\n",
                         lfm2_attn.error != nullptr ? lfm2_attn.error : "?");
          }
          Lfm2Require(LaunchGlimmerPrefillAttention(
              arena_.d_q, nullptr, arena_.d_kv_cache, v_cache,
              arena_.d_ssm_out, config.Lfm2KindIndex(l), start_pos,
              static_cast<std::uint32_t>(batch), 0, max_ctx, heads, kv_heads,
              head_dim, batch * attn, 0, plane, batch * attn,
              arena_.stream));
        }
      }
      }  // LFM2
      if (w8_mix) {  // LFM2 (as Glimmer does for attn_output)
        LaunchQuantizeActivationQ8_1FromFp32(
            arena_.d_ssm_out, arena_.d_scratch_q8_act, batch, attn,
            arena_.stream);
        Lfm2CheckGpu("lfm2moe prefill attn-out q8 failed");
        Lfm2ProjectQ8(arena_, layer.attn_output, arena_.d_scratch_q8_act,
                      arena_.d_attn_out, batch, H, attn);
      } else if (half_mix) {
        LaunchFloatToFp16(arena_.d_ssm_out, arena_.d_scratch_bf16, batch * attn,
                          arena_.stream);
        Lfm2CheckGpu("lfm2moe prefill attn f16 cast failed");
        Lfm2ProjectHalfRows(arena_, layer.attn_output, arena_.d_attn_out, batch,
                            H, attn);
      } else {
        LaunchFloatToBfloat16(arena_.d_ssm_out, bf16, batch * attn,
                              arena_.stream);
        Lfm2CheckGpu("lfm2moe prefill attn bf16 cast failed");
        Lfm2Project(arena_, layer.attn_output, arena_.d_ssm_out, bf16,
                    arena_.d_attn_out, batch, H, attn, weight_elems);
      }
    }
    if (half_ffn) {  // residual sum, norm and F16 rows in one pass
      LaunchBatchedRMSNormFp16(arena_.d_hidden, arena_.d_attn_out,
                               static_cast<const float*>(layer.ffn_norm.data),
                               arena_.d_hidden, arena_.d_scratch_bf16, batch, H,
                               eps, arena_.stream);
    } else {
      LaunchBatchedResidualAdd(arena_.d_hidden, arena_.d_attn_out,
                               arena_.d_hidden, batch, H, arena_.stream);
      Lfm2CheckGpu("lfm2moe prefill attn residual failed");
      LaunchBatchedRMSNorm(arena_.d_hidden,
                           static_cast<const float*>(layer.ffn_norm.data),
                           arena_.d_normed, bf16, batch, H, eps, arena_.stream);
    }
    Lfm2CheckGpu("lfm2moe prefill ffn norm failed");
    if (!layer.is_moe) {  // LFM2 dense lead layer (Glimmer FFN verbatim)
      if (w8_ffn) {
        LaunchQuantizeActivationQ8_1(bf16, arena_.d_scratch_q8_act, batch, H,
                                     arena_.stream);
        Lfm2CheckGpu("lfm2moe prefill ffn q8 failed");
        if (layer.ffn_gate.type == layer.ffn_up.type) {
          LaunchBatchedDualQuantGEMMPreQuantized(
              layer.ffn_gate.type, layer.ffn_gate.data, layer.ffn_up.data,
              arena_.d_scratch_q8_act, arena_.d_ffn_gate, arena_.d_ffn_up,
              batch, I, H, arena_.stream);
          Lfm2CheckGpu("lfm2moe prefill dual ffn gemm failed");
        } else {
          Lfm2ProjectQ8(arena_, layer.ffn_gate, arena_.d_scratch_q8_act,
                        arena_.d_ffn_gate, batch, I, H);
          Lfm2ProjectQ8(arena_, layer.ffn_up, arena_.d_scratch_q8_act,
                        arena_.d_ffn_up, batch, I, H);
        }
        LaunchBatchedFusedSwiGLUQuantizeQ8_1(
            arena_.d_ffn_gate, arena_.d_ffn_up, arena_.d_scratch_q8_act,
            batch, I, arena_.stream);
        Lfm2CheckGpu("lfm2moe prefill swiglu q8 failed");
        Lfm2ProjectQ8(arena_, layer.ffn_down, arena_.d_scratch_q8_act,
                      arena_.d_ffn_out, batch, H, I);
      } else if (auto* npu = npu_pass.Get();
                 half_ffn && npu &&
                 npu->FeedForward(l, arena_.d_scratch_bf16, arena_.d_ffn_gate,
                                  arena_.d_ffn_up, arena_.d_ffn_out, batch)) {
        Lfm2CheckGpu("lfm2 prefill NPU FFN failed");
      } else if (half_ffn) {
        Lfm2ProjectHalfRows(arena_, layer.ffn_gate, arena_.d_ffn_gate, batch, I,
                            H);
        Lfm2ProjectHalfRows(arena_, layer.ffn_up, arena_.d_ffn_up, batch, I, H);
        Lfm2Require(LaunchLfm2SwigluHalf(arena_.d_ffn_gate, arena_.d_ffn_up,
                                         arena_.d_scratch_bf16, batch * I,
                                         arena_.stream));
        Lfm2ProjectHalfRows(arena_, layer.ffn_down, arena_.d_ffn_out, batch, H,
                            I, true);
      } else {
        Lfm2Project(arena_, layer.ffn_gate, arena_.d_normed, bf16,
                    arena_.d_ffn_gate, batch, I, H, weight_elems);
        Lfm2Project(arena_, layer.ffn_up, arena_.d_normed, bf16,
                    arena_.d_ffn_up, batch, I, H, weight_elems);
        LaunchBatchedSwiGLUActivation(
            arena_.d_ffn_gate, arena_.d_ffn_up, arena_.d_ffn_act,
            batch == 1 ? nullptr : static_cast<void*>(bf16),
            batch * I, arena_.stream);
        Lfm2CheckGpu("lfm2moe prefill swiglu failed");
        Lfm2Project(arena_, layer.ffn_down, arena_.d_ffn_act, bf16,
                    arena_.d_ffn_out, batch, H, I, weight_elems);
      }
    } else {  // LFM2 MoE layer
      Lfm2Require(LaunchLfm2MoeRouteBatch(
          arena_.d_normed,
          static_cast<const float*>(layer.ffn_gate_inp.data),
          static_cast<const float*>(layer.exp_probs_b.data),
          static_cast<std::uint32_t>(H), n_expert,
          static_cast<std::uint32_t>(batch), n_used, arena_.d_moe_logits,
          arena_.d_moe_ids, arena_.d_moe_weights, arena_.stream));
      const bool lfm2_stock =
          !IsRocmFp4(layer.ffn_gate_exps.type) ||
          !IsRocmFp4(layer.ffn_up_exps.type) ||
          !IsRocmFp4(layer.ffn_down_exps.type);
      if (lfm2_stock) {
        const bool stock_helper_served =
            layer.ffn_gate_exps.type == layer.ffn_up_exps.type &&
            quant::StockExpertsTypeServed(layer.ffn_gate_exps.type, expert_ff,
                                          H) &&
            quant::StockExpertsTypeServed(layer.ffn_up_exps.type, expert_ff,
                                          H) &&
            quant::StockExpertsTypeServed(layer.ffn_down_exps.type, H,
                                          expert_ff);
        if (stock_helper_served) {
          std::string stock_error;
          if (!quant::StockExpertsEnsure(
                  &arena_.stock_experts, arena_.GetMaxBatch(), n_used,
                  n_expert, static_cast<std::uint32_t>(H),
                  static_cast<std::uint32_t>(expert_ff),
                  static_cast<std::uint32_t>(H),
                  static_cast<std::uint32_t>(expert_ff),
                  quant::StockActivation::kSwiGlu, arena_.stream,
                  &stock_error)) {
            throw std::runtime_error("lfm2moe stock experts failed: " +
                                     stock_error);
          }
          quant::StockExpertsRunArgs stock_args;
          stock_args.up.data = layer.ffn_up_exps.data;
          stock_args.up.type = layer.ffn_up_exps.type;
          stock_args.up.rows = expert_ff;
          stock_args.up.cols = H;
          stock_args.gate.data = layer.ffn_gate_exps.data;
          stock_args.gate.type = layer.ffn_gate_exps.type;
          stock_args.gate.rows = expert_ff;
          stock_args.gate.cols = H;
          stock_args.down.data = layer.ffn_down_exps.data;
          stock_args.down.type = layer.ffn_down_exps.type;
          stock_args.down.rows = H;
          stock_args.down.cols = expert_ff;
          stock_args.ids_device = arena_.d_moe_ids;
          stock_args.weights_device = arena_.d_moe_weights;
          stock_args.rows_device = arena_.d_normed;
          stock_args.rows = static_cast<std::uint32_t>(batch);
          stock_args.slots = n_used;
          stock_args.n_experts = n_expert;
          stock_args.out_device = arena_.d_ffn_out;
          stock_args.activation = quant::StockActivation::kSwiGlu;
          stock_args.stream = arena_.stream;
          if (!quant::StockExpertsRun(&arena_.stock_experts, stock_args,
                                      &stock_error)) {
            throw std::runtime_error("lfm2moe stock experts failed: " +
                                     stock_error);
          }
        } else {
        if (arena_.d_moe_gate_e == nullptr ||
            arena_.d_moe_up_e == nullptr ||
            arena_.d_moe_slot_y == nullptr ||
            arena_.d_moe_shexp_y == nullptr || arena_.d_moe_sig == nullptr) {
          throw std::runtime_error("lfm2moe prefill K-quant scratch missing");
        }
        if (hipMemsetAsync(arena_.d_moe_shexp_y, 0,
                            batch * H * sizeof(float),
                            arena_.stream) != hipSuccess ||
            hipMemsetAsync(arena_.d_moe_sig, 0, batch * sizeof(float),
                            arena_.stream) != hipSuccess) {
          throw std::runtime_error("lfm2moe prefill experts failed");
        }
        const int kq_gate = static_cast<int>(layer.ffn_gate_exps.type);
        const int kq_down = static_cast<int>(layer.ffn_down_exps.type);
        auto raw_by_type = [&](int qtype, const void* w, const float* x,
                               const int32_t* ids, float* out, int m, int k,
                               int ntok) -> int {
          switch (qtype) {
            case static_cast<int>(core::GgmlType::kQ4_K):
              return qfn_mmq_q4_K_moe_raw(w, x, ids, out, m, k, ntok, n_expert,
                                          n_used, arena_.stream);
            case static_cast<int>(core::GgmlType::kQ5_K):
              return qfn_mmq_q5_K_moe_raw(w, x, ids, out, m, k, ntok, n_expert,
                                          n_used, arena_.stream);
            case static_cast<int>(core::GgmlType::kQ6_K):
              return qfn_mmq_q6_K_moe_raw(w, x, ids, out, m, k, ntok, n_expert,
                                          n_used, arena_.stream);
            case static_cast<int>(core::GgmlType::kQ8_0):
              return qfn_mmq_q8_0_moe_raw(w, x, ids, out, m, k, ntok, n_expert,
                                          n_used, arena_.stream);
            default:
              return -1;
          }
        };
        for (std::size_t t0 = 0; t0 < batch; t0 += 512) {
          const int r = static_cast<int>(std::min<std::size_t>(512, batch - t0));
          const float* x_chunk = arena_.d_normed + t0 * H;
          const int32_t* ids_chunk =
              arena_.d_moe_ids + t0 * static_cast<std::size_t>(n_used);
          const float* w_chunk =
              arena_.d_moe_weights + t0 * static_cast<std::size_t>(n_used);
          if (r <= 8) {
            if (qfn_mmq_moe_gated_vec(
                    kq_gate, layer.ffn_gate_exps.data, layer.ffn_up_exps.data,
                    x_chunk, ids_chunk, arena_.d_moe_gate_e,
                    static_cast<int>(expert_ff), static_cast<int>(H), r,
                    static_cast<int>(n_expert), static_cast<int>(n_used),
                    arena_.stream) != 0) {
              throw std::runtime_error("lfm2moe prefill experts failed");
            }
            if (qfn_mmq_moe_vec(
                    kq_down, layer.ffn_down_exps.data, arena_.d_moe_gate_e,
                    ids_chunk, arena_.d_moe_slot_y, static_cast<int>(H),
                    static_cast<int>(expert_ff), r * static_cast<int>(n_used),
                    static_cast<int>(n_expert), 1, arena_.stream) != 0) {
              throw std::runtime_error("lfm2moe prefill experts failed");
            }
          } else {
            if (raw_by_type(kq_gate, layer.ffn_gate_exps.data, x_chunk,
                            ids_chunk, arena_.d_moe_gate_e,
                            static_cast<int>(expert_ff), static_cast<int>(H),
                            r) != 0) {
              throw std::runtime_error("lfm2moe prefill experts failed");
            }
            if (raw_by_type(kq_gate, layer.ffn_up_exps.data, x_chunk, ids_chunk,
                            arena_.d_moe_up_e, static_cast<int>(expert_ff),
                            static_cast<int>(H), r) != 0) {
              throw std::runtime_error("lfm2moe prefill experts failed");
            }
            LaunchBatchedSwiGLUActivation(
                arena_.d_moe_gate_e, arena_.d_moe_up_e, arena_.d_moe_gate_e,
                nullptr,
                static_cast<std::size_t>(r) * n_used * expert_ff,
                arena_.stream);
            const int down_ntok = r * static_cast<int>(n_used);
            int rc_down = -1;
            switch (kq_down) {
              case static_cast<int>(core::GgmlType::kQ4_K):
                rc_down = qfn_mmq_q4_K_moe_raw(
                    layer.ffn_down_exps.data, arena_.d_moe_gate_e, ids_chunk,
                    arena_.d_moe_slot_y, static_cast<int>(H),
                    static_cast<int>(expert_ff), down_ntok,
                    static_cast<int>(n_expert), 1, arena_.stream);
                break;
              case static_cast<int>(core::GgmlType::kQ5_K):
                rc_down = qfn_mmq_q5_K_moe_raw(
                    layer.ffn_down_exps.data, arena_.d_moe_gate_e, ids_chunk,
                    arena_.d_moe_slot_y, static_cast<int>(H),
                    static_cast<int>(expert_ff), down_ntok,
                    static_cast<int>(n_expert), 1, arena_.stream);
                break;
              case static_cast<int>(core::GgmlType::kQ6_K):
                rc_down = qfn_mmq_q6_K_moe_raw(
                    layer.ffn_down_exps.data, arena_.d_moe_gate_e, ids_chunk,
                    arena_.d_moe_slot_y, static_cast<int>(H),
                    static_cast<int>(expert_ff), down_ntok,
                    static_cast<int>(n_expert), 1, arena_.stream);
                break;
              case static_cast<int>(core::GgmlType::kQ8_0):
                rc_down = qfn_mmq_q8_0_moe_raw(
                    layer.ffn_down_exps.data, arena_.d_moe_gate_e, ids_chunk,
                    arena_.d_moe_slot_y, static_cast<int>(H),
                    static_cast<int>(expert_ff), down_ntok,
                    static_cast<int>(n_expert), 1, arena_.stream);
                break;
              default:
                rc_down = -1;
                break;
            }
            if (rc_down != 0) {
              throw std::runtime_error("lfm2moe prefill experts failed");
            }
          }
          if (LaunchQwenMoeCombineSlots(
                  arena_.d_moe_slot_y, w_chunk,
                  arena_.d_moe_shexp_y + t0 * H, arena_.d_moe_sig + t0,
                  static_cast<int>(n_used), static_cast<int>(H), r,
                  arena_.d_ffn_out + t0 * H, arena_.stream) != 0) {
            throw std::runtime_error("lfm2moe prefill combine failed");
          }
        }
        }
      } else {
        bool expert_y_written = false;
        if (experts_f16 && batch >= kF16ExpertRows &&
            layer.ffn_gate_exps.type == layer.ffn_up_exps.type &&
            layer.ffn_gate_exps.type == layer.ffn_down_exps.type) {
          const int f16_rc = LaunchQwenMoeRoutedF16(
              static_cast<int>(layer.ffn_gate_exps.type),
              layer.ffn_gate_exps.data, layer.ffn_up_exps.data,
              layer.ffn_down_exps.data, arena_.d_normed, arena_.d_moe_ids,
              arena_.d_moe_weights, static_cast<int>(batch),
              static_cast<int>(n_used), static_cast<int>(n_expert),
              static_cast<int>(H), static_cast<int>(expert_ff),
              arena_.d_ffn_out, arena_.stream);
          if (f16_rc == 0) {
            expert_y_written = true;
          } else if (f16_rc != 1) {
            throw QwenMoePassError("lfm2moe F16 routed experts failed", f16_rc);
          }
        }
        if (!expert_y_written &&
            LaunchKatMoeRoutedGrouped(
                static_cast<int>(layer.ffn_gate_exps.type),
                layer.ffn_gate_exps.data, layer.ffn_up_exps.data,
                layer.ffn_down_exps.data, arena_.d_normed, arena_.d_moe_ids,
                arena_.d_moe_weights, static_cast<int>(batch),
                static_cast<int>(n_used), static_cast<int>(n_expert),
                static_cast<int>(H), static_cast<int>(expert_ff),
                arena_.d_ffn_out, arena_.stream) != 0) {
          throw std::runtime_error("lfm2moe grouped prefill experts failed");
        }
      }
    }
    LaunchBatchedResidualAdd(arena_.d_hidden, arena_.d_ffn_out,
                             arena_.d_hidden, batch, H, arena_.stream);
    Lfm2CheckGpu("lfm2moe prefill ffn residual failed");
    if (capture_prompt_hidden_ && target_layer_count > 0) {
      if (const auto tap = arena_.GetTargetLayerCaptureIndex(l);
          tap.has_value()) {
        float* destination = h_prompt_hidden_.data() +
                             prompt_capture_offset + (*tap * H);
        if (hipMemcpy2DAsync(
                destination, target_layer_count * H * sizeof(float),
                arena_.d_hidden, H * sizeof(float), H * sizeof(float),
                batch, hipMemcpyDeviceToHost, arena_.stream) != hipSuccess) {
          throw std::runtime_error("lfm2 target-layer tap copy failed");
        }
      }
    }
  }
  lfm2_npu::Finish(npu_pass);
  if (took_short_split) {
    ++lfm2_short_split_passes_;
  }

  if (checkpoint_rows != 0) {
    // Runs ahead of the final token's head, whose logits stay readable
    // below: the boundary row's logits and its argmax, the way the Qwen
    // pass keeps them.
    const float* ckpt_hidden = arena_.d_hidden + (checkpoint_rows - 1) * H;
    LaunchRMSNorm(ckpt_hidden,
                  static_cast<const float*>(weights_.output_norm.data),
                  arena_.d_normed, H, eps, arena_.stream);
    LaunchGEMV(weights_.output.data, weights_.output.type, arena_.d_normed,
               arena_.d_logits, config.vocab_size, H, arena_.stream);
    // LFM2: NO scale/softcap call.
    LaunchBatchedGPUArgmax(
        arena_.d_logits, reinterpret_cast<std::uint32_t*>(arena_.d_alpha_buf),
        1, config.vocab_size,
        std::span<float>(arena_.d_ffn_out, arena_.GetMaxBatch() * H),
        arena_.stream);
    h_prompt_checkpoint_logits_.resize(config.vocab_size);
    std::uint32_t checkpoint_token = 0;
    if (hipMemcpyAsync(h_prompt_checkpoint_logits_.data(), arena_.d_logits,
                       config.vocab_size * sizeof(float),
                       hipMemcpyDeviceToHost, arena_.stream) != hipSuccess ||
        hipMemcpyAsync(&checkpoint_token, arena_.d_alpha_buf,
                       sizeof(std::uint32_t), hipMemcpyDeviceToHost,
                       arena_.stream) != hipSuccess) {
      throw std::runtime_error("lfm2moe prompt checkpoint logits failed");
    }
    if (hipStreamSynchronize(arena_.stream) != hipSuccess) {
      throw std::runtime_error("lfm2moe prompt checkpoint sync failed");
    }
    prompt_checkpoint_frontier_ =
        CheckedSampleToken(checkpoint_token, config.vocab_size);
  }

  // LFM2: tail exactly as Glimmer's but WITHOUT the scale/softcap call.
  last_hidden_offset_ = (batch - 1) * H;
  if (!compute_logits) {
    if (hipStreamSynchronize(arena_.stream) != hipSuccess) {
      throw std::runtime_error("lfm2moe prefill synchronize failed");
    }
    return 0;
  }
  const float* final_hidden = arena_.d_hidden + last_hidden_offset_;
  LaunchRMSNorm(final_hidden,
                static_cast<const float*>(weights_.output_norm.data),
                arena_.d_normed, H, eps, arena_.stream);
  LaunchGEMV(weights_.output.data, weights_.output.type, arena_.d_normed,
             arena_.d_logits, config.vocab_size, H, arena_.stream);
  // LFM2: NO scale/softcap call.
  LaunchBatchedGPUArgmax(
      arena_.d_logits, reinterpret_cast<std::uint32_t*>(arena_.d_alpha_buf),
      1, config.vocab_size,
      std::span<float>(arena_.d_ffn_out, arena_.GetMaxBatch() * H),
      arena_.stream);
  std::uint32_t next_token_id = 0;
  if (hipMemcpyAsync(&next_token_id, arena_.d_alpha_buf,
                     sizeof(std::uint32_t), hipMemcpyDeviceToHost,
                     arena_.stream) != hipSuccess ||
      hipStreamSynchronize(arena_.stream) != hipSuccess) {
    throw std::runtime_error("lfm2moe prefill token read failed");
  }
  return CheckedSampleToken(next_token_id, config.vocab_size);
}

void QwenGpuExecutor::MaterializeLfm2RowLogits(std::size_t row) {
  CheckReset();
  last_kept_.Clear();
  const auto& config = weights_.config;
  if (!config.lfm2) {
    throw std::runtime_error("lfm2 row logits called for a non-lfm2 config");
  }
  if (row >= arena_.GetMaxBatch()) {
    throw std::runtime_error("lfm2 row logits row is past the batch");
  }
  const std::size_t hidden = config.hidden_size;
  const float* src = arena_.d_hidden + row * hidden;
  LaunchRMSNorm(src, static_cast<const float*>(weights_.output_norm.data),
                arena_.d_normed, hidden, config.norm_eps_pre, arena_.stream);
  LaunchGEMV(weights_.output.data, weights_.output.type, arena_.d_normed,
             arena_.d_logits, config.vocab_size, hidden, arena_.stream);
  // LFM2: NO scale/softcap call.
  if (hipStreamSynchronize(arena_.stream) != hipSuccess) {
    throw std::runtime_error("lfm2 row logits synchronize failed");
  }
}

}  // namespace superroc::hip
#endif  // defined(ENGINE_ENABLE_HIP)
