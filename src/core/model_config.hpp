#ifndef SUPERROC_CORE_MODEL_CONFIG_HPP_
#define SUPERROC_CORE_MODEL_CONFIG_HPP_

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <string>
#include <string_view>

namespace superroc::core {

/// GLIMMER: attention output gate is a separate GEMV, not the fused 2× q|gate.
enum class AttnGateMode : std::uint8_t { kFused = 0, kSeparate = 1 };

/// GLIMMER: NORM rotates consecutive pairs. Qwen stays NEOX.
enum class RopeVariant : std::uint8_t { kNeox = 0, kNorm = 1 };

/// Unified architectural configuration parsed dynamically from GGUF metadata or
/// JSON.
struct ModelConfig {
  std::string architecture{"qwen35"};
  std::string model_name{"qwen3.5-4b-text"};
  std::uint32_t num_layers{36};  ///< Main transformer layers, excluding MTP.
  std::uint32_t hidden_size{2560};
  std::uint32_t intermediate_size{9728};  ///< 17408 for Qwen3.8-27B.
  std::uint32_t num_attention_heads{16};
  std::uint32_t num_key_value_heads{4};
  std::uint32_t head_dim{256};
  std::uint32_t vocab_size{248320};  ///< 248320 for Qwen3.5/3.8
  std::uint32_t context_length{32768};
  std::uint32_t full_attention_interval{
      4};  ///< 3 linear attention + 1 full attention
  std::uint32_t mtp_num_layers{1};
  std::uint32_t ssm_conv_kernel{4};
  std::uint32_t ssm_state_size{128};
  std::uint32_t ssm_group_count{16};
  std::uint32_t ssm_time_step_rank{32};
  std::uint32_t ssm_inner_size{4096};
  std::uint32_t rotary_dim{64};
  float rope_theta{10000000.0F};
  float rope_scale{1.0F};
  bool is_text_only{true};
  // KAT: qwen35moe routed experts. is_moe is true when expert_count > 0.
  // intermediate_size stays at its default when feed_forward_length is absent.
  std::uint32_t expert_count{0};
  // Routed experts per token in the trunk: the file's count, or fewer with
  // SUPERROC_ROUTED_EXPERTS.
  std::uint32_t expert_used_count{0};
  // The file's own count, when the reader set it. Routed weights keep their
  // share of it, and a draft head routes it.
  std::uint32_t expert_used_file{0};
  [[nodiscard]] std::uint32_t ExpertsInFile() const {
    return expert_used_file != 0 ? expert_used_file : expert_used_count;
  }
  std::uint32_t expert_feed_forward_length{0};
  std::uint32_t expert_shared_feed_forward_length{0};
  bool is_moe{false};

  // GLIMMER: default-off. Qwen leaves these at the defaults below.
  bool attention_only{false};
  AttnGateMode attn_gate_mode{AttnGateMode::kFused};
  RopeVariant rope_variant{RopeVariant::kNeox};
  float norm_eps_pre{1.0e-6F};
  float norm_eps_post{1.0e-8F};
  /// 1 = SWA layer (RoPE on, window = swa_window). 0 = full attention, NoPE.
  std::array<std::uint8_t, 128> use_rope{};
  std::uint32_t swa_window{0};
  float logit_scale{1.0F};
  float final_softcap{0.0F};
  // LFM2: default-off. LiquidAI lfm2moe on the qwen chassis (short-conv + GQA
  // attention, sigmoid-routed MoE).
  bool lfm2{false};
  /// LFM2: 1 = attention layer, 0 = short-conv layer (head_count_kv[i] > 0).
  std::array<std::uint8_t, 128> lfm2_attn{};
  /// LFM2: ordinal of the layer within its kind. Attention layers index the KV
  /// cache with it, conv layers index the conv state with it.
  std::array<std::uint8_t, 128> lfm2_kind_index{};
  /// LFM2: layers [0, dense_lead_layers) use the dense SwiGLU FFN; the rest are
  /// MoE.
  std::uint32_t dense_lead_layers{0};
  /// LFM2: short-conv kernel length (GGUF shortconv.l_cache). The state keeps
  /// l_cache - 1 columns.
  std::uint32_t shortconv_l_cache{0};
  /// LFM2: sigmoid router; selection adds exp_probs_b; weights are the unbiased
  /// scores normalized over the top-k.
  bool moe_sigmoid_bias{false};
  /// Flint: RecursiveSI/flint on the qwen chassis (sliding/NoPE GQA, sigmoid
  /// MoE, attention sinks).
  bool flint{false};
  /// MiniCPM5 MoE (minicpm5_moe): runs on the Flint chassis (flint is also
  /// true) with full causal attention + RoPE in every layer (swa_window 0),
  /// no q/k norm, no sinks, a separate sigmoid output gate (attn_gate) before
  /// attn_output, and routed weights scaled by expert_weights_scale.
  bool minicpm5{false};
  /// North Mini Code (cohere2moe): runs on the Flint chassis (flint is also
  /// true) with a parallel block (one norm per layer; attention and FFN read
  /// the same normed input), RoPE in every layer, swa_window on the windowed
  /// layers only (swa_pattern), no q/k norm, no sinks, no attention gate, no
  /// router bias, no shared expert, and sigmoid top-k weights that are not
  /// renormalised.
  bool cohere2moe{false};
  /// North Mini Code: 1 = windowed layer (window swa_window), 0 = full
  /// attention. RoPE applies in every layer, so this pattern is separate
  /// from use_rope. Empty (all zero) on every other family.
  std::array<std::uint8_t, 128> swa_pattern{};
  /// Flint: per-head softmax sinks (`blk.N.attn_sinks`) participate in
  /// decode/prefill softmax.
  bool attn_sinks{false};
  /// Llama: plain dense transformer (GQA + SwiGLU in every layer, full causal
  /// attention, adjacent-pair RoPE, untied output).
  bool llama{false};
  /// Inkling 2 (inkling2_loop): relative-bias attention without RoPE, short
  /// causal convs, sigmoid-routed MoE in every layer and a re-entered core
  /// whose cache slots share the physical layers' weights.
  bool inkling2{false};
  /// Inkling 2: the real vocabulary size. `vocab_size` is the padded width of
  /// token_embd/output; the tokenizer carries `vocab_size_unpadded` entries and
  /// sampling must never index past it.
  std::uint32_t vocab_size_unpadded{0};
  /// Inkling 2: relative-bias dims per head (attention.relative_length) and
  /// table extent (attention.relative_extent). The table column at the extent
  /// index is the zero padding column.
  std::uint32_t relative_dims{0};
  std::uint32_t relative_extent{0};
  /// Inkling 2: distances clip into [0, relative_clip] before the table lookup.
  float relative_clip{0.0F};
  /// Inkling 2: QK L2 clip applied to every query/key pair.
  float qk_clip{0.0F};
  /// Inkling 2: full-attention layers scale q and r by
  /// tau = 1 + log_scale_alpha * log(max(1, (pos + 1) / log_scale_floor)).
  float log_scale_alpha{0.0F};
  float log_scale_floor{0.0F};
  /// Inkling 2: short-conv width (shortconv.l_cache). The per-slot conv state
  /// keeps width - 1 columns.
  std::uint32_t conv_width{0};
  /// Inkling 2: the sigmoid router's normalized top-k weights scale by this.
  float expert_weights_scale{0.0F};
  /// Inkling 2: SITU activation beta*tanh(g/beta)*sigmoid(g) * lb*tanh(u/lb).
  float situ_beta{0.0F};
  float situ_linear_beta{0.0F};
  /// Inkling 2: block starts (every mix_block_size slots) mix their outputs.
  std::uint32_t mix_block_size{0};
  /// Inkling 2: the re-entered core. Physical layers [loop_start, loop_end)
  /// run loop_count times, each pass its own KV and conv state, controlled by
  /// `loop_gate_rank` cross-pass gates. `loop_varying` would let the passes
  /// differ; the target files carry false and are refused while true.
  std::uint32_t loop_start{0};
  std::uint32_t loop_end{0};
  std::uint32_t loop_count{0};
  std::uint32_t loop_gate_rank{0};
  bool loop_varying{false};

  /// Inkling 2: cache slots the sequence walks: the physical layers plus
  /// loop_count - 1 further passes over the re-entered core.
  [[nodiscard]] constexpr std::uint32_t LoopSlotCount() const noexcept {
    if (!inkling2 || loop_count < 2) {
      return num_layers;
    }
    return num_layers + (loop_count - 1) * (loop_end - loop_start);
  }
  /// Inkling 2: the physical layer a cache slot runs (weights are shared).
  [[nodiscard]] constexpr std::uint32_t LoopPhysicalLayer(
      std::uint32_t slot) const noexcept {
    return slot < num_layers
               ? slot
               : loop_start + (slot - num_layers) % (loop_end - loop_start);
  }
  /// Inkling 2: true for a sliding-window (local) slot. `use_rope` carries the
  /// sliding_window_pattern; RoPE itself is never applied (rotary_dim is 0).
  [[nodiscard]] constexpr bool LayerIsInklingSwa(
      std::uint32_t layer) const noexcept {
    return inkling2 && layer < use_rope.size() && use_rope[layer] != 0;
  }

  /// True when this config has a tested cross-session batched decode path in
  /// the Qwen-chassis runner (`QwenGpuExecutor::ForwardTokenBatch`): only the
  /// plain Qwen hybrid chassis. Inkling 2, LFM2, Flint, Llama and Glimmer's
  /// attention-only path decode through their own single-session kernels, so
  /// the server must keep them serial; a batched request there enters the
  /// Qwen-only path and page-faults the GPU.
  [[nodiscard]] constexpr bool HasBatchedDecodePath() const noexcept {
    return !inkling2 && !lfm2 && !flint && !llama && !attention_only;
  }

  [[nodiscard]] constexpr std::uint32_t AttentionSize() const noexcept {
    const std::uint64_t n =
        static_cast<std::uint64_t>(num_attention_heads) * head_dim;
    return n > 0xFFFFFFFFULL ? 0U : static_cast<std::uint32_t>(n);
  }

  [[nodiscard]] constexpr std::uint32_t FullAttentionLayerCount()
      const noexcept {
    if (flint || llama) {
      return num_layers;
    }
    if (lfm2) {
      std::uint32_t n = 0;
      for (std::uint32_t i = 0; i < num_layers && i < lfm2_attn.size(); ++i)
        n += lfm2_attn[i] != 0 ? 1U : 0U;
      return n;
    }
    return full_attention_interval == 0 ? 0
                                        : num_layers / full_attention_interval;
  }

  [[nodiscard]] constexpr std::uint32_t SsmLayerCount() const noexcept {
    return num_layers - FullAttentionLayerCount();
  }

  /// Dense state index for a recurrent transformer layer.
  [[nodiscard]] constexpr std::uint32_t SsmLayerIndex(
      std::uint32_t layer) const noexcept {
    if (lfm2)
      return Lfm2KindIndex(layer);
    return full_attention_interval == 0
               ? layer
               : layer - layer / full_attention_interval;
  }

  [[nodiscard]] constexpr std::uint32_t SsmValueSize() const noexcept {
    return ssm_time_step_rank == 0 ? 0 : ssm_inner_size / ssm_time_step_rank;
  }

  [[nodiscard]] constexpr std::uint32_t SsmQkvSize() const noexcept {
    return (2 * ssm_group_count * ssm_state_size) + ssm_inner_size;
  }

  /// GLIMMER: pattern true means RoPE + sliding window. False means NoPE.
  [[nodiscard]] constexpr bool LayerUsesRope(
      std::uint32_t layer) const noexcept {
    return layer < use_rope.size() && use_rope[layer] != 0;
  }

  /// GLIMMER: 0 means full (unwindowed) attention.
  [[nodiscard]] constexpr std::uint32_t LayerSwaWindow(
      std::uint32_t layer) const noexcept {
    if (cohere2moe) {
      return layer < swa_pattern.size() && swa_pattern[layer] != 0 ? swa_window
                                                                   : 0U;
    }
    return LayerUsesRope(layer) ? swa_window : 0U;
  }

  /// GLIMMER: compact KV layout applies only to the attention-only model.
  /// Other families sharing the arena keep max_context rows per layer.
  [[nodiscard]] constexpr bool UsesCompactKvLayout() const noexcept {
    return attention_only;
  }

  /// GLIMMER: rows the KV plane holds for one layer. A sliding-window layer
  /// keeps W rows as a ring when W < max_context; every other layer keeps
  /// max_context rows.
  [[nodiscard]] constexpr std::uint32_t LayerKvRows(
      std::uint32_t layer, std::uint32_t max_context) const noexcept {
    if (!UsesCompactKvLayout()) {
      return max_context;
    }
    const std::uint32_t window = LayerSwaWindow(layer);
    return window != 0U && window < max_context ? window : max_context;
  }

  /// GLIMMER: true when this layer's KV rows are addressed as a ring
  /// (slot = pos % W) instead of linearly.
  [[nodiscard]] constexpr bool LayerKvRing(
      std::uint32_t layer, std::uint32_t max_context) const noexcept {
    if (!UsesCompactKvLayout()) {
      return false;
    }
    const std::uint32_t window = LayerSwaWindow(layer);
    return window != 0U && window < max_context;
  }

  /// GLIMMER: slot for absolute position `pos` on `layer`: ring layers wrap
  /// at their stored row count, every other layer stays linear.
  [[nodiscard]] constexpr std::uint32_t LayerKvSlot(
      std::uint32_t layer, std::uint32_t pos,
      std::uint32_t max_context) const noexcept {
    const std::uint32_t rows = LayerKvRows(layer, max_context);
    if (rows == 0U) {
      return 0U;
    }
    return LayerKvRing(layer, max_context) ? pos % rows : pos;
  }

  /// FLINT mirrored ring: true for a Flint-family config with at least one
  /// sliding-window layer. Cohere 2 MoE runs on the Flint chassis (flint is
  /// also true) and reports its windows through the same LayerSwaWindow, so
  /// it is covered; MiniCPM5 has no windowed layer and stays linear.
  [[nodiscard]] constexpr bool UsesMirroredKvRing() const noexcept {
    if (!flint) {
      return false;
    }
    for (std::uint32_t layer = 0; layer < num_layers; ++layer) {
      if (LayerSwaWindow(layer) != 0U) {
        return true;
      }
    }
    return false;
  }

  /// The matrix-unit attention reader deals the keys in runs of 128 positions,
  /// counted from position 0, to its blocks in turn: 40 blocks shared by the KV
  /// heads, at most 16 a head (flint_matrix_attention.hip checks the numbers).
  static constexpr std::uint32_t kAttentionRunKeys = 128U;
  static constexpr std::uint32_t kAttentionRunBlocks = 40U;
  static constexpr std::uint32_t kAttentionRunBlocksPerHead = 16U;

  /// FLINT mirrored ring half-width R: window + largest prompt chunk, rounded
  /// up to 256 and to whole turns of the reader's blocks. A slot then falls to
  /// the block its position falls to, the sums are added in the same order,
  /// and a reply has the bits of the linear layout. Returns 0 when the layer
  /// stays linear: no windowed layer, or 2R >= max_context so the whole
  /// context already fits in a linear pass.
  [[nodiscard]] constexpr std::uint32_t MirroredRingRows(
      std::uint32_t max_context, std::uint32_t max_batch) const noexcept {
    if (!UsesMirroredKvRing() || swa_window == 0U) {
      return 0U;
    }
    std::uint64_t ring = static_cast<std::uint64_t>(swa_window) + max_batch;
    std::uint64_t unit = 256U;
    if (num_key_value_heads != 0U) {
      const std::uint64_t kv = num_key_value_heads;
      const std::uint64_t blocks = std::min<std::uint64_t>(
          (kAttentionRunBlocks + kv - 1U) / kv, kAttentionRunBlocksPerHead);
      unit = std::lcm(unit, blocks * kAttentionRunKeys);
    }
    ring = (ring + unit - 1U) / unit * unit;
    if (ring == 0U || ring > 0x7FFFFFFFULL) {
      return 0U;
    }
    const std::uint32_t half = static_cast<std::uint32_t>(ring);
    if (static_cast<std::uint64_t>(half) * 2U >= max_context) {
      return 0U;
    }
    return half;
  }

  /// FLINT mirrored-ring linear base for a pass over [p0, p0 + b) with
  /// b <= R - window. `rows` is the layer's stored row count (2R when ringed,
  /// max_context when linear), `window` the layer window, `ring` R (0 keeps
  /// the linear layout of today). A window layer holds 2R rows; position p
  /// lives in slot p % R and in slot p % R + R, so a pass reads one linear
  /// [base, base + b) piece: p0 while nothing has wrapped yet, else the
  /// wrapped start s0 = p0 % R when it still covers the window, else s0 + R.
  /// Callers guarantee b <= R - window, hence p0 < R implies p0 + b <= 2R and
  /// the base needs no `b` argument.
  [[nodiscard]] static constexpr std::uint32_t MirroredRingBase(
      std::uint32_t p0, std::uint32_t rows, std::uint32_t window,
      std::uint32_t ring) noexcept {
    if (ring == 0U || rows != 2U * ring) {
      return p0;
    }
    if (p0 < ring) {
      return p0;
    }
    const std::uint32_t s0 = p0 % ring;
    return s0 >= window ? s0 : s0 + ring;
  }

  /// LFM2: true for an attention layer of an lfm2 config.
  [[nodiscard]] constexpr bool LayerIsLfm2Attention(
      std::uint32_t layer) const noexcept {
    return lfm2 && layer < lfm2_attn.size() && lfm2_attn[layer] != 0;
  }
  /// LFM2: ordinal within the layer's kind (KV slot for attention, conv-state
  /// slot for conv).
  [[nodiscard]] constexpr std::uint32_t Lfm2KindIndex(
      std::uint32_t layer) const noexcept {
    return layer < lfm2_kind_index.size() ? lfm2_kind_index[layer] : 0U;
  }
  /// LFM2: floats of conv state per conv layer: (l_cache - 1) columns of
  /// hidden_size.
  [[nodiscard]] constexpr std::size_t Lfm2ConvStateFloats() const noexcept {
    return shortconv_l_cache < 2
               ? 0
               : static_cast<std::size_t>(shortconv_l_cache - 1) * hidden_size;
  }

  /// Returns true if this configuration conforms to the Qwen3.5/3.8 repeating
  /// block structure, or to the muse-glimmer attention-only block.
  [[nodiscard]] constexpr bool IsValidQwen() const noexcept {
    // Llama: plain dense geometry. Every layer is full causal attention, the
    // FFN is dense SwiGLU, RoPE rotates adjacent pairs and the output head is
    // untied.
    if (llama) {
      return num_layers > 0 && num_layers <= use_rope.size() &&
             hidden_size > 0 && intermediate_size > 0 &&
             num_attention_heads > 0 && num_key_value_heads > 0 &&
             num_key_value_heads <= num_attention_heads &&
             (num_attention_heads % num_key_value_heads) == 0 &&
             AttentionSize() > 0 && vocab_size > 0 && rotary_dim == head_dim &&
             (rotary_dim % 2) == 0 && norm_eps_pre > 0.0F &&
             rope_theta > 0.0F && context_length > 0 &&
             full_attention_interval == 1 &&
             rope_variant == RopeVariant::kNorm && !is_moe && !flint && !lfm2 &&
             !attention_only && is_text_only;
    }
    if (flint) {
      const bool ffn_ok =
          cohere2moe ? (is_moe && expert_count > 0 && expert_used_count > 0 &&
                        expert_used_count <= expert_count &&
                        expert_feed_forward_length > 0 &&
                        expert_shared_feed_forward_length == 0 &&
                        dense_lead_layers > 0 &&
                        dense_lead_layers < num_layers && !moe_sigmoid_bias)
                     : (is_moe && expert_count > 0 && expert_used_count > 0 &&
                        expert_used_count <= expert_count &&
                        expert_feed_forward_length > 0 &&
                        expert_shared_feed_forward_length > 0 &&
                        dense_lead_layers > 0 &&
                        dense_lead_layers < num_layers && moe_sigmoid_bias);
      const bool attn_ok =
          cohere2moe ? (swa_window > 0 && !attn_sinks &&
                        attn_gate_mode == AttnGateMode::kFused &&
                        expert_weights_scale == 1.0F)
          : minicpm5 ? (swa_window == 0 && !attn_sinks &&
                        attn_gate_mode == AttnGateMode::kSeparate &&
                        expert_weights_scale > 0.0F)
                     : (swa_window > 0 && attn_sinks);
      return num_layers > 0 && num_layers <= use_rope.size() &&
             hidden_size > 0 && head_dim > 0 && intermediate_size > 0 &&
             num_attention_heads > 0 && num_key_value_heads > 0 &&
             num_key_value_heads <= num_attention_heads &&
             (num_attention_heads % num_key_value_heads) == 0 &&
             AttentionSize() > 0 && vocab_size > 0 && ffn_ok &&
             rotary_dim == head_dim && (rotary_dim % 2) == 0 &&
             (cohere2moe ? rope_variant == RopeVariant::kNorm
                         : rope_variant == RopeVariant::kNeox) &&
             attn_ok && norm_eps_pre > 0.0F && rope_theta > 0.0F &&
             context_length > 0 && is_text_only;
    }
    // Inkling 2: own structural rule. No RoPE (rotary_dim 0), relative-bias
    // attention, short convs, MoE in every physical layer, and a re-entered
    // core whose slot count stays inside the fixed arrays.
    if (inkling2) {
      const bool loop_ok = !loop_varying && loop_gate_rank > 0 &&
                           loop_start > 0 && loop_start < loop_end &&
                           loop_end <= num_layers && mix_block_size > 0 &&
                           (loop_start % mix_block_size) == 0 &&
                           (loop_end % mix_block_size) == 0 &&
                           LoopSlotCount() <= use_rope.size();
      // Route score tables are 256 wide (kInkling2RouterMaxExperts). A wider
      // count would read off the end of that table.
      const bool ffn_ok =
          is_moe && expert_count > 0 && expert_count <= 256 &&
          expert_used_count > 0 && expert_used_count <= expert_count &&
          expert_feed_forward_length > 0 &&
          expert_shared_feed_forward_length == 0 && moe_sigmoid_bias &&
          attn_sinks && expert_weights_scale > 0.0F && situ_beta > 0.0F &&
          situ_linear_beta > 0.0F;
      return num_layers > 0 && num_layers <= use_rope.size() &&
             hidden_size > 0 && head_dim > 0 && intermediate_size > 0 &&
             num_attention_heads > 0 && num_key_value_heads > 0 &&
             num_key_value_heads <= num_attention_heads &&
             (num_attention_heads % num_key_value_heads) == 0 &&
             AttentionSize() > 0 && vocab_size > 0 && vocab_size_unpadded > 0 &&
             vocab_size_unpadded <= vocab_size && ffn_ok && loop_ok &&
             rotary_dim == 0 && swa_window > 0 && relative_dims > 0 &&
             relative_extent > 0 && relative_clip > 0.0F && qk_clip > 0.0F &&
             log_scale_alpha >= 0.0F && log_scale_floor > 0.0F &&
             conv_width >= 2 && mix_block_size > 0 && norm_eps_pre > 0.0F &&
             context_length > 0 && final_softcap > 0.0F && is_text_only;
    }
    // LFM2: own structural rule; the interval-4 / DeltaNet rule below does not
    // apply.
    if (lfm2) {
      // Super Roc: lfm2 (dense: every layer SwiGLU) or lfm2moe (MoE after
      // dense_lead_layers).
      const bool ffn_ok =
          is_moe ? (expert_count > 0 && expert_count <= 256 &&
                    expert_used_count > 0 && expert_used_count <= 8 &&
                    expert_used_count <= expert_count &&
                    expert_feed_forward_length > 0 &&
                    expert_shared_feed_forward_length == 0 &&
                    dense_lead_layers < num_layers && moe_sigmoid_bias)
                 : (expert_count == 0 && expert_used_count == 0 &&
                    dense_lead_layers == num_layers && !moe_sigmoid_bias);
      return num_layers > 0 && num_layers <= lfm2_attn.size() &&
             hidden_size > 0 && head_dim > 0 && intermediate_size > 0 &&
             num_attention_heads > 0 && num_key_value_heads > 0 &&
             num_key_value_heads <= num_attention_heads &&
             (num_attention_heads % num_key_value_heads) == 0 &&
             AttentionSize() == hidden_size && vocab_size > 0 && ffn_ok &&
             shortconv_l_cache >= 2 && shortconv_l_cache <= 8 &&
             FullAttentionLayerCount() > 0 &&
             FullAttentionLayerCount() < num_layers && rotary_dim == head_dim &&
             (rotary_dim % 2) == 0 && norm_eps_pre > 0.0F &&
             rope_theta > 0.0F && rope_theta < 3.0e38F && context_length > 0 &&
             is_text_only && ssm_conv_kernel == shortconv_l_cache - 1 &&
             SsmQkvSize() == hidden_size && ssm_state_size == 0;
    }
    // GLIMMER: 52 all-attention layers must not take the interval-4 / SSM rule.
    if (attention_only) {
      return head_dim > 0 && num_layers > 0 && num_layers <= use_rope.size() &&
             hidden_size > 0 && intermediate_size > 0 &&
             num_attention_heads > 0 && num_key_value_heads > 0 &&
             vocab_size > 0 &&
             (num_attention_heads % num_key_value_heads) == 0 &&
             full_attention_interval == 1 && rotary_dim > 0 &&
             (rotary_dim % 2) == 0 && rotary_dim <= head_dim && is_text_only &&
             swa_window > 0 && norm_eps_pre > 0.0F && norm_eps_post > 0.0F &&
             attn_gate_mode == AttnGateMode::kSeparate &&
             rope_variant == RopeVariant::kNorm && logit_scale != 0.0F &&
             ssm_time_step_rank > 0;
    }
    // KAT: a MoE trunk has no dense feed_forward_length. Require the expert
    // sizes instead of intermediate_size, which stays at the struct default.
    const bool ffn_ok = is_moe ? (expert_count > 0 && expert_used_count > 0 &&
                                  expert_used_count <= expert_count &&
                                  expert_feed_forward_length > 0 &&
                                  expert_shared_feed_forward_length > 0)
                               : (intermediate_size > 0);
    return head_dim > 0 && num_layers > 0 && hidden_size > 0 && ffn_ok &&
           num_attention_heads > 0 && num_key_value_heads > 0 &&
           num_key_value_heads <= num_attention_heads &&
           (num_attention_heads % num_key_value_heads) == 0 &&
           num_layers <= 512 && vocab_size > 0 &&
           full_attention_interval == 4 &&
           (num_layers % full_attention_interval) == 0 && rotary_dim > 0 &&
           rotary_dim <= head_dim && (rotary_dim % 2) == 0 &&
           ssm_conv_kernel == 4 && ssm_state_size == 128 &&
           ssm_group_count > 0 && ssm_time_step_rank > 0 &&
           ssm_inner_size > 0 && (ssm_inner_size % ssm_time_step_rank) == 0 &&
           SsmValueSize() == 128 && is_text_only;
  }
};

}  // namespace superroc::core

#endif  // SUPERROC_CORE_MODEL_CONFIG_HPP_
