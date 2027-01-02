#ifndef SUPERROC_MODELS_GLIMMER_HIP_GLIMMER_DECODE_HPP_
#define SUPERROC_MODELS_GLIMMER_HIP_GLIMMER_DECODE_HPP_

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>

#include "src/core/hip/split_head.hpp"
#include "src/models/glimmer/glimmer_profile.hpp"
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

/// GLIMMER: host launch result. `error` is a static string when ok is false.
struct GlimmerLaunchStatus {
  bool ok{false};
  const char* error{nullptr};
};

/// GLIMMER: NORM RoPE. Pairs are (q[2i], q[2i+1]). Refuses before launch.
[[nodiscard]] GlimmerLaunchStatus LaunchGlimmerNormRope(
    float* heads, std::uint32_t count, std::uint32_t head_dim,
    std::uint32_t rotary_dim, std::uint32_t pos, float theta,
    hipStream_t stream);

/// GLIMMER: fp32 KV write. Layout matches the fp32 half of WriteKVCacheKernel.
// mirror_rows (the mirrored Flint ring half R, 0 = no mirror) stores the row
// at its mirror too; ringed Flint callers pass the slot as pos.
[[nodiscard]] GlimmerLaunchStatus LaunchGlimmerWriteKv(
    const float* k, const float* v, float* k_cache, float* v_cache,
    std::uint32_t layer, std::uint32_t pos, std::uint32_t max_context,
    std::uint32_t num_kv_heads, std::uint32_t head_dim, std::size_t kv_elems,
    std::size_t cache_elems, hipStream_t stream, std::uint32_t ring_rows = 0,
    std::uint32_t mirror_rows = 0);

/// GLIMMER: floats that fit in the 48 KiB dynamic score tile.
[[nodiscard]] std::uint32_t GlimmerScoreTileElems() noexcept;

/// GLIMMER: windowed fp32 attention. Window 0 keeps every position. A span
/// longer than one 48 KiB score tile is online-softmaxed across tiles.
[[nodiscard]] GlimmerLaunchStatus LaunchGlimmerWindowAttention(
    const float* q, const float* gate, const float* k_cache,
    const float* v_cache, float* out, std::uint32_t layer, std::uint32_t pos,
    std::uint32_t window, std::uint32_t max_context, std::uint32_t num_heads,
    std::uint32_t num_kv_heads, std::uint32_t head_dim, std::size_t q_elems,
    std::size_t gate_elems, std::size_t cache_elems, std::size_t out_elems,
    hipStream_t stream, const float* sinks = nullptr,
    std::uint32_t ring_rows = 0);

/// GLIMMER: NORM RoPE for a prefill chunk. Position of row b is start_pos+b.
[[nodiscard]] GlimmerLaunchStatus LaunchGlimmerBatchedNormRope(
    float* heads, std::uint32_t count, std::uint32_t head_dim,
    std::uint32_t rotary_dim, std::uint32_t start_pos, std::uint32_t batch,
    float theta, hipStream_t stream);

/// GLIMMER: per-head RMS norm (warp form) + NORM RoPE in one pass for a
/// prefill chunk, head_dim 128 only. Same arithmetic order as the warp
/// norm followed by LaunchGlimmerBatchedNormRope. A null weight keeps
/// the norm's unit scale. Refuses before launch on any other shape.
[[nodiscard]] GlimmerLaunchStatus LaunchGlimmerBatchedQkNormRope(
    const float* x, const float* weight, float* out, std::uint32_t count,
    std::uint32_t head_dim, std::uint32_t rotary_dim, std::uint32_t start_pos,
    std::uint32_t batch, float theta, float eps, hipStream_t stream);

/// GLIMMER: fp32 KV write for a prefill chunk. Row b lands at start_pos+b.
// mirror_rows (the mirrored Flint ring half R, 0 = no mirror) stores every
// row at its mirror too; ringed Flint callers pass the slot as start_pos.
[[nodiscard]] GlimmerLaunchStatus LaunchGlimmerBatchedWriteKv(
    const float* k, const float* v, float* k_cache, float* v_cache,
    std::uint32_t layer, std::uint32_t start_pos, std::uint32_t batch,
    std::uint32_t max_context, std::uint32_t num_kv_heads,
    std::uint32_t head_dim, std::size_t kv_row_elems, std::size_t cache_elems,
    hipStream_t stream, std::uint32_t ring_rows = 0,
    std::uint32_t mirror_rows = 0);

/// GLIMMER: causal windowed attention for a prefill chunk. Query row b attends
/// through position start_pos+b. Each block's score tile stays within 48 KiB.
[[nodiscard]] GlimmerLaunchStatus LaunchGlimmerPrefillAttention(
    const float* q, const float* gate, const float* k_cache,
    const float* v_cache, float* out, std::uint32_t layer,
    std::uint32_t start_pos, std::uint32_t batch, std::uint32_t window,
    std::uint32_t max_context, std::uint32_t num_heads,
    std::uint32_t num_kv_heads, std::uint32_t head_dim, std::size_t q_elems,
    std::size_t gate_elems, std::size_t cache_elems, std::size_t out_elems,
    hipStream_t stream, const float* sinks = nullptr,
    std::uint32_t ring_rows = 0);

/// GLIMMER: y = scale * x, then cap * tanh(y / cap) when cap != 0.
[[nodiscard]] GlimmerLaunchStatus LaunchGlimmerScaleSoftcap(float* logits,
                                                            std::size_t count,
                                                            float scale,
                                                            float cap,
                                                            hipStream_t stream);

/// Split-K flash-decoding attention: ON by default through the Glimmer
/// family profile (src/models/glimmer/glimmer_profile.hpp); its
/// SUPERROC_GLIMMER_SPLITK env var still overrides (0 or 1). Split-K sums in
/// a different order: greedy text differs from the one-block-per-head
/// kernel (2/6 text, 3/6 code identical), which the release gates cover.
/// Read once (static), so A/B needs a restart.
inline bool GlimmerSplitKEnabled() {
  static const bool enabled = superroc::models::glimmer::ResolveProfileBool(
      "SUPERROC_GLIMMER_SPLITK",
      superroc::models::glimmer::kGlimmerFamilyProfile.split_k);
  return enabled;
}

/// SUPERROC_GLIMMER_VERIFY_ATTN_ROWS=0 takes the per-row verify
/// attention loop; unset and every other value take the one-launch rows form
/// (FlintSplitKernelRowsA + FlintCombineKernelRowsB). The rows form is
/// bitwise the per-row loop, so this only trades launch count, never bits.
/// Read once (static), so A/B needs a restart.
inline bool GlimmerVerifyAttnRowsOn() {
  static const bool enabled = [] {
    const char* env = std::getenv("SUPERROC_GLIMMER_VERIFY_ATTN_ROWS");
    return env == nullptr || std::strcmp(env, "0") != 0;
  }();
  return enabled;
}

/// SUPERROC_GLIMMER_KV8_FULL=1 keeps an int8 shadow of the full-attention
/// layers' K/V beside the fp32 cache and reads those layers' decode and
/// verify attention from it; sliding-window layers keep the fp32 reader.
/// The fp32 cache stays the only source of truth (snapshots, prefill and
/// every other reader are unchanged). Opt-in because int8 K/V changes the
/// arithmetic: it needs a decode-path quality check before it can be the
/// default. Read once (static), so A/B needs a restart.
inline bool GlimmerKv8FullEnabled() {
  static const bool enabled = [] {
    const char* env = std::getenv("SUPERROC_GLIMMER_KV8_FULL");
    return env != nullptr && std::strcmp(env, "1") == 0;
  }();
  return enabled;
}

/// true when this layer's decode/verify attention reads the int8 KV
/// shadow: the switch is on, the layer is full attention (window 0), the
/// split-K route is in use and the arena allocated the shadow planes.
[[nodiscard]] bool GlimmerKv8Layer(const models::QwenModelWeights& weights,
                                   std::uint32_t layer,
                                   const QwenGpuArena& arena);

/// The fp16 K/V mirror for decode and verify attention: ON by default
/// through the Glimmer family profile (src/models/glimmer/
/// glimmer_profile.hpp); its SUPERROC_GLIMMER_KV16 env var still overrides
/// (0 or 1). Decode and verify attention read the token-major fp16 K/V
/// mirror for every layer. Prefill already keeps the mirror current; decode
/// and verify cast their fresh rows into it right after the fp32 write. The
/// fp32 cache stays the only source of truth (snapshots, prefill and every
/// other reader are unchanged). Read once (static), so A/B needs a restart.
inline bool GlimmerKv16Enabled() {
  static const bool enabled = superroc::models::glimmer::ResolveProfileBool(
      "SUPERROC_GLIMMER_KV16",
      superroc::models::glimmer::kGlimmerFamilyProfile.kv16);
  return enabled;
}

/// Whether the F16 cache plane must hold every row: the prompt attention reads
/// old rows from it, so each writer of an fp32 row writes the F16 row too.
[[nodiscard]] bool GlimmerKeepsHalfPlane(const QwenGpuArena& arena);

/// true when this layer's decode/verify attention reads the fp16 mirror:
/// the switch is on, the layer is not on the int8 shadow, split-K is in
/// use, the shared prefill path keeps the mirror current and the arena
/// allocated both the mirror and the split-K partial scratch.
[[nodiscard]] bool GlimmerKv16Layer(const models::QwenModelWeights& weights,
                                    std::uint32_t layer,
                                    const QwenGpuArena& arena);

/// out[i] *= sigmoid(gate[i]) over num_heads * head_dim.
/// The flint split-K kernel has no gate input, so glimmer folds its
/// attention-output gate (GlimmerAttendQuery's exact op) after the combine.
/// A null gate is a no-op success.
[[nodiscard]] GlimmerLaunchStatus LaunchGlimmerApplyAttnGate(
    float* out, const float* gate, std::uint32_t num_heads,
    std::uint32_t head_dim, hipStream_t stream);

/// Batched twin: out/gate hold `rows` consecutive rows of
/// num_heads * head_dim. One launch over rows * num_heads * head_dim
/// elements; each element runs the same op as its per-row launch. With `codes`
/// and `scales` the launch also writes the 8-bit copy of the result.
[[nodiscard]] GlimmerLaunchStatus LaunchGlimmerBatchedApplyAttnGate(
    float* out, const float* gate, std::uint32_t rows, std::uint32_t num_heads,
    std::uint32_t head_dim, hipStream_t stream, std::int8_t* codes = nullptr,
    float* scales = nullptr);

/// true when this config can decode through the flint split-K
/// kernel (fixed head_dim 128, group width 16). Anything else keeps the old
/// one-block-per-head kernel.
[[nodiscard]] bool GlimmerUseSplitK(const models::QwenModelWeights& weights);

/// The rows of this family's output head, its scale and cap included, for the
/// two-stage head (src/core/hip/split_head.hpp). Null for a head without row
/// code.
[[nodiscard]] std::unique_ptr<split_head::Rows> GlimmerSplitHeadRows(
    const void* weights, core::GgmlType type, std::size_t rows,
    std::size_t width, float scale, float cap);

/// GLIMMER: one decode step. Throws before any kernel if an index is illegal.
/// Does not enter HIP graph capture.
void ExecuteGlimmerDecodeStep(QwenGpuArena& arena,
                              const models::QwenModelWeights& weights,
                              tokenization::TokenId token_id, std::uint32_t pos,
                              bool compute_logits,
                              models::qwen::vision::DeviceInput* image_input);

}  // namespace superroc::hip

#endif  // defined(ENGINE_ENABLE_HIP)

#endif  // SUPERROC_MODELS_GLIMMER_HIP_GLIMMER_DECODE_HPP_
