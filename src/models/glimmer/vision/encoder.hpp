#ifndef SUPERROC_MODELS_GLIMMER_VISION_ENCODER_HPP_
#define SUPERROC_MODELS_GLIMMER_VISION_ENCODER_HPP_

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace superroc::models::glimmer::vision {

/// Whether the attention runs in one fused kernel over the windows
/// (SUPERROC_VISION_FUSED=0: tiled BLAS products over the whole mask).
[[nodiscard]] bool UseFusedVision();

/// Host-side inputs of one Muse-Glimmer vision encode. The pixel tensor is the
/// preprocessed graph input (planar RGB, normalised by image_mean/std), and the
/// index arrays are the sparse-window permutation, the inverse permutation, the
/// 2x2 pixel-shuffle permutation and the per-token 2D-RoPE positions computed
/// by the caller for this grid. `sp_mask` is the row-major [token][token]
/// attention bias added on sparse layers (zero when the grid is one window).
struct EncodeInputs {
  std::span<const float> pixels;
  std::uint32_t width{0};
  std::uint32_t height{0};
  std::span<const std::int32_t> sp_perm;
  std::span<const std::int32_t> inv_perm;
  std::span<const std::int32_t> ds_perm;
  std::span<const std::int32_t> pos_w;
  std::span<const std::int32_t> pos_h;
  std::span<const float> sp_mask;
  /// Patches of each window, in the order of sp_perm, at most 1024 each.
  /// Used by the fused path; the old path uses sp_mask instead.
  std::span<const std::uint32_t> windows;
  /// Optional position table for this grid in token-major order
  /// ([tokens][hidden]), as produced by Encoder::PositionEmbeddings. Empty
  /// uses the projector's 32x32 table verbatim.
  std::span<const float> pos_embd;
  /// CPU preprocess wall time copied from the prepared image when
  /// SUPERROC_GLIMMER_VISION_TIMING=1; otherwise unused and left at zero.
  double preprocess_ms{0};
};

/// Muse-Glimmer vision tower (clip projector type muse-glimmer or
/// muse-glimmer-1.5): 50 blocks, width 1536, ffn 8960, 16 heads, patch 14,
/// 2x2 spatial merge, merger to the language hidden width (6656). Activations
/// stay float32. GEMM weights default to bf16 when
/// SUPERROC_GLIMMER_VISION_WEIGHTS is unset; f32 and f16 remain selectable.
/// GGUF weights are dequantised once at upload. Language-model state never
/// lives here.
class Encoder {
public:
  class Embedding {
  public:
    ~Embedding();
    Embedding(const Embedding&) = delete;
    Embedding& operator=(const Embedding&) = delete;
    [[nodiscard]] const float* data() const noexcept { return data_; }
    [[nodiscard]] std::uint32_t rows() const noexcept { return rows_; }
    [[nodiscard]] std::uint32_t width() const noexcept { return width_; }

  private:
    friend class Encoder;
    Embedding() = default;
    float* data_{nullptr};
    std::uint32_t rows_{0};
    std::uint32_t width_{0};
  };

  using Observer =
      std::function<void(std::string_view, std::span<const float>)>;
  using CancellationCheck = std::function<bool()>;

  Encoder(const std::filesystem::path& path, std::uint32_t output_width);
  ~Encoder();
  Encoder(const Encoder&) = delete;
  Encoder& operator=(const Encoder&) = delete;

  [[nodiscard]] static std::shared_ptr<Encoder> Open(
      const std::filesystem::path& path, std::uint32_t output_width);
  [[nodiscard]] std::size_t ResidentBytes() const noexcept;
  /// True for a muse-glimmer-1.5 sidecar (its patch embedding carries two
  /// temporal slabs, summed for still images at upload).
  [[nodiscard]] bool IsGlimmer15() const noexcept;
  /// Learned position table resampled to the given patch grid.
  /// 1.0 uses bilinear interpolation with align_corners=false and clamped
  /// edges. 1.5 uses the row-major ij resample of the same 32x32 table
  /// (align_corners=false, out-of-range taps weighted zero). Returns
  /// [grid_w * grid_h][hidden] in token-major order (y * grid_w + x).
  /// A 32x32 grid returns the table unchanged.
  [[nodiscard]] std::vector<float> PositionEmbeddings(
      std::uint32_t grid_w, std::uint32_t grid_h) const;
  /// Upload the dequantised weights now instead of in the first Encode.
  /// Repeated calls keep the existing upload.
  void Upload();
  /// One image. The caller serialises calls. Stage observers receive
  /// "after_posemb", "pre_ln", "layer<N>" and "embedding" arrays in
  /// token-major order (for the embedding stage: [rows][output_width]).
  /// The first block also reports "layer0_ln1" ([tokens][hidden]),
  /// "layer0_q" (q, k, v after RoPE, each [heads][tokens][head_dim]),
  /// "layer0_v", "layer0_context" (both [heads][tokens][head_dim]),
  /// "layer0_res_attn", "layer0_ln2" ([tokens][hidden]) and "layer0_up"
  /// ([tokens][ffn]) for diagnostics.
  /// SUPERROC_GLIMMER_VISION_DUMP=<path> writes the projector output rows
  /// as raw float32 [rows][output_width]; unset writes nothing.
  [[nodiscard]] std::shared_ptr<const Embedding> Encode(
      const EncodeInputs& inputs, const Observer& observer = {},
      const CancellationCheck& is_cancelled = {});

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace superroc::models::glimmer::vision

#endif  // SUPERROC_MODELS_GLIMMER_VISION_ENCODER_HPP_
