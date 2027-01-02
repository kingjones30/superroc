#ifndef SUPERROC_MODELS_QWEN_VISION_PROMPT_HPP_
#define SUPERROC_MODELS_QWEN_VISION_PROMPT_HPP_

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "src/core/image.hpp"
#include "src/models/qwen/chat_template.hpp"

namespace superroc::models::minicpmo {
struct MediaPart;
}

namespace superroc::models::qwen::vision {

class ImageCache;

inline constexpr std::uint32_t kImageToken = 248056;
inline constexpr std::uint32_t kPatchSize = 16;
inline constexpr std::uint32_t kMergeSize = 2;

struct ImageGrid {
  std::uint32_t offset{0};  ///< physical first image-pad token
  std::uint32_t height{0};  ///< merged language-token grid, not ViT patches
  std::uint32_t width{0};
  bool operator==(const ImageGrid&) const = default;
};

/// Compact request-owned position state, sufficient to restore RoPE without
/// retaining pixels or encoder scratch in a continuation snapshot.
struct RopeLayout {
  std::vector<ImageGrid> images;
  // Canvas snapshots use the same three words per record, one T/H/W
  // triple per physical token. A grid offset can never use the sign bit.
  static constexpr std::uint32_t kCanvas = 1U << 31;
  bool IsCanvas() const {
    return !images.empty() && (images.front().offset & kCanvas);
  }
  void SetCanvas(const std::array<std::vector<std::int64_t>, 3>& axes,
                 std::uint32_t length);
  [[nodiscard]] std::array<std::int32_t, 3> Position(
      std::uint32_t physical) const;
  [[nodiscard]] std::int32_t Delta() const;
  [[nodiscard]] std::uint32_t PrefixLength() const;
  /// Images contributing at least one embedding to the computed prefix.
  [[nodiscard]] RopeLayout Prefix(std::uint32_t token_count) const;
  void Validate(std::uint32_t max_context) const;
  bool operator==(const RopeLayout&) const = default;
};

struct PreparedImage {
  /// Immutable resized RGB8 shared with CPU preprocessing reuse. Temporal
  /// repetition happens on GPU; continuation snapshots do not retain pixels.
  std::shared_ptr<const core::Image> pixels;
  ImageGrid grid;
  std::array<std::uint8_t, 32> prefix_identity{};
  std::shared_ptr<const minicpmo::MediaPart> media{};
  std::uint32_t source{0};
};

struct Prompt {
  std::vector<tokenization::TokenId> tokens;
  /// Frontier unchanged when an interrupted assistant is followed by a user.
  std::size_t stable_prefix_tokens{0};
  RopeLayout rope;
  std::vector<PreparedImage> images;
  /// SHA-256 covers decoded pixels, grid placement, preprocessing version,
  /// and the model-specific encoder identity. Tokens remain a separate key.
  std::vector<std::uint8_t> cache_identity;
  [[nodiscard]] std::span<const std::uint8_t> IdentityForPrefix(
      std::size_t token_count) const;
};

[[nodiscard]] core::Image ResizeImage(const core::Image& image);
/// The size of what ResizeImage returns, from the size of the picture alone.
[[nodiscard]] core::ImageSize ResizedImageSize(core::ImageSize image);
// Incremental admission counters for the CPU self-check.
[[nodiscard]] std::uint64_t IncAdmitMismatchCount();
[[nodiscard]] std::uint64_t IncAdmitHitCount();
void IncAdmitResetForTest();
[[nodiscard]] Prompt Prepare(
    const tokenization::QwenTokenizer& tokenizer,
    std::span<const tokenization::ChatMessage> messages,
    std::span<const tokenization::ChatTool> tools,
    const tokenization::ChatTemplateOptions& options,
    std::string_view encoder_identity, std::uint32_t max_context,
    ImageCache* image_cache = nullptr);

}  // namespace superroc::models::qwen::vision
#endif
