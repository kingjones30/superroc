#ifndef SUPERROC_MODELS_NEMOCHONK_VISION_PROMPT_HPP_
#define SUPERROC_MODELS_NEMOCHONK_VISION_PROMPT_HPP_

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/models/nemochonk/chat.hpp"
#include "src/models/nemochonk/vision/preprocess.hpp"

namespace superroc::models::nemochonk::vision {

/// The vocabulary ids of a picture in the prompt: one image token per cell,
/// a break after every row of cells and the end token after the last row.
inline constexpr tokenization::TokenId kImageToken = 10;
inline constexpr tokenization::TokenId kImageBreakToken = 12;
inline constexpr tokenization::TokenId kImageEndToken = 13;

/// Changes when the pixels, the layout or the tower's arithmetic change, so
/// that no saved conversation of an older build is continued.
inline constexpr std::string_view kVisionIdentityVersion = "nemochonk-image-v1";

/// One picture in the token sequence. Its first cell is at `offset`; cell
/// (row, column) is at offset + row * (grid.width + 1) + column.
struct PromptImage {
  std::uint32_t offset{0};
  std::shared_ptr<const Picture> image;
};

/// Digest of everything besides the token ids that a prefix depends on.
using InputIdentity = std::array<std::uint8_t, 32>;

struct Prompt {
  std::vector<tokenization::TokenId> tokens;
  std::vector<PromptImage> images;  ///< in token order
  /// identities[i] covers images 0..i.
  std::vector<InputIdentity> identities;
};

/// The layout ids of one picture.
[[nodiscard]] std::vector<tokenization::TokenId> ImageTokens(const Grid& grid);

/// Prompt positions once every picture is expanded. Reads only the headers of
/// the picture files and keeps nothing.
[[nodiscard]] std::size_t CountTokens(
    std::span<const tokenization::TokenId> tokens,
    std::span<const tokenization::NemoChonkImageMarker> markers);

/// Replaces the single image token at every marker with the picture's layout.
/// `tokens` is the rendered chat prompt and `markers` its pictures, in token
/// order (NemoChonkRenderAndTokenize). `projector_identity` names the loaded
/// projector file. No picture is decoded. Throws std::invalid_argument for a
/// file that is not a usable picture and std::length_error when the prompt
/// does not fit into `max_context` positions.
[[nodiscard]] Prompt ExpandImages(
    std::span<const tokenization::TokenId> tokens,
    std::span<const tokenization::NemoChonkImageMarker> markers,
    std::string_view projector_identity, std::size_t max_context);

/// How many of the next `tokens` positions from `offset` one prompt pass
/// takes: it ends where a second picture begins, so a pass never waits for
/// more than one picture. Depends on the prompt alone, so that a repeated
/// prompt runs in the same passes.
[[nodiscard]] std::size_t PassTokens(const Prompt& prompt, std::size_t offset,
                                     std::size_t tokens);

}  // namespace superroc::models::nemochonk::vision

#endif  // SUPERROC_MODELS_NEMOCHONK_VISION_PROMPT_HPP_
