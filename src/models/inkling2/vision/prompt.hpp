#ifndef SUPERROC_MODELS_INKLING2_VISION_PROMPT_HPP_
#define SUPERROC_MODELS_INKLING2_VISION_PROMPT_HPP_

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/models/inkling2/vision/preprocess.hpp"
#include "src/models/qwen/chat_template.hpp"

namespace superroc::models::inkling2::vision {

/// The marker mtmd splices into the user text. The chat template leaves it
/// inside `<|content_text|>`, and the parser (`inkling_split_media`) moves
/// each marker into its own message block ahead of the text that follows it.
inline constexpr std::string_view kMediaMarker = "<__media__>";

/// mtmd writes this one text token in front of the image embeddings. It is
/// not itself an image slot.
inline constexpr std::string_view kContentImage = "<|content_image|>";

/// One vocabulary token per merged patch. The official template spells a
/// single one of these and the processor repeats it to the patch count; the
/// text model replaces each copy with one projector row.
inline constexpr std::string_view kImageToken = "<|unused_200054|>";

/// Image slots occupy `tokens[pos_begin, pos_begin + n_tokens)`. Decoder
/// position of slot i is the absolute index on t, x and y: one position per
/// embedding, not a height/width grid.
struct Placement {
  std::uint32_t pos_begin{0};
  std::uint32_t n_tokens{0};
  std::uint32_t width{0};
  std::uint32_t height{0};
};

struct Prompt {
  /// Template output after the media split. Markers are still `<__media__>`.
  std::string formatted;
  /// Markers replaced: `<|content_image|>` then `n_tokens` copies of the
  /// image token, then the following text.
  std::vector<tokenization::TokenId> tokens;
  std::vector<Placement> images;
};

/// Template plus the media-split parser. Image bytes are not read; the
/// marker is inserted at each `ImagePart::offset`. Images are only legal on
/// user and tool messages. A message whose own text already contains the
/// marker is refused (the marker would not match an image).
[[nodiscard]] std::optional<std::string> Format(
    std::span<const tokenization::ChatMessage> messages,
    std::span<const tokenization::ChatTool> tools,
    const tokenization::ChatTemplateOptions& options,
    std::string* error_msg = nullptr);

/// `Format`, then tokenize. `cfg` is the tower's patch grid (the inkling2v
/// defaults match both projector files). Each image is decoded for its size;
/// the slot count is `TokensFor`.
[[nodiscard]] std::optional<Prompt> Place(
    const tokenization::QwenTokenizer& tokenizer,
    std::span<const tokenization::ChatMessage> messages,
    std::span<const tokenization::ChatTool> tools,
    const tokenization::ChatTemplateOptions& options, const Config& cfg,
    std::string* error_msg = nullptr);

}  // namespace superroc::models::inkling2::vision

#endif
