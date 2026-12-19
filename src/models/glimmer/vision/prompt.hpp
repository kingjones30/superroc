#ifndef SUPERROC_MODELS_GLIMMER_VISION_PROMPT_HPP_
#define SUPERROC_MODELS_GLIMMER_VISION_PROMPT_HPP_

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "src/models/glimmer/vision/preprocess.hpp"
#include "src/models/qwen/chat_template.hpp"
#include "src/models/qwen/tokenizer.hpp"

namespace superroc::models::glimmer::vision {

namespace tok = ::superroc::tokenization;

/// Which pinned chat template renders the prompt: the 1.0 template
/// (GlimmerRender) or the 1.5 template (Glimmer15Render).
enum class Renderer { kGlimmer10, kGlimmer15 };

/// One image in the language prompt. `offset` is the first of
/// `prepared->output_tokens()` placeholder positions the prefill replaces
/// with the encoder's rows, in row order (the reference graph's token order).
struct PromptImage {
  std::uint32_t offset{0};
  std::shared_ptr<const PreparedImage> prepared;
};

/// Rendered, tokenized Glimmer prompt with the image token runs the reference
/// server inserts at each `<|patch|>` marker.
struct Prompt {
  std::vector<tok::TokenId> tokens;
  std::vector<PromptImage> images;
};

/// Renders with the given Glimmer renderer, preprocesses every image part
/// (decode, grid, resize, normalise, sparse inputs) and expands each marker
/// into one token per merged vision row. Text-only prompts tokenize exactly
/// as the renderer's RenderAndTokenize.
[[nodiscard]] std::optional<Prompt> Prepare(
    const tok::QwenTokenizer& tokenizer, Renderer renderer,
    std::span<const tok::ChatMessage> messages,
    std::span<const tok::ChatTool> tools,
    const tok::ChatTemplateOptions& options, std::string* error_msg = nullptr);

}  // namespace superroc::models::glimmer::vision

#endif  // SUPERROC_MODELS_GLIMMER_VISION_PROMPT_HPP_
