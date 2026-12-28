#include "src/models/glimmer/vision/prompt.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <exception>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/core/image.hpp"
#include "src/models/glimmer/glimmer15_chat.hpp"
#include "src/models/glimmer/glimmer_chat.hpp"

namespace superroc::models::glimmer::vision {
namespace {

// Pinned template's render_content image branch.
constexpr std::string_view kImageMarker = "<|patch|>";

tok::TokenId ImageTokenId(const tok::QwenTokenizer& tokenizer) {
  for (const auto& special : tokenizer.SpecialTokens()) {
    if (std::string_view(special.first) == kImageMarker)
      return special.second;
  }
  return tok::kInvalidTokenId;
}

}  // namespace

std::optional<Prompt> Prepare(const tok::QwenTokenizer& tokenizer,
                              Renderer renderer,
                              std::span<const tok::ChatMessage> messages,
                              std::span<const tok::ChatTool> tools,
                              const tok::ChatTemplateOptions& options,
                              std::string* error_msg) {
  std::vector<tok::ContentSpan> spans;
  std::vector<std::size_t> markers;
  const auto rendered =
      renderer == Renderer::kGlimmer15
          ? tok::Glimmer15Render(tokenizer, messages, tools, options, error_msg,
                                 &spans, &markers)
          : tok::GlimmerRender(tokenizer, messages, tools, options, error_msg,
                               &spans, &markers);
  if (!rendered.has_value())
    return std::nullopt;

  // Same order the renderers emit markers: message order, then each
  // message's image parts stable-sorted by content offset.
  std::vector<const tok::ChatMessage::ImagePart*> ordered;
  for (const tok::ChatMessage& message : messages) {
    const auto begin = static_cast<std::ptrdiff_t>(ordered.size());
    for (const auto& image : message.images)
      ordered.push_back(&image);
    std::stable_sort(ordered.begin() + begin, ordered.end(),
                     [](const auto* left, const auto* right) {
                       return left->offset < right->offset;
                     });
  }
  std::vector<std::shared_ptr<const PreparedImage>> prepared;
  try {
    // A few bytes of a file can hold a large picture: add up the sizes in the
    // headers before the first picture takes memory.
    std::size_t image_tokens = 0;
    for (const auto* image : ordered) {
      if (!image->bytes)
        throw std::invalid_argument("image part has no encoded bytes");
      image_tokens += OutputTokens(core::ReadImageSize(*image->bytes));
      if (image_tokens > options.max_image_tokens)
        throw std::invalid_argument(std::string(tok::kTooManyImageTokens));
    }
    const char* timing_env = std::getenv("SUPERROC_GLIMMER_VISION_TIMING");
    const bool timing =
        timing_env != nullptr && std::string_view(timing_env) == "1";
    for (const auto* image : ordered) {
      const auto started = timing ? std::chrono::steady_clock::now()
                                  : std::chrono::steady_clock::time_point{};
      PreparedImage image_inputs =
          PreprocessImage(core::DecodeImage(*image->bytes));
      if (timing) {
        image_inputs.preprocess_ms =
            std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - started)
                .count();
      }
      prepared.push_back(
          std::make_shared<const PreparedImage>(std::move(image_inputs)));
    }
  } catch (const std::exception& e) {
    if (error_msg != nullptr)
      *error_msg = e.what();
    return std::nullopt;
  }
  if (prepared.size() != markers.size()) {
    if (error_msg != nullptr)
      *error_msg = "image parts and rendered markers disagree";
    return std::nullopt;
  }
  const tok::TokenId image_token = ImageTokenId(tokenizer);
  if (!prepared.empty() && image_token == tok::kInvalidTokenId) {
    if (error_msg != nullptr)
      *error_msg = "muse-glimmer tokenizer has no <|patch|> token";
    return std::nullopt;
  }

  tok::TokenizerOptions encode_options;
  encode_options.add_bos = false;
  encode_options.add_eos = false;
  encode_options.parse_special_tokens = true;

  Prompt prompt;
  std::size_t cursor = 0;
  for (std::size_t index = 0; index < markers.size(); ++index) {
    const std::size_t marker = markers[index];
    if (marker < cursor || marker + kImageMarker.size() > rendered->size()) {
      if (error_msg != nullptr)
        *error_msg = "image markers are not ordered in the rendered prompt";
      return std::nullopt;
    }
    const auto text = tok::QwenChatTemplate::EncodeRendered(
        tokenizer, *rendered, cursor, marker, spans, encode_options);
    prompt.tokens.insert(prompt.tokens.end(), text.begin(), text.end());
    const std::uint32_t count = prepared[index]->output_tokens();
    prompt.images.push_back(PromptImage{
        static_cast<std::uint32_t>(prompt.tokens.size()), prepared[index]});
    prompt.tokens.insert(prompt.tokens.end(), count, image_token);
    cursor = marker + kImageMarker.size();
  }
  const auto tail = tok::QwenChatTemplate::EncodeRendered(
      tokenizer, *rendered, cursor, rendered->size(), spans, encode_options);
  prompt.tokens.insert(prompt.tokens.end(), tail.begin(), tail.end());
  return prompt;
}

}  // namespace superroc::models::glimmer::vision
