#pragma once

#include "src/models/minicpmo/canvas_positions.hpp"
#include "src/models/qwen/chat_template.hpp"

namespace superroc::models::minicpmo {

inline constexpr std::string_view kPicture = "(<image>./</image>)";
inline constexpr std::string_view kSound = "<audio>./</audio>";

inline constexpr std::string_view kVoiceStyle =
    "Please assist users while maintaining this voice style. Please answer "
    "the user's questions seriously and in a high quality. Please chat "
    "with the user in a highly human-like and oral style.";

bool Recognizes(const tokenization::QwenTokenizer& tokenizer);
bool Recognizes(const core::GgufReader& reader);

void AddVoicePrompt(std::vector<tokenization::ChatMessage>& messages,
                    std::shared_ptr<const std::vector<float>> recording,
                    bool read_aloud);

struct Rendered {
  std::string text;
  std::vector<tokenization::ContentSpan> content;
  std::size_t stable = 0;
};

Rendered Render(std::span<const tokenization::ChatMessage> messages,
                std::span<const tokenization::ChatTool> tools,
                tokenization::ChatTemplateOptions options);

struct RowRange {
  std::uint32_t begin, end;  // Half-open range in the expanded prompt.
  std::size_t part;          // Index in the corresponding input list.
  std::uint32_t source;      // First row within the encoder output.
};

struct Prompt {
  std::vector<tokenization::TokenId> tokens;
  std::vector<RowRange> pictures, sounds;
  Positions positions;
  std::size_t stable = 0;
};

// Media expansion also accepts pretokenized text between template markers.
struct MediaTokens {
  CanvasMarkers canvas;
  int unk, id_start, id_end, audio_start, audio_end;
};

struct Piece {
  enum class Kind { kText, kPicture, kSound };
  Kind kind;
  std::vector<tokenization::TokenId> ids;  // text or decimal picture number
};

Prompt Assemble(const MediaTokens& words, std::span<const Piece> pieces,
                std::span<const vision::Layout> images,
                std::span<const std::size_t> samples, std::uint32_t limit,
                std::size_t stable_piece = std::string_view::npos);

Prompt Expand(const tokenization::QwenTokenizer& tokenizer,
              std::string_view rendered, std::span<const vision::Layout> images,
              std::span<const std::size_t> samples, std::uint32_t limit,
              std::span<const tokenization::ContentSpan> content = {},
              std::size_t stable_bytes = std::string_view::npos);

}  // namespace superroc::models::minicpmo
