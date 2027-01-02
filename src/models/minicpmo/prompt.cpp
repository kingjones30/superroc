#include "src/models/minicpmo/prompt.hpp"

#include <algorithm>
#include <stdexcept>

#include "src/models/minicpmo/audio/mel.hpp"

namespace superroc::models::minicpmo {

bool Recognizes(const core::GgufReader& reader) {
  if (reader.GetMetadataUint64("qwen35moe.embedding_length") != 2048)
    return false;
  const auto text =
      reader.GetMetadataString("tokenizer.chat_template").value_or("");
  if (text.find(kPicture) != text.npos && text.find(kSound) != text.npos)
    return true;
  const auto words = reader.GetMetadataStringArray("tokenizer.ggml.tokens");
  for (const auto name : {"<image_id>", "<slice>", "<|audio_start|>",
                          "<|audio_end|>", "<|listen|>"})
    if (std::ranges::find(words, name) == words.end())
      return false;
  return true;
}

bool Recognizes(const tokenization::QwenTokenizer& tokenizer) {
  return tokenizer.FindVocabToken("<image_id>") &&
         tokenizer.FindVocabToken("<slice>") &&
         tokenizer.FindVocabToken("<|audio_start|>") &&
         tokenizer.FindVocabToken("<|audio_end|>") &&
         tokenizer.FindVocabToken("<|listen|>");
}

void AddVoicePrompt(std::vector<tokenization::ChatMessage>& messages,
                    std::shared_ptr<const std::vector<float>> recording,
                    bool read_aloud) {
  using Role = tokenization::ChatRole;
  tokenization::ChatMessage system(
      Role::kSystem, "Clone the voice in the provided audio prompt.");
  system.images.push_back(
      {system.content.size(), {}, false, std::move(recording)});
  if (!read_aloud)
    system.content += kVoiceStyle;
  auto it = messages.begin();
  while (it != messages.end() &&
         (it->role == Role::kSystem || it->role == Role::kDeveloper)) {
    if (!it->content.empty()) {
      system.content += '\n';
      for (auto part : it->images) {
        part.offset += system.content.size();
        system.images.push_back(std::move(part));
      }
      system.content += it->content;
    }
    ++it;
  }
  messages.erase(messages.begin(), it);
  messages.insert(messages.begin(), std::move(system));
}

Rendered Render(std::span<const tokenization::ChatMessage> messages,
                std::span<const tokenization::ChatTool> tools,
                tokenization::ChatTemplateOptions options) {
  std::vector<tokenization::ChatMessage> turns(messages.begin(),
                                               messages.end());
  for (auto& turn : turns) {
    if (turn.images.empty())
      continue;
    std::string marked;
    std::size_t cursor = 0;
    for (const auto& part : turn.images) {
      if (part.offset < cursor || part.offset > turn.content.size())
        throw std::invalid_argument("Invalid media offset");
      marked.append(turn.content, cursor, part.offset - cursor);
      marked.append(part.pcm ? kSound : kPicture);
      cursor = part.offset;
    }
    marked.append(turn.content, cursor);
    turn.content = std::move(marked);
    turn.images.clear();
  }
  // The template keeps the empty thought frame on history turns.
  bool history = false;
  for (auto it = turns.rbegin(); it != turns.rend(); ++it) {
    if (it->role == tokenization::ChatRole::kUser)
      history = true;
    if (history && it->role == tokenization::ChatRole::kAssistant)
      it->thought.clear();
  }
  options.preserve_thinking = true;
  // The template has an on/off thought frame and no effort instruction.
  options.names_level = false;
  Rendered result;
  std::string error;
  auto text = tokenization::QwenChatTemplate::Render(
      turns, tools, options, &error, nullptr, &result.stable, &result.content);
  if (!text)
    throw std::invalid_argument(error);
  result.text = std::move(*text);
  return result;
}

Prompt Expand(const tokenization::QwenTokenizer& tokenizer,
              std::string_view rendered, std::span<const vision::Layout> images,
              std::span<const std::size_t> samples, std::uint32_t limit,
              std::span<const tokenization::ContentSpan> content,
              std::size_t stable_bytes) {
  const auto word = [&](std::string_view name) {
    const auto id = tokenizer.FindVocabToken(name);
    if (!id)
      throw std::invalid_argument("Missing MiniCPM-o token " +
                                  std::string(name));
    return static_cast<std::int32_t>(*id);
  };
  const auto newline = tokenizer.Encode("\n");
  if (newline.size() != 1)
    throw std::invalid_argument("Invalid MiniCPM-o newline token");
  const CanvasMarkers markers{word("<image>"), word("</image>"),
                              word("<slice>"), word("</slice>"),
                              static_cast<int>(newline[0])};
  const MediaTokens words{markers,
                          word("<unk>"),
                          word("<image_id>"),
                          word("</image_id>"),
                          word("<|audio_start|>"),
                          word("<|audio_end|>")};
  std::vector<Piece> pieces;
  std::size_t stable = std::string_view::npos;
  const auto text = [&](std::size_t begin, std::size_t end) {
    if (end > begin)
      pieces.push_back({Piece::Kind::kText,
                        tokenization::QwenChatTemplate::EncodeRendered(
                            tokenizer, rendered, begin, end, content, {})});
  };
  std::size_t picture = 0, cursor = 0;
  auto pic = rendered.find(kPicture);
  auto wav = rendered.find(kSound);
  for (;;) {
    const auto next = std::min({pic, wav, rendered.size()});
    if (stable_bytes >= cursor && stable_bytes <= next) {
      text(cursor, stable_bytes);
      stable = pieces.size();
      cursor = stable_bytes;
      stable_bytes = std::string_view::npos;
    }
    text(cursor, next);
    if (next == rendered.size())
      break;
    if (next == wav) {
      pieces.push_back({Piece::Kind::kSound, {}});
      cursor = next + kSound.size();
      wav = rendered.find(kSound, cursor);
    } else {
      pieces.push_back(
          {Piece::Kind::kPicture, tokenizer.Encode(std::to_string(picture++))});
      cursor = next + kPicture.size();
      pic = rendered.find(kPicture, cursor);
    }
  }
  return Assemble(words, pieces, images, samples, limit, stable);
}

Prompt Assemble(const MediaTokens& words, std::span<const Piece> pieces,
                std::span<const vision::Layout> images,
                std::span<const std::size_t> samples, std::uint32_t limit,
                std::size_t stable_piece) {
  const auto& markers = words.canvas;
  Prompt out;
  auto& ids = out.tokens;
  const auto room = [&](std::size_t count) {
    if (count > limit - ids.size())
      throw std::length_error("MiniCPM-o prompt exceeds model context");
  };
  const auto append = [&](const auto& tokens) {
    room(tokens.size());
    ids.insert(ids.end(), tokens.begin(), tokens.end());
  };
  const auto block = [&](auto& ranges, std::size_t part, unsigned source,
                         std::size_t count, int start, int end) {
    if (!count)
      throw std::invalid_argument("MiniCPM-o media has no rows");
    room(count + 2);
    ids.push_back(start);
    const auto begin = static_cast<std::uint32_t>(ids.size());
    ids.insert(ids.end(), count, words.unk);
    ranges.push_back(
        {begin, static_cast<std::uint32_t>(ids.size()), part, source});
    ids.push_back(end);
  };

  std::size_t picture = 0, sound = 0;
  for (std::size_t i = 0; i < pieces.size(); ++i) {
    const auto& piece = pieces[i];
    if (i == stable_piece)
      out.stable = ids.size();
    if (piece.kind == Piece::Kind::kText) {
      append(piece.ids);
      continue;
    }
    if (piece.kind == Piece::Kind::kSound) {
      if (sound >= samples.size())
        throw std::invalid_argument("Missing input_audio for MiniCPM-o marker");
      block(out.sounds, sound, 0, audio::Rows(samples[sound]),
            words.audio_start, words.audio_end);
      ++sound;
      continue;
    }
    if (picture >= images.size())
      throw std::invalid_argument("Missing image_url for MiniCPM-o marker");
    const auto& layout = images[picture];
    const auto& number = piece.ids;
    room(number.size() + 2);
    ids.push_back(words.id_start);
    append(number);
    ids.push_back(words.id_end);
    unsigned source = layout.overview.rows();
    block(out.pictures, picture, 0, source, markers.image_start,
          markers.image_end);
    for (unsigned y = 0; y < layout.lines; ++y) {
      if (y) {
        room(1);
        ids.push_back(markers.newline);
      }
      for (unsigned x = 0; x < layout.columns; ++x) {
        block(out.pictures, picture, source, layout.slice.rows(),
              markers.slice_start, markers.slice_end);
        source += layout.slice.rows();
      }
    }
    ++picture;
  }
  if (stable_piece == pieces.size())
    out.stable = ids.size();
  if (picture != images.size() || sound != samples.size())
    throw std::invalid_argument("MiniCPM-o media count differs from template");
  out.positions = CanvasPositions(
      std::vector<std::int32_t>(ids.begin(), ids.end()), images, markers);
  return out;
}

}  // namespace superroc::models::minicpmo
