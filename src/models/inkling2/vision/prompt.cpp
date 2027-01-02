#include "src/models/inkling2/vision/prompt.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <exception>
#include <utility>

#include "src/core/image.hpp"
#include "src/models/inkling2/inkling2_chat.hpp"

namespace superroc::models::inkling2::vision {
namespace {

constexpr std::string_view kContentText = "<|content_text|>";
constexpr std::string_view kEndMessage = "<|end_message|>";
constexpr std::string_view kMediaBeg = "<__media_";
constexpr std::string_view kMediaEnd = "__>";
constexpr std::string_view kMessage = "<|message_";

struct Piece {
  bool is_input = false;
  std::string text;
};

struct Draft {
  std::string formatted;
  std::vector<tokenization::ContentSpan> spans;
  // Images in the order the markers appear: message order, and within a
  // message by byte offset, equal offsets keeping input order.
  std::vector<const tokenization::ChatMessage::ImagePart*> images;
};

bool AllowedRole(tokenization::ChatRole role) {
  return role == tokenization::ChatRole::kUser ||
         role == tokenization::ChatRole::kTool;
}

// Insert markers from the right so earlier byte offsets stay put. Equal
// offsets insert the later image first, which leaves the earlier image in
// front of it.
std::optional<std::string> SpliceMarkers(
    const tokenization::ChatMessage& message,
    std::vector<const tokenization::ChatMessage::ImagePart*>* ordered,
    std::string* error_msg) {
  if (message.content.find(kMediaBeg) != std::string::npos) {
    if (error_msg != nullptr) {
      *error_msg =
          "inkling2 message content contains the media marker; it would not "
          "match an image";
    }
    return std::nullopt;
  }
  struct Item {
    std::size_t offset;
    std::size_t index;
  };
  std::vector<Item> items;
  items.reserve(message.images.size());
  for (std::size_t i = 0; i < message.images.size(); ++i) {
    if (message.images[i].offset > message.content.size()) {
      if (error_msg != nullptr) {
        *error_msg = "inkling2 image offset is past the message content";
      }
      return std::nullopt;
    }
    items.push_back({message.images[i].offset, i});
  }
  std::stable_sort(items.begin(), items.end(),
                   [](const Item& a, const Item& b) {
                     if (a.offset != b.offset)
                       return a.offset < b.offset;
                     return a.index < b.index;
                   });
  std::string content = message.content;
  for (std::size_t i = items.size(); i-- > 0;) {
    content.insert(items[i].offset, kMediaMarker);
  }
  for (const Item& item : items)
    ordered->push_back(&message.images[item.index]);
  return content;
}

std::vector<Piece> PiecesOf(std::string_view rendered,
                            std::span<const tokenization::ContentSpan> spans) {
  std::vector<Piece> pieces;
  std::size_t cursor = 0;
  for (const tokenization::ContentSpan& span : spans) {
    const std::size_t span_end = span.offset + span.size;
    if (span_end <= cursor)
      continue;
    if (span.offset > cursor) {
      pieces.push_back(
          {false, std::string(rendered.substr(cursor, span.offset - cursor))});
    }
    const std::size_t from = std::max(span.offset, cursor);
    if (span_end > from) {
      pieces.push_back(
          {true, std::string(rendered.substr(from, span_end - from))});
    }
    cursor = span_end;
  }
  if (cursor < rendered.size())
    pieces.push_back({false, std::string(rendered.substr(cursor))});
  return pieces;
}

// Same transform as inkling_split_media: a marker that sits in a text block
// becomes its own message block, and the text that follows opens a new one.
// A marker at the start of the block drops the text-channel token, because
// the media block does not open with <|content_text|>.
std::vector<Piece> SplitMedia(const std::vector<Piece>& parts) {
  std::vector<Piece> out;
  for (std::size_t i = 0; i < parts.size(); ++i) {
    const Piece& part = parts[i];
    const bool in_text_block =
        part.is_input && part.text.find(kMediaBeg) != std::string::npos &&
        !out.empty() && !out.back().is_input &&
        out.back().text.ends_with(kContentText) && i + 1 < parts.size() &&
        !parts[i + 1].is_input && parts[i + 1].text.starts_with(kEndMessage);
    const std::size_t header_pos =
        in_text_block ? out.back().text.rfind(kMessage) : std::string::npos;
    if (header_pos == std::string::npos) {
      out.push_back(part);
      continue;
    }
    const std::string header = out.back().text.substr(
        header_pos, out.back().text.size() - kContentText.size() - header_pos);

    std::string rest = part.text;
    for (bool first = true; !rest.empty(); first = false) {
      const std::size_t beg = rest.find(kMediaBeg);
      const std::size_t end =
          beg == std::string::npos ? beg : rest.find(kMediaEnd, beg);
      const bool is_media = beg == 0 && end != std::string::npos;
      const std::size_t len =
          is_media ? end + kMediaEnd.size()
                   : (end == std::string::npos ? rest.size() : beg);
      if (!first) {
        out.push_back({false, std::string(kEndMessage) + header +
                                  (is_media ? std::string()
                                            : std::string(kContentText))});
      } else if (is_media) {
        out.back().text.resize(out.back().text.size() - kContentText.size());
      }
      out.push_back({true, rest.substr(0, len)});
      rest.erase(0, len);
    }
  }
  return out;
}

bool Assemble(const std::vector<Piece>& pieces, Draft* draft,
              std::string* error_msg) {
  for (const Piece& piece : pieces) {
    const bool marker = piece.is_input && piece.text == kMediaMarker;
    if (piece.text.find(kMediaBeg) != std::string::npos && !marker) {
      if (error_msg != nullptr) {
        *error_msg = "inkling2 media marker was left inside message text";
      }
      return false;
    }
    if (piece.is_input && !marker && !piece.text.empty()) {
      draft->spans.push_back({draft->formatted.size(), piece.text.size()});
    }
    draft->formatted.append(piece.text);
  }
  return true;
}

std::optional<Draft> DraftPrompt(
    std::span<const tokenization::ChatMessage> messages,
    std::span<const tokenization::ChatTool> tools,
    const tokenization::ChatTemplateOptions& options, std::string* error_msg) {
  std::vector<tokenization::ChatMessage> rendered;
  rendered.reserve(messages.size());
  Draft draft;
  for (const tokenization::ChatMessage& message : messages) {
    if (!message.images.empty() && !AllowedRole(message.role)) {
      if (error_msg != nullptr) {
        *error_msg =
            "Image content is only supported for user and tool messages";
      }
      return std::nullopt;
    }
    tokenization::ChatMessage copy = message;
    if (!copy.images.empty()) {
      auto spliced = SpliceMarkers(message, &draft.images, error_msg);
      if (!spliced.has_value())
        return std::nullopt;
      copy.content = std::move(*spliced);
      copy.images.clear();
    }
    rendered.push_back(std::move(copy));
  }

  std::vector<tokenization::ContentSpan> spans;
  const auto text =
      tokenization::Inkling2Render(rendered, tools, options, error_msg, &spans);
  if (!text.has_value())
    return std::nullopt;
  if (!Assemble(SplitMedia(PiecesOf(*text, spans)), &draft, error_msg))
    return std::nullopt;
  std::size_t markers = 0;
  for (std::size_t at = draft.formatted.find(kMediaMarker);
       at != std::string::npos;
       at = draft.formatted.find(kMediaMarker, at + kMediaMarker.size())) {
    ++markers;
  }
  if (markers != draft.images.size()) {
    if (error_msg != nullptr) {
      *error_msg = "inkling2 media marker count does not match the images";
    }
    return std::nullopt;
  }
  return draft;
}

std::optional<tokenization::TokenId> OneToken(
    const tokenization::QwenTokenizer& tokenizer, std::string_view spelling,
    std::string* error_msg) {
  if (const auto id = tokenizer.FindSpecialToken(spelling); id.has_value())
    return id;
  tokenization::TokenizerOptions options;
  options.add_bos = false;
  options.add_eos = false;
  options.parse_special_tokens = true;
  const std::vector<tokenization::TokenId> ids =
      tokenizer.Encode(spelling, options);
  if (ids.size() == 1)
    return ids[0];
  // The image token is a vocab row even when it is not flagged special.
  if (spelling == kImageToken && tokenizer.GetVocabSize() > 200054 &&
      tokenizer.DecodeToken(200054) == spelling) {
    return 200054;
  }
  if (error_msg != nullptr) {
    *error_msg = "inkling2 vision token is not one vocabulary token: " +
                 std::string(spelling);
  }
  return std::nullopt;
}

}  // namespace

Extent ReadSize(int height, int width, const Config& cfg) {
  const int align = cfg.patch * cfg.merge;
  if (height <= 0 || width <= 0 || align <= 0)
    return {};
  const auto pixels = [&](std::int64_t w, std::int64_t h) {
    return (w + align - 1) / align * align * ((h + align - 1) / align * align);
  };
  if (cfg.max_pixels <= 0 || pixels(width, height) <= cfg.max_pixels)
    return {width, height};
  const double scale =
      std::sqrt(cfg.max_pixels / (static_cast<double>(width) * height));
  const auto fit = [&](int size) {
    return std::max(align, static_cast<int>(size * scale) / align * align);
  };
  Extent size{fit(width), fit(height)};
  // A strip is one patch high at least, and gives way in its length.
  const auto beside = [&](int size, int other) {
    return std::max(align,
                    std::min(size, cfg.max_pixels / other / align * align));
  };
  size.width = beside(size.width, size.height);
  size.height = beside(size.height, size.width);
  return size;
}

int TokensFor(int height, int width, const Config& cfg) {
  if (height <= 0 || width <= 0 || cfg.patch <= 0 || cfg.merge <= 0)
    return 0;
  const int align = cfg.patch * cfg.merge;
  const auto size = ReadSize(height, width, cfg);
  return (size.width + align - 1) / align * ((size.height + align - 1) / align);
}

std::optional<std::string> Format(
    std::span<const tokenization::ChatMessage> messages,
    std::span<const tokenization::ChatTool> tools,
    const tokenization::ChatTemplateOptions& options, std::string* error_msg) {
  if (error_msg != nullptr)
    error_msg->clear();
  const auto draft = DraftPrompt(messages, tools, options, error_msg);
  if (!draft.has_value())
    return std::nullopt;
  return draft->formatted;
}

std::optional<Prompt> Place(const tokenization::QwenTokenizer& tokenizer,
                            std::span<const tokenization::ChatMessage> messages,
                            std::span<const tokenization::ChatTool> tools,
                            const tokenization::ChatTemplateOptions& options,
                            const Config& cfg, std::string* error_msg) {
  if (error_msg != nullptr)
    error_msg->clear();
  const auto draft = DraftPrompt(messages, tools, options, error_msg);
  if (!draft.has_value())
    return std::nullopt;

  std::optional<tokenization::TokenId> content_image;
  std::optional<tokenization::TokenId> image_token;
  if (!draft->images.empty()) {
    content_image = OneToken(tokenizer, kContentImage, error_msg);
    image_token = OneToken(tokenizer, kImageToken, error_msg);
    if (!content_image.has_value() || !image_token.has_value())
      return std::nullopt;
  }

  tokenization::TokenizerOptions tok;
  tok.add_bos = false;
  tok.add_eos = false;
  tok.parse_special_tokens = true;

  Prompt prompt;
  prompt.formatted = draft->formatted;
  std::size_t cursor = 0;
  std::size_t image_i = 0;
  std::size_t image_tokens = 0;
  while (true) {
    const std::size_t at = draft->formatted.find(kMediaMarker, cursor);
    const std::size_t end =
        at == std::string::npos ? draft->formatted.size() : at;
    const std::vector<tokenization::TokenId> text =
        tokenization::QwenChatTemplate::EncodeRendered(
            tokenizer, draft->formatted, cursor, end, draft->spans, tok);
    prompt.tokens.insert(prompt.tokens.end(), text.begin(), text.end());
    if (at == std::string::npos)
      break;
    if (image_i >= draft->images.size() || !content_image.has_value() ||
        !image_token.has_value()) {
      if (error_msg != nullptr)
        *error_msg = "inkling2 media marker has no image";
      return std::nullopt;
    }
    const tokenization::ChatMessage::ImagePart* part = draft->images[image_i++];
    if (part->bytes == nullptr || part->bytes->empty()) {
      if (error_msg != nullptr)
        *error_msg = "inkling2 image has no bytes";
      return std::nullopt;
    }
    core::ImageSize decoded;
    try {
      decoded = core::ReadImageSize(*part->bytes);
    } catch (const std::exception& ex) {
      if (error_msg != nullptr)
        *error_msg = ex.what();
      return std::nullopt;
    }
    if (decoded.width > static_cast<std::uint32_t>(0x7fffffff) ||
        decoded.height > static_cast<std::uint32_t>(0x7fffffff)) {
      if (error_msg != nullptr)
        *error_msg = "inkling2 image dimensions do not fit the tower";
      return std::nullopt;
    }
    const int n_tokens = TokensFor(static_cast<int>(decoded.height),
                                   static_cast<int>(decoded.width), cfg);
    if (n_tokens <= 0) {
      if (error_msg != nullptr) {
        *error_msg = "inkling2 image exceeds the vision token cap (" +
                     std::to_string(decoded.width) + "x" +
                     std::to_string(decoded.height) + ")";
      }
      return std::nullopt;
    }
    image_tokens += static_cast<std::size_t>(n_tokens);
    if (image_tokens > options.max_image_tokens) {
      if (error_msg != nullptr)
        *error_msg = tokenization::kTooManyImageTokens;
      return std::nullopt;
    }
    prompt.tokens.push_back(*content_image);
    Placement placed;
    placed.pos_begin = static_cast<std::uint32_t>(prompt.tokens.size());
    placed.n_tokens = static_cast<std::uint32_t>(n_tokens);
    placed.width = decoded.width;
    placed.height = decoded.height;
    prompt.tokens.insert(prompt.tokens.end(),
                         static_cast<std::size_t>(n_tokens), *image_token);
    prompt.images.push_back(placed);
    cursor = at + kMediaMarker.size();
  }
  return prompt;
}

}  // namespace superroc::models::inkling2::vision
