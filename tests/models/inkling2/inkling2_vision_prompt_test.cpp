// Image tokens sit where llama.cpp places them for the V1 prompt:
// template, then the media split, then <|content_image|> and one slot per
// merged patch. The gate is the test image: slots at positions 14..157 of
// 167. String checks run with no GGUF. The token check needs the text GGUF
// and the test image (exit 77 when either is absent).

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/image.hpp"
#include "src/models/inkling2/inkling2_chat.hpp"
#include "src/models/inkling2/vision/preprocess.hpp"
#include "src/models/inkling2/vision/prompt.hpp"
#include "src/models/qwen/chat_template.hpp"
#include "src/models/qwen/tokenizer.hpp"

namespace {

namespace fs = std::filesystem;
using superroc::tokenization::ChatMessage;
using superroc::tokenization::ChatRole;
using superroc::tokenization::ChatTemplateOptions;
using superroc::tokenization::TokenId;
namespace vision = superroc::models::inkling2::vision;

int g_failures = 0;

ChatTemplateOptions Options() {
  ChatTemplateOptions options;
  options.add_generation_prompt = true;
  return options;
}

const std::string kEffort =
    "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_"
    "message|>";

ChatMessage WithImage(ChatRole role, std::string content, std::size_t offset,
                      std::vector<std::uint8_t> bytes, std::string name = {}) {
  ChatMessage message{role, std::move(content), std::move(name)};
  ChatMessage::ImagePart image;
  image.offset = offset;
  image.bytes =
      std::make_shared<const std::vector<std::uint8_t>>(std::move(bytes));
  message.images.push_back(std::move(image));
  return message;
}

void ExpectString(const std::string& label, const std::string& expected,
                  const std::optional<std::string>& actual) {
  if (actual.has_value() && *actual == expected) {
    std::cout << "PASS " << label << "\n";
    return;
  }
  ++g_failures;
  std::cout << "FAIL " << label
            << "\n  actual:   " << (actual ? *actual : std::string("<none>"))
            << "\n  expected: " << expected << "\n";
}

void ExpectRefuse(const std::string& label,
                  const std::optional<std::string>& actual,
                  const std::string& error) {
  if (!actual.has_value() && !error.empty()) {
    std::cout << "PASS " << label << ": " << error << "\n";
    return;
  }
  ++g_failures;
  std::cout << "FAIL " << label << ": expected a refusal\n";
}

void Expect(bool ok, const std::string& label) {
  if (ok) {
    std::cout << "PASS " << label << "\n";
    return;
  }
  ++g_failures;
  std::cout << "FAIL " << label << "\n";
}

std::string Ids(const std::vector<TokenId>& tokens, std::size_t begin,
                std::size_t end) {
  std::string out;
  for (std::size_t i = begin; i < end && i < tokens.size(); ++i) {
    if (!out.empty())
      out.push_back(',');
    out.append(std::to_string(tokens[i]));
  }
  return out;
}

}  // namespace

int main() {
  const vision::Config cfg;
  Expect(vision::TokensFor(448, 448, cfg) == 144, "tokens 448 -> 144");
  Expect(vision::TokensFor(1024, 1024, cfg) == 676, "tokens 1024 -> 676");
  // A photo over the token cap is read smaller, in about its own shape.
  const auto photo = vision::ReadSize(3000, 4000, cfg);
  Expect(photo.width == 2920 && photo.height == 2200, "a photo of 12 MP");
  Expect(vision::TokensFor(3000, 4000, cfg) == 73 * 55, "its tokens");
  const auto fits = vision::ReadSize(2400, 2700, cfg);
  Expect(fits.width == 2700 && fits.height == 2400, "one that fits stays");
  for (const auto& [height, width] :
       {std::pair{20, 400000}, std::pair{400000, 20}, std::pair{20000, 20000},
        std::pair{2561, 2560}}) {
    const int tokens = vision::TokensFor(height, width, cfg);
    Expect(tokens > 0 && tokens <= 4096, "any shape fits");
  }
  {
    // Means of the pixels that a new one covers, also of parts of them.
    const std::vector<std::uint8_t> rgb{0,  0,  0,  10, 20, 30,  20, 40,  60,
                                        30, 60, 90, 40, 80, 120, 50, 100, 150};
    Expect(vision::Shrink(rgb.data(), 1, 6, {3, 1}) ==
               std::vector<std::uint8_t>{5, 10, 15, 25, 50, 75, 45, 90, 135},
           "pairs in a row");
    Expect(vision::Shrink(rgb.data(), 6, 1, {1, 2}) ==
               std::vector<std::uint8_t>{10, 20, 30, 40, 80, 120},
           "threes in a column");
    Expect(vision::Shrink(rgb.data(), 1, 3, {2, 1}) ==
               std::vector<std::uint8_t>{3, 7, 10, 17, 33, 50},
           "one and a half");
    Expect(vision::Shrink(rgb.data(), 2, 3, {3, 2}) == rgb, "nothing to do");
  }

  {
    const std::vector<ChatMessage> messages{
        {ChatRole::kUser,
         "What is the capital of France? Answer in one word."}};
    std::string error;
    ExpectString(
        "no-image matches the text render",
        "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_"
        "message|><|message_user|><|content_text|>What is the capital of "
        "France? Answer in one word.<|end_message|>",
        vision::Format(messages, {}, Options(), &error));
  }

  // V1 formatted string: the marker was prepended to "Describe the image."
  {
    const std::vector<ChatMessage> messages{
        WithImage(ChatRole::kUser, "Describe the image.", 0, {1})};
    ExpectString(
        "v1 formatted",
        "<|message_system|><|content_text|>Thinking effort level: "
        "0.9<|end_message|><|message_user|><__media__><|end_message|><|"
        "message_user|><|content_text|>Describe the image.<|end_message|>",
        vision::Format(messages, {}, Options()));
  }

  {
    const std::string text = "Describe the image.";
    const std::vector<ChatMessage> messages{
        WithImage(ChatRole::kUser, text, text.size(), {1})};
    ExpectString("image after text",
                 kEffort +
                     "<|message_user|><|content_text|>Describe the image.<|end_"
                     "message|><|message_user|><__media__><|end_message|>",
                 vision::Format(messages, {}, Options()));
  }

  {
    const std::vector<ChatMessage> messages{
        WithImage(ChatRole::kUser, "AB", 1, {1})};
    ExpectString(
        "image between text",
        kEffort +
            "<|message_user|><|content_text|>A<|end_message|><|message_user|>"
            "<__media__><|end_message|><|message_user|><|content_text|>B<|end_"
            "message|>",
        vision::Format(messages, {}, Options()));
  }

  {
    ChatMessage message{ChatRole::kUser, "Z"};
    for (int i = 0; i < 2; ++i) {
      ChatMessage::ImagePart image;
      image.offset = 0;
      image.bytes = std::make_shared<const std::vector<std::uint8_t>>(1, 1);
      message.images.push_back(std::move(image));
    }
    const std::vector<ChatMessage> messages{std::move(message)};
    ExpectString(
        "two images keep input order",
        kEffort +
            "<|message_user|><__media__><|end_message|><|message_user|>"
            "<__media__><|end_message|><|message_user|><|content_text|>Z<|end_"
            "message|>",
        vision::Format(messages, {}, Options()));
  }

  {
    const std::vector<ChatMessage> messages{
        WithImage(ChatRole::kUser, "", 0, {1})};
    ExpectString("image only",
                 kEffort + "<|message_user|><__media__><|end_message|>",
                 vision::Format(messages, {}, Options()));
  }

  {
    const std::vector<ChatMessage> messages{
        WithImage(ChatRole::kTool, "x", 0, {1}, "get_weather")};
    ExpectString(
        "tool image keeps the call name",
        kEffort +
            "<|message_tool|>get_weather<__media__><|end_message|><|"
            "message_tool|>get_weather<|content_text|>x<|end_message|>",
        vision::Format(messages, {}, Options()));
  }

  {
    std::string error;
    const std::vector<ChatMessage> messages{
        WithImage(ChatRole::kAssistant, "look", 0, {1})};
    ExpectRefuse("assistant image",
                 vision::Format(messages, {}, Options(), &error), error);
  }
  {
    std::string error;
    const std::vector<ChatMessage> messages{
        WithImage(ChatRole::kSystem, "look", 0, {1})};
    ExpectRefuse("system image",
                 vision::Format(messages, {}, Options(), &error), error);
  }
  {
    std::string error;
    const std::vector<ChatMessage> messages{
        WithImage(ChatRole::kUser, "see <__media__>", 0, {1})};
    ExpectRefuse("literal marker",
                 vision::Format(messages, {}, Options(), &error), error);
  }
  {
    std::string error;
    const std::vector<ChatMessage> messages{
        WithImage(ChatRole::kUser, "hi", 3, {1})};
    ExpectRefuse("offset past content",
                 vision::Format(messages, {}, Options(), &error), error);
  }
  {
    std::string error;
    const std::vector<ChatMessage> messages{{ChatRole::kDeveloper, "d"}};
    const std::vector<ChatMessage> system{{ChatRole::kSystem, "d"}};
    const auto developer = vision::Format(messages, {}, Options(), &error);
    if (!developer || developer != vision::Format(system, {}, Options())) {
      ++g_failures;
      std::cout << "FAIL developer message is a system message: " << error
                << "\n";
    }
  }

  if (g_failures != 0) {
    std::cout << "FAIL inkling2_vision_prompt_test: " << g_failures
              << " string case(s)\n";
    return 1;
  }

  const char* gguf_env = std::getenv("SUPERROC_INK_GGUF");
  fs::path gguf = gguf_env != nullptr && gguf_env[0] != '\0'
                      ? fs::path(gguf_env)
                      : fs::path();
  const char* image_env = std::getenv("SUPERROC_INK_IMAGE");
  fs::path image_path = image_env != nullptr && image_env[0] != '\0'
                            ? fs::path(image_env)
                            : fs::path();
  if (!fs::is_regular_file(gguf) || !fs::is_regular_file(image_path)) {
    std::cout << "SKIP token leg: GGUF or test image is absent\n";
    return 77;
  }

  std::string error;
  const auto reader = superroc::core::GgufReader::OpenFile(gguf, &error);
  if (reader == nullptr) {
    std::cout << "FAIL open gguf: " << error << "\n";
    return 1;
  }
  auto tokenizer =
      superroc::tokenization::QwenTokenizer::CreateFromGguf(*reader, &error);
  if (tokenizer == nullptr) {
    std::cout << "FAIL tokenizer: " << error << "\n";
    return 1;
  }

  {
    const std::vector<ChatMessage> messages{
        {ChatRole::kUser,
         "What is the capital of France? Answer in one word."}};
    const auto plain = superroc::tokenization::Inkling2RenderAndTokenize(
        *tokenizer, messages, {}, Options(), &error);
    const auto placed =
        vision::Place(*tokenizer, messages, {}, Options(), cfg, &error);
    if (!plain.has_value() || !placed.has_value() || plain->size() != 27 ||
        placed->tokens != *plain || !placed->images.empty()) {
      std::cout << "FAIL no-image tokens differ from the text render\n";
      return 1;
    }
    std::cout << "PASS no-image tokens: 27\n";
  }

  std::vector<std::uint8_t> png;
  try {
    png = superroc::core::ReadImageFile(image_path);
  } catch (const std::exception& ex) {
    std::cout << "FAIL read image: " << ex.what() << "\n";
    return 1;
  }
  ChatMessage message =
      WithImage(ChatRole::kUser, "Describe the image.", 0, std::move(png));
  const std::vector<ChatMessage> messages{std::move(message)};
  const auto placed =
      vision::Place(*tokenizer, messages, {}, Options(), cfg, &error);
  if (!placed.has_value()) {
    std::cout << "FAIL place: " << error << "\n";
    return 1;
  }

  const auto matches = [&](std::string_view spelling, TokenId expected) {
    if (const auto id = tokenizer->FindSpecialToken(spelling); id.has_value()) {
      return *id == expected;
    }
    return tokenizer->GetVocabSize() > expected &&
           tokenizer->DecodeToken(expected) == spelling;
  };
  const bool ids_ok = matches("<|content_image|>", 200005) &&
                      matches("<|unused_200054|>", 200054) &&
                      matches("<|message_system|>", 200002) &&
                      matches("<|content_text|>", 200004) &&
                      matches("<|end_message|>", 200010) &&
                      matches("<|message_user|>", 200000);
  if (!ids_ok) {
    std::cout << "FAIL special ids"
              << " content_image=" << tokenizer->DecodeToken(200005)
              << " image=" << tokenizer->DecodeToken(200054)
              << " system=" << tokenizer->DecodeToken(200002)
              << " text=" << tokenizer->DecodeToken(200004)
              << " end=" << tokenizer->DecodeToken(200010)
              << " user=" << tokenizer->DecodeToken(200000) << "\n";
    return 1;
  }

  bool slots_ok =
      placed->images.size() == 1 && placed->tokens.size() == 167 &&
      placed->images[0].pos_begin == 14 && placed->images[0].n_tokens == 144 &&
      placed->images[0].width == 448 && placed->images[0].height == 448 &&
      placed->tokens[0] == 200002 && placed->tokens[1] == 200004 &&
      placed->tokens[11] == 200010 && placed->tokens[12] == 200000 &&
      placed->tokens[13] == 200005 && placed->tokens[158] == 200010 &&
      placed->tokens[159] == 200000 && placed->tokens[160] == 200004 &&
      placed->tokens[166] == 200010;
  if (slots_ok) {
    for (std::uint32_t i = 14; i < 158; ++i) {
      if (placed->tokens[i] != 200054)
        slots_ok = false;
    }
    for (std::size_t i = 0; i < placed->tokens.size(); ++i) {
      if ((i < 14 || i >= 158) && placed->tokens[i] == 200054)
        slots_ok = false;
    }
  }
  std::cout << "INKVIS n_tokens=" << placed->tokens.size() << " image_begin="
            << (placed->images.empty() ? 0 : placed->images[0].pos_begin)
            << " image_n="
            << (placed->images.empty() ? 0 : placed->images[0].n_tokens)
            << " width="
            << (placed->images.empty() ? 0 : placed->images[0].width)
            << " height="
            << (placed->images.empty() ? 0 : placed->images[0].height)
            << " prefix=" << Ids(placed->tokens, 0, 14)
            << " suffix=" << Ids(placed->tokens, 158, 167) << "\n";
  if (!slots_ok) {
    std::cout << "FAIL placement is not 14..157 of 167\n";
    return 1;
  }
  std::cout << "PASS inkling2_vision_prompt_test\n";
  return 0;
}
