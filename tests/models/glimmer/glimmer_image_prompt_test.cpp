// Glimmer 1.0 and 1.5: how the prompt ends with thinking on or off, with and
// without a picture. A picture with thinking off ends the prompt with an
// empty, closed thought, so the model does not think aloud into the reply.
// CPU only, small vocabulary, no model file.

#include <sys/resource.h>
#include <webp/encode.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "src/models/glimmer/glimmer15_chat.hpp"
#include "src/models/glimmer/glimmer_chat.hpp"
#include "src/models/glimmer/vision/prompt.hpp"
#include "src/models/qwen/tokenizer.hpp"

namespace {

namespace tok = superroc::tokenization;

int failures = 0;

void Expect(bool condition, const std::string& message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << "\n";
    ++failures;
  }
}

// Bytes, the control tokens and the recipients in one piece with their equals
// sign, as the model's own vocabulary has them.
std::unique_ptr<tok::QwenTokenizer> SmallVocabulary() {
  std::vector<std::string> tokens;
  for (int byte = 33; byte < 127; ++byte)
    tokens.emplace_back(1, static_cast<char>(byte));
  tokens.emplace_back("\xC4\xA0");  // the space
  tokens.emplace_back("\xC4\x8A");  // the line break
  std::vector<std::string> merges{"\xC4\xA0 t", "\xC4\xA0t o"};
  tokens.insert(tokens.end(), {"\xC4\xA0t", "\xC4\xA0to"});
  for (const std::string word :
       {"assistant", "system", "tool", "user", "=user", "=self", "=get"}) {
    for (std::size_t end = 1; end < word.size(); ++end) {
      merges.push_back(word.substr(0, end) + " " + word[end]);
      tokens.push_back(word.substr(0, end + 1));
    }
  }
  std::unordered_map<std::string, tok::TokenId> special;
  for (const std::string name : {"<|im_start|>", "<|start|>", "<|message|>",
                                 "<|eom|>", "<|eot|>", "<|patch|>"}) {
    special[name] = static_cast<tok::TokenId>(tokens.size());
    tokens.push_back(name);
  }
  return tok::QwenTokenizer::CreateFromVocabulary(tokens, merges, special);
}

constexpr std::string_view kThinkingOnEnd = "<|start|>assistant";
constexpr std::string_view kThinkingOffEnd =
    "<|start|>assistant to=user<|message|>";
constexpr std::string_view kClosedThought =
    "<|start|>assistant to=self<|message|><|eom|>";
constexpr std::string_view kClosedThoughtEnd =
    "<|start|>assistant to=self<|message|><|eom|>"
    "<|start|>assistant to=user<|message|>";
constexpr std::string_view kUserTextEnd = "<|start|>user<|message|>Hi<|eot|>";
constexpr std::string_view kUserPictureEnd =
    "<|start|>user<|message|><|patch|>Hi<|eot|>";

std::vector<tok::ChatMessage> Messages(bool picture) {
  std::vector<tok::ChatMessage> messages{
      tok::ChatMessage(tok::ChatRole::kUser, "Hi")};
  if (picture) {
    messages[0].images.push_back(
        {0, std::make_shared<const std::vector<std::uint8_t>>(
                std::vector<std::uint8_t>{0})});
  }
  return messages;
}

std::string Label(bool thinking, bool picture) {
  return std::string(thinking ? ", thinking on" : ", thinking off") +
         (picture ? ", picture" : ", no picture");
}

void CheckEnds(const tok::QwenTokenizer& tokenizer, bool template_15) {
  const std::string name = template_15 ? "1.5" : "1.0";
  const auto render = [&](const std::vector<tok::ChatMessage>& messages,
                          bool thinking) -> std::string {
    tok::ChatTemplateOptions options;
    options.current_date = "2026-12-19";
    options.enable_thinking = thinking;
    options.add_generation_prompt = true;
    const std::span<const tok::ChatTool> no_tools{};
    std::string error;
    const auto rendered = template_15
                              ? tok::Glimmer15Render(tokenizer, messages,
                                                     no_tools, options, &error)
                              : tok::GlimmerRender(tokenizer, messages,
                                                   no_tools, options, &error);
    Expect(rendered.has_value(), name + ": render refused: " + error);
    return rendered.value_or(std::string{});
  };

  struct Case {
    bool thinking;
    bool picture;
    std::string expected_end;
  };
  const std::vector<Case> cases{
      {true, false, std::string(kUserTextEnd) + std::string(kThinkingOnEnd)},
      {true, true, std::string(kUserPictureEnd) + std::string(kThinkingOnEnd)},
      {false, false, std::string(kUserTextEnd) + std::string(kThinkingOffEnd)},
      {false, true,
       std::string(kUserPictureEnd) + std::string(kClosedThoughtEnd)},
  };
  for (const Case& c : cases) {
    const std::string prompt = render(Messages(c.picture), c.thinking);
    const std::size_t from =
        prompt.size() > 120 ? prompt.size() - 120 : std::size_t{0};
    Expect(prompt.ends_with(c.expected_end),
           name + Label(c.thinking, c.picture) + ": prompt ends '" +
               prompt.substr(from) + "', expected to end '" + c.expected_end +
               "'");
  }
  // Thinking changes only the end of the prompt, nothing before it.
  for (const bool picture : {false, true}) {
    const std::string on = render(Messages(picture), true);
    const std::string off = render(Messages(picture), false);
    const std::string_view off_end =
        picture ? kClosedThoughtEnd : kThinkingOffEnd;
    const bool sized =
        on.size() >= kThinkingOnEnd.size() && off.size() >= off_end.size();
    Expect(sized && on.substr(0, on.size() - kThinkingOnEnd.size()) ==
                        off.substr(0, off.size() - off_end.size()),
           name + (picture ? ", picture" : ", no picture") +
               ": thinking off changed more than the end of the prompt");
  }
  // The earlier reply comes back in the next turn's history with the empty
  // thought in front of it, and the next prompt closes the same way.
  setenv("SUPERROC_FORCE_THINK_OFF", "1", 1);
  for (const bool picture : {false, true}) {
    for (const bool thinking : {true, false}) {
      std::vector<tok::ChatMessage> messages = Messages(picture);
      messages.emplace_back(tok::ChatRole::kAssistant, "Hi.");
      messages.emplace_back(tok::ChatRole::kUser, "More?");
      const std::string prompt = render(messages, thinking);
      const std::string closed =
          picture && !thinking ? std::string(kClosedThought) : std::string{};
      const std::string reply =
          closed + "<|start|>assistant to=user<|message|>Hi.<|eot|>";
      Expect(prompt.find(reply) != std::string::npos,
             name + Label(thinking, picture) +
                 ": reply turn is not rendered as '" + reply + "'");
      const std::string end =
          std::string("<|start|>user<|message|>More?<|eot|>") +
          (thinking  ? std::string(kThinkingOnEnd)
           : picture ? std::string(kClosedThoughtEnd)
                     : std::string(kThinkingOffEnd));
      Expect(prompt.ends_with(end), name + Label(thinking, picture) +
                                        ": next prompt does not end '" + end +
                                        "'");
    }
  }
  // A picture that comes later leaves the turns before it as they were, so the
  // saved conversation still fits.
  {
    std::vector<tok::ChatMessage> messages = Messages(false);
    messages.emplace_back(tok::ChatRole::kAssistant, "Hi.");
    messages.emplace_back(tok::ChatRole::kUser, "More?");
    const std::string before = render(messages, false);
    const std::string kept =
        before.substr(0, before.rfind("<|start|>user<|message|>"));
    messages.back().images = Messages(true).front().images;
    const std::string after = render(messages, false);
    Expect(after.starts_with(kept),
           name + ": a later picture changed the turns before it");
    Expect(after.ends_with(kClosedThoughtEnd),
           name + ": a later picture did not change the end");
  }
}

// The pictures of a prompt are counted before the first one takes memory: a
// file of a hundred bytes can hold one of a thousand pixels on each side.
void CheckManyPictures(const tok::QwenTokenizer& tokenizer) {
  namespace vision = superroc::models::glimmer::vision;
  constexpr int kEdge = 1008;  // 36 x 36 tokens.
  const std::vector<std::uint8_t> grey(std::size_t{kEdge} * kEdge * 3, 128);
  std::uint8_t* encoded = nullptr;
  const std::size_t size =
      WebPEncodeLosslessRGB(grey.data(), kEdge, kEdge, 3 * kEdge, &encoded);
  const auto file = std::make_shared<const std::vector<std::uint8_t>>(
      encoded, encoded + size);
  WebPFree(encoded);
  const auto prepare = [&](std::size_t pictures, std::size_t limit,
                           std::string* error) {
    std::vector<tok::ChatMessage> messages{
        tok::ChatMessage(tok::ChatRole::kUser, "Hi")};
    for (std::size_t i = 0; i < pictures; ++i)
      messages[0].images.push_back({0, file});
    tok::ChatTemplateOptions options;
    options.max_image_tokens = limit;
    return vision::Prepare(tokenizer, vision::Renderer::kGlimmer15, messages,
                           {}, options, error);
  };
  const auto peak_mebibytes = [] {
    rusage usage{};
    ::getrusage(RUSAGE_SELF, &usage);
    return usage.ru_maxrss / 1024;
  };
  std::string error;
  const auto before = peak_mebibytes();
  const auto fits = prepare(4, 4 * 36 * 36, &error);
  Expect(fits.has_value() && fits->images.size() == 4,
         "pictures that fit are read: " + error);
  Expect(peak_mebibytes() - before < 200, "four pictures take little memory");
  Expect(!prepare(4, 4 * 36 * 36 - 1, &error).has_value() &&
             error == tok::kTooManyImageTokens,
         "pictures that do not fit are refused: " + error);
  const auto start = std::chrono::steady_clock::now();
  Expect(!prepare(3000, 131072, &error).has_value() &&
             error == tok::kTooManyImageTokens,
         "thousands of pictures are refused: " + error);
  Expect(std::chrono::steady_clock::now() - start < std::chrono::seconds(1) &&
             peak_mebibytes() - before < 200,
         "before one of them is decoded");
}

}  // namespace

int main() {
  const auto small = SmallVocabulary();
  Expect(small != nullptr, "the small vocabulary loads");
  if (small) {
    CheckManyPictures(*small);
    for (const bool template_15 : {false, true}) {
      CheckEnds(*small, template_15);
    }
  }
  if (failures == 0)
    std::cout << "glimmer_image_prompt_test passed\n";
  return failures == 0 ? 0 : 1;
}
