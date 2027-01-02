#include "src/models/minicpmo/prompt.hpp"

#include <algorithm>
#include <fstream>
#include <iostream>
#include <stdexcept>

#include "src/core/json.hpp"
#include "src/models/qwen/vision/prompt.hpp"

namespace mo = superroc::models::minicpmo;
using superroc::json::Value;

void Check(const auto& values, const Value& expected, std::string label) {
  if (values.size() != expected.size())
    throw std::runtime_error(label + " length mismatch");
  for (std::size_t i = 0; i < values.size(); ++i)
    if (static_cast<std::size_t>(values[i]) != expected.items()[i].as_size())
      throw std::runtime_error(label + " mismatch at " + std::to_string(i) +
                               " got " + std::to_string(values[i]) +
                               " expected " +
                               std::to_string(expected.items()[i].as_size()));
}

void Bounds(const auto& ranges, const Value& expected) {
  if (ranges.size() != expected.size())
    throw std::runtime_error("row range count mismatch");
  for (std::size_t i = 0; i < ranges.size(); ++i)
    Check(std::array{ranges[i].begin, ranges[i].end}, expected.items()[i],
          "bounds");
}

namespace tok = superroc::tokenization;

// The no-GGUF run takes only ordinary text IDs from the reference. Strip
// complete media blocks and reconstruct them from image sizes and durations.
std::vector<mo::Piece> TextPieces(const Value& ids) {
  using Kind = mo::Piece::Kind;
  const auto& values = ids.items();
  auto id = [&](std::size_t i) { return values.at(i).as_size(); };
  std::vector<mo::Piece> out;
  unsigned number = 0;
  for (std::size_t i = 0; i < values.size();) {
    if (id(i) == 248090) {
      out.push_back({Kind::kPicture, {15U + number++}});
      while (id(i) != 248079)
        ++i;
      ++i;
      while (i < values.size()) {
        if (id(i) == 198 && i + 1 < values.size() && id(i + 1) == 248088)
          ++i;
        if (id(i) != 248088)
          break;
        while (id(i) != 248089)
          ++i;
        ++i;
      }
    } else if (id(i) == 248070) {
      out.push_back({Kind::kSound, {}});
      while (id(i) != 248071)
        ++i;
      ++i;
    } else {
      if (out.empty() || out.back().kind != Kind::kText)
        out.push_back({Kind::kText, {}});
      out.back().ids.push_back(id(i++));
    }
  }
  return out;
}

mo::Rendered RenderCase(Value& record) {
  std::vector<tok::ChatMessage> messages;
  std::vector<tok::ChatTool> tools;
  for (const auto& tool : record["tools"].items()) {
    tok::ChatTool entry;
    entry.name = tool.find("function")->member_str("name");
    entry.definition_json = tool.dump();
    tools.push_back(std::move(entry));
  }
  for (const auto& turn : record["messages"].items()) {
    const auto role = turn.member_str("role");
    auto& message = messages.emplace_back();
    message.role = role == "system"      ? tok::ChatRole::kSystem
                   : role == "assistant" ? tok::ChatRole::kAssistant
                   : role == "tool"      ? tok::ChatRole::kTool
                                         : tok::ChatRole::kUser;
    const auto& content = *turn.find("content");
    if (content.is_string())
      message.content = content.str();
    for (const auto& part : content.items()) {
      if (!message.content.empty())
        message.content.push_back('\n');
      if (part.contains("image"))
        message.content.append(mo::kPicture);
      else if (part.contains("input_audio"))
        message.content.append(mo::kSound);
      else
        message.content += part.member_str("text");
    }
    if (const auto* calls = turn.find("tool_calls"))
      for (const auto& call : calls->items())
        message.tool_calls.push_back(
            {{}, call.find("function")->member_str("name"), {}});
  }
  tok::ChatTemplateOptions options;
  options.enable_thinking = record["thinking"].as_bool();
  return mo::Render(messages, tools, options);
}

int main(int argc, char** argv) try {
  if (argc != 2 && argc != 3)
    throw std::runtime_error(
        "usage: minicpmo_prompt_test [TEXT.gguf] prompt.jsonl");
  std::unique_ptr<tok::QwenTokenizer> tokenizer;
  if (argc == 3) {
    std::string error;
    auto reader = superroc::core::GgufReader::OpenFile(argv[1], &error);
    if (!reader)
      throw std::runtime_error(error);
    tokenizer = tok::QwenTokenizer::CreateFromGguf(*reader, &error);
    if (!tokenizer || !mo::Recognizes(*tokenizer))
      throw std::runtime_error("MiniCPM-o tokenizer required " + error);
  }
  // Marker IDs from prompt.jsonl, including the single newline between slices.
  constexpr mo::MediaTokens words{{248078, 248079, 248088, 248089, 198},
                                  248077,
                                  248090,
                                  248091,
                                  248070,
                                  248071};
  std::ifstream file(argv[argc - 1]);
  std::string line;
  unsigned cases = 0;
  while (std::getline(file, line)) {
    auto record = superroc::json::parse(line);
    std::vector<mo::vision::Layout> images;
    std::vector<std::size_t> samples;
    for (const auto& pic : record["images"].items())
      images.push_back(
          mo::vision::Plan({static_cast<unsigned>(pic.member_size("width")),
                            static_cast<unsigned>(pic.member_size("height"))}));
    for (const auto& wav : record["sounds"].items())
      samples.push_back(wav.member_size("samples"));
    const auto rendered = RenderCase(record);
    const auto expected = record.member_str("rendered");
    if (rendered.text != expected) {
      const auto offset =
          std::mismatch(rendered.text.begin(), rendered.text.end(),
                        expected.begin(), expected.end())
              .first -
          rendered.text.begin();
      throw std::runtime_error(
          "render mismatch in case " + std::to_string(cases) + " at " +
          std::to_string(offset) + " got " +
          Value(rendered.text.substr(offset, 48)).dump() + " expected " +
          Value(expected.substr(offset, 48)).dump());
    }
    const auto limit = record["ids"].size();
    const auto result =
        tokenizer ? mo::Expand(*tokenizer, rendered.text, images, samples,
                               limit, rendered.content, rendered.stable)
                  : mo::Assemble(words, TextPieces(record["ids"]), images,
                                 samples, limit);
    Check(result.tokens, record["ids"], "case " + std::to_string(cases));
    Bounds(result.pictures, record["image_bounds"]);
    Bounds(result.sounds, record["audio_bounds"]);
    for (unsigned axis = 0; axis < result.positions.axes.size(); ++axis)
      Check(result.positions.axes[axis], record["axes"].items().at(axis),
            "canvas case " + std::to_string(cases));
    superroc::models::qwen::vision::RopeLayout rope;
    // Serving uploads only through the last media closing token. Text
    // afterwards, including generated tokens, uses the descriptor delta.
    std::uint32_t length = 0;
    for (const auto& range : result.pictures)
      length = std::max(length, range.end + 1);
    for (const auto& range : result.sounds)
      length = std::max(length, range.end + 1);
    rope.SetCanvas(result.positions.axes, length);
    rope.Validate(limit);
    if (rope.Position(limit)[0] != result.positions.next)
      throw std::runtime_error("wrong next decode position");
    const auto saved = rope.Prefix(limit);
    if (saved.Delta() !=
        result.positions.next - static_cast<std::int64_t>(limit))
      throw std::runtime_error("incorrect continuation position delta");
    for (unsigned i = 0; i < limit; ++i) {
      const auto position = saved.Position(i);
      for (unsigned axis = 0; axis < position.size(); ++axis)
        if (position[axis] != result.positions.axes[axis][i])
          throw std::runtime_error("incorrect restored canvas");
    }
    ++cases;
  }
  if (cases != 40 || !file.eof())
    throw std::runtime_error("expected 40 complete reference cases");
  std::cout << (tokenizer ? "GGUF " : "pretokenized ") << cases
            << " prompts matched\n";
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
