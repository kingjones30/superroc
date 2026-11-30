// Inkling 2: tokenizer equality against fixtures/tokens.jsonl -- the 12
// reference strings llama-tokenize encoded (ids under special-token
// parsing and under plain BPE), plus the rendered golden prompt's 27 tokens.
// Opens SUPERROC_INK_GGUF (tokenizer only). Exits 77 (SKIP) when absent.

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/json.hpp"
#include "src/models/qwen/tokenizer.hpp"

namespace {

namespace fs = std::filesystem;
namespace json = superroc::json;

std::vector<superroc::tokenization::TokenId> IdsOf(const json::Value& row,
                                                   const char* field) {
  std::vector<superroc::tokenization::TokenId> ids;
  const json::Value* node = row.find(field);
  if (node == nullptr || !node->is_array()) {
    return ids;
  }
  ids.reserve(node->size());
  for (const json::Value& id : node->items()) {
    ids.push_back(static_cast<superroc::tokenization::TokenId>(id.as_size(0)));
  }
  return ids;
}

// The single-message golden prompt: llama.cpp counted 27 input tokens for it.
constexpr std::string_view kGoldenPrompt =
    "<|message_system|><|content_text|>Thinking effort level: "
    "0.9<|end_message|>"
    "<|message_user|><|content_text|>What is the capital of France? Answer in "
    "one word.<|end_message|>";

}  // namespace

int main() {
  const char* gguf_env = std::getenv("SUPERROC_INK_GGUF");
  fs::path gguf;
  if (gguf_env != nullptr && gguf_env[0] != '\0') {
    gguf = fs::path(gguf_env);
  } else if (const char* home = std::getenv("HOME");
             home != nullptr && home[0] != '\0') {
    gguf = fs::path(home) / "models" / "inkling2-mini" /
           "Inkling-2-Mini-IQ4_NL.gguf";
  }
  if (gguf.empty() || !fs::exists(gguf)) {
    std::cout << "SKIP inkling2_tokenizer_test: GGUF is absent\n";
    return 77;
  }

#ifndef INK_TOKREF
  std::cout << "FAIL inkling2_tokenizer_test: INK_TOKREF is unset\n";
  return 1;
#else
  const fs::path tokref(INK_TOKREF);
  if (!fs::exists(tokref)) {
    std::cout << "FAIL inkling2_tokenizer_test: missing " << tokref << "\n";
    return 1;
  }

  std::string error;
  const auto reader = superroc::core::GgufReader::OpenFile(gguf, &error);
  if (reader == nullptr) {
    std::cout << "FAIL inkling2_tokenizer_test: cannot open GGUF: " << error
              << "\n";
    return 1;
  }
  auto tokenizer =
      superroc::tokenization::QwenTokenizer::CreateFromGguf(*reader, &error);
  if (tokenizer == nullptr) {
    std::cout << "FAIL inkling2_tokenizer_test: cannot load tokenizer: "
              << error << "\n";
    return 1;
  }

  int failures = 0;
  // Inkling 2 asks for no BOS: the raw prompt starts with its first control
  // token, exactly as llama.cpp fed it.
  if (!tokenizer->UsesInkling2PreTokenizer()) {
    std::cout << "FAIL: pre tokenizer is not inkling2\n";
    ++failures;
  }
  if (tokenizer->RawPromptBos().has_value()) {
    std::cout << "FAIL: raw prompts must not get a BOS\n";
    ++failures;
  }
  constexpr superroc::tokenization::TokenId kEos = 200006;
  constexpr superroc::tokenization::TokenId kPad = 199999;
  if (tokenizer->GetEosTokenId() != kEos) {
    std::cout << "FAIL: eos id " << tokenizer->GetEosTokenId() << " expected "
              << kEos << "\n";
    ++failures;
  }
  if (!tokenizer->IsStopToken(kEos)) {
    std::cout << "FAIL: eos is not a stop token\n";
    ++failures;
  }
  if (tokenizer->GetPadTokenId() != kPad) {
    std::cout << "FAIL: pad id " << tokenizer->GetPadTokenId() << " expected "
              << kPad << "\n";
    ++failures;
  }
  if (tokenizer->GetVocabSize() != 200058) {
    std::cout << "FAIL: vocab " << tokenizer->GetVocabSize()
              << " expected 200058\n";
    ++failures;
  }
  // Reference string 10 pins two control ids: <|message_user|> 200000 and
  // <|end_message|> 200010. The remaining framing tokens must exist as
  // specials; their ids are not pinned by any evidence yet.
  const auto user_token = tokenizer->FindSpecialToken("<|message_user|>");
  if (!user_token.has_value() || *user_token != 200000) {
    std::cout << "FAIL: <|message_user|> id "
              << (user_token.has_value() ? std::to_string(*user_token)
                                         : std::string("missing"))
              << " expected 200000\n";
    ++failures;
  }
  const auto end_message = tokenizer->FindSpecialToken("<|end_message|>");
  if (!end_message.has_value() || *end_message != 200010) {
    std::cout << "FAIL: <|end_message|> id "
              << (end_message.has_value() ? std::to_string(*end_message)
                                          : std::string("missing"))
              << " expected 200010\n";
    ++failures;
  }
  for (const char* token :
       {"<|message_system|>", "<|message_model|>", "<|message_tool|>",
        "<|content_text|>", "<|content_thinking|>", "<|content_xml|>",
        "<|content_invoke_tool_json|>", "<|content_model_end_sampling|>"}) {
    if (!tokenizer->FindSpecialToken(token).has_value()) {
      std::cout << "FAIL: missing special token " << token << "\n";
      ++failures;
    }
  }
  if (failures != 0) {
    std::cout << "FAIL inkling2_tokenizer_test: " << failures
              << " tokenizer property check(s)\n";
    return 1;
  }
  std::cout << "PASS inkling2_tokenizer_test: pre=inkling2 vocab=200058 "
               "eos=200006 pad=199999 no BOS <|message_user|>=200000 "
               "<|end_message|>=200010\n";

  superroc::tokenization::TokenizerOptions special;
  special.add_bos = false;
  special.add_eos = false;
  special.parse_special_tokens = true;
  superroc::tokenization::TokenizerOptions plain = special;
  plain.parse_special_tokens = false;

  std::ifstream input(tokref);
  std::string line;
  int n = 0;
  failures = 0;
  while (std::getline(input, line)) {
    if (line.empty()) {
      continue;
    }
    ++n;
    json::Value row;
    try {
      row = json::parse(line);
    } catch (const std::exception& e) {
      std::cout << "FAIL line " << n << ": parse: " << e.what() << "\n";
      ++failures;
      continue;
    }
    const std::string text = row.member_str("string");
    const auto expected_special = IdsOf(row, "ids_special");
    const auto expected_plain = IdsOf(row, "ids_plain");
    if (expected_special.empty() || expected_plain.empty()) {
      std::cout << "FAIL line " << n << ": missing ids arrays\n";
      ++failures;
      continue;
    }
    const auto actual_special = tokenizer->Encode(text, special);
    const auto actual_plain = tokenizer->Encode(text, plain);
    const bool ok_special = actual_special == expected_special;
    const bool ok_plain = actual_plain == expected_plain;
    if (ok_special && ok_plain) {
      const auto decoded = tokenizer->Decode(actual_special);
      if (decoded != text) {
        std::cout << "FAIL " << n << ": decode round trip differs ("
                  << decoded.size() << " bytes of " << text.size() << ")\n";
        ++failures;
        continue;
      }
      std::cout << "PASS " << n << ": " << actual_special.size()
                << " ids match both modes\n";
      continue;
    }
    ++failures;
    const auto& actual = ok_special ? actual_plain : actual_special;
    const auto& expected = ok_special ? expected_plain : expected_special;
    std::size_t first = 0;
    while (first < actual.size() && first < expected.size() &&
           actual[first] == expected[first]) {
      ++first;
    }
    std::cout << "FAIL " << n << ": " << (ok_special ? "plain" : "special")
              << " mode first mismatch at index " << first << " (actual "
              << actual.size() << " ids, expected " << expected.size()
              << " ids)\n";
  }

  if (n != 12) {
    std::cout << "FAIL inkling2_tokenizer_test: expected 12 lines, got " << n
              << "\n";
    return 1;
  }
  if (failures != 0) {
    std::cout << "FAIL inkling2_tokenizer_test: " << failures
              << " line(s) differ\n";
    return 1;
  }
  std::cout << "PASS inkling2_tokenizer_test: all " << n
            << " lines match, decode round trips\n";

  // Evidence: the rendered golden prompt is 27 tokens.
  const auto golden = tokenizer->Encode(std::string(kGoldenPrompt), special);
  if (golden.size() != 27) {
    std::cout << "FAIL inkling2_tokenizer_test: golden prompt tokenizes to "
              << golden.size() << " tokens, expected 27\n";
    return 1;
  }
  std::cout << "PASS inkling2_tokenizer_test: golden prompt = 27 tokens\n";
  return 0;
#endif
}
