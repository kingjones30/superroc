// Hy4.1 Flash: the tokenizer built from the model's own words against the ids
// the tokenizers library gives the same 60 texts.
//
// The words, the merges and the added tokens come from the files that
// golden/make_tokenizer.py writes out of the model's tokenizer.json
// (vocab_files.hpp); without them the test is skipped.

#include "src/models/qwen/tokenizer.hpp"

#include <cstddef>
#include <cstdint>
#include <iostream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "src/core/json.hpp"
#include "tests/models/hy4_flash/golden/hy4_tokenizer_golden.hpp"
#include "tests/models/hy4_flash/vocab_files.hpp"

namespace {

namespace json = superroc::json;
using superroc::tokenization::TokenId;

std::vector<std::string> SplitLines(std::string_view text) {
  std::vector<std::string> lines;
  std::size_t start = 0;
  while (start < text.size()) {
    const std::size_t end = text.find('\n', start);
    if (end == std::string_view::npos) {
      lines.emplace_back(text.substr(start));
      break;
    }
    lines.emplace_back(text.substr(start, end - start));
    start = end + 1;
  }
  return lines;
}

}  // namespace

int main() {
  using namespace superroc::testing::hy4;

  VocabFiles files;
  if (!files.Load()) {
    std::cout << "SKIP hy4_tokenizer_test: SUPERROC_HY4_VOCAB names no word "
                 "list\n";
    return 77;
  }
  // The vocabulary: one entry per line, the line number is its id.
  const auto vocab = SplitLines(files.vocab);
  if (vocab.empty() || vocab.size() != 120000) {
    std::cout << "FAIL hy4_tokenizer_test: the golden vocabulary holds "
              << vocab.size() << " entries, not 120000\n";
    return 1;
  }

  // The added tokens: "<id>\t<content>" per line, after the vocabulary.
  std::vector<std::string> tokens = vocab;
  std::unordered_map<std::string, TokenId> special_tokens;
  for (const std::string& line : SplitLines(files.added)) {
    const auto tab = line.find('\t');
    if (tab == std::string::npos) {
      std::cout << "FAIL hy4_tokenizer_test: an added token has no tab\n";
      return 1;
    }
    const auto id = static_cast<TokenId>(std::stoul(line.substr(0, tab)));
    const std::string content = line.substr(tab + 1);
    if (id != tokens.size()) {
      std::cout << "FAIL hy4_tokenizer_test: the added token id " << id
                << " is not " << tokens.size() << "\n";
      return 1;
    }
    tokens.push_back(content);
    special_tokens[content] = id;
  }

  // The merges: "<left> <right>" per line, the line number is the rank.
  const auto merges = SplitLines(files.merges);
  if (merges.size() != 119744) {
    std::cout << "FAIL hy4_tokenizer_test: the golden merges hold "
              << merges.size() << " entries, not 119744\n";
    return 1;
  }

  std::string error;
  const auto tokenizer =
      superroc::tokenization::QwenTokenizer::CreateFromVocabulary(
          tokens, merges, special_tokens, &error);
  if (tokenizer == nullptr) {
    std::cout << "FAIL hy4_tokenizer_test: cannot load the tokenizer: " << error
              << "\n";
    return 1;
  }
  if (tokenizer->GetVocabSize() != tokens.size()) {
    std::cout << "FAIL hy4_tokenizer_test: the vocabulary holds "
              << tokenizer->GetVocabSize() << " tokens, not " << tokens.size()
              << "\n";
    return 1;
  }

  // The control words are found by their ids, not by their text.
  struct ControlId {
    const char* name;
    TokenId id;
  };
  const ControlId kControls[] = {
      {"<｜hy_start:opensource｜>", 120000},
      {"<｜hy_middle:opensource｜>", 120001},
      {"<｜hy_end:opensource｜>", 120025},
      {"<think:opensource>", 120029},
      {"</think:opensource>", 120030},
      {"<tool_call:opensource>", 120033},
      {"</tool_call:opensource>", 120034},
      {"<tool_calls:opensource>", 120035},
      {"</tool_calls:opensource>", 120036},
      {"<tool_response:opensource>", 120037},
      {"</tool_response:opensource>", 120038},
      {"<｜reasoning_mode:opensource｜>", 120039},
      {"<arg_key:opensource>", 120040},
      {"</arg_key:opensource>", 120041},
      {"<arg_value:opensource>", 120042},
      {"</arg_value:opensource>", 120043},
  };
  for (const ControlId& control : kControls) {
    const auto found = tokenizer->FindSpecialToken(control.name);
    if (!found.has_value() || *found != control.id) {
      std::cout << "FAIL hy4_tokenizer_test: the control word " << control.name
                << " has id " << (found.has_value() ? *found : 0) << ", not "
                << control.id << "\n";
      return 1;
    }
  }

  // The split of the hy_v4 pre_tokenizer: the numbers in groups of three,
  // the CJK runs apart, then the GPT-4o pattern.
  const auto pieces = tokenizer->PreTokenizePieces("1234");
  if (pieces.size() != 2 || pieces[0] != "123" || pieces[1] != "4") {
    std::cout << "FAIL hy4_tokenizer_test: the numbers are not split in "
                 "groups of three\n";
    return 1;
  }
  const auto cjk = tokenizer->PreTokenizePieces("你好abc");
  if (cjk.size() != 2 || cjk[0] != "你好" || cjk[1] != "abc") {
    std::cout << "FAIL hy4_tokenizer_test: the CJK run is not apart\n";
    return 1;
  }

  superroc::tokenization::TokenizerOptions options;
  options.add_bos = false;
  options.add_eos = false;
  options.parse_special_tokens = true;

  int n = 0;
  int failures = 0;
  for (const std::string& line : SplitLines(kTokenRef)) {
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
    const std::string text = row.member_str("text");
    const json::Value* ids_node = row.find("ids");
    if (ids_node == nullptr || !ids_node->is_array()) {
      std::cout << "FAIL line " << n << ": no ids array\n";
      ++failures;
      continue;
    }
    std::vector<TokenId> expected;
    for (const json::Value& id : ids_node->items()) {
      expected.push_back(static_cast<TokenId>(id.as_size(0)));
    }
    const auto actual = tokenizer->Encode(text, options);
    if (actual == expected) {
      std::cout << "PASS " << n << ": " << actual.size() << " ids match\n";
      continue;
    }
    ++failures;
    std::size_t first = 0;
    while (first < actual.size() && first < expected.size() &&
           actual[first] == expected[first]) {
      ++first;
    }
    std::cout << "FAIL " << n << ": first mismatch at index " << first
              << " (actual " << actual.size() << " ids, expected "
              << expected.size() << " ids)\n";
  }

  if (n != 60) {
    std::cout << "FAIL hy4_tokenizer_test: expected 60 lines, got " << n
              << "\n";
    return 1;
  }
  if (failures != 0) {
    std::cout << "FAIL hy4_tokenizer_test: " << failures << " line(s) differ\n";
    return 1;
  }
  std::cout << "PASS hy4_tokenizer_test: all " << n << " lines match\n";
  return 0;
}
