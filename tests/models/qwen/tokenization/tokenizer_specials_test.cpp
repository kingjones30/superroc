// The special tokens of a text: Encode() walks the text once. The reference
// here searches it for every special token, takes the earliest match and the
// longest where two start together, and encodes what lies between.
#include <cstdint>
#include <iostream>
#include <random>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "src/models/qwen/tokenizer.hpp"

namespace {

using superroc::tokenization::QwenTokenizer;
using superroc::tokenization::TokenId;

std::vector<TokenId> Reference(
    const QwenTokenizer& tokenizer,
    const std::unordered_map<std::string, TokenId>& specials,
    std::string_view text) {
  std::vector<TokenId> out;
  const auto plain = [&](std::string_view part) {
    if (part.empty())
      return;
    const auto ids = tokenizer.Encode(part, {.parse_special_tokens = false});
    out.insert(out.end(), ids.begin(), ids.end());
  };
  std::size_t pos = 0;
  while (pos < text.size()) {
    std::size_t at = std::string_view::npos;
    std::size_t length = 0;
    TokenId id = 0;
    for (const auto& [name, token] : specials) {
      const auto found = text.find(name, pos);
      if (found == std::string_view::npos)
        continue;
      if (found < at || (found == at && name.size() > length)) {
        at = found;
        length = name.size();
        id = token;
      }
    }
    if (at == std::string_view::npos) {
      plain(text.substr(pos));
      return out;
    }
    plain(text.substr(pos, at - pos));
    out.push_back(id);
    pos = at + length;
  }
  return out;
}

bool OverlapReference(const std::unordered_map<std::string, TokenId>& specials,
                      std::string_view text, std::size_t begin,
                      std::size_t end) {
  for (const auto& [name, token] : specials) {
    for (auto at = text.find(name); at != std::string_view::npos;
         at = text.find(name, at + 1)) {
      if (at < end && at + name.size() > begin)
        return true;
    }
  }
  return false;
}

}  // namespace

int main() {
  // Letters, and specials that begin alike, contain each other and overlap.
  std::vector<std::string> tokens = {"a", "b", "c", "<", ">", "|", "/", "x"};
  const std::vector<std::string> names = {"<a>",   "<a><b>", "<ab>", "<abc>",
                                          "<|a|>", "|a|>",   "<<a>", "[a",
                                          "<x",    "b>",     "</a>", "x|/|x"};
  std::unordered_map<std::string, TokenId> specials;
  for (const auto& name : names) {
    specials[name] = static_cast<TokenId>(tokens.size());
    tokens.push_back(name);
  }
  std::string error;
  const auto tokenizer =
      QwenTokenizer::CreateFromVocabulary(tokens, {}, specials, &error);
  if (tokenizer == nullptr) {
    std::cerr << "FAIL tokenizer: " << error << '\n';
    return 1;
  }
  std::mt19937 rng(7);
  const std::string_view letters = "abc<>|/x[";
  std::size_t found = 0;
  for (int round = 0; round < 20000; ++round) {
    std::string text;
    const std::size_t pieces = 1 + rng() % 12;
    for (std::size_t i = 0; i < pieces; ++i) {
      if (rng() % 3 == 0)
        text += names[rng() % names.size()];
      else
        text += letters[rng() % letters.size()];
    }
    const std::size_t begin = rng() % (text.size() + 1);
    const std::size_t end = begin + rng() % (text.size() - begin + 1);
    if (begin < end && tokenizer->SpecialOverlaps(text, begin, end) !=
                           OverlapReference(specials, text, begin, end)) {
      std::cerr << "FAIL overlap of [" << begin << ", " << end << ") in '"
                << text << "'\n";
      return 1;
    }
    const auto want = Reference(*tokenizer, specials, text);
    const auto got = tokenizer->Encode(text);
    for (const TokenId id : got)
      found += tokenizer->IsSpecialToken(id) ? 1U : 0U;
    if (got != want) {
      std::cerr << "FAIL on '" << text << "'\n";
      return 1;
    }
  }
  if (found == 0) {
    std::cerr << "FAIL no special token was met\n";
    return 1;
  }
  std::cout << "PASS " << found << " special tokens in 20000 texts\n";
  return 0;
}
