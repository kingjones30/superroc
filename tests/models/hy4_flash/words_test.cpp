// The control words of Hy4 Flash in the server's plain spelling.
#include <cstdlib>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

#include "src/cli/serve/hy4_words.hpp"

namespace {

using superroc::server::Hy4PlainWord;
using superroc::server::Hy4Words;
using superroc::server::NextHy4Word;

void Check(bool ok, std::string_view what) {
  if (!ok) {
    std::cerr << "hy4_words_test: " << what << '\n';
    std::exit(1);
  }
}

}  // namespace

int main() {
  const superroc::tokenization::Hy4ControlWords ids;

  // A reply with a thought and a call reads as the server's parsers expect it.
  const std::vector<std::uint32_t> reply = {
      ids.think_close,     ids.tool_calls_open, ids.tool_call_open,
      ids.arg_key_open,    ids.arg_key_close,   ids.arg_value_open,
      ids.arg_value_close, ids.tool_call_close, ids.tool_calls_close,
      ids.hy_end};
  std::string text;
  for (const std::uint32_t id : reply) {
    const auto plain = Hy4PlainWord(id);
    Check(plain.has_value(), "a control word has no plain spelling");
    text += *plain;
  }
  Check(text ==
            "</think><tool_call><arg_key></arg_key><arg_value></arg_value>"
            "</tool_call>",
        "the reply reads as " + text);
  Check(!Hy4PlainWord(42), "a text token is no control word");

  // Every spelling leads back to its id, also behind other text.
  for (const auto& word : Hy4Words()) {
    if (word.plain.empty())
      continue;
    const std::string line = "a <b " + std::string(word.plain) + "</think>";
    const auto [at, found] = NextHy4Word(line);
    Check(at == 5 && found.id == word.id, "a spelling leads to another word");
  }
  const std::string_view none = "a <think b";
  Check(NextHy4Word(none).first == none.size(), "text became a control word");
  std::cout << "hy4_words_test: PASS\n";
  return 0;
}
