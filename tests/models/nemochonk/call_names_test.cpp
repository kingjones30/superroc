// What a reply may write between [TOOL_CALLS] and [ARGS]: the names of the
// offered tools, in whatever pieces the vocabulary has, and nothing else.
#include "src/models/nemochonk/call_names.hpp"

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

namespace {

using superroc::models::nemochonk::CallNames;
using superroc::models::nemochonk::TokensByText;
using superroc::tokenization::TokenId;

constexpr TokenId kOpen = 9;
constexpr TokenId kArgs = 32;
int g_fails = 0;

void Expect(const char* what, std::vector<TokenId> got,
            std::vector<TokenId> want) {
  std::ranges::sort(got);
  got.erase(std::ranges::unique(got).begin(), got.end());
  std::ranges::sort(want);
  const bool ok = got == want;
  std::printf("%s %s: %zu tokens\n", ok ? "PASS" : "FAIL", what, got.size());
  g_fails += ok ? 0 : 1;
}

void Expect(const char* what, bool ok) {
  std::printf("%s %s\n", ok ? "PASS" : "FAIL", what);
  g_fails += ok ? 0 : 1;
}

}  // namespace

int main() {
  // Two tokens have the text "g": a byte and a letter.
  const std::vector<std::pair<std::string, TokenId>> vocabulary = {
      {"g", 100},
      {"g", 101},
      {"get", 102},
      {"_", 103},
      {"_weather", 104},
      {"_week", 105},
      {"read", 106},
      {"_file", 107},
      {"get_weather", 108},
      {"function", 109},
      {" get", 110},
      {"_we", 111},
      {"[TOOL_CALLS]", kOpen},
      {"[ARGS]", kArgs},
      {"", 112}};
  TokensByText tokens;
  for (const auto& [text, id] : vocabulary)
    tokens.emplace(text, id);

  CallNames calls({"get_weather", "read_file", "get"}, kOpen, kArgs);
  const auto accept = [&](TokenId token) {
    for (const auto& [text, id] : vocabulary) {
      if (id == token)
        calls.Accept(token, text);
    }
  };
  Expect("an answer is free", !calls.Open());
  accept(109);
  Expect("a word before the call", !calls.Open());
  Expect("a name follows the opener", calls.Opens(kOpen) && !calls.Opens(109));
  accept(kOpen);
  Expect("the first piece of a name", calls.Allowed(tokens),
         {100, 101, 102, 108, 106});
  accept(102);
  Expect("the end of one name or more of another", calls.Allowed(tokens),
         {kArgs, 103, 104, 111});
  accept(104);
  Expect("a whole name ends", calls.Allowed(tokens), {kArgs});
  accept(kArgs);
  Expect("the arguments are free", !calls.Open());
  accept(kOpen);
  accept(106);
  Expect("a second call", calls.Allowed(tokens), {107, 103});
  accept(kArgs);
  accept(kOpen);
  accept(109);
  Expect("a text that begins no name", calls.Allowed(tokens), {});

  // A required call: a thought or none, then the opener of the call.
  constexpr TokenId kThink = 34, kThinkEnd = 35;
  calls = CallNames({"get"}, kOpen, kArgs);
  calls.Require(kThink, kThinkEnd);
  Expect("the reply begins with a thought or the call",
         calls.Open() &&
             calls.Allowed(tokens) == std::vector<TokenId>({kOpen, kThink}));
  calls.Accept(kThink, "[THINK]");
  calls.Accept(109, "word");
  Expect("the thought is free", !calls.Open() && !calls.Opens(109));
  Expect("its end is followed by the call",
         calls.Opens(kThinkEnd) && calls.Opens(kOpen));
  calls.Accept(kThinkEnd, "[/THINK]");
  Expect(
      "no second thought and no answer",
      calls.Open() && calls.Allowed(tokens) == std::vector<TokenId>({kOpen}));
  accept(kOpen);
  Expect("the name", calls.Open() && !calls.Allowed(tokens).empty());
  accept(kArgs);
  Expect("behind the call the reply is free",
         !calls.Open() && !calls.Opens(kThinkEnd));

  CallNames none;
  none.Accept(kOpen, "[TOOL_CALLS]");
  Expect("without tools nothing is held", !none.Open() && !none.Opens(kOpen));
  none.Require(kThink, kThinkEnd);
  Expect("nor can a call be required", !none.Open());
  return g_fails == 0 ? 0 : 1;
}
