// The memo of encoded stretches: exact, bounded, the longest unused goes first,
// safe from several threads; and a tokenizer that uses it answers as before.
#include "src/models/qwen/token_memo.hpp"

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "src/models/qwen/tokenizer.hpp"

namespace {

using superroc::tokenization::QwenTokenizer;
using superroc::tokenization::TokenId;
using superroc::tokenization::TokenMemo;

int failures = 0;

void Check(bool ok, const char* what) {
  if (ok)
    return;
  std::cerr << "FAIL " << what << '\n';
  ++failures;
}

std::string Text(char letter, std::size_t bytes = TokenMemo::kMinTextBytes) {
  return std::string(bytes, letter);
}

void Bounds() {
  const std::vector<std::uint32_t> tokens(128, 5);  // 512 bytes
  TokenMemo memo(std::size_t{4} * 1024);            // room for four entries
  std::vector<std::uint32_t> out = {9};
  Check(!memo.Find(Text('a'), &out) && out.size() == 1, "an empty memo");
  for (const char letter : {'a', 'b', 'c', 'd'})
    memo.Keep(Text(letter), tokens);
  Check(memo.used_bytes() == 4096, "four entries fill it");
  Check(memo.Find(Text('a'), &out) && out == tokens, "the first is there");
  memo.Keep(Text('e'), tokens);
  Check(memo.used_bytes() == 4096, "it does not grow past its size");
  Check(!memo.Find(Text('b'), &out), "the longest unused went");
  Check(memo.Find(Text('a'), &out), "the used one stayed");
  memo.Keep(Text('a'), tokens);
  Check(memo.used_bytes() == 4096, "a text is kept once");
  memo.Keep(Text('f', 1025), {});
  Check(!memo.Find(Text('f', 1025), &out), "too large for its share");
  memo.Keep(Text('g', TokenMemo::kMinTextBytes - 1), tokens);
  Check(!memo.Find(Text('g', TokenMemo::kMinTextBytes - 1), &out),
        "short text is not kept");
  std::string near = Text('a');
  near.back() = 'b';
  Check(!memo.Find(near, &out), "one other byte is another text");
  TokenMemo off(0);
  off.Keep(Text('a'), tokens);
  Check(!off.Find(Text('a'), &out) && off.used_bytes() == 0, "size 0 is off");
}

void Threads() {
  TokenMemo memo(std::size_t{16} * 1024);
  std::vector<int> wrong(4, 0);
  {
    std::vector<std::jthread> workers;
    for (std::size_t w = 0; w < wrong.size(); ++w) {
      workers.emplace_back([&memo, &wrong, w] {
        for (std::uint32_t i = 0; i < 20000; ++i) {
          const std::uint32_t n = (i * 7 + static_cast<std::uint32_t>(w)) % 26;
          const std::string text = Text(static_cast<char>('a' + n));
          std::vector<std::uint32_t> out;
          if (!memo.Find(text, &out))
            memo.Keep(text, std::vector<std::uint32_t>(64, n));
          else if (out != std::vector<std::uint32_t>(64, n))
            ++wrong[w];
        }
      });
    }
  }
  for (const int count : wrong)
    Check(count == 0, "a thread read another text's tokens");
}

void Tokenizer() {
  const std::vector<std::string> tokens = {"a", "b", "ab", "<s>"};
  const std::vector<std::string> merges = {"a b"};
  const std::unordered_map<std::string, TokenId> specials = {{"<s>", 3}};
  std::string error;
  const auto make = [&] {
    return QwenTokenizer::CreateFromVocabulary(tokens, merges, specials,
                                               &error);
  };
  const auto kept = make();
  ::setenv("SUPERROC_TOKEN_MEMO_MB", "0", 1);
  const auto plain = make();
  ::unsetenv("SUPERROC_TOKEN_MEMO_MB");
  if (!kept || !plain) {
    Check(false, error.c_str());
    return;
  }
  std::string history;
  for (int turn = 0; turn < 20; ++turn) {
    std::string message;
    for (int i = 0; i < 700 + turn; ++i)
      message += (i * i + turn) % 3 == 0 ? "ab" : "b";
    history += message + "<s>";
    const auto want = plain->Encode(history);
    Check(want.size() > 700, "the reference encodes");
    Check(kept->Encode(history) == want, "first time");
    Check(kept->Encode(history) == want, "from the memo");
  }
}

}  // namespace

int main() {
  Bounds();
  Threads();
  Tokenizer();
  if (failures == 0)
    std::cout << "PASS\n";
  return failures == 0 ? 0 : 1;
}
