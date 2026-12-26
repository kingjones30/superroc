// How many tokens a prompt pass of Ling reads, and the pieces its draft head
// takes them in. Plain functions: runs without a GPU or a model file.

#include <cstdio>
#include <utility>
#include <vector>

#include "src/models/ling3/prompt_pass.hpp"

namespace ling3 = superroc::models::ling3;

namespace {
int failures = 0;

void Check(bool ok, const char* what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
  failures += ok ? 0 : 1;
}

std::vector<std::pair<int, int>> Pieces(int n, int most) {
  std::vector<std::pair<int, int>> out;
  Check(ling3::InPieces(n, most,
                        [&](int at, int rows) {
                          out.emplace_back(at, rows);
                          return true;
                        }),
        "all pieces ran");
  return out;
}
}  // namespace

int main() {
  const auto pass = [](const char* asked, const char* max) {
    return ling3::PromptPassTokens(asked, ling3::PromptPassMax(max));
  };
  Check(pass(nullptr, nullptr) == 512, "512 tokens by default");
  Check(pass("2048", nullptr) == 2048, "the tuned recipe's 2,048 tokens");
  Check(pass("256", nullptr) == 256, "a shorter pass on request");
  Check(pass("4096", nullptr) == 2048, "no longer than the bound");
  Check(pass("4096", "4096") == 4096, "longer with a higher bound");
  Check(pass(nullptr, "256") == 256, "the bound holds for the default too");
  Check(pass("0", "0") == 1 && pass("99999", "99999") == 8192,
        "never outside 1 to 8,192");

  using List = std::vector<std::pair<int, int>>;
  Check(
      Pieces(2048, 512) == List{{0, 512}, {512, 512}, {1024, 512}, {1536, 512}},
      "a whole pass in four pieces");
  Check(Pieces(1025, 512) == List{{0, 512}, {512, 512}, {1024, 1}},
        "the last piece is the rest");
  Check(Pieces(7, 512) == List{{0, 7}}, "a short pass stays whole");
  int ran = 0;
  Check(!ling3::InPieces(2048, 512, [&](int, int) { return ++ran < 2; }) &&
            ran == 2,
        "a failed piece ends the pass");
  std::printf(failures == 0 ? "ALL PASS\n" : "%d FAILED\n", failures);
  return failures == 0 ? 0 : 1;
}
