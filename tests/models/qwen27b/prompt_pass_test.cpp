// The order in which two neighbouring pieces of a prompt run. No GPU.
#include "src/models/qwen/hip/detail/prompt_pass.hpp"

#include <iostream>
#include <stdexcept>
#include <string>

namespace {

using superroc::hip::detail::PromptPass;
using superroc::hip::detail::RunPromptPair;

int failures = 0;
#define CHECK(cond)                                                    \
  do {                                                                 \
    if (!(cond)) {                                                     \
      ++failures;                                                      \
      std::cerr << "FAIL " << #cond << " (line " << __LINE__ << ")\n"; \
    }                                                                  \
  } while (0)

// Writes what each piece does: m = mixer, f = feed-forward block.
PromptPass Piece(std::string& log, char name, std::uint32_t layers, bool pair,
                 std::uint32_t token, std::uint32_t throws_at = 99) {
  for (std::uint32_t l = 0; l < layers; ++l) {
    log += std::string(1, name) + "m" + std::to_string(l) + " ";
    if (l == throws_at)
      throw std::runtime_error("cancelled");
    if (pair)
      co_yield l;
    log += std::string(1, name) + "f" + std::to_string(l) + " ";
  }
  co_return token;
}

void TestAlone() {
  std::string log;
  CHECK(Piece(log, 'a', 2, false, 7).Finish() == 7);
  CHECK(log == "am0 af0 am1 af1 ");
}

void TestPair() {
  std::string log;
  auto a = Piece(log, 'a', 3, true, 1);
  auto b = Piece(log, 'b', 3, true, 2);
  CHECK(log.empty());
  int running = -1;
  std::string turns;
  const auto token = RunPromptPair(a, b, [&](int half) {
    running = half;
    turns += std::to_string(half);
  });
  CHECK(token == 2);
  CHECK(running == 1);
  CHECK(turns == "01010101");
  // In every layer the first piece's mixer comes before the second's, and
  // between a piece's mixer and its feed-forward block lies the other piece.
  CHECK(log == "am0 bm0 af0 am1 bf0 bm1 af1 am2 bf1 bm2 af2 bf2 ");
}

void TestFailureReachesTheCaller() {
  std::string log;
  auto a = Piece(log, 'a', 3, true, 1);
  auto b = Piece(log, 'b', 3, true, 2, 1);
  bool caught = false;
  try {
    (void)RunPromptPair(a, b, [](int) {});
  } catch (const std::runtime_error& e) {
    caught = std::string(e.what()) == "cancelled";
  }
  CHECK(caught);
  CHECK(log == "am0 bm0 af0 am1 bf0 bm1 ");
}

}  // namespace

int main() {
  TestAlone();
  TestPair();
  TestFailureReachesTheCaller();
  if (failures != 0) {
    std::cerr << failures << " checks failed\n";
    return 1;
  }
  std::cout << "all checks passed\n";
  return 0;
}
