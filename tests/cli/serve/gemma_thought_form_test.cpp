#include "src/cli/serve/gemma_thought_form.hpp"

#include <cstdlib>
#include <iostream>

namespace {

using superroc::server::GemmaThoughtForm;
using superroc::server::KeepThoughtForm;
using superroc::server::TextRunnerToken;

void Expect(bool condition, const char* message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << '\n';
    std::exit(1);
  }
}

void ExpectToken(TextRunnerToken got, TextRunnerToken want,
                 const char* message) {
  if (got != want) {
    std::cerr << "FAIL: " << message << " got " << got << " want " << want
              << '\n';
    std::exit(1);
  }
}

// Behind `<|channel>thought` only the line break may stand.
void TestThoughtForm() {
  const GemmaThoughtForm form{11, 12, 13};
  const std::optional<GemmaThoughtForm> have{form};
  ExpectToken(KeepThoughtForm(have, 11, 12, 99), 13, "both marks become break");
  ExpectToken(KeepThoughtForm(have, 11, 12, 13), 13, "break stays break");
  ExpectToken(KeepThoughtForm(have, 11, 7, 99), 99, "only the open mark stays");
  ExpectToken(KeepThoughtForm(have, 7, 12, 99), 99, "only the word stays");
  ExpectToken(KeepThoughtForm(have, 12, 11, 99), 99, "other order stays");
  ExpectToken(KeepThoughtForm(have, 7, 8, 99), 99, "no mark stays");
  const std::optional<GemmaThoughtForm> none;
  ExpectToken(KeepThoughtForm(none, 11, 12, 99), 99, "empty form stays");
}

}  // namespace

int main() {
  TestThoughtForm();
  std::cout << "gemma_thought_form_test: ok\n";
  return 0;
}
