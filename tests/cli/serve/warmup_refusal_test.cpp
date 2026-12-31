#include "src/cli/serve/warmup_refusal.hpp"

#include <cstdlib>
#include <iostream>
#include <string>
#include <string_view>

namespace {
using superroc::server::RetryWarmup;
using superroc::server::WarmupRefusal;

void Expect(bool condition, std::string_view message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << '\n';
    std::exit(1);
  }
}

void ExpectEqual(const std::string& got, const std::string& want,
                 std::string_view message) {
  if (got != want) {
    std::cerr << "FAIL: " << message << "\n  got:  " << got
              << "\n  want: " << want << '\n';
    std::exit(1);
  }
}

// The reason is written as it comes, with one full stop of the line's own.
void TestReasonWithoutFullStop() {
  const std::string want =
      "Error: the model was loaded but cannot answer: no kernel for this "
      "weight. Use another file of this model, or start with --no-warmup to "
      "serve it anyway.";
  ExpectEqual(WarmupRefusal("no kernel for this weight"), want, "plain reason");
}

// A reason that carries its own full stop must not leave two of them.
void TestReasonWithFullStop() {
  const std::string want =
      "Error: the model was loaded but cannot answer: no kernel for this "
      "weight. Use another file of this model, or start with --no-warmup to "
      "serve it anyway.";
  ExpectEqual(WarmupRefusal("no kernel for this weight."), want,
              "reason with a full stop");
  ExpectEqual(WarmupRefusal("no kernel for this weight. "), want,
              "reason with a full stop and a space");
}

// An empty reason still gives a line that says something.
void TestEmptyReason() {
  const std::string want =
      "Error: the model was loaded but cannot answer: unknown error. Use "
      "another file of this model, or start with --no-warmup to serve it "
      "anyway.";
  ExpectEqual(WarmupRefusal(""), want, "empty reason");
  ExpectEqual(WarmupRefusal("   "), want, "blank reason");
}

// Only the first failure is tried again, and only when nothing else has
// already decided the start.
void TestRetryWarmup() {
  Expect(RetryWarmup(1, false, false, false),
         "the first failure is tried once more");
  Expect(!RetryWarmup(0, false, false, false), "no failure, no retry");
  Expect(!RetryWarmup(2, false, false, false), "the second failure is final");
  Expect(!RetryWarmup(3, false, false, false), "further failures are final");
  Expect(!RetryWarmup(-1, false, false, false), "a negative count is no retry");
  Expect(!RetryWarmup(1, true, false, false), "a strict run stops at once");
  Expect(!RetryWarmup(1, false, true, false), "a signal stops the retry");
  Expect(!RetryWarmup(1, false, false, true), "a lost device stops the retry");
}
}  // namespace

int main() {
  TestReasonWithoutFullStop();
  TestReasonWithFullStop();
  TestEmptyReason();
  TestRetryWarmup();
  std::cout << "warmup_refusal_test: ok\n";
  return 0;
}
