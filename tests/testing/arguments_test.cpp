#include "tests/testing/arguments.hpp"

#include <cstdio>
#include <cstring>

namespace {

int failures = 0;

void Expect(bool ok, const char* what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++failures;
  }
}

}  // namespace

int main(int argc, char** argv) {
  using superroc::test::ExpandArguments;
  const std::string self = argv[0];
  Expect(argc == 1, "this test takes no arguments");
  ::setenv("ARGUMENTS_TEST_FILE", self.c_str(), 1);
  ::setenv("ARGUMENTS_TEST_NONE", "/nonexistent/x.gguf", 1);
  ::setenv("ARGUMENTS_TEST_EMPTY", "", 1);
  ::unsetenv("ARGUMENTS_TEST_UNSET");

  char name[] = "x", file[] = "$ARGUMENTS_TEST_FILE", number[] = "300";
  char* good[] = {name, file, number, file};
  Expect(ExpandArguments(4, good), "a variable that names a file");
  ::setenv("ARGUMENTS_TEST_FILE", "changed", 1);
  Expect(self == good[1] && self == good[3],
         "the value replaces the name, and stays when the variable changes");
  Expect(std::strcmp(good[2], "300") == 0, "other arguments stay");

  char none[] = "$ARGUMENTS_TEST_NONE", empty[] = "$ARGUMENTS_TEST_EMPTY",
       unset[] = "$ARGUMENTS_TEST_UNSET";
  for (char* word : {none, empty, unset}) {
    char* bad[] = {name, word};
    Expect(!ExpandArguments(2, bad), word);
  }
  Expect(ExpandArguments(1, argv), "no arguments");
  std::printf("%s\n", failures == 0 ? "PASS" : "FAILED");
  return failures == 0 ? 0 : 1;
}
