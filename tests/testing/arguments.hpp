#pragma once

// Arguments for tests that read model files. The build registers such a test
// with the names of environment variables, for example
//   add_test(NAME x COMMAND x "$SUPERROC_INK_GGUF" 300 173)
// and the test calls ExpandArguments first. Where a variable is not set, or
// names no file, the test prints which one and has to return 77 (skipped).
// A test that is registered without its arguments skips on every machine, and
// nobody sees that it never ran.

#include <cstdlib>
#include <deque>
#include <filesystem>
#include <iostream>
#include <string>

namespace superroc::test {

/// Replaces every argument "$NAME" by the value of the variable NAME.
[[nodiscard]] inline bool ExpandArguments(int argc, char** argv) {
  static std::deque<std::string> values;
  for (int i = 1; i < argc; ++i) {
    if (argv[i][0] != '$')
      continue;
    const char* name = argv[i] + 1;
    const char* value = std::getenv(name);
    if (value == nullptr || *value == '\0') {
      std::cout << "SKIP: " << name << " is not set\n";
      return false;
    }
    if (!std::filesystem::exists(value)) {
      std::cout << "SKIP: " << name << " names no file: " << value << '\n';
      return false;
    }
    argv[i] = values.emplace_back(value).data();
  }
  return true;
}

}  // namespace superroc::test
