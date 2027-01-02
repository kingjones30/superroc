#pragma once

// The words of the Hy4.1 Flash tokenizer belong to the model and are not part
// of this repository. golden/make_tokenizer.py writes them out of the
// tokenizer.json that comes with the model; SUPERROC_HY4_VOCAB names the
// folder. Without it the tests that need the words are skipped.

#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>

namespace superroc::testing::hy4 {

struct VocabFiles {
  std::string vocab;   // one word per line, the line number is its id
  std::string added;   // "<id>\t<content>" per line
  std::string merges;  // "<left> <right>" per line, the line number is the rank

  /// False when the folder is not named or one of the files is missing.
  bool Load() {
    const char* folder = std::getenv("SUPERROC_HY4_VOCAB");
    return folder != nullptr && Read(folder, "vocab.txt", &vocab) &&
           Read(folder, "added.txt", &added) &&
           Read(folder, "merges.txt", &merges);
  }

private:
  static bool Read(const std::string& folder, const char* name,
                   std::string* text) {
    std::ifstream file(folder + "/" + name, std::ios::binary);
    text->assign(std::istreambuf_iterator<char>(file),
                 std::istreambuf_iterator<char>());
    return !text->empty();
  }
};

}  // namespace superroc::testing::hy4
