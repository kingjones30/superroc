// Unit tests for UnusedDrafterNote: a drafter file the --speculative mode
// never reads gets one line on stderr, not silence. CPU only.
#include "src/cli/serve/recipe_drafter.hpp"

#include <iostream>
#include <span>
#include <string>
#include <vector>

namespace {

int failures = 0;

void Check(bool condition, const std::string& message) {
  if (condition) {
    std::cout << "PASS " << message << "\n";
  } else {
    std::cout << "FAIL " << message << "\n";
    ++failures;
  }
}

void ExpectNote(const std::string& tag, std::string_view mode,
                std::string_view dflash, std::string_view dspark,
                std::string_view mtp, const std::string& want) {
  const std::string got =
      superroc::cli::UnusedDrafterNote(mode, dflash, dspark, mtp);
  Check(got == want, tag + " (got: '" + got + "')");
}

}  // namespace

int main() {
  // Unset mode with each file: the case to catch.
  ExpectNote("unset+mtp", "", "", "", "head.gguf",
             "Note: --mtp-model is given but not used: add --speculative mtp");
  ExpectNote("unset+dflash", "", "dflash.gguf", "", "",
             "Note: --dflash-model is given but not used: add --speculative "
             "dflash2");
  ExpectNote("unset+dspark", "", "", "dspark.gguf", "",
             "Note: --dspark-model is given but not used: add --speculative "
             "dspark");
  // The right mode with its file: silence.
  ExpectNote("mtp+mtp", "mtp", "", "", "head.gguf", "");
  ExpectNote("dflash2+dflash", "dflash2", "dflash.gguf", "", "", "");
  ExpectNote("dspark+dspark", "dspark", "", "dspark.gguf", "", "");
  // Pair modes take two files.
  ExpectNote("pair-mtp", "dflash2+mtp", "dflash.gguf", "", "head.gguf", "");
  ExpectNote("pair-dspark", "dflash2+dspark", "dflash.gguf", "dspark.gguf", "",
             "");
  // An explicit off switched drafting off on purpose: silence.
  ExpectNote("off+mtp", "off", "", "", "head.gguf", "");
  ExpectNote("off+two", "off", "dflash.gguf", "", "head.gguf", "");
  ExpectNote("off+none", "off", "", "", "", "");
  // Two files with no mode: both options in the one line.
  ExpectNote("unset+dflash+mtp", "", "dflash.gguf", "", "head.gguf",
             "Note: --dflash-model and --mtp-model are given but not used: "
             "add --speculative dflash2+mtp");
  ExpectNote("unset+dflash+dspark", "", "dflash.gguf", "dspark.gguf", "",
             "Note: --dflash-model and --dspark-model are given but not used: "
             "add --speculative dflash2+dspark");
  // One used, one not: the unused file is named, the pair is suggested.
  ExpectNote("mtp+dflash", "mtp", "dflash.gguf", "", "head.gguf",
             "Note: --dflash-model is given but not used: add --speculative "
             "dflash2+mtp");
  ExpectNote("dflash2+mtp-file", "dflash2", "dflash.gguf", "", "head.gguf",
             "Note: --mtp-model is given but not used: add --speculative "
             "dflash2+mtp");
  // Nothing given: silence whatever the mode.
  ExpectNote("unset+none", "", "", "", "", "");
  ExpectNote("mtp+none", "mtp", "", "", "", "");

  // DraftingSwitchedOff recovers the "off" the option parser clears.
  const auto switched_off = [](const std::vector<const char*>& words) {
    return superroc::cli::DraftingSwitchedOff(
        std::span<const char* const>(words.data(), words.size()));
  };
  Check(switched_off({"superroc", "prompt", "--speculative", "off"}),
        "off separate");
  Check(switched_off({"superroc", "bench", "--speculative=off"}), "off joined");
  Check(switched_off({"--speculative", "off", "--mtp-model", "head.gguf"}),
        "off first");
  Check(!switched_off({"superroc", "prompt"}), "no flag");
  Check(!switched_off({"superroc", "prompt", "--speculative", "mtp"}),
        "other mode");
  Check(!switched_off({"superroc", "prompt", "--speculative"}),
        "dangling flag");
  if (failures == 0) {
    std::cout << "recipe_drafter_test PASS\n";
    return 0;
  }
  std::cout << "recipe_drafter_test FAIL (" << failures << " failures)\n";
  return 1;
}
