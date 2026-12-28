#pragma once

#include <span>
#include <string_view>

namespace superroc::cli {

/// Whether this command line runs a model on the GPU, so a card this build was
/// not compiled for must be refused before it starts. Help texts, CPU runs and
/// the evaluation client (HTTP only) work on any machine.
inline bool NeedsMatchingDevice(std::span<const char* const> options) {
  if (options.empty())
    return false;
  const std::string_view command = options[0];
  if (command != "quality-capture" && command != "logits" &&
      command != "bench" && command != "prompt" && command != "video" &&
      command != "transcribe" && command != "chat" && command != "serve")
    return false;
  for (const char* option : options.subspan(1)) {
    const std::string_view arg = option;
    if (arg == "--help" || arg == "-h" || arg == "--cpu")
      return false;
  }
  return true;
}

}  // namespace superroc::cli
