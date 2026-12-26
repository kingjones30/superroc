#pragma once

#include <optional>
#include <string>
#include <vector>

namespace superroc::cli {

struct Bundle {
  std::string mtp_model;
  std::string dflash_model;
  std::string mmproj;
  std::vector<std::string> notes;
};

// Find the bundle for `model_spec` (a `loom-gguf:` spec or a plain GGUF
// path). Never throws: unreadable candidates become notes, `error` is set
// only when the target itself cannot be read.
Bundle FindBundle(const std::string& model_spec, std::string* error);

// Companions mode: true for auto, false for off. `flag` is the --companions
// value when supplied, nullopt otherwise. Sets `error` and returns false on
// an invalid flag value.
bool BundleCompanionsAuto(const std::string& model_spec,
                          const std::optional<std::string>& flag,
                          std::string* error);

// Drop the bundle parts the user already set: `has_drafter_flag` is true
// when any of --speculative, --dflash-model, --dspark-model, --mtp-model or
// --draft-tokens is present; `has_tower_flag` when --mmproj is present.
void FilterBundleForUserFlags(Bundle* bundle, bool has_drafter_flag,
                              bool has_tower_flag);

// One-line hint for a plain path with the default (off) when a usable
// drafter exists. Empty when there is nothing to hint about.
std::string BundleHint(const Bundle& bundle);

// First target path for display. Empty when it cannot be resolved.
std::string BundleTargetPath(const std::string& model_spec);

}  // namespace superroc::cli
