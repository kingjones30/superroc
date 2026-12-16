#ifndef SUPERROC_CORE_SPECULATIVE_DRAFT_ROUTE_HPP_
#define SUPERROC_CORE_SPECULATIVE_DRAFT_ROUTE_HPP_

#include <cstdint>
#include <string_view>

#include "src/core/speculative/request_draft_choice.hpp"

namespace superroc::speculative {

// A request policy, independent of model families, sidecar paths and devices.
// DFlash2+MTP keeps its existing per-step chooser. Only DFlash2+DSpark
// selects a single backend for the entire request.
enum class DraftRoute : std::uint8_t {
  kNone,
  kMtp,
  kDFlash2,
  kDSpark,
  kLookup,
  kDFlash2Mtp,
  kDFlash2DSpark,
  kInvalid,
};

inline constexpr std::uint32_t kDefaultDSparkThreshold = 2048;

// Supply the capabilities of the exact target and verifier being loaded.
// Two usable single backends do not imply their combined mode is supported.
// Mixed lookup additionally requires explicit support on the selected route.
struct DraftCapabilities {
  bool mtp{false};
  bool dflash2{false};
  bool dspark{false};
  bool lookup{false};
  bool dflash2_mtp{false};
  bool dflash2_dspark{false};
  bool lookup_with_draft{false};
};

[[nodiscard]] constexpr std::string_view DraftRouteName(
    DraftRoute route) noexcept {
  switch (route) {
    case DraftRoute::kNone:
      return "none";
    case DraftRoute::kMtp:
      return "mtp";
    case DraftRoute::kDFlash2:
      return "dflash2";
    case DraftRoute::kDSpark:
      return "dspark";
    case DraftRoute::kLookup:
      return "lookup";
    case DraftRoute::kDFlash2Mtp:
      return "dflash2+mtp";
    case DraftRoute::kDFlash2DSpark:
      return "dflash2+dspark";
    case DraftRoute::kInvalid:
      break;
  }
  return "invalid";
}

// Validate at load. An empty result means supported. The loader must also
// check both files, target compatibility and the configured context limit.
[[nodiscard]] constexpr std::string_view ValidateDraftRoute(
    DraftRoute route, DraftCapabilities caps, std::uint32_t dspark_threshold,
    bool prompt_lookup = false) noexcept {
  if (route == DraftRoute::kDFlash2DSpark) {
    if (dspark_threshold == 0)
      return "dflash2+dspark requires a positive --dspark-threshold";
  } else if (dspark_threshold != 0) {
    return "--dspark-threshold requires --speculative dflash2+dspark";
  }
  if ((route == DraftRoute::kLookup || prompt_lookup) && !caps.lookup)
    return "this target does not support --prompt-lookup";
  if (prompt_lookup && route != DraftRoute::kNone &&
      route != DraftRoute::kLookup && !caps.lookup_with_draft)
    return "this draft route does not support --prompt-lookup";
  switch (route) {
    case DraftRoute::kNone:
    case DraftRoute::kLookup:
      return {};
    case DraftRoute::kMtp:
      if (!caps.mtp)
        return "this target does not support mtp";
      return {};
    case DraftRoute::kDFlash2:
      if (!caps.dflash2)
        return "this target does not support dflash2";
      return {};
    case DraftRoute::kDSpark:
      if (!caps.dspark)
        return "this target does not support dspark";
      return {};
    case DraftRoute::kDFlash2Mtp:
      if (!caps.dflash2 || !caps.mtp || !caps.dflash2_mtp)
        return "this target does not support paired dflash2+mtp";
      return {};
    case DraftRoute::kDFlash2DSpark:
      if (!caps.dflash2 || !caps.dspark || !caps.dflash2_dspark)
        return "this target does not support paired dflash2+dspark";
      return {};
    case DraftRoute::kInvalid:
      break;
  }
  return "unknown draft route";
}

// Call once for a validated route, using the complete tokenized prompt
// including cached tokens. Keep the result fixed across chunks and decoding.
// Prompt lookup is a separate option on a neural route. Pass kLookup for
// standalone lookup. A zero threshold is reserved for non-routed modes.
[[nodiscard]] constexpr DraftRoute SelectDraftRoute(
    DraftRoute route, std::uint64_t prompt_tokens,
    std::uint32_t dspark_threshold) noexcept {
  if (route == DraftRoute::kDFlash2DSpark) {
    if (dspark_threshold == 0)
      return DraftRoute::kInvalid;
    const auto choice = SelectRequestChild(prompt_tokens, dspark_threshold);
    return choice.child == 0 ? DraftRoute::kDFlash2 : DraftRoute::kDSpark;
  }
  if (dspark_threshold != 0 || route > DraftRoute::kDFlash2DSpark)
    return DraftRoute::kInvalid;
  return route;
}

}  // namespace superroc::speculative

#endif  // SUPERROC_CORE_SPECULATIVE_DRAFT_ROUTE_HPP_
