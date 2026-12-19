#pragma once

#include <string_view>

#include "src/core/model_family.hpp"
#include "src/core/speculative/draft_route.hpp"

namespace superroc::speculative {

// HTTP backend capabilities, before validating a particular model and its
// sidecars. Families with two individual implementations still require an
// explicit combined implementation. Unknown targets never inherit a route.
[[nodiscard]] constexpr DraftCapabilities DraftCapabilitiesFor(
    core::ModelFamilyId family) noexcept {
  using Family = core::ModelFamilyId;
  switch (family) {
    case Family::kQwen35:
      return {.mtp = true,
              .dflash2 = true,
              .lookup = true,
              .dflash2_mtp = true,
              .lookup_with_draft = true};
    case Family::kQwen35Moe:
      // KAT checks for an embedded MTP or Markov-kind DFlash sidecar.
      return {.mtp = true,
              .dflash2 = true,
              .lookup = true,
              .lookup_with_draft = true};
    case Family::kQwen4Exp:
    case Family::kBailingMoe3:
      return {.mtp = true};
    case Family::kDeepSeek4:
      return {.dspark = true};
    case Family::kLfm2Moe:
    case Family::kLfm2:
    case Family::kFlint:
    case Family::kLlama:
      // Some support files use DSpark internally through the DFlash2 API.
      return {.dflash2 = true, .lookup = true, .lookup_with_draft = true};
    case Family::kInkling2Loop:
      // The standalone serial lookup experiment is separately gated.
      return {.dflash2 = true, .dspark = true, .dflash2_dspark = true};
    case Family::kMuseGlimmer:
      // DFlash2 drafter (taps after each layer's FFN residual add).
      return {.dflash2 = true};
    case Family::kGemma4:
      // The MTP drafter (--speculative mtp --mtp-model).
      return {.mtp = true};
    case Family::kRaon1:
    case Family::kMiniCpm5Moe:
    case Family::kCohere2Moe:
      return {};
  }
  return {};
}

[[nodiscard]] constexpr DraftCapabilities DraftCapabilitiesFor(
    std::string_view architecture) noexcept {
  const auto* family = core::FindModelFamily(architecture);
  return family ? DraftCapabilitiesFor(family->id) : DraftCapabilities{};
}

}  // namespace superroc::speculative
