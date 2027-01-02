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
      // The pair validator needs dflash2 as well; a lone DFlash2 stays
      // refused by the qwen4exp loader block.
      return {.mtp = true, .dflash2 = true, .dflash2_mtp = true};
    case Family::kBailingMoe3:
    case Family::kNemoChonk:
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
    case Family::kHy4Flash:
      // The DFly2.1 drafter (--speculative dflash2 --dflash-model).
      return {.dflash2 = true};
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

// Copies from the session's own text go along with one draft model without
// being asked for in the families whose check pass takes copied and drafted
// tokens alike. A family with its own copy drafting (Qwen4, Flash-Next), or
// with a pass that is not made for copies (MiniCPM5, which otherwise runs like
// Flint), is not one of them, nor is a family this table does not know.
[[nodiscard]] constexpr bool CopiesBesideDrafter(
    core::ModelFamilyId family) noexcept {
  using Family = core::ModelFamilyId;
  return family == Family::kInkling2Loop || family == Family::kMuseGlimmer ||
         family == Family::kGemma4 || family == Family::kNemoChonk ||
         DraftCapabilitiesFor(family).lookup_with_draft;
}

[[nodiscard]] constexpr bool CopiesBesideDrafter(
    std::string_view architecture) noexcept {
  const auto* family = core::FindModelFamily(architecture);
  return family && CopiesBesideDrafter(family->id);
}

// The same on a model file that came without a drafter, unless drafting was
// turned off: the families where a reply that repeats nothing was measured to
// be as fast as without.
[[nodiscard]] constexpr bool CopiesAlone(core::ModelFamilyId family) noexcept {
  using Family = core::ModelFamilyId;
  return family == Family::kQwen35Moe;
}

[[nodiscard]] constexpr bool CopiesAlone(
    std::string_view architecture) noexcept {
  const auto* family = core::FindModelFamily(architecture);
  return family && CopiesAlone(family->id);
}

}  // namespace superroc::speculative
