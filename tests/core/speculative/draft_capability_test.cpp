#include <array>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

#include "src/core/speculative/draft_capabilities.hpp"
#include "src/core/speculative/request_draft_choice.hpp"

namespace {

using namespace superroc::speculative;
using R = DraftRoute;
using Family = superroc::core::ModelFamilyId;

struct Case {
  std::string_view architecture;
  R configured;
  std::uint32_t threshold;
  R short_request;
  R long_request;
  bool mixed_lookup;
};

constexpr Case kCases[] = {
    {"inkling2_loop", R::kDFlash2DSpark, 2048, R::kDFlash2, R::kDSpark, false},
    {"qwen35", R::kDFlash2Mtp, 0, R::kDFlash2Mtp, R::kDFlash2Mtp, true},
    {"nemochonk", R::kMtp, 0, R::kMtp, R::kMtp, false},
    {"qwen4exp", R::kMtp, 0, R::kMtp, R::kMtp, false},
    {"flint", R::kDFlash2, 0, R::kDFlash2, R::kDFlash2, true},
    {"deepseek4", R::kDSpark, 0, R::kDSpark, R::kDSpark, false},
};

}  // namespace

int main() {
  unsigned checks = 0;
  const auto check = [&](bool pass, std::string_view name) {
    if (!pass)
      throw std::runtime_error(std::string(name));
    ++checks;
  };
  constexpr auto max64 = std::numeric_limits<std::uint64_t>::max();
  constexpr auto max32 = std::numeric_limits<std::uint32_t>::max();

  for (const auto& c : kCases) {
    const auto caps = DraftCapabilitiesFor(c.architecture);
    const auto explicit_lookup =
        ValidateDraftRoute(c.configured, caps, c.threshold, true);
    check(explicit_lookup.empty() == c.mixed_lookup, c.architecture);
    // Explicit copy requests fail closed. A caller that elects to retry
    // without lookup must validate its original route independently.
    check(ValidateDraftRoute(c.configured, caps, c.threshold, false).empty(),
          c.architecture);
    check(SelectDraftRoute(c.configured, 10, c.threshold) == c.short_request,
          c.architecture);
    check(SelectDraftRoute(c.configured, max64, c.threshold) == c.long_request,
          c.architecture);
  }

  const auto qwen = DraftCapabilitiesFor("qwen35");
  const auto exp = DraftCapabilitiesFor("qwen4exp");
  const auto kat = DraftCapabilitiesFor(Family::kQwen35Moe);
  check(qwen.dflash2_mtp && qwen.lookup && exp.dflash2_mtp && exp.mtp &&
            !exp.lookup,
        "exact qwen4exp wins over qwen prefix");
  check(!ValidateDraftRoute(R::kLookup, exp, 0).empty(),
        "internal copy is not standalone prompt lookup");
  check(kat.mtp && kat.dflash2 && !kat.dflash2_mtp &&
            !ValidateDraftRoute(R::kDFlash2Mtp, kat, 0).empty(),
        "individual support does not grant a pair");
  check(!ValidateDraftRoute(R::kDFlash2DSpark, qwen, 1).empty(),
        "Qwen pair cannot substitute for a different pair");
  const auto nemo = DraftCapabilitiesFor(Family::kNemoChonk);
  check(nemo.mtp && !nemo.lookup && !nemo.dflash2 && !nemo.dspark &&
            !nemo.dflash2_dspark && !nemo.dflash2_mtp &&
            CopiesBesideDrafter("nemochonk") && !CopiesAlone("nemochonk"),
        "NemoChonk uses embedded MTP, with internal copying only");
  const auto ink = DraftCapabilitiesFor("inkling2_loop");
  check(!ValidateDraftRoute(R::kLookup, ink, 0).empty(),
        "experimental copy is not a normal capability");
  check(!ValidateDraftRoute(R::kDFlash2Mtp, ink, 0).empty(),
        "reject missing MTP partner");
  check(
      ValidateDraftRoute(R::kLookup, DraftCapabilitiesFor("flint"), 0).empty(),
      "standalone lookup on supported route");

  check(ValidateDraftRoute(R::kMtp, DraftCapabilitiesFor(Family::kGemma4), 0)
            .empty(),
        "gemma4 MTP route");
  check(
      !ValidateDraftRoute(R::kDFlash2, DraftCapabilitiesFor(Family::kGemma4), 0)
           .empty(),
      "gemma4 has no DFlash2 route");

  for (auto caps : {DraftCapabilitiesFor(""), DraftCapabilitiesFor("unknown"),
                    DraftCapabilitiesFor("deepseek4x"),
                    DraftCapabilitiesFor(Family::kRaon1),
                    DraftCapabilitiesFor(static_cast<Family>(255))}) {
    for (auto route : {R::kMtp, R::kDFlash2, R::kDSpark, R::kLookup,
                       R::kDFlash2Mtp, R::kDFlash2DSpark}) {
      check(!ValidateDraftRoute(route, caps, route == R::kDFlash2DSpark ? 1 : 0)
                 .empty(),
            "unsupported family must reject drafting");
    }
    check(ValidateDraftRoute(R::kNone, caps, 0).empty(),
          "no drafting requires no drafting capabilities");
  }

  // Copies come along without being asked for only where the check pass is
  // made for them.
  for (const std::string_view name :
       {"qwen35", "qwen35moe", "flint", "lfm2", "llama", "inkling2_loop"})
    check(CopiesBesideDrafter(name), name);
  check(CopiesBesideDrafter(Family::kMuseGlimmer), "glimmer copies");
  check(CopiesBesideDrafter(Family::kGemma4), "Gemma 4 copies");
  for (const auto family :
       {Family::kMiniCpm5Moe, Family::kQwen4Exp, Family::kBailingMoe3,
        Family::kDeepSeek4, Family::kRaon1, Family::kCohere2Moe,
        static_cast<Family>(255)})
    check(!CopiesBesideDrafter(family), "no copies by default");
  check(!CopiesBesideDrafter("unknown"), "unknown target");
  check(CopiesAlone("qwen35moe"), "copies without a drafter");
  // A family that copies alone copies beside a drafter as well.
  for (int id = 0; id < 256; ++id)
    check(!CopiesAlone(static_cast<Family>(id)) ||
              CopiesBesideDrafter(static_cast<Family>(id)),
          "copies alone only");
  check(!CopiesAlone("unknown") && !CopiesAlone(Family::kMiniCpm5Moe),
        "no copies alone");

  // Request selection uses the complete prompt. Only a live prefix can
  // force a switch away from the preferred child. Exercise both directions.
  for (const auto split : {1U, 17U, kDefaultDSparkThreshold, max32}) {
    for (const std::uint64_t tokens : std::array<std::uint64_t, 6>{
             0, split - 1, split, std::uint64_t{split} + 1, max32, max64}) {
      const auto preferred = tokens < split ? 0U : 1U;
      const auto cold = SelectRequestChild(tokens, split);
      check(cold.child == preferred && !cold.fell_back, "cold threshold");
      for (const auto prefix : {0U, 1U, max32}) {
        for (const bool first : {false, true}) {
          for (const bool second : {false, true}) {
            const auto pick =
                SelectRequestChild(tokens, split, prefix, first, second);
            const bool only_one_ready = prefix != 0 && first != second;
            const auto expected =
                only_one_ready ? (first ? 0U : 1U) : preferred;
            check(pick.child == expected &&
                      pick.fell_back == (preferred != expected),
                  "prefix readiness and fallback");
          }
        }
      }
    }
  }
  std::cout << "PASS " << checks << " family and request selection checks\n";
  return 0;
}
