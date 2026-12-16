#include "src/core/speculative/draft_route.hpp"

#include <array>
#include <cstdint>
#include <iostream>
#include <limits>

namespace {

using namespace superroc::speculative;
using R = DraftRoute;

constexpr auto kPair = R::kDFlash2DSpark;
constexpr auto kSplit = kDefaultDSparkThreshold;
constexpr auto kUnknown = static_cast<R>(255);
constexpr DraftCapabilities kDual{
    .dflash2 = true, .dspark = true, .dflash2_dspark = true};

static_assert(ValidateDraftRoute(kPair, kDual, kSplit).empty());
static_assert(SelectDraftRoute(kPair, 2047, kSplit) == R::kDFlash2);
static_assert(SelectDraftRoute(kPair, 2048, kSplit) == R::kDSpark);
static_assert(SelectDraftRoute(kPair, 2049, kSplit) == R::kDSpark);
static_assert(SelectDraftRoute(kPair, 0, 1) == R::kDFlash2);
static_assert(SelectDraftRoute(kPair, 1, 1) == R::kDSpark);
static_assert(SelectDraftRoute(kPair, std::uint64_t{1} << 32,
                               std::numeric_limits<std::uint32_t>::max()) ==
              R::kDSpark);
static_assert(SelectDraftRoute(kPair, 0, 0) == R::kInvalid);
static_assert(SelectDraftRoute(kUnknown, 0, 0) == R::kInvalid);
static_assert(DraftRouteName(kUnknown) == "invalid");
static_assert(DraftRouteName(kPair) == "dflash2+dspark");
static_assert(DraftRouteName(R::kDFlash2) == "dflash2");
static_assert(DraftRouteName(R::kDSpark) == "dspark");
static_assert(!ValidateDraftRoute(kPair, kDual, 0).empty());
static_assert(!ValidateDraftRoute(kPair, kDual, kSplit, true).empty());
static_assert(!ValidateDraftRoute(R::kNone, kDual, 0, true).empty());
static_assert(!ValidateDraftRoute(R::kLookup, kDual, 0).empty());

constexpr std::array kRoutes{R::kNone,   R::kMtp,     R::kDFlash2,
                             R::kDSpark, R::kLookup,  R::kDFlash2Mtp,
                             kPair,      R::kInvalid, kUnknown};

// Independent bit-mask oracle. A paired mode always needs both components
// and its own capability. Mixed lookup needs both lookup flags.
constexpr std::array<unsigned, kRoutes.size()> kRequired{
    0, 1, 2, 4, 8, 1 | 2 | 16, 2 | 4 | 32, 128, 128};

}  // namespace

int main() {
  unsigned cases = 0;
  for (unsigned mask = 0; mask < 128; ++mask) {
    const DraftCapabilities caps{.mtp = bool(mask & 1),
                                 .dflash2 = bool(mask & 2),
                                 .dspark = bool(mask & 4),
                                 .lookup = bool(mask & 8),
                                 .dflash2_mtp = bool(mask & 16),
                                 .dflash2_dspark = bool(mask & 32),
                                 .lookup_with_draft = bool(mask & 64)};
    for (std::size_t i = 0; i < kRoutes.size(); ++i) {
      const auto route = kRoutes[i];
      for (bool lookup : {false, true}) {
        unsigned required = kRequired[i];
        if (lookup)
          required |= (route == R::kLookup || route == R::kNone) ? 8 : 72;
        for (const auto split : {0U, 17U, kSplit}) {
          const bool expected = (mask & required) == required &&
                                ((route == kPair) == (split != 0));
          const auto error = ValidateDraftRoute(route, caps, split, lookup);
          if (error.empty() != expected) {
            std::cerr << "Unexpected capability decision for "
                      << DraftRouteName(route) << " mask=" << mask
                      << " split=" << split << " lookup=" << lookup
                      << " error=" << error << '\n';
            return 1;
          }
          ++cases;
        }
      }
      if (route != kPair && route != R::kInvalid && route != kUnknown) {
        if (SelectDraftRoute(route, 0, 0) != route ||
            SelectDraftRoute(route, 1000000, 0) != route ||
            SelectDraftRoute(route, 2, 17) != R::kInvalid)
          return 1;
      }
    }
  }
  // Alternating request lengths must not retain a selection across requests.
  for (const auto n : {50U, 16U, 0U, 17U, 1U, 65535U, 15U}) {
    if (SelectDraftRoute(kPair, n, 17) != (n >= 17 ? R::kDSpark : R::kDFlash2))
      return 1;
  }
  std::cout << "PASS " << cases << " route validation cases and boundaries\n";
  return 0;
}
