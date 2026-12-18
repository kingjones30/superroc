// gemma4 prompt lookup on synthetic token sequences (CPU; no GPU, no model).
//
// gemma4_lookup_test (label gemma4_unit):
//  * a copy-heavy sequence proposes the copied continuation: the tokens that
//    followed the earlier occurrence of its last three tokens, up to
//    max_draft, and stops at the end of the committed history;
//  * a sequence whose last three tokens never occurred before proposes
//    nothing, and neither does a match shorter than kMinMatch;
//  * a mostly accepted copy enables the shorter resume match
//    (kResumeMinMatch); the same match proposes nothing without one;
//  * two instances, and a repeated call, return the same proposal.
// Tokens are distinct fixed-seed ids in [0, 2^18), so a key occurs only where
// a sequence puts it.
//
// Exit 0 = every check passed, 1 = a check failed.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <span>
#include <vector>

#include "src/models/gemma4/gemma4_lookup.hpp"

namespace {

namespace models = superroc::models::gemma4;

int g_failures = 0;
int g_checks = 0;

#define G4_CHECK(cond, ...)                                    \
  do {                                                         \
    ++g_checks;                                                \
    if (!(cond)) {                                             \
      ++g_failures;                                            \
      std::fprintf(stderr, "FAIL %s:%d ", __FILE__, __LINE__); \
      std::fprintf(stderr, __VA_ARGS__);                       \
      std::fprintf(stderr, "\n");                              \
    }                                                          \
  } while (0)

// Fixed-seed generator (splitmix64), identical on every box.
struct Rng {
  std::uint64_t s{0};
  std::uint64_t Next() {
    std::uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
  }
};

/// n distinct token ids in [0, 2^18).
std::vector<std::int32_t> Distinct(std::uint64_t seed, std::size_t n) {
  Rng rng{seed};
  std::vector<std::int32_t> ids;
  ids.reserve(n);
  while (ids.size() < n) {
    const auto t = static_cast<std::int32_t>(rng.Next() % 262144ULL);
    if (std::find(ids.begin(), ids.end(), t) == ids.end()) {
      ids.push_back(t);
    }
  }
  return ids;
}

std::span<const std::int32_t> First(const std::vector<std::int32_t>& tokens,
                                    std::size_t n) {
  return std::span<const std::int32_t>(tokens).first(n);
}

std::vector<std::int32_t> Slice(const std::vector<std::int32_t>& tokens,
                                std::size_t begin, std::size_t end) {
  return std::vector<std::int32_t>(
      tokens.begin() + static_cast<std::ptrdiff_t>(begin),
      tokens.begin() + static_cast<std::ptrdiff_t>(end));
}

/// 80 committed tokens whose last 30 repeat an earlier 30-token block.
void TestCopy() {
  const auto a = Distinct(1, 100);
  std::vector<std::int32_t> committed = Slice(a, 0, 50);
  const auto repeated = Slice(a, 20, 50);
  committed.insert(committed.end(), repeated.begin(), repeated.end());

  models::Gemma4Lookup lookup;
  lookup.BeginRequest();
  std::vector<std::int32_t> out;
  G4_CHECK(lookup.Propose(First(committed, 10), 8, &out) == 0,
           "the request's first step proposed %zu tokens", out.size());
  G4_CHECK(lookup.Propose(committed, 8, &out) == 8,
           "the copy proposed %zu tokens, not 8", out.size());
  G4_CHECK(out == Slice(a, 20, 28),
           "the copy is not the earlier block's continuation");

  // The copy stops at the end of the committed history: the source block is
  // 30 tokens long, so a wider request still copies 30.
  std::vector<std::int32_t> wide;
  G4_CHECK(lookup.Propose(committed, 100, &wide) == 30,
           "the wide copy proposed %zu tokens, not 30", wide.size());
  G4_CHECK(wide == Slice(a, 20, 50), "the wide copy is not the earlier block");
}

/// 80 distinct tokens: the last three of them never occurred before.
void TestNoMatch() {
  const auto a = Distinct(2, 90);
  const std::vector<std::int32_t> committed = Slice(a, 0, 80);

  models::Gemma4Lookup lookup;
  lookup.BeginRequest();
  std::vector<std::int32_t> out(3, -1);
  G4_CHECK(lookup.Propose(First(committed, 20), 8, &out) == 0,
           "the request's first step proposed %zu tokens", out.size());
  G4_CHECK(out.empty(), "a proposal without a match left %zu tokens",
           out.size());
  G4_CHECK(lookup.Propose(committed, 8, &out) == 0,
           "an unmatched history proposed %zu tokens", out.size());
  G4_CHECK(lookup.Propose(committed, 0, &out) == 0,
           "max_draft 0 proposed %zu tokens", out.size());
  G4_CHECK(lookup.Propose(committed, 8, nullptr) == 0,
           "a null output proposed");
}

/// An earlier occurrence that shares 8 tokens with the present context: 11
/// matched tokens, one short of kMinMatch, so only a resume point copies it.
void TestResumeMatch() {
  const auto a = Distinct(3, 40);
  std::vector<std::int32_t> committed = Slice(a, 0, 8);  // shared context
  const auto key = Slice(a, 8, 11);                      // the key
  committed.insert(committed.end(), key.begin(), key.end());
  const auto filler = Slice(a, 11, 31);  // the continuation
  committed.insert(committed.end(), filler.begin(), filler.end());
  const auto shared = Slice(a, 0, 8);  // shared again
  committed.insert(committed.end(), shared.begin(), shared.end());
  committed.insert(committed.end(), key.begin(), key.end());

  models::Gemma4Lookup lookup;
  lookup.BeginRequest();
  std::vector<std::int32_t> out;
  G4_CHECK(lookup.Propose(First(committed, 20), 8, &out) == 0,
           "the request's first step proposed %zu tokens", out.size());
  G4_CHECK(lookup.Propose(committed, 8, &out) == 0,
           "an 11-token match proposed without a resume point (%zu tokens)",
           out.size());
  // 8 of the 11 proposed tokens kept: the copy's source continues at 19.
  lookup.Observe(11, 11, 8);
  G4_CHECK(lookup.Propose(committed, 8, &out) == 8,
           "the resumed match proposed %zu tokens, not 8", out.size());
  G4_CHECK(out == Slice(a, 11, 19),
           "the resumed copy is not the earlier continuation");
}

void TestDeterministic() {
  const auto a = Distinct(4, 100);
  std::vector<std::int32_t> committed = Slice(a, 0, 50);
  const auto repeated = Slice(a, 20, 50);
  committed.insert(committed.end(), repeated.begin(), repeated.end());

  models::Gemma4Lookup one;
  models::Gemma4Lookup two;
  one.BeginRequest();
  two.BeginRequest();
  std::vector<std::int32_t> first;
  std::vector<std::int32_t> second;
  std::vector<std::int32_t> again;
  G4_CHECK(one.Propose(First(committed, 10), 8, &first) == 0,
           "the request's first step proposed");
  G4_CHECK(two.Propose(First(committed, 10), 8, &second) == 0,
           "the request's first step proposed");
  const std::size_t n1 = one.Propose(committed, 8, &first);
  const std::size_t n2 = two.Propose(committed, 8, &second);
  const std::size_t n3 = one.Propose(committed, 8, &again);
  G4_CHECK(n1 == 8 && n2 == n1 && n3 == n1, "counts differ: %zu, %zu, %zu", n1,
           n2, n3);
  G4_CHECK(first == second && first == again, "proposals differ");
}

}  // namespace

int main() {
  TestCopy();
  TestNoMatch();
  TestResumeMatch();
  TestDeterministic();
  std::printf("RESULT %s checks=%d failures=%d\n",
              g_failures == 0 ? "PASS" : "FAIL", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
