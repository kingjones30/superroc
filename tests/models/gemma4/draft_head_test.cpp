// gemma4_draft_head_test -- the vocabulary rows a draft step scores (CPU).

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "src/models/gemma4/mtp.hpp"

int main() {
  int failures = 0;
  const auto expect = [&](bool ok, const char* what) {
    if (!ok) {
      std::fprintf(stderr, "FAIL gemma4_draft_head_test: %s\n", what);
      ++failures;
    }
  };
  constexpr std::uint32_t kVocabulary = 262144;
  const std::vector<std::int32_t> rows =
      superroc::models::gemma4::DraftHeadRows(kVocabulary);
  expect(rows.size() == 32768, "an eighth of the vocabulary");
  expect(std::is_sorted(rows.begin(), rows.end()),
         "sorted, so a tie keeps the lower id");
  expect(std::adjacent_find(rows.begin(), rows.end()) == rows.end(),
         "no row twice");
  expect(!rows.empty() && rows.front() >= 0 &&
             rows.back() < static_cast<std::int32_t>(kVocabulary),
         "inside the vocabulary");
  // The end-of-turn token has to be proposable, or every reply would end on a
  // rejected draft.
  expect(std::binary_search(rows.begin(), rows.end(), 106), "end of turn");
  expect(superroc::models::gemma4::DraftHeadRows(kVocabulary - 1).empty(),
         "another vocabulary has no list");
  std::printf("gemma4_draft_head_test %s\n", failures == 0 ? "PASS" : "FAIL");
  return failures == 0 ? 0 : 1;
}
