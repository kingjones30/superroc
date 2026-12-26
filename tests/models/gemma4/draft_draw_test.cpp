// gemma4_draft_draw_test -- the sampled MTP draft draw and its accept rule
// (CPU).

#include "src/models/gemma4/draft_draw.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "src/core/sampling.hpp"

namespace {

int failures = 0;

void Check(bool ok, const char* what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL gemma4_draft_draw_test: %s\n", what);
    ++failures;
  }
}

bool Contains(const std::vector<superroc::tokenization::TokenId>& ids,
              std::int32_t token) {
  return std::find(ids.begin(), ids.end(),
                   static_cast<superroc::tokenization::TokenId>(token)) !=
         ids.end();
}

}  // namespace

int main() {
  // (a) DrawDraft: a row of 16, probabilities sum to 1, the token is drawn
  // from the row, and the map turns list indices into token ids.
  {
    std::vector<float> scores;
    for (int i = 0; i < 32; ++i) {
      scores.push_back(static_cast<float>(-i) + (i % 3) * 0.125F);
    }
    std::uint64_t rng = UINT64_C(0x123456789abcdef);
    const auto row =
        superroc::models::gemma4::DrawDraft(scores, {}, 1.0F, &rng);
    Check(row.ids.size() == superroc::models::gemma4::kDraftRowTokens,
          "16 ids");
    Check(row.probs.size() == superroc::models::gemma4::kDraftRowTokens,
          "16 probs");
    double total = 0.0;
    for (const float p : row.probs) {
      total += p;
    }
    Check(std::fabs(total - 1.0) < 1e-5, "probs sum to 1");
    Check(Contains(row.ids, row.token), "drawn token is one of the ids");
    float q = -1.0F;
    for (std::size_t i = 0; i < row.ids.size(); ++i) {
      if (row.ids[i] ==
          static_cast<superroc::tokenization::TokenId>(row.token)) {
        q = row.probs[i];
      }
    }
    Check(q >= 0.0F && std::fabs(q - row.q) < 1e-6F,
          "q is the drawn token's probability");

    std::vector<std::uint32_t> map(scores.size());
    for (std::size_t i = 0; i < map.size(); ++i) {
      map[i] = static_cast<std::uint32_t>(1000 + i);
    }
    std::uint64_t rng_map = UINT64_C(0xabcdef123456789);
    const auto mapped =
        superroc::models::gemma4::DrawDraft(scores, map, 1.0F, &rng_map);
    Check(mapped.token >= 1000, "map applied to the drawn token");
    Check(Contains(mapped.ids, mapped.token),
          "mapped token is one of the mapped ids");
    bool all_mapped = true;
    for (const auto id : mapped.ids) {
      all_mapped = all_mapped && id >= 1000;
    }
    Check(all_mapped, "map applied to all ids");
    double mapped_total = 0.0;
    for (const float p : mapped.probs) {
      mapped_total += p;
    }
    Check(std::fabs(mapped_total - 1.0) < 1e-5, "mapped probs sum to 1");
  }

  // (b) The rule keeps the distribution: fixed p and q over 6 tokens, q
  // different from p and zero where p is not, draw + accept + residual.
  {
    using superroc::sampling::Probability;
    using superroc::sampling::SamplingDistribution;
    using superroc::sampling::TokenId;
    const std::vector<double> p = {0.40, 0.25, 0.15, 0.10, 0.07, 0.03};
    const SamplingDistribution p_dist(
        {{0, p[0]}, {1, p[1]}, {2, p[2]}, {3, p[3]}, {4, p[4]}, {5, p[5]}});
    const SamplingDistribution q_dist(
        {{0, 0.30}, {1, 0.30}, {2, 0.20}, {3, 0.10}, {4, 0.10}, {5, 0.0}});
    const std::vector<TokenId> q_ids = {0, 1, 2, 3, 4, 5};
    const std::vector<float> q_probs = {0.30F, 0.30F, 0.20F,
                                        0.10F, 0.10F, 0.0F};
    constexpr std::size_t kRounds = 400000;
    std::vector<std::size_t> counts(6, 0);
    std::uint64_t rng = UINT64_C(0x987654321);
    for (std::size_t n = 0; n < kRounds; ++n) {
      const TokenId d = q_dist.Sample(&rng);
      const double q = q_dist.probability(d);
      if (superroc::sampling::Uniform(&rng) * q < p_dist.probability(d)) {
        ++counts[d];
      } else {
        ++counts[p_dist.SampleResidual(q_ids, q_probs, &rng)];
      }
    }
    for (std::size_t i = 0; i < 6; ++i) {
      const double frequency =
          static_cast<double>(counts[i]) / static_cast<double>(kRounds);
      char what[128];
      std::snprintf(what, sizeof(what),
                    "token %zu frequency %.4f stays within 0.004 of %.2f", i,
                    frequency, p[i]);
      Check(std::fabs(frequency - p[i]) < 0.004, what);
    }
  }

  // (c) With q = p every draft is accepted.
  {
    using superroc::sampling::SamplingDistribution;
    using superroc::sampling::TokenId;
    const SamplingDistribution dist(
        {{0, 0.40}, {1, 0.25}, {2, 0.15}, {3, 0.10}, {4, 0.07}, {5, 0.03}});
    constexpr std::size_t kRounds = 100000;
    std::size_t accepted = 0;
    std::uint64_t rng = UINT64_C(0x555555555);
    for (std::size_t n = 0; n < kRounds; ++n) {
      const TokenId d = dist.Sample(&rng);
      if (superroc::sampling::Uniform(&rng) * dist.probability(d) <
          dist.probability(d)) {
        ++accepted;
      }
    }
    const double rate =
        static_cast<double>(accepted) / static_cast<double>(kRounds);
    char what[128];
    std::snprintf(what, sizeof(what), "q = p acceptance %.4f above 0.999",
                  rate);
    Check(rate > 0.999, what);
  }

  // (d) Who draws: a request that samples among several tokens.
  superroc::sampling::SamplingConfig request;
  request.temperature = 0.0F;
  Check(!superroc::models::gemma4::DrawsDrafts(request), "greedy: no draw");
  request.temperature = 0.7F;
  Check(superroc::models::gemma4::DrawsDrafts(request), "sampled: draws");
  request.top_k = 1;
  Check(!superroc::models::gemma4::DrawsDrafts(request),
        "one token left to choose from: no draw");

  std::printf("gemma4_draft_draw_test %s\n", failures == 0 ? "PASS" : "FAIL");
  return failures == 0 ? 0 : 1;
}
