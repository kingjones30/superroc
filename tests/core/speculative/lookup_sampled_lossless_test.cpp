// One-hot copy drafts through the verifier's sampled accept/residual rule
// must reproduce the target distribution (lossless). Uses the real
// ISpeculativeTargetExecutor::VerifySampledToken default
// (speculative_verifier.hpp) with a fixed 6-token target row: each token in
// turn is drafted one-hot (q = 1), 200000 trials per draft token.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <span>
#include <string_view>
#include <vector>

#include "src/core/speculative/speculative_verifier.hpp"

namespace {

using superroc::sampling::SamplerState;
using superroc::sampling::SamplingConfig;
using superroc::speculative::ISpeculativeTargetExecutor;
using superroc::speculative::SampledVerificationResult;
using superroc::tokenization::TokenId;

void Expect(bool condition, const char* message) {
  if (!condition) {
    std::fprintf(stderr, "FAILED: %s\n", message);
    std::exit(1);
  }
}

// Fixed target row: the default VerifySampledToken only reads
// CopyVerificationLogits and VocabularySize.
class FixedLogitsTarget final : public ISpeculativeTargetExecutor {
public:
  explicit FixedLogitsTarget(std::vector<float> logits)
      : logits_(std::move(logits)) {}
  void Reset() noexcept override {}
  TokenId ForwardPromptBatch(std::span<const TokenId>) override { return 0; }
  TokenId ForwardToken(TokenId /*token_id*/, std::uint32_t /*pos*/,
                       bool /*compute_logits*/ = true) override {
    return 0;
  }
  void SaveState(std::uint32_t) override {}
  void RestoreState() override {}
  std::string_view DecodeToken(TokenId /*token_id*/) const noexcept override {
    return {};
  }
  TokenId GetEosTokenId() const noexcept override { return 6; }
  std::span<const float> CopyVerificationLogits(std::size_t) override {
    return logits_;
  }
  std::size_t VocabularySize() const noexcept override {
    return logits_.size();
  }

private:
  std::vector<float> logits_;
};

}  // namespace

int main() {
  // Fixed 6-token target distribution (sums to 1).
  const std::vector<double> kTarget = {0.05, 0.10, 0.15, 0.20, 0.225, 0.275};
  std::vector<float> logits;
  logits.reserve(kTarget.size());
  for (const double p : kTarget)
    logits.push_back(static_cast<float>(std::log(p)));
  FixedLogitsTarget target(logits);

  constexpr std::size_t kTrials = 200000;
  constexpr double kTolerance = 0.005;
  for (TokenId draft = 0; draft < kTarget.size(); ++draft) {
    SamplingConfig config;
    config.temperature = 1.0F;
    config.seed = 12345;
    SamplerState sampler(config);
    const std::vector<TokenId> ids{draft};
    const std::vector<float> probs{1.0F};
    std::vector<std::size_t> counts(kTarget.size(), 0);
    std::size_t accepted = 0;
    for (std::size_t trial = 0; trial < kTrials; ++trial) {
      const SampledVerificationResult result =
          target.VerifySampledToken(0, draft, ids, probs, 1.0, sampler);
      Expect(result.token < kTarget.size(), "residual token out of range");
      ++counts[result.token];
      accepted += result.accepted ? 1 : 0;
      sampler.Accept(result.token);
    }
    const double accept_rate =
        static_cast<double>(accepted) / static_cast<double>(kTrials);
    std::printf("draft=%u accept_rate=%.4f target_p=%.4f\n", draft, accept_rate,
                kTarget[draft]);
    char message[128];
    std::snprintf(message, sizeof(message),
                  "acceptance rate for draft %u is not p(x)", draft);
    Expect(std::fabs(accept_rate - kTarget[draft]) <= kTolerance, message);
    for (std::size_t token = 0; token < kTarget.size(); ++token) {
      const double empirical =
          static_cast<double>(counts[token]) / static_cast<double>(kTrials);
      std::printf("  token=%zu empirical=%.4f target=%.4f\n", token, empirical,
                  kTarget[token]);
      std::snprintf(message, sizeof(message),
                    "empirical distribution off for draft %u token %zu", draft,
                    token);
      Expect(std::fabs(empirical - kTarget[token]) <= kTolerance, message);
    }
  }
  std::printf("lookup_sampled_lossless_test passed\n");
  return 0;
}
