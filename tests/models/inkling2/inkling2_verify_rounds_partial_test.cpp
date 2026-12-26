// Regression test: multi-round verify->partial-commit with
// accumulation, no Reset between rounds (mirrors serve's speculative loop).
// Per round: verify 7 drafts, memcmp the accepted rows' logits vs the
// single-row reference on the IDENTICAL token stream (lockstep: the reference
// steps only committed prefix + bonus), commit a synthetic partial prefix
// (ko cycles 1..6), step the bonus singly on both, compare bonus logits.
// Catches conv-snapshot pollution across rows: partial commits must rewind
// live conv state to exactly the accepted prefix's state, or later rounds
// diverge. Single-round identity cannot see it (post-token argmax is robust
// and full-commit rewinds are live-restore no-ops).
// Usage: inkling2_verify_rounds_partial_test <gguf> <ppl-text> [mask] [rows]
// Exit 0 pass, 1 fail, 77 skipped.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <span>
#include <sstream>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/models/qwen/hip/executor.hpp"
#include "src/models/qwen/tokenizer.hpp"
#include "tests/testing/arguments.hpp"
#include "tests/testing/or_inf.hpp"

using superroc::test::OrInf;

#if !defined(ENGINE_ENABLE_HIP)
int main() {
  std::cerr << "FAIL inkling2_verify_rounds2_probe_test built without HIP\n";
  return 1;
}
#else
#include <hip/hip_runtime.h>

namespace fs = std::filesystem;

using superroc::tokenization::TokenId;

namespace {

constexpr int kSkipped = 77;
constexpr std::size_t kPrefill = 300;
constexpr std::uint32_t kContext = 4096;
constexpr int kRounds = 12;
int gRows = 7;

void Expect(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

std::string ReadFile(const fs::path& path) {
  std::ifstream input(path, std::ios::binary);
  Expect(!input.fail(), "cannot open " + path.string());
  std::ostringstream buffer;
  buffer << input.rdbuf();
  return buffer.str();
}

double MaxAbsDiff(std::span<const float> a, std::span<const float> b) {
  Expect(a.size() == b.size() && !a.empty(), "maxdiff size mismatch");
  double worst = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
    if (OrInf(d) > worst) {
      worst = OrInf(d);
    }
  }
  return worst;
}

}  // namespace

int main(int argc, char** argv) {
  if (!superroc::test::ExpandArguments(argc, argv))
    return kSkipped;
  if (argc < 3) {
    std::cerr << "usage: inkling2_verify_rounds_partial_test <gguf> <ppl-text> "
                 "[mask] [rows]\n";
    std::cout << "SKIP: inkling2_verify_rounds_partial_test needs <gguf> "
                 "<ppl-text>\n";
    return kSkipped;
  }
  const char* mask_arg = (argc > 3) ? argv[3] : "0";
  if (argc > 4) {
    gRows = std::atoi(argv[4]);
  }
  if (gRows < 1 || gRows > 8) {
    std::cerr << "bad rows\n";
    return 2;
  }
  if (::setenv("SUPERROC_INK_ROWS_MULTI", mask_arg, 1) != 0) {
    std::cerr << "setenv ROWS_MULTI failed\n";
    return 1;
  }
  if (::setenv("SUPERROC_INK_VERIFY_DECODE", "1", 1) != 0) {
    std::cerr << "setenv VERIFY_DECODE failed\n";
    return 1;
  }
  try {
    std::string error;
    auto owner = superroc::core::GgufReader::OpenFile(argv[1], &error);
    Expect(owner != nullptr, error);
    auto shared = superroc::hip::QwenGpuModel::CreateFromGguf(
        std::shared_ptr<const superroc::core::GgufReader>(std::move(owner)),
        &error);
    Expect(shared != nullptr, error);
    auto policy = superroc::hip::QwenExecutionPolicy::Production();
    policy.kv_cache_storage = superroc::hip::QwenKvCacheStorage::kFp32;
    auto verify = superroc::hip::QwenGpuExecutor::Create(shared, &error,
                                                         kContext, policy);
    Expect(verify != nullptr, error);
    auto reference = superroc::hip::QwenGpuExecutor::Create(shared, &error,
                                                            kContext, policy);
    Expect(reference != nullptr, error);
    const auto& config = reference->GetConfig();
    Expect(config.inkling2, "model is not inkling2_loop");
    const std::uint32_t vocab =
        config.vocab_size_unpadded != 0
            ? config.vocab_size_unpadded
            : static_cast<std::uint32_t>(config.vocab_size);
    const std::uint32_t vocab_full =
        static_cast<std::uint32_t>(config.vocab_size);

    superroc::tokenization::TokenizerOptions options;
    options.add_bos = false;
    options.add_eos = false;
    options.parse_special_tokens = true;
    const std::vector<TokenId> all_tokens =
        reference->GetTokenizer().Encode(ReadFile(argv[2]), options);
    Expect(all_tokens.size() > kPrefill + 256, "ppl text too short");
    const std::vector<TokenId> prompt(all_tokens.begin(),
                                      all_tokens.begin() + kPrefill);

    // Both executors prefill identically, then walk the same stream with
    // synthetic partial commits (ko cycles 1..6) to exercise the commit
    // conv-rewind path with accumulation across rounds, no reset.
    reference->Reset();
    (void)reference->ForwardPromptBatch(prompt, 0, true);
    verify->Reset();
    (void)verify->ForwardPromptBatch(prompt, 0, true);

    std::uint32_t pos = static_cast<std::uint32_t>(kPrefill);
    std::size_t stream = kPrefill;
    bool ok = true;
    for (int round = 0; round < kRounds; ++round) {
      // Drafts: fixed stream tokens (identical inputs for both executors;
      // the V-vs-R memcmp is the signal, not the accept realism).
      Expect(stream + gRows + 1 < all_tokens.size(), "stream exhausted");
      std::vector<TokenId> drafts(all_tokens.begin() + stream,
                                  all_tokens.begin() + stream + gRows);
      // Synthetic partial accept: ko cycles 1..gRows-1 so rounds exercise
      // the commit conv-rewind (restore snapshot[ko-1]); gRows=1 is full.
      const int ko = (gRows == 1) ? 1 : 1 + (round % (gRows - 1));
      // Verify rows (reads pre-commit state shared with the reference).
      const std::vector<TokenId> preds =
          verify->ForwardVerificationChunk(drafts, pos, true);
      const std::span<const float> got_span = verify->GetVerificationLogits();
      Expect(got_span.size() == static_cast<std::size_t>(gRows) * vocab_full,
             "verification logits shape");
      // Reference steps only the committed prefix (lockstep with the verify
      // executor: both consume exactly committed + bonus per round, so the
      // comparison below is on identical states; rejected rows have no
      // single-row counterpart on a shared-state executor).
      std::vector<std::vector<float>> ref_logits;
      for (int i = 0; i < ko; ++i) {
        (void)reference->ForwardToken(
            drafts[i], pos + static_cast<std::uint32_t>(i), true);
        ref_logits.push_back(reference->CopyInkling2Logits());
      }
      double worst = 0.0;
      int bad_row = -1;
      std::size_t bad_elem = 0;
      for (int i = 0; i < ko; ++i) {
        const std::span<const float> vrow(
            got_span.data() + static_cast<std::size_t>(i) * vocab_full, vocab);
        const float* ref = ref_logits[i].data();
        const int cmp = std::memcmp(
            vrow.data(), ref, static_cast<std::size_t>(vocab) * sizeof(float));
        const double w = MaxAbsDiff(vrow, {ref, vocab});
        if (OrInf(w) > worst) {
          worst = OrInf(w);
        }
        if (cmp != 0 && bad_row < 0) {
          bad_row = i;
          for (std::size_t j = 0; j < vocab; ++j) {
            if (vrow[j] != ref[j]) {
              bad_elem = j;
              break;
            }
          }
        }
      }
      Expect(preds.size() == static_cast<std::size_t>(gRows),
             "prediction count");
      const bool round_ok = bad_row < 0;
      std::cout << (round_ok ? "PASS " : "FAIL ") << "round=" << round
                << " pos=" << pos << " max_abs_diff=" << worst << " ko=" << ko;
      if (!round_ok) {
        std::cout << " first_bad_row=" << bad_row << " first_elem=" << bad_elem;
        ok = false;
      }
      std::cout << "\n";
      // Commit the synthetic prefix; step the next stream token singly on
      // both (mirrors serve: bonus is a single decode step).
      std::vector<TokenId> committed(drafts.begin(), drafts.begin() + ko);
      verify->CommitVerificationChunk(committed, pos);
      TokenId bonus = (ko < gRows)
                          ? drafts[ko]
                          : all_tokens[stream + static_cast<std::size_t>(ko)];
      (void)reference->ForwardToken(bonus, pos + static_cast<std::uint32_t>(ko),
                                    true);
      (void)verify->ForwardToken(bonus, pos + static_cast<std::uint32_t>(ko),
                                 true);
      {
        const std::vector<float> rb = reference->CopyInkling2Logits();
        const std::vector<float> vb = verify->CopyInkling2Logits();
        const double bw = MaxAbsDiff(rb, vb);
        std::cout << "  bonus_maxdiff=" << bw << "\n";
        if (bw != 0.0) {
          ok = false;
        }
      }
      pos += static_cast<std::uint32_t>(ko + 1);
      stream += static_cast<std::size_t>(ko + 1);
      Expect(stream + gRows + 1 < all_tokens.size(), "stream exhausted");
    }
    std::cout << "INKLING2_VERIFY_ROUNDS2 mask=" << mask_arg << " "
              << (ok ? "PASS" : "FAIL") << "\n";
    return ok ? 0 : 1;
  } catch (const std::exception& e) {
    std::cerr << "inkling2_verify_rounds2_probe_test: " << e.what() << "\n";
    return 1;
  }
}
#endif  // defined(ENGINE_ENABLE_HIP)
