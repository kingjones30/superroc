// Inkling 2: verification rows vs the token-by-token decode steps.
// Reference path: prefill 300 ppl tokens, then walk tokens [300, 300+n] one
// token at a time, recording each step's argmax prediction and logits.
// Verify path: prefill the same 300, ForwardVerificationChunk the next n
// tokens (capture_logits=true), CommitVerificationChunk the first k, then
// ForwardToken of token 300+k.
//
// SUPERROC_INK_VERIFY_DECODE=1 (or unset): Strict gate. The verifier runs
// the R-row decode step, so every verified row's prediction must equal the
// reference argmax AND its logits must be BYTE-identical to the reference
// decode step's (memcmp; max |diff| printed when not). n = 1..8,
// k = every prefix 1..n.
// SUPERROC_INK_VERIFY_DECODE=0: the previous behaviour (verification through
// the prompt pass): per (n, k) every verify prediction equals the reference
// argmax or splits at a reference near-tie (gap < 1.0 logit), the post-commit
// prediction equals the reference argmax at that position (must); per-row
// rel_l2 is reported only.
// Usage: inkling2_verify_rows_test <gguf> <ppl-text>
// Exit 0 pass, 1 fail, 77 skipped.

#include <chrono>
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

#if !defined(ENGINE_ENABLE_HIP)
int main() {
  std::cerr << "FAIL inkling2_verify_rows_test built without HIP\n";
  return 1;
}
#else
#include <hip/hip_runtime.h>

namespace fs = std::filesystem;

using superroc::tokenization::TokenId;

namespace {

constexpr int kSkipped = 77;
constexpr std::size_t kPrefill = 300;
constexpr std::uint32_t kContext = 2048;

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

std::vector<TokenId> Tokenize(
    const superroc::tokenization::QwenTokenizer& tokenizer,
    const std::string& prompt) {
  superroc::tokenization::TokenizerOptions options;
  options.add_bos = false;
  options.add_eos = false;
  options.parse_special_tokens = true;
  return tokenizer.Encode(prompt, options);
}

double RelL2(std::span<const float> a, std::span<const float> b) {
  Expect(a.size() == b.size() && !a.empty(), "rel_l2 size mismatch");
  double num = 0.0;
  double den = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
    num += d * d;
    den += static_cast<double>(b[i]) * static_cast<double>(b[i]);
  }
  Expect(den > 0.0, "rel_l2 zero reference norm");
  return std::sqrt(num / den);
}

double MaxAbsDiff(std::span<const float> a, std::span<const float> b) {
  Expect(a.size() == b.size() && !a.empty(), "maxdiff size mismatch");
  double worst = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double d =
        std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
    if (d > worst) {
      worst = d;
    }
  }
  return worst;
}

struct ModelPair {
  std::unique_ptr<superroc::hip::QwenGpuExecutor> verify;
  std::unique_ptr<superroc::hip::QwenGpuExecutor> reference;
};

// Strict gate: every verified row's prediction equals the reference
// argmax AND its logits are byte-identical to the reference decode step's.
// Looped over SUPERROC_INK_ROWS_MULTI masks in one run; each mask must
// reproduce the mask-0 bytes. The first differing element is
// printed.
bool RunStrict(ModelPair& models, const std::vector<TokenId>& all_tokens,
               const std::vector<TokenId>& prompt, std::uint32_t rows_mask) {
  {
    const std::string value = std::to_string(rows_mask);
    if (::setenv("SUPERROC_INK_ROWS_MULTI", value.c_str(), 1) != 0) {
      throw std::runtime_error("setenv SUPERROC_INK_ROWS_MULTI failed");
    }
  }
  std::cout << "rows_multi_mask=" << rows_mask << "\n";
  auto& verify = models.verify;
  auto& reference = models.reference;
  const auto& config = reference->GetConfig();
  const std::uint32_t vocab =
      config.vocab_size_unpadded != 0
          ? config.vocab_size_unpadded
          : static_cast<std::uint32_t>(config.vocab_size);
  const std::uint32_t vocab_full =
      static_cast<std::uint32_t>(config.vocab_size);
  // Reference: prefill once, then 9 token-by-token steps (rows 0..7 plus the
  // post-commit token at every k = 1..8).
  reference->Reset();
  (void)reference->ForwardPromptBatch(prompt, 0, true);
  std::vector<TokenId> ref_pred;
  std::vector<std::vector<float>> ref_logits;
  for (std::size_t i = 0; i <= 8; ++i) {
    const TokenId tok = all_tokens[kPrefill + i];
    ref_pred.push_back(reference->ForwardToken(
        tok, static_cast<std::uint32_t>(kPrefill + i), true));
    ref_logits.push_back(reference->CopyInkling2Logits());
    Expect(ref_logits.back().size() == vocab, "reference logits width");
  }
  std::cout << "reference preds:";
  for (const TokenId id : ref_pred) {
    std::cout << " " << id;
  }
  std::cout << "\n";

  bool ok = true;
  for (int n = 1; n <= 8; ++n) {
    for (int k = 1; k <= n; ++k) {
      verify->Reset();
      (void)verify->ForwardPromptBatch(prompt, 0, true);
      const std::vector<TokenId> cands(all_tokens.begin() + kPrefill,
                                       all_tokens.begin() + kPrefill + n);
      const auto t0 = std::chrono::steady_clock::now();
      const std::vector<TokenId> preds = verify->ForwardVerificationChunk(
          cands, static_cast<std::uint32_t>(kPrefill), true);
      const std::span<const float> got_span = verify->GetVerificationLogits();
      const std::vector<float> got_logits(got_span.begin(), got_span.end());
      const std::vector<TokenId> committed(cands.begin(), cands.begin() + k);
      verify->CommitVerificationChunk(committed,
                                      static_cast<std::uint32_t>(kPrefill));
      const TokenId post =
          verify->ForwardToken(all_tokens[kPrefill + k],
                               static_cast<std::uint32_t>(kPrefill + k), true);
      const auto t1 = std::chrono::steady_clock::now();
      Expect(preds.size() == static_cast<std::size_t>(n), "prediction count");
      Expect(got_logits.size() == static_cast<std::size_t>(n) * vocab_full,
             "verification logits shape");
      bool case_ok = true;
      double case_maxdiff = 0.0;
      for (int i = 0; i < n; ++i) {
        const bool pred_ok = preds[static_cast<std::size_t>(i)] == ref_pred[i];
        const std::span<const float> vrow(
            got_logits.data() + static_cast<std::size_t>(i) * vocab_full,
            vocab);
        const int cmp =
            std::memcmp(vrow.data(), ref_logits[i].data(),
                        static_cast<std::size_t>(vocab) * sizeof(float));
        const double worst = MaxAbsDiff(vrow, ref_logits[i]);
        if (worst > case_maxdiff) {
          case_maxdiff = worst;
        }
        if (!pred_ok || cmp != 0) {
          case_ok = false;
          std::cout << "ROW-DIFF mask=" << rows_mask << " n=" << n << " k=" << k
                    << " row=" << i
                    << " pred=" << preds[static_cast<std::size_t>(i)]
                    << " ref=" << ref_pred[i] << " memcmp=" << cmp
                    << " max_abs_diff=" << worst;
          if (cmp != 0) {
            for (std::size_t j = 0; j < static_cast<std::size_t>(vocab); ++j) {
              if (vrow[j] != ref_logits[i][j]) {
                std::cout << " first_elem=" << j << " got=" << vrow[j]
                          << " ref=" << ref_logits[i][j];
                break;
              }
            }
          }
          std::cout << "\n";
        }
      }
      const bool post_ok = post == ref_pred[k];
      case_ok = case_ok && post_ok;
      ok = ok && case_ok;
      std::cout << (case_ok ? "PASS " : "FAIL ") << "strict n=" << n
                << " k=" << k << " post=" << post << " ref=" << ref_pred[k]
                << (post_ok ? " post_match" : " POST_MISMATCH")
                << " max_abs_diff=" << case_maxdiff << " verify_ms="
                << std::chrono::duration<double, std::milli>(t1 - t0).count()
                << "\n";
    }
  }
  std::cout << "INKLING2_VERIFY_ROWS mask=" << rows_mask << " "
            << (ok ? "PASS" : "FAIL") << " (strict byte-identical)\n";
  return ok;
}

// Legacy gate (=0: verification through the prompt pass).
bool RunLegacy(ModelPair& models, const std::vector<TokenId>& all_tokens,
               const std::vector<TokenId>& prompt) {
  auto& verify = models.verify;
  auto& reference = models.reference;
  const auto& config = reference->GetConfig();
  const std::uint32_t vocab =
      config.vocab_size_unpadded != 0
          ? config.vocab_size_unpadded
          : static_cast<std::uint32_t>(config.vocab_size);
  // Reference: prefill once, then token by token over the 17 positions
  // every case reads.
  reference->Reset();
  (void)reference->ForwardPromptBatch(prompt, 0, true);
  std::vector<TokenId> ref_pred;
  std::vector<std::vector<float>> ref_logits;
  for (std::size_t i = 0; i <= 16; ++i) {
    const TokenId tok = all_tokens[kPrefill + i];
    ref_pred.push_back(reference->ForwardToken(
        tok, static_cast<std::uint32_t>(kPrefill + i), true));
    ref_logits.push_back(reference->CopyInkling2Logits());
    Expect(ref_logits.back().size() == vocab, "reference logits width");
  }
  std::cout << "reference preds:";
  for (const TokenId id : ref_pred) {
    std::cout << " " << id;
  }
  std::cout << "\n";

  bool ok = true;
  for (const int n : {2, 5, 16}) {
    // n=2 lists k=1 twice; run it once.
    int prev_k = -1;
    for (const int k : {1, n / 2, n}) {
      if (k == prev_k) {
        continue;
      }
      prev_k = k;
      verify->Reset();
      (void)verify->ForwardPromptBatch(prompt, 0, true);
      const std::vector<TokenId> cands(all_tokens.begin() + kPrefill,
                                       all_tokens.begin() + kPrefill + n);
      const auto t0 = std::chrono::steady_clock::now();
      const std::vector<TokenId> preds = verify->ForwardVerificationChunk(
          cands, static_cast<std::uint32_t>(kPrefill), true);
      const std::span<const float> got_span = verify->GetVerificationLogits();
      const std::vector<float> got_logits(got_span.begin(), got_span.end());
      const std::vector<TokenId> committed(cands.begin(), cands.begin() + k);
      verify->CommitVerificationChunk(committed,
                                      static_cast<std::uint32_t>(kPrefill));
      const TokenId post =
          verify->ForwardToken(all_tokens[kPrefill + k],
                               static_cast<std::uint32_t>(kPrefill + k), true);
      const std::vector<float> post_logits = verify->CopyInkling2Logits();
      const auto t1 = std::chrono::steady_clock::now();
      Expect(preds.size() == static_cast<std::size_t>(n), "prediction count");
      Expect(
          got_logits.size() == static_cast<std::size_t>(n) * config.vocab_size,
          "verification logits shape");
      std::size_t agree = 0;
      double max_rel = 0.0;
      int first_bad = -1;
      // A row may disagree only at a near-tie of the reference itself: the
      // verify pick sits within kTieGap logits of the reference top-1 in the
      // reference row (the prompt pass and the decode step round
      // differently, as in the prompt-pass PPL consistency gate).
      constexpr double kTieGap = 1.0;
      double worst_gap = 0.0;
      for (int i = 0; i < n; ++i) {
        if (preds[static_cast<std::size_t>(i)] == ref_pred[i]) {
          ++agree;
        } else {
          if (first_bad < 0) {
            first_bad = i;
          }
          const auto& rr = ref_logits[i];
          const double gap =
              static_cast<double>(rr[static_cast<std::size_t>(ref_pred[i])]) -
              static_cast<double>(rr[static_cast<std::size_t>(
                  preds[static_cast<std::size_t>(i)])]);
          if (gap > worst_gap) {
            worst_gap = gap;
          }
        }
        const std::span<const float> vrow(
            got_logits.data() + static_cast<std::size_t>(i) * config.vocab_size,
            vocab);
        const double rel = RelL2(vrow, ref_logits[i]);
        if (rel > max_rel) {
          max_rel = rel;
        }
      }
      const double post_rel = RelL2(post_logits, ref_logits[k]);
      const bool post_match = post == ref_pred[k];
      const bool case_ok = post_match && worst_gap < kTieGap;
      ok = ok && case_ok;
      std::cout << (case_ok ? "PASS " : "FAIL ") << "n=" << n << " k=" << k
                << " agree=" << agree << "/" << n
                << " worst_tie_gap=" << worst_gap
                << " post_commit=" << (post_match ? "match" : "MISMATCH")
                << " post=" << post << " ref=" << ref_pred[k]
                << " max_rel_l2=" << max_rel << " post_rel_l2=" << post_rel
                << " verify_ms="
                << std::chrono::duration<double, std::milli>(t1 - t0).count();
      if (first_bad >= 0) {
        std::cout << " first_bad_row=" << first_bad
                  << " pred=" << preds[static_cast<std::size_t>(first_bad)]
                  << " ref=" << ref_pred[first_bad];
      }
      std::cout << "\n";
    }
  }
  std::cout << "INKLING2_VERIFY_ROWS " << (ok ? "PASS" : "FAIL")
            << " (legacy prompt-pass)\n";
  return ok;
}

}  // namespace

int main(int argc, const char* const* argv) {
  if (argc < 3) {
    std::cerr << "usage: inkling2_verify_rows_test <gguf> <ppl-text>\n";
    std::cout << "SKIP: inkling2_verify_rows_test needs <gguf> <ppl-text>\n";
    return kSkipped;
  }
  const fs::path model_path(argv[1]);
  const fs::path ppl_path(argv[2]);
  if (!fs::exists(model_path) || !fs::exists(ppl_path)) {
    std::cout << "SKIP: inkling2_verify_rows_test: missing input file\n";
    return kSkipped;
  }
  const char* vd = std::getenv("SUPERROC_INK_VERIFY_DECODE");
  const bool strict = vd == nullptr || !(vd[0] == '0' && vd[1] == '\0');
  std::cout << "verify_decode_path=" << (strict ? "rows" : "prompt") << "\n";
  try {
    std::string error;
    auto owner =
        superroc::core::GgufReader::OpenFile(model_path.string(), &error);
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
    std::cout << "model layers=" << config.num_layers
              << " slots=" << config.LoopSlotCount()
              << " vocab=" << config.vocab_size << " unpadded=" << vocab
              << " max_prompt_batch=" << reference->GetMaxPromptBatch()
              << " max_context=" << reference->GetMaxContext() << "\n";
    Expect(kPrefill <= reference->GetMaxPromptBatch(),
           "prefill does not fit in one prompt chunk");

    const auto all_tokens =
        Tokenize(reference->GetTokenizer(), ReadFile(ppl_path));
    constexpr std::size_t kNeed = kPrefill + 16 + 1;
    Expect(all_tokens.size() >= kNeed,
           "ppl text yields only " + std::to_string(all_tokens.size()) +
               " tokens, need " + std::to_string(kNeed));
    const std::vector<TokenId> prompt(all_tokens.begin(),
                                      all_tokens.begin() + kPrefill);
    std::cout << "prefill tokens=" << prompt.size()
              << " first=" << prompt.front() << " last=" << prompt.back()
              << "\n";

    ModelPair models{std::move(verify), std::move(reference)};
    if (!strict) {
      return RunLegacy(models, all_tokens, prompt) ? 0 : 1;
    }
    // Identity: every mask must reproduce the mask-0 bytes in one run.
    bool ok = true;
    // mask 0 ( singles), 31 , then 31 plus each  family,
    // then the union of the kept families (narrowed to the kept set after
    // the first ticket; see the notes). SUPERROC_INK_ROWS_SINGLE=<mask>
    // runs one mask alone in a fresh process (isolation debugging; same
    // reference, same comparison).
    std::vector<std::uint32_t> masks = {
        0u,         31u,         31u | 32u,
        31u | 64u,  31u | 128u,  31u | 256u,
        31u | 512u, 31u | 1024u, 31u | 32u | 64u | 128u | 256u | 512u | 1024u};
    if (const char* single = std::getenv("SUPERROC_INK_ROWS_SINGLE");
        single != nullptr && single[0] != '\0') {
      masks = {static_cast<std::uint32_t>(std::strtoul(single, nullptr, 0))};
    }
    for (const std::uint32_t mask : masks) {
      ok = RunStrict(models, all_tokens, prompt, mask) && ok;
    }
    std::cout << "INKLING2_VERIFY_ROWS all-masks " << (ok ? "PASS" : "FAIL")
              << "\n";
    return ok ? 0 : 1;
  } catch (const std::exception& e) {
    std::cerr << "inkling2_verify_rows_test: " << e.what() << "\n";
    return 1;
  }
}
#endif  // defined(ENGINE_ENABLE_HIP)
